//! Deferred-launch [`GpuOps`] backend over `cudarc` (Linux + `cuda` feature).
//!
//! Mirrors `MetalGpuOps` in `ribn-metal`: ops never launch kernels or synchronize. Each op
//! resolves its operands to `(device_ptr, byte_offset)` pairs, stages its `#[repr(C)]` metadata
//! (plus host-built index arrays) into a shared host meta buffer, and appends a
//! [`PendingLaunch`]. `sync_scratch` copies scratch + meta to the device once per
//! step and `drain_pending` launches every pending kernel on the stream and
//! synchronizes.
//!
//! The module compiles on every host so [`CudaGpuOps`] always exists, but construction only
//! succeeds under `all(feature = "cuda", target_os = "linux")`; on every other configuration
//! [`CudaGpuOps::new`] fails fast with an explicit unavailable error (never a fake device).

use std::mem::{size_of, size_of_val};

#[cfg(all(feature = "cuda", target_os = "linux"))]
use std::collections::{HashMap, VecDeque};
/// Upper bound on cached CUDA graph execs. Distinct launch signatures (shapes,
/// batch sizes, chunk splits, pointer sets) accumulate over a long-running
/// server; past this bound the least-recently-used graph is destroyed and
/// evicted so device/host graph memory cannot grow without limit. Execution
/// is depth-1 synchronous (every launch path synchronizes the stream), so no
/// evicted graph can be in flight.
#[cfg(all(feature = "cuda", target_os = "linux"))]
const MAX_CACHED_GRAPHS: usize = 128;
#[cfg(all(feature = "cuda", target_os = "linux"))]
use std::sync::Arc;

#[cfg(all(feature = "cuda", target_os = "linux"))]
use cudarc::driver::{CudaContext, CudaFunction, CudaModule, CudaSlice, CudaStream, DevicePtr};
#[cfg(all(feature = "cuda", target_os = "linux"))]
#[cfg(all(feature = "cuda", target_os = "linux"))]
use ribn_core::dtype::{bf16_to_f32, fp8_e4m3_to_f32, fp8_e5m2_to_f32, fp16_to_f32};
use ribn_core::{
    AttnMeta, BufferRef, DType, DeviceSlice, GpuOps, MoeProjection, MoeRoutingBuf, PAGE_SIZE_64K,
    PageId, RecurrentMeta, Result, RibnError, RopeSpec, ScratchArena, StateLayout, StateSlotId,
    StateSlotSpec, TensorView, TensorViewMut, WeightFormat, WeightView,
};

/// Alignment of the host scratch arena (matches the device allocation alignment guarantee).
#[cfg(all(feature = "cuda", target_os = "linux"))]
const SCRATCH_ALIGN: usize = 256;
/// Capacity of the shared per-step metadata region staged into the device meta buffer.
const META_CAPACITY: usize = 8 * 1024 * 1024;
/// Device staging for f32 activations cast to bf16 for the cuBLAS path
/// (mixed bf16xf32 GEMM is unsupported on this arch). Sized for the largest
/// decode-batch activation a `linear` can present (64 rows x 128K wide).
#[allow(dead_code)]
const BLAS_X_STAGING_BYTES: usize = 16 * 1024 * 1024;
/// cuBLAS workspace for split-K heuristic kernels.
#[allow(dead_code)]
const BLAS_WORKSPACE_BYTES: usize = 32 * 1024 * 1024;
/// Row capacity of the FP8 activation-scale staging buffer (f32 per row).
/// `linear` calls above this row count fall back to the bf16 vendor path.
#[allow(dead_code)]
const FP8_ACT_SCALES_ROWS: usize = 65_536;
/// Alignment for staged metadata; every meta struct and array is `u32`/`f32`-only.
const META_ALIGN: usize = 4;

/// The kernels compiled into the cubin by `build.rs` (`kernels/kernels.cu`).
#[cfg(all(feature = "cuda", target_os = "linux"))]
const KERNELS: [&str; 34] = [
    "merge_stage",
    "rms_stage",
    "geglu_stage",
    "rms_merge",
    "embed_gather",
    "rms_norm",
    "add_rms_norm",
    "residual_add",
    "narrow_copy",
    "linear_gemv",
    "linear_gemv_b2",
    "linear_gemv_b4",
    "linear_gemv_b8",
    "linear_gemv_b16",
    "linear_gemv_b32",
    "linear_gemm",
    "rope",
    "kv_scatter",
    "sdpa_paged",
    "sdpa_reduce",
    "silu_mul",
    "geglu",
    "top_k_route",
    "clear_u32",
    "moe_grouped_gemm",
    "gdn_step",
    "short_conv_step",
    "rel_pos_bias",
    "sample_greedy",
    "argmax_reduce",
    "cast_f32_bf16",
    "quantize_act_fp8",
    "quantize_w_fp8",
    "fp8_post_scale",
];

// ---------------------------------------------------------------------------
// Metadata structs mirroring `kernels/kernels.cu` exactly
// ---------------------------------------------------------------------------

#[repr(C)]
#[derive(Clone, Copy, Debug)]
struct EmbedMeta {
    n: u32,
    hidden: u32,
    w_dtype: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
struct RmsNormMeta {
    rows: u32,
    d: u32,
    eps: f32,
    w_dtype: u32,
}

#[cfg(all(feature = "cuda", target_os = "linux"))]
#[repr(C)]
#[derive(Clone, Copy, Debug)]
struct RmsMergeMeta {
    width: u32,
    stride: u32,
    offset: u32,
    weight: u32,
    next_weight: u32,
    eps: f32,
    x_scale: f32,
    skip_scale: f32,
    scale: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
struct AddRmsNormMeta {
    rows: u32,
    d: u32,
    eps: f32,
    w_dtype: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
struct ResidualAddMeta {
    n: u32,
    scale: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
struct NarrowCopyMeta {
    rows: u32,
    src_cols: u32,
    col_offset: u32,
    out_cols: u32,
    scale: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
struct LinearMeta {
    rows: u32,
    out_features: u32,
    in_features: u32,
    w_dtype: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
#[allow(dead_code)]
struct CastMeta {
    n: u32,
}

/// Mirrors `QuantMeta` in `kernels.cu` (rows = token rows for activations,
/// output channels for weights; the `rows` field carries the channel count).
#[repr(C)]
#[derive(Clone, Copy, Debug)]
#[allow(dead_code)]
struct QuantMeta {
    rows: u32,
    k: u32,
}

/// Mirrors `PostScaleMeta` in `kernels.cu`.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
#[allow(dead_code)]
struct PostScaleMeta {
    rows: u32,
    n: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
struct RopeMeta {
    tokens: u32,
    heads: u32,
    head_dim: u32,
    rotary_dim: u32,
    theta: f32,
    proportional: u32,
    interleaved: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
struct KvScatterMeta {
    tokens: u32,
    kv_width: u32,
    kv_heads: u32,
    head_dim: u32,
    block_tokens: u32,
    num_seqs: u32,
    page_stride: u32,
    bytes_per_token: u32,
    kv_dtype: u32,
    unified: u32,
    page_size: u32,
    slot_off: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
struct SdpaMeta {
    num_tokens: u32,
    num_q_heads: u32,
    num_kv_heads: u32,
    head_dim: u32,
    scale: f32,
    window: u32,
    unified: u32,
    kv_dtype: u32,
    block_tokens: u32,
    num_seqs: u32,
    page_stride: u32,
    bytes_per_token: u32,
    page_size: u32,
    table_off: u32,
    slot_off: u32,
    /// Split-K factor for `sdpa_paged` (grid.z); 1 = direct normalized output.
    splits: u32,
}

/// Fixed device capacity for `sdpa_paged` split-K partials (acc + max/sum pairs).
/// Allocated once at construction so capture-era launches never allocate.
#[cfg(all(feature = "cuda", target_os = "linux"))]
const SDPA_PARTIALS_BYTES: usize = 32 * 1024 * 1024;

/// Maximum split-K factor for `sdpa_paged`.
const SDPA_MAX_SPLITS: usize = 16;

/// Fixed device capacity for `sample_greedy` split partials (`[row][split]` uint2).
/// Allocated once at construction so capture-era launches never allocate.
#[cfg(all(feature = "cuda", target_os = "linux"))]
const ARGMAX_PARTIALS_BYTES: usize = 8 * 1024 * 1024;

/// Maximum vocab splits for `sample_greedy` (one warp in `argmax_reduce` covers 32).
const ARGMAX_MAX_SPLITS: usize = 32;

/// Choose the split-K factor for one `sdpa_paged` launch. One block per
/// (token, qhead) starves the GPU at decode (8 blocks for a single token);
/// when the longest attended length exceeds one 128-position chunk, split
/// the KV range across grid.z targeting ~384 launched blocks, bounded by
/// persistent partials capacity. Paired attention skips odd blocks but
/// keeps the same split boundaries. Partials merge in `sdpa_reduce` with
/// exact online-softmax rescaling per split.
fn sdpa_splits(meta: &AttnMeta, window: u32) -> usize {
    let max_kv = meta
        .token_positions
        .iter()
        .map(|&p| {
            let first = if window > 0 && p + 1 > window {
                p + 1 - window
            } else {
                0
            };
            (p - first + 1) as usize
        })
        .max()
        .unwrap_or(0);
    if max_kv <= 128 {
        return 1;
    }
    let blocks = meta.token_positions.len().max(1) * meta.num_q_heads.max(1) as usize;
    #[cfg_attr(not(all(feature = "cuda", target_os = "linux")), allow(unused_mut))]
    let mut splits = 384usize
        .div_ceil(blocks)
        .min(max_kv.div_ceil(128))
        .min(SDPA_MAX_SPLITS);
    #[cfg(all(feature = "cuda", target_os = "linux"))]
    {
        let per_split = meta.token_positions.len()
            * meta.num_q_heads as usize
            * (meta.head_dim as usize * 4 + 8);
        if let Some(cap) = SDPA_PARTIALS_BYTES.checked_div(per_split) {
            splits = splits.min(cap);
        }
    }
    splits.max(1)
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
struct ActMeta {
    rows: u32,
    cols: u32,
    split: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
struct TopKRouteMeta {
    num_tokens: u32,
    num_experts: u32,
    top_k: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
struct ClearMeta {
    n: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
struct MoeGemmMeta {
    expand: u32,
    num_tokens: u32,
    out_features: u32,
    in_features: u32,
    top_k: u32,
    w_dtype: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
struct GdnMeta {
    num_tokens: u32,
    num_seqs: u32,
    width: u32,
    state_base: u32,
    page_size: u32,
    pages_off: u32,
    offs_off: u32,
    tokidx_off: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
struct ShortConvMeta {
    num_tokens: u32,
    num_seqs: u32,
    channels: u32,
    k_len: u32,
    w_dtype: u32,
    state_base: u32,
    page_size: u32,
    pages_off: u32,
    offs_off: u32,
    tokidx_off: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
struct RelPosBiasMeta {
    rows: u32,
    stride: u32,
    blen: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
struct SampleMeta {
    rows: u32,
    vocab: u32,
    softcap: f32,
    has_softcap: u32,
    splits: u32,
}

// ---------------------------------------------------------------------------
// Deferred launches
// ---------------------------------------------------------------------------

// The cubin ABI passes every scalar via device metadata. Store its pointer
// arguments inline in the same space as the larger vendor launch variants.
const MAX_KERNEL_ARGS: usize = 12;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
struct KernelPtr(u64);

#[allow(dead_code)]
/// What a [`PendingLaunch`] executes at drain time: a cubin kernel, or a
/// cuBLAS GEMM (vendor kernel qualified faster than the hand batched-GEMV
/// for decode rows 16..=64 at ~850 GB/s vs ~240 GB/s effective, and than
/// the WMMA GEMM for prefill rows > 64 at 2.3-4.4x on the 4090).
#[derive(Clone, Debug, PartialEq, Eq)]
enum LaunchKind {
    Kernel {
        args: [KernelPtr; MAX_KERNEL_ARGS],
        count: usize,
    },
    /// Reads one completed BF16 staging tile; no FP32 fallback input exists.
    StagedGemm {
        w: (u64, u64),
        out: (u64, u64),
        rows: u32,
        cols: u32,
        width: u32,
    },
    BlasGemm {
        x: (u64, u64),
        w: (u64, u64),
        out: (u64, u64),
        rows: u32,
        out_features: u32,
        in_features: u32,
        w_dtype: DType,
        x_dtype: DType,
        /// Pre-staged `CastMeta` offsets for f32->bf16 activation staging,
        /// one per row tile (empty when no cast is needed). Tiles bound the
        /// staged activations to `BLAS_X_STAGING_BYTES`.
        cast_metas: Vec<u64>,
        /// `true` for prefill shapes (rows > 64): fallback is one WMMA
        /// `linear_gemm` launch; `false` for decode rows, whose fallback is
        /// the chunked batched GEMV using `fallback_metas`.
        prefill: bool,
        /// Pre-staged fallback `LinearMeta` offsets for chunk 1 (and chunk 2
        /// when rows > 32). Staged at encode time because `sync_scratch`
        /// uploads the meta region before drain; staging during drain would
        /// never reach the device.
        fallback_metas: (u64, Option<u64>),
    },
    /// FP8 (e4m3) scaled matmul via cuBLASLt: the weight operand is the
    /// lazily quantized FP8 copy keyed by `w_key` (original buffer pair);
    /// activations were quantized into staging by a preceding pending
    /// `quantize_act_fp8` launch. The matmul runs with scalar unit scales;
    /// per-output-channel weight scales and per-token activation scales
    /// are applied by the `fp8_post_scale` epilogue kernel (scalar mode
    /// measured far faster than `OUTER_VEC_32F` on `sm_89`). `x`/`w` carry
    /// the original bf16 operands for the hand-kernel fallback;
    /// `post_meta` is the pre-staged `PostScaleMeta` offset.
    BlasLtFp8 {
        x: (u64, u64),
        w: (u64, u64),
        x_dtype: DType,
        w_key: (u64, u64),
        out: (u64, u64),
        rows: u32,
        out_features: u32,
        in_features: u32,
        prefill: bool,
        post_meta: u64,
        fallback_metas: (u64, Option<u64>),
    },
}

#[derive(Debug)]
// Fields are read by the linux/cuda launch path (`launch_all`,
// `launch_signature`); off-target builds only construct pendings.
#[allow(dead_code)]
pub struct PendingLaunch {
    #[cfg(all(feature = "cuda", target_os = "linux"))]
    function: Option<CudaFunction>,
    name: &'static str,
    grid: (u32, u32, u32),
    block: (u32, u32, u32),
    kind: LaunchKind,
}

/// Per-sequence recurrent staging arrays (pages, per-seq token offsets, token indices).
struct RecurrentStaging {
    pages: Vec<u32>,
    offs: Vec<u32>,
    tokidx: Vec<u32>,
}

/// Map a [`DType`] onto the kernel dtype tag (`0` = f32, `1` = bf16).
fn dtype_tag(dtype: DType) -> Result<u32> {
    match dtype {
        DType::Fp32 => Ok(0),
        DType::Bf16 => Ok(1),
        other => Err(RibnError::TensorFormat(format!(
            "CUDA kernels support fp32/bf16 elements only, got {other:?}"
        ))),
    }
}

fn dtype_elem_bytes(dtype: DType) -> Result<u64> {
    match dtype {
        DType::Fp32 => Ok(4),
        DType::Bf16 => Ok(2),
        other => Err(RibnError::TensorFormat(format!(
            "CUDA kernels support fp32/bf16 elements only, got {other:?}"
        ))),
    }
}

fn numel(shape: &[usize]) -> usize {
    shape.iter().product()
}

/// Flatten per-sequence page tables into one `page_stride`-wide row per sequence.
fn padded_table(tables: &[Vec<PageId>], stride: usize) -> Vec<u32> {
    let mut out = vec![0u32; tables.len().saturating_mul(stride)];
    for (i, table) in tables.iter().enumerate() {
        for (j, &page) in table.iter().enumerate() {
            out[i * stride + j] = page.0;
        }
    }
    out
}

/// Build the recurrent per-sequence page list, token offset ranges, and token indices.
fn stage_recurrent(meta: &RecurrentMeta) -> Result<RecurrentStaging> {
    let num_seqs = meta.seq_recurrent_pages.len();
    let mut pages = Vec::with_capacity(num_seqs);
    for table in &meta.seq_recurrent_pages {
        let page = *table.first().ok_or_else(|| {
            RibnError::InvalidArgument("sequence declares no recurrent page".into())
        })?;
        pages.push(page.0);
    }
    let mut offs = vec![0u32; num_seqs + 1];
    for &seq in &meta.token_seq_indices {
        let idx = usize::try_from(seq).map_err(|_| {
            RibnError::InvalidArgument(format!("recurrent sequence index {seq} out of range"))
        })?;
        if idx >= num_seqs {
            return Err(RibnError::InvalidArgument(format!(
                "recurrent sequence index {seq} out of range (num_seqs {num_seqs})"
            )));
        }
        offs[idx + 1] += 1;
    }
    let mut running = 0u32;
    for slot in offs.iter_mut().skip(1) {
        running += *slot;
        *slot = running;
    }
    let mut cursor = offs.clone();
    let mut tokidx = vec![0u32; meta.token_seq_indices.len()];
    for (t, &seq) in meta.token_seq_indices.iter().enumerate() {
        let idx = usize::try_from(seq).map_err(|_| {
            RibnError::InvalidArgument(format!("recurrent sequence index {seq} out of range"))
        })?;
        tokidx[cursor[idx] as usize] = t as u32;
        cursor[idx] += 1;
    }
    Ok(RecurrentStaging {
        pages,
        offs,
        tokidx,
    })
}

/// One grid dimension from a host count, clamped to at least 1 (every kernel guards its
/// out-of-range blocks, so a one-block launch of an empty range is a harmless no-op, unlike a
/// zero-sized grid which `cuLaunchKernel` rejects).
fn dim1(count: usize) -> u32 {
    u32::try_from(count).unwrap_or(u32::MAX).max(1)
}

/// Grid for a 1D kernel: `ceil(total / 256)` blocks of 256 threads (Metal's
/// `grid = total threads` with threadgroup 256).
fn grid1d(total: usize) -> (u32, u32, u32) {
    (dim1(total.div_ceil(256)), 1, 1)
}

/// Wrap a resolved `(base_ptr, byte_offset)` pair as a pointer launch argument.
fn ptr_arg(pair: (u64, u64)) -> KernelPtr {
    KernelPtr(pair.0.saturating_add(pair.1))
}

#[cfg(all(feature = "cuda", target_os = "linux"))]
fn device_ptr_of(buf: &CudaSlice<u8>, stream: &CudaStream) -> u64 {
    // `device_ptr` may wait on prior writes recorded for this buffer and returns a
    // `SyncOnDrop` that records a read event on drop. Dropping it here is sound for this
    // backend's single stream: events and launches enqueue in program order on that stream.
    let (ptr, _record_read) = buf.device_ptr(stream);
    ptr
}

#[cfg(all(feature = "cuda", target_os = "linux"))]
fn check_result(
    result: cudarc::driver::sys::CUresult,
    context: impl std::fmt::Display,
) -> Result<()> {
    if result != cudarc::driver::sys::CUresult::CUDA_SUCCESS {
        return Err(RibnError::Execution(format!(
            "{context}: CUDA error {result:?}"
        )));
    }
    Ok(())
}

#[cfg(not(all(feature = "cuda", target_os = "linux")))]
fn unavailable() -> RibnError {
    RibnError::Execution(
        "CUDA device unavailable: CudaGpuOps requires Linux with the `cuda` feature enabled".into(),
    )
}

// ---------------------------------------------------------------------------
// CudaGpuOps
// ---------------------------------------------------------------------------

/// CUDA [`GpuOps`] backend mirroring `MetalGpuOps`' deferred-launch design.
///
/// Ops encode only: metadata is staged into `meta_host`, operands resolve to
/// `(device_ptr, byte_offset)` pairs, and each launch appends a [`PendingLaunch`]. The runner
/// calls `sync_scratch` once per step, then `drain_pending` submits every
/// pending launch and synchronizes the stream.
#[allow(dead_code)]
pub struct CudaGpuOps {
    #[cfg(all(feature = "cuda", target_os = "linux"))]
    ctx: Arc<CudaContext>,
    #[cfg(all(feature = "cuda", target_os = "linux"))]
    stream: Arc<CudaStream>,
    /// Loaded cubin module; kept alive for the backend's lifetime (functions also hold it).
    #[cfg(all(feature = "cuda", target_os = "linux"))]
    module: Arc<CudaModule>,
    #[cfg(all(feature = "cuda", target_os = "linux"))]
    functions: HashMap<&'static str, CudaFunction>,
    scratch: ScratchArena,
    #[cfg(all(feature = "cuda", target_os = "linux"))]
    scratch_dev: CudaSlice<u8>,
    #[cfg(all(feature = "cuda", target_os = "linux"))]
    weights: HashMap<u64, CudaSlice<u8>>,
    next_weight_id: u64,
    /// Unified physical page arena (KV tokens and recurrent state share `PageId` space).
    #[cfg(all(feature = "cuda", target_os = "linux"))]
    kv_dev: CudaSlice<u8>,
    /// Persistent split-K partials for `sdpa_paged`: `[token][qhead][split][head_dim]`
    /// accumulators followed by `[token][qhead][split]` (max, sum) pairs.
    #[cfg(all(feature = "cuda", target_os = "linux"))]
    sdpa_partials: CudaSlice<u8>,
    /// Persistent split partials for `sample_greedy`: per-row `(value-bits, idx)` pairs.
    #[cfg(all(feature = "cuda", target_os = "linux"))]
    argmax_partials: CudaSlice<u8>,
    /// Host bump staging for meta structs and index arrays; copied to `meta_dev` per step.
    meta_host: Vec<u8>,
    #[cfg(all(feature = "cuda", target_os = "linux"))]
    meta_dev: CudaSlice<u8>,
    pending: Vec<PendingLaunch>,
    active_step: Option<u64>,
    /// Captured CUDA graphs keyed by launch-sequence signature; exec handles are
    /// stored as `usize` (raw `CUgraphExec` pointers) and destroyed in `Drop`
    /// (or at eviction time once the cache exceeds `MAX_CACHED_GRAPHS`).
    #[cfg(all(feature = "cuda", target_os = "linux"))]
    graphs: HashMap<u64, usize>,
    /// Least-to-most-recently-used signature order mirroring `graphs` keys.
    #[cfg(all(feature = "cuda", target_os = "linux"))]
    graph_order: VecDeque<u64>,
    /// Diagnostic opt-out only (`RIBN_NO_CUDA_GRAPHS` set): drain launches
    /// individually. Unexpected capture failures do NOT set this — they fault
    /// the caller, because the direct path is not independently qualified.
    #[cfg(all(feature = "cuda", target_os = "linux"))]
    graphs_disabled: bool,
    /// Env-gated (`RIBN_STEP_TIMING`) per-launch timing. Direct dispatch
    /// brackets each queued operation (including any vendor staging and
    /// fallback) with CUDA events. Recording can perturb launch timing;
    /// aggregates print to stderr every 16 steps. Diagnostic only.
    #[cfg(all(feature = "cuda", target_os = "linux"))]
    step_timing: bool,
    #[cfg(all(feature = "cuda", target_os = "linux"))]
    timing_events: Vec<usize>,
    #[cfg(all(feature = "cuda", target_os = "linux"))]
    timing_steps: u64,
    #[cfg(all(feature = "cuda", target_os = "linux"))]
    timing_host_ns: u128,
    #[cfg(all(feature = "cuda", target_os = "linux"))]
    timing_sync_ns: u128,
    #[cfg(all(feature = "cuda", target_os = "linux"))]
    timing_kernels: HashMap<&'static str, (u64, f32)>,
    /// cuBLAS handle (raw `cublasHandle_t` as usize) for vendor GEMM on
    /// mid-size decode batches; `None` when creation failed (e.g. no
    /// libcublas on the host), falling back to the hand batched GEMV.
    #[cfg(all(feature = "cuda", target_os = "linux"))]
    cublas: Option<usize>,
    /// bf16 activation staging for the cuBLAS path (see `BLAS_X_STAGING_BYTES`).
    #[cfg(all(feature = "cuda", target_os = "linux"))]
    blas_x_bf16: CudaSlice<u8>,
    /// cuBLAS workspace (split-K heuristics refuse shapes without it);
    /// `None` if allocation failed — the kernel fallback covers refusals.
    #[cfg(all(feature = "cuda", target_os = "linux"))]
    blas_workspace: Option<CudaSlice<u8>>,
    /// cuBLASLt handle (raw `cublasLtHandle_t` as usize) for the FP8 scaled
    /// matmul path; `None` when creation failed — FP8 dispatch then falls
    /// back to the bf16 cuBLAS/hand paths.
    #[cfg(all(feature = "cuda", target_os = "linux"))]
    cublaslt: Option<usize>,
    /// FP8 activation staging for the cuBLASLt path (same capacity budget
    /// as `blas_x_bf16`; one byte per element).
    #[cfg(all(feature = "cuda", target_os = "linux"))]
    blas_x_fp8: CudaSlice<u8>,
    /// Per-token activation scales for the FP8 path (`FP8_ACT_SCALES_ROWS`
    /// f32 slots).
    #[cfg(all(feature = "cuda", target_os = "linux"))]
    blas_act_scales: CudaSlice<u8>,
    /// Device `1.0f32` used as both scalar scales of the FP8 matmul
    /// (per-channel/per-row scales are applied by the post-scale kernel;
    /// scalar mode measured far faster than `OUTER_VEC_32F` on `sm_89`).
    #[cfg(all(feature = "cuda", target_os = "linux"))]
    blas_fp8_one: CudaSlice<u8>,
    /// Lazily quantized FP8 weight copies keyed by the original
    /// `(device_ptr, offset)` pair; populated on first FP8 `linear` use.
    #[cfg(all(feature = "cuda", target_os = "linux"))]
    fp8_weights: HashMap<(u64, u64), Fp8Weight>,
    /// cuBLASLt desc/layout cache keyed by `(rows, out_features,
    /// in_features)`; destroyed in `Drop` before the handle.
    #[cfg(all(feature = "cuda", target_os = "linux"))]
    lt_cache: HashMap<(u32, u32, u32), LtCached>,
    /// Opt-in runtime weight quantization for `linear` at rows >= 16:
    /// bf16 weights are quantized to FP8 e4m3 on first use and the
    /// `cuBLASLt` scaled path replaces bf16 cuBLAS (~1.9x weight-bandwidth
    /// bound shapes on `sm_89`). Default off; accuracy-changing.
    #[cfg(all(feature = "cuda", target_os = "linux"))]
    fp8_quantize: bool,
    layout: StateLayout,
}

/// Cached cuBLASLt desc + layouts for one `(rows, N, K)` FP8 shape.
/// Creating these per GEMM costs ~100 us of host time each (measured:
/// 301/step at 37.6 ms/step); only the scale-pointer attributes change
/// per call, so they are re-set on the cached desc at exec.
#[cfg(all(feature = "cuda", target_os = "linux"))]
struct LtCached {
    desc: usize,
    lay_a: usize,
    lay_b: usize,
    lay_c: usize,
}

/// FP8 e4m3 copy of one bf16 weight plus its per-output-channel f32 scales.
/// Populated lazily by the quantize launch enqueued at first FP8 use.
#[cfg(all(feature = "cuda", target_os = "linux"))]
struct Fp8Weight {
    data: CudaSlice<u8>,
    scales: CudaSlice<u8>,
}

/// Destroy every captured CUDA graph exec. Runs before fields drop, while the
/// context `Arc` is still alive in `self`; best-effort (errors ignored at teardown).
#[cfg(all(feature = "cuda", target_os = "linux"))]
impl Drop for CudaGpuOps {
    fn drop(&mut self) {
        // A failed launch can leave an earlier prefix in flight. Attempt
        // retirement before tearing down vendor handles; never report a
        // successful step or permit reuse on this path.
        if self.active_step.is_some() {
            let _ = self.stream.synchronize();
        }
        if self.graphs.is_empty()
            && self.timing_events.is_empty()
            && self.cublas.is_none()
            && self.cublaslt.is_none()
        {
            return;
        }
        let _ = self.ctx.bind_to_thread();
        {
            use cudarc::cublaslt::sys as ltsys;
            for cached in self.lt_cache.values() {
                let _ = unsafe {
                    ltsys::cublasLtMatrixLayoutDestroy(
                        cached.lay_a as ltsys::cublasLtMatrixLayout_t,
                    )
                };
                let _ = unsafe {
                    ltsys::cublasLtMatrixLayoutDestroy(
                        cached.lay_b as ltsys::cublasLtMatrixLayout_t,
                    )
                };
                let _ = unsafe {
                    ltsys::cublasLtMatrixLayoutDestroy(
                        cached.lay_c as ltsys::cublasLtMatrixLayout_t,
                    )
                };
                let _ = unsafe {
                    ltsys::cublasLtMatmulDescDestroy(cached.desc as ltsys::cublasLtMatmulDesc_t)
                };
            }
        }
        if let Some(handle) = self.cublaslt {
            // SAFETY: handle created by this backend in `new` and used nowhere else.
            unsafe {
                cudarc::cublaslt::sys::cublasLtDestroy(
                    handle as cudarc::cublaslt::sys::cublasLtHandle_t,
                );
            }
        }
        if let Some(handle) = self.cublas {
            // SAFETY: handle created by this backend in `new` and used nowhere else.
            unsafe {
                cudarc::cublas::sys::cublasDestroy_v2(
                    handle as cudarc::cublas::sys::cublasHandle_t,
                );
            }
        }
        for &exec in self.graphs.values() {
            // SAFETY: handles were instantiated by this backend and are used nowhere else.
            unsafe {
                cudarc::driver::sys::cuGraphExecDestroy(exec as cudarc::driver::sys::CUgraphExec);
            }
        }
        for &ev in &self.timing_events {
            // SAFETY: handles were created by this backend and are used nowhere else.
            unsafe {
                cudarc::driver::sys::cuEventDestroy_v2(ev as cudarc::driver::sys::CUevent);
            }
        }
    }
}

impl CudaGpuOps {
    #[cfg(all(feature = "cuda", target_os = "linux"))]
    fn check_merge_buffers(
        &self,
        m: &ribn_core::ops::RmsMerge<'_>,
        rows: usize,
        stride: usize,
        width: usize,
    ) -> Result<()> {
        // Blocks are independent. In-place updates require identical row
        // layouts: a compact store could clobber a later strided input.
        let range = |buf, cols| -> Result<std::ops::Range<usize>> {
            let BufferRef::Scratch(slice) = buf else {
                return Err(RibnError::InvalidArgument(
                    "RMS merge requires scratch activations".into(),
                ));
            };
            let bytes = rows * cols * 4;
            if slice.len < bytes || slice.offset.saturating_add(bytes) > self.scratch.used() {
                return Err(RibnError::InvalidArgument("short RMS merge buffer".into()));
            }
            Ok(slice.offset..slice.offset + bytes)
        };
        let src = range(m.x.buffer, stride)?;
        let residual = range(m.skip.buffer, stride)?;
        let output = range(m.out.buffer, width)?;
        let overlaps = |a: &std::ops::Range<usize>, b: &std::ops::Range<usize>| {
            a.start < b.end && b.start < a.end
        };
        if overlaps(&output, &src)
            || (overlaps(&output, &residual)
                && (output != residual || m.skip_scale.to_bits() != 1.0f32.to_bits()))
        {
            return Err(RibnError::InvalidArgument(
                "overlapping RMS merge output".into(),
            ));
        }
        if let Some((_, dst)) = m.next {
            let target = range(dst.buffer, width)?;
            if overlaps(&target, &residual)
                || overlaps(&target, &output)
                || (overlaps(&target, &src) && target != src)
            {
                return Err(RibnError::InvalidArgument(
                    "overlapping RMS merge next output".into(),
                ));
            }
        }
        Ok(())
    }

    /// Push one `linear_gemv_b<bucket>` launch per ≤32-row chunk covering
    /// `rows` decode rows (see the dispatch note in [`linear`](Self::linear)).
    #[allow(clippy::too_many_arguments)]
    fn push_batched_linear(
        &mut self,
        x_pair: (u64, u64),
        x_elem: u64,
        w_pair: (u64, u64),
        out_pair: (u64, u64),
        out_elem: u64,
        rows: usize,
        out_features: usize,
        in_features: usize,
        w_dtype: DType,
    ) -> Result<()> {
        let mut start = 0;
        while start < rows {
            let chunk = (rows - start).min(32);
            let kernel = if chunk <= 2 {
                "linear_gemv_b2"
            } else if chunk <= 4 {
                "linear_gemv_b4"
            } else if chunk <= 8 {
                "linear_gemv_b8"
            } else if chunk <= 16 {
                "linear_gemv_b16"
            } else {
                "linear_gemv_b32"
            };
            let base = self.stage_struct(&LinearMeta {
                rows: chunk as u32,
                out_features: out_features as u32,
                in_features: in_features as u32,
                w_dtype: dtype_tag(w_dtype)?,
            })?;
            self.push(
                kernel,
                (dim1(out_features), 1, 1),
                (32, 1, 1),
                [
                    ptr_arg((
                        x_pair.0,
                        x_pair.1 + start as u64 * in_features as u64 * x_elem,
                    )),
                    ptr_arg(w_pair),
                    ptr_arg((
                        out_pair.0,
                        out_pair.1 + start as u64 * out_features as u64 * out_elem,
                    )),
                    self.meta_ptr_arg(base),
                ],
            )?;
            start += chunk;
        }
        Ok(())
    }

    /// Create the backend over a `scratch_bytes` host arena and `kv_pages` 64 KiB device pages.
    ///
    /// # Errors
    /// Propagates scratch validation failures; on Linux + `cuda` also cubin/context/allocation
    /// failures and missing kernel symbols. On every other configuration this always fails
    /// with [`RibnError::Execution`] (CUDA device unavailable).
    #[allow(clippy::too_many_lines)]
    pub fn new(layout: StateLayout, scratch_bytes: usize, kv_pages: u32) -> Result<Self> {
        #[cfg(all(feature = "cuda", target_os = "linux"))]
        {
            use cudarc::driver::sys;
            let kernels = crate::kernels()?;
            // SAFETY: `is_culib_present` only probes the loader for libcuda; it takes no
            // pointers and has no preconditions (same guard as the runner probe).
            if !unsafe { sys::is_culib_present() } {
                return Err(RibnError::Execution(
                    "libcuda is not present on this host; no CUDA device available".into(),
                ));
            }
            let scratch = ScratchArena::new(scratch_bytes, SCRATCH_ALIGN)?;
            let ctx = CudaContext::new(0).map_err(|err| {
                RibnError::Execution(format!("failed to create CUDA context on device 0: {err}"))
            })?;
            // SAFETY: this backend is single-stream and depth-1 synchronous
            // (every drain synchronizes the stream), so cudarc's per-slice
            // event tracking buys nothing: with it on, every `device_ptr`
            // call waits on the slice's write event and records a read event
            // (~9.4k driver calls/step measured under nsys). Disabling it
            // before any allocation keeps all slices event-free; ordering is
            // entirely by this one stream's program order, which is the
            // manual-management contract `disable_event_tracking` requires.
            unsafe { ctx.disable_event_tracking() };
            // A real non-blocking stream, not cudarc's legacy default stream:
            // CUDA-graph capture rejects the legacy stream, which would silently
            // disable graphing for the backend's lifetime.
            let stream = ctx.new_stream().map_err(|err| {
                RibnError::Execution(format!("failed to create CUDA stream: {err}"))
            })?;
            let module = ctx.load_module(kernels).map_err(|err| {
                RibnError::Execution(format!("failed to load embedded CUDA module: {err}"))
            })?;
            let mut functions = HashMap::with_capacity(KERNELS.len());
            for &kernel in &KERNELS {
                let function = module.load_function(kernel).map_err(|err| {
                    RibnError::Execution(format!("cubin is missing kernel {kernel}: {err}"))
                })?;
                functions.insert(kernel, function);
            }
            let scratch_dev: CudaSlice<u8> =
                stream.alloc_zeros(scratch_bytes.max(1)).map_err(|err| {
                    RibnError::Execution(format!(
                        "failed to allocate {scratch_bytes} scratch bytes: {err}"
                    ))
                })?;
            let kv_bytes = (u64::from(kv_pages) * PAGE_SIZE_64K as u64) as usize;
            let kv_dev: CudaSlice<u8> = stream.alloc_zeros(kv_bytes.max(1)).map_err(|err| {
                RibnError::Execution(format!("failed to allocate {kv_bytes} KV bytes: {err}"))
            })?;
            let meta_dev: CudaSlice<u8> = stream.alloc_zeros(META_CAPACITY).map_err(|err| {
                RibnError::Execution(format!(
                    "failed to allocate {META_CAPACITY} meta bytes: {err}"
                ))
            })?;
            let blas_x_bf16: CudaSlice<u8> =
                stream.alloc_zeros(BLAS_X_STAGING_BYTES).map_err(|err| {
                    RibnError::Execution(format!(
                        "failed to allocate {BLAS_X_STAGING_BYTES} cuBLAS staging bytes: {err}"
                    ))
                })?;
            let blas_x_fp8: CudaSlice<u8> =
                stream.alloc_zeros(BLAS_X_STAGING_BYTES).map_err(|err| {
                    RibnError::Execution(format!(
                        "failed to allocate {BLAS_X_STAGING_BYTES} FP8 staging bytes: {err}"
                    ))
                })?;
            let blas_act_scales: CudaSlice<u8> =
                stream.alloc_zeros(FP8_ACT_SCALES_ROWS * 4).map_err(|err| {
                    RibnError::Execution(format!(
                        "failed to allocate FP8 activation-scale bytes: {err}"
                    ))
                })?;
            let blas_fp8_one: CudaSlice<u8> =
                stream.clone_htod(&1.0f32.to_le_bytes()).map_err(|err| {
                    RibnError::Execution(format!("failed to allocate FP8 unit scale: {err}"))
                })?;
            let blas_workspace: Option<CudaSlice<u8>> =
                stream.alloc_zeros(BLAS_WORKSPACE_BYTES).ok();
            let sdpa_partials: CudaSlice<u8> =
                stream.alloc_zeros(SDPA_PARTIALS_BYTES).map_err(|err| {
                    RibnError::Execution(format!(
                        "failed to allocate {SDPA_PARTIALS_BYTES} sdpa partial bytes: {err}"
                    ))
                })?;
            let argmax_partials: CudaSlice<u8> =
                stream.alloc_zeros(ARGMAX_PARTIALS_BYTES).map_err(|err| {
                    RibnError::Execution(format!(
                        "failed to allocate {ARGMAX_PARTIALS_BYTES} argmax partial bytes: {err}"
                    ))
                })?;
            Ok(Self {
                ctx,
                stream: stream.clone(),
                module,
                functions,
                scratch,
                scratch_dev,
                weights: HashMap::new(),
                next_weight_id: 1,
                kv_dev,
                sdpa_partials,
                argmax_partials,
                meta_host: Vec::new(),
                meta_dev,
                blas_x_bf16,
                pending: Vec::new(),
                active_step: None,
                graphs: HashMap::new(),
                graph_order: VecDeque::new(),
                graphs_disabled: std::env::var_os("RIBN_NO_CUDA_GRAPHS").is_some(),
                step_timing: std::env::var_os("RIBN_STEP_TIMING").is_some(),
                timing_events: Vec::new(),
                timing_steps: 0,
                timing_host_ns: 0,
                timing_sync_ns: 0,
                timing_kernels: HashMap::new(),
                cublas: {
                    use cudarc::cublas::sys as cbsys;
                    let mut handle: cbsys::cublasHandle_t = std::ptr::null_mut();
                    // SAFETY: out-param only; failure just disables the vendor path.
                    let st = unsafe { cbsys::cublasCreate_v2(std::ptr::from_mut(&mut handle)) };
                    if st == cbsys::cublasStatus_t::CUBLAS_STATUS_SUCCESS && !handle.is_null() {
                        // SAFETY: fresh handle bound to this backend's stream for its life.
                        let sst = unsafe {
                            cbsys::cublasSetStream_v2(
                                handle,
                                stream.clone().cu_stream().cast::<cbsys::CUstream_st>(),
                            )
                        };
                        if sst == cbsys::cublasStatus_t::CUBLAS_STATUS_SUCCESS {
                            if let Some(ws) = &blas_workspace {
                                let ptr = device_ptr_of(ws, &stream.clone());
                                // SAFETY: workspace buffer owned by this backend,
                                // sized BLAS_WORKSPACE_BYTES; failure is tolerated
                                // (the hand-kernel fallback covers refusals).
                                unsafe {
                                    cbsys::cublasSetWorkspace_v2(
                                        handle,
                                        ptr as *mut std::ffi::c_void,
                                        BLAS_WORKSPACE_BYTES,
                                    );
                                }
                            }
                            Some(handle as usize)
                        } else {
                            unsafe { cbsys::cublasDestroy_v2(handle) };
                            None
                        }
                    } else {
                        None
                    }
                },
                blas_workspace,
                cublaslt: {
                    use cudarc::cublaslt::sys as ltsys;
                    let mut handle: ltsys::cublasLtHandle_t = std::ptr::null_mut();
                    // SAFETY: out-param only; failure just disables the FP8 vendor path.
                    let st = unsafe { ltsys::cublasLtCreate(std::ptr::from_mut(&mut handle)) };
                    if st == ltsys::cublasStatus_t::CUBLAS_STATUS_SUCCESS && !handle.is_null() {
                        Some(handle as usize)
                    } else {
                        None
                    }
                },
                blas_x_fp8,
                blas_act_scales,
                blas_fp8_one,
                fp8_weights: HashMap::new(),
                lt_cache: HashMap::new(),
                fp8_quantize: false,
                layout,
            })
        }
        #[cfg(not(all(feature = "cuda", target_os = "linux")))]
        {
            let _ = (layout, scratch_bytes, kv_pages);
            Err(unavailable())
        }
    }

    /// Register a raw weight payload as a device buffer under a fresh external id.
    ///
    /// # Errors
    /// Propagates device allocation/copy failures; unavailable off Linux + `cuda`.
    pub fn register_weight(&mut self, bytes: &[u8]) -> Result<u64> {
        #[cfg(all(feature = "cuda", target_os = "linux"))]
        {
            let buffer: CudaSlice<u8> = self.stream.clone_htod(bytes).map_err(|err| {
                RibnError::Execution(format!(
                    "failed to copy {} weight bytes to device: {err}",
                    bytes.len()
                ))
            })?;
            let id = self.next_weight_id;
            self.next_weight_id = self.next_weight_id.saturating_add(1);
            self.weights.insert(id, buffer);
            Ok(id)
        }
        #[cfg(not(all(feature = "cuda", target_os = "linux")))]
        {
            let _ = bytes;
            Err(unavailable())
        }
    }

    /// Enable or disable opt-in runtime FP8 weight quantization for
    /// `linear` (see `fp8_quantize`). Accuracy-changing; default off.
    pub fn set_fp8_quantize(&mut self, enabled: bool) {
        #[cfg(all(feature = "cuda", target_os = "linux"))]
        {
            self.fp8_quantize = enabled;
        }
        #[cfg(not(all(feature = "cuda", target_os = "linux")))]
        {
            let _ = enabled;
        }
    }

    /// Borrow the encoded-but-unsubmitted launches (tests and future overlap paths).
    #[must_use]
    pub fn pending(&self) -> &[PendingLaunch] {
        &self.pending
    }

    /// Read a [`TensorView`] back as exact `f32` values from its device buffer.
    ///
    /// # Errors
    /// Propagates unknown-buffer and out-of-range failures.
    pub fn read_f32(&self, view: &TensorView) -> Result<Vec<f32>> {
        #[cfg(all(feature = "cuda", target_os = "linux"))]
        {
            let count = numel(&view.shape);
            let needed = count.saturating_mul(view.dtype.byte_size());
            let src = self.copy_to_host(&view.buffer, 0, needed)?;
            let mut out = Vec::with_capacity(count);
            match view.dtype {
                DType::Fp32 => {
                    for &chunk in src.as_chunks::<4>().0 {
                        out.push(f32::from_le_bytes(chunk));
                    }
                }
                DType::Bf16 => {
                    for &chunk in src.as_chunks::<2>().0 {
                        out.push(bf16_to_f32(u16::from_le_bytes(chunk)));
                    }
                }
                DType::Fp16 => {
                    for &chunk in src.as_chunks::<2>().0 {
                        out.push(fp16_to_f32(u16::from_le_bytes(chunk)));
                    }
                }
                DType::Fp8E4M3 => {
                    for &byte in &src {
                        out.push(fp8_e4m3_to_f32(byte));
                    }
                }
                DType::Fp8E5M2 => {
                    for &byte in &src {
                        out.push(fp8_e5m2_to_f32(byte));
                    }
                }
            }
            Ok(out)
        }
        #[cfg(not(all(feature = "cuda", target_os = "linux")))]
        {
            let _ = view;
            Err(unavailable())
        }
    }

    /// Read `count` device `u32` values from `buffer` (e.g. `sample_greedy` token ids).
    ///
    /// # Errors
    /// Propagates unknown-buffer and out-of-range failures.
    pub fn read_u32s(&self, buffer: &BufferRef, count: usize) -> Result<Vec<u32>> {
        #[cfg(all(feature = "cuda", target_os = "linux"))]
        {
            let src = self.copy_to_host(buffer, 0, count.saturating_mul(4))?;
            Ok(src
                .as_chunks::<4>()
                .0
                .iter()
                .map(|chunk| u32::from_le_bytes(*chunk))
                .collect())
        }
        #[cfg(not(all(feature = "cuda", target_os = "linux")))]
        {
            let _ = (buffer, count);
            Err(unavailable())
        }
    }

    /// Read raw KV-arena bytes (parity debugging; serving paths never call this).
    pub fn read_kv_bytes(&self, offset: usize, len: usize) -> Result<Vec<u8>> {
        #[cfg(all(feature = "cuda", target_os = "linux"))]
        {
            use cudarc::driver::sys;
            if offset.saturating_add(len) > self.kv_dev.len() {
                return Err(RibnError::InvalidArgument(
                    "KV readback out of bounds".into(),
                ));
            }
            let mut dst = vec![0u8; len];
            if len > 0 {
                self.stream.synchronize().map_err(|err| {
                    RibnError::Execution(format!("failed to synchronize stream before read: {err}"))
                })?;
                // SAFETY: `dst` holds exactly `len` bytes and the offset/length were
                // bounds-checked against the arena above; the synchronous copy
                // completes before `dst` is read.
                let result = unsafe {
                    sys::cuMemcpyDtoH_v2(
                        dst.as_mut_ptr().cast(),
                        device_ptr_of(&self.kv_dev, &self.stream).saturating_add(offset as u64),
                        len,
                    )
                };
                check_result(result, "KV DtoH copy")?;
            }
            Ok(dst)
        }
        #[cfg(not(all(feature = "cuda", target_os = "linux")))]
        {
            let _ = (offset, len);
            Err(unavailable())
        }
    }

    /// Synchronously copy `needed` bytes from `buffer` starting at byte `offset` into a
    /// fresh host vec, after synchronizing the stream.
    #[cfg_attr(
        not(all(feature = "cuda", target_os = "linux")),
        allow(clippy::unused_self, dead_code)
    )]
    fn copy_to_host(&self, buffer: &BufferRef, offset: usize, needed: usize) -> Result<Vec<u8>> {
        #[cfg(all(feature = "cuda", target_os = "linux"))]
        {
            use cudarc::driver::sys;
            let (base, rel) = self.resolve(buffer)?;
            let start = (rel as usize).saturating_add(offset);
            let buffer_len = match buffer {
                BufferRef::Scratch(_) => self.scratch.capacity(),
                BufferRef::External(id) => self.weights.get(id).map_or(0, CudaSlice::len),
            };
            if start.saturating_add(needed) > buffer_len {
                return Err(RibnError::InvalidArgument(format!(
                    "copy needs {needed} bytes at offset {start}, buffer holds {buffer_len}"
                )));
            }
            let mut src = vec![0u8; needed];
            if needed > 0 {
                self.stream.synchronize().map_err(|err| {
                    RibnError::Execution(format!("failed to synchronize stream before read: {err}"))
                })?;
                // SAFETY: `src` holds exactly `needed` bytes and `base + start` was bounds
                // checked against the owning buffer above; the synchronous copy completes
                // before `src` is read.
                let result = unsafe {
                    sys::cuMemcpyDtoH_v2(
                        src.as_mut_ptr().cast(),
                        base.saturating_add(start as u64),
                        needed,
                    )
                };
                check_result(result, "DtoH copy")?;
            }
            Ok(src)
        }
        #[cfg(not(all(feature = "cuda", target_os = "linux")))]
        {
            let _ = (buffer, offset, needed);
            Err(unavailable())
        }
    }

    /// Resolve a buffer reference to `(device_base_ptr, byte_offset)`.
    #[cfg_attr(
        not(all(feature = "cuda", target_os = "linux")),
        allow(clippy::unused_self)
    )]
    fn resolve(&self, r: &BufferRef) -> Result<(u64, u64)> {
        #[cfg(all(feature = "cuda", target_os = "linux"))]
        {
            match r {
                BufferRef::Scratch(slice) => Ok((
                    device_ptr_of(&self.scratch_dev, &self.stream),
                    slice.offset as u64,
                )),
                BufferRef::External(id) => self
                    .weights
                    .get(id)
                    .map(|buffer| (device_ptr_of(buffer, &self.stream), 0))
                    .ok_or_else(|| RibnError::NotFound(format!("external buffer {id} not found"))),
            }
        }
        #[cfg(not(all(feature = "cuda", target_os = "linux")))]
        {
            let _ = r;
            Err(unavailable())
        }
    }

    fn weight_parts(&self, weight: &WeightView) -> Result<(u64, u64, DType)> {
        let dtype = match weight.format {
            WeightFormat::Dense(dtype) => dtype,
            other => {
                return Err(RibnError::TensorFormat(format!(
                    "CUDA kernels require dense weights, got {other:?}"
                )));
            }
        };
        let (buffer, offset) = self.resolve(&weight.buffer)?;
        Ok((buffer, offset, dtype))
    }

    /// Device pointer argument for the shared meta region at byte `off`.
    #[cfg_attr(
        not(all(feature = "cuda", target_os = "linux")),
        allow(clippy::unused_self)
    )]
    fn meta_ptr_arg(&self, off: u64) -> KernelPtr {
        #[cfg(all(feature = "cuda", target_os = "linux"))]
        {
            KernelPtr(device_ptr_of(&self.meta_dev, &self.stream).saturating_add(off))
        }
        #[cfg(not(all(feature = "cuda", target_os = "linux")))]
        {
            // Unreachable in practice: no instance can be constructed off Linux + `cuda`.
            KernelPtr(off)
        }
    }

    /// Base device pointer of the persistent split-K partials buffer, plus `extra` bytes.
    #[cfg(all(feature = "cuda", target_os = "linux"))]
    fn sdpa_partials_ptr_arg(&self, extra: u64) -> KernelPtr {
        KernelPtr(device_ptr_of(&self.sdpa_partials, &self.stream).saturating_add(extra))
    }

    /// Base device pointer of the persistent split-argmax partials buffer.
    #[cfg(all(feature = "cuda", target_os = "linux"))]
    fn argmax_partials_ptr_arg(&self) -> KernelPtr {
        KernelPtr(device_ptr_of(&self.argmax_partials, &self.stream))
    }

    /// Device pointer argument for the base of the unified KV/state arena.
    #[cfg_attr(
        not(all(feature = "cuda", target_os = "linux")),
        allow(clippy::unused_self)
    )]
    fn kv_ptr_arg(&self) -> KernelPtr {
        #[cfg(all(feature = "cuda", target_os = "linux"))]
        {
            KernelPtr(device_ptr_of(&self.kv_dev, &self.stream))
        }
        #[cfg(not(all(feature = "cuda", target_os = "linux")))]
        {
            KernelPtr(0)
        }
    }

    /// Resolve a KV slot to `(dtype, group_bytes_per_token, slot_off)`.
    ///
    /// Slots sharing `(window, prefix_cacheable)` pack their per-token footprints into one
    /// physical page group, so the per-token stride is the group's summed footprint and the
    /// slot lives at its cumulative byte offset among its group's preceding members (in
    /// `layout.slots` order).
    fn kv_slot(&self, slot: StateSlotId) -> Result<(DType, usize, usize)> {
        let spec = self
            .layout
            .get(slot)
            .ok_or_else(|| RibnError::NotFound(format!("unknown state slot {slot:?}")))?;
        let dtype = match spec {
            StateSlotSpec::KvCache { dtype, .. } => *dtype,
            _ => {
                return Err(RibnError::InvalidConfig(format!(
                    "state slot {slot:?} is not a KV cache slot"
                )));
            }
        };
        if spec.kv_bytes_per_token().is_none() {
            return Err(RibnError::InvalidConfig(
                "KV slot reports no byte footprint".into(),
            ));
        }
        let group = self
            .layout
            .kv_groups(PAGE_SIZE_64K)
            .into_iter()
            .find(|g| g.slots.contains(&slot))
            .ok_or_else(|| {
                RibnError::InvalidConfig(format!("state slot {slot:?} has no KV group"))
            })?;
        let slot_off = group
            .slots
            .iter()
            .take_while(|s| **s != slot)
            .map(|s| {
                self.layout
                    .get(*s)
                    .and_then(StateSlotSpec::kv_bytes_per_token)
                    .unwrap_or(0)
            })
            .sum();
        Ok((dtype, group.bytes_per_token, slot_off))
    }

    fn require_recurrent_slot(&self, slot: StateSlotId) -> Result<()> {
        match self.layout.get(slot) {
            Some(StateSlotSpec::Recurrent { .. }) => Ok(()),
            _ => Err(RibnError::InvalidConfig(format!(
                "state slot {slot:?} is not a recurrent slot"
            ))),
        }
    }

    // -- meta staging -------------------------------------------------------

    fn alloc_meta(&mut self, bytes: usize) -> Result<u64> {
        let aligned = self.meta_host.len().next_multiple_of(META_ALIGN);
        let end = aligned
            .checked_add(bytes)
            .ok_or_else(|| RibnError::OutOfMemory("meta region offset overflow".into()))?;
        if end > META_CAPACITY {
            return Err(RibnError::OutOfMemory(format!(
                "meta region exhausted: {end} bytes needed, capacity {META_CAPACITY}"
            )));
        }
        self.meta_host.resize(end, 0);
        Ok(aligned as u64)
    }

    #[cfg_attr(
        not(all(feature = "cuda", target_os = "linux")),
        allow(clippy::unused_self)
    )]
    fn write_struct<T>(&mut self, off: u64, value: &T) {
        #[cfg(all(feature = "cuda", target_os = "linux"))]
        {
            // SAFETY: `alloc_meta` reserved `size_of::<T>()` zeroed bytes at `off`, and `T` is
            // `repr(C)` + `Copy`, so a raw byte copy is the exact struct image.
            unsafe {
                std::ptr::copy_nonoverlapping(
                    std::ptr::from_ref(value).cast::<u8>(),
                    self.meta_host.as_mut_ptr().add(off as usize),
                    size_of::<T>(),
                );
            }
        }
        #[cfg(not(all(feature = "cuda", target_os = "linux")))]
        {
            // Unreachable in practice: no instance can be constructed off Linux + `cuda`.
            let _ = (off, value);
        }
    }

    #[cfg_attr(
        not(all(feature = "cuda", target_os = "linux")),
        allow(clippy::unused_self)
    )]
    fn write_u32s(&mut self, off: u64, values: &[u32]) {
        #[cfg(all(feature = "cuda", target_os = "linux"))]
        {
            // SAFETY: `alloc_meta` reserved `values.len() * size_of::<u32>()` bytes at `off`.
            unsafe {
                std::ptr::copy_nonoverlapping(
                    values.as_ptr().cast::<u8>(),
                    self.meta_host.as_mut_ptr().add(off as usize),
                    size_of_val(values),
                );
            }
        }
        #[cfg(not(all(feature = "cuda", target_os = "linux")))]
        {
            let _ = (off, values);
        }
    }

    fn stage_struct<T: Copy>(&mut self, value: &T) -> Result<u64> {
        let off = self.alloc_meta(size_of::<T>())?;
        self.write_struct(off, value);
        Ok(off)
    }

    fn stage_u32s(&mut self, values: &[u32]) -> Result<u64> {
        let off = self.alloc_meta(size_of_val(values))?;
        self.write_u32s(off, values);
        Ok(off)
    }

    /// Stage a metadata struct and return its byte offset (see module docs).
    ///
    /// # Errors
    /// Returns `OutOfMemory` when the per-step meta capacity is exhausted.
    pub fn stage_meta<T: Copy>(&mut self, value: &T) -> Result<u64> {
        self.stage_struct(value)
    }

    #[cfg_attr(
        not(all(feature = "cuda", target_os = "linux")),
        allow(clippy::unnecessary_wraps)
    )]
    fn push<const N: usize>(
        &mut self,
        name: &'static str,
        grid: (u32, u32, u32),
        block: (u32, u32, u32),
        args: [KernelPtr; N],
    ) -> Result<()> {
        const {
            assert!(N <= MAX_KERNEL_ARGS);
        }
        let mut slots = [KernelPtr::default(); MAX_KERNEL_ARGS];
        slots[..N].copy_from_slice(&args);
        #[cfg(all(feature = "cuda", target_os = "linux"))]
        let function = self
            .functions
            .get(name)
            .cloned()
            .ok_or_else(|| RibnError::Execution(format!("kernel {name} is missing")))?;
        self.pending.push(PendingLaunch {
            #[cfg(all(feature = "cuda", target_os = "linux"))]
            function: Some(function),
            name,
            grid,
            block,
            kind: LaunchKind::Kernel {
                args: slots,
                count: N,
            },
        });
        Ok(())
    }

    // -- step lifecycle ----------------------------------------------------

    // Only the runner may open and settle a step. Leave it open on any
    // failure, including failed encoding after queuing FP8 initialization.
    pub(crate) fn begin_step(&mut self, step_id: u64) -> Result<()> {
        if let Some(previous) = self.active_step {
            return Err(RibnError::Execution(format!(
                "CUDA runner has an unsettled step {previous}"
            )));
        }
        self.active_step = Some(step_id);
        self.scratch.reset();
        self.meta_host.clear();
        self.pending.clear();
        Ok(())
    }

    pub(crate) fn finish_step(&mut self) {
        self.active_step = None;
    }

    /// Peak scratch usage across steps, in bytes.
    #[must_use]
    pub fn scratch_high_water_mark(&self) -> usize {
        self.scratch.high_water_mark()
    }

    /// Number of captured CUDA graphs currently cached (0 when graphing is disabled
    /// or off Linux/`cuda`).
    #[must_use]
    pub fn graph_count(&self) -> usize {
        #[cfg(all(feature = "cuda", target_os = "linux"))]
        {
            self.graphs.len()
        }
        #[cfg(not(all(feature = "cuda", target_os = "linux")))]
        {
            0
        }
    }

    /// Copy the staged meta and host-written scratch ranges to the device.
    ///
    /// Only the slices the host wrote via `bytes_mut` this step are copied —
    /// typically token ids/positions (tens of bytes/token), not the multi-MiB
    /// high-water mark. Kernel-produced device ranges are never overwritten by
    /// stale host bytes. The first step uses the same path: device scratch is
    /// zero-initialized at construction (`alloc_zeros`), so ranges the host
    /// did not write already hold the intended initial contents. (An earlier
    /// version additionally copied the full high-water mark on the first step
    /// through the legacy default stream; that copy corrupted the first
    /// direct-launch step — see `cold_start_parity`.)
    ///
    /// Uses synchronous `cuMemcpyHtoD_v2` copies in this slice: they complete before this
    /// returns, so host staging may be reused immediately afterwards. (Same-stream async
    /// copies would also order correctly before [`Self::drain_pending`]; synchronous copies
    /// keep the pageable-host lifetime rules trivially satisfied.)
    ///
    /// # Errors
    /// Propagates scratch range and device copy failures.
    pub(crate) fn sync_scratch(&mut self) -> Result<()> {
        debug_assert!(self.active_step.is_some());
        #[cfg(all(feature = "cuda", target_os = "linux"))]
        {
            use cudarc::driver::sys;
            self.ctx.bind_to_thread().map_err(|err| {
                RibnError::Execution(format!("failed to bind CUDA context: {err}"))
            })?;
            if !self.meta_host.is_empty() {
                let meta_base = device_ptr_of(&self.meta_dev, &self.stream);
                // SAFETY: `meta_host` holds the staged bytes and `meta_dev` holds
                // `META_CAPACITY >= meta_host.len()` device bytes at offset 0.
                let result = unsafe {
                    sys::cuMemcpyHtoD_v2(
                        meta_base,
                        self.meta_host.as_ptr().cast(),
                        self.meta_host.len(),
                    )
                };
                check_result(result, "HtoD copy of staged meta")?;
            }
            let scratch_base = device_ptr_of(&self.scratch_dev, &self.stream);
            let dirty = self.scratch.take_dirty_slices();
            for slice in dirty {
                if slice.len == 0 {
                    continue;
                }
                let bytes = self.scratch.bytes(slice)?;
                // SAFETY: `scratch_dev` holds `scratch.capacity()` device bytes and `slice`
                // was validated against the arena when allocated (`bytes` above).
                let result = unsafe {
                    sys::cuMemcpyHtoD_v2(
                        scratch_base + slice.offset as u64,
                        bytes.as_ptr().cast(),
                        slice.len,
                    )
                };
                check_result(
                    result,
                    format_args!("HtoD copy of scratch slice at {}", slice.offset),
                )?;
            }
            Ok(())
        }
        #[cfg(not(all(feature = "cuda", target_os = "linux")))]
        {
            Err(unavailable())
        }
    }

    /// Hash of a pending launch sequence (kernel, grid, block, every argument): the
    /// CUDA-graph cache key. Identical sequences replay bit-identically; any shape or
    /// pointer change takes the capture-or-launch path instead of a stale graph.
    #[cfg(all(feature = "cuda", target_os = "linux"))]
    fn launch_signature(pending: &[PendingLaunch]) -> u64 {
        use std::hash::{Hash, Hasher};
        let mut hasher = std::collections::hash_map::DefaultHasher::new();
        pending.len().hash(&mut hasher);
        for launch in pending {
            launch.name.hash(&mut hasher);
            let LaunchKind::Kernel { args, count } = &launch.kind else {
                unreachable!("vendor launches bypass graph capture");
            };
            launch.grid.hash(&mut hasher);
            launch.block.hash(&mut hasher);
            args[..*count].hash(&mut hasher);
        }
        hasher.finish()
    }

    /// A drain reads elapsed times only after its final sync. Each launch
    /// therefore owns two distinct events until then, even past 2,048
    /// launches. Grow before submitting any work and reuse on later drains.
    #[cfg(all(feature = "cuda", target_os = "linux"))]
    fn prepare_timing_events(&mut self, launches: usize) -> Result<()> {
        use cudarc::driver::sys;
        let needed = launches
            .checked_mul(2)
            .ok_or_else(|| RibnError::OutOfMemory("CUDA timing event count overflow".into()))?;
        while self.timing_events.len() < needed {
            let mut ev: sys::CUevent = std::ptr::null_mut();
            // SAFETY: the caller bound the context. Store each created
            // event immediately so Drop also handles partial allocation.
            check_result(
                unsafe { sys::cuEventCreate(std::ptr::from_mut(&mut ev), 0) },
                "timing event create",
            )?;
            self.timing_events.push(ev as usize);
        }
        Ok(())
    }

    #[cfg(all(feature = "cuda", target_os = "linux"))]
    fn report_step_timing(&self) {
        let steps = f64::from(u32::try_from(self.timing_steps).unwrap_or(u32::MAX)).max(1.0);
        let mut rows: Vec<(&'static str, u64, f32)> = self
            .timing_kernels
            .iter()
            .map(|(name, (count, ms))| (*name, *count, *ms))
            .collect();
        rows.sort_by(|a, b| b.2.partial_cmp(&a.2).unwrap_or(std::cmp::Ordering::Equal));
        let kernel_total: f32 = rows.iter().map(|r| r.2).sum();
        eprintln!(
            "[ribn-timing] steps={} host_launch={:.3}ms/step sync_wait={:.3}ms/step kernel_events={:.3}ms/step",
            self.timing_steps,
            self.timing_host_ns as f64 / 1e6 / steps,
            self.timing_sync_ns as f64 / 1e6 / steps,
            kernel_total / steps as f32,
        );
        for (name, count, ms) in rows.iter().take(18) {
            eprintln!(
                "[ribn-timing]   {name} count={:.1}/step {:.3}ms/step",
                *count as f64 / steps,
                ms / steps as f32,
            );
        }
    }

    /// Queue a cuBLAS GEMM for one `linear` when the vendor path applies;
    /// returns false (leaving the hand kernel path) when it does not: no
    /// handle, unsupported dtypes, unaligned pointers, or i32 overflow.
    #[cfg(all(feature = "cuda", target_os = "linux"))]
    #[allow(clippy::too_many_arguments)]
    fn try_push_blas_gemm(
        &mut self,
        x: (u64, u64),
        w: (u64, u64),
        out: (u64, u64),
        x_dtype: DType,
        out_dtype: DType,
        rows: usize,
        out_features: usize,
        in_features: usize,
        w_dtype: DType,
    ) -> Result<bool> {
        if self.cublas.is_none() || out_dtype != DType::Fp32 {
            return Ok(false);
        }
        let supported = |d: DType| matches!(d, DType::Bf16 | DType::Fp32);
        if !supported(w_dtype) || !supported(x_dtype) {
            return Ok(false);
        }
        // GemmEx rejects mixed bf16xf32 inputs on sm_89. The supported mixes
        // are same-type pairs, plus f32 activations cast to bf16 into staging
        // when weights are bf16 (the production case).
        let needs_cast = x_dtype == DType::Fp32 && w_dtype == DType::Bf16;
        // Keep the b2..b16 GEMV buckets on FP32 activations. Rounding a
        // 16-row E4B prompt to BF16 here perturbs cached state enough to
        // exceed the CPU KL limit on the next single-row decode step.
        if needs_cast && rows <= 16 {
            return Ok(false);
        }
        if x_dtype != w_dtype && !needs_cast {
            return Ok(false);
        }
        // Row tiling for the cast staging buffer: each tile casts at most
        // BLAS_X_STAGING_BYTES of bf16 activations. No-cast shapes (bf16 x
        // bf16, f32 x f32) run as a single GEMM over all rows.
        let tile_rows: usize = if needs_cast {
            let per_row = in_features.saturating_mul(2);
            if per_row == 0 || per_row > BLAS_X_STAGING_BYTES {
                return Ok(false);
            }
            (BLAS_X_STAGING_BYTES / per_row).max(1)
        } else {
            rows.max(1)
        };
        let aligned = |p: (u64, u64)| p.0.wrapping_add(p.1).is_multiple_of(16);
        if !aligned(x) || !aligned(w) || !aligned(out) {
            return Ok(false);
        }
        if rows > i32::MAX as usize
            || out_features > i32::MAX as usize
            || in_features > i32::MAX as usize
        {
            return Ok(false);
        }
        // Pre-stage cast/fallback metadata now: `sync_scratch` uploads the
        // meta region once before drain, so anything staged during drain
        // would never reach the device.
        let mut cast_metas: Vec<u64> = Vec::new();
        if needs_cast {
            let mut done = 0usize;
            while done < rows {
                let t = tile_rows.min(rows - done);
                cast_metas.push(self.stage_struct(&CastMeta {
                    n: (t * in_features) as u32,
                })?);
                done += t;
            }
        }
        let prefill = rows > 64;
        let (fallback0, fallback1) = if prefill {
            (
                self.stage_struct(&LinearMeta {
                    rows: rows as u32,
                    out_features: out_features as u32,
                    in_features: in_features as u32,
                    w_dtype: dtype_tag(w_dtype)?,
                })?,
                None,
            )
        } else {
            let chunk1 = rows.min(32);
            let f0 = self.stage_struct(&LinearMeta {
                rows: chunk1 as u32,
                out_features: out_features as u32,
                in_features: in_features as u32,
                w_dtype: dtype_tag(w_dtype)?,
            })?;
            let f1 = if rows > 32 {
                Some(self.stage_struct(&LinearMeta {
                    rows: (rows - 32) as u32,
                    out_features: out_features as u32,
                    in_features: in_features as u32,
                    w_dtype: dtype_tag(w_dtype)?,
                })?)
            } else {
                None
            };
            (f0, f1)
        };
        self.pending.push(PendingLaunch {
            function: None,
            name: "linear_cublas",
            grid: (1, 1, 1),
            block: (1, 1, 1),
            kind: LaunchKind::BlasGemm {
                x,
                w,
                out,
                rows: rows as u32,
                out_features: out_features as u32,
                in_features: in_features as u32,
                w_dtype,
                x_dtype,
                cast_metas,
                prefill,
                fallback_metas: (fallback0, fallback1),
            },
        });
        Ok(true)
    }

    #[cfg(not(all(feature = "cuda", target_os = "linux")))]
    #[allow(
        clippy::too_many_arguments,
        clippy::unused_self,
        clippy::unnecessary_wraps
    )]
    fn try_push_blas_gemm(
        &mut self,
        _x: (u64, u64),
        _w: (u64, u64),
        _out: (u64, u64),
        _x_dtype: DType,
        _out_dtype: DType,
        _rows: usize,
        _out_features: usize,
        _in_features: usize,
        _w_dtype: DType,
    ) -> Result<bool> {
        Ok(false)
    }

    /// Execute one queued cuBLAS GEMM: `out[rows, N] = x[rows, K] * w[N, K]^T`
    /// with f32 accumulation and output. The row-major buffers viewed as
    /// column-major make the weight the transposed operand (`OP_T` on its
    /// [K, N] view); leading dimensions are the contiguous strides.
    /// Returns `false` when cuBLAS refuses the shape
    /// (`CUBLAS_STATUS_NOT_SUPPORTED`, nothing enqueued) so the caller can
    /// fall back to the hand batched-GEMV kernels at the same stream point.
    #[cfg(all(feature = "cuda", target_os = "linux"))]
    #[allow(clippy::too_many_arguments, clippy::too_many_lines)]
    fn exec_blas_gemm(
        &mut self,
        x_pair: (u64, u64),
        w_pair: (u64, u64),
        out: (u64, u64),
        rows: u32,
        out_features: u32,
        in_features: u32,
        w_dtype: DType,
        x_dtype: DType,
        cast_metas: &[u64],
    ) -> Result<bool> {
        use cudarc::cublas::sys as cbsys;
        use std::ffi::c_void;
        let Some(handle) = self.cublas else {
            return Err(RibnError::Execution(
                "cuBLAS GEMM queued without a handle".into(),
            ));
        };
        let data_type = |dtype: DType| -> Result<cbsys::cudaDataType_t> {
            match dtype {
                DType::Bf16 => Ok(cbsys::cudaDataType_t::CUDA_R_16BF),
                DType::Fp32 => Ok(cbsys::cudaDataType_t::CUDA_R_32F),
                other => Err(RibnError::TensorFormat(format!(
                    "cuBLAS GEMM: unsupported dtype {other:?}"
                ))),
            }
        };
        let alpha: f32 = 1.0;
        let beta: f32 = 0.0;
        // Mixed bf16 x f32 GemmEx is unsupported on sm_89: stage f32
        // activations as bf16, in row tiles bounded by the staging buffer
        // (dispatch pre-staged one CastMeta per tile). No-cast shapes run
        // as a single tile over all rows.
        let needs_cast = x_dtype == DType::Fp32 && w_dtype == DType::Bf16;
        let tile_rows: u32 = if needs_cast {
            ((BLAS_X_STAGING_BYTES / (in_features as usize * 2)).max(1)) as u32
        } else {
            rows.max(1)
        };
        let staging = device_ptr_of(&self.blas_x_bf16, &self.stream);
        let mut tile_start: u32 = 0;
        let mut tile_idx = 0usize;
        while tile_start < rows {
            let trows = tile_rows.min(rows - tile_start);
            let (b_ptr, b_type) = if needs_cast {
                use cudarc::driver::sys as drv;
                let n = trows as usize * in_features as usize;
                let meta = cast_metas.get(tile_idx).ok_or_else(|| {
                    RibnError::Execution("cuBLAS cast queued without cast meta".into())
                })?;
                let KernelPtr(meta_ptr) = self.meta_ptr_arg(*meta);
                let function = self.functions.get("cast_f32_bf16").ok_or_else(|| {
                    RibnError::Execution("kernel cast_f32_bf16 is missing".into())
                })?;
                let x_ptr = x_pair
                    .0
                    .wrapping_add(x_pair.1)
                    .wrapping_add(u64::from(tile_start) * u64::from(in_features) * 4);
                let mut argv: [*mut c_void; 3] = [
                    (&raw const x_ptr).cast_mut().cast(),
                    (&raw const staging).cast_mut().cast(),
                    (&raw const meta_ptr).cast_mut().cast(),
                ];
                let params: *mut *mut c_void = argv.as_mut_ptr();
                let grid_x = (n as u32).div_ceil(256).max(1);
                // SAFETY: tile rows bound the cast to the staging capacity
                // checked at dispatch; the cast reads tile_rows * K f32 from
                // the validated activation buffer at the tile offset.
                let res = unsafe {
                    drv::cuLaunchKernel(
                        function.cu_function(),
                        grid_x,
                        1,
                        1,
                        256,
                        1,
                        1,
                        0,
                        self.stream.cu_stream(),
                        params,
                        std::ptr::null_mut(),
                    )
                };
                check_result(res, "launch of kernel cast_f32_bf16")?;
                (staging, cbsys::cudaDataType_t::CUDA_R_16BF)
            } else {
                (x_pair.0.wrapping_add(x_pair.1), data_type(x_dtype)?)
            };
            let (m, n, k) = (
                out_features.cast_signed(),
                trows.cast_signed(),
                in_features.cast_signed(),
            );
            let c_ptr = out
                .0
                .wrapping_add(out.1)
                .wrapping_add(u64::from(tile_start) * u64::from(out_features) * 4);
            // SAFETY: dispatch validated dtypes, 16B alignment, and i32 ranges;
            // the buffers are owned by this backend and outlive the queued launch;
            // the handle is bound to this backend's stream, preserving launch order.
            let st = unsafe {
                cbsys::cublasGemmEx(
                    handle as cbsys::cublasHandle_t,
                    cbsys::cublasOperation_t::CUBLAS_OP_T,
                    cbsys::cublasOperation_t::CUBLAS_OP_N,
                    m,
                    n,
                    k,
                    (&raw const alpha).cast::<c_void>(),
                    (w_pair.0.wrapping_add(w_pair.1)) as *const c_void,
                    data_type(w_dtype)?,
                    k,
                    b_ptr as *const c_void,
                    b_type,
                    k,
                    (&raw const beta).cast::<c_void>(),
                    c_ptr as *mut c_void,
                    cbsys::cudaDataType_t::CUDA_R_32F,
                    m,
                    cbsys::cublasComputeType_t::CUBLAS_COMPUTE_32F,
                    cbsys::cublasGemmAlgo_t::CUBLAS_GEMM_DEFAULT,
                )
            };
            if st == cbsys::cublasStatus_t::CUBLAS_STATUS_NOT_SUPPORTED {
                return Ok(false);
            }
            if st != cbsys::cublasStatus_t::CUBLAS_STATUS_SUCCESS {
                return Err(RibnError::Execution(format!(
                    "cuBLAS GEMM failed: {st:?} (rows={rows} N={out_features} K={in_features} w={w_dtype:?} x={x_dtype:?} b_type={b_type:?})"
                )));
            }
            tile_start += trows;
            tile_idx += 1;
        }
        Ok(true)
    }

    /// Queue the FP8 scaled-matmul path for one `linear` when it applies
    /// (opt-in quantization enabled, bf16 weights × f32 activations,
    /// activations fit the FP8 staging buffer): lazily enqueues the
    /// one-time weight-quantize kernel on first use of a weight, then the
    /// per-call activation-quantize kernel, then the matmul launch.
    /// Returns false (leaving the bf16 paths) when any gate fails.
    #[cfg(all(feature = "cuda", target_os = "linux"))]
    #[allow(clippy::too_many_arguments, clippy::too_many_lines)]
    fn try_push_blas_lt_fp8(
        &mut self,
        x: (u64, u64),
        w: (u64, u64),
        out: (u64, u64),
        x_dtype: DType,
        out_dtype: DType,
        rows: usize,
        out_features: usize,
        in_features: usize,
        w_dtype: DType,
    ) -> Result<bool> {
        if !self.fp8_quantize || self.cublaslt.is_none() || out_dtype != DType::Fp32 {
            return Ok(false);
        }
        // v1 scope: production bf16 weights with f32 activations. Other
        // dtype pairs keep the bf16 vendor/hand paths unchanged.
        if w_dtype != DType::Bf16 || x_dtype != DType::Fp32 {
            return Ok(false);
        }
        if rows > FP8_ACT_SCALES_ROWS || rows.saturating_mul(in_features) > BLAS_X_STAGING_BYTES {
            return Ok(false);
        }
        let aligned = |p: (u64, u64)| p.0.wrapping_add(p.1).is_multiple_of(16);
        if !aligned(x) || !aligned(w) || !aligned(out) {
            return Ok(false);
        }
        if rows > i32::MAX as usize
            || out_features > i32::MAX as usize
            || in_features > i32::MAX as usize
        {
            return Ok(false);
        }
        // One-time lazy weight quantization, cached by buffer pair. The
        // quantize launch precedes the matmul in the pending sequence, so
        // stream order at drain completes it before first read.
        let w_key = w;
        if !self.fp8_weights.contains_key(&w_key) {
            let n_elems = out_features.saturating_mul(in_features);
            let data: CudaSlice<u8> = self.stream.alloc_zeros(n_elems.max(1)).map_err(|err| {
                RibnError::Execution(format!(
                    "failed to allocate FP8 weight copy ({n_elems} bytes): {err}"
                ))
            })?;
            let scales: CudaSlice<u8> = self
                .stream
                .alloc_zeros(out_features.saturating_mul(4).max(4))
                .map_err(|err| {
                    RibnError::Execution(format!("failed to allocate FP8 weight scales: {err}"))
                })?;
            let data_pair = (device_ptr_of(&data, &self.stream), 0);
            let scales_pair = (device_ptr_of(&scales, &self.stream), 0);
            self.fp8_weights.insert(w_key, Fp8Weight { data, scales });
            let meta = self.stage_struct(&QuantMeta {
                rows: out_features as u32,
                k: in_features as u32,
            })?;
            self.push(
                "quantize_w_fp8",
                (dim1(out_features), 1, 1),
                (256, 1, 1),
                [
                    ptr_arg(w),
                    ptr_arg(data_pair),
                    ptr_arg(scales_pair),
                    self.meta_ptr_arg(meta),
                ],
            )?;
        }
        // Per-call activation quantization into staging (single tile: the
        // gates above bound rows*K to the staging capacity).
        let act_meta = self.stage_struct(&QuantMeta {
            rows: rows as u32,
            k: in_features as u32,
        })?;
        let staging = (device_ptr_of(&self.blas_x_fp8, &self.stream), 0);
        let act_scales = (device_ptr_of(&self.blas_act_scales, &self.stream), 0);
        self.push(
            "quantize_act_fp8",
            (dim1(rows), 1, 1),
            (256, 1, 1),
            [
                ptr_arg(x),
                ptr_arg(staging),
                ptr_arg(act_scales),
                self.meta_ptr_arg(act_meta),
            ],
        )?;
        let post_meta = self.stage_struct(&PostScaleMeta {
            rows: rows as u32,
            n: out_features as u32,
        })?;
        // Fallback metas staged now (same discipline as the bf16 path:
        // drain-time staging would never reach the device).
        let prefill = rows > 64;
        let (fallback0, fallback1) = if prefill {
            (
                self.stage_struct(&LinearMeta {
                    rows: rows as u32,
                    out_features: out_features as u32,
                    in_features: in_features as u32,
                    w_dtype: dtype_tag(w_dtype)?,
                })?,
                None,
            )
        } else {
            let chunk1 = rows.min(32);
            let f0 = self.stage_struct(&LinearMeta {
                rows: chunk1 as u32,
                out_features: out_features as u32,
                in_features: in_features as u32,
                w_dtype: dtype_tag(w_dtype)?,
            })?;
            let f1 = if rows > 32 {
                Some(self.stage_struct(&LinearMeta {
                    rows: (rows - 32) as u32,
                    out_features: out_features as u32,
                    in_features: in_features as u32,
                    w_dtype: dtype_tag(w_dtype)?,
                })?)
            } else {
                None
            };
            (f0, f1)
        };
        self.pending.push(PendingLaunch {
            function: None,
            name: "linear_cublaslt_fp8",
            grid: (1, 1, 1),
            block: (1, 1, 1),
            kind: LaunchKind::BlasLtFp8 {
                x,
                w,
                x_dtype,
                w_key,
                out,
                rows: rows as u32,
                out_features: out_features as u32,
                in_features: in_features as u32,
                prefill,
                post_meta,
                fallback_metas: (fallback0, fallback1),
            },
        });
        Ok(true)
    }

    #[cfg(not(all(feature = "cuda", target_os = "linux")))]
    #[allow(
        clippy::too_many_arguments,
        clippy::unused_self,
        clippy::unnecessary_wraps
    )]
    fn try_push_blas_lt_fp8(
        &mut self,
        _x: (u64, u64),
        _w: (u64, u64),
        _out: (u64, u64),
        _x_dtype: DType,
        _out_dtype: DType,
        _rows: usize,
        _out_features: usize,
        _in_features: usize,
        _w_dtype: DType,
    ) -> Result<bool> {
        Ok(false)
    }

    /// Execute one queued FP8 scaled matmul: `out[rows, N]` (`f32`) =
    /// dequant(`x_fp8`, `act_scales`) x dequant(`w_fp8`, `w_scales`)^T.
    /// The cuBLASLt call runs with scalar unit scales (measured far
    /// faster than `OUTER_VEC_32F` modes on `sm_89`, which also return
    /// `INVALID_VALUE` for these layouts in the standalone bench); the
    /// per-channel/per-row scales are applied by the `fp8_post_scale`
    /// epilogue kernel launched immediately after on the same stream.
    /// Returns `false` on `CUBLAS_STATUS_NOT_SUPPORTED` so the caller
    /// falls back to the bf16 hand kernels at the same stream position.
    #[cfg(all(feature = "cuda", target_os = "linux"))]
    #[allow(clippy::too_many_arguments, clippy::too_many_lines)]
    fn exec_blas_lt_fp8(
        &mut self,
        w_key: (u64, u64),
        out: (u64, u64),
        rows: u32,
        out_features: u32,
        in_features: u32,
        post_meta: u64,
    ) -> Result<bool> {
        use cudarc::cublaslt::sys as ltsys;
        use std::ffi::c_void;
        let Some(handle) = self.cublaslt else {
            return Err(RibnError::Execution(
                "cuBLASLt FP8 matmul queued without a handle".into(),
            ));
        };
        let Some(fw) = self.fp8_weights.get(&w_key) else {
            return Err(RibnError::Execution(
                "FP8 weight copy missing at matmul exec".into(),
            ));
        };
        let w_ptr = device_ptr_of(&fw.data, &self.stream);
        let w_scales_ptr = device_ptr_of(&fw.scales, &self.stream);
        let act_ptr = device_ptr_of(&self.blas_x_fp8, &self.stream);
        let act_scales_ptr = device_ptr_of(&self.blas_act_scales, &self.stream);
        let out_ptr = out.0.wrapping_add(out.1);
        let (workspace_ptr, workspace_size): (*mut c_void, usize) = match &self.blas_workspace {
            Some(workspace) => (
                device_ptr_of(workspace, &self.stream) as *mut c_void,
                BLAS_WORKSPACE_BYTES,
            ),
            None => (std::ptr::null_mut(), 0),
        };
        let alpha: f32 = 1.0;
        let beta: f32 = 0.0;
        // Desc + layouts cached per shape (creation measured ~100 us host
        // each); scalar unit scales are set once at creation.
        let key = (rows, out_features, in_features);
        if !self.lt_cache.contains_key(&key) {
            let created = self.create_lt_shape(rows, out_features, in_features)?;
            self.lt_cache.insert(key, created);
        }
        let cached = self.lt_cache.get(&key).expect("cache entry created");
        let desc = cached.desc as ltsys::cublasLtMatmulDesc_t;
        let lay_a = cached.lay_a as ltsys::cublasLtMatrixLayout_t;
        let lay_b = cached.lay_b as ltsys::cublasLtMatrixLayout_t;
        let lay_c = cached.lay_c as ltsys::cublasLtMatrixLayout_t;
        // SAFETY: dispatch validated shapes/dtypes/alignment and the
        // staging/cache buffers hold exactly the quantized operands;
        // algo=nullptr selects the heuristic internally (the query API
        // refuses these shapes on sm_89 while the matmul succeeds).
        let st = unsafe {
            ltsys::cublasLtMatmul(
                handle as ltsys::cublasLtHandle_t,
                desc,
                (&raw const alpha).cast::<c_void>(),
                w_ptr as *const c_void,
                lay_a,
                act_ptr as *const c_void,
                lay_b,
                (&raw const beta).cast::<c_void>(),
                out_ptr as *mut c_void,
                lay_c,
                out_ptr as *mut c_void,
                lay_c,
                std::ptr::null(),
                workspace_ptr,
                workspace_size,
                self.stream.cu_stream() as ltsys::cudaStream_t,
            )
        };
        if st == ltsys::cublasStatus_t::CUBLAS_STATUS_NOT_SUPPORTED {
            return Ok(false);
        }
        if st != ltsys::cublasStatus_t::CUBLAS_STATUS_SUCCESS {
            return Err(RibnError::Execution(format!(
                "cuBLASLt FP8 matmul failed: {st:?} (rows={rows} N={out_features} K={in_features})"
            )));
        }
        // Post-scale epilogue at the same stream position (pre-staged meta).
        let KernelPtr(meta_ptr) = self.meta_ptr_arg(post_meta);
        let total = u64::from(rows) * u64::from(out_features);
        let grid_x = total.div_ceil(256).max(1);
        let mut argv: [*mut c_void; 4] = [
            (&raw const out_ptr).cast_mut().cast(),
            (&raw const w_scales_ptr).cast_mut().cast(),
            (&raw const act_scales_ptr).cast_mut().cast(),
            (&raw const meta_ptr).cast_mut().cast(),
        ];
        let params: *mut *mut c_void = argv.as_mut_ptr();
        let function = self
            .functions
            .get("fp8_post_scale")
            .ok_or_else(|| RibnError::Execution("kernel fp8_post_scale is missing".into()))?;
        // SAFETY: pointers/sizes match the kernel signature; tile bounds
        // were validated at dispatch (rows*K <= staging capacity).
        let res = unsafe {
            cudarc::driver::sys::cuLaunchKernel(
                function.cu_function(),
                u32::try_from(grid_x).unwrap_or(u32::MAX),
                1,
                1,
                256,
                1,
                1,
                0,
                self.stream.cu_stream(),
                params,
                std::ptr::null_mut(),
            )
        };
        check_result(res, "launch of kernel fp8_post_scale")?;
        Ok(true)
    }

    #[cfg(all(feature = "cuda", target_os = "linux"))]
    fn make_lt_layout(
        slot: &mut cudarc::cublaslt::sys::cublasLtMatrixLayout_t,
        ty: cudarc::cublaslt::sys::cudaDataType_t,
        rows: u32,
        cols: u32,
    ) -> Result<()> {
        use cudarc::cublaslt::sys as ltsys;
        let (r, c, ld) = (u64::from(rows), u64::from(cols), i64::from(rows));
        // SAFETY: out-param slot points to a live local; layouts are
        // destroyed below on the error path (null slots tolerated).
        let st =
            unsafe { ltsys::cublasLtMatrixLayoutCreate(std::ptr::from_mut(slot), ty, r, c, ld) };
        if st == ltsys::cublasStatus_t::CUBLAS_STATUS_SUCCESS {
            Ok(())
        } else {
            Err(RibnError::Execution(format!(
                "cuBLASLt layout create failed: {st:?}"
            )))
        }
    }

    /// Create one cuBLASLt desc + operand layouts for an FP8 shape with
    /// scalar unit scales on both operands (per-channel/per-row scales
    /// are applied by the post-scale epilogue kernel, not the GEMM).
    #[cfg(all(feature = "cuda", target_os = "linux"))]
    fn create_lt_shape(&self, rows: u32, out_features: u32, in_features: u32) -> Result<LtCached> {
        use cudarc::cublaslt::sys as ltsys;
        use std::ffi::c_void;
        let one_ptr = device_ptr_of(&self.blas_fp8_one, &self.stream);
        let mut desc: ltsys::cublasLtMatmulDesc_t = std::ptr::null_mut();
        // SAFETY: fresh desc; ownership moves into the cache on success.
        let st = unsafe {
            ltsys::cublasLtMatmulDescCreate(
                std::ptr::from_mut(&mut desc),
                ltsys::cublasComputeType_t::CUBLAS_COMPUTE_32F,
                ltsys::cudaDataType_t::CUDA_R_32F,
            )
        };
        if st != ltsys::cublasStatus_t::CUBLAS_STATUS_SUCCESS {
            return Err(RibnError::Execution(format!(
                "cuBLASLt desc create failed: {st:?}"
            )));
        }
        let mut lay_a: ltsys::cublasLtMatrixLayout_t = std::ptr::null_mut();
        let mut lay_b: ltsys::cublasLtMatrixLayout_t = std::ptr::null_mut();
        let mut lay_c: ltsys::cublasLtMatrixLayout_t = std::ptr::null_mut();
        let result = (|| -> Result<LtCached> {
            use ltsys::cublasLtMatmulDescAttributes_t as Attr;
            let set_attr = |attr: Attr, buf: *const c_void, size: usize| -> Result<()> {
                // SAFETY: attribute buffers point to callers' live locals for
                // the synchronous set call; desc is locally owned here.
                let st = unsafe { ltsys::cublasLtMatmulDescSetAttribute(desc, attr, buf, size) };
                if st == ltsys::cublasStatus_t::CUBLAS_STATUS_SUCCESS {
                    Ok(())
                } else {
                    Err(RibnError::Execution(format!(
                        "cuBLASLt set attribute failed: {st:?}"
                    )))
                }
            };
            let op_t = cudarc::cublas::sys::cublasOperation_t::CUBLAS_OP_T;
            let op_n = cudarc::cublas::sys::cublasOperation_t::CUBLAS_OP_N;
            set_attr(
                Attr::CUBLASLT_MATMUL_DESC_TRANSA,
                (&raw const op_t).cast::<c_void>(),
                std::mem::size_of_val(&op_t),
            )?;
            set_attr(
                Attr::CUBLASLT_MATMUL_DESC_TRANSB,
                (&raw const op_n).cast::<c_void>(),
                std::mem::size_of_val(&op_n),
            )?;
            set_attr(
                Attr::CUBLASLT_MATMUL_DESC_A_SCALE_POINTER,
                (&raw const one_ptr).cast::<c_void>(),
                std::mem::size_of_val(&one_ptr),
            )?;
            set_attr(
                Attr::CUBLASLT_MATMUL_DESC_B_SCALE_POINTER,
                (&raw const one_ptr).cast::<c_void>(),
                std::mem::size_of_val(&one_ptr),
            )?;
            // Operand A (weights, transposed): storage [K, N] column-major
            // is our row-major [N, K] buffer. Operand B (activations):
            // storage [K, rows] column-major is row-major [rows, K].
            // Output [N, rows] column-major is row-major [rows, N].
            let e4m3 = ltsys::cudaDataType_t::CUDA_R_8F_E4M3;
            let f32t = ltsys::cudaDataType_t::CUDA_R_32F;
            Self::make_lt_layout(&mut lay_a, e4m3, in_features, out_features)?;
            Self::make_lt_layout(&mut lay_b, e4m3, in_features, rows)?;
            Self::make_lt_layout(&mut lay_c, f32t, out_features, rows)?;
            Ok(LtCached {
                desc: desc as usize,
                lay_a: lay_a as usize,
                lay_b: lay_b as usize,
                lay_c: lay_c as usize,
            })
        })();
        if result.is_err() {
            // SAFETY: partial creations tracked in locals; nulls tolerated.
            unsafe {
                if !lay_a.is_null() {
                    let _ = ltsys::cublasLtMatrixLayoutDestroy(lay_a);
                }
                if !lay_b.is_null() {
                    let _ = ltsys::cublasLtMatrixLayoutDestroy(lay_b);
                }
                if !lay_c.is_null() {
                    let _ = ltsys::cublasLtMatrixLayoutDestroy(lay_c);
                }
                let _ = ltsys::cublasLtMatmulDescDestroy(desc);
            }
        }
        result
    }

    /// Launch one cubin kernel immediately on this backend's stream (used by
    /// the cuBLAS fallback and activation cast inside `launch_all`, where
    /// enqueueing a `PendingLaunch` would run at the wrong stream position).
    #[cfg(all(feature = "cuda", target_os = "linux"))]
    fn launch_kernel_now(
        &self,
        name: &'static str,
        grid: (u32, u32, u32),
        block: (u32, u32, u32),
        args: &[*mut std::ffi::c_void],
    ) -> Result<()> {
        use cudarc::driver::sys;
        let function = self
            .functions
            .get(name)
            .ok_or_else(|| RibnError::Execution(format!("kernel {name} is missing")))?;
        // The caller's pointer array outlives the synchronous launch call.
        let params: *mut *mut std::ffi::c_void = if args.is_empty() {
            std::ptr::null_mut()
        } else {
            args.as_ptr().cast_mut()
        };
        // SAFETY: caller guarantees arg pointers/sizes for this kernel; the
        // context is bound by the drain caller and this is the backend stream.
        let result = unsafe {
            sys::cuLaunchKernel(
                function.cu_function(),
                grid.0,
                grid.1,
                grid.2,
                block.0,
                block.1,
                block.2,
                0,
                self.stream.cu_stream(),
                params,
                std::ptr::null_mut(),
            )
        };
        check_result(result, format_args!("launch of kernel {name}"))
    }

    /// Immediate WMMA `linear_gemm` for a prefill shape (cuBLAS fallback).
    #[cfg(all(feature = "cuda", target_os = "linux"))]
    #[allow(clippy::too_many_arguments)]
    fn launch_gemm_now(
        &self,
        x: (u64, u64),
        w: (u64, u64),
        out: (u64, u64),
        rows: u32,
        out_features: u32,
        in_features: u32,
        meta_off: u64,
    ) -> Result<()> {
        use std::ffi::c_void;
        let KernelPtr(meta_ptr) = self.meta_ptr_arg(meta_off);
        let x_ptr = x.0.wrapping_add(x.1);
        let w_ptr = w.0.wrapping_add(w.1);
        let out_ptr = out.0.wrapping_add(out.1);
        let _ = in_features;
        let argv: [*mut c_void; 4] = [
            (&raw const x_ptr).cast_mut().cast(),
            (&raw const w_ptr).cast_mut().cast(),
            (&raw const out_ptr).cast_mut().cast(),
            (&raw const meta_ptr).cast_mut().cast(),
        ];
        self.launch_kernel_now(
            "linear_gemm",
            (
                (rows.div_ceil(64)).max(1),
                (out_features.div_ceil(64)).max(1),
                1,
            ),
            (256, 1, 1),
            &argv,
        )
    }

    /// Immediate chunked batched-GEMV for `rows` rows (≤32-row chunks),
    /// the fallback when cuBLAS refuses a shape mid-drain.
    #[cfg(all(feature = "cuda", target_os = "linux"))]
    #[allow(clippy::too_many_arguments)]
    fn launch_batched_chunks_now(
        &mut self,
        x_pair: (u64, u64),
        x_elem: u64,
        w_pair: (u64, u64),
        out_pair: (u64, u64),
        out_elem: u64,
        rows: usize,
        out_features: usize,
        in_features: usize,
        fallback_metas: (u64, Option<u64>),
    ) -> Result<()> {
        use std::ffi::c_void;
        let mut start = 0;
        while start < rows {
            let chunk = (rows - start).min(32);
            let kernel = if chunk <= 2 {
                "linear_gemv_b2"
            } else if chunk <= 4 {
                "linear_gemv_b4"
            } else if chunk <= 8 {
                "linear_gemv_b8"
            } else if chunk <= 16 {
                "linear_gemv_b16"
            } else {
                "linear_gemv_b32"
            };
            let meta = if start == 0 {
                fallback_metas.0
            } else {
                fallback_metas.1.ok_or_else(|| {
                    RibnError::Execution("cuBLAS fallback queued without chunk-2 meta".into())
                })?
            };
            let KernelPtr(meta_ptr) = self.meta_ptr_arg(meta);
            let x_ptr = x_pair
                .0
                .wrapping_add(x_pair.1 + start as u64 * in_features as u64 * x_elem);
            let w_ptr = w_pair.0.wrapping_add(w_pair.1);
            let out_ptr = out_pair
                .0
                .wrapping_add(out_pair.1 + start as u64 * out_features as u64 * out_elem);
            let argv: [*mut c_void; 4] = [
                (&raw const x_ptr).cast_mut().cast(),
                (&raw const w_ptr).cast_mut().cast(),
                (&raw const out_ptr).cast_mut().cast(),
                (&raw const meta_ptr).cast_mut().cast(),
            ];
            self.launch_kernel_now(kernel, (dim1(out_features), 1, 1), (32, 1, 1), &argv)?;
            start += chunk;
        }
        Ok(())
    }

    /// Submit every launch on the stream without synchronizing. Used for ordinary
    /// drains and inside CUDA-graph capture (where kernels are recorded, not run).
    /// Timed drains reserve an event pair per launch before submission.
    #[cfg(all(feature = "cuda", target_os = "linux"))]
    #[allow(clippy::too_many_lines)]
    fn launch_all(&mut self, pending: &[PendingLaunch], timed: bool) -> Result<()> {
        use cudarc::driver::sys;
        use std::ffi::c_void;
        for (index, launch) in pending.iter().enumerate() {
            if timed {
                let start = self.timing_events[2 * index];
                // SAFETY: pooled timing events created by this backend on this stream.
                check_result(
                    unsafe { sys::cuEventRecord(start as sys::CUevent, self.stream.cu_stream()) },
                    "timing start event record",
                )?;
            }
            match &launch.kind {
                LaunchKind::Kernel { args, count } => {
                    let mut argv: [*mut c_void; MAX_KERNEL_ARGS] =
                        [std::ptr::null_mut(); MAX_KERNEL_ARGS];
                    for (slot, arg) in argv.iter_mut().zip(&args[..*count]) {
                        *slot = std::ptr::from_ref(&arg.0).cast_mut().cast();
                    }
                    let params = argv.as_mut_ptr();
                    // SAFETY:
                    // - `launch.function` was loaded from the cubin in `new` and owns its module,
                    //   so the handle is valid for the launch; grid/block come from the `push`
                    //   helpers (nonzero, and each kernel guards threads past its logical range).
                    // - `argv` points into `args`, owned by `pending`, which outlives this
                    //   call and is not mutated while the launch is being submitted. During graph
                    //   capture the driver copies the argument values into the graph.
                    // - No dynamic shared memory (0) and no extra args (null), matching every
                    //   kernel in `kernels.cu`; the context is bound by the caller and the stream
                    //   is the one all buffers were allocated/copied on.
                    let function = launch
                        .function
                        .as_ref()
                        .expect("kernel launch carries its cubin function");
                    let result = unsafe {
                        sys::cuLaunchKernel(
                            function.cu_function(),
                            launch.grid.0,
                            launch.grid.1,
                            launch.grid.2,
                            launch.block.0,
                            launch.block.1,
                            launch.block.2,
                            0,
                            self.stream.cu_stream(),
                            params,
                            std::ptr::null_mut(),
                        )
                    };
                    check_result(result, format_args!("launch of kernel {}", launch.name))?;
                }
                LaunchKind::StagedGemm {
                    w,
                    out,
                    rows,
                    cols,
                    width,
                } => {
                    let x = (device_ptr_of(&self.blas_x_bf16, &self.stream), 0);
                    if !self.exec_blas_gemm(
                        x,
                        *w,
                        *out,
                        *rows,
                        *cols,
                        *width,
                        DType::Bf16,
                        DType::Bf16,
                        &[],
                    )? {
                        return Err(RibnError::Execution(
                            "cuBLAS refused a staged projection".into(),
                        ));
                    }
                }
                LaunchKind::BlasGemm {
                    x,
                    w,
                    out,
                    rows,
                    out_features,
                    in_features,
                    w_dtype,
                    x_dtype,
                    cast_metas,
                    prefill,
                    fallback_metas,
                } => {
                    let done = self.exec_blas_gemm(
                        *x,
                        *w,
                        *out,
                        *rows,
                        *out_features,
                        *in_features,
                        *w_dtype,
                        *x_dtype,
                        cast_metas,
                    )?;
                    if !done && *prefill {
                        // cuBLAS refused a prefill shape: recompute all rows
                        // with the WMMA kernel at this stream position (later
                        // tiles may have run already; beta=0 tiles overwrite).
                        self.launch_gemm_now(
                            *x,
                            *w,
                            *out,
                            *rows,
                            *out_features,
                            *in_features,
                            fallback_metas.0,
                        )?;
                    } else if !done {
                        self.launch_batched_chunks_now(
                            *x,
                            dtype_elem_bytes(*x_dtype)?,
                            *w,
                            *out,
                            4,
                            *rows as usize,
                            *out_features as usize,
                            *in_features as usize,
                            *fallback_metas,
                        )?;
                    }
                }
                LaunchKind::BlasLtFp8 {
                    x,
                    w,
                    x_dtype,
                    w_key,
                    out,
                    rows,
                    out_features,
                    in_features,
                    prefill,
                    post_meta,
                    fallback_metas,
                } => {
                    let done = self.exec_blas_lt_fp8(
                        *w_key,
                        *out,
                        *rows,
                        *out_features,
                        *in_features,
                        *post_meta,
                    )?;
                    if !done && *prefill {
                        self.launch_gemm_now(
                            *x,
                            *w,
                            *out,
                            *rows,
                            *out_features,
                            *in_features,
                            fallback_metas.0,
                        )?;
                    } else if !done {
                        self.launch_batched_chunks_now(
                            *x,
                            dtype_elem_bytes(*x_dtype)?,
                            *w,
                            *out,
                            4,
                            *rows as usize,
                            *out_features as usize,
                            *in_features as usize,
                            *fallback_metas,
                        )?;
                    }
                }
            }
            if timed {
                let end = self.timing_events[2 * index + 1];
                // SAFETY: pooled timing events created by this backend on this stream.
                check_result(
                    unsafe { sys::cuEventRecord(end as sys::CUevent, self.stream.cu_stream()) },
                    "timing end event record",
                )?;
            }
        }
        Ok(())
    }

    /// Evict least-recently-used captured graphs until the cache is within
    /// `MAX_CACHED_GRAPHS`. Depth-1 synchronous execution (every launch path
    /// synchronizes the stream) guarantees no evicted exec is in flight, and
    /// each evicted handle is removed from the cache before being destroyed
    /// exactly once.
    #[cfg(all(feature = "cuda", target_os = "linux"))]
    fn evict_graphs_if_needed(&mut self) {
        use cudarc::driver::sys;
        while self.graphs.len() > MAX_CACHED_GRAPHS {
            let Some(oldest) = self.graph_order.pop_front() else {
                break;
            };
            if let Some(old_exec) = self.graphs.remove(&oldest) {
                // SAFETY: handle instantiated by this backend; no launch can
                // reference it once removed and the stream is synchronized.
                let _ = unsafe { sys::cuGraphExecDestroy(old_exec as sys::CUgraphExec) };
            }
        }
    }

    // cuLaunchKernel consumes the argument values during submission. Only
    // recycle host descriptors here: the backend still owns the module,
    // allocations and graphs until after stream completion.
    #[cfg(all(feature = "cuda", target_os = "linux"))]
    fn recycle_launches(&mut self, mut submitted: Vec<PendingLaunch>) {
        submitted.clear();
        self.pending = submitted;
    }

    /// Launch every pending kernel on the stream in encode order, then synchronize the stream.
    ///
    /// # Errors
    /// Returns the first launch/bind/synchronize failure, naming the offending kernel.
    #[allow(clippy::too_many_lines)]
    pub(crate) fn drain_pending(&mut self) -> Result<()> {
        #[cfg(all(feature = "cuda", target_os = "linux"))]
        {
            use cudarc::driver::sys;
            self.ctx.bind_to_thread().map_err(|err| {
                RibnError::Execution(format!("failed to bind CUDA context: {err}"))
            })?;
            let mut pending = std::mem::take(&mut self.pending);
            let stream = self.stream.cu_stream();
            // cuBLAS/cuBLASLt launches always run direct: capturing vendor
            // calls into graphs is not qualified (heuristic queries may sync).
            let has_blas = pending.iter().any(|l| {
                matches!(
                    l.kind,
                    LaunchKind::BlasGemm { .. }
                        | LaunchKind::BlasLtFp8 { .. }
                        | LaunchKind::StagedGemm { .. }
                )
            });
            if !self.graphs_disabled && !self.step_timing && !has_blas && !pending.is_empty() {
                let signature = Self::launch_signature(&pending);
                if let Some(&exec) = self.graphs.get(&signature) {
                    if let Some(pos) = self.graph_order.iter().position(|s| *s == signature) {
                        let sig = self.graph_order.remove(pos).expect("position checked");
                        self.graph_order.push_back(sig);
                    }
                    // SAFETY: `exec` was instantiated from this backend's own launches
                    // (signature covers every kernel, grid, block, and argument) and is
                    // destroyed only in `Drop`, after which no launch can reference it.
                    let result = unsafe { sys::cuGraphLaunch(exec as sys::CUgraphExec, stream) };
                    check_result(result, "CUDA graph launch")?;
                    self.recycle_launches(pending);
                    let result = unsafe { sys::cuStreamSynchronize(stream) };
                    check_result(result, "stream synchronize after graph launch")?;
                    return Ok(());
                }
                // Cache miss: capture this sequence (recorded, not executed), instantiate
                // it, and run this step through the graph. Any capture-stage failure
                // faults the execution owner rather than silently using the
                // unqualified direct-launch fallback.
                // SAFETY: the stream/context are live for this call; RELAXED capture
                // only restricts work on this stream during the window, and the
                // window contains nothing but launches on it.
                let begin = unsafe {
                    sys::cuStreamBeginCapture_v2(
                        stream,
                        sys::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_RELAXED,
                    )
                };
                if begin != sys::CUresult::CUDA_SUCCESS {
                    return Err(RibnError::Execution(format!(
                        "CUDA graph capture could not begin: {begin:?}; direct fallback is not qualified"
                    )));
                }
                {
                    let launched = self.launch_all(&pending, false);
                    let mut graph: sys::CUgraph = std::ptr::null_mut();
                    let ended =
                        unsafe { sys::cuStreamEndCapture(stream, std::ptr::from_mut(&mut graph)) };
                    let mut exec: sys::CUgraphExec = std::ptr::null_mut();
                    if launched.is_ok() && ended == sys::CUresult::CUDA_SUCCESS && !graph.is_null()
                    {
                        let inst = unsafe {
                            sys::cuGraphInstantiateWithFlags(
                                std::ptr::from_mut(&mut exec),
                                graph,
                                0,
                            )
                        };
                        let _ = unsafe { sys::cuGraphDestroy(graph) };
                        if inst != sys::CUresult::CUDA_SUCCESS || exec.is_null() {
                            exec = std::ptr::null_mut();
                        }
                    } else if !graph.is_null() {
                        let _ = unsafe { sys::cuGraphDestroy(graph) };
                    }
                    if exec.is_null() {
                        // Never leave the stream capturing: later launches would be
                        // recorded instead of executed.
                        let mut status = sys::CUstreamCaptureStatus::CU_STREAM_CAPTURE_STATUS_NONE;
                        let _ = unsafe {
                            sys::cuStreamIsCapturing(stream, std::ptr::from_mut(&mut status))
                        };
                        if status == sys::CUstreamCaptureStatus::CU_STREAM_CAPTURE_STATUS_ACTIVE {
                            let mut stray: sys::CUgraph = std::ptr::null_mut();
                            let _ = unsafe {
                                sys::cuStreamEndCapture(stream, std::ptr::from_mut(&mut stray))
                            };
                            if !stray.is_null() {
                                let _ = unsafe { sys::cuGraphDestroy(stray) };
                            }
                        }
                        return Err(RibnError::Execution(
                            "CUDA graph capture or instantiation failed; direct fallback is not qualified".into(),
                        ));
                    }
                    self.graphs.insert(signature, exec as usize);
                    self.graph_order.push_back(signature);
                    self.evict_graphs_if_needed();
                    let result = unsafe { sys::cuGraphLaunch(exec, stream) };
                    check_result(result, "CUDA graph launch")?;
                    self.recycle_launches(pending);
                    let result = unsafe { sys::cuStreamSynchronize(stream) };
                    check_result(result, "stream synchronize after graph launch")?;
                    return Ok(());
                }
            }
            let timed = self.step_timing;
            if timed {
                self.prepare_timing_events(pending.len())?;
            }
            let t0 = timed.then(std::time::Instant::now);
            self.launch_all(&pending, timed)?;
            if let Some(start) = t0 {
                self.timing_host_ns += start.elapsed().as_nanos();
            } else {
                // Only timing needs the launch names after submission.
                pending.clear();
            }
            let t1 = timed.then(std::time::Instant::now);
            // SAFETY: `cu_stream()` is the stream created in `new`, owned by `self.stream`
            // for this call's duration; synchronizing it waits for every launch above.
            let result = unsafe { sys::cuStreamSynchronize(stream) };
            if let Some(start) = t1 {
                self.timing_sync_ns += start.elapsed().as_nanos();
            }
            check_result(result, "stream synchronize after launches")?;
            if timed {
                for (index, launch) in pending.iter().enumerate() {
                    let name = launch.name;
                    let start = self.timing_events[2 * index];
                    let end = self.timing_events[2 * index + 1];
                    let mut ms: f32 = 0.0;
                    // SAFETY: both events were recorded on this stream before the sync.
                    let r = unsafe {
                        sys::cuEventElapsedTime_v2(
                            std::ptr::from_mut(&mut ms),
                            start as sys::CUevent,
                            end as sys::CUevent,
                        )
                    };
                    check_result(r, format_args!("elapsed time for {name}"))?;
                    let ent = self.timing_kernels.entry(name).or_insert((0, 0.0));
                    ent.0 += 1;
                    ent.1 += ms;
                }
                self.timing_steps += 1;
                if self.timing_steps.is_multiple_of(16) {
                    self.report_step_timing();
                }
            }
            self.recycle_launches(pending);
            Ok(())
        }
        #[cfg(not(all(feature = "cuda", target_os = "linux")))]
        {
            self.pending.clear();
            Err(unavailable())
        }
    }

    #[cfg(all(feature = "cuda", target_os = "linux"))]
    fn enqueue_merge(
        &mut self,
        stage: Option<KernelPtr>,
        m: &ribn_core::ops::RmsMerge<'_>,
    ) -> Result<bool> {
        let [rows, width] = m.out.shape[..] else {
            return Ok(false);
        };
        let [input_rows, stride] = m.x.shape[..] else {
            return Ok(false);
        };
        // Match the vectorized RMS tree; retain at most three float4s per
        // thread across the reduction. Other sizes use the portable path.
        let gain = |w: &TensorView| {
            let BufferRef::External(id) = w.buffer else {
                return false;
            };
            w.shape == [width]
                && matches!(w.dtype, DType::Bf16 | DType::Fp32)
                && self
                    .weights
                    .get(&id)
                    .is_some_and(|buf| buf.len() >= width * w.dtype.byte_size())
        };
        if !matches!(width, 256 | 2560)
            || rows == 0
            || rows != input_rows
            || !stride.is_multiple_of(4)
            || !m.offset.is_multiple_of(4)
            || m.offset.saturating_add(width) > stride
            || rows.saturating_mul(stride) > u32::MAX as usize
            || m.skip.shape != m.x.shape
            || m.x.dtype != DType::Fp32
            || m.skip.dtype != DType::Fp32
            || m.out.dtype != DType::Fp32
            || !gain(m.weight)
        {
            return Ok(false);
        }
        self.check_merge_buffers(m, rows, stride, width)?;
        let x = ptr_arg(self.resolve(&m.x.buffer)?);
        let skip = ptr_arg(self.resolve(&m.skip.buffer)?);
        let out = ptr_arg(self.resolve(&m.out.buffer)?);
        let w = ptr_arg(self.resolve(&m.weight.buffer)?);
        let (w2, next, next_weight) = if let Some((weight, dst)) = m.next {
            if !gain(weight) || dst.shape != m.out.shape || dst.dtype != DType::Fp32 {
                return Ok(false);
            }
            (
                ptr_arg(self.resolve(&weight.buffer)?),
                ptr_arg(self.resolve(&dst.buffer)?),
                dtype_tag(weight.dtype)?,
            )
        } else {
            (KernelPtr(0), KernelPtr(0), 0)
        };
        if [x, skip, out, next].iter().any(|p| !p.0.is_multiple_of(16)) {
            return Ok(false);
        }
        let base = self.stage_struct(&RmsMergeMeta {
            width: width as u32,
            stride: stride as u32,
            offset: m.offset as u32,
            weight: dtype_tag(m.weight.dtype)?,
            next_weight,
            eps: m.eps,
            x_scale: m.x_scale,
            skip_scale: m.skip_scale,
            scale: m.scale,
        })?;
        self.push(
            if stage.is_some() {
                "merge_stage"
            } else {
                "rms_merge"
            },
            (dim1(rows), 1, 1),
            (256, 1, 1),
            [
                x,
                w,
                skip,
                out,
                w2,
                stage.unwrap_or(next),
                self.meta_ptr_arg(base),
            ],
        )?;
        Ok(true)
    }

    #[cfg(all(feature = "cuda", target_os = "linux"))]
    fn stage_projection(
        &mut self,
        input: ribn_core::ops::ProjectionInput<'_>,
        rows: usize,
        width: usize,
        stage: KernelPtr,
    ) -> Result<bool> {
        use ribn_core::ops::ProjectionInput;
        let activation = |v: &TensorView| {
            v.dtype == DType::Fp32
                && v.shape == [rows, width]
                && matches!(v.buffer,BufferRef::Scratch(s) if s.len>=rows*width*4 && s.offset.is_multiple_of(16) && s.offset.saturating_add(s.len)<=self.scratch.used())
        };
        match input {
            ProjectionInput::Merge(m) => return self.enqueue_merge(Some(stage), m),
            ProjectionInput::Norm { x, weight, eps } => {
                if width != 2560
                    || !activation(x)
                    || weight.shape != [width]
                    || !matches!(weight.dtype, DType::Bf16 | DType::Fp32)
                    || !matches!(weight.buffer,BufferRef::External(id) if self.weights.get(&id).is_some_and(|buf|buf.len()>=width*weight.dtype.byte_size()))
                {
                    return Ok(false);
                }
                let meta = self.stage_struct(&RmsNormMeta {
                    rows: rows as u32,
                    d: width as u32,
                    eps,
                    w_dtype: dtype_tag(weight.dtype)?,
                })?;
                self.push(
                    "rms_stage",
                    (dim1(rows), 1, 1),
                    (256, 1, 1),
                    [
                        ptr_arg(self.resolve(&x.buffer)?),
                        ptr_arg(self.resolve(&weight.buffer)?),
                        stage,
                        self.meta_ptr_arg(meta),
                    ],
                )?;
            }
            ProjectionInput::GeGlu { gate, up } => {
                if !activation(gate) || !activation(up) {
                    return Ok(false);
                }
                let meta = self.stage_struct(&ActMeta {
                    rows: rows as u32,
                    cols: width as u32,
                    split: 1,
                })?;
                self.push(
                    "geglu_stage",
                    grid1d(rows * width),
                    (256, 1, 1),
                    [
                        ptr_arg(self.resolve(&gate.buffer)?),
                        ptr_arg(self.resolve(&up.buffer)?),
                        stage,
                        self.meta_ptr_arg(meta),
                    ],
                )?;
            }
        }
        Ok(true)
    }

    fn gated_activation(
        &mut self,
        kernel: &'static str,
        gate: &TensorView,
        up: Option<&TensorView>,
        out: &TensorViewMut,
    ) -> Result<()> {
        let rows = *gate
            .shape
            .first()
            .ok_or_else(|| RibnError::InvalidArgument("gate must carry a row dim".into()))?;
        let cols = *gate
            .shape
            .last()
            .ok_or_else(|| RibnError::InvalidArgument("gate must carry a width".into()))?;
        let gate_pair = self.resolve(&gate.buffer)?;
        let (up_pair, split, n_half) = match up {
            Some(up_view) => {
                if up_view.shape != gate.shape {
                    return Err(RibnError::InvalidArgument(format!(
                        "{kernel}: split gate {:?} and up {:?} shapes differ",
                        gate.shape, up_view.shape
                    )));
                }
                let pair = self.resolve(&up_view.buffer)?;
                (pair, 1u32, cols)
            }
            None => (gate_pair, 0u32, cols / 2),
        };
        let out_pair = self.resolve(&out.buffer)?;
        let base = self.stage_struct(&ActMeta {
            rows: rows as u32,
            cols: cols as u32,
            split,
        })?;
        self.push(
            kernel,
            grid1d(rows * n_half),
            (256, 1, 1),
            [
                ptr_arg(gate_pair),
                ptr_arg(up_pair),
                ptr_arg(out_pair),
                self.meta_ptr_arg(base),
            ],
        )
    }
}

impl GpuOps for CudaGpuOps {
    fn read_tensor_f32(&mut self, view: &TensorView) -> Result<Vec<f32>> {
        self.read_f32(view)
    }

    fn scratch(&mut self) -> &mut ScratchArena {
        &mut self.scratch
    }

    fn embed(
        &mut self,
        weight: &WeightView,
        ids: DeviceSlice<u32>,
        out: &TensorViewMut,
    ) -> Result<()> {
        let (w_buf, w_off, w_dtype) = self.weight_parts(weight)?;
        let hidden = *weight.shape.last().ok_or_else(|| {
            RibnError::InvalidArgument("embed weight must have at least 2 dims".into())
        })?;
        let ids_pair = self.resolve(&ids.buffer)?;
        let out_pair = self.resolve(&out.buffer)?;
        let base = self.stage_struct(&EmbedMeta {
            n: ids.len as u32,
            hidden: hidden as u32,
            w_dtype: dtype_tag(w_dtype)?,
        })?;
        self.push(
            "embed_gather",
            grid1d(ids.len * hidden),
            (256, 1, 1),
            [
                ptr_arg((w_buf, w_off)),
                ptr_arg(ids_pair),
                ptr_arg(out_pair),
                self.meta_ptr_arg(base),
            ],
        )
    }

    fn rms_norm(
        &mut self,
        x: &TensorView,
        w: &TensorView,
        eps: f32,
        out: &TensorViewMut,
    ) -> Result<()> {
        let d = *w.shape.last().ok_or_else(|| {
            RibnError::InvalidArgument("rms_norm weight must carry a width".into())
        })?;
        if d == 0 {
            return Err(RibnError::InvalidArgument(
                "rms_norm weight width must be positive".into(),
            ));
        }
        // The oracle normalizes the flattened input in contiguous groups of `d` elements, so a
        // gain sized `head_dim` normalizes per head (one group per head), not per row.
        let rows = numel(&x.shape) / d;
        let x_pair = self.resolve(&x.buffer)?;
        let w_pair = self.resolve(&w.buffer)?;
        let out_pair = self.resolve(&out.buffer)?;
        let base = self.stage_struct(&RmsNormMeta {
            rows: rows as u32,
            d: d as u32,
            eps,
            w_dtype: dtype_tag(w.dtype)?,
        })?;
        self.push(
            "rms_norm",
            (dim1(rows), 1, 1),
            (256, 1, 1),
            [
                ptr_arg(x_pair),
                ptr_arg(w_pair),
                ptr_arg(out_pair),
                self.meta_ptr_arg(base),
            ],
        )
    }

    #[cfg(all(feature = "cuda", target_os = "linux"))]
    fn try_rms_merge(&mut self, m: &ribn_core::ops::RmsMerge<'_>) -> Result<bool> {
        self.enqueue_merge(None, m)
    }

    #[cfg(all(feature = "cuda", target_os = "linux"))]
    fn try_project(
        &mut self,
        input: ribn_core::ops::ProjectionInput<'_>,
        outputs: &[(&WeightView, &TensorViewMut)],
    ) -> Result<bool> {
        use ribn_core::ops::ProjectionInput;
        let shape = match &input {
            ProjectionInput::Norm { x, .. } => &x.shape,
            ProjectionInput::Merge(m) => &m.out.shape,
            ProjectionInput::GeGlu { gate, .. } => &gate.shape,
        };
        let [rows, width] = shape[..] else {
            return Ok(false);
        };
        // Preserve the original small-row GEMV, FP8 and tiled cuBLAS
        // policies. Only replace one-tile FP32-to-BF16 casts.
        if rows <= 16
            || self.fp8_quantize
            || self.cublas.is_none()
            || outputs.is_empty()
            || !matches!(width, 256 | 2560 | 10240)
            || rows > BLAS_X_STAGING_BYTES / (width * 2)
        {
            return Ok(false);
        }
        for (i, &(w, dst)) in outputs.iter().enumerate() {
            let [cols, k] = w.shape[..] else {
                return Ok(false);
            };
            if k != width
                || cols == 0
                || cols > i32::MAX as usize
                || w.format != WeightFormat::Dense(DType::Bf16)
                || !matches!(w.buffer,BufferRef::External(id) if self.weights.get(&id).is_some_and(|b| b.len()>=cols*k*2))
                || dst.dtype != DType::Fp32
                || dst.shape != [rows, cols]
            {
                return Ok(false);
            }
            let BufferRef::Scratch(s) = dst.buffer else {
                return Ok(false);
            };
            let len = rows * cols * 4;
            if s.len < len
                || !s.offset.is_multiple_of(16)
                || s.offset.saturating_add(s.len) > self.scratch.used()
            {
                return Ok(false);
            }
            let overlaps = |v: &TensorViewMut| {
                matches!(v.buffer, BufferRef::Scratch(other)
                if other.offset < s.offset + len && s.offset < other.offset.saturating_add(other.len))
            };
            if outputs[..i].iter().any(|(_, d)| overlaps(d))
                || matches!(input,ProjectionInput::Merge(m) if overlaps(m.out))
            {
                return Err(RibnError::InvalidArgument(
                    "overlapping projection outputs".into(),
                ));
            }
        }
        // Queue the complete group without yielding the staging buffer.
        // Each consumer reads BF16 directly, so none can overwrite it.
        let stage = device_ptr_of(&self.blas_x_bf16, &self.stream);
        if !self.stage_projection(input, rows, width, KernelPtr(stage))? {
            return Ok(false);
        }
        for &(w, dst) in outputs {
            self.pending.push(PendingLaunch {
                function: None,
                name: "staged_cublas",
                grid: (1, 1, 1),
                block: (1, 1, 1),
                kind: LaunchKind::StagedGemm {
                    w: self.resolve(&w.buffer)?,
                    out: self.resolve(&dst.buffer)?,
                    rows: rows as u32,
                    cols: w.shape[0] as u32,
                    width: width as u32,
                },
            });
        }
        Ok(true)
    }

    fn add_rms_norm(
        &mut self,
        x: &TensorViewMut,
        res: &TensorView,
        w: &TensorView,
        eps: f32,
        out: &TensorViewMut,
    ) -> Result<()> {
        let d = *w.shape.last().ok_or_else(|| {
            RibnError::InvalidArgument("add_rms_norm weight must carry a width".into())
        })?;
        if d == 0 {
            return Err(RibnError::InvalidArgument(
                "add_rms_norm weight width must be positive".into(),
            ));
        }
        // Mirror `rms_norm`: normalize the flattened input in contiguous groups of `d` elements.
        let rows = numel(&x.shape) / d;
        let x_pair = self.resolve(&x.buffer)?;
        let res_pair = self.resolve(&res.buffer)?;
        let w_pair = self.resolve(&w.buffer)?;
        let out_pair = self.resolve(&out.buffer)?;
        let base = self.stage_struct(&AddRmsNormMeta {
            rows: rows as u32,
            d: d as u32,
            eps,
            w_dtype: dtype_tag(w.dtype)?,
        })?;
        self.push(
            "add_rms_norm",
            (dim1(rows), 1, 1),
            (256, 1, 1),
            [
                ptr_arg(x_pair),
                ptr_arg(res_pair),
                ptr_arg(w_pair),
                ptr_arg(out_pair),
                self.meta_ptr_arg(base),
            ],
        )
    }

    fn residual_add(&mut self, x: &TensorViewMut, res: &TensorView, scale: f32) -> Result<()> {
        let n = numel(&x.shape);
        let x_pair = self.resolve(&x.buffer)?;
        let res_pair = self.resolve(&res.buffer)?;
        let base = self.stage_struct(&ResidualAddMeta { n: n as u32, scale })?;
        self.push(
            "residual_add",
            grid1d(n),
            (256, 1, 1),
            [ptr_arg(x_pair), ptr_arg(res_pair), self.meta_ptr_arg(base)],
        )
    }

    fn narrow_copy(
        &mut self,
        src: &TensorView,
        col_offset: usize,
        scale: f32,
        out: &TensorViewMut,
    ) -> Result<()> {
        if src.shape.len() != 2 || out.shape.len() != 2 {
            return Err(RibnError::InvalidArgument(
                "narrow_copy needs 2D src/out views".into(),
            ));
        }
        let (rows, src_cols) = (src.shape[0], src.shape[1]);
        let (out_rows, out_cols) = (out.shape[0], out.shape[1]);
        if rows != out_rows || col_offset + out_cols > src_cols {
            return Err(RibnError::InvalidArgument(format!(
                "narrow_copy: src [{rows}, {src_cols}] cannot supply [{out_rows}, {out_cols}] at offset {col_offset}"
            )));
        }
        let src_pair = self.resolve(&src.buffer)?;
        let out_pair = self.resolve(&out.buffer)?;
        let base = self.stage_struct(&NarrowCopyMeta {
            rows: rows as u32,
            src_cols: src_cols as u32,
            col_offset: col_offset as u32,
            out_cols: out_cols as u32,
            scale,
        })?;
        self.push(
            "narrow_copy",
            grid1d(rows * out_cols),
            (256, 1, 1),
            [
                ptr_arg(src_pair),
                ptr_arg(out_pair),
                self.meta_ptr_arg(base),
            ],
        )
    }

    fn linear(&mut self, x: &TensorView, w: &WeightView, out: &TensorViewMut) -> Result<()> {
        let rows = *x.shape.first().ok_or_else(|| {
            RibnError::InvalidArgument("linear input must carry a row dim".into())
        })?;
        let in_features = *x
            .shape
            .last()
            .ok_or_else(|| RibnError::InvalidArgument("linear input must carry a width".into()))?;
        if w.shape.len() != 2 {
            return Err(RibnError::InvalidArgument(
                "linear weight must be 2D [N, K]".into(),
            ));
        }
        let out_features = w.shape[0];
        if w.shape[1] != in_features {
            return Err(RibnError::TensorFormat(format!(
                "linear weight K {} does not match input width {in_features}",
                w.shape[1]
            )));
        }
        let (w_buf, w_off, w_dtype) = self.weight_parts(w)?;
        let x_pair = self.resolve(&x.buffer)?;
        let out_pair = self.resolve(&out.buffer)?;
        let x_elem = dtype_elem_bytes(x.dtype)?;
        let out_elem = dtype_elem_bytes(out.dtype)?;
        let (kernel, grid, block) = if rows == 1 {
            // Axes swapped vs Metal: gridDim.y caps at 65535 but out_features
            // reaches vocab size (262144); the kernel reads col from blockIdx.x.
            (
                "linear_gemv",
                (dim1(out_features), dim1(rows), 1),
                (32, 1, 1),
            )
        } else if rows >= 16
            && (self.try_push_blas_lt_fp8(
                x_pair,
                (w_buf, w_off),
                out_pair,
                x.dtype,
                out.dtype,
                rows,
                out_features,
                in_features,
                w_dtype,
            )? || self.try_push_blas_gemm(
                x_pair,
                (w_buf, w_off),
                out_pair,
                x.dtype,
                out.dtype,
                rows,
                out_features,
                in_features,
                w_dtype,
            )?)
        {
            return Ok(());
        } else if rows <= 64 {
            // Weight-stationary batched GEMV (register-templated by row
            // bucket): reads each weight once per 32-row chunk for the
            // whole decode batch. The 64-row-tile GEMM costs ~49 ms/step
            // flat for rows 2..=64 (full tiles regardless of valid rows)
            // and per-row GEMV re-reads weights per row (~28 ms at
            // rows=4, ~87 ms at rows=16 on the 4090), so small-to-mid
            // decode batches need the batched kernel to scale
            // sub-linearly with concurrency. Rows 33..=64 run as two
            // chunks instead of falling off the batched cliff into GEMM.
            // Larger buckets prefer cuBLAS when available: the b32 kernel
            // measured ~240 GB/s effective vs cuBLAS ~850 GB/s on the 4090.
            self.push_batched_linear(
                x_pair,
                x_elem,
                (w_buf, w_off),
                out_pair,
                out_elem,
                rows,
                out_features,
                in_features,
                w_dtype,
            )?;
            return Ok(());
        } else {
            (
                "linear_gemm",
                (dim1(rows.div_ceil(64)), dim1(out_features.div_ceil(64)), 1),
                (256, 1, 1),
            )
        };
        let base = self.stage_struct(&LinearMeta {
            rows: rows as u32,
            out_features: out_features as u32,
            in_features: in_features as u32,
            w_dtype: dtype_tag(w_dtype)?,
        })?;
        self.push(
            kernel,
            grid,
            block,
            [
                ptr_arg(x_pair),
                ptr_arg((w_buf, w_off)),
                ptr_arg(out_pair),
                self.meta_ptr_arg(base),
            ],
        )
    }

    fn rope(&mut self, qk: &TensorViewMut, pos: DeviceSlice<u32>, spec: RopeSpec) -> Result<()> {
        let tokens = pos.len;
        let head_dim = spec.head_dim as usize;
        if head_dim == 0 {
            return Err(RibnError::InvalidArgument(
                "rope head_dim must be positive".into(),
            ));
        }
        let heads = match qk.shape.get(1) {
            Some(width) => width / head_dim,
            None => {
                return Err(RibnError::InvalidArgument(
                    "rope input must be [tokens, heads * head_dim]".into(),
                ));
            }
        };
        let qk_pair = self.resolve(&qk.buffer)?;
        let pos_pair = self.resolve(&pos.buffer)?;
        let base = self.stage_struct(&RopeMeta {
            tokens: tokens as u32,
            heads: heads as u32,
            head_dim: spec.head_dim,
            rotary_dim: spec.rotary_dim,
            theta: spec.theta,
            proportional: u32::from(spec.proportional),
            interleaved: u32::from(spec.interleaved),
        })?;
        let n_half = spec.rotary_dim / 2;
        self.push(
            "rope",
            grid1d(tokens * heads * n_half as usize),
            (256, 1, 1),
            [ptr_arg(qk_pair), ptr_arg(pos_pair), self.meta_ptr_arg(base)],
        )
    }

    fn kv_scatter(
        &mut self,
        k: &TensorView,
        v: Option<&TensorView>,
        slot: StateSlotId,
        meta: &AttnMeta,
    ) -> Result<()> {
        let (kv_dtype, bytes_per_token, slot_off) = self.kv_slot(slot)?;
        let tokens = meta.token_positions.len();
        let kv_width = (meta.num_kv_heads * meta.head_dim) as usize;
        let num_seqs = meta.seq_page_tables.len();
        let page_stride = meta.seq_page_tables.iter().map(Vec::len).max().unwrap_or(0);
        let table = padded_table(meta.seq_page_tables, page_stride);
        // The kernel reads the page table immediately after the struct: `(uint*)(m + 1)`.
        let base = self.stage_struct(&KvScatterMeta {
            tokens: tokens as u32,
            kv_width: kv_width as u32,
            kv_heads: meta.num_kv_heads,
            head_dim: meta.head_dim,
            block_tokens: meta.block_tokens,
            num_seqs: num_seqs as u32,
            page_stride: page_stride as u32,
            bytes_per_token: bytes_per_token as u32,
            kv_dtype: dtype_tag(kv_dtype)?,
            unified: u32::from(meta.unified_k_as_v),
            page_size: PAGE_SIZE_64K as u32,
            slot_off: slot_off as u32,
        })?;
        let table_off = self.stage_u32s(&table)?;
        debug_assert_eq!(table_off, base + size_of::<KvScatterMeta>() as u64);
        let seq_off = self.stage_u32s(meta.token_seq_indices)?;
        let pos_off = self.stage_u32s(meta.token_positions)?;
        let k_pair = self.resolve(&k.buffer)?;
        let v_pair = match v {
            Some(v_view) => self.resolve(&v_view.buffer)?,
            // Unified slots never read V; re-binding K keeps the argument valid.
            None => k_pair,
        };
        self.push(
            "kv_scatter",
            grid1d(tokens * kv_width),
            (256, 1, 1),
            [
                ptr_arg(k_pair),
                ptr_arg(v_pair),
                self.meta_ptr_arg(seq_off),
                self.meta_ptr_arg(pos_off),
                self.kv_ptr_arg(),
                self.meta_ptr_arg(base),
            ],
        )
    }

    fn sdpa_paged(
        &mut self,
        q: &TensorView,
        slot: StateSlotId,
        meta: &AttnMeta,
        out: &TensorViewMut,
    ) -> Result<()> {
        let (kv_dtype, bytes_per_token, slot_off) = self.kv_slot(slot)?;
        let num_tokens = meta.token_positions.len();
        let num_seqs = meta.seq_page_tables.len();
        let page_stride = meta.seq_page_tables.iter().map(Vec::len).max().unwrap_or(0);
        let table = padded_table(meta.seq_page_tables, page_stride);
        let window = meta.window.unwrap_or(0);
        let splits = sdpa_splits(meta, window);
        let table_off = size_of::<SdpaMeta>().next_multiple_of(META_ALIGN);
        let base = self.stage_struct(&SdpaMeta {
            num_tokens: num_tokens as u32,
            num_q_heads: meta.num_q_heads,
            num_kv_heads: meta.num_kv_heads,
            head_dim: meta.head_dim,
            scale: meta.scale,
            window,
            unified: u32::from(meta.unified_k_as_v),
            kv_dtype: dtype_tag(kv_dtype)?,
            block_tokens: meta.block_tokens,
            num_seqs: num_seqs as u32,
            page_stride: page_stride as u32,
            bytes_per_token: bytes_per_token as u32,
            page_size: PAGE_SIZE_64K as u32,
            table_off: table_off as u32,
            slot_off: slot_off as u32,
            splits: splits as u32,
        })?;
        let staged_table = self.stage_u32s(&table)?;
        debug_assert_eq!(staged_table, base + table_off as u64);
        let seq_off = self.stage_u32s(meta.token_seq_indices)?;
        let pos_off = self.stage_u32s(meta.token_positions)?;
        let q_pair = self.resolve(&q.buffer)?;
        let out_pair = self.resolve(&out.buffer)?;
        #[cfg(all(feature = "cuda", target_os = "linux"))]
        let acc_bytes =
            (num_tokens * meta.num_q_heads as usize * splits * meta.head_dim as usize * 4) as u64;
        #[cfg(all(feature = "cuda", target_os = "linux"))]
        let ms_off = acc_bytes.next_multiple_of(16);
        #[cfg(all(feature = "cuda", target_os = "linux"))]
        let (partials_arg, ms_arg) = (
            self.sdpa_partials_ptr_arg(0),
            self.sdpa_partials_ptr_arg(ms_off),
        );
        #[cfg(not(all(feature = "cuda", target_os = "linux")))]
        let (partials_arg, ms_arg) = (KernelPtr(0), KernelPtr(0));
        self.push(
            "sdpa_paged",
            (
                dim1(num_tokens),
                dim1(meta.num_q_heads as usize),
                dim1(splits),
            ),
            (128, 1, 1),
            [
                ptr_arg(q_pair),
                self.meta_ptr_arg(seq_off),
                self.meta_ptr_arg(pos_off),
                self.kv_ptr_arg(),
                ptr_arg(out_pair),
                partials_arg,
                ms_arg,
                self.meta_ptr_arg(base),
            ],
        )?;
        if splits > 1 {
            self.push(
                "sdpa_reduce",
                (dim1(num_tokens), dim1(meta.num_q_heads as usize), 1),
                (128, 1, 1),
                [
                    ms_arg,
                    partials_arg,
                    ptr_arg(out_pair),
                    self.meta_ptr_arg(base),
                ],
            )?;
        }
        Ok(())
    }

    fn rel_pos_bias(
        &mut self,
        scores: &TensorViewMut,
        bias_table: &TensorView,
        pos: DeviceSlice<u32>,
    ) -> Result<()> {
        if bias_table.dtype != DType::Fp32 {
            return Err(RibnError::TensorFormat(format!(
                "rel_pos_bias table must be fp32, got {:?}",
                bias_table.dtype
            )));
        }
        let rows = pos.len;
        let stride = numel(&scores.shape) / rows.max(1);
        let blen = numel(&bias_table.shape);
        let scores_pair = self.resolve(&scores.buffer)?;
        let table_pair = self.resolve(&bias_table.buffer)?;
        let pos_pair = self.resolve(&pos.buffer)?;
        let base = self.stage_struct(&RelPosBiasMeta {
            rows: rows as u32,
            stride: stride as u32,
            blen: blen as u32,
        })?;
        self.push(
            "rel_pos_bias",
            grid1d(rows * stride),
            (256, 1, 1),
            [
                ptr_arg(scores_pair),
                ptr_arg(table_pair),
                ptr_arg(pos_pair),
                self.meta_ptr_arg(base),
            ],
        )
    }

    fn gdn_step(
        &mut self,
        qkv: &TensorView,
        slot: StateSlotId,
        meta: &RecurrentMeta,
        out: &TensorViewMut,
    ) -> Result<()> {
        self.require_recurrent_slot(slot)?;
        let width = (meta.num_heads * meta.head_dim) as usize;
        let staging = stage_recurrent(meta)?;
        let num_seqs = staging.offs.len() - 1;
        let base = self.alloc_meta(size_of::<GdnMeta>())?;
        let pages_off = self.alloc_meta(staging.pages.len() * size_of::<u32>())?;
        let offs_off = self.alloc_meta(staging.offs.len() * size_of::<u32>())?;
        let tokidx_off = self.alloc_meta(staging.tokidx.len() * size_of::<u32>())?;
        self.write_struct(
            base,
            &GdnMeta {
                num_tokens: meta.token_seq_indices.len() as u32,
                num_seqs: num_seqs as u32,
                width: width as u32,
                state_base: 0,
                page_size: PAGE_SIZE_64K as u32,
                pages_off: (pages_off - base) as u32,
                offs_off: (offs_off - base) as u32,
                tokidx_off: (tokidx_off - base) as u32,
            },
        );
        self.write_u32s(pages_off, &staging.pages);
        self.write_u32s(offs_off, &staging.offs);
        self.write_u32s(tokidx_off, &staging.tokidx);
        let qkv_pair = self.resolve(&qkv.buffer)?;
        let out_pair = self.resolve(&out.buffer)?;
        self.push(
            "gdn_step",
            grid1d(num_seqs * width),
            (256, 1, 1),
            [
                ptr_arg(qkv_pair),
                ptr_arg(out_pair),
                self.kv_ptr_arg(),
                self.meta_ptr_arg(base),
            ],
        )
    }

    fn short_conv_step(
        &mut self,
        x: &TensorView,
        w: &TensorView,
        slot: StateSlotId,
        meta: &RecurrentMeta,
        out: &TensorViewMut,
    ) -> Result<()> {
        self.require_recurrent_slot(slot)?;
        let channels = *x.shape.get(1).ok_or_else(|| {
            RibnError::InvalidArgument("short_conv input must be [tokens, channels]".into())
        })?;
        let k_len = *w.shape.get(1).ok_or_else(|| {
            RibnError::InvalidArgument("short_conv weight must be [channels, k_len]".into())
        })?;
        let staging = stage_recurrent(meta)?;
        let num_seqs = staging.offs.len() - 1;
        let base = self.alloc_meta(size_of::<ShortConvMeta>())?;
        let pages_off = self.alloc_meta(staging.pages.len() * size_of::<u32>())?;
        let offs_off = self.alloc_meta(staging.offs.len() * size_of::<u32>())?;
        let tokidx_off = self.alloc_meta(staging.tokidx.len() * size_of::<u32>())?;
        self.write_struct(
            base,
            &ShortConvMeta {
                num_tokens: meta.token_seq_indices.len() as u32,
                num_seqs: num_seqs as u32,
                channels: channels as u32,
                k_len: k_len as u32,
                w_dtype: dtype_tag(w.dtype)?,
                state_base: 0,
                page_size: PAGE_SIZE_64K as u32,
                pages_off: (pages_off - base) as u32,
                offs_off: (offs_off - base) as u32,
                tokidx_off: (tokidx_off - base) as u32,
            },
        );
        self.write_u32s(pages_off, &staging.pages);
        self.write_u32s(offs_off, &staging.offs);
        self.write_u32s(tokidx_off, &staging.tokidx);
        let x_pair = self.resolve(&x.buffer)?;
        let w_pair = self.resolve(&w.buffer)?;
        let out_pair = self.resolve(&out.buffer)?;
        self.push(
            "short_conv_step",
            grid1d(num_seqs * channels),
            (256, 1, 1),
            [
                ptr_arg(x_pair),
                ptr_arg(w_pair),
                ptr_arg(out_pair),
                self.kv_ptr_arg(),
                self.meta_ptr_arg(base),
            ],
        )
    }

    fn silu_mul(
        &mut self,
        gate: &TensorView,
        up: Option<&TensorView>,
        out: &TensorViewMut,
    ) -> Result<()> {
        self.gated_activation("silu_mul", gate, up, out)
    }

    fn geglu(
        &mut self,
        gate: &TensorView,
        up: Option<&TensorView>,
        out: &TensorViewMut,
    ) -> Result<()> {
        self.gated_activation("geglu", gate, up, out)
    }

    fn top_k_route(
        &mut self,
        logits: &TensorView,
        k: u32,
        routing_out: &mut MoeRoutingBuf,
    ) -> Result<()> {
        let num_tokens = routing_out.num_tokens;
        let num_experts = routing_out.num_experts;
        // The device router keeps one probability per expert in a fixed array.
        if num_experts > 256 || k == 0 || k > num_experts || k != routing_out.top_k {
            return Err(RibnError::InvalidArgument(
                "device routing requires matching top-k in 1..=experts <= 256".into(),
            ));
        }
        // Zero the counts before the atomic accumulation pre-pass the kernel expects.
        let counts_pair = self.resolve(&routing_out.token_counts)?;
        let clear_off = self.stage_struct(&ClearMeta { n: num_experts })?;
        self.push(
            "clear_u32",
            grid1d(num_experts as usize),
            (256, 1, 1),
            [ptr_arg(counts_pair), self.meta_ptr_arg(clear_off)],
        )?;
        let ids_pair = self.resolve(&routing_out.expert_ids)?;
        let weights_pair = self.resolve(&routing_out.expert_weights)?;
        let logits_pair = self.resolve(&logits.buffer)?;
        let base = self.stage_struct(&TopKRouteMeta {
            num_tokens: num_tokens as u32,
            num_experts,
            top_k: k,
        })?;
        self.push(
            "top_k_route",
            (dim1(num_tokens), 1, 1),
            (32, 1, 1),
            [
                ptr_arg(logits_pair),
                ptr_arg(ids_pair),
                ptr_arg(weights_pair),
                ptr_arg(counts_pair),
                self.meta_ptr_arg(base),
            ],
        )
    }

    fn moe_grouped_gemm(
        &mut self,
        x: &TensorView,
        experts: &WeightView,
        routing: &MoeRoutingBuf,
        projection: MoeProjection,
        out: &TensorViewMut,
    ) -> Result<()> {
        projection.validate(routing, x, experts, out)?;
        let out_features = experts.shape[1];
        let in_features = experts.shape[2];
        let (experts_buf, experts_off, w_dtype) = self.weight_parts(experts)?;
        let x_pair = self.resolve(&x.buffer)?;
        let ids_pair = self.resolve(&routing.expert_ids)?;
        let weights_pair = self.resolve(&routing.expert_weights)?;
        let out_pair = self.resolve(&out.buffer)?;
        let base = self.stage_struct(&MoeGemmMeta {
            expand: u32::from(projection == MoeProjection::Expand),
            num_tokens: routing.num_tokens as u32,
            out_features: out_features as u32,
            in_features: in_features as u32,
            top_k: routing.top_k,
            w_dtype: dtype_tag(w_dtype)?,
        })?;
        self.push(
            "moe_grouped_gemm",
            grid1d(routing.num_tokens * out_features),
            (256, 1, 1),
            [
                ptr_arg(x_pair),
                ptr_arg((experts_buf, experts_off)),
                ptr_arg(ids_pair),
                ptr_arg(weights_pair),
                ptr_arg(out_pair),
                self.meta_ptr_arg(base),
            ],
        )
    }

    fn host_lookup_gather(
        &mut self,
        table: &WeightView,
        ids: DeviceSlice<u32>,
        out: &TensorViewMut,
    ) -> Result<()> {
        self.embed(table, ids, out)
    }

    fn sample_greedy(
        &mut self,
        logits: &TensorView,
        softcap: Option<f32>,
        out_tokens: DeviceSlice<u32>,
    ) -> Result<()> {
        let vocab = *logits
            .shape
            .last()
            .ok_or_else(|| RibnError::InvalidArgument("logits must carry a vocab dim".into()))?;
        let rows = *logits
            .shape
            .first()
            .ok_or_else(|| RibnError::InvalidArgument("logits must carry a row dim".into()))?;
        let logits_pair = self.resolve(&logits.buffer)?;
        let out_pair = self.resolve(&out_tokens.buffer)?;
        // Split the vocab scan across blocks: one block per row needed ~300us of
        // latency-bound scalar loads at vocab 262144. ~8192 elements per split,
        // bounded by the persistent partials capacity; splits==1 writes directly.
        #[cfg_attr(not(all(feature = "cuda", target_os = "linux")), allow(unused_mut))]
        let mut splits = vocab.div_ceil(8192).clamp(1, ARGMAX_MAX_SPLITS);
        #[cfg(all(feature = "cuda", target_os = "linux"))]
        if splits > 1 {
            let per_row = rows.saturating_mul(size_of::<u64>());
            if let Some(cap) = ARGMAX_PARTIALS_BYTES.checked_div(per_row.max(1)) {
                splits = splits.min(cap.max(1));
            }
        }
        let base = self.stage_struct(&SampleMeta {
            rows: rows as u32,
            vocab: vocab as u32,
            softcap: softcap.unwrap_or(0.0),
            has_softcap: u32::from(softcap.is_some()),
            splits: splits as u32,
        })?;
        #[cfg(all(feature = "cuda", target_os = "linux"))]
        let partials_arg = self.argmax_partials_ptr_arg();
        #[cfg(not(all(feature = "cuda", target_os = "linux")))]
        let partials_arg = KernelPtr(0);
        self.push(
            "sample_greedy",
            (dim1(rows), dim1(splits), 1),
            (256, 1, 1),
            [
                ptr_arg(logits_pair),
                ptr_arg(out_pair),
                partials_arg,
                self.meta_ptr_arg(base),
            ],
        )?;
        if splits > 1 {
            self.push(
                "argmax_reduce",
                (dim1(rows), 1, 1),
                (32, 1, 1),
                [partials_arg, ptr_arg(out_pair), self.meta_ptr_arg(base)],
            )?;
        }
        Ok(())
    }
}

#[cfg(all(test, feature = "cuda", target_os = "linux"))]
#[test]
#[ignore = "requires a CUDA device and cuBLAS"]
fn projection_groups_share_only_their_own_staging_tile() -> Result<()> {
    use ribn_core::ops::ProjectionInput;
    let mut ops = CudaGpuOps::new(StateLayout::new(vec![], 16)?, 1 << 22, 1)?;
    ops.begin_step(1)?;
    let value = |i: usize| ((i * 61 % 257) as f32 - 120.) / 71.;
    let mut weight = |n| -> Result<WeightView> {
        let bytes: Vec<_> = (0..n * 2560)
            .flat_map(|i| ribn_core::dtype::f32_to_bf16(value(i + n)).to_le_bytes())
            .collect();
        Ok(WeightView {
            buffer: BufferRef::External(ops.register_weight(&bytes)?),
            format: WeightFormat::Dense(DType::Bf16),
            scales: None,
            shape: vec![n, 2560],
        })
    };
    let gain = TensorView {
        buffer: weight(1)?.buffer,
        dtype: DType::Bf16,
        shape: vec![2560],
    };
    let weights = [weight(256)?, weight(512)?, weight(128)?];
    let mut matrix = |cols, seed| -> Result<TensorView> {
        let slice = ops.scratch.alloc_range(17 * cols * 4)?;
        for (i, v) in ops
            .scratch
            .bytes_mut(slice)?
            .as_chunks_mut::<4>()
            .0
            .iter_mut()
            .enumerate()
        {
            *v = value(i + seed).to_le_bytes();
        }
        Ok(TensorView {
            buffer: BufferRef::Scratch(slice),
            dtype: DType::Fp32,
            shape: vec![17, cols],
        })
    };
    let dst = |v: &TensorView| TensorViewMut {
        buffer: v.buffer,
        dtype: v.dtype,
        shape: v.shape.clone(),
    };
    let x = matrix(2560, 2)?;
    let up = matrix(2560, 14)?;
    let tmp = matrix(2560, 0)?;
    let mut pairs = Vec::new();
    for w in weights.iter().chain(&weights[..1]) {
        pairs.push((matrix(w.shape[0], 0)?, matrix(w.shape[0], 0)?));
    }
    let outputs: Vec<_> = pairs.iter().map(|p| dst(&p.1)).collect();
    let norm = |x| ProjectionInput::Norm {
        x,
        weight: &gain,
        eps: 1e-6,
    };
    let group = [
        (&weights[0], &outputs[0]),
        (&weights[1], &outputs[1]),
        (&weights[2], &outputs[2]),
    ];
    assert!(ops.try_project(norm(&x), &[group[0], group[0]]).is_err());
    for (rows, cols) in [(16, 2560), (820, 10240)] {
        let mut v = x.clone();
        v.shape = vec![rows, cols];
        assert!(!ops.try_project(ProjectionInput::GeGlu { gate: &v, up: &v }, &group)?);
    }
    let mut invalid = weights[2].clone();
    invalid.format = WeightFormat::Dense(DType::Fp32);
    assert!(!ops.try_project(norm(&x), &[group[0], (&invalid, &outputs[2])])?);
    assert!(ops.pending.is_empty());
    assert!(ops.try_project(norm(&x), &group)?);
    assert!(ops.try_project(
        ProjectionInput::GeGlu { gate: &x, up: &up },
        &[(&weights[0], &outputs[3])]
    )?);
    ops.rms_norm(&x, &gain, 1e-6, &dst(&tmp))?;
    for (w, pair) in weights.iter().zip(&pairs) {
        ops.linear(&tmp, w, &dst(&pair.0))?;
    }
    ops.geglu(&x, Some(&up), &dst(&tmp))?;
    ops.linear(&tmp, &weights[0], &dst(&pairs[3].0))?;
    ops.sync_scratch()?;
    ops.drain_pending()?;
    for (reference, actual) in pairs {
        let bits = |v| {
            ops.read_f32(v)
                .map(|data| data.into_iter().map(f32::to_bits).collect::<Vec<_>>())
        };
        assert_eq!(bits(&reference)?, bits(&actual)?);
    }
    ops.finish_step();
    Ok(())
}

#[cfg(all(test, feature = "cuda", target_os = "linux"))]
#[test]
#[ignore = "requires a CUDA device"]
fn rms_merge_matches_separate_operations() -> Result<()> {
    use ribn_core::ops::RmsMerge;
    let mut ops = CudaGpuOps::new(StateLayout::new(vec![], 16)?, 1 << 20, 1)?;
    for (step, width, offset, dtype) in [(1, 256, 512, DType::Bf16), (2, 2560, 0, DType::Fp32)] {
        ops.begin_step(step)?;
        let values = |i: usize| ((i * 37 % 101) as f32 - 49.0) / 13.0;
        let mut bytes = Vec::new();
        for i in 0..width {
            let v = values(i);
            if dtype == DType::Bf16 {
                bytes.extend(ribn_core::dtype::f32_to_bf16(v).to_le_bytes());
            } else {
                bytes.extend(v.to_le_bytes());
            }
        }
        let gain = TensorView {
            buffer: BufferRef::External(ops.register_weight(&bytes)?),
            dtype,
            shape: vec![width],
        };
        let mut matrix = |cols, seed| -> Result<TensorView> {
            let slice = ops.scratch.alloc_range(3 * cols * 4)?;
            for (i, item) in ops
                .scratch
                .bytes_mut(slice)?
                .as_chunks_mut::<4>()
                .0
                .iter_mut()
                .enumerate()
            {
                item.copy_from_slice(&values(i + seed).to_le_bytes());
            }
            Ok(TensorView {
                buffer: BufferRef::Scratch(slice),
                dtype: DType::Fp32,
                shape: vec![3, cols],
            })
        };
        let writable = |v: &TensorView| TensorViewMut {
            buffer: v.buffer,
            dtype: v.dtype,
            shape: v.shape.clone(),
        };
        let x = matrix(width + offset, 1)?;
        let skip = matrix(width + offset, 7)?;
        let out = if offset == 0 {
            skip.clone()
        } else {
            matrix(width, 0)?
        };
        let expected = matrix(width, 0)?;
        let tmp = matrix(width, 0)?;
        let next = writable(&x);
        let merge = RmsMerge {
            x: &x,
            skip: &skip,
            offset,
            weight: &gain,
            eps: 1e-6,
            x_scale: if offset == 0 { 1.0 } else { 0.0197 },
            skip_scale: if offset == 0 { 1.0 } else { 16.0 },
            scale: 0.731,
            out: &writable(&out),
            next: (offset == 0).then_some((&gain, &next)),
        };
        if offset != 0 {
            let mut compact = next.clone();
            compact.shape[1] = width;
            assert!(
                ops.try_rms_merge(&RmsMerge {
                    next: Some((&gain, &compact)),
                    ..merge
                })
                .is_err()
            );
            assert!(!ops.try_rms_merge(&RmsMerge { offset: 1, ..merge })?);
            assert!(ops.pending.is_empty());
        }
        ops.narrow_copy(&skip, offset, merge.skip_scale, &writable(&expected))?;
        ops.narrow_copy(&x, offset, merge.x_scale, &writable(&tmp))?;
        ops.rms_norm(&tmp, &gain, merge.eps, &writable(&tmp))?;
        ops.residual_add(&writable(&expected), &tmp, merge.scale)?;
        if merge.next.is_some() {
            ops.rms_norm(&expected, &gain, merge.eps, &writable(&tmp))?;
        }
        assert!(ops.try_rms_merge(&merge)?);
        ops.sync_scratch()?;
        ops.drain_pending()?;
        let bits = |v| {
            ops.read_f32(v)
                .map(|data| data.into_iter().map(f32::to_bits).collect::<Vec<_>>())
        };
        assert_eq!(bits(&expected)?, bits(&out)?);
        if merge.next.is_some() {
            assert_eq!(bits(&tmp)?, bits(&x)?);
        }
        ops.finish_step();
    }
    Ok(())
}

#[cfg(all(test, feature = "cuda", target_os = "linux"))]
#[test]
#[ignore = "requires a CUDA device"]
fn timing_events_are_unique_until_drain_and_reused_afterward() -> Result<()> {
    let mut ops = CudaGpuOps::new(StateLayout::new(vec![], 16)?, 4096, 1)?;
    ops.step_timing = true;
    let ptr = KernelPtr(device_ptr_of(&ops.scratch_dev, &ops.stream));
    let mut total = 0;
    let mut first_pool = None;
    for (step, launches) in [(1, 2049), (2, 3)] {
        ops.begin_step(step)?;
        let offset = ops.stage_struct(&NarrowCopyMeta {
            rows: 1,
            src_cols: 1,
            out_cols: 1,
            col_offset: 0,
            scale: 1.0,
        })?;
        for _ in 0..launches {
            ops.push(
                "narrow_copy",
                (1, 1, 1),
                (256, 1, 1),
                [ptr, ptr, ops.meta_ptr_arg(offset)],
            )?;
        }
        ops.sync_scratch()?;
        ops.drain_pending()?;
        ops.finish_step();
        total += launches;
        assert_eq!(ops.timing_kernels["narrow_copy"].0, total);
        assert!(ops.pending.is_empty());
        // The elapsed-time reads above also require every queried event
        // to have been recorded; a skipped pair fails on the first drain.
        assert_eq!(ops.timing_events.len(), 4098);
        assert_eq!(
            *first_pool.get_or_insert_with(|| ops.timing_events.clone()),
            ops.timing_events
        );
        assert_eq!(
            ops.timing_events
                .iter()
                .collect::<std::collections::HashSet<_>>()
                .len(),
            4098
        );
    }
    Ok(())
}
