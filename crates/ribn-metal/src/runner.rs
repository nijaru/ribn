//! Apple Silicon Metal backend (macOS): deferred-encode [`GpuOps`] plus a synchronous
//! [`ModelRunner`].
//!
//! [`MetalGpuOps`] never executes inside `ModelInstance::forward_step`: every op stages its
//! `#[repr(C)]` metadata (plus any host-built index arrays) into a shared meta buffer, resolves
//! its operands at the shader's fixed buffer indices, and appends a [`PendingDispatch`].
//! [`MetalModelRunner`] syncs host scratch to the GPU once per step, submits every pending
//! dispatch in a single command buffer, waits for completion, and samples greedily on the host.
//!
//! The whole module is `#[cfg]`-gated so non-macOS hosts build `ribn-metal` with zero GPU
//! dependencies (the module is then empty).

#![cfg(target_os = "macos")]

use std::collections::HashMap;
use std::mem::{size_of, size_of_val};
use std::sync::Arc;

use metal::{
    Buffer, CommandQueue, ComputePipelineState, Device, Library, MTLResourceOptions, MTLSize,
};
use ribn_core::dtype::{bf16_to_f32, fp8_e4m3_to_f32, fp8_e5m2_to_f32, fp16_to_f32};
use ribn_core::{
    AttnMeta, BufferRef, DType, DeviceSlice, DeviceTensor, FenceId, GpuOps, GrammarMaskRegistry,
    ModelRunner, MoeRoutingBuf, OpCapabilities, PAGE_SIZE_64K, PageId, ParallelConfig,
    RankStepPlan, RecurrentMeta, Result, RibnError, RopeSpec, ScratchArena, ScratchSlice,
    StateLayout, StateSlotId, StateSlotSpec, StepOutput, TensorView, TensorViewMut, TokenLogprobs,
    WeightFormat, WeightStore, WeightView, logprob_of_token, sample_from_logits, sampling_uniform,
    top_logprobs_for_row,
};
use ribn_models::{ModelArchitecture, ModelInstance, ModelPlan};

/// Alignment of the host scratch arena (matches the Metal buffer alignment guarantee).
const SCRATCH_ALIGN: usize = 256;
/// Capacity of the shared per-step metadata region staged into `meta_gpu`.
const META_CAPACITY: usize = 1024 * 1024;
/// Alignment for staged metadata; every meta struct and array is `u32`/`f32`-only.
const META_ALIGN: usize = 4;

/// The kernels compiled into `ribn_metal.metallib` by `build.rs`.
const KERNELS: [&str; 19] = [
    "embed_gather",
    "rms_norm",
    "add_rms_norm",
    "residual_add",
    "narrow_copy",
    "linear_gemv",
    "linear_gemm",
    "rope",
    "kv_scatter",
    "sdpa_paged",
    "silu_mul",
    "geglu",
    "top_k_route",
    "clear_u32",
    "moe_grouped_gemm",
    "gdn_step",
    "short_conv_step",
    "rel_pos_bias",
    "sample_greedy",
];

// ---------------------------------------------------------------------------
// Metadata structs mirroring `shaders/ops.metal` exactly
// ---------------------------------------------------------------------------

#[repr(C)]
struct EmbedMeta {
    n: u32,
    hidden: u32,
    w_dtype: u32,
}

#[repr(C)]
struct RmsNormMeta {
    rows: u32,
    d: u32,
    eps: f32,
    w_dtype: u32,
}

#[repr(C)]
struct AddRmsNormMeta {
    rows: u32,
    d: u32,
    eps: f32,
    w_dtype: u32,
}

#[repr(C)]
struct ResidualAddMeta {
    n: u32,
    scale: f32,
}

#[repr(C)]
struct NarrowCopyMeta {
    rows: u32,
    src_cols: u32,
    col_offset: u32,
    out_cols: u32,
    scale: f32,
}

#[repr(C)]
struct LinearMeta {
    rows: u32,
    out_features: u32,
    in_features: u32,
    w_dtype: u32,
}

#[repr(C)]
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
}

#[repr(C)]
struct ActMeta {
    rows: u32,
    cols: u32,
    split: u32,
}

#[repr(C)]
struct TopKRouteMeta {
    num_tokens: u32,
    num_experts: u32,
    top_k: u32,
}

#[repr(C)]
struct ClearMeta {
    n: u32,
}

#[repr(C)]
struct MoeGemmMeta {
    num_tokens: u32,
    out_features: u32,
    in_features: u32,
    top_k: u32,
    w_dtype: u32,
}

#[repr(C)]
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
struct RelPosBiasMeta {
    rows: u32,
    stride: u32,
    blen: u32,
}

#[repr(C)]
struct SampleMeta {
    rows: u32,
    vocab: u32,
    softcap: f32,
    has_softcap: u32,
}

// ---------------------------------------------------------------------------
// Deferred dispatch
// ---------------------------------------------------------------------------

/// One encoded kernel launch: pipeline, operand bindings `(buffer index, buffer, byte offset)`,
/// and the threadgroup/grid sizes the shader expects.
pub struct PendingDispatch {
    pipeline: ComputePipelineState,
    binds: Vec<(usize, Buffer, u64)>,
    grid: MTLSize,
    tgg: MTLSize,
}

/// Per-sequence recurrent staging arrays (pages, per-seq token offsets, token indices).
struct RecurrentStaging {
    pages: Vec<u32>,
    offs: Vec<u32>,
    tokidx: Vec<u32>,
}

/// Map a [`DType`] onto the shader's dtype tag (`0` = f32, `1` = bf16).
fn dtype_tag(dtype: DType) -> Result<u32> {
    match dtype {
        DType::Fp32 => Ok(0),
        DType::Bf16 => Ok(1),
        other => Err(RibnError::TensorFormat(format!(
            "Metal kernels support fp32/bf16 elements only, got {other:?}"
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

// ---------------------------------------------------------------------------
// MetalGpuOps
// ---------------------------------------------------------------------------

/// Apple Silicon [`GpuOps`] backend.
///
/// Ops encode only: metadata is staged into [`Self::meta_gpu`], operands resolve to
/// `(buffer, offset)` pairs, and each launch appends a [`PendingDispatch`]. The runner submits
/// everything in one command buffer after syncing host scratch to the GPU.
pub struct MetalGpuOps {
    device: Device,
    queue: CommandQueue,
    /// Compiled kernel library; kept alive for the backend's lifetime.
    #[allow(dead_code)]
    library: Library,
    pipelines: HashMap<&'static str, ComputePipelineState>,
    scratch: ScratchArena,
    scratch_gpu: Buffer,
    weights: HashMap<u64, Buffer>,
    next_weight_id: u64,
    /// Unified physical page arena (KV tokens and recurrent state share `PageId` space).
    kv_gpu: Buffer,
    meta_gpu: Buffer,
    meta_off: usize,
    pending: Vec<PendingDispatch>,
    layout: StateLayout,
}

impl MetalGpuOps {
    /// Create the backend over a `scratch_bytes` host arena and `kv_pages` 64 KiB GPU pages.
    ///
    /// # Errors
    /// Propagates scratch validation failures and Metal device/library/pipeline setup errors.
    pub fn new(layout: StateLayout, scratch_bytes: usize, kv_pages: u32) -> Result<Self> {
        let device = Device::system_default()
            .ok_or_else(|| RibnError::Execution("no default Metal device".into()))?;
        let queue = device.new_command_queue();
        let library = device
            .new_library_with_file(env!("RIBN_METAL_METALLIB"))
            .map_err(|err| RibnError::Execution(format!("failed to load ribn metallib: {err}")))?;
        let mut pipelines = HashMap::with_capacity(KERNELS.len());
        for &kernel in &KERNELS {
            let function = library.get_function(kernel, None).map_err(|err| {
                RibnError::Execution(format!("metallib is missing kernel {kernel}: {err}"))
            })?;
            let pipeline = device
                .new_compute_pipeline_state_with_function(&function)
                .map_err(|err| {
                    RibnError::Execution(format!("failed to build pipeline for {kernel}: {err}"))
                })?;
            pipelines.insert(kernel, pipeline);
        }
        let scratch = ScratchArena::new(scratch_bytes, SCRATCH_ALIGN)?;
        let options = MTLResourceOptions::StorageModeShared;
        let scratch_gpu = device.new_buffer(scratch_bytes as u64, options);
        let kv_gpu = device.new_buffer(u64::from(kv_pages) * PAGE_SIZE_64K as u64, options);
        let meta_gpu = device.new_buffer(META_CAPACITY as u64, options);
        Ok(Self {
            device,
            queue,
            library,
            pipelines,
            scratch,
            scratch_gpu,
            weights: HashMap::new(),
            next_weight_id: 1,
            kv_gpu,
            meta_gpu,
            meta_off: 0,
            pending: Vec::new(),
            layout,
        })
    }

    /// Register a raw weight payload as a shared GPU buffer under a fresh external id.
    ///
    /// # Errors
    /// Propagates buffer length conversion failures.
    pub fn register_weight(&mut self, bytes: &[u8]) -> Result<u64> {
        let buffer = self
            .device
            .new_buffer(bytes.len() as u64, MTLResourceOptions::StorageModeShared);
        if !bytes.is_empty() {
            // SAFETY: the buffer was just allocated with exactly `bytes.len()` shared bytes.
            unsafe {
                std::ptr::copy_nonoverlapping(
                    bytes.as_ptr(),
                    buffer.contents().cast::<u8>(),
                    bytes.len(),
                );
            }
        }
        let id = self.next_weight_id;
        self.next_weight_id = self.next_weight_id.saturating_add(1);
        self.weights.insert(id, buffer);
        Ok(id)
    }

    /// Borrow the encoded-but-unsubmitted dispatches (tests and future overlap paths).
    #[must_use]
    pub fn pending(&self) -> &[PendingDispatch] {
        &self.pending
    }

    /// Read a [`TensorView`] back as exact `f32` values from its Metal buffer.
    ///
    /// # Errors
    /// Propagates unknown-buffer and out-of-range failures.
    pub fn read_f32(&self, view: &TensorView) -> Result<Vec<f32>> {
        let (buffer, offset) = self.resolve(&view.buffer)?;
        let count = numel(&view.shape);
        let elem = view.dtype.byte_size();
        let needed = count.saturating_mul(elem);
        let start = offset as usize;
        if start.saturating_add(needed) > buffer.length() as usize {
            return Err(RibnError::InvalidArgument(format!(
                "tensor needs {needed} bytes at offset {start}, buffer holds {}",
                buffer.length()
            )));
        }
        // SAFETY: `contents` spans the whole buffer and `start..start + needed` is in bounds.
        let src = unsafe {
            std::slice::from_raw_parts((buffer.contents().cast::<u8>()).add(start), needed)
        };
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
                for &byte in src {
                    out.push(fp8_e4m3_to_f32(byte));
                }
            }
            DType::Fp8E5M2 => {
                for &byte in src {
                    out.push(fp8_e5m2_to_f32(byte));
                }
            }
        }
        Ok(out)
    }

    fn resolve(&self, r: &BufferRef) -> Result<(Buffer, u64)> {
        match r {
            BufferRef::Scratch(slice) => Ok((self.scratch_gpu.clone(), slice.offset as u64)),
            BufferRef::External(id) => self
                .weights
                .get(id)
                .map(|buffer| (buffer.clone(), 0))
                .ok_or_else(|| RibnError::NotFound(format!("external buffer {id} not found"))),
        }
    }

    fn weight_parts(&self, weight: &WeightView) -> Result<(Buffer, u64, DType)> {
        let dtype = match weight.format {
            WeightFormat::Dense(dtype) => dtype,
            other => {
                return Err(RibnError::TensorFormat(format!(
                    "Metal kernels require dense weights, got {other:?}"
                )));
            }
        };
        let (buffer, offset) = self.resolve(&weight.buffer)?;
        Ok((buffer, offset, dtype))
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

    fn alloc_meta(&mut self, bytes: usize) -> Result<usize> {
        self.meta_off = self.meta_off.next_multiple_of(META_ALIGN);
        let end = self.meta_off.saturating_add(bytes);
        if end > META_CAPACITY {
            return Err(RibnError::OutOfMemory(format!(
                "meta region exhausted: {end} bytes needed, capacity {META_CAPACITY}"
            )));
        }
        let off = self.meta_off;
        self.meta_off = end;
        Ok(off)
    }

    fn write_struct<T>(&self, off: usize, value: &T) {
        // SAFETY: `alloc_meta` reserved `size_of::<T>()` bytes at `off`, and `T` is
        // `repr(C)` + `Copy`, so a raw byte copy is the exact struct image.
        unsafe {
            std::ptr::copy_nonoverlapping(
                std::ptr::from_ref(value).cast::<u8>(),
                (self.meta_gpu.contents().cast::<u8>()).add(off),
                size_of::<T>(),
            );
        }
    }

    fn write_u32s(&self, off: usize, values: &[u32]) {
        // SAFETY: `alloc_meta` reserved `values.len() * size_of::<u32>()` bytes at `off`.
        unsafe {
            std::ptr::copy_nonoverlapping(
                values.as_ptr().cast::<u8>(),
                (self.meta_gpu.contents().cast::<u8>()).add(off),
                size_of_val(values),
            );
        }
    }

    fn stage_struct<T>(&mut self, value: &T) -> Result<usize> {
        let off = self.alloc_meta(size_of::<T>())?;
        self.write_struct(off, value);
        Ok(off)
    }

    fn stage_u32s(&mut self, values: &[u32]) -> Result<usize> {
        let off = self.alloc_meta(size_of_val(values))?;
        self.write_u32s(off, values);
        Ok(off)
    }

    fn push(
        &mut self,
        kernel: &'static str,
        binds: Vec<(usize, Buffer, u64)>,
        grid: MTLSize,
        tgg: MTLSize,
    ) -> Result<()> {
        let pipeline = self
            .pipelines
            .get(kernel)
            .cloned()
            .ok_or_else(|| RibnError::Execution(format!("pipeline {kernel} is missing")))?;
        self.pending.push(PendingDispatch {
            pipeline,
            binds,
            grid,
            tgg,
        });
        Ok(())
    }

    // -- step lifecycle ----------------------------------------------------

    /// Reset the host scratch bump pointer, the meta bump pointer, and the dispatch list.
    pub fn begin_step(&mut self) {
        self.scratch.reset();
        self.meta_off = 0;
        self.pending.clear();
    }

    /// Copy the host scratch arena's high-water range into the shared GPU buffer.
    ///
    /// # Errors
    /// Propagates scratch range failures.
    pub fn sync_scratch(&self) -> Result<()> {
        let high_water = self.scratch.high_water_mark();
        if high_water == 0 {
            return Ok(());
        }
        let bytes = self.scratch.bytes(ScratchSlice {
            offset: 0,
            len: high_water,
        })?;
        // SAFETY: `scratch_gpu` holds `scratch.capacity() >= high_water` shared bytes and
        // `bytes.len() == high_water` by construction.
        unsafe {
            std::ptr::copy_nonoverlapping(
                bytes.as_ptr(),
                self.scratch_gpu.contents().cast::<u8>(),
                high_water,
            );
        }
        Ok(())
    }

    /// Submit every pending dispatch in one command buffer and wait for completion.
    pub fn drain_pending(&self) {
        metal::objc::rc::autoreleasepool(|| {
            let command_buffer = self.queue.new_command_buffer();
            let encoder = command_buffer.new_compute_command_encoder();
            for dispatch in &self.pending {
                encoder.set_compute_pipeline_state(&dispatch.pipeline);
                for (index, buffer, offset) in &dispatch.binds {
                    encoder.set_buffer(*index as u64, Some(&**buffer), *offset);
                }
                encoder.dispatch_thread_groups(dispatch.grid, dispatch.tgg);
            }
            encoder.end_encoding();
            command_buffer.commit();
            command_buffer.wait_until_completed();
        });
    }
}

impl GpuOps for MetalGpuOps {
    fn read_tensor_f32(&mut self, view: &TensorView) -> Result<Vec<f32>> {
        self.read_f32(view)
    }

    fn capabilities(&self) -> OpCapabilities {
        OpCapabilities {
            supports_fp8: false,
            supports_mxfp8: false,
            supports_nvfp4: false,
            supports_cuda_graph: false,
            supports_async_overlap: false,
        }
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
        let (ids_buf, ids_off) = self.resolve(&ids.buffer)?;
        let (out_buf, out_off) = self.resolve(&out.buffer)?;
        let base = self.stage_struct(&EmbedMeta {
            n: ids.len as u32,
            hidden: hidden as u32,
            w_dtype: dtype_tag(w_dtype)?,
        })?;
        self.push(
            "embed_gather",
            vec![
                (0, w_buf, w_off),
                (1, ids_buf, ids_off),
                (2, out_buf, out_off),
                (3, self.meta_gpu.clone(), base as u64),
            ],
            MTLSize::new((ids.len * hidden) as u64, 1, 1),
            MTLSize::new(256, 1, 1),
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
        let (x_buf, x_off) = self.resolve(&x.buffer)?;
        let (w_buf, w_off) = self.resolve(&w.buffer)?;
        let (out_buf, out_off) = self.resolve(&out.buffer)?;
        let base = self.stage_struct(&RmsNormMeta {
            rows: rows as u32,
            d: d as u32,
            eps,
            w_dtype: dtype_tag(w.dtype)?,
        })?;
        self.push(
            "rms_norm",
            vec![
                (0, x_buf, x_off),
                (1, w_buf, w_off),
                (2, out_buf, out_off),
                (3, self.meta_gpu.clone(), base as u64),
            ],
            MTLSize::new(rows as u64, 1, 1),
            MTLSize::new(256, 1, 1),
        )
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
        let (x_buf, x_off) = self.resolve(&x.buffer)?;
        let (res_buf, res_off) = self.resolve(&res.buffer)?;
        let (w_buf, w_off) = self.resolve(&w.buffer)?;
        let (out_buf, out_off) = self.resolve(&out.buffer)?;
        let base = self.stage_struct(&AddRmsNormMeta {
            rows: rows as u32,
            d: d as u32,
            eps,
            w_dtype: dtype_tag(w.dtype)?,
        })?;
        self.push(
            "add_rms_norm",
            vec![
                (0, x_buf, x_off),
                (1, res_buf, res_off),
                (2, w_buf, w_off),
                (3, out_buf, out_off),
                (4, self.meta_gpu.clone(), base as u64),
            ],
            MTLSize::new(rows as u64, 1, 1),
            MTLSize::new(256, 1, 1),
        )
    }

    fn residual_add(&mut self, x: &TensorViewMut, res: &TensorView, scale: f32) -> Result<()> {
        let n = numel(&x.shape);
        let (x_buf, x_off) = self.resolve(&x.buffer)?;
        let (res_buf, res_off) = self.resolve(&res.buffer)?;
        let base = self.stage_struct(&ResidualAddMeta { n: n as u32, scale })?;
        self.push(
            "residual_add",
            vec![
                (0, x_buf, x_off),
                (1, res_buf, res_off),
                (2, self.meta_gpu.clone(), base as u64),
            ],
            MTLSize::new(n as u64, 1, 1),
            MTLSize::new(256, 1, 1),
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
        let (src_buf, src_off) = self.resolve(&src.buffer)?;
        let (out_buf, out_off) = self.resolve(&out.buffer)?;
        let base = self.stage_struct(&NarrowCopyMeta {
            rows: rows as u32,
            src_cols: src_cols as u32,
            col_offset: col_offset as u32,
            out_cols: out_cols as u32,
            scale,
        })?;
        self.push(
            "narrow_copy",
            vec![
                (0, src_buf, src_off),
                (1, out_buf, out_off),
                (2, self.meta_gpu.clone(), base as u64),
            ],
            MTLSize::new((rows * out_cols) as u64, 1, 1),
            MTLSize::new(256, 1, 1),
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
        let (x_buf, x_off) = self.resolve(&x.buffer)?;
        let (out_buf, out_off) = self.resolve(&out.buffer)?;
        let base = self.stage_struct(&LinearMeta {
            rows: rows as u32,
            out_features: out_features as u32,
            in_features: in_features as u32,
            w_dtype: dtype_tag(w_dtype)?,
        })?;
        let (kernel, grid, tgg) = if rows == 1 {
            (
                "linear_gemv",
                MTLSize::new(1, out_features as u64, 1),
                MTLSize::new(32, 1, 1),
            )
        } else {
            (
                "linear_gemm",
                MTLSize::new(
                    rows.div_ceil(16) as u64,
                    out_features.div_ceil(16) as u64,
                    1,
                ),
                MTLSize::new(16, 16, 1),
            )
        };
        self.push(
            kernel,
            vec![
                (0, x_buf, x_off),
                (1, w_buf, w_off),
                (2, out_buf, out_off),
                (3, self.meta_gpu.clone(), base as u64),
            ],
            grid,
            tgg,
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
        let (qk_buf, qk_off) = self.resolve(&qk.buffer)?;
        let (pos_buf, pos_off) = self.resolve(&pos.buffer)?;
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
            vec![
                (0, qk_buf, qk_off),
                (1, pos_buf, pos_off),
                (2, self.meta_gpu.clone(), base as u64),
            ],
            MTLSize::new((tokens * heads * n_half as usize) as u64, 1, 1),
            MTLSize::new(256, 1, 1),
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
        let table = padded_table(&meta.seq_page_tables, page_stride);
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
        debug_assert_eq!(table_off, base + size_of::<KvScatterMeta>());
        let seq_off = self.stage_u32s(&meta.token_seq_indices)?;
        let pos_off = self.stage_u32s(&meta.token_positions)?;
        let (k_buf, k_off) = self.resolve(&k.buffer)?;
        let (v_buf, v_off) = match v {
            Some(v_view) => self.resolve(&v_view.buffer)?,
            // Unified slots never read V; re-binding K keeps the argument valid.
            None => (k_buf.clone(), k_off),
        };
        self.push(
            "kv_scatter",
            vec![
                (0, k_buf, k_off),
                (1, v_buf, v_off),
                (2, self.meta_gpu.clone(), seq_off as u64),
                (3, self.meta_gpu.clone(), pos_off as u64),
                (4, self.kv_gpu.clone(), 0),
                (5, self.meta_gpu.clone(), base as u64),
            ],
            MTLSize::new((tokens * kv_width) as u64, 1, 1),
            MTLSize::new(256, 1, 1),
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
        let table = padded_table(&meta.seq_page_tables, page_stride);
        let table_off = size_of::<SdpaMeta>().next_multiple_of(META_ALIGN);
        let base = self.stage_struct(&SdpaMeta {
            num_tokens: num_tokens as u32,
            num_q_heads: meta.num_q_heads,
            num_kv_heads: meta.num_kv_heads,
            head_dim: meta.head_dim,
            scale: meta.scale,
            window: meta.window.unwrap_or(0),
            unified: u32::from(meta.unified_k_as_v),
            kv_dtype: dtype_tag(kv_dtype)?,
            block_tokens: meta.block_tokens,
            num_seqs: num_seqs as u32,
            page_stride: page_stride as u32,
            bytes_per_token: bytes_per_token as u32,
            page_size: PAGE_SIZE_64K as u32,
            table_off: table_off as u32,
            slot_off: slot_off as u32,
        })?;
        let staged_table = self.stage_u32s(&table)?;
        debug_assert_eq!(staged_table, base + table_off);
        let seq_off = self.stage_u32s(&meta.token_seq_indices)?;
        let pos_off = self.stage_u32s(&meta.token_positions)?;
        let (q_buf, q_off) = self.resolve(&q.buffer)?;
        let (out_buf, out_off) = self.resolve(&out.buffer)?;
        self.push(
            "sdpa_paged",
            vec![
                (0, q_buf, q_off),
                (1, self.meta_gpu.clone(), seq_off as u64),
                (2, self.meta_gpu.clone(), pos_off as u64),
                (3, self.kv_gpu.clone(), 0),
                (4, out_buf, out_off),
                (5, self.meta_gpu.clone(), base as u64),
            ],
            MTLSize::new(num_tokens as u64, u64::from(meta.num_q_heads), 1),
            MTLSize::new(128, 1, 1),
        )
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
        let (scores_buf, scores_off) = self.resolve(&scores.buffer)?;
        let (table_buf, table_off) = self.resolve(&bias_table.buffer)?;
        let (pos_buf, pos_off) = self.resolve(&pos.buffer)?;
        let base = self.stage_struct(&RelPosBiasMeta {
            rows: rows as u32,
            stride: stride as u32,
            blen: blen as u32,
        })?;
        self.push(
            "rel_pos_bias",
            vec![
                (0, scores_buf, scores_off),
                (1, table_buf, table_off),
                (2, pos_buf, pos_off),
                (3, self.meta_gpu.clone(), base as u64),
            ],
            MTLSize::new((rows * stride) as u64, 1, 1),
            MTLSize::new(256, 1, 1),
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
        let (qkv_buf, qkv_off) = self.resolve(&qkv.buffer)?;
        let (out_buf, out_off) = self.resolve(&out.buffer)?;
        self.push(
            "gdn_step",
            vec![
                (0, qkv_buf, qkv_off),
                (1, out_buf, out_off),
                (2, self.kv_gpu.clone(), 0),
                (3, self.meta_gpu.clone(), base as u64),
            ],
            MTLSize::new((num_seqs * width) as u64, 1, 1),
            MTLSize::new(256, 1, 1),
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
        let (x_buf, x_off) = self.resolve(&x.buffer)?;
        let (w_buf, w_off) = self.resolve(&w.buffer)?;
        let (out_buf, out_off) = self.resolve(&out.buffer)?;
        self.push(
            "short_conv_step",
            vec![
                (0, x_buf, x_off),
                (1, w_buf, w_off),
                (2, out_buf, out_off),
                (3, self.kv_gpu.clone(), 0),
                (4, self.meta_gpu.clone(), base as u64),
            ],
            MTLSize::new((num_seqs * channels) as u64, 1, 1),
            MTLSize::new(256, 1, 1),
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
        // Zero the counts before the atomic accumulation pre-pass the shader expects.
        let (counts_buf, counts_off) = self.resolve(&routing_out.token_counts)?;
        let clear_off = self.stage_struct(&ClearMeta { n: num_experts })?;
        self.push(
            "clear_u32",
            vec![
                (0, counts_buf.clone(), counts_off),
                (1, self.meta_gpu.clone(), clear_off as u64),
            ],
            MTLSize::new(u64::from(num_experts), 1, 1),
            MTLSize::new(256, 1, 1),
        )?;
        let (ids_buf, ids_off) = self.resolve(&routing_out.expert_ids)?;
        let (weights_buf, weights_off) = self.resolve(&routing_out.expert_weights)?;
        let (logits_buf, logits_off) = self.resolve(&logits.buffer)?;
        let base = self.stage_struct(&TopKRouteMeta {
            num_tokens: num_tokens as u32,
            num_experts,
            top_k: k,
        })?;
        self.push(
            "top_k_route",
            vec![
                (0, logits_buf, logits_off),
                (1, ids_buf, ids_off),
                (2, weights_buf, weights_off),
                (3, counts_buf, counts_off),
                (4, self.meta_gpu.clone(), base as u64),
            ],
            MTLSize::new(num_tokens as u64, 1, 1),
            MTLSize::new(32, 1, 1),
        )
    }

    fn moe_grouped_gemm(
        &mut self,
        x: &TensorView,
        experts: &WeightView,
        routing: &MoeRoutingBuf,
        out: &TensorViewMut,
    ) -> Result<()> {
        if experts.shape.len() != 3 {
            return Err(RibnError::InvalidArgument(
                "packed expert weights must be 3D [num_experts, out, in]".into(),
            ));
        }
        let out_features = experts.shape[1];
        let in_features = experts.shape[2];
        let (experts_buf, experts_off, w_dtype) = self.weight_parts(experts)?;
        let (x_buf, x_off) = self.resolve(&x.buffer)?;
        let (ids_buf, ids_off) = self.resolve(&routing.expert_ids)?;
        let (weights_buf, weights_off) = self.resolve(&routing.expert_weights)?;
        let (out_buf, out_off) = self.resolve(&out.buffer)?;
        let base = self.stage_struct(&MoeGemmMeta {
            num_tokens: routing.num_tokens as u32,
            out_features: out_features as u32,
            in_features: in_features as u32,
            top_k: routing.top_k,
            w_dtype: dtype_tag(w_dtype)?,
        })?;
        self.push(
            "moe_grouped_gemm",
            vec![
                (0, x_buf, x_off),
                (1, experts_buf, experts_off),
                (2, ids_buf, ids_off),
                (3, weights_buf, weights_off),
                (4, out_buf, out_off),
                (5, self.meta_gpu.clone(), base as u64),
            ],
            MTLSize::new((routing.num_tokens * out_features) as u64, 1, 1),
            MTLSize::new(256, 1, 1),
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

    fn all_reduce_sum(&mut self, _buf: &TensorViewMut) -> Result<()> {
        // Single-rank Milestone 1: no collective to run.
        Ok(())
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
        let (logits_buf, logits_off) = self.resolve(&logits.buffer)?;
        let (out_buf, out_off) = self.resolve(&out_tokens.buffer)?;
        let base = self.stage_struct(&SampleMeta {
            rows: rows as u32,
            vocab: vocab as u32,
            softcap: softcap.unwrap_or(0.0),
            has_softcap: u32::from(softcap.is_some()),
        })?;
        self.push(
            "sample_greedy",
            vec![
                (0, logits_buf, logits_off),
                (1, out_buf, out_off),
                (2, self.meta_gpu.clone(), base as u64),
            ],
            MTLSize::new(rows as u64, 1, 1),
            MTLSize::new(256, 1, 1),
        )
    }
}

impl MetalGpuOps {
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
        let (gate_buf, gate_off) = self.resolve(&gate.buffer)?;
        let (up_buf, up_off, split, n_half) = match up {
            Some(up_view) => {
                if up_view.shape != gate.shape {
                    return Err(RibnError::InvalidArgument(format!(
                        "{kernel}: split gate {:?} and up {:?} shapes differ",
                        gate.shape, up_view.shape
                    )));
                }
                let (buf, off) = self.resolve(&up_view.buffer)?;
                (buf, off, 1u32, cols)
            }
            None => (gate_buf.clone(), gate_off, 0u32, cols / 2),
        };
        let (out_buf, out_off) = self.resolve(&out.buffer)?;
        let base = self.stage_struct(&ActMeta {
            rows: rows as u32,
            cols: cols as u32,
            split,
        })?;
        self.push(
            kernel,
            vec![
                (0, gate_buf, gate_off),
                (1, up_buf, up_off),
                (2, out_buf, out_off),
                (3, self.meta_gpu.clone(), base as u64),
            ],
            MTLSize::new((rows * n_half) as u64, 1, 1),
            MTLSize::new(256, 1, 1),
        )
    }
}

// ---------------------------------------------------------------------------
// MetalModelRunner
// ---------------------------------------------------------------------------

/// Synchronous single-device [`ModelRunner`] over [`MetalGpuOps`].
///
/// Mirrors [`CpuRefModelRunner`](ribn_models::CpuRefModelRunner): one [`ModelInstance`], one
/// backend, weights registered once at construction, and host-side greedy sampling after the
/// command buffer completes.
pub struct MetalModelRunner {
    instance: Box<dyn ModelInstance>,
    backend: MetalGpuOps,
    layout: StateLayout,
    next_fence: u64,
    grammar_masks: Option<Arc<GrammarMaskRegistry>>,
}

impl MetalModelRunner {
    /// Build an instance, register its weights as shared Metal buffers, and bind resolved views.
    ///
    /// # Errors
    /// Propagates Metal setup failures, architecture build failures, and missing weights.
    pub fn new(
        arch: &Arc<dyn ModelArchitecture>,
        plan: &ModelPlan,
        mut store: WeightStore,
        scratch_bytes: usize,
        kv_pages: u32,
    ) -> Result<Self> {
        let layout = plan.state_layout.clone();
        let mut backend = MetalGpuOps::new(layout.clone(), scratch_bytes, kv_pages)?;
        let instance = arch.build(plan, Arc::new(store.clone()))?;

        let mut cache: HashMap<String, WeightView> = HashMap::new();
        instance.bind_weights(&mut |name| {
            if let Some(view) = cache.get(name) {
                return Ok(view.clone());
            }
            let stored = store.take(name).ok_or_else(|| {
                RibnError::NotFound(format!("weight store is missing tensor: {name}"))
            })?;
            let id = backend.register_weight(&stored.data)?;
            let scales = stored
                .scales
                .as_ref()
                .map(|s| backend.register_weight(s).map(BufferRef::External))
                .transpose()?;
            let view = WeightView {
                buffer: BufferRef::External(id),
                scales,
                format: stored.format,
                shape: stored.shape.clone(),
            };
            cache.insert(name.to_owned(), view.clone());
            Ok(view)
        })?;

        Ok(Self {
            instance,
            backend,
            layout,
            next_fence: 1,
            grammar_masks: None,
        })
    }

    /// Borrow the Metal backend (tests read activations through it).
    #[must_use]
    pub const fn backend(&self) -> &MetalGpuOps {
        &self.backend
    }

    /// Mutably borrow the Metal backend.
    pub fn backend_mut(&mut self) -> &mut MetalGpuOps {
        &mut self.backend
    }

    /// Borrow the wrapped model instance.
    #[must_use]
    pub fn instance(&self) -> &dyn ModelInstance {
        self.instance.as_ref()
    }

    /// Execute one step, keeping the pre-sampling logits.
    ///
    /// Mirrors [`CpuRefModelRunner::execute_step_with_logits`](ribn_models::CpuRefModelRunner):
    /// the returned tensor lives in the scratch arena and is only valid until the next step.
    ///
    /// # Errors
    /// Propagates forward execution, submission, and sampling failures.
    pub fn execute_step_with_logits(
        &mut self,
        plans: &[RankStepPlan],
    ) -> Result<(StepOutput, DeviceTensor)> {
        let [plan] = plans else {
            return Err(RibnError::InvalidConfig(format!(
                "MetalModelRunner executes a single rank per step, got {} plans",
                plans.len()
            )));
        };
        self.backend.begin_step();
        let logits = self.instance.forward_step(plan, &mut self.backend)?;
        self.backend.sync_scratch()?;
        self.backend.drain_pending();

        let mut dims = logits.view.shape.iter().rev();
        let vocab = *dims
            .next()
            .ok_or_else(|| RibnError::Execution("logits tensor is missing a vocab dim".into()))?;
        let rows: usize = dims.product();
        let all = self.backend.read_f32(&logits.view)?;
        if all.len() != rows * vocab {
            return Err(RibnError::Execution(format!(
                "logits tensor holds {} values, expected {rows}x{vocab}",
                all.len()
            )));
        }

        let softcap = self.instance.logit_softcap();
        // The instance returns logits compacted to emitting rows only (last
        // row of each emitting segment, in plan order); consume them in order.
        let mut sampled_tokens = Vec::new();
        let mut top_logprobs: Vec<ribn_core::RequestTopLogprobs> = Vec::new();
        let mut emit_row = 0usize;
        for seq in &plan.seqs {
            if seq.emit_token && !seq.token_ids.is_empty() {
                if emit_row >= rows {
                    return Err(RibnError::Execution(
                        "model emitted fewer logit rows than the step planned".into(),
                    ));
                }
                let row = &all[emit_row * vocab..emit_row * vocab + vocab];
                let mask = match seq.grammar_mask {
                    Some(handle) => {
                        let registry = self.grammar_masks.as_ref().ok_or_else(|| {
                            RibnError::Execution(
                                "grammar-constrained sequences require an installed GrammarMaskRegistry"
                                    .into(),
                            )
                        })?;
                        Some(registry.get(handle).ok_or_else(|| {
                            RibnError::Execution(format!(
                                "no grammar mask published for handle {}",
                                handle.0
                            ))
                        })?)
                    }
                    None => None,
                };
                let position = seq.position_offset + seq.token_ids.len() as u32;
                let uniform = sampling_uniform(seq.sampling.seed, position);
                let token =
                    sample_from_logits(row, softcap, mask.as_deref(), &seq.sampling, uniform)
                        .ok_or_else(|| {
                            RibnError::Execution("no finite logit available to sample".into())
                        })?;
                if let Some(k) = seq.sampling.top_logprobs {
                    let sampled_logprob = logprob_of_token(row, softcap, mask.as_deref(), token)
                        .ok_or_else(|| {
                            RibnError::Execution("sampled token has no logprob".into())
                        })?;
                    top_logprobs.push((
                        seq.req_id,
                        TokenLogprobs {
                            sampled_logprob,
                            top: top_logprobs_for_row(
                                row,
                                softcap,
                                mask.as_deref(),
                                usize::from(k),
                            ),
                        },
                    ));
                }
                sampled_tokens.push((seq.req_id, vec![token]));
                emit_row += 1;
            }
        }
        if emit_row != rows {
            return Err(RibnError::Execution(format!(
                "model emitted {rows} logit rows for {emit_row} emitting seqs"
            )));
        }

        let fence = FenceId(self.next_fence);
        self.next_fence = self.next_fence.saturating_add(1);
        Ok((
            StepOutput {
                step_id: plan.step_id,
                fence_id: fence,
                sampled_tokens,
                top_logprobs: (!top_logprobs.is_empty()).then_some(top_logprobs),
            },
            logits,
        ))
    }
}

impl ModelRunner for MetalModelRunner {
    fn state_layout(&self) -> &StateLayout {
        &self.layout
    }

    fn parallel_config(&self) -> ParallelConfig {
        ParallelConfig::single_device()
    }

    fn execute_step(&mut self, plans: &[RankStepPlan]) -> Result<StepOutput> {
        self.execute_step_with_logits(plans)
            .map(|(output, _logits)| output)
    }

    fn wait_fence(&self, _fence_id: FenceId) -> Result<()> {
        // `execute_step` waits for command-buffer completion before returning.
        Ok(())
    }

    fn set_grammar_masks(&mut self, masks: Arc<GrammarMaskRegistry>) {
        self.grammar_masks = Some(masks);
    }
}
