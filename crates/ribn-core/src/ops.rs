//! Compact zero-alloc, zero-sync `GpuOps` trait (~18 portable ops) and bump-reset `ScratchArena`.

use crate::dtype::{DType, WeightFormat};
use crate::error::{Result, RibnError};
use crate::memory::PageId;
use crate::state::StateSlotId;

/// Pre-allocated bump-reset scratch arena guaranteeing zero heap/device allocations inside
/// `ModelInstance::forward_step`.
#[derive(Debug)]
pub struct ScratchArena {
    buf: Vec<u8>,
    offset: usize,
    high_water_mark: usize,
    alignment: usize,
    /// Slices handed out via [`ScratchArena::bytes_mut`] since the last reset/take, in
    /// write order. GPU backends copy only these host-written ranges to the device.
    dirty: Vec<ScratchSlice>,
}

impl ScratchArena {
    /// Create a pre-allocated bump-reset scratch arena of `capacity_bytes` with `alignment`
    /// (must be a power of two, e.g., 64 or 256 bytes).
    pub fn new(capacity_bytes: usize, alignment: usize) -> Result<Self> {
        if alignment == 0 || !alignment.is_power_of_two() {
            return Err(RibnError::InvalidConfig(format!(
                "ScratchArena alignment must be a power of two, got {alignment}"
            )));
        }
        Ok(Self {
            buf: vec![0u8; capacity_bytes],
            offset: 0,
            high_water_mark: 0,
            alignment,
            dirty: Vec::new(),
        })
    }

    #[must_use]
    pub fn capacity(&self) -> usize {
        self.buf.len()
    }

    #[must_use]
    pub const fn used(&self) -> usize {
        self.offset
    }

    #[must_use]
    pub const fn high_water_mark(&self) -> usize {
        self.high_water_mark
    }

    /// Reset the bump pointer to 0 at step end without freeing backing memory.
    pub fn reset(&mut self) {
        self.offset = 0;
        self.dirty.clear();
    }

    /// Drain the slices handed out via [`ScratchArena::bytes_mut`] since the last
    /// reset or take. GPU backends use this to copy only host-written ranges to the
    /// device instead of the whole arena high-water mark each step.
    pub fn take_dirty_slices(&mut self) -> Vec<ScratchSlice> {
        std::mem::take(&mut self.dirty)
    }

    /// Reserve an aligned `(byte_offset, byte_len)` range inside the scratch arena.
    pub fn alloc_range(&mut self, bytes: usize) -> Result<ScratchSlice> {
        let mask = self.alignment - 1;
        let aligned = (self
            .offset
            .checked_add(mask)
            .ok_or_else(|| RibnError::OutOfMemory("ScratchArena offset overflow".into()))?)
            & !mask;
        let end = aligned.checked_add(bytes).ok_or_else(|| {
            RibnError::OutOfMemory("ScratchArena allocation size overflow".into())
        })?;
        if end > self.buf.len() {
            return Err(RibnError::OutOfMemory(format!(
                "ScratchArena exhausted: requested {bytes} bytes at offset {aligned}, capacity {}",
                self.buf.len()
            )));
        }
        self.offset = end;
        if end > self.high_water_mark {
            self.high_water_mark = end;
        }
        Ok(ScratchSlice {
            offset: aligned,
            len: bytes,
        })
    }

    /// Borrow an immutable byte slice for a previously allocated [`ScratchSlice`].
    pub fn bytes(&self, slice: ScratchSlice) -> Result<&[u8]> {
        self.buf
            .get(slice.offset..slice.offset + slice.len)
            .ok_or_else(|| RibnError::InvalidArgument("ScratchSlice out of bounds".into()))
    }

    /// Borrow a mutable byte slice for a previously allocated [`ScratchSlice`].
    ///
    /// Records the slice as host-written (see [`ScratchArena::take_dirty_slices`]);
    /// callers that only read must use [`ScratchArena::bytes`] so device sync stays
    /// limited to ranges the host actually produced this step.
    pub fn bytes_mut(&mut self, slice: ScratchSlice) -> Result<&mut [u8]> {
        let out = self
            .buf
            .get_mut(slice.offset..slice.offset + slice.len)
            .ok_or_else(|| RibnError::InvalidArgument("ScratchSlice out of bounds".into()))?;
        self.dirty.push(slice);
        Ok(out)
    }
}

/// Non-owning offset/length range inside a [`ScratchArena`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct ScratchSlice {
    pub offset: usize,
    pub len: usize,
}

/// Identifier of an immutable or mutable tensor buffer owned by `ScratchArena`, `WeightStore`,
/// or a backend buffer table.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum BufferRef {
    Scratch(ScratchSlice),
    External(u64),
}

/// Non-owning read-only tensor view.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TensorView {
    pub buffer: BufferRef,
    pub dtype: DType,
    pub shape: Vec<usize>,
}

/// Non-owning mutable tensor view.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TensorViewMut {
    pub buffer: BufferRef,
    pub dtype: DType,
    pub shape: Vec<usize>,
}

/// Non-owning read-only weight tensor view carrying per-tensor [`WeightFormat`] and optional
/// scale buffer reference.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WeightView {
    pub buffer: BufferRef,
    pub scales: Option<BufferRef>,
    pub format: WeightFormat,
    pub shape: Vec<usize>,
}

/// Non-owning device-resident typed slice handle (e.g., token IDs or positions).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DeviceSlice<T> {
    pub buffer: BufferRef,
    pub len: usize,
    pub _marker: std::marker::PhantomData<T>,
}

impl<T> DeviceSlice<T> {
    #[must_use]
    pub const fn new(buffer: BufferRef, len: usize) -> Self {
        Self {
            buffer,
            len,
            _marker: std::marker::PhantomData,
        }
    }
}

/// Rotary position embedding specification (supports standard, partial, and proportional `RoPE`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RopeSpec {
    pub head_dim: u32,
    pub rotary_dim: u32,
    pub theta: f32,
    pub proportional: bool,
    pub interleaved: bool,
}

/// Attention execution metadata for paged ragged SDPA / SWA / QSA.
#[derive(Clone, Debug, PartialEq)]
pub struct AttnMeta<'a> {
    pub num_q_heads: u32,
    pub num_kv_heads: u32,
    pub head_dim: u32,
    pub scale: f32,
    pub window: Option<u32>,
    pub unified_k_as_v: bool,
    /// Per-token sequence index and logical position within that sequence.
    pub token_seq_indices: &'a [u32],
    pub token_positions: &'a [u32],
    /// One page table per sequence for this KV group.
    pub seq_page_tables: &'a [Vec<PageId>],
    pub block_tokens: u32,
}

/// Recurrent-step metadata (GDN / `ShortConv`) mapping each token row to its request state page.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RecurrentMeta {
    pub num_heads: u32,
    pub head_dim: u32,
    pub token_seq_indices: Vec<u32>,
    pub seq_recurrent_pages: Vec<Vec<PageId>>,
}

/// Which side of a routed nonlinearity this expert projection implements.
/// Route rows are flattened in token-major, then top-k slot order.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MoeProjection {
    /// Project each token once per selected expert without route weights.
    Expand,
    /// Project each route row with its own expert and sum weighted outputs per token.
    Reduce,
}

impl MoeProjection {
    /// Check the packed expert and activation geometry before dispatch.
    pub fn validate(
        self,
        routing: &MoeRoutingBuf,
        x: &TensorView,
        experts: &WeightView,
        out: &TensorViewMut,
    ) -> Result<()> {
        let invalid = || RibnError::InvalidArgument("invalid routed projection geometry".into());
        let &[count, n, k] = experts.shape.as_slice() else {
            return Err(invalid());
        };
        let tokens = routing.num_tokens;
        let routes = tokens
            .checked_mul(routing.top_k as usize)
            .ok_or_else(invalid)?;
        let (inputs, outputs) = match self {
            Self::Expand => (tokens, routes),
            Self::Reduce => (routes, tokens),
        };
        if count != routing.num_experts as usize
            || routing.top_k > routing.num_experts
            || routes == 0
            || n == 0
            || k == 0
            || x.dtype != DType::Fp32
            || out.dtype != DType::Fp32
            || x.shape != [inputs, k]
            || out.shape != [outputs, n]
            || inputs.checked_mul(k).is_none_or(|v| v > u32::MAX as usize)
            || outputs.checked_mul(n).is_none_or(|v| v > u32::MAX as usize)
            || count
                .checked_mul(n)
                .and_then(|v| v.checked_mul(k))
                .is_none()
        {
            return Err(invalid());
        }
        Ok(())
    }
}

/// On-device `MoE` routing buffer references (counts/offsets written by `top_k_route` and consumed
/// by `moe_grouped_gemm` with zero host sync).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MoeRoutingBuf {
    pub expert_ids: BufferRef,
    pub expert_weights: BufferRef,
    pub token_counts: BufferRef,
    pub num_tokens: usize,
    pub top_k: u32,
    pub num_experts: u32,
}

/// Output tensor returned by `ModelInstance::forward_step` (typically logits `[emit_rows, vocab]`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DeviceTensor {
    pub view: TensorView,
}

/// Row-wise residual update. Take matching column windows from two FP32
/// matrices, then write `(skip * skip_scale + RMS(x * x_scale)) * scale`.
/// Optionally normalize that new residual for the next projection as well.
/// Both norms use the same epsilon. The output width selects the window.
///
/// Activations live in scratch, gains in external buffers. The output
/// may overwrite a full, unscaled skip. The optional next destination
/// may overwrite x only with identical row layout. No other input/output
/// or output/output overlap is allowed.
pub struct RmsMerge<'a> {
    pub x: &'a TensorView,
    pub skip: &'a TensorView,
    pub offset: usize,
    pub x_scale: f32,
    pub skip_scale: f32,
    pub weight: &'a TensorView,
    pub eps: f32,
    pub scale: f32,
    pub out: &'a TensorViewMut,
    pub next: Option<(&'a TensorView, &'a TensorViewMut)>,
}

/// A single-use activation shared by a group of dense projections.
/// No intermediate activation escapes the group. A merge always publishes
/// its residual (`out`); when `next` is present its normalized value feeds
/// the projections and the next destination is disposable workspace.
#[derive(Clone, Copy)]
pub enum ProjectionInput<'a> {
    Norm {
        x: &'a TensorView,
        weight: &'a TensorView,
        eps: f32,
    },
    Merge(&'a RmsMerge<'a>),
    GeGlu {
        gate: &'a TensorView,
        up: &'a TensorView,
    },
}

/// Compact ~18-op portable execution surface implemented by `ribn-cuda`, `ribn-metal`, and
/// `CpuRefBackend`.
///
/// Invariant 5: inside `ModelInstance::forward_step`, no op may allocate host/device memory or
/// synchronize to host. All intermediates live in `ScratchArena`.
pub trait GpuOps {
    /// Read back a tensor as host `f32` values (diagnostics and qualification
    /// probes). Backends without a readback path return an execution error.
    fn read_tensor_f32(&mut self, _view: &TensorView) -> Result<Vec<f32>> {
        Err(RibnError::Execution(
            "read_tensor_f32 unsupported by this backend".into(),
        ))
    }
    fn scratch(&mut self) -> &mut ScratchArena;

    fn embed(
        &mut self,
        weight: &WeightView,
        ids: DeviceSlice<u32>,
        out: &TensorViewMut,
    ) -> Result<()>;

    fn rms_norm(
        &mut self,
        x: &TensorView,
        w: &TensorView,
        eps: f32,
        out: &TensorViewMut,
    ) -> Result<()>;

    fn add_rms_norm(
        &mut self,
        x: &TensorViewMut,
        res: &TensorView,
        w: &TensorView,
        eps: f32,
        out: &TensorViewMut,
    ) -> Result<()>;

    fn residual_add(&mut self, x: &TensorViewMut, res: &TensorView, scale: f32) -> Result<()>;

    /// Return false without enqueueing work if this merge needs the portable path.
    fn try_rms_merge(&mut self, _merge: &RmsMerge<'_>) -> Result<bool> {
        Ok(false)
    }

    /// Copy a column slice of a row-major `[rows, src_cols]` tensor into a
    /// contiguous `[rows, out_cols]` output (`out_cols` from `out.shape[1]`),
    /// starting at `col_offset` and multiplying by `scale`.
    ///
    /// `src` and `out` must not alias.
    fn narrow_copy(
        &mut self,
        src: &TensorView,
        col_offset: usize,
        scale: f32,
        out: &TensorViewMut,
    ) -> Result<()>;

    /// Enqueue the producer and every projection together, or decline
    /// without side effects. Destinations are disjoint from one another
    /// and any live residual. Errors after submission are not retryable.
    fn try_project(
        &mut self,
        _input: ProjectionInput<'_>,
        _outputs: &[(&WeightView, &TensorViewMut)],
    ) -> Result<bool> {
        Ok(false)
    }

    fn linear(&mut self, x: &TensorView, w: &WeightView, out: &TensorViewMut) -> Result<()>;

    fn rope(&mut self, qk: &TensorViewMut, pos: DeviceSlice<u32>, spec: RopeSpec) -> Result<()>;

    fn kv_scatter(
        &mut self,
        k: &TensorView,
        v: Option<&TensorView>,
        slot: StateSlotId,
        meta: &AttnMeta,
    ) -> Result<()>;

    fn sdpa_paged(
        &mut self,
        q: &TensorView,
        slot: StateSlotId,
        meta: &AttnMeta,
        out: &TensorViewMut,
    ) -> Result<()>;

    fn rel_pos_bias(
        &mut self,
        scores: &TensorViewMut,
        bias_table: &TensorView,
        pos: DeviceSlice<u32>,
    ) -> Result<()>;

    fn gdn_step(
        &mut self,
        qkv: &TensorView,
        slot: StateSlotId,
        meta: &RecurrentMeta,
        out: &TensorViewMut,
    ) -> Result<()>;

    fn short_conv_step(
        &mut self,
        x: &TensorView,
        w: &TensorView,
        slot: StateSlotId,
        meta: &RecurrentMeta,
        out: &TensorViewMut,
    ) -> Result<()>;

    /// `out[r, j] = silu(gate[r, j]) * up[r, j]`.
    /// When `up` is `None`, `gate` is interleaved `[rows, 2 * width]` (`[gate_r, up_r]` per row).
    /// When `up` is `Some(u)`, `gate` and `u` are separate `[rows, width]` tensors; `out` may alias `gate`.
    fn silu_mul(
        &mut self,
        gate: &TensorView,
        up: Option<&TensorView>,
        out: &TensorViewMut,
    ) -> Result<()>;

    /// `out[r, j] = gelu_pytorch_tanh(gate[r, j]) * up[r, j]`.
    /// When `up` is `None`, `gate` is interleaved `[rows, 2 * width]` (`[gate_r, up_r]` per row).
    /// When `up` is `Some(u)`, `gate` and `u` are separate `[rows, width]` tensors; `out` may alias `gate`.
    fn geglu(
        &mut self,
        gate: &TensorView,
        up: Option<&TensorView>,
        out: &TensorViewMut,
    ) -> Result<()>;

    fn top_k_route(
        &mut self,
        logits: &TensorView,
        k: u32,
        routing_out: &mut MoeRoutingBuf,
    ) -> Result<()>;

    fn moe_grouped_gemm(
        &mut self,
        x: &TensorView,
        experts: &WeightView,
        routing: &MoeRoutingBuf,
        projection: MoeProjection,
        out: &TensorViewMut,
    ) -> Result<()>;

    fn host_lookup_gather(
        &mut self,
        table: &WeightView,
        ids: DeviceSlice<u32>,
        out: &TensorViewMut,
    ) -> Result<()>;

    fn sample_greedy(
        &mut self,
        logits: &TensorView,
        softcap: Option<f32>,
        out_tokens: DeviceSlice<u32>,
    ) -> Result<()>;
}
