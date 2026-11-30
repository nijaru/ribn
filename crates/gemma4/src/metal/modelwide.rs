//! Model-wide single-command-buffer Metal engine for Gemma 4 with Paged KV & Prefix Caching.
//!
//! Keeps weights, paged per-owner KV pools (`KV_PAGE_TOKENS = 16`), `RoPE` inverse
//! frequencies, and batch scratch resident on the Apple GPU. Encodes an entire
//! packed multi-sequence forward pass (mixed prefill + decode) into one
//! `MTLCommandBuffer` with zero per-step buffer allocations, zero CPU KV copies,
//! and automatic zero-copy prefix reuse across turns and concurrent requests.

use super::activation::GeluTable;
use super::kv_pool::{KV_PAGE_TOKENS, PagedKvPool, PrefixCacheStats};
use super::{bf16_f32, f32_value, metal_error, usize_to_f32};
pub use crate::paged_executor::{PackedStepItem, PackedStepOutput};
use crate::{
    AttentionKind, Gemma4Config, Gemma4Error, Gemma4Source, Gemma4SourceEncoding, LayerParameter,
    ParameterId,
};
use engine_metal::{
    MetalBf16Buffer, MetalBf16Executor, MetalDeviceBf16, MetalDeviceU32, MetalFastSession,
    MetalQuantWeight,
};
use ribn_foundation::{BlockPoolError, BytePool};
use std::{collections::BTreeMap, sync::Arc};

mod batch_scratch;
mod execution_backing;
mod kv_backing;
mod resident_backing;
mod weight_plan;
use resident_backing::{ResidentBacking, ResidentLayout};

/// Weight quantization policy for `Gemma4MetalModelWide`.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum Gemma4MetalQuant {
    /// Full unconverted BF16 weights (exact BF16 reference precision).
    #[default]
    Bf16,
    /// 8-bit affine group-64 quantization for all compatible 2D weights and embeddings.
    Q8,
    /// 4-bit affine group-64 quantization for all compatible 2D weights and embeddings.
    Q4,
}

impl Gemma4MetalQuant {
    /// Resolve an optional explicit quantization override against a validated source's
    /// native encoding.
    ///
    /// - When `requested` is `None`, matches the package's native precision (`Bf16` for
    ///   BF16 packages, `Q8` for pre-quantized 8-bit packages, `Q4` for pre-quantized 4-bit).
    /// - When `requested` is `Some(q)` on a BF16 package, allows `Bf16` or online `Q8`/`Q4`.
    /// - When `requested` is `Some(q)` on a pre-quantized package, accepts only the matching
    ///   native precision and rejects mismatches explicitly rather than re-quantizing.
    ///
    /// # Errors
    /// Returns [`Gemma4Error`] when `requested` conflicts with a pre-quantized source.
    pub fn resolve_for_source(
        requested: Option<Self>,
        source: Gemma4SourceEncoding,
    ) -> Result<Self, Gemma4Error> {
        let native = match source {
            Gemma4SourceEncoding::Bf16 => Self::Bf16,
            Gemma4SourceEncoding::AffineQ8G64 => Self::Q8,
            Gemma4SourceEncoding::AffineQ4G64 => Self::Q4,
        };
        match (source, requested) {
            (_, None) => Ok(native),
            (Gemma4SourceEncoding::Bf16, Some(q)) => Ok(q),
            (_, Some(q)) if q == native => Ok(q),
            (_, Some(q)) => Err(Gemma4Error::new(
                "quantize",
                format!(
                    "pre-quantized {source:?} package cannot be loaded with --quantize {q:?}; omit --quantize or match the package's native precision ({native:?})"
                ),
            )),
        }
    }
}

struct ModelWideWeights {
    bf16: BTreeMap<ParameterId, MetalBf16Buffer>,
    quant: BTreeMap<ParameterId, MetalQuantWeight>,
    bytes: u64,
    config: Gemma4Config,
}

impl ModelWideWeights {
    const fn config(&self) -> &Gemma4Config {
        &self.config
    }

    const fn bytes(&self) -> u64 {
        self.bytes
    }

    fn bf16_param(&self, id: ParameterId) -> Result<&MetalBf16Buffer, Gemma4Error> {
        self.bf16.get(&id).ok_or_else(|| {
            Gemma4Error::new("Metal modelwide", format!("missing BF16 parameter {id:?}"))
        })
    }

    fn layer_bf16(
        &self,
        layer: usize,
        parameter: LayerParameter,
    ) -> Result<&MetalBf16Buffer, Gemma4Error> {
        self.bf16_param(ParameterId::Layer { layer, parameter })
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "dispatches BF16 or quantized linear projection over explicit session bindings"
    )]
    fn encode_linear(
        &self,
        session: &mut MetalFastSession<'_>,
        input: &MetalDeviceBf16,
        id: ParameterId,
        output: &MetalDeviceBf16,
        rows: usize,
        columns: usize,
        inner: usize,
    ) -> Result<(), Gemma4Error> {
        if let Some(qw) = self.quant.get(&id) {
            session
                .linear_quant(input, qw, output, rows, columns, inner)
                .map_err(|e| metal_error(&e))
        } else {
            let w = self.bf16_param(id)?;
            session
                .linear(input, w, output, rows, columns, inner)
                .map_err(|e| metal_error(&e))
        }
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "dispatches BF16 or quantized dual equal-shape linear projection (K+V) with M=1 fusion"
    )]
    fn encode_dual_linear(
        &self,
        session: &mut MetalFastSession<'_>,
        input: &MetalDeviceBf16,
        id_a: ParameterId,
        id_b: ParameterId,
        out_a: &MetalDeviceBf16,
        out_b: &MetalDeviceBf16,
        rows: usize,
        columns: usize,
        inner: usize,
    ) -> Result<(), Gemma4Error> {
        if rows == 1 {
            if let (Some(qa), Some(qb)) = (self.quant.get(&id_a), self.quant.get(&id_b))
                && qa.kind() == qb.kind()
            {
                return session
                    .dual_linear_quant_m1(input, qa, qb, out_a, out_b, columns, inner)
                    .map_err(|e| metal_error(&e));
            }
            if let (Some(wa), Some(wb)) = (self.bf16.get(&id_a), self.bf16.get(&id_b)) {
                return session
                    .dual_linear_m1(input, wa, wb, out_a, out_b, columns, inner)
                    .map_err(|e| metal_error(&e));
            }
        }
        self.encode_linear(session, input, id_a, out_a, rows, columns, inner)?;
        self.encode_linear(session, input, id_b, out_b, rows, columns, inner)
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "dispatches fused M=1 Gate+Up+GeGLU or unfused batched path"
    )]
    fn encode_gate_up_geglu(
        &self,
        session: &mut MetalFastSession<'_>,
        input: &MetalDeviceBf16,
        gate_id: ParameterId,
        up_id: ParameterId,
        gelu_table: &MetalBf16Buffer,
        gate_out: &MetalDeviceBf16,
        up_scratch: &MetalDeviceBf16,
        error_flag: &MetalDeviceU32,
        rows: usize,
        columns: usize,
        inner: usize,
    ) -> Result<(), Gemma4Error> {
        if rows == 1 {
            if let (Some(qg), Some(qu)) = (self.quant.get(&gate_id), self.quant.get(&up_id))
                && qg.kind() == qu.kind()
            {
                return session
                    .gate_up_geglu_quant_m1(
                        input, qg, qu, gelu_table, gate_out, error_flag, columns, inner,
                    )
                    .map_err(|e| metal_error(&e));
            }
            if let (Some(wg), Some(wu)) = (self.bf16.get(&gate_id), self.bf16.get(&up_id)) {
                return session
                    .gate_up_geglu_m1(
                        input, wg, wu, gelu_table, gate_out, error_flag, columns, inner,
                    )
                    .map_err(|e| metal_error(&e));
            }
        }
        self.encode_linear(session, input, gate_id, gate_out, rows, columns, inner)?;
        self.encode_linear(session, input, up_id, up_scratch, rows, columns, inner)?;
        session
            .geglu_table(
                gate_out,
                up_scratch,
                0,
                gelu_table,
                gate_out,
                error_flag,
                rows * columns,
            )
            .map_err(|e| metal_error(&e))
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "dispatches fused M=1 linear+GeGLU (PleGate) or unfused batched path"
    )]
    fn encode_linear_geglu(
        &self,
        session: &mut MetalFastSession<'_>,
        input: &MetalDeviceBf16,
        gate_id: ParameterId,
        up_in: &MetalDeviceBf16,
        up_offset_elems: usize,
        gelu_table: &MetalBf16Buffer,
        output: &MetalDeviceBf16,
        error_flag: &MetalDeviceU32,
        rows: usize,
        columns: usize,
        inner: usize,
    ) -> Result<(), Gemma4Error> {
        if rows == 1 {
            if let Some(qg) = self.quant.get(&gate_id) {
                return session
                    .linear_geglu_quant_m1(
                        input,
                        qg,
                        up_in,
                        up_offset_elems,
                        gelu_table,
                        output,
                        error_flag,
                        columns,
                        inner,
                    )
                    .map_err(|e| metal_error(&e));
            }
            if let Some(wg) = self.bf16.get(&gate_id) {
                return session
                    .linear_geglu_m1(
                        input,
                        wg,
                        up_in,
                        up_offset_elems,
                        gelu_table,
                        output,
                        error_flag,
                        columns,
                        inner,
                    )
                    .map_err(|e| metal_error(&e));
            }
        }
        self.encode_linear(session, input, gate_id, output, rows, columns, inner)?;
        session
            .geglu_table(
                output,
                up_in,
                up_offset_elems,
                gelu_table,
                output,
                error_flag,
                rows * columns,
            )
            .map_err(|e| metal_error(&e))
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "dispatches BF16 or quantized embedding gather over explicit session bindings"
    )]
    fn encode_embed(
        &self,
        session: &mut MetalFastSession<'_>,
        token_ids: &MetalDeviceU32,
        id: ParameterId,
        output: &MetalDeviceBf16,
        rows: usize,
        width: usize,
        scale: f32,
    ) -> Result<(), Gemma4Error> {
        if let Some(qw) = self.quant.get(&id) {
            session
                .embed_gather_quant(token_ids, qw, output, rows, width, scale)
                .map_err(|e| metal_error(&e))
        } else {
            let tbl = self.bf16_param(id)?;
            session
                .embed_gather(token_ids, tbl, output, rows, width, scale)
                .map_err(|e| metal_error(&e))
        }
    }
}

/// Default serving bounds for model-wide Metal execution.
///
/// With paged KV (`KV_PAGE_TOKENS = 16`), `2048` physical blocks hold `32,768`
/// pooled tokens (~1.84 GiB for Gemma 4 E4B across all 24 KV-owner layers) while
/// supporting up to `16,384`-token single-sequence contexts, `16` concurrent
/// sequences, and zero-copy shared prefix blocks.
pub const DEFAULT_METAL_MAX_SEQUENCES: usize = 16;
pub const DEFAULT_METAL_MAX_POSITIONS: usize = 16_384;
pub const DEFAULT_METAL_MAX_BATCH_TOKENS: usize = 512;
pub const DEFAULT_METAL_KV_BLOCKS: usize = 2048;

/// Physical resource bounds for one `Gemma4MetalModelWide` instance.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Gemma4MetalModelWideConfig {
    pub max_sequences: usize,
    pub max_positions: usize,
    pub max_batch_tokens: usize,
    /// Number of physical `KV_PAGE_TOKENS`-token KV blocks in the shared pool.
    /// `0` auto-sizes up to `DEFAULT_METAL_KV_BLOCKS`, with enough pages for at
    /// least one full sequence.
    pub num_kv_blocks: usize,
    /// Weight quantization policy (`Bf16` default, or `Q8`/`Q4` affine group-64).
    pub quant: Gemma4MetalQuant,
}

impl Default for Gemma4MetalModelWideConfig {
    fn default() -> Self {
        Self {
            max_sequences: DEFAULT_METAL_MAX_SEQUENCES,
            max_positions: DEFAULT_METAL_MAX_POSITIONS,
            max_batch_tokens: DEFAULT_METAL_MAX_BATCH_TOKENS,
            num_kv_blocks: DEFAULT_METAL_KV_BLOCKS,
            quant: Gemma4MetalQuant::Bf16,
        }
    }
}

/// Requested lengths of resident buffers for a native Metal layout. This
/// calculation makes no device allocation or availability guarantee.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Gemma4MetalLayoutReport {
    pub limits: Gemma4MetalModelWideConfig,
    pub weights_bytes: u64,
    pub kv_bytes: u64,
    pub resident_bytes: u64,
}

fn default_kv_blocks(max_sequences: usize, max_pages_per_seq: usize) -> usize {
    max_sequences
        .saturating_mul(max_pages_per_seq)
        .min(DEFAULT_METAL_KV_BLOCKS)
        .max(max_pages_per_seq)
}

struct SlotState {
    position: usize,
    blocks: Vec<usize>,
    tokens: Vec<u32>,
    cached_pages: usize,
    last_node: u64,
}

/// Model-wide Gemma 4 Metal engine with paged KV pool, radix prefix caching, and continuous batching.
pub struct Gemma4MetalModelWide {
    executor: MetalBf16Executor,
    // Present in every live model. Drop can move the whole backing into quarantine.
    backing: Option<ResidentBacking>,
    last_kv_owner: usize,
    kv_pool: PagedKvPool,
    max_pages_per_seq: usize,
    slots: Vec<Option<SlotState>>,
    limits: Gemma4MetalModelWideConfig,
    // Reusable host staging vectors to avoid per-step heap allocations.
    host_tokens: Vec<u32>,
    host_slots: Vec<u32>,
    host_pos: Vec<u32>,
    host_out_rows: Vec<u32>,
    host_out_slots: Vec<u32>,
    host_out_pos: Vec<u32>,
    host_page_row: Vec<u32>,
    faulted: bool,
}

impl Drop for Gemma4MetalModelWide {
    fn drop(&mut self) {
        if self.executor.retire_failure().is_err()
            && let Some(backing) = self.backing.take()
        {
            // The native owner also quarantines any unresolved command. Retain
            // this backing *and* its charge rather than granting the bytes again.
            std::mem::forget(backing);
        }
    }
}

impl Gemma4MetalModelWide {
    /// Load weights and pre-allocate paged KV and scratch on Metal, using a
    /// private authority for this model's resident buffers.
    ///
    /// # Errors
    /// Rejects invalid limits, device/compilation failure, weight load failure, or OOM.
    pub fn load(
        source: &Gemma4Source,
        limits: Gemma4MetalModelWideConfig,
    ) -> Result<Self, Gemma4Error> {
        Self::load_inner(source, limits, None)
    }

    /// Prepare the native model after reserving its resident weights, constants,
    /// K/V and batch scratch buffer lengths from a caller-supplied authority.
    /// Host staging, pipeline state and driver overhead are outside this grant.
    /// It does not change page or slot limits.
    ///
    /// # Errors
    /// Also rejects a closed or insufficient authority before device preparation.
    pub fn load_with_resident_authority(
        source: &Gemma4Source,
        limits: Gemma4MetalModelWideConfig,
        authority: &Arc<BytePool>,
    ) -> Result<Self, Gemma4Error> {
        Self::load_inner(source, limits, Some(authority))
    }

    /// Compute the same resident layout used by the native loader, without
    /// reading weight payloads, initializing Metal, or reserving bytes.
    ///
    /// # Errors
    /// Rejects unsupported geometry, precision, or invalid buffer dimensions.
    pub fn plan_layout(
        source: &Gemma4Source,
        limits: Gemma4MetalModelWideConfig,
    ) -> Result<Gemma4MetalLayoutReport, Gemma4Error> {
        let (limits, _, layout) = Self::prepare_layout(source, limits)?;
        Ok(Gemma4MetalLayoutReport {
            limits,
            weights_bytes: layout.weights_bytes(),
            kv_bytes: layout.kv_bytes(),
            resident_bytes: layout.bytes,
        })
    }

    fn prepare_layout(
        source: &Gemma4Source,
        mut limits: Gemma4MetalModelWideConfig,
    ) -> Result<(Gemma4MetalModelWideConfig, usize, ResidentLayout<'_>), Gemma4Error> {
        let config = source.config();
        if limits.max_sequences == 0 || limits.max_positions == 0 || limits.max_batch_tokens == 0 {
            return Err(Gemma4Error::new(
                "Metal modelwide",
                "max_sequences, max_positions and max_batch_tokens must be positive",
            ));
        }
        limits.max_positions = limits.max_positions.min(config.max_position_embeddings());
        let max_pages_per_seq = limits.max_positions.div_ceil(KV_PAGE_TOKENS);
        if limits.num_kv_blocks == 0 {
            limits.num_kv_blocks = default_kv_blocks(limits.max_sequences, max_pages_per_seq);
        }
        for (layer, geometry) in config.layers().iter().enumerate() {
            if geometry.kv_owner > layer {
                return Err(Gemma4Error::new(
                    "Metal modelwide",
                    "key/value owner must not follow its consumer",
                ));
            }
            if geometry.head_dim > 512 {
                return Err(Gemma4Error::new(
                    "Metal modelwide",
                    "fast Metal attention requires head_dim <= 512",
                ));
            }
        }

        let layout = ResidentLayout::new(source, limits, max_pages_per_seq)?;
        Ok((limits, max_pages_per_seq, layout))
    }

    fn load_inner(
        source: &Gemma4Source,
        limits: Gemma4MetalModelWideConfig,
        authority: Option<&Arc<BytePool>>,
    ) -> Result<Self, Gemma4Error> {
        let (limits, max_pages_per_seq, layout) = Self::prepare_layout(source, limits)?;
        let lease = match authority {
            Some(authority) => authority.reserve(layout.bytes),
            None => BytePool::new(layout.bytes).shared().reserve(layout.bytes),
        }
        .map_err(|error| Gemma4Error::new("Metal resident backing", error.to_string()))?;

        let executor = MetalBf16Executor::new().map_err(|e| metal_error(&e))?;
        let last_kv_owner = layout.last_kv_owner();
        let backing = layout.materialize(
            lease,
            &executor,
            |n| executor.alloc_bf16(n).map_err(|e| metal_error(&e)),
            |n| executor.alloc_u32(n).map_err(|e| metal_error(&e)),
        )?;
        let max_m = limits.max_batch_tokens;
        let max_out = limits.max_sequences;

        let kv_pool = PagedKvPool::new(limits.num_kv_blocks)
            .map_err(|error| Gemma4Error::new("KV pool", error.to_string()))?;
        let mut slots = Vec::with_capacity(limits.max_sequences);
        slots.resize_with(limits.max_sequences, || None);

        Ok(Self {
            executor,
            backing: Some(backing),
            last_kv_owner,
            kv_pool,
            max_pages_per_seq,
            slots,
            limits,
            host_tokens: Vec::with_capacity(max_m),
            host_slots: Vec::with_capacity(max_m),
            host_pos: Vec::with_capacity(max_m),
            host_out_rows: Vec::with_capacity(max_out),
            host_out_slots: Vec::with_capacity(max_out),
            host_out_pos: Vec::with_capacity(max_out),
            host_page_row: Vec::with_capacity(max_pages_per_seq),
            faulted: false,
        })
    }

    #[must_use]
    pub const fn config(&self) -> &Gemma4Config {
        self.backing().weights.config()
    }

    #[must_use]
    pub const fn limits(&self) -> Gemma4MetalModelWideConfig {
        self.limits
    }

    #[must_use]
    pub const fn weights_bytes(&self) -> u64 {
        self.backing().weights.bytes()
    }

    /// Charged resident K/V buffer bytes, independent of slot occupancy.
    #[must_use]
    pub const fn kv_resident_bytes(&self) -> u64 {
        self.backing().execution.kv.bytes
    }

    /// Charged resident bytes for K/V and batch scratch together.
    #[must_use]
    pub const fn execution_resident_bytes(&self) -> u64 {
        self.backing().execution.bytes
    }

    /// Requested lengths of all charged resident buffers for this model.
    #[must_use]
    pub const fn resident_bytes(&self) -> u64 {
        self.backing().bytes()
    }

    const fn backing(&self) -> &ResidentBacking {
        self.backing
            .as_ref()
            .expect("live model owns resident backing")
    }

    #[must_use]
    pub fn prefix_cache_stats(&self) -> PrefixCacheStats {
        self.kv_pool.stats()
    }

    /// Reserve a physical slot starting at position 0 (no prefix match).
    /// # Errors
    /// Rejects faulted model or exhausted slot capacity.
    pub fn allocate_slot(&mut self) -> Result<usize, Gemma4Error> {
        self.check_healthy()?;
        let slot = self
            .slots
            .iter()
            .position(Option::is_none)
            .ok_or_else(|| Gemma4Error::new("Metal modelwide", "slot capacity exhausted"))?;
        self.slots[slot] = Some(SlotState {
            position: 0,
            blocks: Vec::new(),
            tokens: Vec::new(),
            cached_pages: 0,
            last_node: 0,
        });
        Ok(slot)
    }

    /// Reserve a physical slot and immediately pin any exact 16-token-aligned
    /// cached prefix matching `prompt` (strictly shorter than `prompt.len()`).
    ///
    /// Returns `(slot, matched_prefix_tokens)`.
    /// # Errors
    /// Rejects faulted model, exhausted slot capacity or a failed table upload.
    /// # Panics
    /// Panics if the newly installed slot is missing during rollback.
    pub fn allocate_slot_with_prefix(
        &mut self,
        prompt: &[u32],
    ) -> Result<(usize, usize), Gemma4Error> {
        self.check_healthy()?;
        let slot = self
            .slots
            .iter()
            .position(Option::is_none)
            .ok_or_else(|| Gemma4Error::new("Metal modelwide", "slot capacity exhausted"))?;
        let (blocks, last_node) = self.kv_pool.match_and_pin_prefix(prompt);
        let cached_pages = blocks.len();
        let matched = cached_pages * KV_PAGE_TOKENS;
        self.slots[slot] = Some(SlotState {
            position: matched,
            blocks,
            tokens: prompt[..matched].to_vec(),
            cached_pages,
            last_node,
        });
        if let Err(error) = self.sync_slot_block_table(slot) {
            let state = self.slots[slot].take().expect("newly occupied slot");
            self.kv_pool.release_slot_blocks(state.blocks);
            return Err(error);
        }
        Ok((slot, matched))
    }

    /// Release a physical slot, returning private tail blocks to the free list
    /// while leaving published prefix blocks cached for reuse.
    /// # Errors
    /// Rejects release if the execution owner is faulted or `slot` is out of range.
    pub fn free_slot(&mut self, slot: usize) -> Result<(), Gemma4Error> {
        self.check_healthy()?;
        let entry = self
            .slots
            .get_mut(slot)
            .ok_or_else(|| Gemma4Error::new("Metal modelwide", "slot out of range"))?;
        if let Some(state) = entry.take() {
            self.kv_pool.release_slot_blocks(state.blocks);
        }
        Ok(())
    }

    /// Number of currently occupied sequence slots.
    #[must_use]
    pub fn active_slots(&self) -> usize {
        self.slots.iter().filter(|s| s.is_some()).count()
    }

    /// Look up the committed token position of a physical slot.
    #[must_use]
    pub fn slot_position(&self, slot: usize) -> Option<usize> {
        self.slots
            .get(slot)
            .and_then(Option::as_ref)
            .map(|s| s.position)
    }

    /// Number of physical KV blocks currently held by `slot` (0 if unoccupied).
    #[must_use]
    pub fn slot_allocated_blocks(&self, slot: usize) -> usize {
        self.slots
            .get(slot)
            .and_then(Option::as_ref)
            .map_or(0, |s| s.blocks.len())
    }

    /// Total physical KV pages in the shared pool.
    #[must_use]
    pub const fn kv_pool_total_blocks(&self) -> usize {
        self.kv_pool.total_blocks()
    }

    /// Distinct physical KV pages currently pinned by at least one active sequence.
    #[must_use]
    pub const fn kv_pool_pinned_blocks(&self) -> usize {
        self.kv_pool.pinned_blocks()
    }

    /// Physical KV pages currently available for new allocation (free plus evictable cached).
    #[must_use]
    pub const fn kv_pool_available_blocks(&self) -> usize {
        self.kv_pool.available_blocks()
    }

    /// Reserve enough physical KV pages for `slot` to reach `end_pos` during pre-submit
    /// preparation.
    ///
    /// Returns `Ok(Some(prev_block_len))` when pages are reserved (with `prev_block_len`
    /// identifying the rollback boundary for [`Self::rollback_slot_blocks`]), or `Ok(None)`
    /// on transient KV-pool exhaustion (rolling back any partial page allocations cleanly).
    ///
    /// # Errors
    /// Rejects faulted model, unoccupied/out-of-range slot, or position past prepared capacity.
    pub fn try_reserve_slot_blocks(
        &mut self,
        slot: usize,
        end_pos: usize,
    ) -> Result<Option<usize>, Gemma4Error> {
        self.check_healthy()?;
        if end_pos > self.limits.max_positions {
            return Err(Gemma4Error::new(
                "Metal modelwide",
                "sequence exceeds prepared KV capacity",
            ));
        }
        let state = self
            .slots
            .get_mut(slot)
            .and_then(Option::as_mut)
            .ok_or_else(|| Gemma4Error::new("Metal modelwide", "slot is not occupied"))?;
        let old_len = state.blocks.len();
        match self
            .kv_pool
            .ensure_blocks_for_range(&mut state.blocks, end_pos)
        {
            Ok(()) => Ok(Some(old_len)),
            Err(BlockPoolError::Exhausted) => Ok(None),
            Err(error) => Err(Gemma4Error::new("KV pool", error.to_string())),
        }
    }

    /// Roll back uncommitted KV pages reserved during preparation without disturbing
    /// committed continuation pages.
    ///
    /// # Errors
    /// Rejects faulted model, unoccupied/out-of-range slot, or rollback past committed pages.
    pub fn rollback_slot_blocks(
        &mut self,
        slot: usize,
        prev_len: usize,
    ) -> Result<(), Gemma4Error> {
        self.check_healthy()?;
        let state = self
            .slots
            .get_mut(slot)
            .and_then(Option::as_mut)
            .ok_or_else(|| Gemma4Error::new("Metal modelwide", "slot is not occupied"))?;
        let committed_pages = state
            .position
            .div_ceil(KV_PAGE_TOKENS)
            .max(state.cached_pages);
        if prev_len < committed_pages || prev_len > state.blocks.len() {
            return Err(Gemma4Error::new(
                "Metal modelwide",
                "invalid KV block rollback boundary",
            ));
        }
        if prev_len < state.blocks.len() {
            let extra: Vec<usize> = state.blocks.drain(prev_len..).collect();
            self.kv_pool.release_slot_blocks(extra);
        }
        Ok(())
    }

    /// Non-mutating check of cached prefix pages matching `prompt`, returning
    /// `(matched_pages, newly_pinned_blocks)`.
    #[must_use]
    pub fn peek_prefix_pages(&self, prompt: &[u32]) -> (usize, usize) {
        self.kv_pool.peek_prefix_match(prompt)
    }

    /// Reset an occupied slot to position 0 (preserving cached prefix blocks in the pool).
    /// # Errors
    /// Rejects an unoccupied or out-of-range slot or faulted model.
    pub fn reset_slot(&mut self, slot: usize) -> Result<(), Gemma4Error> {
        self.check_healthy()?;
        let state = self
            .slots
            .get_mut(slot)
            .and_then(Option::as_mut)
            .ok_or_else(|| Gemma4Error::new("Metal modelwide", "slot is not occupied"))?;
        let old_blocks = std::mem::take(&mut state.blocks);
        self.kv_pool.release_slot_blocks(old_blocks);
        state.position = 0;
        state.tokens.clear();
        state.cached_pages = 0;
        state.last_node = 0;
        Ok(())
    }

    /// Nonblocking physical failure settlement; never reopens a faulted owner.
    /// # Errors
    /// Reports unresolved GPU work.
    pub fn retire_failure(&self) -> Result<(), Gemma4Error> {
        self.executor.retire_failure().map_err(|e| metal_error(&e))
    }

    pub(super) fn release_all_slots_after_retire(&mut self) {
        for state in self.slots.iter_mut().filter_map(Option::take) {
            self.kv_pool.release_slot_blocks(state.blocks);
        }
    }

    pub(super) fn published_prefix_pages(&self) -> usize {
        self.kv_pool.published_prefix_pages()
    }

    fn check_healthy(&self) -> Result<(), Gemma4Error> {
        if self.faulted {
            return Err(Gemma4Error::new(
                "Metal modelwide",
                "execution owner has faulted",
            ));
        }
        self.executor.check_healthy().map_err(|e| metal_error(&e))
    }

    fn sync_slot_block_table(&mut self, slot: usize) -> Result<(), Gemma4Error> {
        let Some(state) = self.slots[slot].as_ref() else {
            return Ok(());
        };
        self.host_page_row.clear();
        for &phys in &state.blocks {
            let phys_u32 = u32::try_from(phys)
                .map_err(|_| Gemma4Error::new("Metal modelwide", "block index exceeds u32"))?;
            self.host_page_row.push(phys_u32);
        }
        self.backing
            .as_mut()
            .expect("live model owns resident backing")
            .execution
            .scratch
            .block_table
            .write_at(slot * self.max_pages_per_seq, &self.host_page_row)
            .map_err(|e| metal_error(&e))
    }

    /// Execute one packed batch of sequences (mixed prefill + decode) in a SINGLE Metal command buffer.
    ///
    /// Allocates any needed paged KV blocks before GPU launch and publishes newly
    /// completed 16-token blocks into the radix prefix cache on clean completion.
    /// # Errors
    /// Rejects invalid slots/tokens/overflows, KV block exhaustion, non-finite activations/logits, or Metal failure.
    /// # Panics
    /// Panics if an internal validated-slot invariant is violated.
    pub fn step_packed(
        &mut self,
        items: &[PackedStepItem<'_>],
    ) -> Result<PackedStepOutput<'_>, Gemma4Error> {
        self.check_healthy()?;
        let (total_tokens, out_rows) = self.pack_rows(items)?;

        // 2. Allocate physical KV pages for every item in the batch (atomic rollback on OOM).
        let mut prev_block_lens: Vec<(usize, usize)> = Vec::with_capacity(items.len());
        for item in items {
            let state = self.slots[item.slot].as_mut().expect("validated slot");
            let old_len = state.blocks.len();
            let end_pos = state.position + item.tokens.len();
            if let Err(error) = self
                .kv_pool
                .ensure_blocks_for_range(&mut state.blocks, end_pos)
            {
                self.rollback_packed_growth(&prev_block_lens);
                return Err(Gemma4Error::new("KV pool", error.to_string()));
            }
            prev_block_lens.push((item.slot, old_len));
        }
        // 3. Stage host metadata while the device is idle.
        if let Err(error) = self.stage_packed(&prev_block_lens, total_tokens, out_rows) {
            self.rollback_packed_growth(&prev_block_lens);
            return Err(error);
        }

        // 4. Encode and execute the complete forward pass in ONE command buffer.
        if let Err(error) = self.encode_and_submit(total_tokens, out_rows) {
            self.faulted = true;
            return Err(error);
        }

        let flags = self.backing().execution.scratch.error_flag.as_slice(1)[0];
        if flags != 0 {
            self.faulted = true;
            return Err(Gemma4Error::new(
                "Metal modelwide",
                if flags & 1 != 0 {
                    "non-finite activation encountered in GeGLU"
                } else {
                    "non-finite logit encountered before softcap"
                },
            ));
        }

        // 5. Commit positions and publish completed prefix pages.
        self.commit_packed(items)?;

        let vocab_size = self.config().vocab_size();
        let scratch = &self.backing().execution.scratch;
        Ok(PackedStepOutput {
            argmax: scratch.argmax_out.as_slice(out_rows),
            logits: scratch.logits.as_slice(out_rows * vocab_size),
            vocab_size,
        })
    }

    fn pack_rows(&mut self, items: &[PackedStepItem<'_>]) -> Result<(usize, usize), Gemma4Error> {
        if items.is_empty() {
            return Err(Gemma4Error::new("Metal modelwide", "empty packed batch"));
        }

        let config = self
            .backing
            .as_ref()
            .expect("live model owns resident backing")
            .weights
            .config();
        self.host_tokens.clear();
        self.host_slots.clear();
        self.host_pos.clear();
        self.host_out_rows.clear();
        self.host_out_slots.clear();
        self.host_out_pos.clear();

        let mut available_pages = self.kv_pool.available_blocks();
        // Bound host staging before copying tokens. No slot or GPU buffer is
        // changed until the entire batch fits the token and page envelopes.
        for (idx, item) in items.iter().enumerate() {
            if item.tokens.is_empty() {
                return Err(Gemma4Error::new("Metal modelwide", "empty item tokens"));
            }
            if items[..idx].iter().any(|prev| prev.slot == item.slot) {
                return Err(Gemma4Error::new(
                    "Metal modelwide",
                    "duplicate slot in packed batch",
                ));
            }
            let state = self
                .slots
                .get(item.slot)
                .and_then(Option::as_ref)
                .ok_or_else(|| Gemma4Error::new("Metal modelwide", "unoccupied KV slot"))?;
            let end = state
                .position
                .checked_add(item.tokens.len())
                .ok_or_else(|| Gemma4Error::new("Metal modelwide", "position overflow"))?;
            if end > self.limits.max_positions {
                return Err(Gemma4Error::new(
                    "Metal modelwide",
                    "sequence exceeds prepared KV capacity",
                ));
            }
            let total_tokens = self
                .host_tokens
                .len()
                .checked_add(item.tokens.len())
                .ok_or_else(|| Gemma4Error::new("Metal modelwide", "batch token count overflow"))?;
            if total_tokens > self.limits.max_batch_tokens {
                return Err(Gemma4Error::new(
                    "Metal modelwide",
                    format!(
                        "batch tokens {total_tokens} exceeds max_batch_tokens {}",
                        self.limits.max_batch_tokens
                    ),
                ));
            }
            let growth = end
                .div_ceil(KV_PAGE_TOKENS)
                .saturating_sub(state.blocks.len());
            available_pages = available_pages.checked_sub(growth).ok_or_else(|| {
                Gemma4Error::new("KV pool", BlockPoolError::Exhausted.to_string())
            })?;

            config.validate_text_tokens(item.tokens)?;
            let slot_u32 = u32::try_from(item.slot)
                .map_err(|_| Gemma4Error::new("Metal modelwide", "slot exceeds u32"))?;
            for (offset, &tok) in item.tokens.iter().enumerate() {
                let pos = u32::try_from(state.position + offset)
                    .map_err(|_| Gemma4Error::new("Metal modelwide", "position exceeds u32"))?;
                self.host_tokens.push(tok);
                self.host_slots.push(slot_u32);
                self.host_pos.push(pos);
            }
            if item.need_logits {
                let last_idx = self.host_tokens.len() - 1;
                let last_row = u32::try_from(last_idx)
                    .map_err(|_| Gemma4Error::new("Metal modelwide", "row index exceeds u32"))?;
                self.host_out_rows.push(last_row);
                self.host_out_slots.push(self.host_slots[last_idx]);
                self.host_out_pos.push(self.host_pos[last_idx]);
            }
        }

        // Each output refers to one validated, distinct occupied slot.
        debug_assert!(self.host_out_rows.len() <= self.limits.max_sequences);
        Ok((self.host_tokens.len(), self.host_out_rows.len()))
    }

    fn commit_packed(&mut self, items: &[PackedStepItem<'_>]) -> Result<(), Gemma4Error> {
        for item in items {
            let state = self.slots[item.slot].as_mut().expect("validated slot");
            state.position += item.tokens.len();
            state.tokens.extend_from_slice(item.tokens);
            let prev_cached = state.cached_pages;
            self.kv_pool.publish_completed_blocks(
                &mut state.blocks,
                &state.tokens,
                &mut state.cached_pages,
                &mut state.last_node,
            );
            // Deduplication may have remapped a page to an existing cached block.
            if state.cached_pages != prev_cached
                && let Err(error) = self.sync_slot_block_table(item.slot)
            {
                self.faulted = true;
                return Err(error);
            }
        }
        Ok(())
    }

    fn rollback_packed_growth(&mut self, prev_block_lens: &[(usize, usize)]) {
        for &(slot, old_len) in prev_block_lens.iter().rev() {
            let state = self.slots[slot].as_mut().expect("validated slot");
            let extra = state.blocks.drain(old_len..).collect();
            self.kv_pool.release_slot_blocks(extra);
        }
    }

    fn stage_packed(
        &mut self,
        slots: &[(usize, usize)],
        total_tokens: usize,
        out_rows: usize,
    ) -> Result<(), Gemma4Error> {
        for &(slot, _) in slots {
            self.sync_slot_block_table(slot)?;
        }
        let scratch = &mut self
            .backing
            .as_mut()
            .expect("live model owns resident backing")
            .execution
            .scratch;
        scratch
            .token_ids
            .write(&self.host_tokens)
            .map_err(|e| metal_error(&e))?;
        scratch
            .row_slot
            .write(&self.host_slots)
            .map_err(|e| metal_error(&e))?;
        scratch
            .row_pos
            .write(&self.host_pos)
            .map_err(|e| metal_error(&e))?;
        if out_rows > 0 {
            scratch
                .output_rows
                .write(&self.host_out_rows)
                .map_err(|e| metal_error(&e))?;
            if out_rows < total_tokens {
                scratch
                    .out_row_slot
                    .write(&self.host_out_slots)
                    .map_err(|e| metal_error(&e))?;
                scratch
                    .out_row_pos
                    .write(&self.host_out_pos)
                    .map_err(|e| metal_error(&e))?;
            }
        }
        scratch
            .error_flag
            .write(&[0_u32])
            .map_err(|e| metal_error(&e))
    }

    #[expect(
        clippy::too_many_lines,
        reason = "single-command-buffer 42-layer Gemma 4 forward encoding"
    )]
    fn encode_and_submit(&self, total_tokens: usize, out_rows: usize) -> Result<(), Gemma4Error> {
        let backing = self.backing();
        let kv_caches = &backing.execution.kv.owners;
        let scratch = &backing.execution.scratch;
        let weights = &backing.weights;
        let config = weights.config();
        let hidden_size = config.hidden_size();
        let intermediate = config.intermediate_size();
        let ple_dim = config.ple_dim();
        let packed_ple = config.packed_ple_dim();
        let num_layers = config.layers().len();
        let heads = config.num_attention_heads();
        let kv_heads = config.num_key_value_heads();
        let epsilon = config.rms_norm_eps();
        let max_pages = self.max_pages_per_seq;

        let ple_norm_w = weights.bf16_param(ParameterId::PleNorm)?;

        let embed_scale = f32_value(bf16_f32(usize_to_f32(hidden_size).sqrt()));
        let ple_scale = f32_value(bf16_f32(usize_to_f32(ple_dim).sqrt()));
        let inv_sqrt_hidden = 1.0 / usize_to_f32(hidden_size).sqrt();

        let mut session = self
            .executor
            .begin_fast_session()
            .map_err(|e| metal_error(&e))?;

        // 1. Embeddings + PLE projection/norm/combine/transpose
        weights.encode_embed(
            &mut session,
            &scratch.token_ids,
            ParameterId::TokenEmbedding,
            &scratch.hidden,
            total_tokens,
            hidden_size,
            embed_scale,
        )?;
        weights.encode_embed(
            &mut session,
            &scratch.token_ids,
            ParameterId::PleEmbedding,
            &scratch.ple_id,
            total_tokens,
            packed_ple,
            ple_scale,
        )?;
        weights.encode_linear(
            &mut session,
            &scratch.hidden,
            ParameterId::PleProjection,
            &scratch.ple_proj,
            total_tokens,
            packed_ple,
            hidden_size,
        )?;
        session
            .ple_combine_transpose(
                &scratch.ple_proj,
                &scratch.ple_id,
                ple_norm_w,
                &scratch.per_layer_ple,
                total_tokens,
                num_layers,
                ple_dim,
                inv_sqrt_hidden,
                epsilon,
            )
            .map_err(|e| metal_error(&e))?;

        // 2. All decoder layers in the SAME command encoder.
        //    Once the final KV-owner layer (`last_kv_owner`) has populated its
        //    KV cache, no subsequent layer writes to any KV cache and no future
        //    token ever reads non-output rows' hidden states. Intermediate
        //    prefill chunks (`out_rows == 0`) therefore terminate immediately,
        //    and batches with `0 < out_rows < total_tokens` prune directly to
        //    the `out_rows` logit-producing rows (eliminating ~45% of prefill
        //    FLOPs on Gemma 4 E4B with zero approximation).
        let mut pruned = false;
        let mut active_tokens = total_tokens;
        let mut active_hidden = &scratch.hidden;
        let mut active_normed = &scratch.normed;
        let mut active_slots = &scratch.row_slot;
        let mut active_pos = &scratch.row_pos;

        for (layer, geometry) in config.layers().iter().enumerate() {
            let head_dim = geometry.head_dim;
            let q_cols = heads * head_dim;
            let kv_cols = kv_heads * head_dim;

            session
                .rms_norm(
                    active_hidden,
                    Some(weights.layer_bf16(layer, LayerParameter::InputNorm)?),
                    active_normed,
                    active_tokens,
                    hidden_size,
                    epsilon,
                )
                .map_err(|e| metal_error(&e))?;

            if geometry.kv_owner == layer {
                let owner_kv = kv_caches[layer]
                    .as_ref()
                    .ok_or_else(|| Gemma4Error::new("Metal modelwide", "missing KV owner cache"))?;
                weights.encode_dual_linear(
                    &mut session,
                    active_normed,
                    ParameterId::Layer {
                        layer,
                        parameter: LayerParameter::Key,
                    },
                    ParameterId::Layer {
                        layer,
                        parameter: LayerParameter::Value,
                    },
                    &scratch.k_buf,
                    &scratch.v_buf,
                    active_tokens,
                    kv_cols,
                    hidden_size,
                )?;
                session
                    .kv_norm_rope_write(
                        &scratch.k_buf,
                        &scratch.v_buf,
                        weights.layer_bf16(layer, LayerParameter::KeyNorm)?,
                        &backing.inv_freqs[layer],
                        active_slots,
                        active_pos,
                        &scratch.block_table,
                        &owner_kv.keys,
                        &owner_kv.values,
                        active_tokens,
                        kv_heads,
                        head_dim,
                        max_pages,
                        epsilon,
                    )
                    .map_err(|e| metal_error(&e))?;
            }

            if layer == self.last_kv_owner {
                if out_rows == 0 {
                    break;
                }
                if out_rows < total_tokens {
                    session
                        .gather_rows(
                            &scratch.hidden,
                            0,
                            &scratch.output_rows,
                            &scratch.tail_hidden,
                            total_tokens,
                            out_rows,
                            hidden_size,
                        )
                        .map_err(|e| metal_error(&e))?;
                    session
                        .gather_rows(
                            &scratch.normed,
                            0,
                            &scratch.output_rows,
                            &scratch.tail_normed,
                            total_tokens,
                            out_rows,
                            hidden_size,
                        )
                        .map_err(|e| metal_error(&e))?;
                    pruned = true;
                    active_tokens = out_rows;
                    active_hidden = &scratch.tail_hidden;
                    active_normed = &scratch.tail_normed;
                    active_slots = &scratch.out_row_slot;
                    active_pos = &scratch.out_row_pos;
                }
            }

            weights.encode_linear(
                &mut session,
                active_normed,
                ParameterId::Layer {
                    layer,
                    parameter: LayerParameter::Query,
                },
                &scratch.q_buf,
                active_tokens,
                q_cols,
                hidden_size,
            )?;
            session
                .q_norm_rope(
                    &scratch.q_buf,
                    weights.layer_bf16(layer, LayerParameter::QueryNorm)?,
                    &backing.inv_freqs[layer],
                    active_pos,
                    active_tokens,
                    heads,
                    head_dim,
                    epsilon,
                )
                .map_err(|e| metal_error(&e))?;

            let donor_kv = kv_caches[geometry.kv_owner]
                .as_ref()
                .ok_or_else(|| Gemma4Error::new("Metal modelwide", "missing donor KV cache"))?;
            let window = match geometry.kind {
                AttentionKind::Sliding => Some(config.sliding_window()),
                AttentionKind::Full => None,
            };
            session
                .flash_attention(
                    &scratch.q_buf,
                    &donor_kv.keys,
                    &donor_kv.values,
                    &scratch.attn_out,
                    active_slots,
                    active_pos,
                    &scratch.block_table,
                    active_tokens,
                    heads,
                    kv_heads,
                    head_dim,
                    max_pages,
                    window,
                )
                .map_err(|e| metal_error(&e))?;

            weights.encode_linear(
                &mut session,
                &scratch.attn_out,
                ParameterId::Layer {
                    layer,
                    parameter: LayerParameter::AttentionOutput,
                },
                &scratch.proj_out,
                active_tokens,
                hidden_size,
                q_cols,
            )?;
            session
                .post_norm_add_pre_norm(
                    active_hidden,
                    &scratch.proj_out,
                    weights.layer_bf16(layer, LayerParameter::PostAttentionNorm)?,
                    weights.layer_bf16(layer, LayerParameter::PreFeedforwardNorm)?,
                    &scratch.proj_out,
                    active_tokens,
                    hidden_size,
                    epsilon,
                )
                .map_err(|e| metal_error(&e))?;

            weights.encode_gate_up_geglu(
                &mut session,
                &scratch.proj_out,
                ParameterId::Layer {
                    layer,
                    parameter: LayerParameter::Gate,
                },
                ParameterId::Layer {
                    layer,
                    parameter: LayerParameter::Up,
                },
                &backing.gelu_table,
                &scratch.ffn_gate,
                &scratch.ffn_up,
                &scratch.error_flag,
                active_tokens,
                intermediate,
                hidden_size,
            )?;
            weights.encode_linear(
                &mut session,
                &scratch.ffn_gate,
                ParameterId::Layer {
                    layer,
                    parameter: LayerParameter::Down,
                },
                &scratch.proj_out,
                active_tokens,
                hidden_size,
                intermediate,
            )?;
            session
                .rms_norm_residual_add_scale(
                    active_hidden,
                    &scratch.proj_out,
                    weights.layer_bf16(layer, LayerParameter::PostFeedforwardNorm)?,
                    None,
                    active_tokens,
                    hidden_size,
                    epsilon,
                )
                .map_err(|e| metal_error(&e))?;

            let (ple_up, ple_up_offset) = if pruned {
                session
                    .gather_rows(
                        &scratch.per_layer_ple,
                        layer * total_tokens * ple_dim,
                        &scratch.output_rows,
                        &scratch.tail_ple,
                        total_tokens,
                        out_rows,
                        ple_dim,
                    )
                    .map_err(|e| metal_error(&e))?;
                (&scratch.tail_ple, 0)
            } else {
                (&scratch.per_layer_ple, layer * total_tokens * ple_dim)
            };
            weights.encode_linear_geglu(
                &mut session,
                active_hidden,
                ParameterId::Layer {
                    layer,
                    parameter: LayerParameter::PleGate,
                },
                ple_up,
                ple_up_offset,
                &backing.gelu_table,
                &scratch.ple_gate,
                &scratch.error_flag,
                active_tokens,
                ple_dim,
                hidden_size,
            )?;
            weights.encode_linear(
                &mut session,
                &scratch.ple_gate,
                ParameterId::Layer {
                    layer,
                    parameter: LayerParameter::PleProjection,
                },
                &scratch.proj_out,
                active_tokens,
                hidden_size,
                ple_dim,
            )?;
            session
                .rms_norm_residual_add_scale(
                    active_hidden,
                    &scratch.proj_out,
                    weights.layer_bf16(layer, LayerParameter::PostPleNorm)?,
                    Some(weights.layer_bf16(layer, LayerParameter::LayerScalar)?),
                    active_tokens,
                    hidden_size,
                    epsilon,
                )
                .map_err(|e| metal_error(&e))?;
        }

        // 3. FinalNorm + Tied LM Head + Softcap + Argmax ONLY for output-producing rows
        if out_rows > 0 {
            let final_norm = weights.bf16_param(ParameterId::FinalNorm)?;
            if pruned {
                session
                    .rms_norm(
                        active_hidden,
                        Some(final_norm),
                        &scratch.final_normed,
                        out_rows,
                        hidden_size,
                        epsilon,
                    )
                    .map_err(|e| metal_error(&e))?;
            } else {
                session
                    .gather_rows_rms(
                        &scratch.hidden,
                        &scratch.output_rows,
                        final_norm,
                        &scratch.final_normed,
                        total_tokens,
                        out_rows,
                        hidden_size,
                        epsilon,
                    )
                    .map_err(|e| metal_error(&e))?;
            }
            weights.encode_linear(
                &mut session,
                &scratch.final_normed,
                ParameterId::TokenEmbedding,
                &scratch.logits,
                out_rows,
                config.vocab_size(),
                hidden_size,
            )?;
            session
                .softcap_argmax(
                    &scratch.logits,
                    &scratch.argmax_out,
                    &scratch.error_flag,
                    out_rows,
                    config.vocab_size(),
                    config.final_logit_softcapping(),
                )
                .map_err(|e| metal_error(&e))?;
        }

        session
            .submit("gemma4 modelwide forward")
            .map_err(|e| metal_error(&e))
    }

    /// Direct single-sequence prefill convenience helper (automatically chunks by `max_batch_tokens`).
    /// # Errors
    /// Rejects invalid slot/tokens/overflow or Metal failure.
    pub fn prefill_slot(
        &mut self,
        slot: usize,
        tokens: &[u32],
        need_logits: bool,
    ) -> Result<Option<Vec<u16>>, Gemma4Error> {
        if tokens.is_empty() {
            return Err(Gemma4Error::new("Metal modelwide", "empty prefill tokens"));
        }
        let chunk_size = self.limits.max_batch_tokens;
        let total_chunks = tokens.len().div_ceil(chunk_size);
        let mut last_logits = None;
        for (idx, chunk) in tokens.chunks(chunk_size).enumerate() {
            let is_last = idx + 1 == total_chunks;
            let out = self.step_packed(&[PackedStepItem {
                slot,
                tokens: chunk,
                need_logits: need_logits && is_last,
            }])?;
            if need_logits && is_last {
                last_logits = Some(out.logits_row(0).to_vec());
            }
        }
        Ok(last_logits)
    }

    /// Direct single-sequence decode returning full BF16 logits (for reference verification).
    /// # Errors
    /// Rejects invalid slot/token or Metal failure.
    pub fn decode_slot(&mut self, slot: usize, token: u32) -> Result<Vec<u16>, Gemma4Error> {
        let out = self.step_packed(&[PackedStepItem {
            slot,
            tokens: &[token],
            need_logits: true,
        }])?;
        Ok(out.logits_row(0).to_vec())
    }

    /// Direct single-sequence decode returning only the GPU-computed greedy token ID.
    /// # Errors
    /// Rejects invalid slot/token or Metal failure.
    pub fn decode_slot_argmax(&mut self, slot: usize, token: u32) -> Result<u32, Gemma4Error> {
        let out = self.step_packed(&[PackedStepItem {
            slot,
            tokens: &[token],
            need_logits: true,
        }])?;
        Ok(out.argmax[0])
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::weight_fixtures::{Dir, inventory, package};

    #[test]
    fn automatic_pool_fits_a_single_context_larger_than_the_default_pool() {
        let limits = Gemma4MetalModelWideConfig {
            max_positions: 32_769,
            num_kv_blocks: 0,
            ..Gemma4MetalModelWideConfig::default()
        };
        let pages = limits.max_positions.div_ceil(KV_PAGE_TOKENS);
        assert_eq!(default_kv_blocks(limits.max_sequences, pages), 2049);
        assert_eq!(default_kv_blocks(2, 4), 8);
    }

    const BACKING_LIMITS: Gemma4MetalModelWideConfig = Gemma4MetalModelWideConfig {
        max_sequences: 2,
        max_positions: 64,
        max_batch_tokens: 64,
        num_kv_blocks: 4,
        quant: Gemma4MetalQuant::Bf16,
    };

    #[test]
    fn resident_budget_rejects_impossible_or_closed_authorities_before_preparation() {
        // Two KV owners (4 and 8 lanes), one head, 4 pages of 16 tokens.
        const KV_BYTES: u64 = 4 * 16 * (4 + 8) * 2 * 2;
        const SCRATCH_BYTES: u64 = 15_932;
        const CONSTANT_BYTES: u64 = 65_536 * 2 + (2 + 4 + 2 + 4) * 4;
        let dir = Dir::new();
        let pkg = package(&dir, &inventory(), false);
        let source = Gemma4Source::open(&pkg).unwrap();
        let layout = ResidentLayout::new(&source, BACKING_LIMITS, 4).unwrap();
        let weights = u64::try_from(source.encoded_bytes()).unwrap();
        assert_eq!(
            layout.bytes,
            KV_BYTES + SCRATCH_BYTES + CONSTANT_BYTES + weights
        );
        assert_eq!(layout.last_kv_owner(), 1);

        let small = BytePool::new(layout.bytes - 1).shared();
        let error =
            Gemma4MetalModelWide::load_with_resident_authority(&source, BACKING_LIMITS, &small)
                .err()
                .expect("KV plus scratch fits but all resident buffers do not");
        assert_eq!(error.field, "Metal resident backing");
        assert!(error.reason.contains("cannot grant"));
        assert_eq!(small.granted(), 0);

        let closed = BytePool::new(layout.bytes).shared();
        closed.close();
        let error =
            Gemma4MetalModelWide::load_with_resident_authority(&source, BACKING_LIMITS, &closed)
                .err()
                .expect("preflight must reject a closed budget");
        assert_eq!(error.field, "Metal resident backing");
        assert_eq!(error.reason, "pool is closed");
        assert_eq!(closed.granted(), 0);
    }

    #[test]
    fn unrepresentable_execution_sizes_fail_without_reserving_or_loading() {
        let dir = Dir::new();
        let pkg = package(&dir, &inventory(), false);
        let source = Gemma4Source::open(&pkg).unwrap();
        let pool = BytePool::new(u64::MAX).shared();
        for (limits, field) in [
            (
                Gemma4MetalModelWideConfig {
                    num_kv_blocks: usize::MAX,
                    ..BACKING_LIMITS
                },
                "Metal KV backing",
            ),
            (
                Gemma4MetalModelWideConfig {
                    max_batch_tokens: usize::MAX,
                    ..BACKING_LIMITS
                },
                "Metal batch scratch",
            ),
            // Counts still fit usize, but the scratch buffers do not fit a host slice.
            (
                Gemma4MetalModelWideConfig {
                    max_batch_tokens: usize::MAX / 32,
                    ..BACKING_LIMITS
                },
                "Metal batch scratch",
            ),
            (
                Gemma4MetalModelWideConfig {
                    max_sequences: usize::MAX,
                    ..BACKING_LIMITS
                },
                "Metal batch scratch",
            ),
        ] {
            let error = Gemma4MetalModelWide::load_with_resident_authority(&source, limits, &pool)
                .err()
                .expect("overflow must fail before any device work");
            assert_eq!(error.field, field);
            assert_eq!(pool.granted(), 0);
        }
    }

    #[test]
    fn partial_execution_allocation_returns_the_whole_grant() {
        let dir = Dir::new();
        let pkg = package(&dir, &inventory(), false);
        let source = Gemma4Source::open(&pkg).unwrap();
        let executor = MetalBf16Executor::new().unwrap();
        for fail_in_kv in [true, false] {
            let layout = ResidentLayout::new(&source, BACKING_LIMITS, 4).unwrap();
            let pool = BytePool::new(layout.bytes).shared();
            let lease = pool.reserve(layout.bytes).unwrap();
            let mut attempted_bf16 = 0;
            let mut attempted_u32 = 0;
            let error = layout
                .materialize(
                    lease,
                    &executor,
                    |elements| {
                        assert_eq!(pool.granted(), pool.capacity());
                        attempted_bf16 += 1;
                        if fail_in_kv && attempted_bf16 == 4 {
                            return Err(Gemma4Error::new("test", "injected KV allocation failure"));
                        }
                        executor.alloc_bf16(elements).map_err(|e| metal_error(&e))
                    },
                    |elements| {
                        assert_eq!(pool.granted(), pool.capacity());
                        attempted_u32 += 1;
                        if attempted_u32 == 3 {
                            return Err(Gemma4Error::new(
                                "test",
                                "injected scratch allocation failure",
                            ));
                        }
                        executor.alloc_u32(elements).map_err(|e| metal_error(&e))
                    },
                )
                .err()
                .unwrap();
            if fail_in_kv {
                assert_eq!((attempted_bf16, attempted_u32), (4, 0));
                assert_eq!(error.reason, "injected KV allocation failure");
            } else {
                // All four K/V and all 18 BF16 scratch buffers already exist.
                assert_eq!((attempted_bf16, attempted_u32), (22, 3));
                assert_eq!(error.reason, "injected scratch allocation failure");
            }
            assert_eq!(pool.granted(), 0);
            assert!(pool.reserve(pool.capacity()).is_ok());
        }
    }

    #[test]
    fn metadata_layout_does_not_read_weight_payloads_or_initialize_metal() {
        let dir = Dir::new();
        let pkg = package(&dir, &inventory(), false);
        let source = Gemma4Source::open(&pkg).unwrap();
        // In a disposable fixture, make the retained reader unreadable after
        // metadata validation. A planner must not attempt any payload read.
        std::fs::OpenOptions::new()
            .write(true)
            .open(dir.0.join("model.safetensors"))
            .unwrap()
            .set_len(0)
            .unwrap();
        let report = Gemma4MetalModelWide::plan_layout(&source, BACKING_LIMITS).unwrap();
        assert_eq!(report.limits, BACKING_LIMITS);
        assert_eq!(
            report.weights_bytes,
            u64::try_from(source.encoded_bytes()).unwrap()
        );
        assert_eq!(report.kv_bytes, 3072);
        assert_eq!(
            report.resident_bytes,
            report.weights_bytes + 19_004 + 131_120
        );
    }

    #[test]
    fn failed_weight_read_returns_the_resident_grant() {
        let dir = Dir::new();
        let pkg = package(&dir, &inventory(), false);
        let source = Gemma4Source::open(&pkg).unwrap();
        let layout = ResidentLayout::new(&source, BACKING_LIMITS, 4).unwrap();
        let pool = BytePool::new(layout.bytes).shared();

        // Fault injection on a disposable fixture: keep its validated metadata
        // and descriptor but shorten one payload behind the retained reader.
        let file = std::fs::OpenOptions::new()
            .write(true)
            .open(dir.0.join("model.safetensors"))
            .unwrap();
        file.set_len(file.metadata().unwrap().len() - 1).unwrap();
        let error =
            Gemma4MetalModelWide::load_with_resident_authority(&source, BACKING_LIMITS, &pool)
                .err()
                .expect("the retained reader must reject a shortened payload");
        assert!(error.reason.contains("truncated"), "{error}");
        assert_eq!(pool.granted(), 0);
        assert!(pool.reserve(pool.capacity()).is_ok());
    }

    // These tests use real shared Metal buffers, but do no device submission.
    fn host_model() -> Gemma4MetalModelWide {
        host_model_with_limits(Gemma4MetalModelWideConfig {
            max_positions: 32,
            max_batch_tokens: 32,
            ..BACKING_LIMITS
        })
    }

    fn host_model_with_limits(limits: Gemma4MetalModelWideConfig) -> Gemma4MetalModelWide {
        let dir = Dir::new();
        let pkg = package(&dir, &inventory(), false);
        let source = Gemma4Source::open(&pkg).unwrap();
        Gemma4MetalModelWide::load(&source, limits).unwrap()
    }

    #[test]
    fn oversized_mixed_batch_does_not_grow_host_staging() {
        let mut model = host_model();
        let first = model.allocate_slot().unwrap();
        let second = model.allocate_slot().unwrap();
        let cap = model.host_tokens.capacity();
        let rows = |s, t| PackedStepItem {
            slot: s,
            tokens: t,
            need_logits: true,
        };
        let error = model
            .step_packed(&[rows(first, &[2; 16]), rows(second, &[3; 17])])
            .err()
            .unwrap();
        assert!(error.reason.contains("batch tokens 33"), "{error}");
        assert_eq!(model.host_tokens.capacity(), cap);
        assert_eq!(model.host_slots.capacity(), cap);
        assert_eq!(model.host_pos.capacity(), cap);
        assert_eq!(model.kv_pool_pinned_blocks(), 0);
        assert_eq!(
            model
                .pack_rows(&[rows(first, &[2; 16]), rows(second, &[3; 16])])
                .unwrap(),
            (32, 2)
        );
    }

    #[test]
    fn impossible_mixed_batch_does_not_evict_a_cached_prefix() {
        let mut model = host_model_with_limits(BACKING_LIMITS);
        let commit = |model: &mut Gemma4MetalModelWide, tokens: &[u32]| {
            let slot = model.allocate_slot().unwrap();
            model
                .try_reserve_slot_blocks(slot, tokens.len())
                .unwrap()
                .unwrap();
            model
                .commit_packed(&[PackedStepItem {
                    slot,
                    tokens,
                    need_logits: false,
                }])
                .unwrap();
            slot
        };
        let cached = commit(&mut model, &[4; 16]);
        model.free_slot(cached).unwrap();
        let first = commit(&mut model, &[2; 32]);
        let second = commit(&mut model, &[3; 16]);
        assert_eq!(model.kv_pool_available_blocks(), 1);
        let before = model.prefix_cache_stats();
        let error = model
            .step_packed(&[
                PackedStepItem {
                    slot: first,
                    tokens: &[2],
                    need_logits: true,
                },
                PackedStepItem {
                    slot: second,
                    tokens: &[3],
                    need_logits: true,
                },
            ])
            .err()
            .unwrap();
        assert_eq!(error.field, "KV pool");
        assert_eq!(model.prefix_cache_stats(), before);
        assert_eq!(model.peek_prefix_pages(&[4; 17]), (1, 1));
        assert_eq!(model.slot_position(first), Some(32));
        assert_eq!(model.slot_position(second), Some(16));
        model.check_healthy().unwrap();
    }

    #[test]
    fn prefix_slot_allocation_refunds_its_pin_when_table_upload_fails() {
        let mut model = host_model();
        let slot = model.allocate_slot().unwrap();
        let tokens = [2; KV_PAGE_TOKENS];
        model
            .try_reserve_slot_blocks(slot, tokens.len())
            .unwrap()
            .unwrap();
        model
            .commit_packed(&[PackedStepItem {
                slot,
                tokens: &tokens,
                need_logits: false,
            }])
            .unwrap();
        model
            .backing
            .as_mut()
            .unwrap()
            .execution
            .scratch
            .block_table = model.executor.alloc_u32(model.max_pages_per_seq).unwrap();
        assert!(
            model
                .allocate_slot_with_prefix(&[2; KV_PAGE_TOKENS + 1])
                .is_err()
        );
        assert_eq!(model.active_slots(), 1);
        model.free_slot(slot).unwrap();
        assert_eq!(model.kv_pool_pinned_blocks(), 0);
    }

    #[test]
    fn prelaunch_table_and_scratch_errors_rollback_every_new_block() {
        for table_error in [true, false] {
            let mut model = host_model();
            let first = model.allocate_slot().unwrap();
            let second = model.allocate_slot().unwrap();
            if table_error {
                model
                    .backing
                    .as_mut()
                    .unwrap()
                    .execution
                    .scratch
                    .block_table = model.executor.alloc_u32(model.max_pages_per_seq).unwrap();
            } else {
                model.backing.as_mut().unwrap().execution.scratch.token_ids =
                    model.executor.alloc_u32(1).unwrap();
            }
            let items = [
                PackedStepItem {
                    slot: first,
                    tokens: &[2],
                    need_logits: false,
                },
                PackedStepItem {
                    slot: second,
                    tokens: &[3],
                    need_logits: false,
                },
            ];
            assert!(model.step_packed(&items).is_err());
            assert_eq!(model.slot_allocated_blocks(first), 0);
            assert_eq!(model.slot_allocated_blocks(second), 0);
            assert_eq!(model.kv_pool_pinned_blocks(), 0);
            assert!(!model.faulted);
        }
    }

    #[test]
    fn post_forward_table_upload_failure_faults_the_model_until_retirement() {
        let mut model = host_model();
        model.allocate_slot().unwrap();
        let slot = model.allocate_slot().unwrap();
        let tokens = [2; KV_PAGE_TOKENS];
        model
            .try_reserve_slot_blocks(slot, tokens.len())
            .unwrap()
            .unwrap();
        model
            .backing
            .as_mut()
            .unwrap()
            .execution
            .scratch
            .block_table = model.executor.alloc_u32(model.max_pages_per_seq).unwrap();
        assert!(
            model
                .commit_packed(&[PackedStepItem {
                    slot,
                    tokens: &tokens,
                    need_logits: false
                }])
                .is_err()
        );
        assert!(model.free_slot(slot).is_err());
        assert_eq!(model.kv_pool_pinned_blocks(), 1);
        model.retire_failure().unwrap();
        model.release_all_slots_after_retire();
        assert_eq!(model.active_slots(), 0);
        assert_eq!(model.kv_pool_pinned_blocks(), 0);
    }
}
