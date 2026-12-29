//! Paged attention with GQA, sliding-window attention, and unified `V = K` KV slots.

use ribn_core::{AttnMeta, PageId, Result, RibnError, StateSlotId, TensorView, TensorViewMut};

use crate::layers::LayerCtx;

/// Paged attention over one declared [`StateSlotId`].
///
/// The slot identity is independent of the weight layer index: several layers may attend through
/// the same slot (Gemma 4 KV-shared tail layers) and a slot may be declared without a matching
/// layer-local projection.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PagedAttention {
    num_q_heads: u32,
    num_kv_heads: u32,
    head_dim: u32,
    scale: f32,
    window: Option<u32>,
    unified_k_as_v: bool,
    slot: StateSlotId,
}

impl PagedAttention {
    /// Build attention over `slot` with `num_q_heads` query heads sharing `num_kv_heads` keys.
    ///
    /// # Errors
    /// Rejects head geometries that cannot form integer GQA groups or non-positive dimensions.
    pub fn new(
        num_q_heads: u32,
        num_kv_heads: u32,
        head_dim: u32,
        scale: f32,
        window: Option<u32>,
        unified_k_as_v: bool,
        slot: StateSlotId,
    ) -> Result<Self> {
        if num_q_heads == 0 || num_kv_heads == 0 || head_dim == 0 {
            return Err(RibnError::InvalidConfig(format!(
                "PagedAttention requires positive heads/head_dim (q={num_q_heads}, kv={num_kv_heads}, dim={head_dim})"
            )));
        }
        if !num_q_heads.is_multiple_of(num_kv_heads) {
            return Err(RibnError::InvalidConfig(format!(
                "num_q_heads {num_q_heads} must be a multiple of num_kv_heads {num_kv_heads}"
            )));
        }
        if !scale.is_finite() || scale <= 0.0 {
            return Err(RibnError::InvalidConfig(format!(
                "attention scale must be finite and positive, got {scale}"
            )));
        }
        Ok(Self {
            num_q_heads,
            num_kv_heads,
            head_dim,
            scale,
            window,
            unified_k_as_v,
            slot,
        })
    }

    /// Query head count.
    #[must_use]
    pub const fn num_q_heads(&self) -> u32 {
        self.num_q_heads
    }

    /// Key/value head count.
    #[must_use]
    pub const fn num_kv_heads(&self) -> u32 {
        self.num_kv_heads
    }

    /// Per-head channel width.
    #[must_use]
    pub const fn head_dim(&self) -> u32 {
        self.head_dim
    }

    /// Query scaling factor.
    #[must_use]
    pub const fn scale(&self) -> f32 {
        self.scale
    }

    /// Sliding-window width, or `None` for full-context attention.
    #[must_use]
    pub const fn window(&self) -> Option<u32> {
        self.window
    }

    /// True when value tensors alias key tensors in the KV slot.
    #[must_use]
    pub const fn unified_k_as_v(&self) -> bool {
        self.unified_k_as_v
    }

    /// State slot this layer reads and (for KV owners) writes.
    #[must_use]
    pub const fn slot(&self) -> StateSlotId {
        self.slot
    }

    /// Query heads per key/value head.
    #[must_use]
    pub const fn query_group_size(&self) -> u32 {
        self.num_q_heads / self.num_kv_heads
    }

    /// Query width in channels for one token.
    #[must_use]
    pub const fn q_width(&self) -> usize {
        (self.num_q_heads * self.head_dim) as usize
    }

    /// Key/value width in channels for one token.
    #[must_use]
    pub const fn kv_width(&self) -> usize {
        (self.num_kv_heads * self.head_dim) as usize
    }

    /// Assemble attention metadata for one step.
    ///
    /// `seq_page_tables` holds, per sequence, that sequence's page table for *this* attention's KV
    /// group; sequences sharing a flattened multi-group table must be de-interleaved by the caller.
    #[must_use]
    pub fn meta<'a>(
        &self,
        token_seq_indices: &'a [u32],
        token_positions: &'a [u32],
        seq_page_tables: &'a [Vec<PageId>],
        block_tokens: u32,
    ) -> AttnMeta<'a> {
        AttnMeta {
            num_q_heads: self.num_q_heads,
            num_kv_heads: self.num_kv_heads,
            head_dim: self.head_dim,
            scale: self.scale,
            window: self.window,
            unified_k_as_v: self.unified_k_as_v,
            token_seq_indices,
            token_positions,
            seq_page_tables,
            block_tokens,
        }
    }

    /// Write this step's keys (and values unless `unified_k_as_v`) into the KV slot pages.
    ///
    /// # Errors
    /// Propagates page table and backend execution failures.
    pub fn write_kv(
        &self,
        ctx: &mut LayerCtx<'_>,
        k: &TensorView,
        v: Option<&TensorView>,
        meta: &AttnMeta,
    ) -> Result<()> {
        ctx.ops().kv_scatter(k, v, self.slot, meta)
    }

    /// Run paged scaled dot-product attention for `q`.
    ///
    /// # Errors
    /// Propagates missing KV pages and backend execution failures.
    pub fn attend(
        &self,
        ctx: &mut LayerCtx<'_>,
        q: &TensorView,
        meta: &AttnMeta,
        out: &TensorViewMut,
    ) -> Result<()> {
        ctx.ops().sdpa_paged(q, self.slot, meta, out)
    }
}
