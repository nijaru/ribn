//! Decoupled model state layout (`StateSlotId`, `StateSlotSpec`, `StateLayout`) and typed
//! logical pools (`KvBlockPool`, `RecurrentPool`) over a single shared [`PageArena`].

use serde::{Deserialize, Serialize};

use crate::dtype::DType;
use crate::error::{Result, RibnError};
use crate::memory::{FenceId, PageArena, PageId};

/// Explicit state slot identifier, decoupled from weight layer indices and visit counts.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct StateSlotId(pub u16);

/// Logical KV group identifier grouping layers that share eviction/window/prefix semantics.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct KvGroupId(pub u16);

/// Specification of one typed per-sequence state slot declared by a model architecture.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum StateSlotSpec {
    /// Paged KV cache slot (e.g., Gemma 4 SWA/global with optional `V = K`, Inkling 2 48 visits).
    KvCache {
        num_kv_heads: u32,
        head_dim: u32,
        dtype: DType,
        /// When true (e.g., Gemma 4 global layers), V aliases K and consumes zero extra bytes.
        unified_k_as_v: bool,
        /// `Some(W)` for sliding-window attention; `None` for full-context attention.
        window: Option<u32>,
        /// Whether blocks in this slot may be inserted into / reused from `RadixCache`.
        prefix_cacheable: bool,
    },
    /// Sparse attention indexer cache (e.g., Qwen4 QSA MQA indexer).
    SparseIndexer {
        /// Compressed entries share a cadence across the layout.
        tokens_per_entry: u32,
        /// Encoded bytes for this slot, excluding any fixed recurrent tail.
        bytes_per_entry: u32,
    },
    /// Fixed-size per-request recurrent state (e.g., Qwen4 GDN matrix, Inkling 2 short-convs).
    Recurrent {
        bytes_per_request: usize,
        /// True if the backend maintains ping-pong / rollbackable recurrent buffers for overlap.
        supports_rollback: bool,
    },
}

impl StateSlotSpec {
    /// Byte footprint of a single token in a KV cache slot (`None` for non-KV slots).
    #[must_use]
    pub const fn kv_bytes_per_token(&self) -> Option<usize> {
        match *self {
            Self::KvCache {
                num_kv_heads,
                head_dim,
                dtype,
                unified_k_as_v,
                ..
            } => {
                let arrays = if unified_k_as_v { 1 } else { 2 };
                Some(
                    (num_kv_heads as usize)
                        .saturating_mul(head_dim as usize)
                        .saturating_mul(arrays * dtype.byte_size()),
                )
            }
            Self::SparseIndexer { .. } | Self::Recurrent { .. } => None,
        }
    }
}

/// A logical KV group packing all KV slots that share `(window, prefix_cacheable)` into one
/// block unit allocated as an integer number of uniform physical pages.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct KvGroupLayout {
    pub group_id: KvGroupId,
    pub slots: Vec<StateSlotId>,
    pub window: Option<u32>,
    pub prefix_cacheable: bool,
    pub bytes_per_token: usize,
    pub logical_block_bytes: usize,
    pub pages_per_block: usize,
    pub exact_page_multiple: bool,
}

/// Complete state layout declared by a model architecture.
///
/// Never assumes `layer_id == kv_slot_id` or `1 layer == 1 visit`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct StateLayout {
    pub slots: Vec<StateSlotSpec>,
    pub kv_block_tokens: u32,
}

impl StateLayout {
    /// Validate and construct a new [`StateLayout`].
    pub fn new(slots: Vec<StateSlotSpec>, kv_block_tokens: u32) -> Result<Self> {
        if kv_block_tokens == 0 {
            return Err(RibnError::InvalidConfig(
                "StateLayout kv_block_tokens must be > 0".into(),
            ));
        }
        if slots.len() > usize::from(u16::MAX) {
            return Err(RibnError::InvalidConfig(
                "StateLayout exceeds u16::MAX slots".into(),
            ));
        }
        let layout = Self {
            slots,
            kv_block_tokens,
        };
        layout.index_layout()?;
        Ok(layout)
    }

    /// Look up a slot specification by [`StateSlotId`].
    #[must_use]
    pub fn get(&self, id: StateSlotId) -> Option<&StateSlotSpec> {
        self.slots.get(usize::from(id.0))
    }

    /// Group all `KvCache` slots by `(window, prefix_cacheable)` and compute physical page counts
    /// for `page_size_bytes`.
    #[must_use]
    pub fn kv_groups(&self, page_size_bytes: usize) -> Vec<KvGroupLayout> {
        let mut keys: Vec<(Option<u32>, bool)> = Vec::new();
        for spec in &self.slots {
            if let StateSlotSpec::KvCache {
                window,
                prefix_cacheable,
                ..
            } = *spec
            {
                let key = (window, prefix_cacheable);
                if !keys.contains(&key) {
                    keys.push(key);
                }
            }
        }

        keys.into_iter()
            .enumerate()
            .map(|(idx, (window, prefix_cacheable))| {
                let mut group_slots = Vec::new();
                let mut bytes_per_token = 0_usize;
                for (slot_idx, spec) in self.slots.iter().enumerate() {
                    if let StateSlotSpec::KvCache {
                        window: w,
                        prefix_cacheable: p,
                        ..
                    } = *spec
                        && w == window
                        && p == prefix_cacheable
                    {
                        group_slots.push(StateSlotId(slot_idx as u16));
                        bytes_per_token = bytes_per_token
                            .saturating_add(spec.kv_bytes_per_token().expect("KV slot"));
                    }
                }
                let logical_block_bytes =
                    bytes_per_token.saturating_mul(self.kv_block_tokens as usize);
                let exact_page_multiple =
                    logical_block_bytes > 0 && logical_block_bytes.is_multiple_of(page_size_bytes);
                let pages_per_block = logical_block_bytes.div_ceil(page_size_bytes).max(1);
                KvGroupLayout {
                    group_id: KvGroupId(idx as u16),
                    slots: group_slots,
                    window,
                    prefix_cacheable,
                    bytes_per_token,
                    logical_block_bytes,
                    pages_per_block,
                    exact_page_multiple,
                }
            })
            .collect()
    }

    /// Total physical pages required per logical block across all KV groups.
    #[must_use]
    pub fn total_kv_pages_per_block(&self, page_size_bytes: usize) -> usize {
        self.kv_groups(page_size_bytes)
            .iter()
            .map(|g| g.pages_per_block)
            .sum()
    }

    /// Resolve one packed entry to page-local spans in stream order.
    /// The last (partial) entry is writable, but page padding is not history.
    pub fn index_entry_spans(
        &self,
        row: &crate::runner::SeqStep,
        entry: usize,
        page_bytes: usize,
    ) -> Result<impl Iterator<Item = (PageId, std::ops::Range<usize>)>> {
        let layout = self
            .index_layout()?
            .ok_or_else(|| RibnError::InvalidConfig("layout has no sparse index".into()))?;
        let invalid = || {
            RibnError::InvalidArgument("index entry outside planned history or page table".into())
        };
        let tokens = (row.position_offset as usize)
            .checked_add(row.token_ids.len())
            .ok_or_else(invalid)?;
        if page_bytes == 0 || entry >= tokens.div_ceil(layout.tokens as usize) {
            return Err(invalid());
        }
        let width = layout.bytes as usize;
        let start = entry.checked_mul(width).ok_or_else(invalid)?;
        let end = start.checked_add(width).ok_or_else(invalid)?;
        let pages = row
            .index_pages
            .get(start / page_bytes..end.div_ceil(page_bytes))
            .ok_or_else(invalid)?;
        let mut offset = start % page_bytes;
        let mut remaining = width;
        Ok(pages.iter().copied().map(move |page| {
            let len = remaining.min(page_bytes - offset);
            let range = offset..offset + len;
            remaining -= len;
            offset = 0;
            (page, range)
        }))
    }

    pub(crate) fn index_layout(&self) -> Result<Option<IndexLayout>> {
        let mut packed = None;
        for slot in &self.slots {
            if let StateSlotSpec::SparseIndexer {
                tokens_per_entry,
                bytes_per_entry,
            } = *slot
            {
                let index = packed.get_or_insert(IndexLayout {
                    tokens: tokens_per_entry,
                    bytes: 0,
                });
                if tokens_per_entry == 0 || bytes_per_entry == 0 || tokens_per_entry != index.tokens
                {
                    return Err(RibnError::InvalidConfig("sparse index slots require positive widths and a common positive token stride".into()));
                }
                index.bytes = index.bytes.checked_add(bytes_per_entry).ok_or_else(|| {
                    RibnError::InvalidConfig("sparse index entry exceeds u32".into())
                })?;
            }
        }
        Ok(packed)
    }

    /// Total physical pages required per active request across all `Recurrent` slots.
    #[must_use]
    pub fn recurrent_pages_per_request(&self, page_size_bytes: usize) -> usize {
        self.slots
            .iter()
            .filter_map(|spec| match *spec {
                StateSlotSpec::Recurrent {
                    bytes_per_request, ..
                } => Some(bytes_per_request.div_ceil(page_size_bytes).max(1)),
                _ => None,
            })
            .fold(0, usize::saturating_add)
    }

    /// Verify that every KV group's logical block packs to an exact integer multiple of
    /// `page_size_bytes` (Invariant 4).
    pub fn verify_exact_kv_page_packing(&self, page_size_bytes: usize) -> Result<()> {
        for group in self.kv_groups(page_size_bytes) {
            if !group.exact_page_multiple {
                return Err(RibnError::InvalidConfig(format!(
                    "KV group {:?} logical block size {} bytes is not an exact integer multiple of page_size {} bytes",
                    group.group_id, group.logical_block_bytes, page_size_bytes
                )));
            }
        }
        Ok(())
    }

    /// True if any `Recurrent` slot exists. Recurrent state is not restored on
    /// prefix-cache reuse (admission allocates fresh pages and forwards only the
    /// uncached suffix), so the scheduler disables prefix reuse for such layouts
    /// until checkpoint/restore parity is implemented and qualified.
    #[must_use]
    pub fn has_recurrent_slots(&self) -> bool {
        self.slots
            .iter()
            .any(|spec| matches!(spec, StateSlotSpec::Recurrent { .. }))
    }

    /// Compute the exact number of physical pages required to hold one full sequence of length
    /// `seq_len` tokens.
    ///
    /// Every KV group — including sliding-window groups — is counted at full
    /// history. That matches what the scheduler actually allocates: block sets
    /// are allocated per logical block for the whole sequence and page tables
    /// are absolute-addressed, so a windowed group currently retains every
    /// block. Window-capped retention is a future runner-addressing change;
    /// until it lands, counting it here would make the capacity envelope
    /// unsound (admission could fail for configs validation accepted).
    #[must_use]
    pub fn pages_for_sequence(&self, seq_len: u32, page_size_bytes: usize) -> usize {
        let total_blocks = seq_len.div_ceil(self.kv_block_tokens) as usize;
        let kv_pages: usize = self
            .kv_groups(page_size_bytes)
            .iter()
            .map(|g| total_blocks.saturating_mul(g.pages_per_block))
            .fold(0, usize::saturating_add);
        let indexer_pages = match self.index_layout() {
            Ok(Some(index)) => index.pages(seq_len, page_size_bytes),
            Ok(None) => 0,
            Err(_) => return usize::MAX,
        };
        let recurrent_pages = self.recurrent_pages_per_request(page_size_bytes);
        kv_pages
            .saturating_add(indexer_pages)
            .saturating_add(recurrent_pages)
    }
}

/// Allocated physical pages representing one logical KV block across a KV group.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct KvBlock {
    pub group_id: KvGroupId,
    pub pages: Vec<PageId>,
}

/// Typed KV block allocator backed directly by the shared [`PageArena`] (zero slab pinning).
#[derive(Debug)]
pub struct KvBlockPool {
    groups: Vec<KvGroupLayout>,
}

impl KvBlockPool {
    #[must_use]
    pub fn new(layout: &StateLayout, page_size_bytes: usize) -> Self {
        Self {
            groups: layout.kv_groups(page_size_bytes),
        }
    }

    #[must_use]
    pub fn groups(&self) -> &[KvGroupLayout] {
        &self.groups
    }

    /// Allocate one logical KV block for `group_id` from `arena`.
    pub fn alloc_block(&self, arena: &mut PageArena, group_id: KvGroupId) -> Result<KvBlock> {
        let group = self
            .groups
            .get(usize::from(group_id.0))
            .ok_or_else(|| RibnError::NotFound(format!("unknown KvGroupId({})", group_id.0)))?;
        let pages = arena.alloc_pages(group.pages_per_block)?;
        Ok(KvBlock { group_id, pages })
    }

    /// Return a logical KV block's pages to `arena` gated by `fence_id`.
    pub fn free_block(
        &self,
        arena: &mut PageArena,
        fence_id: FenceId,
        block: KvBlock,
    ) -> Result<()> {
        arena.free_deferred(fence_id, block.pages)
    }
}

/// Packed across slots at each compressed position, independent of KV block boundaries.
#[derive(Clone, Copy, Debug)]
pub(crate) struct IndexLayout {
    tokens: u32,
    bytes: u32,
}

impl IndexLayout {
    pub(crate) fn pages(self, tokens: u32, page_bytes: usize) -> usize {
        let bytes = u64::from(tokens.div_ceil(self.tokens)) * u64::from(self.bytes);
        usize::try_from(bytes.div_ceil(page_bytes as u64)).unwrap_or(usize::MAX)
    }
}

/// Typed recurrent-state allocator backed by the shared [`PageArena`].
#[derive(Debug)]
pub struct RecurrentPool {
    slot_pages: Vec<(StateSlotId, usize)>,
}

impl RecurrentPool {
    #[must_use]
    pub fn new(layout: &StateLayout, page_size_bytes: usize) -> Self {
        let slot_pages = layout
            .slots
            .iter()
            .enumerate()
            .filter_map(|(idx, spec)| match *spec {
                StateSlotSpec::Recurrent {
                    bytes_per_request, ..
                } => Some((
                    StateSlotId(idx as u16),
                    bytes_per_request.div_ceil(page_size_bytes).max(1),
                )),
                _ => None,
            })
            .collect();
        Self { slot_pages }
    }

    /// Total physical pages needed per request across all recurrent slots.
    #[must_use]
    pub fn pages_per_request(&self) -> usize {
        self.slot_pages.iter().map(|(_, p)| *p).sum()
    }

    /// Allocate pages for all recurrent slots of one request from `arena`.
    pub fn alloc_request(&self, arena: &mut PageArena) -> Result<Vec<PageId>> {
        let total = self.pages_per_request();
        if total == 0 {
            return Ok(Vec::new());
        }
        arena.alloc_pages(total)
    }

    /// Return a request's recurrent pages to `arena` gated by `fence_id`.
    pub fn free_request(
        &self,
        arena: &mut PageArena,
        fence_id: FenceId,
        pages: Vec<PageId>,
    ) -> Result<()> {
        arena.free_deferred(fence_id, pages)
    }
}
