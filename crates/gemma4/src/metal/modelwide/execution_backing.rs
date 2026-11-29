//! One reservation for the paged KV and scratch used by a native submission.

use engine_metal::{MetalDeviceBf16, MetalDeviceU32};
use ribn_foundation::PoolLease;

use super::Gemma4MetalModelWideConfig;
use super::batch_scratch::{BatchScratch, ScratchLayout};
use super::kv_backing::{KvBacking, KvBackingPlan};
use crate::{Gemma4Config, Gemma4Error};

pub(super) struct ExecutionLayout {
    kv: KvBackingPlan,
    scratch: ScratchLayout,
    pub(super) bytes: u64,
}

impl ExecutionLayout {
    pub(super) fn new(
        config: &Gemma4Config,
        limits: Gemma4MetalModelWideConfig,
        max_pages_per_seq: usize,
    ) -> Result<Self, Gemma4Error> {
        let kv = KvBackingPlan::new(config, limits.num_kv_blocks)?;
        let scratch = ScratchLayout::new(config, limits, max_pages_per_seq)?;
        let bytes = kv.bytes.checked_add(scratch.bytes()?).ok_or_else(|| {
            Gemma4Error::new("Metal execution backing", "combined buffer bytes overflow")
        })?;
        Ok(Self { kv, scratch, bytes })
    }

    pub(super) const fn last_kv_owner(&self) -> usize {
        self.kv.last_owner
    }

    pub(super) fn materialize(
        self,
        lease: PoolLease,
        mut bf16: impl FnMut(usize) -> Result<MetalDeviceBf16, Gemma4Error>,
        indices: impl FnMut(usize) -> Result<MetalDeviceU32, Gemma4Error>,
    ) -> Result<ExecutionBacking, Gemma4Error> {
        debug_assert_eq!(self.bytes, lease.bytes());
        // On a partial build, locals and partial buffers drop before the lease
        // parameter. There is no device submission during materialization.
        let kv = self.kv.materialize(&mut bf16)?;
        let scratch = self.scratch.build(bf16, indices)?;
        Ok(ExecutionBacking { kv, scratch, lease })
    }
}

pub(super) struct ExecutionBacking {
    // Field drop order: release both sets of buffers before refunding the grant.
    pub(super) kv: KvBacking,
    pub(super) scratch: BatchScratch,
    lease: PoolLease,
}

impl ExecutionBacking {
    pub(super) const fn bytes(&self) -> u64 {
        self.lease.bytes()
    }
}

pub(super) fn checked_buffer_bytes(elements: usize, element_bytes: usize) -> Option<u64> {
    elements
        .checked_mul(element_bytes)
        .filter(|&bytes| bytes > 0 && isize::try_from(bytes).is_ok())
        .and_then(|bytes| u64::try_from(bytes).ok())
}
