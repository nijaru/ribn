//! Checked, charged backing for the fixed Metal KV block pool.

use engine_metal::MetalDeviceBf16;
use ribn_foundation::PoolLease;

use super::KV_PAGE_TOKENS;
use crate::{Gemma4Config, Gemma4Error};

pub(super) struct KvBackingPlan {
    layers: Vec<Option<usize>>,
    pub(super) bytes: u64,
    pub(super) last_owner: usize,
}

impl KvBackingPlan {
    pub(super) fn new(config: &Gemma4Config, blocks: usize) -> Result<Self, Gemma4Error> {
        let overflow =
            || Gemma4Error::new("Metal KV backing", "invalid or overflowing buffer size");
        let head_tokens = blocks
            .checked_mul(KV_PAGE_TOKENS)
            .and_then(|n| n.checked_mul(config.num_key_value_heads()))
            .filter(|&n| n > 0)
            .ok_or_else(overflow)?;
        let mut layers = Vec::with_capacity(config.layers().len());
        let mut bytes = 0_u64;
        let mut last_owner = None;
        for (layer, geometry) in config.layers().iter().enumerate() {
            if geometry.kv_owner != layer {
                layers.push(None);
                continue;
            }
            let elements = head_tokens
                .checked_mul(geometry.head_dim)
                .ok_or_else(overflow)?;
            let buffer_bytes = elements
                .checked_mul(size_of::<u16>())
                .filter(|&n| n > 0 && isize::try_from(n).is_ok())
                .and_then(|n| u64::try_from(n).ok())
                .ok_or_else(overflow)?;
            bytes = buffer_bytes
                .checked_mul(2) // K and V
                .and_then(|pair| bytes.checked_add(pair))
                .ok_or_else(overflow)?;
            layers.push(Some(elements));
            last_owner = Some(layer);
        }
        Ok(Self {
            layers,
            bytes,
            last_owner: last_owner
                .ok_or_else(|| Gemma4Error::new("Metal KV backing", "no KV owners"))?,
        })
    }

    pub(super) fn materialize(
        self,
        lease: PoolLease,
        mut allocate: impl FnMut(usize) -> Result<MetalDeviceBf16, Gemma4Error>,
    ) -> Result<KvBacking, Gemma4Error> {
        debug_assert_eq!(self.bytes, lease.bytes());
        // Attach the lease before building any owner buffers, so an allocation
        // error also drops the partial backing before returning its charge.
        let mut backing = KvBacking {
            owners: Vec::with_capacity(self.layers.len()),
            lease,
        };
        for elements in self.layers {
            let layer = if let Some(elements) = elements {
                let keys = allocate(elements)?;
                let values = allocate(elements)?;
                Some(OwnerKv { keys, values })
            } else {
                None
            };
            backing.owners.push(layer);
        }
        Ok(backing)
    }
}

pub(super) struct OwnerKv {
    pub(super) keys: MetalDeviceBf16,
    pub(super) values: MetalDeviceBf16,
}

pub(super) struct KvBacking {
    // Field drop order: release every buffer before refunding its reservation.
    pub(super) owners: Vec<Option<OwnerKv>>,
    lease: PoolLease,
}

impl KvBacking {
    pub(super) const fn bytes(&self) -> u64 {
        self.lease.bytes()
    }
}
