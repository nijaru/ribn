//! Prepared layouts and one lease for the native model's resident buffers.

use engine_metal::{
    MetalBf16Buffer, MetalBf16Executor, MetalDeviceBf16, MetalDeviceF32, MetalDeviceU32,
};
use ribn_foundation::PoolLease;

use super::execution_backing::{ExecutionBacking, ExecutionLayout, checked_buffer_bytes};
use super::weight_plan::WeightPlan;
use super::{GeluTable, Gemma4MetalModelWideConfig, ModelWideWeights, metal_error};
use crate::{Gemma4Error, Gemma4Source, inverse_frequencies};

pub(super) struct ResidentLayout<'a> {
    execution: ExecutionLayout,
    weights: WeightPlan<'a>,
    inv_freqs: Vec<Vec<f32>>,
    pub(super) bytes: u64,
}

impl<'a> ResidentLayout<'a> {
    pub(super) fn new(
        source: &'a Gemma4Source,
        limits: Gemma4MetalModelWideConfig,
        max_pages_per_seq: usize,
    ) -> Result<Self, Gemma4Error> {
        let config = source.config();
        let execution = ExecutionLayout::new(config, limits, max_pages_per_seq)?;
        let weights = WeightPlan::new(source, limits.quant)?;
        let inv_freqs: Vec<_> = (0..config.layers().len())
            .map(|layer| inverse_frequencies(config, layer))
            .collect::<Result<_, _>>()?;
        let invalid =
            || Gemma4Error::new("Metal resident backing", "combined buffer bytes overflow");
        let base = execution
            .bytes
            .checked_add(weights.bytes)
            .and_then(|bytes| bytes.checked_add(u64::try_from(GeluTable::BYTES).ok()?))
            .ok_or_else(invalid)?;
        let bytes = inv_freqs.iter().try_fold(base, |total, layer| {
            checked_buffer_bytes(layer.len(), size_of::<f32>())
                .and_then(|bytes| total.checked_add(bytes))
                .ok_or_else(invalid)
        })?;
        Ok(Self {
            execution,
            weights,
            inv_freqs,
            bytes,
        })
    }

    pub(super) const fn weights_bytes(&self) -> u64 {
        self.weights.bytes
    }

    pub(super) const fn kv_bytes(&self) -> u64 {
        self.execution.kv_bytes()
    }

    pub(super) const fn last_kv_owner(&self) -> usize {
        self.execution.last_kv_owner()
    }

    pub(super) fn materialize(
        self,
        lease: PoolLease,
        executor: &MetalBf16Executor,
        bf16: impl FnMut(usize) -> Result<MetalDeviceBf16, Gemma4Error>,
        indices: impl FnMut(usize) -> Result<MetalDeviceU32, Gemma4Error>,
    ) -> Result<ResidentBacking, Gemma4Error> {
        debug_assert_eq!(lease.bytes(), self.bytes);
        // No device submission during loading. On error, local and partial
        // buffers drop before the lease parameter.
        let execution = self.execution.materialize(bf16, indices)?;
        let weights = self.weights.materialize(executor)?;
        let gelu = GeluTable::new()?;
        debug_assert_eq!(std::mem::size_of_val(gelu.values()), GeluTable::BYTES);
        let gelu_table = executor
            .upload(gelu.values())
            .map_err(|e| metal_error(&e))?;
        let inv_freqs = self
            .inv_freqs
            .iter()
            .map(|layer| executor.upload_f32(layer).map_err(|e| metal_error(&e)))
            .collect::<Result<_, _>>()?;
        Ok(ResidentBacking {
            execution,
            weights,
            gelu_table,
            inv_freqs,
            lease,
        })
    }
}

pub(super) struct ResidentBacking {
    // Field drop order: release all buffers before refunding the grant.
    pub(super) execution: ExecutionBacking,
    pub(super) weights: ModelWideWeights,
    pub(super) gelu_table: MetalBf16Buffer,
    pub(super) inv_freqs: Vec<MetalDeviceF32>,
    lease: PoolLease,
}

impl ResidentBacking {
    pub(super) const fn bytes(&self) -> u64 {
        self.lease.bytes()
    }
}
