use std::collections::HashSet;
use std::sync::Arc;

use ribn_core::{PAGE_SIZE_64K, Result, RibnError, SchedulerConfig, ScratchSlice, TensorProvider};

use super::{
    ACTIVATION_DTYPE, FfnRuntime, Gemma4Architecture, Gemma4Instance, Inspection,
    ModelArchitecture, ModelPlan,
};

const MAX_PAGES: usize = 65_536;
const MAX_SCRATCH: usize = 4 * 1024 * 1024 * 1024;

/// Synchronous serving backends with 256-byte aligned scratch arenas.
#[derive(Clone, Copy, Debug)]
pub enum GpuBackend {
    Metal,
    Cuda,
}

/// Validated checkpoint inventory and physical requirements for one serving runner.
pub struct PreparedModel {
    pub architecture: Arc<dyn ModelArchitecture>,
    pub plan: ModelPlan,
    pub tensors: HashSet<String>,
    pub scratch_bytes: usize,
    pub kv_pages: u32,
}

impl Gemma4Architecture {
    /// Inspect the text tower and preflight scheduler limits before uploading any weights.
    ///
    /// # Errors
    /// Rejects incompatible checkpoints, unsupported contexts and infeasible arena sizes.
    pub fn prepare(
        self,
        cfg: &serde_json::Value,
        provider: &dyn TensorProvider,
        limits: &SchedulerConfig,
        backend: GpuBackend,
    ) -> Result<PreparedModel> {
        let Inspection {
            plan,
            config,
            expected,
        } = self.inspect_checkpoint(cfg, provider)?;
        let context = limits.max_model_len;
        let concurrency = limits.max_concurrency;
        let rows = limits.max_tokens_per_step;
        if context == 0 || context > plan.max_position_embeddings {
            return Err(RibnError::InvalidConfig(format!(
                "max_model_len {context} outside checkpoint range 1..={}",
                plan.max_position_embeddings
            )));
        }
        if concurrency == 0 || rows == 0 {
            return Err(RibnError::InvalidConfig(
                "max_concurrency and max_tokens_per_step must be positive".into(),
            ));
        }
        let per_seq = plan.state_layout.pages_for_sequence(context, PAGE_SIZE_64K);
        let max_concurrency = MAX_PAGES
            .checked_div(per_seq)
            .ok_or_else(|| RibnError::InvalidConfig("empty KV layout".into()))?;
        if concurrency > max_concurrency {
            return Err(RibnError::CapacityExceeded(format!(
                "max_concurrency={concurrency} at max_model_len={context} requires {per_seq} pages per sequence; max_feasible_concurrency={max_concurrency} with {MAX_PAGES} pages"
            )));
        }
        let kv_pages = u32::try_from(concurrency * per_seq)
            .map_err(|_| RibnError::CapacityExceeded("KV pages overflow".into()))?;
        let instance = Gemma4Instance::new(config, plan.state_layout.clone())?;
        // At most one row emits per sequence. Every allocation is monotone in both counts.
        let scratch_bytes = instance.scratch_bytes(rows, rows.min(concurrency), backend)?;
        if scratch_bytes > MAX_SCRATCH {
            return Err(RibnError::CapacityExceeded(format!(
                "max_tokens_per_step={rows} needs {scratch_bytes} scratch bytes beyond the 4 GiB cap"
            )));
        }
        Ok(PreparedModel {
            architecture: Arc::new(self),
            plan,
            tensors: expected.into_iter().map(|(name, _)| name).collect(),
            scratch_bytes,
            kv_pages,
        })
    }
}

impl Gemma4Instance {
    fn scratch_bytes(&self, rows: usize, emit: usize, backend: GpuBackend) -> Result<usize> {
        let mut end = 0usize;
        let mut reserve = |len: usize| {
            let overflow = || RibnError::OutOfMemory("scratch offset overflow".into());
            let offset = end.checked_next_multiple_of(256).ok_or_else(overflow)?;
            end = offset.checked_add(len).ok_or_else(overflow)?;
            Ok(ScratchSlice { offset, len })
        };
        self.alloc_buffers(rows, emit, &mut reserve)?;
        for layer in &self.layers {
            if let FfnRuntime::Moe(block) = &layer.ffn {
                block.alloc_buffers(
                    if layer.spec.is_kv_owner { rows } else { emit },
                    self.config.expert_intermediate_size,
                    ACTIVATION_DTYPE,
                    &mut reserve,
                )?;
            }
        }
        // CudaModelRunner samples on-device after forward; Metal reads logits directly.
        if matches!(backend, GpuBackend::Cuda) && emit > 0 {
            reserve(
                emit.checked_mul(size_of::<u32>())
                    .ok_or_else(|| RibnError::OutOfMemory("sample buffer overflow".into()))?,
            )?;
        }
        Ok(end)
    }
}
