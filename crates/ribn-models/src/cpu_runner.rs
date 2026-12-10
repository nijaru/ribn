//! `CpuRefModelRunner`: the numerical oracle `ModelRunner` used by `ribn verify` and parity tests.
//!
//! It owns exactly the three pieces the oracle needs — a [`ModelInstance`], a [`CpuRefBackend`],
//! and the [`WeightStore`] they execute over — registers every weight once at construction, resets
//! the scratch arena at the start of each step, and applies greedy (plus optional top-logprobs)
//! sampling on the host side.

use std::collections::HashMap;
use std::sync::Arc;

use ribn_core::{
    CpuRefBackend, DeviceTensor, FenceId, GpuOps, ModelRunner, ParallelConfig, RankStepPlan,
    Result, RibnError, SamplingParams, StateLayout, StepOutput, WeightStore, WeightView,
    log_softmax,
};

use crate::registry::{ModelArchitecture, ModelInstance, ModelPlan};

/// Default scratch capacity for oracle steps (`8 MiB` of f32 activations).
pub const DEFAULT_SCRATCH_BYTES: usize = 8 * 1024 * 1024;

/// Synchronous single-device [`ModelRunner`] over [`CpuRefBackend`].
pub struct CpuRefModelRunner {
    instance: Box<dyn ModelInstance>,
    backend: CpuRefBackend,
    layout: StateLayout,
    next_fence: u64,
}

impl CpuRefModelRunner {
    /// Build an instance, register its weights into the backend, and bind resolved views.
    ///
    /// # Errors
    /// Propagates architecture build failures, scratch allocation failures, and missing weights.
    pub fn new(
        arch: &Arc<dyn ModelArchitecture>,
        plan: &ModelPlan,
        mut store: WeightStore,
        scratch_bytes: usize,
    ) -> Result<Self> {
        let mut backend = CpuRefBackend::new(plan.state_layout.clone(), scratch_bytes)?;
        let instance = arch.build(plan, Arc::new(store.clone()))?;
        let layout = plan.state_layout.clone();

        let mut cache: HashMap<String, WeightView> = HashMap::new();
        instance.bind_weights(&mut |name| {
            if let Some(view) = cache.get(name) {
                return Ok(view.clone());
            }
            let stored = store.take(name).ok_or_else(|| {
                RibnError::NotFound(format!("weight store is missing tensor: {name}"))
            })?;
            let buffer = backend.register_buffer(stored.data.to_vec());
            let scales = stored
                .scales
                .as_ref()
                .map(|s| backend.register_buffer(s.to_vec()));
            let view = WeightView {
                buffer,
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
        })
    }

    /// Borrow the oracle backend (tests read activations through it).
    #[must_use]
    pub const fn backend(&self) -> &CpuRefBackend {
        &self.backend
    }

    /// Mutably borrow the oracle backend.
    pub fn backend_mut(&mut self) -> &mut CpuRefBackend {
        &mut self.backend
    }

    /// Borrow the wrapped model instance.
    #[must_use]
    pub fn instance(&self) -> &dyn ModelInstance {
        self.instance.as_ref()
    }

    /// Execute one step, keeping the pre-sampling logits.
    ///
    /// [`ModelRunner::execute_step`] samples and discards the distribution; `ribn verify` needs
    /// both to compute KL divergence and top-k logprob deltas against a candidate run. The
    /// returned tensor lives in the scratch arena and is only valid until the next step.
    ///
    /// # Errors
    /// Propagates forward execution and sampling failures.
    pub fn execute_step_with_logits(
        &mut self,
        plans: &[RankStepPlan],
    ) -> Result<(StepOutput, DeviceTensor)> {
        let [plan] = plans else {
            return Err(RibnError::InvalidConfig(format!(
                "CpuRefModelRunner executes a single rank per step, got {} plans",
                plans.len()
            )));
        };
        self.backend.scratch().reset();
        let logits = self.instance.forward_step(plan, &mut self.backend)?;
        let mut dims = logits.view.shape.iter().rev();
        let vocab = *dims
            .next()
            .ok_or_else(|| RibnError::Execution("logits tensor is missing a vocab dim".into()))?;
        let rows: usize = dims.product();
        let all = self.backend.read_tensor_f32(&logits.view)?;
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
        let mut top_logprobs = Vec::new();
        let mut emit_row = 0usize;
        for seq in &plan.seqs {
            if seq.emit_token && !seq.token_ids.is_empty() {
                if emit_row >= rows {
                    return Err(RibnError::Execution(
                        "model emitted fewer logit rows than the step planned".into(),
                    ));
                }
                let (token, top) = sample_row(
                    &all[emit_row * vocab..emit_row * vocab + vocab],
                    softcap,
                    &seq.sampling,
                )?;
                sampled_tokens.push((seq.req_id, vec![token]));
                if let Some(top) = top {
                    top_logprobs.push((seq.req_id, top));
                }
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

/// Greedy token plus optional `(token, logprob)` ranking.
type SampledRow = (u32, Option<Vec<(u32, f32)>>);

/// Greedy argmax over softcapped logits with optional top-k logprobs.
fn sample_row(logits: &[f32], softcap: Option<f32>, params: &SamplingParams) -> Result<SampledRow> {
    if logits.is_empty() {
        return Err(RibnError::InvalidArgument(
            "cannot sample from an empty logit row".into(),
        ));
    }
    let cap = |v: f32| match softcap {
        Some(cap) if cap > 0.0 => cap * (v / cap).tanh(),
        _ => v,
    };
    let mut best_id = 0u32;
    let mut best = f32::NEG_INFINITY;
    for (id, &raw) in logits.iter().enumerate() {
        let value = cap(raw);
        if value > best {
            best = value;
            best_id = id as u32;
        }
    }
    let requested = params.top_logprobs.unwrap_or(0);
    if requested == 0 {
        return Ok((best_id, None));
    }

    let capped: Vec<f32> = logits.iter().copied().map(cap).collect();
    let logprobs = log_softmax(&capped);
    let mut order: Vec<usize> = (0..logprobs.len()).collect();
    order.sort_by(|&a, &b| logprobs[b].total_cmp(&logprobs[a]).then_with(|| a.cmp(&b)));
    let top = order
        .into_iter()
        .take(usize::from(requested))
        .map(|id| (id as u32, logprobs[id]))
        .collect();
    Ok((best_id, Some(top)))
}

impl ModelRunner for CpuRefModelRunner {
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
        // The oracle completes every op synchronously before `execute_step` returns.
        Ok(())
    }
}
