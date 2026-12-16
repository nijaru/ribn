//! Single-lane synchronous lowering for the pinned Qwen4 base decoder.
//! Scheduler pages reserve one whole non-cacheable continuation, including KV.
use super::{Decoder, DecoderState, PackedWeights, upload_error};
use cudarc::driver::{CudaContext, CudaSlice};
use ribn_core::{
    FenceId, GrammarMaskRegistry, HostTable, MemoryRegionId, ModelRunner, PAGE_SIZE_64K, PageArena,
    PageId, Result, RibnError, SchedulerConfig, SeqStep, StateLayout, StateSlotSpec, StepOutput,
    StepPlan,
};
use ribn_models::arch::qwen4::shard::{Checkpoint, Shard};
use std::sync::Arc;

const CHUNK: usize = 32;
const CONTEXT: u32 = 256;
const PAGES: usize = DecoderState::DEVICE_BYTES.div_ceil(PAGE_SIZE_64K);
const BRANCHES: usize = 8192;

/// Transfer this owner to the execution thread, then bind the borrowed runner
/// there. The weight allocation must outlive every CUDA view and Lt descriptor.
pub struct ServingWeights {
    weights: PackedWeights,
    lookup: Option<(Shard, HostTable)>,
}

impl ServingWeights {
    #[must_use]
    pub fn scheduler_config() -> SchedulerConfig {
        SchedulerConfig {
            max_concurrency: 1,
            max_model_len: CONTEXT,
            max_tokens_per_step: CHUNK,
            ..Default::default()
        }
    }

    pub fn arena() -> Result<PageArena> {
        PageArena::new(MemoryRegionId(0), PAGE_SIZE_64K, PAGES as u32)
    }

    /// Requested device payload, excluding allocator, driver and library overhead.
    pub fn device_bytes() -> Result<usize> {
        Ok(19_561_755_136
            + Decoder::device_bytes(CHUNK)?
            + DecoderState::DEVICE_BYTES
            + (CHUNK + 1) * BRANCHES * 2
            + Decoder::VOCAB_SIZE * 4)
    }
    pub fn pinned_bytes() -> Result<usize> {
        Decoder::pinned_bytes(CHUNK)
    }

    pub fn load(checkpoint: Checkpoint, device: usize, pinned: usize) -> Result<Self> {
        if device < Self::device_bytes()? || pinned < Self::pinned_bytes()? {
            return Err(RibnError::OutOfMemory(
                "insufficient Qwen4 single-lane allowance".into(),
            ));
        }
        let (mut shard, table) = checkpoint.into_parts();
        let context = CudaContext::new(0).map_err(upload_error)?;
        if context.compute_capability().map_err(upload_error)? < (8, 9) {
            return Err(RibnError::InvalidConfig(
                "packed Qwen4 requires sm_89 or newer".into(),
            ));
        }
        let stream = context.new_stream().map_err(upload_error)?;
        let weights = PackedWeights::load(&stream, &mut shard, 19_561_755_136)?;
        Ok(Self {
            weights,
            lookup: Some((shard, table)),
        })
    }

    pub fn bind(&mut self) -> Result<Box<dyn ModelRunner + '_>> {
        let (shard, table) = self
            .lookup
            .take()
            .ok_or_else(|| RibnError::InvalidConfig("Qwen4 already bound".into()))?;
        let stream = self.weights.data.stream();
        let decoder = Decoder::new(
            &self.weights,
            shard,
            table,
            CHUNK,
            Decoder::device_bytes(CHUNK)?,
            Self::pinned_bytes()?,
        )?;
        let layout = StateLayout::new(
            vec![StateSlotSpec::Recurrent {
                bytes_per_request: DecoderState::DEVICE_BYTES,
                supports_rollback: false,
            }],
            CONTEXT,
        )?;
        let runner = Runner {
            layout,
            decoder,
            active: None,
            masks: None,
            row: stream.alloc_zeros(BRANCHES).map_err(upload_error)?,
            logits: stream
                .alloc_zeros(Decoder::VOCAB_SIZE)
                .map_err(upload_error)?,
        };
        stream.synchronize().map_err(upload_error)?;
        Ok(Box::new(runner))
    }
}

struct Runner<'a> {
    layout: StateLayout,
    decoder: Decoder<'a>,
    active: Option<(u64, DecoderState)>,
    row: CudaSlice<u16>,
    logits: CudaSlice<f32>,
    masks: Option<Arc<GrammarMaskRegistry>>,
}

fn validate(seq: &SeqStep, live: Option<(u64, usize)>) -> Result<()> {
    let pos = seq.position_offset as usize;
    if !(1..=CHUNK).contains(&seq.token_ids.len())
        || pos + seq.token_ids.len() > CONTEXT as usize
        || (pos != 0 && live != Some((seq.req_id, pos)))
        || seq.adapter_id.is_some()
        || !seq.kv_page_tables.is_empty()
        || !seq.index_pages.is_empty()
        || seq.recurrent_pages.len() != PAGES
        || !seq
            .recurrent_pages
            .iter()
            .copied()
            .eq((0..PAGES as u32).map(PageId))
        || seq
            .token_ids
            .iter()
            .any(|&id| id as usize >= Decoder::VOCAB_SIZE)
    {
        return Err(RibnError::Execution(
            "invalid Qwen4 lane, continuation or page grant".into(),
        ));
    }
    Ok(())
}

impl ModelRunner for Runner<'_> {
    fn validate_binding(
        &self,
        config: &SchedulerConfig,
        arena: &PageArena,
        tokenizer: &dyn ribn_core::TokenizerBridge,
    ) -> Result<()> {
        if config.max_concurrency != 1
            || config.max_model_len > CONTEXT
            || config.max_tokens_per_step > CHUNK
            || arena.page_size_bytes != PAGE_SIZE_64K
            || arena.total_pages as usize != PAGES
            || arena.free_pages() != PAGES
            || tokenizer.vocab_size() != Decoder::VOCAB_SIZE
            || tokenizer.eos_token_ids() != [248_046]
        {
            return Err(RibnError::InvalidConfig(
                "incompatible Qwen4 scheduler, arena or vocabulary".into(),
            ));
        }
        Ok(())
    }
    fn state_layout(&self) -> &StateLayout {
        &self.layout
    }
    fn set_grammar_masks(&mut self, masks: Arc<GrammarMaskRegistry>) {
        self.masks = Some(masks);
    }

    fn execute_step(&mut self, plan: &StepPlan) -> Result<StepOutput> {
        let [seq] = plan.seqs.as_slice() else {
            return Err(RibnError::Execution(
                "Qwen4 requires one live sequence".into(),
            ));
        };
        validate(seq, self.active.as_ref().map(|(id, s)| (*id, s.position())))?;
        let prior = if seq.position_offset == 0 {
            // Cancellation may leave a completed history in this reserved lane.
            // Never keep it through replacement allocation or reuse its suffix.
            self.active = None;
            self.decoder.reset(DecoderState::DEVICE_BYTES)?
        } else {
            self.active.take().unwrap().1
        };
        let stream = self.logits.stream().clone();
        let mut batch;
        let branches = if seq.token_ids.len() == 1 {
            &mut self.row
        } else {
            batch = stream
                .alloc_zeros(seq.token_ids.len() * BRANCHES)
                .map_err(upload_error)?;
            &mut batch
        };
        let next = self
            .decoder
            .enqueue(prior, &seq.token_ids, branches, &mut self.logits)?;
        let scores = seq
            .emit_token
            .then(|| stream.clone_dtoh(&self.logits))
            .transpose()
            .map_err(upload_error)?;
        stream.synchronize().map_err(upload_error)?;
        let mut output = StepOutput {
            step_id: plan.step_id,
            fence_id: FenceId(plan.step_id),
            sampled_tokens: vec![],
            top_logprobs: None,
        };
        if let Some(scores) = scores {
            if !scores.iter().all(|v| v.is_finite()) {
                return Err(RibnError::Execution("nonfinite Qwen4 logits".into()));
            }
            let (token, report) = seq.sample_host(&scores, None, self.masks.as_deref())?;
            output.sampled_tokens.push((seq.req_id, vec![token]));
            output.top_logprobs = report.map(|r| vec![(seq.req_id, r)]);
        }
        self.active = Some((seq.req_id, next));
        Ok(output)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn lane_requires_exact_grant_and_history() {
        let mut seq = SeqStep {
            req_id: 7,
            position_offset: 0,
            token_ids: vec![1],
            adapter_id: None,
            grammar_mask: None,
            emit_token: true,
            sampling: ribn_core::SamplingParams::default(),
            kv_page_tables: vec![],
            index_pages: vec![],
            recurrent_pages: (0..PAGES as u32).map(PageId).collect(),
        };
        validate(&seq, Some((7, 3))).unwrap();
        seq.position_offset = 3;
        assert!(validate(&seq, None).is_err());
        assert!(validate(&seq, Some((8, 3))).is_err());
        assert!(validate(&seq, Some((7, 2))).is_err());
        validate(&seq, Some((7, 3))).unwrap();
        seq.recurrent_pages.swap(0, 1);
        assert!(validate(&seq, Some((7, 3))).is_err());
    }
}
