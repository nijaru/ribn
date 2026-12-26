//! One non-shareable KV lane, leased as a whole by the scheduler.
use super::{CONTEXT, Decoder, Placement, VOCAB, WINDOW};
use ribn_core::{
    FenceId, MemoryRegionId, ModelRunner, PAGE_SIZE_64K, PageArena, PageId, Result, RibnError,
    SchedulerConfig, SeqStep, StateLayout, StateSlotSpec, StepOutput, StepPlan, TokenizerBridge,
};
use ribn_models::arch::glimmer::Checkpoint;

// All 52 layers retain K and V for two 128-wide heads. Full-attention
// layers allocate two extra positions for the decoder's window-crossing gate.
const KV_BYTES: usize = (39 * WINDOW + 13 * CONTEXT) * 512 * size_of::<f32>();
const PAGES: usize = KV_BYTES.div_ceil(PAGE_SIZE_64K);

pub struct Runner {
    decoder: Decoder,
    layout: StateLayout,
    owner: Option<u64>,
}

impl Runner {
    pub fn new(source: Checkpoint) -> Result<Self> {
        let layout = StateLayout::new(
            vec![StateSlotSpec::Recurrent {
                bytes_per_request: KV_BYTES,
                supports_rollback: false,
            }],
            WINDOW as u32,
        )?;
        Ok(Self {
            decoder: Decoder::new(source, Placement::Streamed)?,
            layout,
            owner: None,
        })
    }

    #[must_use]
    pub fn scheduler_config() -> SchedulerConfig {
        SchedulerConfig {
            max_concurrency: 1,
            max_model_len: WINDOW as u32,
            max_tokens_per_step: WINDOW,
            ..Default::default()
        }
    }

    pub fn arena() -> Result<PageArena> {
        PageArena::new(MemoryRegionId(0), PAGE_SIZE_64K, PAGES as u32)
    }
}

fn validate(seq: &SeqStep, owner: Option<u64>, position: Option<usize>) -> Result<()> {
    let base = seq.position_offset as usize;
    if seq.token_ids.is_empty()
        || seq.token_ids.len() > WINDOW.saturating_sub(base)
        || seq.token_ids.iter().any(|&id| id as usize >= VOCAB)
        || (base != 0 && (owner != Some(seq.req_id) || position != Some(base)))
        || seq.checkpoint.is_some()
        || seq.adapter_id.is_some()
        || seq.grammar_mask.is_some()
        || !seq.index_pages.is_empty()
        || !seq.kv_page_tables.is_empty()
        || !seq
            .recurrent_pages
            .iter()
            .copied()
            .eq((0..PAGES as u32).map(PageId))
    {
        return Err(RibnError::Execution(
            "invalid Glimmer continuation or KV grant".into(),
        ));
    }
    Ok(())
}

impl ModelRunner for Runner {
    fn validate_binding(
        &self,
        config: &SchedulerConfig,
        arena: &PageArena,
        tokenizer: &dyn TokenizerBridge,
    ) -> Result<()> {
        if config.max_concurrency != 1
            || config.max_model_len > WINDOW as u32
            || config.max_tokens_per_step > WINDOW
            || arena.page_size_bytes != PAGE_SIZE_64K
            || arena.total_pages as usize != PAGES
            || arena.free_pages() != PAGES
            || tokenizer.vocab_size() != VOCAB
            || tokenizer.eos_token_ids() != [200_001, 200_008]
        {
            return Err(RibnError::InvalidConfig(
                "incompatible Glimmer scheduler, arena or vocabulary".into(),
            ));
        }
        Ok(())
    }
    fn state_layout(&self) -> &StateLayout {
        &self.layout
    }
    fn execute_step(&mut self, plan: &StepPlan) -> Result<StepOutput> {
        let [seq] = plan.seqs.as_slice() else {
            return Err(RibnError::Execution("Glimmer requires one sequence".into()));
        };
        validate(seq, self.owner, self.decoder.position)?;
        if seq.position_offset == 0 {
            self.decoder.reset()?;
        }
        let logits = self.decoder.append(&seq.token_ids)?;
        self.owner = Some(seq.req_id);
        let mut output = StepOutput {
            step_id: plan.step_id,
            fence_id: FenceId(plan.step_id),
            sampled_tokens: vec![],
            top_logprobs: None,
        };
        if seq.emit_token {
            let (id, report) = seq.sample_host(&logits, None, None)?;
            output.sampled_tokens.push((seq.req_id, vec![id]));
            output.top_logprobs = report.map(|r| vec![(seq.req_id, r)]);
        }
        Ok(output)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn require_complete_grant_and_matching_continuation() {
        let mut seq = SeqStep {
            req_id: 42,
            token_ids: vec![1],
            position_offset: 5,
            recurrent_pages: (0..PAGES as u32).map(PageId).collect(),
            kv_page_tables: vec![],
            index_pages: vec![],
            adapter_id: None,
            checkpoint: None,
            grammar_mask: None,
            sampling: ribn_core::SamplingParams::default(),
            emit_token: true,
        };
        validate(&seq, Some(42), Some(5)).unwrap();
        assert!(validate(&seq, Some(41), Some(5)).is_err());
        assert!(validate(&seq, Some(42), Some(4)).is_err());
        seq.position_offset = 0;
        validate(&seq, Some(41), Some(5)).unwrap();
        seq.recurrent_pages.swap(0, 1);
        assert!(validate(&seq, None, Some(0)).is_err());
        seq.recurrent_pages.clear();
        assert!(validate(&seq, None, Some(0)).is_err());
    }
}
