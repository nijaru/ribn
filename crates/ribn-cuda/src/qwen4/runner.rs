//! Synchronous one- or two-lane lowering for the pinned Qwen4 base decoder.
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
const CONTEXT: u32 = super::DENSE_CONTEXT as u32;
const PAGES: usize = DecoderState::DEVICE_BYTES.div_ceil(PAGE_SIZE_64K);
const BRANCHES: usize = 8192;

/// Transfer this owner to the execution thread, then bind the borrowed runner
/// there. The weight allocation must outlive every CUDA view and Lt descriptor.
pub struct ServingWeights {
    lanes: ServingLanes,
    weights: PackedWeights,
    lookup: Option<(Shard, HostTable)>,
}

/// Prepared capacity, independent of the number of rows in a particular step.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ServingLanes {
    One,
    Two,
}

impl ServingLanes {
    fn count(self) -> usize {
        match self {
            Self::One => 1,
            Self::Two => 2,
        }
    }

    #[must_use]
    pub fn scheduler_config(self) -> SchedulerConfig {
        SchedulerConfig {
            max_concurrency: self.count(),
            max_model_len: CONTEXT,
            max_tokens_per_step: CHUNK,
            preserve_prefill_chunks: true,
            ..Default::default()
        }
    }

    pub fn arena(self) -> Result<PageArena> {
        PageArena::new(
            MemoryRegionId(0),
            PAGE_SIZE_64K,
            (self.count() * PAGES) as u32,
        )
    }

    /// Requested device payload, excluding allocator, driver and library overhead.
    pub fn device_bytes(self) -> Result<usize> {
        Ok(19_561_755_136
            + Decoder::device_bytes(CHUNK)?
            + self.count() * (DecoderState::DEVICE_BYTES + Decoder::VOCAB_SIZE * 4)
            + (CHUNK + 1) * BRANCHES * 2)
    }
    pub fn pinned_bytes(self) -> Result<usize> {
        Decoder::pinned_bytes(CHUNK)
    }

    pub fn load(
        self,
        checkpoint: Checkpoint,
        device: usize,
        pinned: usize,
    ) -> Result<ServingWeights> {
        if device < self.device_bytes()? || pinned < self.pinned_bytes()? {
            return Err(RibnError::OutOfMemory(
                "insufficient Qwen4 serving allowance".into(),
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
        Ok(ServingWeights {
            lanes: self,
            weights,
            lookup: Some((shard, table)),
        })
    }
}

impl ServingWeights {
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
            self.lanes.pinned_bytes()?,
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
            active: [None, None],
            masks: None,
            row: stream.alloc_zeros(BRANCHES).map_err(upload_error)?,
            logits: (0..self.lanes.count())
                .map(|_| {
                    stream
                        .alloc_zeros(Decoder::VOCAB_SIZE)
                        .map_err(upload_error)
                })
                .collect::<Result<_>>()?,
        };
        stream.synchronize().map_err(upload_error)?;
        Ok(Box::new(runner))
    }
}

struct Runner<'a> {
    layout: StateLayout,
    decoder: Decoder<'a>,
    active: [Option<(u64, DecoderState)>; 2],
    row: CudaSlice<u16>,
    logits: Vec<CudaSlice<f32>>,
    masks: Option<Arc<GrammarMaskRegistry>>,
}

fn validate(seq: &SeqStep, live: &[Option<(u64, usize)>]) -> Result<usize> {
    let slot = match seq.recurrent_pages.first() {
        Some(PageId(0)) => 0,
        Some(PageId(p)) if *p as usize == PAGES && live.len() == 2 => 1,
        _ => return Err(RibnError::Execution("invalid Qwen4 history grant".into())),
    };
    let pos = seq.position_offset as usize;
    if !(1..=CHUNK).contains(&seq.token_ids.len())
        || pos + seq.token_ids.len() > CONTEXT as usize
        || (pos != 0 && live[slot] != Some((seq.req_id, pos)))
        || seq.adapter_id.is_some()
        || !seq.kv_page_tables.is_empty()
        || !seq.index_pages.is_empty()
        || seq.recurrent_pages.len() != PAGES
        || !seq
            .recurrent_pages
            .iter()
            .copied()
            .eq((slot * PAGES..(slot + 1) * PAGES).map(|p| PageId(p as u32)))
        || seq
            .token_ids
            .iter()
            .any(|&id| id as usize >= Decoder::VOCAB_SIZE)
    {
        return Err(RibnError::Execution(
            "invalid Qwen4 lane, continuation or page grant".into(),
        ));
    }
    Ok(slot)
}

fn validate_offer(seqs: &[SeqStep], live: &[Option<(u64, usize)>]) -> Result<[usize; 2]> {
    if seqs.is_empty()
        || seqs.len() > live.len()
        || seqs.iter().map(|s| s.token_ids.len()).sum::<usize>() > CHUNK
    {
        return Err(RibnError::Execution("invalid Qwen4 step width".into()));
    }
    let mut slots = [0; 2];
    for (i, seq) in seqs.iter().enumerate() {
        slots[i] = validate(seq, live)?;
        if i == 1 && (slots[0] == slots[1] || seqs[0].req_id == seq.req_id) {
            return Err(RibnError::Execution(
                "duplicate Qwen4 request or grant".into(),
            ));
        }
    }
    Ok(slots)
}

impl ModelRunner for Runner<'_> {
    fn validate_binding(
        &self,
        config: &SchedulerConfig,
        arena: &PageArena,
        tokenizer: &dyn ribn_core::TokenizerBridge,
    ) -> Result<()> {
        let lanes = self.logits.len();
        if config.max_concurrency != lanes
            || config.max_model_len > CONTEXT
            || config.max_tokens_per_step != CHUNK
            || !config.preserve_prefill_chunks
            || arena.page_size_bytes != PAGE_SIZE_64K
            || arena.total_pages as usize != lanes * PAGES
            || arena.free_pages() != lanes * PAGES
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
        let live = self
            .active
            .each_ref()
            .map(|entry| entry.as_ref().map(|(id, s)| (*id, s.position())));
        let slots = validate_offer(&plan.seqs, &live[..self.logits.len()])?;
        let stream = self.row.stream().clone();
        let mut take = |i: usize| -> Result<DecoderState> {
            let slot = &mut self.active[slots[i]];
            if plan.seqs[i].position_offset == 0 {
                // A retired grant can retain storage, but never its old suffix.
                *slot = None;
                self.decoder.reset(DecoderState::DEVICE_BYTES)
            } else {
                Ok(slot.take().unwrap().1)
            }
        };
        let first = take(0)?;
        let second = (plan.seqs.len() == 2).then(|| take(1)).transpose()?;
        if let [a, b] = plan.seqs.as_slice()
            && a.token_ids.len() == 1
            && b.token_ids.len() == 1
        {
            let mut branches = stream.alloc_zeros(2 * BRANCHES).map_err(upload_error)?;
            let [left, right] = self.logits.as_mut_slice() else {
                unreachable!()
            };
            let [x, y] = self.decoder.enqueue_pair(
                [first, second.unwrap()],
                [a.token_ids[0], b.token_ids[0]],
                &mut branches,
                [left, right],
            )?;
            self.active[slots[0]] = Some((a.req_id, x));
            self.active[slots[1]] = Some((b.req_id, y));
        } else {
            // Mixed steps retain the original per-prompt arithmetic and
            // serialize scratch use on the same stream. Scores stay distinct.
            for (i, prior) in std::iter::once(first).chain(second).enumerate() {
                let seq = &plan.seqs[i];
                let mut batch;
                let branches = if seq.token_ids.len() == 1 {
                    &mut self.row
                } else {
                    batch = stream
                        .alloc_zeros(seq.token_ids.len() * BRANCHES)
                        .map_err(upload_error)?;
                    &mut batch
                };
                let next =
                    self.decoder
                        .enqueue(prior, &seq.token_ids, branches, &mut self.logits[i])?;
                self.active[slots[i]] = Some((seq.req_id, next));
            }
        }
        let mut scores = [None, None];
        for (i, seq) in plan.seqs.iter().enumerate() {
            if seq.emit_token {
                scores[i] = Some(stream.clone_dtoh(&self.logits[i]).map_err(upload_error)?);
            }
        }
        stream.synchronize().map_err(upload_error)?;
        let mut output = StepOutput {
            step_id: plan.step_id,
            fence_id: FenceId(plan.step_id),
            sampled_tokens: vec![],
            top_logprobs: None,
        };
        for (seq, row) in plan.seqs.iter().zip(scores) {
            let Some(scores) = row else { continue };
            if !scores.iter().all(|v| v.is_finite()) {
                return Err(RibnError::Execution("nonfinite Qwen4 logits".into()));
            }
            let (token, report) = seq.sample_host(&scores, None, self.masks.as_deref())?;
            output.sampled_tokens.push((seq.req_id, vec![token]));
            if let Some(report) = report {
                output
                    .top_logprobs
                    .get_or_insert_default()
                    .push((seq.req_id, report));
            }
        }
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
        let live = [Some((7, 3)), Some((8, 9))];
        validate(&seq, &live).unwrap();
        seq.position_offset = 3;
        assert!(validate(&seq, &[None]).is_err());
        assert!(validate(&seq, &[Some((8, 3))]).is_err());
        assert!(validate(&seq, &[Some((7, 2))]).is_err());
        let mut peer = seq.clone();
        peer.req_id = 8;
        peer.position_offset = 9;
        peer.recurrent_pages = (PAGES..2 * PAGES).map(|p| PageId(p as u32)).collect();
        assert_eq!(
            validate_offer(&[peer.clone(), seq.clone()], &live).unwrap(),
            [1, 0]
        );
        assert!(validate(&peer, &live[..1]).is_err());
        peer.position_offset = 0;
        peer.req_id = 7;
        assert!(validate_offer(&[seq.clone(), peer.clone()], &live).is_err());
        peer.req_id = 9;
        peer.token_ids = vec![1; CHUNK];
        assert!(validate_offer(&[seq.clone(), peer.clone()], &live).is_err());
        peer.token_ids.pop();
        assert!(validate_offer(&[seq.clone(), peer.clone()], &live).is_ok());
        peer.recurrent_pages.clone_from(&seq.recurrent_pages);
        assert!(validate_offer(&[seq.clone(), peer], &live).is_err());
        seq.recurrent_pages.swap(0, 1);
        assert!(validate(&seq, &live).is_err());
    }
}
