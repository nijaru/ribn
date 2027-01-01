//! Synchronous one- or two-lane lowering for the pinned Qwen4 base decoder.
//! Scheduler pages reserve one whole non-cacheable continuation, including KV.
use super::{Decoder, DecoderState, PackedWeights, block::Snapshot, upload_error};
use cudarc::driver::{
    CudaContext, CudaFunction, CudaGraph, CudaSlice, LaunchConfig, PushKernelArg,
};
use ribn_core::runner::{CheckpointOp, CheckpointView};
use ribn_core::{
    FenceId, GrammarMaskRegistry, HostTable, MemoryRegionId, ModelRunner, PAGE_SIZE_64K, PageArena,
    PageId, Result, RibnError, SchedulerConfig, SeqStep, StateLayout, StateSlotSpec, StepOutput,
    StepPlan,
};
use ribn_models::arch::qwen4::shard::{Checkpoint, Shard};
use std::sync::Arc;

const CHUNK: usize = 256;
const BRANCHES: usize = 8192;

// A mixed step runs serially on the same prefill scratch. Reserve one
// input per peer without enlarging any individual projection.
fn step_budget(lanes: usize) -> usize {
    CHUNK + lanes - 1
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum History {
    Dense,
    Indexed,
}

impl History {
    fn context(self) -> u32 {
        match self {
            Self::Dense => super::DENSE_CONTEXT as u32,
            Self::Indexed => DecoderState::INDEXED_CONTEXT as u32,
        }
    }

    fn bytes(self) -> usize {
        match self {
            Self::Dense => DecoderState::DEVICE_BYTES,
            Self::Indexed => DecoderState::SPARSE_DEVICE_BYTES,
        }
    }

    fn pages(self) -> usize {
        self.bytes().div_ceil(PAGE_SIZE_64K)
    }

    fn workspace(self) -> Result<usize> {
        match self {
            Self::Dense => Decoder::device_bytes(CHUNK),
            Self::Indexed => Decoder::sparse_device_bytes(CHUNK),
        }
    }
}

/// Transfer this owner to the execution thread, then bind the borrowed runner
/// there. The weight allocation must outlive every CUDA view and Lt descriptor.
pub struct ServingWeights {
    plan: ServingPlan,
    weights: PackedWeights,
    lookup: Option<(Shard, HostTable)>,
}

/// Prepared capacity, independent of the number of rows in a particular step.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ServingLanes {
    One,
    Two,
}

/// The history layout is fixed before admission, never inferred from a live batch.
#[derive(Clone, Copy, Debug)]
pub struct ServingPlan {
    checkpoint: Option<usize>,
    lanes: ServingLanes,
    history: History,
}

impl ServingLanes {
    #[must_use]
    pub fn dense(self) -> ServingPlan {
        ServingPlan {
            lanes: self,
            checkpoint: None,
            history: History::Dense,
        }
    }
    #[must_use]
    pub fn indexed(self) -> ServingPlan {
        ServingPlan {
            lanes: self,
            checkpoint: None,
            history: History::Indexed,
        }
    }
}

impl ServingPlan {
    /// Reserve a complete prefix image in addition to the live history.
    pub fn with_checkpoint(mut self, width: usize) -> Result<Self> {
        if self.lanes != ServingLanes::One
            || self.history != History::Dense
            || !matches!(width, 768 | 1024)
        {
            return Err(RibnError::InvalidConfig(
                "prefix checkpoint requires one dense lane and 768 or 1024 tokens".into(),
            ));
        }
        self.checkpoint = Some(width);
        Ok(self)
    }

    fn count(self) -> usize {
        match self.lanes {
            ServingLanes::One => 1,
            ServingLanes::Two => 2,
        }
    }

    #[must_use]
    pub fn scheduler_config(self) -> SchedulerConfig {
        SchedulerConfig {
            max_concurrency: self.count(),
            max_model_len: self.history.context(),
            max_tokens_per_step: step_budget(self.count()),
            fixed_prefill_chunk: std::num::NonZeroUsize::new(CHUNK),
            ..Default::default()
        }
    }

    pub fn arena(self) -> Result<PageArena> {
        PageArena::new(
            MemoryRegionId(0),
            PAGE_SIZE_64K,
            (self.count() * self.history.pages()) as u32,
        )
    }

    /// Requested device payload, excluding allocator, driver and library overhead.
    pub fn device_bytes(self) -> Result<usize> {
        Ok(PackedWeights::RESIDENT_BYTES
            + self.history.workspace()?
            + self.checkpoint.map_or(0, Snapshot::bytes)
            + self.count() * (self.history.bytes() + Decoder::VOCAB_SIZE * 4 + 4)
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
        if self.history == History::Dense {
            // SAFETY: this private cudarc context wrapper creates only this
            // stream for both lanes. No allocation escapes ServingWeights or its
            // runner. Copies, kernels and frees are ordered on that stream;
            // the worker synchronizes before handing results to the host.
            // Cross-stream dependency events would invalidate capture.
            unsafe { context.disable_event_tracking() };
        }
        let weights = PackedWeights::load(&stream, &mut shard, PackedWeights::LOAD_BYTES)?;
        Ok(ServingWeights {
            plan: self,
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
        let history = self.plan.history;
        let prepare = match history {
            History::Dense => Decoder::new,
            History::Indexed => Decoder::new_sparse,
        };
        let decoder = prepare(
            &self.weights,
            shard,
            table,
            CHUNK,
            history.workspace()?,
            self.plan.pinned_bytes()?,
        )?;
        let layout = StateLayout::new(
            vec![StateSlotSpec::Recurrent {
                bytes_per_request: history.bytes(),
                supports_rollback: false,
            }],
            history.context(),
        )?;
        let runner = Runner {
            replay: None,
            snapshot: self
                .plan
                .checkpoint
                .map(|n| Snapshot::new(stream, n))
                .transpose()?,
            history,
            layout,
            greedy: decoder.greedy_kernel()?,
            tokens: stream
                .alloc_zeros(self.plan.count())
                .map_err(upload_error)?,
            decoder,
            active: [None, None],
            masks: None,
            row: stream.alloc_zeros(BRANCHES).map_err(upload_error)?,
            logits: (0..self.plan.count())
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

enum Readback {
    Skip,
    Greedy(u32),
    Scores(Vec<f32>),
}

fn read_greedy(
    kernel: &CudaFunction,
    logits: &CudaSlice<f32>,
    tokens: &mut CudaSlice<u32>,
    lane: usize,
    id: &mut u32,
) -> Result<()> {
    let stream = logits.stream();
    let mut token = tokens.slice_mut(lane..=lane);
    // SAFETY: one block scans exactly this row on the decoder stream
    // and writes one ID or the row length as a nonfinite sentinel.
    let n = u32::try_from(logits.len()).expect("vocabulary fits u32");
    unsafe {
        stream
            .launch_builder(kernel)
            .arg(logits)
            .arg(&n)
            .arg(&mut token)
            .launch(LaunchConfig {
                grid_dim: (1, 1, 1),
                block_dim: (1024, 1, 1),
                shared_mem_bytes: 0,
            })
            .map_err(upload_error)?;
    }
    stream
        .memcpy_dtoh(&token, std::slice::from_mut(id))
        .map_err(upload_error)
}

struct Runner<'a> {
    // Drop the executable before any allocation whose address it retains.
    replay: Option<(usize, CudaGraph)>,
    snapshot: Option<Snapshot>,
    history: History,
    layout: StateLayout,
    decoder: Decoder<'a>,
    greedy: CudaFunction,
    tokens: CudaSlice<u32>,
    active: [Option<(u64, DecoderState)>; 2],
    row: CudaSlice<u16>,
    logits: Vec<CudaSlice<f32>>,
    masks: Option<Arc<GrammarMaskRegistry>>,
}

impl History {
    fn validate(self, seq: &SeqStep, live: &[Option<(u64, usize)>]) -> Result<usize> {
        let slot = match seq.recurrent_pages.first() {
            Some(PageId(0)) => 0,
            Some(PageId(p)) if *p as usize == self.pages() && live.len() == 2 => 1,
            _ => return Err(RibnError::Execution("invalid Qwen4 history grant".into())),
        };
        let pos = seq.position_offset as usize;
        if !(1..=CHUNK).contains(&seq.token_ids.len())
            || pos + seq.token_ids.len() > self.context() as usize
            || (pos != 0
                && !matches!(seq.checkpoint, Some(CheckpointOp::Restore(_)))
                && live[slot] != Some((seq.req_id, pos)))
            || seq.adapter_id.is_some()
            || !seq.kv_page_tables.is_empty()
            || !seq.index_pages.is_empty()
            || seq.recurrent_pages.len() != self.pages()
            || !seq
                .recurrent_pages
                .iter()
                .copied()
                .eq((slot * self.pages()..(slot + 1) * self.pages()).map(|p| PageId(p as u32)))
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

    fn validate_offer(self, seqs: &[SeqStep], live: &[Option<(u64, usize)>]) -> Result<[usize; 2]> {
        if seqs.is_empty()
            || seqs.len() > live.len()
            || seqs.iter().map(|s| s.token_ids.len()).sum::<usize>() > step_budget(live.len())
        {
            return Err(RibnError::Execution("invalid Qwen4 step width".into()));
        }
        let mut slots = [0; 2];
        for (i, seq) in seqs.iter().enumerate() {
            slots[i] = self.validate(seq, live)?;
            if i == 1 && (slots[0] == slots[1] || seqs[0].req_id == seq.req_id) {
                return Err(RibnError::Execution(
                    "duplicate Qwen4 request or grant".into(),
                ));
            }
        }
        Ok(slots)
    }
}

impl Runner<'_> {
    fn enqueue_step(&mut self, plan: &StepPlan) -> Result<()> {
        let live = self
            .active
            .each_ref()
            .map(|entry| entry.as_ref().map(|(id, s)| (*id, s.position())));
        let slots = self
            .history
            .validate_offer(&plan.seqs, &live[..self.logits.len()])?;
        for seq in &plan.seqs {
            if let Some(op) = &seq.checkpoint {
                let width = self
                    .snapshot
                    .as_ref()
                    .ok_or_else(|| RibnError::Execution("unexpected checkpoint".into()))?
                    .view()
                    .width;
                let pos = seq.position_offset as usize;
                let valid = match op {
                    CheckpointOp::Restore(_) => pos == width,
                    CheckpointOp::Save(_) => !seq.emit_token && pos + seq.token_ids.len() == width,
                };
                if !valid {
                    return Err(RibnError::Execution("invalid checkpoint step".into()));
                }
            }
        }
        let stream = self.row.stream().clone();
        // Step row zero can refer to either physical history. Only the
        // same slot on consecutive solo steps can reuse captured addresses.
        let solo = matches!(plan.seqs.as_slice(), [seq]
            if self.history == History::Dense && seq.emit_token && seq.token_ids.len() == 1);
        if !solo
            || self
                .replay
                .as_ref()
                .is_some_and(|(slot, _)| *slot != slots[0])
        {
            self.replay = None;
        }
        let mut take = |i: usize| -> Result<DecoderState> {
            let slot = &mut self.active[slots[i]];
            if let Some(CheckpointOp::Restore(key)) = &plan.seqs[i].checkpoint {
                self.replay = None;
                *slot = None;
                let mut state = self.decoder.reset(self.history.bytes())?;
                self.snapshot.as_mut().unwrap().restore(&mut state, key)?;
                Ok(state)
            } else if plan.seqs[i].position_offset == 0 {
                // A retired grant can retain storage, but never its old suffix.
                self.replay = None;
                *slot = None;
                self.decoder.reset(self.history.bytes())
            } else {
                Ok(slot.take().unwrap().1)
            }
        };
        let first = take(0)?;
        let second = (plan.seqs.len() == 2).then(|| take(1)).transpose()?;
        if solo {
            let seq = &plan.seqs[0];
            let mut graph = self.replay.take().map(|(_, graph)| graph);
            // SAFETY: validation bound this continuation to the retained
            // slot, or reset retired its graph. Solo work always uses the
            // permanent row and first logits buffer on the private stream.
            let next = unsafe {
                self.decoder.enqueue_replay(
                    first,
                    seq.token_ids[0],
                    &mut self.row,
                    &mut self.logits[0],
                    &mut graph,
                )?
            };
            self.replay = graph.map(|graph| (slots[0], graph));
            self.active[slots[0]] = Some((seq.req_id, next));
        } else if let [a, b] = plan.seqs.as_slice()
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
                let mut next = self.enqueue_single(prior, seq, i)?;
                if let Some(CheckpointOp::Save(key)) = &seq.checkpoint {
                    self.snapshot.as_mut().unwrap().save(&mut next, key)?;
                }
                self.active[slots[i]] = Some((seq.req_id, next));
            }
        }
        Ok(())
    }

    fn enqueue_single(
        &mut self,
        prior: DecoderState,
        seq: &SeqStep,
        i: usize,
    ) -> Result<DecoderState> {
        let mut batch;
        let branches = if seq.token_ids.len() == 1 {
            &mut self.row
        } else {
            batch = self
                .row
                .stream()
                .alloc_zeros(seq.token_ids.len() * BRANCHES)
                .map_err(upload_error)?;
            &mut batch
        };
        if seq.emit_token {
            self.decoder
                .enqueue(prior, &seq.token_ids, branches, &mut self.logits[i])
        } else {
            self.decoder.enqueue_prefix(prior, &seq.token_ids, branches)
        }
    }
}

impl ModelRunner for Runner<'_> {
    fn checkpoint(&self) -> Option<CheckpointView<'_>> {
        self.snapshot.as_ref().map(Snapshot::view)
    }
    fn validate_binding(
        &self,
        config: &SchedulerConfig,
        arena: &PageArena,
        tokenizer: &dyn ribn_core::TokenizerBridge,
    ) -> Result<()> {
        let lanes = self.logits.len();
        if config.max_concurrency != lanes
            || config.max_model_len > self.history.context()
            || config.max_tokens_per_step != step_budget(lanes)
            || config.fixed_prefill_chunk != std::num::NonZeroUsize::new(CHUNK)
            || arena.page_size_bytes != PAGE_SIZE_64K
            || arena.total_pages as usize != lanes * self.history.pages()
            || arena.free_pages() != lanes * self.history.pages()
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

    fn retire_request(&mut self, req_id: u64) {
        for (slot, state) in self.active.iter_mut().enumerate() {
            if state.as_ref().is_some_and(|(id, _)| *id == req_id) {
                // A replay executable retains addresses in this history.
                if self
                    .replay
                    .as_ref()
                    .is_some_and(|(bound, _)| *bound == slot)
                {
                    self.replay = None;
                }
                *state = None;
            }
        }
    }

    fn execute_step(&mut self, plan: &StepPlan) -> Result<StepOutput> {
        self.enqueue_step(plan)?;
        let stream = self.row.stream().clone();
        // Sampling is outside replay: a lane can change sampling policy
        // without changing graph topology or the lifetime of its logits.
        let mut rows = [Readback::Skip, Readback::Skip];
        for (i, seq) in plan.seqs.iter().enumerate() {
            if !seq.emit_token {
                continue;
            }
            if seq.grammar_mask.is_some() || seq.sampling.needs_host_sampling() {
                rows[i] =
                    Readback::Scores(stream.clone_dtoh(&self.logits[i]).map_err(upload_error)?);
            } else {
                rows[i] = Readback::Greedy(u32::MAX);
                let Readback::Greedy(id) = &mut rows[i] else {
                    unreachable!()
                };
                read_greedy(&self.greedy, &self.logits[i], &mut self.tokens, i, id)?;
            }
        }
        stream.synchronize().map_err(upload_error)?;
        let mut output = StepOutput {
            step_id: plan.step_id,
            fence_id: FenceId(plan.step_id),
            sampled_tokens: vec![],
            top_logprobs: None,
        };
        for (seq, row) in plan.seqs.iter().zip(rows) {
            let (token, report) = match row {
                Readback::Skip => continue,
                Readback::Greedy(id) if (id as usize) < Decoder::VOCAB_SIZE => (id, None),
                Readback::Scores(scores) if scores.iter().all(|v| v.is_finite()) => {
                    seq.sample_host(&scores, None, self.masks.as_deref())?
                }
                _ => return Err(RibnError::Execution("nonfinite Qwen4 logits".into())),
            };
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
    #[ignore = "requires an idle CUDA device"]
    fn greedy_readback() {
        let ctx = CudaContext::new(0).unwrap();
        let stream = ctx.new_stream().unwrap();
        let kernel = ctx
            .load_module(crate::kernels().unwrap())
            .unwrap()
            .load_function("q4_greedy")
            .unwrap();
        let mut tokens = stream.alloc_zeros::<u32>(2).unwrap();
        let mut check = |scores: &[f32], expected| {
            let logits = stream.clone_htod(scores).unwrap();
            let mut id = u32::MAX;
            read_greedy(&kernel, &logits, &mut tokens, 1, &mut id).unwrap();
            stream.synchronize().unwrap();
            assert_eq!(id, expected);
        };
        let mut scores = vec![f32::MIN; Decoder::VOCAB_SIZE];
        let last = scores.len() - 1;
        check(&scores, 0);
        scores[last] = 0.;
        check(&scores, last as u32);
        scores[1023] = -0.;
        scores[1024] = 0.;
        check(&scores, 1023);
        for bad in [f32::NAN, f32::NEG_INFINITY, f32::INFINITY] {
            scores[last - 1] = bad;
            check(&scores, scores.len() as u32);
        }
    }

    #[test]
    fn checkpoint_is_charged_outside_the_live_grant() {
        let plan = ServingLanes::One.dense();
        for (width, bytes) in [(768, 74_022_912), (1024, 76_644_352)] {
            let cached = plan.with_checkpoint(width).unwrap();
            assert_eq!(
                cached.device_bytes().unwrap(),
                plan.device_bytes().unwrap() + bytes
            );
            assert_eq!(
                cached.arena().unwrap().total_pages,
                plan.arena().unwrap().total_pages
            );
        }
        assert!(ServingLanes::Two.dense().with_checkpoint(768).is_err());
        assert!(ServingLanes::One.indexed().with_checkpoint(1024).is_err());
    }

    #[test]
    fn indexed_plan_charges_workspace_once_and_history_per_lane() {
        for lanes in [ServingLanes::One, ServingLanes::Two] {
            let dense = lanes.dense();
            let indexed = lanes.indexed();
            assert_eq!(dense.scheduler_config().max_model_len, 2048);
            assert_eq!(indexed.scheduler_config().max_model_len, 2112);
            assert_eq!(
                indexed.arena().unwrap().free_pages(),
                1350 * indexed.count()
            );
            assert_eq!(dense.arena().unwrap().free_pages(), 1330 * dense.count());
            assert_eq!(
                indexed.device_bytes().unwrap() - dense.device_bytes().unwrap(),
                47_866_880 + indexed.count() * 1_336_320
            );
            assert_eq!(
                dense.pinned_bytes().unwrap(),
                indexed.pinned_bytes().unwrap()
            );
        }
    }

    #[test]
    fn lane_requires_exact_grant_and_history() {
        for history in [History::Dense, History::Indexed] {
            let pages = history.pages();
            let mut seq = SeqStep {
                checkpoint: None,
                req_id: 7,
                position_offset: 0,
                token_ids: vec![1],
                adapter_id: None,
                grammar_mask: None,
                emit_token: true,
                sampling: ribn_core::SamplingParams::default(),
                kv_page_tables: Arc::default(),
                index_pages: vec![],
                recurrent_pages: (0..pages as u32).map(PageId).collect(),
            };
            let live = [Some((7, 3)), Some((8, 9))];
            history.validate(&seq, &live).unwrap();
            seq.position_offset = 3;
            assert!(history.validate(&seq, &[None]).is_err());
            assert!(history.validate(&seq, &[Some((8, 3))]).is_err());
            assert!(history.validate(&seq, &[Some((7, 2))]).is_err());
            let mut peer = seq.clone();
            peer.req_id = 8;
            peer.position_offset = 9;
            peer.recurrent_pages = (pages..2 * pages).map(|p| PageId(p as u32)).collect();
            assert_eq!(
                history
                    .validate_offer(&[peer.clone(), seq.clone()], &live)
                    .unwrap(),
                [1, 0]
            );
            assert!(history.validate(&peer, &live[..1]).is_err());
            peer.position_offset = 0;
            peer.req_id = 7;
            assert!(
                history
                    .validate_offer(&[seq.clone(), peer.clone()], &live)
                    .is_err()
            );
            peer.req_id = 9;
            peer.token_ids = vec![1; CHUNK];
            seq.token_ids.push(1);
            assert!(
                history
                    .validate_offer(&[seq.clone(), peer.clone()], &live)
                    .is_err()
            );
            seq.token_ids.pop();
            assert!(
                history
                    .validate_offer(&[seq.clone(), peer.clone()], &live)
                    .is_ok()
            );
            peer.recurrent_pages.clone_from(&seq.recurrent_pages);
            assert!(history.validate_offer(&[seq.clone(), peer], &live).is_err());
            seq.recurrent_pages.swap(0, 1);
            assert!(history.validate(&seq, &live).is_err());
        }
    }
}
