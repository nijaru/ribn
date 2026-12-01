use std::collections::HashMap;
use std::sync::Arc;
use std::time::Instant;

use crate::NvidiaDispatcher;
use crate::dispatch_diagnostics::{DecodeFallback, DispatchObserver, DispatchRoute, DispatchWork};
use cudarc::driver::{CudaContext, CudaEvent, CudaStream, PinnedHostSlice};
use engine_core::{
    BackendError, BackendSubmissionId, ExecutionBatch, ExecutionPhase, ExecutionSegment,
    InferenceStateSet, StateRelease, WeightBinding,
};

use crate::decode::{CudaQwen35BatchDecode, CudaQwen35Decode};
use crate::quantized::{MAX_BATCH_MEMBERS, WIDE_PREFILL_MEMBERS};
use crate::state::{CudaHybridState, CudaStateKey, CudaStateRegistry};

mod packed_prefill;
use packed_prefill::PackedPrefill;

/// Which dispatcher-owned pinned output slot backs one scheduler row.
struct PinnedSlotLease {
    index: usize,
}

/// Retained resources for one asynchronously in-flight scheduler batch.
struct PendingSubmission {
    /// Accepted submissions record this after their kernels and pinned copies.
    /// A partial enqueue is quarantined without an event.
    completion: Option<CudaEvent>,
    work: DispatchWork,
    /// One leased output slot per row, in scheduler order. Rows that did not
    /// request sampling hold `None`, keeping row order aligned with batch
    /// order.
    outputs: Vec<Option<PinnedSlotLease>>,
    /// Logical state keys whose physical registry entries this submission's
    /// queued work still accesses. Retained until completion so an early
    /// `release_inference_state` cannot free device state under live work.
    state_keys: Vec<CudaStateKey>,
}

impl PendingSubmission {
    fn recycle_outputs(self, free_outputs: &mut Vec<usize>) {
        free_outputs.extend(self.outputs.into_iter().flatten().map(|lease| lease.index));
    }
}

/// Row results collected while queueing one scheduler batch.
struct QueuedRows {
    outputs: Vec<Option<PinnedSlotLease>>,
    state_keys: Vec<CudaStateKey>,
}

impl QueuedRows {
    fn new(row_count: usize) -> Self {
        Self {
            outputs: (0..row_count).map(|_| None).collect(),
            state_keys: Vec::with_capacity(row_count),
        }
    }

    /// Restore scheduler positions after independently owned rows run together.
    fn scatter_group(&mut self, indices: &[usize], group: Self) {
        debug_assert_eq!(indices.len(), group.outputs.len());
        for (&index, output) in indices.iter().zip(group.outputs) {
            self.outputs[index] = output;
        }
        self.state_keys.extend(group.state_keys);
    }
}

/// One-stream asynchronous Qwen3.8 CUDA serving dispatcher.
///
/// Compatible decode rows execute together through prepared batch lanes;
/// other rows use the single-row executor on the same stream. Rows that request
/// sampling copy their greedy selection into dispatcher-owned pinned host
/// slots, one completion event is recorded per submission, and outcomes are
/// published later through [`NvidiaDispatcher::poll_batch`] once the event
/// completes.
///
/// Scratch reuse stays safe because all launches are stream-ordered: a later
/// row or submission cannot observe an earlier row's scratch or state until
/// the stream has finished that work.
///
/// Error contract, matching the `NvidiaDispatcher` seam:
/// - partial enqueue faults the dispatcher and drains before recycling leases;
///   a failed drain retains the leases and blocks physical release until a
///   later successful barrier;
/// - `poll_batch` returns `Ok(None)` while the completion event is pending.
///   A device fault poisons the dispatcher. Pending records are retired after
///   a successful drain or quarantined if the drain fails.
///   Quarantined state cannot be reported as successfully released.
pub struct CudaQwen35ServingDispatcher {
    resources: Option<ServingResources>,
    stream: Arc<CudaStream>,
    free_outputs: Vec<usize>,
    submissions: crate::submissions::Submissions<PendingSubmission>,
    /// State keys released while still referenced by pending submissions.
    /// Their physical entries stay alive until the referencing submission
    /// completes, then they are released for real.
    deferred_releases: Vec<CudaStateKey>,
    exact_prefill_tail: bool,
    /// Unqualified subgroup selection is opt-in; defaults retain whole-batch selection.
    grouped_decode: bool,
    diagnostics: Option<DispatchObserver>,
    last_settled_work: DispatchWork,
}

/// Allocations the stream can still access after an unproven shutdown drain.
struct ServingResources {
    executor: CudaQwen35Decode,
    states: CudaStateRegistry,
    /// Reusable pinned one-`u32` output slots.
    pinned_outputs: Vec<PinnedHostSlice<u32>>,
    /// Supported execution lanes are prepared before accepting submissions.
    /// Compiled kernels and validated model bindings are shared by all lanes.
    batched: HashMap<usize, CudaQwen35BatchDecode>,
    /// Optional same-sequence prefill lane: prompt tokens of one request run
    /// through one batched forward, which amortizes weight reads across
    /// positions the way the decode lanes amortize them across requests.
    ///
    /// This is deliberately independent of the decode lanes and of
    /// `max_pending_rows`: prefill concurrency is not request concurrency, and
    /// one long prompt benefits even when only one request is live. Exact
    /// tails can reuse the shorter decode lanes on this same stream.
    prefill_lane: Option<CudaQwen35BatchDecode>,
    /// Dedicated width-8 remainder of the experimental width-16 lane.
    prefill_remainder: Option<CudaQwen35BatchDecode>,
    packed_prefill: Option<PackedPrefill>,
}

/// How many leading tokens of one prefill segment can run through a
/// same-sequence lane of `members` tokens, and whether the final sampling
/// token rides in the last chunk.
///
/// Only whole chunks qualify: the lane executes exactly `members` tokens and
/// leaves the remainder to the serial path. A sampling segment normally keeps
/// its final token out of a chunk, because the output path reads logits from
/// the row that token produces. When the lane can sample that row directly
/// (`sample_final`) and the prompt is an exact whole number of chunks, the
/// final token joins the last chunk instead: state advances once and only the
/// output head remains.
fn chunked_prefix_len(
    token_count: usize,
    members: usize,
    requests_sampling: bool,
    sample_final: bool,
) -> (usize, bool) {
    if members == 0 {
        return (0, false);
    }
    let whole = token_count / members * members;
    if requests_sampling && sample_final && token_count > 0 && whole == token_count {
        return (whole, true);
    }
    let chunkable = if requests_sampling {
        token_count.saturating_sub(1)
    } else {
        token_count
    };
    (chunkable / members * members, false)
}

/// The full lane and, when enabled, prepared shorter lanes on the same stream.
struct PrefillLanes<'a> {
    full: Option<&'a mut CudaQwen35BatchDecode>,
    remainder: Option<&'a mut CudaQwen35BatchDecode>,
    exact_tails: Option<&'a mut HashMap<usize, CudaQwen35BatchDecode>>,
}

impl PrefillLanes<'_> {
    fn run(
        &mut self,
        executor: &mut CudaQwen35Decode,
        physical: &mut CudaHybridState,
        segment: &ExecutionSegment,
        tokens: &[u32],
        output: &mut RowOutput<'_>,
    ) -> Result<(usize, usize, Option<u32>), BackendError> {
        let Some(full) = self.full.as_deref_mut() else {
            return Ok((0, 0, None));
        };
        let width = full.members();
        let can_sample = full.can_sample_final_chunk();
        let must_leave_final = segment.requests_sampling() && !can_sample;
        let (mut consumed, mut sample) =
            chunked_prefix_len(tokens.len(), width, segment.requests_sampling(), can_sample);
        let available = (tokens.len() - consumed).saturating_sub(usize::from(must_leave_final));
        let tail = if width == WIDE_PREFILL_MEMBERS && available >= MAX_BATCH_MEMBERS {
            Some(
                self.remainder
                    .as_deref_mut()
                    .expect("wide prefill owns an eight-row remainder"),
            )
        } else if can_sample && (2..width).contains(&available) {
            self.exact_tails
                .as_deref_mut()
                .and_then(|lanes| lanes.get_mut(&available))
        } else {
            None
        };

        let mut chunks = 0;
        for (index, rows) in tokens[..consumed].chunks_exact(width).enumerate() {
            run_one_prefill_chunk(full, physical, segment, index * width, rows)?;
            chunks += 1;
        }
        let last_lane = if let Some(tail) = tail {
            let end = consumed + tail.members();
            run_one_prefill_chunk(tail, physical, segment, consumed, &tokens[consumed..end])?;
            consumed = end;
            sample = can_sample && consumed == tokens.len() && segment.requests_sampling();
            chunks += 1;
            tail
        } else {
            full
        };

        let sampled = if sample {
            run_chunk_sample(executor, last_lane, last_lane.members() - 1, output)?
        } else {
            None
        };
        Ok((consumed, chunks, sampled))
    }
}

/// Advance the physical cursor only after the complete chunk has been enqueued.
fn run_one_prefill_chunk(
    lane: &mut CudaQwen35BatchDecode,
    physical: &mut CudaHybridState,
    segment: &ExecutionSegment,
    offset: usize,
    rows: &[u32],
) -> Result<(), BackendError> {
    let position_at = |offset| {
        u32::try_from(offset)
            .ok()
            .and_then(|offset| segment.state_position().checked_add(offset))
            .ok_or_else(|| BackendError::ExecutionFailed("prefill position overflowed".to_owned()))
    };
    let position = position_at(offset)?;
    let next = position_at(offset + rows.len())?;
    lane.prefill_chunk(physical, rows, position)
        .map_err(|error| BackendError::ExecutionFailed(error.to_string()))?;
    physical
        .advance_to(next)
        .map_err(|error| BackendError::ExecutionFailed(error.to_string()))
}

/// Where one scheduler row's sampled output goes.
enum RowOutput<'a> {
    /// Blocking greedy readback, used by the eager dispatch path.
    Readback,
    /// Stream-ordered greedy copy into dispatcher-owned pinned memory.
    Pinned(&'a mut PinnedHostSlice<u32>),
    /// The row did not request sampling, so only its state advances.
    Unsampled,
}

/// Run the one model step that produces a row's output token: the final
/// prefill token or the decode token.
fn run_sample_step(
    executor: &mut CudaQwen35Decode,
    physical: &mut CudaHybridState,
    token: u32,
    position: u32,
    output: &mut RowOutput<'_>,
) -> Result<Option<u32>, BackendError> {
    let result = match output {
        RowOutput::Readback => executor.decode_step(physical, token, position).map(Some),
        RowOutput::Pinned(destination) => executor
            .decode_step_into_pinned(physical, token, position, destination)
            .map(|()| None),
        RowOutput::Unsampled => executor
            .prefill_step(physical, token, position)
            .map(|()| None),
    };
    result.map_err(|error| BackendError::ExecutionFailed(error.to_string()))
}

/// Sample a final prompt token from the chunk row that already advanced its
/// state, without consuming the token a second time.
fn run_chunk_sample(
    executor: &mut CudaQwen35Decode,
    lane: &CudaQwen35BatchDecode,
    member: usize,
    output: &mut RowOutput<'_>,
) -> Result<Option<u32>, BackendError> {
    let result = match output {
        RowOutput::Readback => executor.sample_prefill_chunk_row(lane, member).map(Some),
        RowOutput::Pinned(destination) => executor
            .sample_prefill_chunk_row_into_pinned(lane, member, destination)
            .map(|()| None),
        RowOutput::Unsampled => Ok(None),
    };
    result.map_err(|error| BackendError::ExecutionFailed(error.to_string()))
}

/// Run one prefill segment: leading whole chunks, the serial remainder, and
/// the optional sampled final chunk row.
fn run_prefill_row(
    executor: &mut CudaQwen35Decode,
    mut prefill: PrefillLanes<'_>,
    physical: &mut CudaHybridState,
    segment: &ExecutionSegment,
    work: Option<&mut DispatchWork>,
    output: &mut RowOutput<'_>,
) -> Result<Option<u32>, BackendError> {
    let tokens = segment
        .token_input()
        .and_then(engine_core::ExecutionTokenInput::prompt_slice)
        .ok_or_else(|| {
            BackendError::ExecutionFailed(
                "Qwen prefill segment requires prompt token input".to_owned(),
            )
        })?;
    let (chunked, chunks, mut output_token) =
        prefill.run(executor, physical, segment, tokens, output)?;
    for (offset, &token) in tokens.iter().enumerate().skip(chunked) {
        let offset = u32::try_from(offset)
            .map_err(|_| BackendError::ExecutionFailed("prefill offset overflowed".to_owned()))?;
        let position = segment
            .state_position()
            .checked_add(offset)
            .ok_or_else(|| {
                BackendError::ExecutionFailed("prefill position overflowed".to_owned())
            })?;
        let requests_output = segment.requests_sampling() && offset + 1 == segment.token_count();
        if requests_output {
            output_token = run_sample_step(executor, physical, token, position, output)?;
        } else {
            executor
                .prefill_step(physical, token, position)
                .map_err(|error| BackendError::ExecutionFailed(error.to_string()))?;
        }
        let next = position.checked_add(1).ok_or_else(|| {
            BackendError::ExecutionFailed("prefill position overflowed".to_owned())
        })?;
        physical
            .advance_to(next)
            .map_err(|error| BackendError::ExecutionFailed(error.to_string()))?;
    }
    if let Some(work) = work {
        work.merge(DispatchWork::prefill(tokens.len(), chunked, chunks));
    }

    Ok(output_token)
}

/// Run one scheduler row's model steps.
///
/// `output` selects how the row's sampled token leaves the executor: a
/// blocking readback, a stream-ordered copy into pinned memory, or nothing
/// when the row does not request sampling.
///
/// Returns the row's sampled token, if this call read it back, and host
/// wall-clock enqueue interval. Optional work accounting stays
/// submission-local until the entire enqueue and completion-event recording
/// succeed.
fn run_row(
    executor: &mut CudaQwen35Decode,
    prefill: PrefillLanes<'_>,
    registry: &mut CudaStateRegistry,
    segment: &ExecutionSegment,
    state: &InferenceStateSet,
    work: Option<&mut DispatchWork>,
    mut output: RowOutput<'_>,
) -> Result<Option<u32>, BackendError> {
    let physical = registry
        .get_or_create(state)
        .map_err(|error| BackendError::ExecutionFailed(error.to_string()))?;

    let output_token = match segment.phase() {
        ExecutionPhase::Prefill => {
            run_prefill_row(executor, prefill, physical, segment, work, &mut output)?
        }
        ExecutionPhase::Decode => {
            let token = segment
                .token_input()
                .and_then(engine_core::ExecutionTokenInput::decode_token)
                .ok_or_else(|| {
                    BackendError::ExecutionFailed(
                        "Qwen decode segment requires one decode token".to_owned(),
                    )
                })?;
            let output_token = run_sample_step(
                executor,
                physical,
                token,
                segment.state_position(),
                &mut output,
            )?;
            let next = segment.state_position().checked_add(1).ok_or_else(|| {
                BackendError::ExecutionFailed("decode position overflowed".to_owned())
            })?;
            physical
                .advance_to(next)
                .map_err(|error| BackendError::ExecutionFailed(error.to_string()))?;
            if let Some(work) = work {
                work.merge(DispatchWork::decode(1));
            }
            output_token
        }
        ExecutionPhase::SpecDraft
        | ExecutionPhase::SpecVerify
        | ExecutionPhase::Encoder
        | ExecutionPhase::MoEExpert => {
            return Err(BackendError::Unsupported(
                "this Qwen3.8 CUDA serving execution phase",
            ));
        }
    };

    Ok(output_token)
}

fn validate_sampling(segment: &ExecutionSegment) -> Result<(), BackendError> {
    if segment
        .sampling()
        .is_some_and(|sampling| sampling.temperature() != 0.0)
    {
        return Err(BackendError::Unsupported(
            "non-greedy Qwen3.8 CUDA sampling on the correctness path",
        ));
    }
    Ok(())
}

impl CudaQwen35ServingDispatcher {
    /// Build the dispatcher with a pool of `max_pending_rows` pinned output
    /// slots. The pool bounds the number of sampling rows that can be
    /// simultaneously in flight across all live submissions.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::ExecutionFailed`] when the pinned pool cannot
    /// be allocated or is empty.
    pub fn new(
        context: &Arc<CudaContext>,
        executor: CudaQwen35Decode,
        stream: Arc<CudaStream>,
        max_pending_rows: usize,
    ) -> Result<Self, BackendError> {
        if context.as_ref() != stream.context().as_ref() || !Arc::ptr_eq(&stream, executor.stream())
        {
            return Err(BackendError::ExecutionFailed(
                "dispatcher and executor must share one CUDA stream/context".to_owned(),
            ));
        }
        if max_pending_rows == 0 {
            return Err(BackendError::ExecutionFailed(
                "the serving dispatcher requires at least one pinned output slot".to_owned(),
            ));
        }
        let mut pinned_outputs = Vec::with_capacity(max_pending_rows);
        for _ in 0..max_pending_rows {
            // Safety: a slot is written only by the stream-ordered copy of
            // the submission that leased it, and is read only after that
            // submission's completion event covers the copy. Slots in the
            // free pool are never read.
            let slot = unsafe { context.alloc_pinned::<u32>(1) }
                .map_err(|error| BackendError::ExecutionFailed(error.to_string()))?;
            pinned_outputs.push(slot);
        }
        let mut batched = HashMap::new();
        for members in 2..=max_pending_rows.min(crate::quantized::MAX_BATCH_MEMBERS) {
            let batch = CudaQwen35BatchDecode::from_decode(&executor, members)
                .map_err(|error| BackendError::ExecutionFailed(error.to_string()))?;
            batched.insert(members, batch);
        }
        Ok(Self {
            resources: Some(ServingResources {
                executor,
                states: CudaStateRegistry::new(stream.clone()),
                pinned_outputs,
                batched,
                prefill_lane: None,
                prefill_remainder: None,
                packed_prefill: None,
            }),
            stream,
            free_outputs: (0..max_pending_rows).rev().collect(),
            submissions: crate::submissions::Submissions::default(),
            deferred_releases: Vec::new(),
            exact_prefill_tail: false,
            grouped_decode: false,
            diagnostics: None,
            last_settled_work: DispatchWork::default(),
        })
    }

    const fn resources(&self) -> &ServingResources {
        self.resources
            .as_ref()
            .expect("CUDA resources owned until Drop")
    }

    fn resources_mut(&mut self) -> &mut ServingResources {
        self.resources
            .as_mut()
            .expect("CUDA resources owned until Drop")
    }

    /// Enable bounded observation of future asynchronous submit attempts. Repeated
    /// calls share the same lifetime counters. Does not enable another execution lane.
    #[must_use]
    pub fn observe_dispatch(&mut self) -> DispatchObserver {
        self.diagnostics
            .get_or_insert_with(DispatchObserver::new)
            .clone()
    }

    /// Opt into experimental decode subgroups within heterogeneous/mixed offers.
    /// Device and performance qualification is pending; disabled by default.
    #[must_use]
    pub fn with_grouped_decode(mut self, enabled: bool) -> Self {
        self.grouped_decode = enabled;
        self
    }

    /// Opt into unqualified member-descriptor decode kernels. Single-row and
    /// prefill fallbacks stay unchanged. Kernel compilation is shared by lanes.
    ///
    /// # Errors
    /// Returns an execution error if candidate compilation or allocation fails.
    pub fn with_member_descriptors(mut self, enabled: bool) -> Result<Self, BackendError> {
        if enabled && !self.resources().batched.is_empty() {
            let ops = Arc::new(
                crate::model_ops::member::MemberOps::new(Arc::clone(&self.stream))
                    .map_err(|error| BackendError::ExecutionFailed(error.to_string()))?,
            );
            for lane in self.resources_mut().batched.values_mut() {
                lane.prepare_member_descriptors(Arc::clone(&ops))
                    .map_err(|error| BackendError::ExecutionFailed(error.to_string()))?;
            }
        } else if !enabled {
            for lane in self.resources_mut().batched.values_mut() {
                lane.set_member_descriptors(false)
                    .map_err(|error| BackendError::ExecutionFailed(error.to_string()))?;
            }
        }
        Ok(self)
    }

    /// Enable same-sequence prefill chunking with `members` tokens per chunk.
    ///
    /// The lane is a copy of the single-row executor's model bindings: it
    /// shares compiled kernels and staged weights and adds only the per-lane
    /// scratch for `members` positions. It does not change the scheduler
    /// contract, the state registry, or the output path - a prefill segment is
    /// still one segment with one outcome, and only the leading whole chunks
    /// leave the serial path.
    ///
    /// Width 16 is an experimental same-sequence Warp lane. Its remainder
    /// uses an ordinary width-8 chunk if it fits, then scalar tokens. Other
    /// widths above the decode-lane limit are not supported.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::ExecutionFailed`] for a chunk smaller than two
    /// tokens, an unsupported member count, or an allocation failure.
    pub fn with_prefill_chunk(mut self, members: usize) -> Result<Self, BackendError> {
        if members < 2 {
            return Err(BackendError::ExecutionFailed(
                "prefill chunking requires at least two tokens per chunk; leave the lane unset for serial prefill"
                    .to_owned(),
            ));
        }
        let resources = self.resources_mut();
        let lane = CudaQwen35BatchDecode::from_decode_prefill(&resources.executor, members)
            .map_err(|error| BackendError::ExecutionFailed(error.to_string()))?;
        let remainder = (members == WIDE_PREFILL_MEMBERS)
            .then(|| CudaQwen35BatchDecode::from_decode(&resources.executor, MAX_BATCH_MEMBERS))
            .transpose()
            .map_err(|error| BackendError::ExecutionFailed(error.to_string()))?;
        resources.prefill_lane = Some(lane);
        resources.prefill_remainder = remainder;
        self.exact_prefill_tail = false;
        Ok(self)
    }

    /// Prefer sampling the final prompt token from the last whole prefill chunk
    /// instead of running that token again on the serial path.
    ///
    /// This is a preference, not a capability request. The lane honours it only
    /// while it runs warp projections without the chunk-parallel recurrent scan;
    /// any other mode keeps the previous serial final step. Without a configured
    /// prefill lane there is nothing to sample from, so the preference is inert.
    #[must_use]
    pub fn with_sampled_prefill_final(mut self, enabled: bool) -> Self {
        if let Some(lane) = self.resources_mut().prefill_lane.as_mut() {
            lane.set_sampled_final_chunk(enabled);
        }
        self
    }

    /// Prepare exact short-tail lanes for the warp, sampled-final path. Reuse
    /// already prepared decode widths; the stream orders scratch reuse.
    ///
    /// # Errors
    /// Returns an error if no qualified full lane was configured or preparation fails.
    pub fn with_exact_prefill_tail(mut self) -> Result<Self, BackendError> {
        let resources = self.resources_mut();
        let lane = resources
            .prefill_lane
            .as_ref()
            .filter(|lane| lane.can_sample_final_chunk())
            .ok_or(BackendError::Unsupported(
                "exact prefill tail requires warp sampled-final prefill",
            ))?;
        if lane.members() == WIDE_PREFILL_MEMBERS {
            return Err(BackendError::Unsupported(
                "width-16 prefill does not support exact short tails",
            ));
        }
        for width in 2..lane.members() {
            if let std::collections::hash_map::Entry::Vacant(entry) = resources.batched.entry(width)
            {
                let lane = CudaQwen35BatchDecode::from_decode(&resources.executor, width)
                    .map_err(|error| BackendError::ExecutionFailed(error.to_string()))?;
                entry.insert(lane);
            }
        }
        self.exact_prefill_tail = true;
        Ok(self)
    }

    /// The configured same-sequence prefill chunk size, if any.
    #[must_use]
    pub const fn prefill_chunk_members(&self) -> Option<usize> {
        match &self.resources().prefill_lane {
            Some(lane) => Some(lane.members()),
            None => None,
        }
    }

    #[must_use]
    pub const fn state_registry(&self) -> &CudaStateRegistry {
        &self.resources().states
    }

    #[must_use]
    pub fn pending_submissions(&self) -> usize {
        self.submissions.pending.len()
    }

    fn check_health(&self) -> Result<(), BackendError> {
        match self.submissions.fault() {
            Some(fault) => Err(BackendError::ExecutionFailed(format!(
                "CUDA dispatcher is unusable after a device failure: {fault}"
            ))),
            None => Ok(()),
        }
    }

    /// Establish completion and settle failed-drain quarantine for shutdown.
    /// Healthy pending outcomes remain available to poll; a faulted dispatcher
    /// stays closed to execution even when its resources become safe to retire.
    ///
    /// # Errors
    /// A failed barrier retains quarantine and prohibits physical release.
    pub fn synchronize(&mut self) -> Result<(), BackendError> {
        self.stream
            .synchronize()
            .map_err(|error| BackendError::ExecutionFailed(error.to_string()))?;
        let retired = self.submissions.retire_after_barrier();
        self.retire_submissions(retired);
        Ok(())
    }

    /// A driver fault ends normal polling, but not necessarily device access.
    /// Drain before retiring leases; quarantine them if completion is uncertain.
    fn fail_device(&mut self, error: BackendError) -> BackendError {
        let flush = self.stream.synchronize();
        let retired = self.submissions.fail(error.to_string(), flush.is_ok());
        if let Err(flush_error) = flush {
            return BackendError::ExecutionFailed(format!(
                "{error}; CUDA drain failed: {flush_error}; resources quarantined until a successful drain"
            ));
        }
        self.retire_submissions(retired);
        error
    }

    fn fail_after_enqueue(
        &mut self,
        error: BackendError,
        outputs: Vec<Option<PinnedSlotLease>>,
        state_keys: Vec<CudaStateKey>,
    ) -> BackendError {
        if outputs.iter().any(Option::is_some) || !state_keys.is_empty() {
            self.submissions.quarantine(PendingSubmission {
                completion: None,
                work: DispatchWork::default(),
                outputs,
                state_keys,
            });
        }
        self.fail_device(error)
    }

    fn retire_submissions(&mut self, retired: Vec<PendingSubmission>) {
        for record in retired {
            record.recycle_outputs(&mut self.free_outputs);
        }
        self.drain_deferred_releases();
    }

    fn lease_output(&mut self) -> Result<PinnedSlotLease, BackendError> {
        let index = self.free_outputs.pop().ok_or_else(|| {
            BackendError::ExecutionFailed(
                "pinned Qwen output slots exhausted; too many concurrent pending rows".to_owned(),
            )
        })?;
        Ok(PinnedSlotLease { index })
    }

    /// Query one submission's completion event. `is_complete` swallows the
    /// distinction between "not ready" and "device fault", so the raw query
    /// re-distinguishes them: only `NOT_READY` maps to pending.
    fn completion_is_ready(event: &CudaEvent) -> Result<bool, BackendError> {
        if event.is_complete() {
            return Ok(true);
        }
        match unsafe { cudarc::driver::result::event::query(event.cu_event()) } {
            Ok(()) => Ok(true),
            Err(error) if error.0 == cudarc::driver::sys::CUresult::CUDA_ERROR_NOT_READY => {
                Ok(false)
            }
            Err(error) => Err(BackendError::ExecutionFailed(error.to_string())),
        }
    }

    /// Eager per-row execution: run the row through the blocking decode step
    /// and synchronize the stream, so no device work outlives the call.
    fn dispatch_segment_eager(
        &mut self,
        segment: &ExecutionSegment,
        state: &InferenceStateSet,
    ) -> Result<Option<u32>, BackendError> {
        validate_sampling(segment)?;
        let exact_prefill_tail = self.exact_prefill_tail;
        let ServingResources {
            executor,
            prefill_lane,
            prefill_remainder,
            batched,
            states: registry,
            ..
        } = self.resources_mut();
        let result = run_row(
            executor,
            PrefillLanes {
                full: prefill_lane.as_mut(),
                remainder: prefill_remainder.as_mut(),
                exact_tails: exact_prefill_tail.then_some(batched),
            },
            registry,
            segment,
            state,
            None,
            RowOutput::Readback,
        );
        if let Err(error) = self.stream.synchronize() {
            return Err(self.fail_device(BackendError::ExecutionFailed(error.to_string())));
        }
        result
    }

    /// KV model layout, excluding independently owned token capacities.
    fn decode_kv_layout(
        state: &InferenceStateSet,
    ) -> Option<(u16, u16, u16, engine_core::DataType)> {
        state.kv().map(|kv| {
            let spec = kv.spec();
            (
                spec.layer_count(),
                spec.kv_heads(),
                spec.head_dim(),
                spec.dtype(),
            )
        })
    }

    /// First failed whole-batch decode selection condition. Single rows retain
    /// the batch-1 oracle; mixed phases, unsupported decode shapes and incompatible
    /// KV model layouts retain the row-wise path. Sampling values and other
    /// model/device validation still belong to enqueue.
    fn whole_decode_ineligibility(
        batch: &ExecutionBatch,
        states: &[InferenceStateSet],
    ) -> Option<DecodeFallback> {
        if batch.len() == 1 {
            return Some(DecodeFallback::SingleRow);
        }
        if batch.len() > crate::quantized::MAX_BATCH_MEMBERS {
            return Some(DecodeFallback::RowLimit);
        }
        let kv_layout = states.first().and_then(Self::decode_kv_layout);
        for (segment, state) in batch.segments().iter().zip(states) {
            if segment.phase() != ExecutionPhase::Decode {
                return Some(DecodeFallback::NonDecodePhase);
            }
            if segment.token_count() != 1
                || !segment.requests_sampling()
                || segment
                    .token_input()
                    .and_then(engine_core::ExecutionTokenInput::decode_token)
                    .is_none()
            {
                return Some(DecodeFallback::DecodeShape);
            }
            if state.token_position().is_none() {
                return Some(DecodeFallback::MissingPosition);
            }
            if Self::decode_kv_layout(state) != kv_layout {
                return Some(DecodeFallback::IncompatibleKv);
            }
        }
        None
    }

    /// Gather compatible decode rows in stable scheduler order. Requests have
    /// independent state, so device execution may group nonadjacent rows while
    /// completion stays in original row order. A prefill never enters this lane.
    fn decode_group(
        segments: &[ExecutionSegment],
        states: &[InferenceStateSet],
        scheduled: &[bool],
        first: usize,
    ) -> Vec<usize> {
        let eligible = |index: usize| {
            let segment = &segments[index];
            segment.phase() == ExecutionPhase::Decode
                && segment.token_count() == 1
                && segment.requests_sampling()
                && segment
                    .token_input()
                    .and_then(engine_core::ExecutionTokenInput::decode_token)
                    .is_some()
                && states[index].token_position().is_some()
                && states[index].kv().is_some()
        };
        if !eligible(first) {
            return vec![first];
        }
        let layout = Self::decode_kv_layout(&states[first]);
        (first..segments.len())
            .filter(|&index| {
                !scheduled[index]
                    && eligible(index)
                    && Self::decode_kv_layout(&states[index]) == layout
            })
            .take(crate::quantized::MAX_BATCH_MEMBERS)
            .collect()
    }

    /// Queue one fully-decode batch through the batched executor.
    ///
    /// Member physical states are taken out of the registry for the step
    /// (the registry allows one mutable borrow at a time), run as one
    /// submission's worth of batched launches, and re-inserted on every
    /// path so no state is lost. Pinned copies stay stream-ordered behind
    /// the step's kernels; the caller records the completion event.
    ///
    /// Greedy is the only supported sampling on this path, matching the
    /// batch-1 row seam.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::ExecutionFailed`] when member geometry,
    /// construction, or launch fails; [`BackendError::Unsupported`] for
    /// non-greedy sampling. The caller owns all leases and state references
    /// collected in `rows`, including on failure.
    #[allow(
        clippy::too_many_lines,
        reason = "one full batched submit seam; splitting it hides the registry take/reinsert contract"
    )]
    fn enqueue_batched_decode(
        &mut self,
        segments: &[&ExecutionSegment],
        states: &[&InferenceStateSet],
        rows: &mut QueuedRows,
        work: Option<&mut DispatchWork>,
    ) -> Result<(), BackendError> {
        let row_count = segments.len();
        for segment in segments {
            validate_sampling(segment)?;
        }
        for (segment, output) in segments.iter().zip(&mut rows.outputs) {
            if segment.requests_sampling() {
                *output = Some(self.lease_output()?);
            }
        }

        let ServingResources {
            states: registry,
            batched,
            pinned_outputs,
            ..
        } = self.resources_mut();
        // Member physical states live outside the step closure so every
        // return path - success, launch failure, even a panic-free error
        // after the take - can re-insert them; dropping a taken state would
        // silently lose the request's device history.
        let mut members = Vec::with_capacity(row_count);

        let result = (|| -> Result<(), BackendError> {
            // Take member physical states out of the registry in row order;
            // the registry allows one mutable borrow at a time.
            for state in states {
                let key = CudaStateKey::from_state_set(state);
                let Some(physical) = registry.take(&key) else {
                    return Err(BackendError::ExecutionFailed(
                        "batched decode found no physical state for a decode row".to_owned(),
                    ));
                };
                members.push((key, physical));
            }

            let executor = batched.get_mut(&row_count).ok_or_else(|| {
                BackendError::ExecutionFailed("batch shape was not prepared".to_owned())
            })?;

            // Assemble the step's tokens and positions.
            let mut tokens = Vec::with_capacity(row_count);
            let mut positions = Vec::with_capacity(row_count);
            for segment in segments {
                let token = segment
                    .token_input()
                    .and_then(engine_core::ExecutionTokenInput::decode_token)
                    .ok_or_else(|| {
                        BackendError::ExecutionFailed(
                            "Qwen decode segment requires one decode token".to_owned(),
                        )
                    })?;
                tokens.push(token);
                positions.push(segment.state_position());
            }

            // One submission's worth of batched launches, then per-member
            // pinned copies, all stream-ordered.
            rows.state_keys
                .extend(members.iter().map(|(key, _)| key.clone()));
            let mut member_refs = members
                .iter_mut()
                .map(|(_, physical)| physical)
                .collect::<Vec<_>>();
            executor
                .decode_step_batch_enqueue(&mut member_refs, &tokens, &positions)
                .map_err(|error| BackendError::ExecutionFailed(error.to_string()))?;
            for (member, lease) in rows.outputs.iter().enumerate() {
                let Some(lease) = lease else { continue };
                let pinned = pinned_outputs.get_mut(lease.index).ok_or_else(|| {
                    BackendError::ExecutionFailed(
                        "pinned Qwen output slot was out of range".to_owned(),
                    )
                })?;
                executor
                    .copy_selected_into_pinned(member, pinned)
                    .map_err(|error| BackendError::ExecutionFailed(error.to_string()))?;
            }

            // Advance every member state by one position; re-insertion is
            // owned by the caller below so error paths also restore state.
            for ((_, physical), position) in members.iter_mut().zip(positions.iter()) {
                let next = position.checked_add(1).ok_or_else(|| {
                    BackendError::ExecutionFailed("decode position overflowed".to_owned())
                })?;
                physical
                    .advance_to(next)
                    .map_err(|error| BackendError::ExecutionFailed(error.to_string()))?;
            }

            Ok(())
        })();

        // Re-insert every taken member state before reporting success or
        // failure: the registry is the single owner of physical state, and a
        // dropped member would lose the request's device history.
        for (key, physical) in members {
            registry.reinsert(key, physical);
        }

        result?;
        if let Some(work) = work {
            work.merge(DispatchWork::decode(row_count));
        }
        Ok(())
    }

    /// Queue every row of one scheduler batch without blocking the host.
    ///
    /// Each row leaves its output lease and any device-accessed state key
    /// in `queued_rows` for the caller to settle.
    fn enqueue_batch(
        &mut self,
        batch: &ExecutionBatch,
        states: &[InferenceStateSet],
        queued_rows: &mut QueuedRows,
        mut work: Option<&mut DispatchWork>,
    ) -> Result<(), BackendError> {
        let row_count = batch.len();
        let segments = batch.segments();
        let mut scheduled = vec![false; row_count];

        for first in 0..row_count {
            if scheduled[first] {
                continue;
            }
            if let Some(indices) = self
                .resources()
                .packed_prefill
                .as_ref()
                .and_then(|lane| lane.group(segments, states, &scheduled, first))
            {
                self.enqueue_packed_prefill(
                    &indices,
                    segments,
                    states,
                    queued_rows,
                    work.as_deref_mut(),
                )?;
                for index in indices {
                    scheduled[index] = true;
                }
                continue;
            }
            let group = self
                .grouped_decode
                .then(|| Self::decode_group(segments, states, &scheduled, first));
            if let Some(group) = group.filter(|group| group.len() > 1) {
                let group_segments = group
                    .iter()
                    .map(|&index| &segments[index])
                    .collect::<Vec<_>>();
                let group_states = group
                    .iter()
                    .map(|&index| &states[index])
                    .collect::<Vec<_>>();
                let mut queued = QueuedRows::new(group.len());
                let result = self.enqueue_batched_decode(
                    &group_segments,
                    &group_states,
                    &mut queued,
                    work.as_deref_mut(),
                );
                queued_rows.scatter_group(&group, queued);
                result?;
                for index in group {
                    scheduled[index] = true;
                }
                continue;
            }
            let segment = &segments[first];
            let state = &states[first];
            // Retain the lease before any fallible launch so partial rows
            // and previously enqueued groups share the outer retirement guard.
            if segment.requests_sampling() {
                queued_rows.outputs[first] = Some(self.lease_output()?);
            }
            validate_sampling(segment)?;
            // Disjoint field borrows: the executor, the state registry,
            // and the leased pinned slot are independent of each other,
            // so one row can hold all three at once.
            let exact_prefill_tail = self.exact_prefill_tail;
            let ServingResources {
                executor,
                prefill_lane,
                prefill_remainder,
                batched,
                states: registry,
                pinned_outputs,
                ..
            } = self.resources_mut();
            let mut pinned = queued_rows.outputs[first]
                .as_ref()
                .map(|lease| {
                    pinned_outputs.get_mut(lease.index).ok_or_else(|| {
                        BackendError::ExecutionFailed(
                            "pinned Qwen output slot was out of range".to_owned(),
                        )
                    })
                })
                .transpose()?;
            let output = match &mut pinned {
                Some(pinned) => RowOutput::Pinned(pinned),
                None => RowOutput::Unsampled,
            };
            queued_rows
                .state_keys
                .push(CudaStateKey::from_state_set(state));
            let _ = run_row(
                executor,
                PrefillLanes {
                    full: prefill_lane.as_mut(),
                    remainder: prefill_remainder.as_mut(),
                    exact_tails: exact_prefill_tail.then_some(batched),
                },
                registry,
                segment,
                state,
                work.as_deref_mut(),
                output,
            )?;
            scheduled[first] = true;
        }
        Ok(())
    }

    /// Work from the last successfully polled asynchronous submission, or
    /// zeros before one settles. Read before polling a different submission.
    #[must_use]
    pub const fn last_settled_work(&self) -> DispatchWork {
        self.last_settled_work
    }

    fn enqueue_submission(
        &mut self,
        submission: BackendSubmissionId,
        batch: &ExecutionBatch,
        states: &[InferenceStateSet],
        route: DispatchRoute,
    ) -> Result<DispatchWork, BackendError> {
        let mut work = DispatchWork::default();
        let mut rows = QueuedRows::new(batch.len());
        let result = if matches!(route, DispatchRoute::WholeDecode) {
            let segments = batch.segments().iter().collect::<Vec<_>>();
            let states = states.iter().collect::<Vec<_>>();
            self.enqueue_batched_decode(&segments, &states, &mut rows, Some(&mut work))
        } else {
            self.enqueue_batch(batch, states, &mut rows, Some(&mut work))
        };
        if let Err(error) = result {
            if rows.state_keys.is_empty() {
                // No row reached device access. Return unused leases immediately.
                self.free_outputs
                    .extend(rows.outputs.into_iter().flatten().map(|lease| lease.index));
                return Err(error);
            }
            return Err(self.fail_after_enqueue(error, rows.outputs, rows.state_keys));
        }

        // Every kernel and pinned copy precedes this event in stream order.
        let completion = match self.resources().executor.record_completion_event() {
            Ok(event) => event,
            Err(error) => {
                return Err(self.fail_after_enqueue(
                    BackendError::ExecutionFailed(error.to_string()),
                    rows.outputs,
                    rows.state_keys,
                ));
            }
        };
        self.submissions.pending.insert(
            submission,
            PendingSubmission {
                completion: Some(completion),
                work,
                outputs: rows.outputs,
                state_keys: rows.state_keys,
            },
        );
        Ok(work)
    }

    /// Read one leased pinned output slot. Safe only after the owning
    /// submission's completion event covers the stream-ordered copy into the
    /// slot; `as_slice` additionally synchronizes the slot's own event.
    fn read_pinned_output(&self, lease: &PinnedSlotLease) -> Result<u32, BackendError> {
        let slot = self
            .resources()
            .pinned_outputs
            .get(lease.index)
            .ok_or_else(|| {
                BackendError::ExecutionFailed("pinned output lease was out of range".to_owned())
            })?
            .as_slice()
            .map_err(|error| BackendError::ExecutionFailed(error.to_string()))?;
        slot.first()
            .copied()
            .ok_or_else(|| BackendError::ExecutionFailed("pinned output slot was empty".to_owned()))
    }

    /// Release every deferred state key no longer referenced by any pending
    /// submission.
    fn drain_deferred_releases(&mut self) {
        let deferred = std::mem::take(&mut self.deferred_releases);
        for key in deferred {
            let still_referenced = self
                .submissions
                .pending
                .values()
                .any(|pending| pending.state_keys.contains(&key));
            if still_referenced {
                self.deferred_releases.push(key);
            } else {
                self.resources_mut().states.release_key(&key);
            }
        }
    }
}

impl Drop for CudaQwen35ServingDispatcher {
    fn drop(&mut self) {
        if (!self.submissions.release_is_safe() || !self.submissions.pending.is_empty())
            && self.stream.synchronize().is_err()
        {
            // An unsuccessful barrier cannot prove DMA has stopped. In
            // particular, cudarc frees pinned memory even if its wait fails.
            // Retain the source buffers, destinations, and their stream owners.
            std::mem::forget(self.resources.take());
        }
    }
}

impl NvidiaDispatcher for CudaQwen35ServingDispatcher {
    fn dispatch(
        &mut self,
        segment: &ExecutionSegment,
        _weights: &WeightBinding,
        state: &mut InferenceStateSet,
    ) -> Result<Option<u32>, BackendError> {
        self.check_health()?;
        self.dispatch_segment_eager(segment, state)
    }

    fn dispatch_batch(
        &mut self,
        batch: &ExecutionBatch,
        _weights: &WeightBinding,
        states: &mut [InferenceStateSet],
    ) -> Result<Vec<Option<u32>>, BackendError> {
        self.check_health()?;
        if batch.len() != states.len() {
            return Err(BackendError::StateCountMismatch);
        }
        let outcomes = batch
            .segments()
            .iter()
            .zip(states.iter_mut())
            .map(|(segment, state)| self.dispatch_segment_eager(segment, state))
            .collect::<Result<Vec<_>, _>>();
        let sync = self
            .stream
            .synchronize()
            .map_err(|error| BackendError::ExecutionFailed(error.to_string()));
        match (outcomes, sync) {
            (Ok(values), Ok(())) => Ok(values),
            (Err(error), Ok(())) => Err(error),
            (Ok(_), Err(sync_error)) => Err(self.fail_device(sync_error)),
            (Err(error), Err(sync_error)) => Err(self.fail_device(BackendError::ExecutionFailed(
                format!("{error}; CUDA completion synchronization also failed: {sync_error}"),
            ))),
        }
    }

    fn submit_batch(
        &mut self,
        submission: BackendSubmissionId,
        batch: &ExecutionBatch,
        _weights: &WeightBinding,
        states: &mut [InferenceStateSet],
    ) -> Result<Option<Vec<Option<u32>>>, BackendError> {
        self.check_health()?;
        if batch.len() != states.len() {
            return Err(BackendError::StateCountMismatch);
        }
        if self.submissions.pending.contains_key(&submission) {
            return Err(BackendError::ExecutionFailed(format!(
                "duplicate asynchronous submission {submission:?}"
            )));
        }

        let started = self.diagnostics.as_ref().map(|_| Instant::now());
        let route = if self.grouped_decode {
            DispatchRoute::Grouped
        } else {
            Self::whole_decode_ineligibility(batch, states)
                .map_or(DispatchRoute::WholeDecode, DispatchRoute::RowWise)
        };
        let result = self.enqueue_submission(submission, batch, states, route);
        if let (Some(observer), Some(started)) = (&self.diagnostics, started) {
            observer.record(
                batch,
                route,
                result.as_ref().ok().copied(),
                u64::try_from(started.elapsed().as_nanos()).unwrap_or(u64::MAX),
            );
        }
        result.map(|_| None)
    }

    fn poll_batch(
        &mut self,
        submission: BackendSubmissionId,
    ) -> Result<Option<Vec<Option<u32>>>, BackendError> {
        self.check_health()?;
        let ready = {
            let Some(pending) = self.submissions.pending.get(&submission) else {
                return Err(BackendError::UnknownSubmission(submission));
            };
            let completion = pending
                .completion
                .as_ref()
                .expect("accepted submission has a completion event");
            Self::completion_is_ready(completion)
        };
        match ready {
            Ok(false) => return Ok(None),
            Err(error) => return Err(self.fail_device(error)),
            Ok(true) => {}
        }

        // The completion event covers every kernel and pinned copy of this
        // submission; taking the record ends async ownership of its leases
        // and retained state keys even on the error paths below. The leases
        // are recycled before outcome construction so a read failure cannot
        // strand pool slots.
        let pending = self
            .submissions
            .pending
            .remove(&submission)
            .expect("presence was checked above");
        let result = pending
            .outputs
            .iter()
            .map(|lease| match lease {
                Some(lease) => self.read_pinned_output(lease).map(Some),
                None => Ok(None),
            })
            .collect::<Result<Vec<_>, BackendError>>();
        // Retain the removed record too if a pinned read exposes a driver fault.
        let outcomes = match result {
            Ok(outcomes) => outcomes,
            Err(error) => {
                self.submissions.quarantine(pending);
                return Err(self.fail_device(error));
            }
        };
        self.last_settled_work = pending.work;
        pending.recycle_outputs(&mut self.free_outputs);
        self.drain_deferred_releases();

        Ok(Some(outcomes))
    }

    fn release_inference_state(
        &mut self,
        state: &InferenceStateSet,
    ) -> Result<StateRelease, BackendError> {
        if !self.submissions.release_is_safe() {
            return Err(BackendError::ExecutionFailed(
                "CUDA resource release awaits a successful dispatcher drain".to_owned(),
            ));
        }
        // Physical release while queued device work still accesses this
        // state is deferred to the referencing submission's completion.
        let key = CudaStateKey::from_state_set(state);
        let referenced = self
            .submissions
            .pending
            .values()
            .any(|pending| pending.state_keys.contains(&key));
        if referenced {
            if !self.deferred_releases.contains(&key) {
                self.deferred_releases.push(key);
            }
            Ok(StateRelease::Deferred)
        } else {
            self.resources_mut().states.release_key(&key);
            Ok(StateRelease::Released)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{Arc, CudaQwen35ServingDispatcher, chunked_prefix_len};
    #[test]
    fn nonadjacent_group_slots_return_to_original_positions() {
        use super::{PinnedSlotLease, QueuedRows};
        let mut rows = QueuedRows::new(3);
        rows.scatter_group(
            &[0, 2],
            QueuedRows {
                outputs: vec![
                    Some(PinnedSlotLease { index: 7 }),
                    Some(PinnedSlotLease { index: 3 }),
                ],
                state_keys: Vec::new(),
            },
        );
        assert_eq!(
            rows.outputs
                .iter()
                .map(|slot| slot.as_ref().map(|slot| slot.index))
                .collect::<Vec<_>>(),
            [Some(7), None, Some(3)]
        );
    }

    #[test]
    fn partial_enqueue_retires_slots_once_and_leaves_execution_faulted() {
        use super::{PendingSubmission, PinnedSlotLease};
        use crate::submissions::Submissions;

        for first_drain_succeeds in [false, true] {
            let mut submissions = Submissions::default();
            submissions.quarantine(PendingSubmission {
                completion: None,
                work: super::DispatchWork::default(),
                outputs: vec![
                    Some(PinnedSlotLease { index: 1 }),
                    None,
                    Some(PinnedSlotLease { index: 2 }),
                ],
                state_keys: Vec::new(),
            });
            assert!(!submissions.release_is_safe());
            let mut retired = submissions.fail("partial enqueue".into(), first_drain_succeeds);
            assert_eq!(submissions.fault(), Some("partial enqueue"));
            assert_eq!(submissions.release_is_safe(), first_drain_succeeds);
            if !first_drain_succeeds {
                assert!(retired.is_empty());
                assert!(
                    submissions
                        .fail("drain retry failed".into(), false)
                        .is_empty()
                );
                assert!(!submissions.release_is_safe());
                retired = submissions.retire_after_barrier();
            }

            assert_eq!(retired.len(), 1);
            let mut free_outputs = vec![0];
            for record in retired {
                assert!(record.completion.is_none());
                record.recycle_outputs(&mut free_outputs);
            }
            assert_eq!(free_outputs, [0, 1, 2]);
            assert!(submissions.release_is_safe());
            assert!(submissions.fault().is_some());
            assert!(submissions.retire_after_barrier().is_empty());
        }
    }

    #[test]
    fn decode_groups_preserve_order_and_concrete_kv_compatibility() {
        use super::DecodeFallback;
        for (capacities, prefill, expected, fallback) in [
            (vec![4], None, vec![0], Some(DecodeFallback::SingleRow)),
            (vec![4, 4], None, vec![0, 1], None),
            (vec![4, 5], None, vec![0, 1], None),
            (vec![4, 5, 4], None, vec![0, 1, 2], None),
            (
                vec![4, 4, 4],
                Some(1),
                vec![0, 2],
                Some(DecodeFallback::NonDecodePhase),
            ),
            (vec![4; 8], None, (0..8).collect(), None),
            (
                vec![4; 9],
                None,
                (0..8).collect(),
                Some(DecodeFallback::RowLimit),
            ),
        ] {
            let specs = capacities
                .into_iter()
                .map(|capacity| {
                    engine_core::KvStateSpec::new(1, 1, 2, capacity, engine_core::DataType::F16)
                        .unwrap()
                })
                .collect();
            assert_decode_selection(specs, prefill, &expected, fallback);
        }
    }

    #[test]
    fn decode_groups_reject_incompatible_kv_layouts() {
        use engine_core::{DataType, KvStateSpec};
        let base = KvStateSpec::new(1, 1, 2, 4, DataType::F16).unwrap();
        for other in [
            KvStateSpec::new(2, 1, 2, 4, DataType::F16).unwrap(),
            KvStateSpec::new(1, 2, 2, 4, DataType::F16).unwrap(),
            KvStateSpec::new(1, 1, 3, 4, DataType::F16).unwrap(),
            KvStateSpec::new(1, 1, 2, 4, DataType::F32).unwrap(),
        ] {
            assert_decode_selection(
                vec![base, other, base.for_tokens(8).unwrap()],
                None,
                &[0, 2],
                Some(super::DecodeFallback::IncompatibleKv),
            );
        }
    }

    fn assert_decode_selection(
        specs: Vec<engine_core::KvStateSpec>,
        prefill: Option<usize>,
        expected: &[usize],
        fallback: Option<super::DecodeFallback>,
    ) {
        use engine_core::{
            DeviceId, ExecutionBatch, ExecutionPhase, ExecutionSegment, ExecutionTokenInput,
            LogicalStateManager, RequestId, SamplingParams, StateRequirement,
        };
        let device = DeviceId::new(0);
        let mut manager =
            LogicalStateManager::new(device, ribn_foundation::BytePool::new(1024).shared());

        let mut states = specs
            .into_iter()
            .map(|spec| {
                manager
                    .allocate_set(&[StateRequirement::FullAttentionKv(spec)])
                    .unwrap()
            })
            .collect::<Vec<_>>();
        let positions = vec![1; states.len()];
        manager.commit_batch(&mut states, &positions).unwrap();
        let segments = states
            .iter()
            .enumerate()
            .map(|(index, state)| {
                ExecutionSegment::new(
                    RequestId::new(u64::try_from(index + 1).unwrap()).unwrap(),
                    if Some(index) == prefill {
                        ExecutionPhase::Prefill
                    } else {
                        ExecutionPhase::Decode
                    },
                    1,
                    1,
                    1,
                    state.requirements(),
                )
                .unwrap()
                .with_token_input(if Some(index) == prefill {
                    ExecutionTokenInput::prompt(Arc::from([7, 7]), 1, 1).unwrap()
                } else {
                    ExecutionTokenInput::Decode { token: 7 }
                })
                .unwrap()
                .with_sampling(SamplingParams::greedy(None))
            })
            .collect();
        let batch = ExecutionBatch::new(segments).unwrap();
        assert_eq!(
            CudaQwen35ServingDispatcher::whole_decode_ineligibility(&batch, &states),
            fallback
        );
        let mut scheduled = vec![false; states.len()];
        assert_eq!(
            CudaQwen35ServingDispatcher::decode_group(batch.segments(), &states, &scheduled, 0),
            expected
        );
        for &index in expected {
            scheduled[index] = true;
        }
        if let Some(first) = scheduled.iter().position(|&done| !done) {
            let group = CudaQwen35ServingDispatcher::decode_group(
                batch.segments(),
                &states,
                &scheduled,
                first,
            );
            assert!(group.iter().all(|&index| !scheduled[index]));
            assert_eq!(group[0], first);
        }
        for state in &states {
            manager.release_set(state).unwrap();
        }
    }

    #[test]
    fn decode_fallback_distinguishes_unsupported_rows_from_missing_state() {
        use super::DecodeFallback;
        use engine_core::{
            ExecutionBatch, ExecutionPhase, ExecutionSegment, ExecutionTokenInput,
            InferenceStateSet, RequestId, SamplingParams,
        };
        for (sample, input, tokens, expected) in [
            (false, true, 1, DecodeFallback::DecodeShape),
            (true, false, 1, DecodeFallback::DecodeShape),
            (true, false, 2, DecodeFallback::DecodeShape),
            (true, true, 1, DecodeFallback::MissingPosition),
        ] {
            let batch = ExecutionBatch::new(
                (1..=2)
                    .map(|id| {
                        let mut segment = ExecutionSegment::new(
                            RequestId::new(id).unwrap(),
                            ExecutionPhase::Decode,
                            1,
                            tokens,
                            0,
                            vec![],
                        )
                        .unwrap();
                        if sample {
                            segment = segment.with_sampling(SamplingParams::greedy(None));
                        }
                        if input {
                            segment = segment
                                .with_token_input(ExecutionTokenInput::Decode { token: 7 })
                                .unwrap();
                        }
                        segment
                    })
                    .collect(),
            )
            .unwrap();
            let states = (0..2)
                .map(|_| InferenceStateSet::new(vec![]).unwrap())
                .collect::<Vec<_>>();
            assert_eq!(
                CudaQwen35ServingDispatcher::whole_decode_ineligibility(&batch, &states),
                Some(expected)
            );
        }
    }

    #[test]
    fn chunked_prefix_keeps_the_sampling_token_serial() {
        for (token_count, members, expected) in [
            (1, 8, 0),
            (7, 8, 0),
            (8, 8, 0),
            (9, 8, 8),
            (15, 8, 8),
            (16, 8, 8),
            (17, 8, 16),
            (32, 8, 24),
            (16, 4, 12),
            (3, 4, 0),
        ] {
            assert_eq!(
                chunked_prefix_len(token_count, members, true, false),
                (expected, false),
                "sampling prefill of {token_count} tokens in chunks of {members}"
            );
        }
    }

    /// Only a whole-chunk prompt on a qualified lane may put the final
    /// sampling token in the last chunk. Partial prompts still leave their
    /// final token serial, and unqualified lanes never sample a chunk row.
    #[test]
    fn sampled_final_chunk_requires_a_whole_prompt_and_a_qualified_lane() {
        for (token_count, members, sampling, sample_final, expected) in [
            (16, 8, true, true, (16, true)),
            (8, 8, true, true, (8, true)),
            (32, 8, true, true, (32, true)),
            (16, 4, true, true, (16, true)),
            (17, 8, true, true, (16, false)),
            (21, 8, true, true, (16, false)),
            (16, 8, true, false, (8, false)),
            (16, 8, false, true, (16, false)),
            (7, 8, true, true, (0, false)),
            (0, 8, true, true, (0, false)),
            (16, 0, true, true, (0, false)),
        ] {
            assert_eq!(
                chunked_prefix_len(token_count, members, sampling, sample_final),
                expected,
                "prefill of {token_count} tokens in chunks of {members}: sampling {sampling}, qualified lane {sample_final}"
            );
        }
    }

    /// Without sampling, every token is chunkable, and the result is always a
    /// whole number of chunks that does not exceed the segment.
    #[test]
    fn chunked_prefix_never_exceeds_whole_chunks() {
        for (token_count, members, expected) in [
            (0, 8, 0),
            (7, 8, 0),
            (8, 8, 8),
            (16, 8, 16),
            (20, 8, 16),
            (16, 4, 16),
            (3, 4, 0),
            (48, 8, 48),
        ] {
            assert_eq!(
                chunked_prefix_len(token_count, members, false, false),
                (expected, false),
                "unsampled prefill of {token_count} tokens in chunks of {members}"
            );
        }
    }
}
