use std::fmt;

use crate::{PrefixCacheStats, ReadinessWait, RequestId, TokenRequest};

/// Engine-issued logical identity, not an allocation pointer or a cache layout.
/// Models must not infer state contents from this value or from its prefix.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub struct SequenceId(pub(crate) u64);

impl SequenceId {
    #[must_use]
    pub const fn get(self) -> u64 {
        self.0
    }
}

#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub struct SubmissionId(u64);

impl SubmissionId {
    /// The prepared model issues IDs unique among its live submissions.
    #[must_use]
    pub const fn new(value: u64) -> Self {
        Self(value)
    }

    #[must_use]
    pub const fn get(self) -> u64 {
        self.0
    }
}

/// Only distinctions used by the token scheduler belong here. Attention,
/// expert, encoder, and draft/verification algorithms are model internals.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum StepKind {
    Prefill,
    Decode,
}

/// Bounds for scheduling, not a checklist of model architectures or features.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct GenerationLimits {
    pub context_tokens: u32,
    pub max_sequences: usize,
    pub max_batch_tokens: u32,
    /// Maximum committed advancement a decode item can request. A model may
    /// return fewer tokens, but at least one, without exposing its draft method.
    pub max_decode_tokens: u32,
}

impl GenerationLimits {
    pub(crate) fn validate(self) -> Result<(), ExecutionError> {
        if self.context_tokens == 0
            || self.max_sequences == 0
            || self.max_batch_tokens == 0
            || self.max_decode_tokens == 0
        {
            return Err(ExecutionError::new("prepared model limits must be nonzero"));
        }
        Ok(())
    }
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ExecutorInfo {
    /// Display identity only. Persistent cache/qualification keys must be
    /// established from the exact prepared implementation and artifact.
    pub name: String,
    pub limits: GenerationLimits,
}

/// A scalar scheduling record. It owns no physical state or transient tensors.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct BatchItem {
    pub sequence: SequenceId,
    pub kind: StepKind,
    pub prefix: u32,
    /// Maximum contiguous input advancement. A completed row must advance by
    /// at least one input; physical speculative work is not counted here.
    pub token_budget: u32,
    /// Zero for intermediate prefill, one for final prefill, and at most the
    /// remaining generation budget for decode. Not the number of draft tokens.
    pub output_budget: u32,
}

/// An aggregate pre-submit decision. The executor owns any new reservations;
/// this report owns no storage and is not a transferable resource lease.
#[derive(Debug)]
pub enum BatchPreparation {
    /// Every offered row is accepted unchanged.
    Ready,
    /// Exactly one ordered decision for each offered row.
    Selected(Vec<PreparedRow>),
}

#[derive(Debug)]
pub enum PreparedRow {
    /// Identity, kind and prefix are unchanged; budgets may shrink positively.
    Ready(BatchItem),
    /// No new reservation retained. Register before testing the condition.
    Deferred(ReadinessWait),
    /// Permanent request-local refusal; existing continuation remains owned.
    Rejected(ExecutionError),
}

/// Completed work for one sequence. The prefix counts consumed model inputs;
/// sampled output is tracked separately. Rejected speculative work must not
/// appear in either committed field. A row may settle on a shorter feasible
/// range than it was offered, but it must make positive progress: a zero-advance
/// prefill is not a completion, and a decode row must sample what it advanced.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct StepCompletion {
    pub sequence: SequenceId,
    pub prefix: u32,
    pub tokens: Vec<u32>,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub enum Admission {
    Ready,
    /// Clean backend refusal without classifying the client's input as invalid.
    /// No new admission resources are retained and peers remain usable.
    Rejected(ExecutionError),
    /// The initial request is permanently infeasible or invalid. Unlike a
    /// backend refusal, a caller must change the request rather than retry it.
    /// No new admission resources are retained.
    InvalidRequest(ExecutionError),
    /// No sequence resources were retained. Register before checking the
    /// blocking condition; the engine retries only when the source changes.
    /// The driver arms this registration on its bounded wake transport before parking.
    Deferred(ReadinessWait),
}

/// Bounded retained diagnostic (at most 4096 UTF-8 bytes). Backend formatting
/// scratch is outside this bound; oversized diagnostics end in a truncation marker.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ExecutionError(Box<str>);

impl ExecutionError {
    #[must_use]
    pub fn new(message: impl Into<String>) -> Self {
        const LIMIT: usize = 4096;
        const SUFFIX: &str = "… [truncated]";
        let mut message = message.into();
        if message.len() > LIMIT {
            let mut end = LIMIT - SUFFIX.len();
            while !message.is_char_boundary(end) {
                end -= 1;
            }
            message.truncate(end);
            message.push_str(SUFFIX);
        }
        Self(message.into_boxed_str())
    }
}

impl fmt::Display for ExecutionError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for ExecutionError {}

/// Lifetime counts for physically executed, successfully completed whole offers.
/// This is not request usage, kernel launches or timing. A shared token ran in
/// a forward that reused projection work across more than one sequence.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct SettledModelWork {
    pub submissions: u64,
    /// Full layer-stack calls, excluding logits-only launches.
    pub forwards: u64,
    pub prefill_tokens: u64,
    pub decode_tokens: u64,
    pub shared_prefill_tokens: u64,
    pub shared_decode_tokens: u64,
}

impl SettledModelWork {
    /// Add counts without wrapping a long-running server's totals.
    pub fn accumulate(&mut self, other: Self) {
        self.submissions = self.submissions.saturating_add(other.submissions);
        self.forwards = self.forwards.saturating_add(other.forwards);
        self.prefill_tokens = self.prefill_tokens.saturating_add(other.prefill_tokens);
        self.decode_tokens = self.decode_tokens.saturating_add(other.decode_tokens);
        self.shared_prefill_tokens = self
            .shared_prefill_tokens
            .saturating_add(other.shared_prefill_tokens);
        self.shared_decode_tokens = self
            .shared_decode_tokens
            .saturating_add(other.shared_decode_tokens);
    }
}

/// A loaded and prepared model/backend combination. Concrete implementations
/// retain strongly typed model state; the common runtime sees only sequences.
/// Registration is ordinary Rust composition, not a dynamic-library ABI.
///
/// The engine currently keeps one batch in flight. Implementations can use any
/// internal streams, devices, or stages, but must preserve the batch contract.
/// A method returning an error never transfers cleanup ownership to nobody:
/// the implementation must keep uncertain resources alive until `synchronize`
/// establishes completion, and must reject unsafe release.
pub trait GenerationExecutor: Send {
    /// Immutable scheduling metadata, resolved before the engine is created.
    fn info(&self) -> &ExecutorInfo;

    /// Whether this executor supports non-greedy stochastic sampling
    /// (`temperature > 0`, `top_p < 1`, `top_k > 0`). Defaults to `false`.
    fn supports_sampling(&self) -> bool {
        false
    }

    /// Whether this executor opts into runtime-managed recomputation preemption
    /// (retaining bounded prompt+generated history so the engine can completion-safely
    /// release and later replay a victim sequence on all-active-growth or consumer-stall
    /// pressure). Defaults to `false`.
    fn supports_preemption(&self) -> bool {
        false
    }

    /// Exact cached prompt prefix already materialized by `admit` for `sequence`.
    /// Must be strictly less than `prompt_tokens` so at least one prompt token
    /// runs to produce output. Defaults to `0`.
    fn admitted_prefix(&self, _sequence: SequenceId) -> u32 {
        0
    }

    /// Optional snapshot of paged KV-pool and prefix-cache telemetry for observability.
    /// Defaults to `None`.
    fn prefix_cache_stats(&self) -> Option<PrefixCacheStats> {
        None
    }

    /// Optional backend-owned counts. Return `Some` before admitting any work
    /// if supported. Publish a whole offer only after successful completion;
    /// never infer physical sharing from the logical offer shape.
    fn settled_model_work(&self) -> Option<SettledModelWork> {
        None
    }

    /// Validate request semantics and reserve a coherent initial continuation
    /// bundle. Partial envelopes require a model-specific progress policy; the
    /// current Qwen implementation keeps full request-reachable reservation.
    /// `request_id` is stable for the runtime request and may correlate model-
    /// prepared inputs or tracing; `sequence` identifies executor continuation
    /// ownership at prefix zero. `Deferred` and `Rejected` retain no new admission
    /// resources. An error faults the execution owner, including when partial
    /// construction cannot establish safe retirement.
    /// Preparation, restore, fork, and migration need their own concrete proofs;
    /// an arbitrary nonzero logical prefix is not a restoration API.
    ///
    /// # Errors
    /// Reports an execution-owner failure. Retain uncertain construction resources
    /// until synchronization. Use `Admission::InvalidRequest` when the input must
    /// change, or `Admission::Rejected` for a clean backend refusal.
    fn admit(
        &mut self,
        request_id: RequestId,
        sequence: SequenceId,
        request: &TokenRequest,
    ) -> Result<Admission, ExecutionError>;

    /// Admit a preempted sequence for replay after `committed_generated` tokens
    /// have already been sampled and committed. Defaults to [`Self::admit`].
    ///
    /// # Errors
    /// An owner failure has the same ownership contract as [`Self::admit`].
    fn admit_replay(
        &mut self,
        request_id: RequestId,
        sequence: SequenceId,
        request: &TokenRequest,
        _committed_generated: u32,
    ) -> Result<Admission, ExecutionError> {
        self.admit(request_id, sequence, request)
    }

    /// Negotiate aggregate resources for one offered batch. Retain all newly
    /// granted resources in the executor, not in the returned report. Deferred
    /// and rejected rows retain no new reservation. Do not advance continuation.
    /// There may be only one outstanding preparation and no pending submission.
    ///
    /// # Errors
    /// An error faults the engine. Retain any uncertain preparation resources
    /// until abandonment or synchronization establishes safe retirement.
    fn prepare(&mut self, batch: &[BatchItem]) -> Result<BatchPreparation, ExecutionError>;

    /// Abandon the outstanding unsubmitted preparation, idempotently. Release
    /// only new reservations, never pre-existing sequence continuation.
    ///
    /// # Errors
    /// Failed retirement retains executor ownership for synchronization/retry.
    fn abandon_preparation(&mut self) -> Result<(), ExecutionError>;

    /// Consume the outstanding preparation by queueing its exact ready subset,
    /// in offered order. Copy/retain everything needed after this call;
    /// references to the borrowed batch must not escape it. Logical prefixes
    /// advance only after a matching successful completion is returned.
    ///
    /// # Errors
    /// A submission error faults the engine. Retain resources if completion of
    /// partially queued work is uncertain; never silently retry mutated state.
    fn submit(&mut self, batch: &[BatchItem]) -> Result<SubmissionId, ExecutionError>;

    /// Observe completion once, in batch order: exactly one completion per
    /// submitted row, in the order the rows were submitted. A prefill row may
    /// accept fewer inputs than its budget, but every row must advance by at
    /// least one input and stay inside the committed output budget. `None` means
    /// device work is still pending, not a settled row waiting for resources.
    /// Resource feasibility must be established before physical work; partial
    /// completion reporting is not a preparation or readiness protocol.
    ///
    /// # Errors
    /// A terminal device/completion error faults the engine. Ownership remains
    /// with the prepared model until safe release or teardown.
    fn poll(
        &mut self,
        submission: SubmissionId,
    ) -> Result<Option<Vec<StepCompletion>>, ExecutionError>;

    /// Free one completed sequence. Successful release must be idempotent.
    ///
    /// # Errors
    /// An unsuccessful release must retain enough ownership for a later retry.
    fn release(&mut self, sequence: SequenceId) -> Result<(), ExecutionError>;

    /// Settle outstanding preparation and establish completion of ALL queued
    /// work, including partial submissions and faulted batches. Used for explicit shutdown and defensive Drop.
    /// This may block; normal serving uses `poll`, not per-step synchronization.
    /// Shutdown may consume pending results to return resource leases; callers
    /// must not expect to resume polling those submissions after shutdown.
    ///
    /// # Errors
    /// On uncertain completion return an error and retain physical resources.
    fn synchronize(&mut self) -> Result<(), ExecutionError>;
}
