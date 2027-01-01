//! Single-owner synchronous execution of ragged text steps.

use serde::{Deserialize, Serialize};

use llguidance::toktrie::SimpleVob;

use crate::error::{Result, RibnError};
use crate::memory::{FenceId, PageId};
use crate::state::StateLayout;

/// Opaque handle referencing an active `llguidance` token mask for a step.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct GrammarMaskHandle(pub u64);

/// Per-request sampling configuration.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SamplingParams {
    pub temperature: f32,
    pub top_p: f32,
    pub top_k: u32,
    pub seed: u64,
    pub max_tokens: u32,
    pub top_logprobs: Option<u8>,
}

impl Default for SamplingParams {
    fn default() -> Self {
        Self {
            temperature: 0.0,
            top_p: 1.0,
            top_k: 0,
            seed: 0,
            max_tokens: 64,
            top_logprobs: None,
        }
    }
}

impl SamplingParams {
    /// Validate the request before admission, not after sampling its first token.
    pub fn validate(&self, prompt_len: usize, max_model_len: u32) -> Result<()> {
        if prompt_len == 0 || self.max_tokens == 0 {
            return Err(RibnError::InvalidArgument(
                "prompt and max_tokens must be nonempty".into(),
            ));
        }
        if prompt_len.saturating_add(self.max_tokens as usize) > max_model_len as usize {
            return Err(RibnError::InvalidArgument(format!(
                "prompt ({prompt_len}) plus max_tokens ({}) exceeds max_model_len ({max_model_len})",
                self.max_tokens
            )));
        }
        if !self.temperature.is_finite() || self.temperature < 0.0 {
            return Err(RibnError::InvalidArgument(
                "temperature must be finite and >= 0".into(),
            ));
        }
        if !(0.0 < self.top_p && self.top_p <= 1.0) {
            return Err(RibnError::InvalidArgument("top_p must be in (0, 1]".into()));
        }
        if self.top_logprobs.is_some_and(|k| k > 20) {
            return Err(RibnError::InvalidArgument(
                "top_logprobs must be at most 20".into(),
            ));
        }
        Ok(())
    }

    /// True for pure greedy decoding (`temperature == 0`, `top_p == 1`,
    /// `top_k == 0`): eligible for the device argmax fast path.
    #[must_use]
    pub fn is_greedy(&self) -> bool {
        self.temperature == 0.0 && self.top_p >= 1.0 && self.top_k == 0
    }

    /// True when the runner must process logits host-side: stochastic
    /// sampling or requested logprobs. Grammar-constrained rows also need
    /// host processing, but that is signalled by `SeqStep::grammar_mask`.
    #[must_use]
    pub fn needs_host_sampling(&self) -> bool {
        !self.is_greedy() || self.top_logprobs.is_some()
    }
}

/// Deterministic uniform draw in `[0, 1)` for one (`seed`, absolute token
/// position): a splitmix64 finalizer over `seed + position * PHI`. The same
/// seed and position always draw the same value regardless of batch
/// composition or chunking (position is absolute), while neighbouring
/// positions decorrelate. Only the top 24 bits are used, so the result is
/// exactly representable in `f32`.
#[must_use]
pub fn sampling_uniform(seed: u64, position: u32) -> f32 {
    let mut z = seed.wrapping_add(u64::from(position).wrapping_mul(0x9E37_79B9_7F4A_7C15));
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^= z >> 31;
    ((z >> 40) as f32) / (1u64 << 24) as f32
}

fn softcap_value(v: f32, softcap: Option<f32>) -> f32 {
    match softcap {
        Some(cap) if cap > 0.0 => cap * (v / cap).tanh(),
        _ => v,
    }
}

/// Candidate `(token_id, softcapped_logit)` pairs for one row: mask filter
/// applied, non-finite logits excluded (matching `masked_greedy_argmax`).
fn sampling_candidates<'a>(
    logits: &'a [f32],
    softcap: Option<f32>,
    mask: Option<&'a SimpleVob>,
) -> impl Iterator<Item = (u32, f32)> + 'a {
    logits
        .iter()
        .enumerate()
        .filter(move |(id, _)| mask.is_none_or(|m| m.is_allowed(*id as u32)))
        .map(move |(id, &raw)| (id as u32, softcap_value(raw, softcap)))
        .filter(|(_, v)| v.is_finite())
}

/// Sample one token from a logit row.
///
/// Pipeline: softcap (matching the device greedy kernels) → mask filter →
/// greedy argmax when `temperature == 0` (lowest-id ties), otherwise
/// temperature scaling, softmax, top-k truncation, top-p (nucleus)
/// truncation keeping the token that crosses the cumulative threshold,
/// renormalisation, and a CDF walk at `uniform` (see [`sampling_uniform`]).
/// Returns `None` when no candidate token has a finite logit.
#[must_use]
pub fn sample_from_logits(
    logits: &[f32],
    softcap: Option<f32>,
    mask: Option<&SimpleVob>,
    params: &SamplingParams,
    uniform: f32,
) -> Option<u32> {
    pick(sampling_candidates(logits, softcap, mask), params, uniform)
}

fn pick(
    candidates: impl Iterator<Item = (u32, f32)>,
    params: &SamplingParams,
    uniform: f32,
) -> Option<u32> {
    if params.temperature <= 0.0 {
        // Ascending IDs: retain the first candidate on a tie, including signed zero.
        return candidates
            .reduce(|a, b| if b.1 > a.1 { b } else { a })
            .map(|(id, _)| id);
    }
    let temperature = f64::from(params.temperature);
    let mut probs: Vec<_> = candidates
        .map(|(id, v)| (id, f64::from(v) / temperature))
        .collect();
    let max = probs.iter().map(|(_, v)| *v).reduce(f64::max)?;
    for (_, v) in &mut probs {
        *v = (*v - max).exp();
    }
    let rank = |a: &(u32, f64), b: &(u32, f64)| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0));
    let k = params.top_k as usize;
    if k > 0 && k < probs.len() {
        probs.select_nth_unstable_by(k, rank);
        probs.truncate(k);
    }
    probs.sort_unstable_by(rank);
    if params.top_p < 1.0 {
        // Nucleus filter on normalised probabilities: keep the smallest
        // descending prefix whose cumulative mass reaches `top_p`
        // (always at least one token).
        let total: f64 = probs.iter().map(|(_, p)| p).sum();
        let mut acc = 0.0;
        let mut keep = probs.len();
        for (i, (_, p)) in probs.iter().enumerate() {
            acc += p / total;
            if acc >= f64::from(params.top_p) {
                keep = i + 1;
                break;
            }
        }
        probs.truncate(keep);
    }
    let total: f64 = probs.iter().map(|(_, p)| p).sum();
    let target = f64::from(uniform.clamp(0.0, 1.0)) * total;
    let mut acc = 0.0;
    for (id, p) in &probs {
        acc += p;
        if target < acc {
            return Some(*id);
        }
    }
    probs.last().map(|(id, _)| *id)
}

/// Top-k `(token_id, logprob)` entries for one row: log-softmax over the
/// softcapped candidate set (mask-filtered when a mask is given),
/// descending probability with lowest-id ties. Empty when `k == 0` or no
/// candidate has a finite logit. Temperature is deliberately not applied:
/// logprobs describe the model distribution, not the sampling proposal.
#[must_use]
pub fn top_logprobs_for_row(
    logits: &[f32],
    softcap: Option<f32>,
    mask: Option<&SimpleVob>,
    k: usize,
) -> Vec<(u32, f32)> {
    if k == 0 {
        return Vec::new();
    }
    let mut candidates: Vec<_> = sampling_candidates(logits, softcap, mask).collect();
    normalize(&mut candidates);
    ranked(candidates, k)
}

// Preserve vocabulary order for the sum, before any partial selection.
fn normalize(candidates: &mut [(u32, f32)]) {
    let max = candidates
        .iter()
        .map(|(_, v)| *v)
        .fold(f32::NEG_INFINITY, f32::max);
    let sum: f32 = candidates.iter().map(|(_, v)| (*v - max).exp()).sum();
    let log_denom = max + sum.ln();
    for (_, v) in candidates {
        *v -= log_denom;
    }
}

fn ranked(mut entries: Vec<(u32, f32)>, k: usize) -> Vec<(u32, f32)> {
    if k == 0 {
        return Vec::new();
    }
    let rank = |a: &(u32, f32), b: &(u32, f32)| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0));
    if k < entries.len() {
        entries.select_nth_unstable_by(k, rank);
        entries.truncate(k);
    }
    entries.sort_unstable_by(rank);
    // Do not retain a vocabulary-sized buffer in the delivery queue.
    entries.into_boxed_slice().into_vec()
}

/// Log-softmax logprob of one specific token within the softcapped,
/// mask-filtered candidate set (the same distribution
/// [`top_logprobs_for_row`] ranks). Returns `None` when the token is not a
/// finite-logit candidate (masked out, non-finite, or out of range).
#[must_use]
pub fn logprob_of_token(
    logits: &[f32],
    softcap: Option<f32>,
    mask: Option<&SimpleVob>,
    token_id: u32,
) -> Option<f32> {
    let mut candidates: Vec<_> = sampling_candidates(logits, softcap, mask).collect();
    normalize(&mut candidates);
    candidates
        .into_iter()
        .find(|(id, _)| *id == token_id)
        .map(|(_, lp)| lp)
}

/// Identity of a complete backend-owned continuation. Only the scheduler
/// constructs keys from the admitted request, never from client cache hints.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CheckpointKey {
    pub(crate) namespace: crate::PrefixNamespace,
    pub(crate) ids: Box<[u32]>,
}

impl CheckpointKey {
    #[must_use]
    pub fn width(&self) -> usize {
        self.ids.len()
    }
}

/// One fixed, separately budgeted snapshot, independent of the live grant.
#[derive(Clone, Copy)]
pub struct CheckpointView<'a> {
    pub width: usize,
    /// Fixed device payload reserved outside the arena, including before first save.
    pub device_bytes: usize,
    pub ready: Option<&'a std::sync::Arc<CheckpointKey>>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum CheckpointOp {
    Save(std::sync::Arc<CheckpointKey>),
    Restore(std::sync::Arc<CheckpointKey>),
}

/// Per-sequence ragged execution descriptor within a [`StepPlan`].
#[derive(Clone, Debug, PartialEq)]
pub struct SeqStep {
    pub checkpoint: Option<CheckpointOp>,
    pub req_id: u64,
    /// Ragged token slice (`len >= 1`: prefill chunk, decode=1, or future MTP/draft K).
    pub token_ids: Vec<u32>,
    /// Starting sequence position for `token_ids[0]`.
    pub position_offset: u32,
    /// Shared physical KV mapping at plan time. Does not pin pages after settlement.
    pub kv_page_tables: std::sync::Arc<Vec<PageId>>,
    /// Absolute byte-stream page table for compressed index entries.
    pub index_pages: Vec<PageId>,
    /// Physical pages backing this sequence's recurrent state slots.
    pub recurrent_pages: Vec<PageId>,
    /// Opaque handle for future Multi-LoRA adapter routing.
    pub adapter_id: Option<u32>,
    /// Optional grammar bitmask handle for `llguidance`-constrained decoding.
    pub grammar_mask: Option<GrammarMaskHandle>,
    /// Sampling parameters applied to the emitting logit position(s) of this sequence.
    pub sampling: SamplingParams,
    /// True if this step should emit a sampled token (false for intermediate chunked prefill).
    pub emit_token: bool,
}

impl SeqStep {
    /// Sample one compact emitting row on the host. Grammar, absolute position
    /// and untempered logprob semantics must agree across all runners.
    pub fn sample_host(
        &self,
        logits: &[f32],
        softcap: Option<f32>,
        registry: Option<&crate::grammar::GrammarMaskRegistry>,
    ) -> Result<(u32, Option<TokenLogprobs>)> {
        let mask = self
            .grammar_mask
            .map(|handle| {
                registry.and_then(|r| r.get(handle)).ok_or_else(|| {
                    RibnError::Execution(format!(
                        "no grammar mask published for handle {}",
                        handle.0
                    ))
                })
            })
            .transpose()?;
        let position = self.position_offset + self.token_ids.len() as u32;
        let uniform = sampling_uniform(self.sampling.seed, position);
        let candidates = sampling_candidates(logits, softcap, mask.as_deref());
        let empty = || RibnError::Execution("no finite logit available to sample".into());
        let Some(k) = self.sampling.top_logprobs else {
            return Ok((
                pick(candidates, &self.sampling, uniform).ok_or_else(empty)?,
                None,
            ));
        };
        let mut entries: Vec<_> = candidates.collect();
        let token = pick(entries.iter().copied(), &self.sampling, uniform).ok_or_else(empty)?;
        normalize(&mut entries);
        let index = entries
            .binary_search_by_key(&token, |(id, _)| *id)
            .expect("pick returns a candidate");
        let sampled_logprob = entries[index].1;
        Ok((
            token,
            Some(TokenLogprobs {
                sampled_logprob,
                top: ranked(entries, usize::from(k)),
            }),
        ))
    }
}

/// One ragged execution batch, independent of physical lowering.
#[derive(Clone, Debug, PartialEq)]
pub struct StepPlan {
    pub step_id: u64,
    pub seqs: Vec<SeqStep>,
}

impl StepPlan {
    /// Total ragged tokens across all sequences in this plan.
    #[must_use]
    pub fn total_tokens(&self) -> usize {
        self.seqs.iter().map(|s| s.token_ids.len()).sum()
    }
}

/// Logprob report for one emitted token: the sampled token's logprob plus
/// the top-k alternatives `(token_id, logprob)` in descending probability
/// order (possibly empty when only the sampled logprob was requested).
#[derive(Clone, Debug, PartialEq)]
pub struct TokenLogprobs {
    pub sampled_logprob: f32,
    pub top: Vec<(u32, f32)>,
}

/// Per-request logprobs `(req_id, report)` for one emitted token.
pub type RequestTopLogprobs = (u64, TokenLogprobs);

/// Whole-step output returned by [`ModelRunner::execute_step`].
#[derive(Clone, Debug, PartialEq)]
pub struct StepOutput {
    pub step_id: u64,
    /// Hardware completion fence passed to `PageArena::retire_fence`.
    pub fence_id: FenceId,
    /// `(req_id, accepted_or_sampled_tokens)` for emitting sequences.
    pub sampled_tokens: Vec<(u64, Vec<u32>)>,
    /// Optional per-request top-k logprobs `(token_id, logprob)` for verification / API output.
    pub top_logprobs: Option<Vec<RequestTopLogprobs>>,
}

/// A prepared model is exclusively owned by one worker. Successful return
/// means all reads and writes for this step are complete. No other operation
/// may reuse plan storage on failure: the owner must stop and drop the runner.
/// An asynchronous backend needs a different completion contract.
/// Runners prepared in place may borrow worker-owned storage or hold
/// thread-affine handles. Require `Send` only when transferring a runner.
pub trait ModelRunner {
    /// A published snapshot remains valid through the next synchronous step.
    fn checkpoint(&self) -> Option<CheckpointView<'_>> {
        None
    }
    /// Reject serving configurations that can plan work outside this
    /// runner's prepared shapes or physical state before publishing readiness.
    fn validate_binding(
        &self,
        _config: &crate::SchedulerConfig,
        _arena: &crate::PageArena,
        _tokenizer: &dyn crate::TokenizerBridge,
    ) -> Result<()> {
        Ok(())
    }
    fn state_layout(&self) -> &StateLayout;
    fn execute_step(&mut self, plan: &StepPlan) -> Result<StepOutput>;
    /// Forget request-private bindings after the last successful synchronous
    /// step, before reuse. Serving calls this once per entered request on a
    /// healthy worker, never as recovery from an execution or settlement fault.
    /// Preserve published checkpoints. This is not a completion fence.
    fn retire_request(&mut self, _req_id: u64) {}
    /// Install the shared grammar-mask registry consulted for sequences
    /// carrying a `grammar_mask`. Runners that support constrained
    /// sampling consume masks here; a runner faced with a masked sequence
    /// but no installed registry (or no published mask for its handle)
    /// must fail the step closed rather than sample unconstrained.
    fn set_grammar_masks(&mut self, _masks: std::sync::Arc<crate::grammar::GrammarMaskRegistry>) {}
}
