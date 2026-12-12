//! Whole-step `ModelRunner` hardware boundary (`RankStepPlan`, `StepOutput`, `ParallelConfig`,
//! `Comm`), ragged-token native and multimodal-ready (`InputSpan`).

use serde::{Deserialize, Serialize};

use llguidance::toktrie::SimpleVob;

use crate::error::{Result, RibnError};
use crate::memory::{FenceId, PageId};
use crate::state::StateLayout;

/// Opaque handle to pre-computed multimodal embeddings (computed pre-admission outside the AR loop).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct EmbeddingHandle(pub u64);

/// Opaque handle referencing an active `llguidance` token mask for a step.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct GrammarMaskHandle(pub u64);

/// Prompt input span supporting both text tokens and pre-computed multimodal embeddings.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum InputSpan {
    Tokens(Vec<u32>),
    Embeddings {
        content_hash: u64,
        len: u32,
        handle: EmbeddingHandle,
    },
}

impl InputSpan {
    /// Number of sequence positions occupied by this span.
    #[must_use]
    pub fn len(&self) -> usize {
        match self {
            Self::Tokens(toks) => toks.len(),
            Self::Embeddings { len, .. } => *len as usize,
        }
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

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
fn sampling_candidates(
    logits: &[f32],
    softcap: Option<f32>,
    mask: Option<&SimpleVob>,
) -> Vec<(u32, f32)> {
    logits
        .iter()
        .enumerate()
        .filter(|(id, _)| mask.is_none_or(|m| m.is_allowed(*id as u32)))
        .map(|(id, &raw)| (id as u32, softcap_value(raw, softcap)))
        .filter(|(_, v)| v.is_finite())
        .collect()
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
    let mut candidates = sampling_candidates(logits, softcap, mask);
    if candidates.is_empty() {
        return None;
    }
    if params.temperature <= 0.0 {
        // Greedy: highest softcapped logit, lowest id on ties (scan order
        // is ascending id, strictly-greater comparison keeps the first).
        let mut best = candidates[0];
        for cand in &candidates[1..] {
            if cand.1 > best.1 {
                best = *cand;
            }
        }
        return Some(best.0);
    }
    // Stochastic: softmax over temperature-scaled logits in f64 (tiny
    // positive temperatures must not overflow), sorted by (-prob, id).
    let temperature = f64::from(params.temperature);
    let scaled: Vec<(u32, f64)> = candidates
        .drain(..)
        .map(|(id, v)| (id, f64::from(v) / temperature))
        .collect();
    let max = scaled
        .iter()
        .map(|(_, v)| *v)
        .fold(f64::NEG_INFINITY, f64::max);
    let mut probs: Vec<(u32, f64)> = scaled
        .into_iter()
        .map(|(id, v)| (id, (v - max).exp()))
        .collect();
    probs.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    if params.top_k > 0 && usize::try_from(params.top_k).unwrap_or(usize::MAX) < probs.len() {
        probs.truncate(params.top_k as usize);
    }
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
    let candidates = sampling_candidates(logits, softcap, mask);
    if candidates.is_empty() {
        return Vec::new();
    }
    let max = candidates
        .iter()
        .map(|(_, v)| *v)
        .fold(f32::NEG_INFINITY, f32::max);
    let sum: f32 = candidates.iter().map(|(_, v)| (v - max).exp()).sum();
    let log_denom = max + sum.ln();
    let mut entries: Vec<(u32, f32)> = candidates
        .into_iter()
        .map(|(id, v)| (id, v - log_denom))
        .collect();
    entries.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    entries.truncate(k);
    entries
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
    let candidates = sampling_candidates(logits, softcap, mask);
    let max = candidates
        .iter()
        .map(|(_, v)| *v)
        .fold(f32::NEG_INFINITY, f32::max);
    if !max.is_finite() {
        return None;
    }
    let sum: f32 = candidates.iter().map(|(_, v)| (v - max).exp()).sum();
    let log_denom = max + sum.ln();
    candidates
        .iter()
        .find(|(id, _)| *id == token_id)
        .map(|(_, v)| v - log_denom)
}

/// Per-sequence ragged execution descriptor within a [`RankStepPlan`].
#[derive(Clone, Debug, PartialEq)]
pub struct SeqStep {
    pub req_id: u64,
    /// Ragged token slice (`len >= 1`: prefill chunk, decode=1, or future MTP/draft K).
    pub token_ids: Vec<u32>,
    /// Starting sequence position for `token_ids[0]`.
    pub position_offset: u32,
    /// Flattened physical page table for this sequence's KV blocks.
    pub kv_page_tables: Vec<PageId>,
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

/// Whole-step execution plan for one data-parallel attention rank.
#[derive(Clone, Debug, PartialEq)]
pub struct RankStepPlan {
    pub step_id: u64,
    pub rank: u32,
    pub seqs: Vec<SeqStep>,
    /// Forced true for `--sync-step`, `llguidance`-constrained steps, or non-ping-pong recurrent slots.
    pub sync_barrier: bool,
}

impl RankStepPlan {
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

/// Parallelism topology configuration (`world_size == 1` in Milestone 1).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ParallelConfig {
    pub tp_size: u32,
    pub dp_attn_size: u32,
    pub ep_size: u32,
}

impl Default for ParallelConfig {
    fn default() -> Self {
        Self {
            tp_size: 1,
            dp_attn_size: 1,
            ep_size: 1,
        }
    }
}

impl ParallelConfig {
    #[must_use]
    pub const fn single_device() -> Self {
        Self {
            tp_size: 1,
            dp_attn_size: 1,
            ep_size: 1,
        }
    }

    #[must_use]
    pub const fn world_size(self) -> u32 {
        self.tp_size * self.dp_attn_size
    }
}

/// Collective communicator interface (no-op for `world_size == 1`; NCCL/NVLink P2P in Milestone 2).
pub trait Comm: Send + Sync {
    fn rank(&self) -> u32;
    fn world_size(&self) -> u32;
    fn all_reduce_sum_f32(&self, buf: &mut [f32]) -> Result<()>;
}

/// Single-device no-op communicator (`world_size = 1`).
#[derive(Clone, Copy, Debug, Default)]
pub struct LocalComm;

impl Comm for LocalComm {
    fn rank(&self) -> u32 {
        0
    }

    fn world_size(&self) -> u32 {
        1
    }

    fn all_reduce_sum_f32(&self, _buf: &mut [f32]) -> Result<()> {
        Ok(())
    }
}

/// Whole-step hardware execution boundary.
///
/// `ribn-core` never invokes per-op GPU kernels; it submits `&[RankStepPlan]` and receives
/// [`StepOutput`] + a [`FenceId`] for deferred page reclamation.
pub trait ModelRunner: Send + Sync {
    fn state_layout(&self) -> &StateLayout;
    fn parallel_config(&self) -> ParallelConfig;
    /// Length 1 for single-GPU or pure TP; length `dp_attn_size` for DP-Attn + EP.
    fn execute_step(&mut self, plans: &[RankStepPlan]) -> Result<StepOutput>;
    fn wait_fence(&self, fence_id: FenceId) -> Result<()>;
    /// Install the shared grammar-mask registry consulted for sequences
    /// carrying a `grammar_mask`. Runners that support constrained
    /// sampling consume masks here; a runner faced with a masked sequence
    /// but no installed registry (or no published mask for its handle)
    /// must fail the step closed rather than sample unconstrained.
    fn set_grammar_masks(&mut self, _masks: std::sync::Arc<crate::grammar::GrammarMaskRegistry>) {}
}
