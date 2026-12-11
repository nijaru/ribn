//! Whole-step `ModelRunner` hardware boundary (`RankStepPlan`, `StepOutput`, `ParallelConfig`,
//! `Comm`), ragged-token native and multimodal-ready (`InputSpan`).

use serde::{Deserialize, Serialize};

use crate::error::Result;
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

/// Per-request top-k logprobs `(req_id, Vec<(token_id, logprob)>)`.
pub type RequestTopLogprobs = (u64, Vec<(u32, f32)>);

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
