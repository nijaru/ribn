//! Single-worker LPM + aging chunked-prefill scheduler with salted `RadixCache`,
//! cancellation cleanup, fail-fast capacity validation, and fence-gated page reclamation.

use std::collections::{HashMap, VecDeque};

use serde::{Deserialize, Serialize};
use std::sync::Arc;

use crate::error::{Result, RibnError};
use crate::memory::{FenceId, PageArena, PageId};
use crate::radix::{InsertOutcome, PrefixMatch, PrefixNamespace, RadixCache, RadixNodeId};
use crate::runner::{CheckpointKey, CheckpointOp, CheckpointView};
use crate::runner::{
    GrammarMaskHandle, SamplingParams, SeqStep, StepOutput, StepPlan, TokenLogprobs,
};
use crate::state::{IndexLayout, RecurrentPool, StateLayout};

/// Unique request identifier managed by the scheduler.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct RequestId(pub u64);

/// Terminal completion reason for a request.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum FinishReason {
    Eos,
    Length,
    Stop,
    Cancelled,
}

/// Request submission payload accepted by [`Scheduler::enqueue`].
#[derive(Clone, Debug)]
pub struct RequestSpec {
    pub req_id: RequestId,
    pub namespace: PrefixNamespace,
    pub prompt: Vec<u32>,
    pub sampling: SamplingParams,
    pub eos_token_ids: Vec<u32>,
    pub grammar_mask: Option<GrammarMaskHandle>,
}

/// Scheduler configuration validated fail-fast against the [`PageArena`] and [`StateLayout`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SchedulerConfig {
    /// Strict token budget per step (`sum(seq.token_count) <= max_tokens_per_step`).
    pub max_tokens_per_step: usize,
    /// Maximum concurrent running sequences.
    pub max_concurrency: usize,
    /// Maximum total sequence length (prompt + generated tokens).
    pub max_model_len: u32,
    /// Waiting steps after which a waiting request receives anti-starvation priority boost.
    pub max_wait_steps: u64,
    /// When > 0, cap total prefill tokens scheduled in a step that also
    /// carries decode tokens (decode-protective chunking): prefill work
    /// otherwise stretches the step every decode in it must wait out,
    /// trading ITL for TTFT. Steps without decodes keep the full budget.
    /// 0 disables the cap.
    #[serde(default)]
    pub prefill_cap_when_decoding: usize,
    /// Fixed per-request prefill width, independent of the aggregate step
    /// budget. Defer a chunk (including a shorter final tail) rather than
    /// shrinking it to fit a peer. None allows elastic chunking.
    #[serde(default)]
    pub fixed_prefill_chunk: Option<std::num::NonZeroUsize>,
}

impl Default for SchedulerConfig {
    fn default() -> Self {
        Self {
            max_tokens_per_step: 2048,
            max_concurrency: 64,
            max_model_len: 8192,
            max_wait_steps: 16,
            prefill_cap_when_decoding: 0,
            fixed_prefill_chunk: None,
        }
    }
}

/// Startup feasibility summary emitted when checking memory budgets.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CapacityReport {
    pub total_pages: usize,
    pub pages_per_max_seq: usize,
    pub max_feasible_concurrency_at_model_len: usize,
    pub max_feasible_model_len_at_concurrency_1: u32,
}

/// Per-request event emitted by [`Scheduler::complete_step`] or [`Scheduler::cancel_request`].
#[derive(Clone, Debug, PartialEq)]
pub enum StepEvent {
    Token {
        req_id: RequestId,
        token_id: u32,
        logprobs: Option<TokenLogprobs>,
    },
    Finished {
        req_id: RequestId,
        reason: FinishReason,
        prompt_tokens: usize,
        generated_tokens: usize,
    },
}

struct WaitingRequest {
    spec: RequestSpec,
    enqueued_step: u64,
}

struct RunningRequest {
    spec: RequestSpec,
    all_tokens: Vec<u32>,
    prompt_len: usize,
    generated_tokens: usize,
    /// Number of tokens whose KV/recurrent state is already computed in device pages.
    computed_tokens: usize,
    /// Admission hit, charged once when the first slice settles. Unlike
    /// `cached_prefix_tokens` this never includes newly published blocks.
    pending_reuse: usize,
    /// Number of prefix tokens currently backed by pinned `RadixCache` nodes.
    cached_prefix_tokens: usize,
    /// Pinned `RadixCache` node chain covering `[0..cached_prefix_tokens]`.
    pinned_nodes: Vec<RadixNodeId>,
    /// Uncached KV blocks owned exclusively by this request (covering `[cached_prefix_tokens..]`).
    owned_kv_blocks: VecDeque<Vec<PageId>>,
    kv_pages: Arc<Vec<PageId>>,
    index_pages: Vec<PageId>,
    lane_start: Option<u32>,
    /// Pages backing this request's recurrent slots.
    recurrent_pages: Vec<PageId>,
}

impl RunningRequest {
    fn is_decoding(&self) -> bool {
        self.computed_tokens >= self.all_tokens.len().saturating_sub(1) && self.generated_tokens > 0
            || (self.computed_tokens == self.all_tokens.len() && !self.all_tokens.is_empty())
    }

    fn total_kv_blocks_allocated(&self) -> usize {
        self.pinned_nodes.len() + self.owned_kv_blocks.len()
    }

    fn push_owned_block(&mut self, pages: Vec<PageId>) {
        Arc::make_mut(&mut self.kv_pages).extend_from_slice(&pages);
        self.owned_kv_blocks.push_back(pages);
    }
}

/// Plan-order join scratch. Keep indices only: failed receipts cannot retain
/// runner payloads, and cancellation may shift running positions between attempts.
#[derive(Default, Clone, Copy)]
struct CompletionRow {
    running: Option<usize>,
    sample: Option<usize>,
    logprob: Option<usize>,
}

#[derive(Default)]
struct CompletionIndex {
    by_id: HashMap<u64, usize>,
    rows: Vec<CompletionRow>,
}

/// Cumulative logical input counts for successfully settled, surviving rows.
/// Counts tokens, not device operations or generated output.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SettledInputs {
    /// Prompt slices evaluated by the runner.
    pub prefill: u64,
    /// Continuation inputs following an emitted token.
    pub decode: u64,
    /// Prompt tokens skipped on first settlement via radix or checkpoint reuse.
    pub reused: u64,
}

/// Deterministic, single-worker LPM + aging chunked-prefill scheduler.
pub struct Scheduler {
    config: SchedulerConfig,
    layout: StateLayout,
    arena: PageArena,
    pages_per_block: usize,
    cacheable: bool,
    recurrent_pool: RecurrentPool,
    index: Option<IndexLayout>,
    lane_pages: usize,
    recycled_lanes: Vec<u32>,
    radix: RadixCache,
    waiting: Vec<WaitingRequest>,
    running: Vec<RunningRequest>,
    in_flight_plan: Option<Arc<StepPlan>>,
    completion: CompletionIndex,
    settled_inputs: SettledInputs,
    step_id: u64,
    last_fence: FenceId,
}

impl Scheduler {
    /// Validate `config` fail-fast against `arena` and `layout`, returning a ready [`Scheduler`]
    /// or an error stating the exact maximum feasible `max_model_len` and `max_concurrency`.
    pub fn new(config: SchedulerConfig, layout: StateLayout, arena: PageArena) -> Result<Self> {
        if config.max_tokens_per_step == 0 {
            return Err(RibnError::InvalidConfig(
                "max_tokens_per_step must be > 0".into(),
            ));
        }
        if let Some(chunk) = config.fixed_prefill_chunk
            && (chunk.get() > config.max_tokens_per_step
                || (config.prefill_cap_when_decoding != 0
                    && chunk.get() > config.prefill_cap_when_decoding))
        {
            return Err(RibnError::InvalidConfig(
                "fixed prefill chunk exceeds the step or mixed prefill budget".into(),
            ));
        }
        if config.max_concurrency == 0 {
            return Err(RibnError::InvalidConfig(
                "max_concurrency must be > 0".into(),
            ));
        }
        if config.max_model_len == 0 {
            return Err(RibnError::InvalidConfig("max_model_len must be > 0".into()));
        }
        let index = layout.index_layout()?;
        if index.is_some() && arena.free_pages() != arena.total_pages as usize {
            return Err(RibnError::InvalidConfig(
                "indexed layouts require an initially free arena".into(),
            ));
        }

        let report = Self::capacity_report(&layout, &arena, config.max_model_len);
        if report.max_feasible_concurrency_at_model_len == 0 {
            return Err(RibnError::CapacityExceeded(format!(
                "impossible VRAM budget for max_model_len={} (needs {} pages, arena has {} pages): \
                 max_feasible_model_len={} at max_concurrency=1",
                config.max_model_len,
                report.pages_per_max_seq,
                report.total_pages,
                report.max_feasible_model_len_at_concurrency_1
            )));
        }
        if config.max_concurrency > report.max_feasible_concurrency_at_model_len {
            return Err(RibnError::CapacityExceeded(format!(
                "impossible VRAM budget for max_concurrency={} at max_model_len={}: \
                 max_feasible_concurrency={}, max_feasible_model_len={} (at concurrency=1)",
                config.max_concurrency,
                config.max_model_len,
                report.max_feasible_concurrency_at_model_len,
                report.max_feasible_model_len_at_concurrency_1
            )));
        }

        let page_size = arena.page_size_bytes;
        let groups = layout.kv_groups(page_size);
        let pages_per_block = groups.iter().map(|g| g.pages_per_block).sum();
        // A prefix is reusable only if it restores the entire model state.
        let cacheable = index.is_none()
            && !groups.is_empty()
            && !layout.has_recurrent_slots()
            && groups.iter().all(|g| g.prefix_cacheable);
        let recurrent_pool = RecurrentPool::new(&layout, page_size);
        let radix = RadixCache::new(layout.kv_block_tokens)?;

        Ok(Self {
            config,
            layout,
            arena,
            pages_per_block,
            cacheable,
            recurrent_pool,
            index,
            lane_pages: report.pages_per_max_seq,
            recycled_lanes: Vec::new(),
            radix,
            waiting: Vec::new(),
            running: Vec::new(),
            in_flight_plan: None,
            completion: CompletionIndex::default(),
            settled_inputs: SettledInputs::default(),
            step_id: 0,
            last_fence: FenceId(0),
        })
    }

    /// Compute the exact capacity envelope of `arena` for `layout`.
    #[must_use]
    pub fn capacity_report(
        layout: &StateLayout,
        arena: &PageArena,
        requested_max_model_len: u32,
    ) -> CapacityReport {
        let total_pages = arena.total_pages as usize;
        let page_size = arena.page_size_bytes;
        let pages_per_max_seq = layout.pages_for_sequence(requested_max_model_len, page_size);
        let max_feasible_concurrency_at_model_len = total_pages
            .checked_div(pages_per_max_seq)
            .unwrap_or(usize::MAX);

        // Binary-search exact maximum feasible model length at concurrency = 1.
        let mut lo = 0u32;
        let mut hi = u32::MAX;
        while lo < hi {
            let mid = lo + (hi - lo).div_ceil(2);
            if layout.pages_for_sequence(mid, page_size) <= total_pages {
                lo = mid;
            } else {
                hi = mid - 1;
            }
        }

        CapacityReport {
            total_pages,
            pages_per_max_seq,
            max_feasible_concurrency_at_model_len,
            max_feasible_model_len_at_concurrency_1: lo,
        }
    }

    #[must_use]
    pub fn arena(&self) -> &PageArena {
        &self.arena
    }

    #[must_use]
    pub fn radix(&self) -> &RadixCache {
        &self.radix
    }

    #[must_use]
    pub fn waiting_len(&self) -> usize {
        self.waiting.len()
    }

    #[must_use]
    pub const fn settled_inputs(&self) -> SettledInputs {
        self.settled_inputs
    }

    #[must_use]
    pub fn running_len(&self) -> usize {
        self.running.len()
    }

    /// Admission owns one token history. An ID stays reserved through settlement,
    /// including when its planned row was cancelled before execution.
    pub fn enqueue(&mut self, spec: RequestSpec) -> Result<()> {
        if self.waiting.iter().any(|r| r.spec.req_id == spec.req_id)
            || self.running.iter().any(|r| r.spec.req_id == spec.req_id)
            || self
                .in_flight_plan
                .as_ref()
                .is_some_and(|p| p.seqs.iter().any(|s| s.req_id == spec.req_id.0))
        {
            return Err(RibnError::InvalidArgument("duplicate request id".into()));
        }
        spec.sampling
            .validate(spec.prompt.len(), self.config.max_model_len)?;
        self.waiting.push(WaitingRequest {
            spec,
            enqueued_step: self.step_id,
        });
        Ok(())
    }

    /// Cancel a waiting or running request and reclaim all of its owned/pinned pages via
    /// fence-gated deferred reclamation.
    pub fn cancel_request(&mut self, req_id: RequestId) -> Result<Option<StepEvent>> {
        if let Some(pos) = self.waiting.iter().position(|r| r.spec.req_id == req_id) {
            let req = self.waiting.remove(pos);
            return Ok(Some(StepEvent::Finished {
                req_id,
                reason: FinishReason::Cancelled,
                prompt_tokens: req.spec.prompt.len(),
                generated_tokens: 0,
            }));
        }
        if let Some(pos) = self.running.iter().position(|r| r.spec.req_id == req_id) {
            let req = self.running.remove(pos);
            let prompt_tokens = req.prompt_len;
            let generated_tokens = req.generated_tokens;
            self.release_running_resources(req, self.last_fence)?;
            return Ok(Some(StepEvent::Finished {
                req_id,
                reason: FinishReason::Cancelled,
                prompt_tokens,
                generated_tokens,
            }));
        }
        Ok(None)
    }

    /// Explicitly evict all unpinned cached prefix pages into `PageArena` (useful for shutdown or
    /// memory conservation verification).
    pub fn flush_unpinned_prefix_cache(&mut self) -> Result<usize> {
        let evicted = self.radix.evict_lru_pages(usize::MAX);
        let count = evicted.len();
        if !evicted.is_empty() {
            self.arena.free_deferred(self.last_fence, evicted)?;
        }
        Ok(count)
    }

    /// Build the next [`StepPlan`] enforcing decode priority, strict `max_tokens_per_step`
    /// chunked-prefill budgeting, salted LPM + aging admission, and unpinned prefix eviction.
    pub fn plan_step(&mut self) -> Result<Option<Arc<StepPlan>>> {
        self.plan_with_checkpoint(None)
    }

    /// Only a fixed-chunk recurrent runner with one live grant can offer a
    /// snapshot. It cannot be combined with radix or separate index pages.
    pub fn plan_with_checkpoint(
        &mut self,
        checkpoint: Option<CheckpointView<'_>>,
    ) -> Result<Option<Arc<StepPlan>>> {
        if let Some(view) = checkpoint
            && (self.config.max_concurrency != 1
                || self.index.is_some()
                || self.pages_per_block != 0
                || !self.layout.has_recurrent_slots()
                || self.config.fixed_prefill_chunk.is_none_or(|chunk| {
                    view.width <= chunk.get() || !view.width.is_multiple_of(chunk.get())
                })
                || view.width >= self.config.max_model_len as usize
                || view.ready.is_some_and(|key| key.ids.len() != view.width))
        {
            return Err(RibnError::InvalidConfig(
                "incompatible prefix checkpoint".into(),
            ));
        }
        if self.in_flight_plan.is_some() {
            return Err(RibnError::Execution(
                "cannot plan a new step before completing the previous in-flight step".into(),
            ));
        }

        self.step_id += 1;
        let current_step = self.step_id;
        let mut remaining_budget = self.config.max_tokens_per_step;
        let mut seqs: Vec<SeqStep> = Vec::new();
        self.schedule_running_decodes(&mut remaining_budget, &mut seqs)?;
        if !seqs.is_empty() && self.config.prefill_cap_when_decoding > 0 {
            remaining_budget = remaining_budget.min(self.config.prefill_cap_when_decoding);
        }
        self.schedule_running_prefills(&mut remaining_budget, &mut seqs)?;
        self.admit_waiting_requests(
            current_step,
            &mut remaining_budget,
            &mut seqs,
            checkpoint.and_then(|c| c.ready),
        )?;
        if let (Some(view), [seq]) = (checkpoint, seqs.as_mut_slice())
            && !seq.emit_token
            && seq.position_offset as usize + seq.token_ids.len() == view.width
        {
            let req = &self.running[0];
            seq.checkpoint = Some(CheckpointOp::Save(Arc::new(CheckpointKey {
                namespace: req.spec.namespace,
                ids: req.all_tokens[..view.width].into(),
            })));
        }

        if seqs.is_empty() {
            return Ok(None);
        }

        let plan = StepPlan {
            step_id: current_step,
            seqs,
        };
        debug_assert!(plan.total_tokens() <= self.config.max_tokens_per_step);
        let plan = Arc::new(plan);
        self.in_flight_plan = Some(Arc::clone(&plan));
        Ok(Some(plan))
    }

    fn schedule_running_decodes(
        &mut self,
        remaining_budget: &mut usize,
        seqs: &mut Vec<SeqStep>,
    ) -> Result<()> {
        for idx in 0..self.running.len() {
            if *remaining_budget == 0 {
                break;
            }
            if !self.running[idx].is_decoding() {
                continue;
            }
            self.grow_request(idx, 1)?;
            let req = &self.running[idx];
            let pos = req.computed_tokens as u32;
            let token_id = *req.all_tokens.last().expect("running req has tokens");
            seqs.push(SeqStep {
                req_id: req.spec.req_id.0,
                checkpoint: None,
                token_ids: vec![token_id],
                position_offset: pos,
                kv_page_tables: Arc::clone(&req.kv_pages),
                index_pages: req.index_pages.clone(),
                recurrent_pages: req.recurrent_pages.clone(),
                adapter_id: req.spec.namespace.adapter_id,
                grammar_mask: req.spec.grammar_mask,
                sampling: req.spec.sampling.clone(),
                emit_token: true,
            });
            *remaining_budget -= 1;
        }
        Ok(())
    }

    fn prefill_chunk(&self, pending: usize, budget: usize) -> Option<usize> {
        let Some(width) = self.config.fixed_prefill_chunk else {
            return Some(pending.min(budget));
        };
        let chunk = pending.min(width.get());
        (chunk <= budget).then_some(chunk)
    }

    fn schedule_running_prefills(
        &mut self,
        remaining_budget: &mut usize,
        seqs: &mut Vec<SeqStep>,
    ) -> Result<()> {
        for r_idx in 0..self.running.len() {
            if *remaining_budget == 0 {
                break;
            }
            if self.running[r_idx].is_decoding() {
                continue;
            }
            let uncomputed = self.running[r_idx]
                .all_tokens
                .len()
                .saturating_sub(self.running[r_idx].computed_tokens);
            if uncomputed == 0 {
                continue;
            }
            let Some(chunk) = self.prefill_chunk(uncomputed, *remaining_budget) else {
                // Do not let a new admission repeatedly displace this chunk.
                *remaining_budget = 0;
                break;
            };
            self.grow_request(r_idx, chunk)?;
            let req = &self.running[r_idx];
            let start = req.computed_tokens;
            let end = start + chunk;
            let emit_token = end == req.all_tokens.len();
            seqs.push(SeqStep {
                req_id: req.spec.req_id.0,
                checkpoint: None,
                token_ids: req.all_tokens[start..end].to_vec(),
                position_offset: start as u32,
                kv_page_tables: Arc::clone(&req.kv_pages),
                index_pages: req.index_pages.clone(),
                recurrent_pages: req.recurrent_pages.clone(),
                adapter_id: req.spec.namespace.adapter_id,
                grammar_mask: req.spec.grammar_mask,
                sampling: req.spec.sampling.clone(),
                emit_token,
            });
            *remaining_budget -= chunk;
        }
        Ok(())
    }

    fn admit_waiting_requests(
        &mut self,
        current_step: u64,
        remaining_budget: &mut usize,
        seqs: &mut Vec<SeqStep>,
        ready: Option<&Arc<CheckpointKey>>,
    ) -> Result<()> {
        while *remaining_budget > 0
            && self.running.len() < self.config.max_concurrency
            && !self.waiting.is_empty()
        {
            let best_wait_idx = self.pick_next_waiting(current_step);
            let candidate = &self.waiting[best_wait_idx];
            let restore = ready.filter(|key| {
                key.namespace == candidate.spec.namespace
                    && candidate.spec.prompt.len() > key.ids.len()
                    && candidate.spec.prompt.starts_with(&key.ids)
            });
            let prefix = if self.cacheable {
                self.radix
                    .match_prefix(candidate.spec.namespace, &candidate.spec.prompt, true)
            } else {
                PrefixMatch {
                    nodes: Vec::new(),
                    matched_tokens: restore.map_or(0, |key| key.ids.len()),
                    pages: Vec::new(),
                }
            };
            let uncached_tokens = candidate.spec.prompt.len() - prefix.matched_tokens;
            let Some(chunk) = self.prefill_chunk(uncached_tokens, *remaining_budget) else {
                break;
            };
            let total_after_chunk = prefix.matched_tokens + chunk;
            let lane_start = self.index.map(|_| {
                self.recycled_lanes
                    .last()
                    .copied()
                    .unwrap_or_else(|| (self.running.len() * self.lane_pages) as u32)
            });
            self.radix.pin_nodes(&prefix.nodes)?;
            let WaitingRequest {
                spec,
                enqueued_step,
            } = self.waiting.remove(best_wait_idx);
            let mut running_req = RunningRequest {
                spec,
                all_tokens: Vec::new(),
                prompt_len: 0,
                generated_tokens: 0,
                computed_tokens: prefix.matched_tokens,
                pending_reuse: prefix.matched_tokens,
                cached_prefix_tokens: prefix.matched_tokens,
                kv_pages: Arc::new(Vec::with_capacity(
                    total_after_chunk.div_ceil(self.layout.kv_block_tokens as usize)
                        * self.pages_per_block,
                )),
                pinned_nodes: prefix.nodes,
                owned_kv_blocks: VecDeque::new(),
                recurrent_pages: Vec::new(),
                lane_start,
                index_pages: Vec::new(),
            };
            for &node in &running_req.pinned_nodes {
                Arc::make_mut(&mut running_req.kv_pages)
                    .extend_from_slice(self.radix.node_pages(node).expect("pinned prefix"));
            }
            if let Err(err) = self.reserve_state(&mut running_req, total_after_chunk) {
                self.radix.unpin_nodes(&running_req.pinned_nodes)?;
                self.waiting.insert(
                    best_wait_idx,
                    WaitingRequest {
                        spec: running_req.spec,
                        enqueued_step,
                    },
                );
                return Err(err);
            }
            if lane_start.is_some() {
                self.recycled_lanes.pop();
            }
            running_req.all_tokens = std::mem::take(&mut running_req.spec.prompt);
            running_req.prompt_len = running_req.all_tokens.len();

            let start = running_req.computed_tokens;
            let end = start + chunk;
            let emit_token = end == running_req.all_tokens.len();
            seqs.push(SeqStep {
                req_id: running_req.spec.req_id.0,
                checkpoint: restore.map(|key| CheckpointOp::Restore(Arc::clone(key))),
                token_ids: running_req.all_tokens[start..end].to_vec(),
                position_offset: start as u32,
                kv_page_tables: Arc::clone(&running_req.kv_pages),
                index_pages: running_req.index_pages.clone(),
                recurrent_pages: running_req.recurrent_pages.clone(),
                adapter_id: running_req.spec.namespace.adapter_id,
                grammar_mask: running_req.spec.grammar_mask,
                sampling: running_req.spec.sampling.clone(),
                emit_token,
            });
            self.running.push(running_req);
            *remaining_budget -= chunk;
        }
        Ok(())
    }

    /// Settle an in-flight step whose every planned sequence was cancelled after
    /// planning (e.g. grammar abort in `validate_step_grammars`): the caller must
    /// guarantee the step was not executed. Clears the in-flight plan without
    /// advancing committed progress or the fence; the sequences' pages were already
    /// reclaimed by the individual cancellations. Errors when any planned
    /// sequence is still running, so a live step can never be silently dropped.
    pub fn abandon_in_flight_step(&mut self) -> Result<()> {
        let plan = self.in_flight_plan.as_ref().ok_or_else(|| {
            RibnError::Execution("abandon_in_flight_step called with no in-flight step".into())
        })?;
        if plan
            .seqs
            .iter()
            .any(|s| self.running.iter().any(|r| r.spec.req_id.0 == s.req_id))
        {
            return Err(RibnError::Execution(
                "cannot abandon in-flight step with sequences still running".into(),
            ));
        }
        self.in_flight_plan = None;
        Ok(())
    }

    /// Index and validate all rows before advancing any request or fence.
    /// Cancelled sequences may be absent or present in the runner output.
    fn validate_receipt(
        index: &mut CompletionIndex,
        running: &[RunningRequest],
        plan: &StepPlan,
        output: &StepOutput,
    ) -> Result<()> {
        index.by_id.clear();
        index.rows.clear();
        for seq in &plan.seqs {
            index.by_id.insert(seq.req_id, index.rows.len());
            index.rows.push(CompletionRow::default());
        }
        for (pos, req) in running.iter().enumerate() {
            if let Some(&i) = index.by_id.get(&req.spec.req_id.0) {
                index.rows[i].running = Some(pos);
            }
        }

        let expect_row = |seq: &SeqStep| seq.emit_token && !seq.token_ids.is_empty();
        for (j, (req_id, tokens)) in output.sampled_tokens.iter().enumerate() {
            let Some(&i) = index.by_id.get(req_id) else {
                return Err(RibnError::Execution(format!(
                    "unexpected completion row for request {req_id} not in plan {}",
                    plan.step_id
                )));
            };
            let row = &mut index.rows[i];
            if row.sample.replace(j).is_some() {
                return Err(RibnError::Execution(format!(
                    "duplicate completion row for request {req_id}"
                )));
            }
            if row.running.is_some() && !expect_row(&plan.seqs[i]) {
                return Err(RibnError::Execution(format!(
                    "unexpected completion row for non-emitting request {req_id}"
                )));
            }
            if tokens.len() > 1 {
                return Err(RibnError::Execution(
                    "expected one sampled token per emitting sequence".into(),
                ));
            }
            if tokens.is_empty() && row.running.is_some() {
                return Err(RibnError::Execution(format!(
                    "malformed completion row for request {req_id}: empty token list"
                )));
            }
        }
        if let Some(rows) = &output.top_logprobs {
            for (j, (req_id, lps)) in rows.iter().enumerate() {
                let Some(&i) = index.by_id.get(req_id) else {
                    return Err(RibnError::Execution(format!(
                        "unexpected logprob row for request {req_id} not in plan {}",
                        plan.step_id
                    )));
                };
                let row = &mut index.rows[i];
                if row.logprob.replace(j).is_some() {
                    return Err(RibnError::Execution(format!(
                        "duplicate logprob row for request {req_id}"
                    )));
                }
                let seq = &plan.seqs[i];
                if seq
                    .sampling
                    .top_logprobs
                    .is_none_or(|k| lps.top.len() > usize::from(k))
                    || !lps.sampled_logprob.is_finite()
                    || lps.top.iter().any(|(_, lp)| !lp.is_finite())
                {
                    return Err(RibnError::Execution(format!(
                        "invalid logprob report for request {req_id}"
                    )));
                }
                if row.running.is_some() && !expect_row(seq) {
                    return Err(RibnError::Execution(format!(
                        "unexpected logprob row for non-emitting request {req_id}"
                    )));
                }
            }
        }
        for (seq, row) in plan.seqs.iter().zip(&index.rows) {
            if row.running.is_none() || !expect_row(seq) {
                continue;
            }
            if row.sample.is_none() {
                return Err(RibnError::Execution(format!(
                    "missing completion row for emitting request {}",
                    seq.req_id
                )));
            }
            if seq.sampling.top_logprobs.is_some() && row.logprob.is_none() {
                return Err(RibnError::Execution(format!(
                    "missing logprob report for request {}",
                    seq.req_id
                )));
            }
        }
        Ok(())
    }

    fn publish_blocks(&mut self, pos: usize, fence: FenceId) -> Result<()> {
        let block_tokens = self.layout.kv_block_tokens as usize;
        // Promote any newly completed full owned KV blocks into the salted RadixCache.
        while self.cacheable
            && self.running[pos].computed_tokens
                >= self.running[pos].cached_prefix_tokens + block_tokens
            && !self.running[pos].owned_kv_blocks.is_empty()
        {
            let start = self.running[pos].cached_prefix_tokens;
            let block_toks = self.running[pos].all_tokens[start..start + block_tokens].to_vec();
            let pages = self.running[pos]
                .owned_kv_blocks
                .pop_front()
                .expect("checked owned block");
            let parent = self.running[pos].pinned_nodes.last().copied();
            let ns = self.running[pos].spec.namespace;

            match self.radix.insert_block(ns, parent, block_toks, pages)? {
                InsertOutcome::Inserted { node_id } => {
                    self.running[pos].pinned_nodes.push(node_id);
                }
                InsertOutcome::Deduplicated {
                    node_id,
                    duplicate_pages,
                } => {
                    let req = &mut self.running[pos];
                    let offset = req.pinned_nodes.len() * self.pages_per_block;
                    Arc::make_mut(&mut req.kv_pages)[offset..offset + self.pages_per_block]
                        .copy_from_slice(
                            self.radix.node_pages(node_id).expect("deduplicated block"),
                        );
                    req.pinned_nodes.push(node_id);
                    self.arena.free_deferred(fence, duplicate_pages)?;
                }
            }
            self.running[pos].cached_prefix_tokens += block_tokens;
        }

        Ok(())
    }

    /// Commit hardware step results, retire `output.fence_id`, publish newly filled KV blocks
    /// into `RadixCache`, and reclaim pages for completed requests.
    ///
    /// The receipt is validated in full before any logical state mutates: a
    /// rejected receipt leaves the in-flight plan, committed progress and the
    /// fence untouched so the caller can fault the execution owner instead of
    /// committing partial progress.
    pub fn complete_step(&mut self, output: StepOutput) -> Result<Vec<StepEvent>> {
        {
            let plan = self.in_flight_plan.as_ref().ok_or_else(|| {
                RibnError::Execution("complete_step called with no in-flight step".into())
            })?;
            if plan.step_id != output.step_id {
                return Err(RibnError::Execution(format!(
                    "step_id mismatch: expected {}, got {}",
                    plan.step_id, output.step_id
                )));
            }
            Self::validate_receipt(&mut self.completion, &self.running, plan, &output)?;
        }
        let plan = self
            .in_flight_plan
            .take()
            .expect("in-flight plan checked above");

        // Advance hardware completion frontier first (frees any previously deferred pages).
        self.last_fence = output.fence_id;
        self.arena.retire_fence(output.fence_id);

        let mut inputs = self.settled_inputs;
        let mut reports = output.top_logprobs.unwrap_or_default();
        let mut events = Vec::with_capacity(output.sampled_tokens.len());
        let mut completed_ids = Vec::new();
        for (i, seq) in plan.seqs.iter().enumerate() {
            let row = self.completion.rows[i];
            let Some(pos) = row.running else { continue };
            let req = &mut self.running[pos];
            if req.generated_tokens == 0 {
                inputs.prefill += seq.token_ids.len() as u64;
                inputs.reused += std::mem::take(&mut req.pending_reuse) as u64;
            } else {
                inputs.decode += seq.token_ids.len() as u64;
            }
            req.computed_tokens += seq.token_ids.len();
            self.publish_blocks(pos, output.fence_id)?;

            let Some(sample) = row.sample else { continue };
            let tok = output.sampled_tokens[sample].1[0];
            let req_id = RequestId(seq.req_id);
            let req = &mut self.running[pos];
            req.all_tokens.push(tok);
            req.generated_tokens += 1;
            events.push(StepEvent::Token {
                req_id,
                token_id: tok,
                logprobs: row.logprob.map(|j| {
                    let report = &mut reports[j].1;
                    TokenLogprobs {
                        sampled_logprob: report.sampled_logprob,
                        top: std::mem::take(&mut report.top),
                    }
                }),
            });

            if req.spec.eos_token_ids.contains(&tok) {
                completed_ids.push((req_id, FinishReason::Eos));
            } else if req.generated_tokens >= req.spec.sampling.max_tokens as usize
                || req.all_tokens.len() >= self.config.max_model_len as usize
            {
                completed_ids.push((req_id, FinishReason::Length));
            }
        }

        for (req_id, reason) in completed_ids {
            if let Some(pos) = self.running.iter().position(|r| r.spec.req_id == req_id) {
                let req = self.running.remove(pos);
                let prompt_tokens = req.prompt_len;
                let generated_tokens = req.generated_tokens;
                self.release_running_resources(req, output.fence_id)?;
                events.push(StepEvent::Finished {
                    req_id,
                    reason,
                    prompt_tokens,
                    generated_tokens,
                });
            }
        }

        self.settled_inputs = inputs;
        Ok(events)
    }

    /// Manually advance the arena completion fence (e.g., when draining deferred frees after
    /// asynchronous overlap or shutdown).
    pub fn retire_fence(&mut self, fence_id: FenceId) -> usize {
        if fence_id > self.last_fence {
            self.last_fence = fence_id;
        }
        self.arena.retire_fence(fence_id)
    }

    fn grow_request(&mut self, idx: usize, chunk: usize) -> Result<()> {
        let end = self.running[idx].computed_tokens + chunk;
        let req = &self.running[idx];
        let blocks =
            end.div_ceil(self.layout.kv_block_tokens as usize) - req.total_kv_blocks_allocated();
        if let Some(index) = self.index {
            return Self::extend_indexed(
                &mut self.arena,
                &mut self.running[idx],
                index,
                end,
                blocks,
                self.pages_per_block,
                0,
            );
        }
        if !self.try_ensure_free_pages(blocks * self.pages_per_block)? {
            return Err(RibnError::Execution(
                "reserved step capacity unavailable".into(),
            ));
        }
        for _ in 0..blocks {
            let pages = self.arena.alloc_pages(self.pages_per_block)?;
            self.running[idx].push_owned_block(pages);
        }
        Ok(())
    }

    fn reserve_state(&mut self, req: &mut RunningRequest, end: usize) -> Result<()> {
        let blocks =
            end.div_ceil(self.layout.kv_block_tokens as usize) - req.total_kv_blocks_allocated();
        let fixed = self.recurrent_pool.pages_per_request();
        if let Some(index) = self.index {
            return Self::extend_indexed(
                &mut self.arena,
                req,
                index,
                end,
                blocks,
                self.pages_per_block,
                fixed,
            );
        }
        if !self.try_ensure_free_pages(blocks * self.pages_per_block + fixed)? {
            return Err(RibnError::Execution(
                "reserved admission capacity unavailable".into(),
            ));
        }
        req.recurrent_pages = self.recurrent_pool.alloc_request(&mut self.arena)?;
        for _ in 0..blocks {
            match self.arena.alloc_pages(self.pages_per_block) {
                Ok(pages) => req.push_owned_block(pages),
                Err(err) => {
                    self.arena
                        .free_immediate(std::mem::take(&mut req.recurrent_pages))?;
                    for pages in req.owned_kv_blocks.drain(..) {
                        self.arena.free_immediate(pages)?;
                    }
                    return Err(err);
                }
            }
        }
        Ok(())
    }

    // One contiguous claim per extension. Tables, not physical adjacency
    // across steps, define the order of each resource's logical stream.
    fn extend_indexed(
        arena: &mut PageArena,
        req: &mut RunningRequest,
        index: IndexLayout,
        end: usize,
        blocks: usize,
        width: usize,
        fixed: usize,
    ) -> Result<()> {
        let extra = index.pages(end as u32, arena.page_size_bytes) - req.index_pages.len();
        let count = fixed + extra + blocks * width;
        if count == 0 {
            return Ok(());
        }
        let offset =
            req.recurrent_pages.len() + req.index_pages.len() + req.owned_kv_blocks.len() * width;
        let start = req.lane_start.expect("indexed request has a lane") + offset as u32;
        let pages = arena.alloc_at(start, count)?;
        req.recurrent_pages.extend_from_slice(&pages[..fixed]);
        req.index_pages
            .extend_from_slice(&pages[fixed..fixed + extra]);
        for block in 0..blocks {
            let base = fixed + extra + block * width;
            req.push_owned_block(pages[base..base + width].to_vec());
        }
        Ok(())
    }

    fn try_ensure_free_pages(&mut self, needed_pages: usize) -> Result<bool> {
        if self.arena.free_pages() >= needed_pages {
            return Ok(true);
        }
        let deficit = needed_pages - self.arena.free_pages();
        let evicted = self.radix.evict_lru_pages(deficit);
        if !evicted.is_empty() {
            self.arena.free_deferred(self.last_fence, evicted)?;
        }
        Ok(self.arena.free_pages() >= needed_pages)
    }

    fn release_running_resources(&mut self, req: RunningRequest, fence_id: FenceId) -> Result<()> {
        if !req.pinned_nodes.is_empty() {
            self.radix.unpin_nodes(&req.pinned_nodes)?;
        }
        for block_set in req.owned_kv_blocks {
            self.arena.free_deferred(fence_id, block_set)?;
        }
        if let Some(start) = req.lane_start {
            self.arena.free_deferred(fence_id, req.index_pages)?;
            self.recycled_lanes.push(start);
        }
        if !req.recurrent_pages.is_empty() {
            self.recurrent_pool
                .free_request(&mut self.arena, fence_id, req.recurrent_pages)?;
        }
        Ok(())
    }

    fn pick_next_waiting(&self, current_step: u64) -> usize {
        let mut best_idx = 0usize;
        let mut best_key: Option<(bool, usize, u64)> = None;
        for (i, req) in self.waiting.iter().enumerate() {
            let waited = current_step.saturating_sub(req.enqueued_step);
            let aged = waited >= self.config.max_wait_steps;
            let lpm_depth = if aged || !self.cacheable {
                0
            } else {
                self.radix
                    .match_prefix(req.spec.namespace, &req.spec.prompt, true)
                    .matched_tokens
            };
            // Higher `aged` first; if aged, oldest enqueued first; otherwise highest LPM depth,
            // then oldest enqueued first.
            let is_better = match best_key {
                None => true,
                Some((best_aged, best_lpm, best_enq)) => {
                    if aged != best_aged {
                        aged
                    } else if aged {
                        req.enqueued_step < best_enq
                    } else if lpm_depth != best_lpm {
                        lpm_depth > best_lpm
                    } else {
                        req.enqueued_step < best_enq
                    }
                }
            };
            if is_better {
                best_idx = i;
                best_key = Some((aged, lpm_depth, req.enqueued_step));
            }
        }
        best_idx
    }
}

/// Queue helper re-export for tests / future async drivers.
pub type FenceQueue = VecDeque<(FenceId, Vec<PageId>)>;
