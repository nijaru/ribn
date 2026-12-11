//! Single-worker LPM + aging chunked-prefill scheduler with salted `RadixCache`, preemption,
//! cancellation cleanup, fail-fast capacity validation, and fence-gated page reclamation.

use std::collections::{HashMap, VecDeque};

use serde::{Deserialize, Serialize};

use crate::error::{Result, RibnError};
use crate::memory::{FenceId, PageArena, PageId};
use crate::radix::{InsertOutcome, PrefixMatch, PrefixNamespace, RadixCache, RadixNodeId};
use crate::runner::{
    GrammarMaskHandle, InputSpan, RankStepPlan, SamplingParams, SeqStep, StepOutput, TokenLogprobs,
};
use crate::state::{KvBlock, KvBlockPool, KvGroupId, RecurrentPool, StateLayout};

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
    pub inputs: Vec<InputSpan>,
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
    /// Force synchronous step barriers (`--sync-step`; default `true` in Milestone 1).
    pub sync_step: bool,
    /// When > 0, cap total prefill tokens scheduled in a step that also
    /// carries decode tokens (decode-protective chunking): prefill work
    /// otherwise stretches the step every decode in it must wait out,
    /// trading ITL for TTFT. Steps without decodes keep the full budget.
    /// 0 disables the cap.
    #[serde(default)]
    pub prefill_cap_when_decoding: usize,
}

impl Default for SchedulerConfig {
    fn default() -> Self {
        Self {
            max_tokens_per_step: 2048,
            max_concurrency: 64,
            max_model_len: 8192,
            max_wait_steps: 16,
            sync_step: true,
            prefill_cap_when_decoding: 0,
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
    /// Flattened token sequence (prompt + any previously generated tokens if preempted).
    all_tokens: Vec<u32>,
    prompt_len: usize,
    generated_tokens: usize,
    enqueued_step: u64,
}

struct RunningRequest {
    spec: RequestSpec,
    all_tokens: Vec<u32>,
    prompt_len: usize,
    generated_tokens: usize,
    /// Number of tokens whose KV/recurrent state is already computed in device pages.
    computed_tokens: usize,
    /// Number of prefix tokens currently backed by pinned `RadixCache` nodes.
    cached_prefix_tokens: usize,
    /// Pinned `RadixCache` node chain covering `[0..cached_prefix_tokens]`.
    pinned_nodes: Vec<RadixNodeId>,
    /// Uncached KV blocks owned exclusively by this request (covering `[cached_prefix_tokens..]`).
    owned_kv_blocks: Vec<Vec<KvBlock>>,
    /// Pages backing this request's recurrent slots.
    recurrent_pages: Vec<PageId>,
    admitted_step: u64,
}

impl RunningRequest {
    fn is_decoding(&self) -> bool {
        self.computed_tokens >= self.all_tokens.len().saturating_sub(1) && self.generated_tokens > 0
            || (self.computed_tokens == self.all_tokens.len() && !self.all_tokens.is_empty())
    }

    fn total_kv_blocks_allocated(&self) -> usize {
        self.pinned_nodes.len() + self.owned_kv_blocks.len()
    }

    fn flattened_kv_pages(&self, radix: &RadixCache) -> Vec<PageId> {
        let mut pages = Vec::new();
        for &node_id in &self.pinned_nodes {
            if let Some(node_pages) = radix.node_pages(node_id) {
                pages.extend_from_slice(node_pages);
            }
        }
        for block_set in &self.owned_kv_blocks {
            for blk in block_set {
                pages.extend_from_slice(&blk.pages);
            }
        }
        pages
    }
}

/// Deterministic, single-worker LPM + aging chunked-prefill scheduler.
pub struct Scheduler {
    config: SchedulerConfig,
    layout: StateLayout,
    arena: PageArena,
    kv_pool: KvBlockPool,
    recurrent_pool: RecurrentPool,
    radix: RadixCache,
    waiting: Vec<WaitingRequest>,
    running: Vec<RunningRequest>,
    in_flight_plan: Option<RankStepPlan>,
    step_id: u64,
    last_fence: FenceId,
    preemption_count: u64,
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
        if config.max_concurrency == 0 {
            return Err(RibnError::InvalidConfig(
                "max_concurrency must be > 0".into(),
            ));
        }
        if config.max_model_len == 0 {
            return Err(RibnError::InvalidConfig("max_model_len must be > 0".into()));
        }
        if layout.has_sparse_indexer_slots() {
            return Err(RibnError::InvalidConfig(
                "SparseIndexer slots are not yet backed by the scheduler/runner path \
                 (SeqStep carries no indexer page table); refusing a layout whose \
                 capacity envelope charges indexer pages no runner can consume"
                    .into(),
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
        let kv_pool = KvBlockPool::new(&layout, page_size);
        let recurrent_pool = RecurrentPool::new(&layout, page_size);
        let radix = RadixCache::new(layout.kv_block_tokens)?;

        Ok(Self {
            config,
            layout,
            arena,
            kv_pool,
            recurrent_pool,
            radix,
            waiting: Vec::new(),
            running: Vec::new(),
            in_flight_plan: None,
            step_id: 0,
            last_fence: FenceId(0),
            preemption_count: 0,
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
        let mut hi = 1_048_576u32;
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
    pub fn running_len(&self) -> usize {
        self.running.len()
    }

    #[must_use]
    pub const fn preemption_count(&self) -> u64 {
        self.preemption_count
    }

    /// Enqueue a new request into the waiting queue. Fails fast if prompt exceeds `max_model_len`.
    pub fn enqueue(&mut self, spec: RequestSpec) -> Result<()> {
        let mut all_tokens = Vec::new();
        for span in &spec.inputs {
            match span {
                InputSpan::Tokens(toks) => all_tokens.extend_from_slice(toks),
                InputSpan::Embeddings {
                    content_hash, len, ..
                } => {
                    // Represent multimodal embedding positions deterministically in the prefix key.
                    let base = (*content_hash as u32) | 0x8000_0000;
                    for i in 0..*len {
                        all_tokens.push(base.wrapping_add(i));
                    }
                }
            }
        }
        if all_tokens.is_empty() {
            return Err(RibnError::InvalidArgument(
                "request must contain at least 1 input token".into(),
            ));
        }
        let max_total = all_tokens
            .len()
            .saturating_add(spec.sampling.max_tokens as usize);
        if all_tokens.len() > self.config.max_model_len as usize {
            return Err(RibnError::InvalidArgument(format!(
                "prompt length {} exceeds max_model_len {}",
                all_tokens.len(),
                self.config.max_model_len
            )));
        }
        if max_total > self.config.max_model_len as usize && spec.sampling.max_tokens == 0 {
            return Err(RibnError::InvalidArgument(
                "request exceeds max_model_len".into(),
            ));
        }
        let prompt_len = all_tokens.len();
        self.waiting.push(WaitingRequest {
            spec,
            all_tokens,
            prompt_len,
            generated_tokens: 0,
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
                prompt_tokens: req.prompt_len,
                generated_tokens: req.generated_tokens,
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

    /// Build the next [`RankStepPlan`] enforcing decode priority, strict `max_tokens_per_step`
    /// chunked-prefill budgeting, salted LPM + aging admission, and preemption under memory pressure.
    pub fn plan_step(&mut self) -> Result<Option<RankStepPlan>> {
        if self.in_flight_plan.is_some() {
            return Err(RibnError::Execution(
                "cannot plan a new step before completing the previous in-flight step".into(),
            ));
        }

        self.step_id += 1;
        let current_step = self.step_id;
        let mut remaining_budget = self.config.max_tokens_per_step;
        let mut seqs: Vec<SeqStep> = Vec::new();
        let mut scheduled_req_ids: Vec<RequestId> = Vec::new();

        self.schedule_running_decodes(&mut remaining_budget, &mut seqs, &mut scheduled_req_ids)?;
        if !seqs.is_empty() && self.config.prefill_cap_when_decoding > 0 {
            remaining_budget = remaining_budget.min(self.config.prefill_cap_when_decoding);
        }
        self.schedule_running_prefills(&mut remaining_budget, &mut seqs, &mut scheduled_req_ids)?;
        self.admit_waiting_requests(current_step, &mut remaining_budget, &mut seqs)?;

        if seqs.is_empty() {
            return Ok(None);
        }

        let has_grammar = seqs.iter().any(|s| s.grammar_mask.is_some());
        // Stochastic sampling and logprob reporting force host-side logit
        // processing in the runners, so the step synchronizes like a
        // grammar step.
        let has_host_sampling = seqs
            .iter()
            .any(|s| s.emit_token && s.sampling.needs_host_sampling());
        let sync_barrier = self.config.sync_step
            || has_grammar
            || has_host_sampling
            || self.layout.requires_recurrent_sync_barrier();

        let plan = RankStepPlan {
            step_id: current_step,
            rank: 0,
            seqs,
            sync_barrier,
        };
        debug_assert!(plan.total_tokens() <= self.config.max_tokens_per_step);
        self.in_flight_plan = Some(plan.clone());
        Ok(Some(plan))
    }

    fn schedule_running_decodes(
        &mut self,
        remaining_budget: &mut usize,
        seqs: &mut Vec<SeqStep>,
        scheduled_req_ids: &mut Vec<RequestId>,
    ) -> Result<()> {
        let mut idx = 0;
        while idx < self.running.len() && *remaining_budget > 0 {
            if !self.running[idx].is_decoding() {
                idx += 1;
                continue;
            }
            let req_id = self.running[idx].spec.req_id;
            let needed_blocks = self.additional_kv_blocks_needed(&self.running[idx], 1);
            if !self.ensure_kv_blocks_with_preemption(req_id, needed_blocks, scheduled_req_ids)? {
                idx += 1;
                continue;
            }
            let Some(cur_idx) = self.running.iter().position(|r| r.spec.req_id == req_id) else {
                continue;
            };
            self.allocate_additional_kv_blocks(cur_idx, needed_blocks)?;
            let req = &self.running[cur_idx];
            let pos = req.computed_tokens as u32;
            let token_id = *req.all_tokens.last().expect("running req has tokens");
            seqs.push(SeqStep {
                req_id: req.spec.req_id.0,
                token_ids: vec![token_id],
                position_offset: pos,
                kv_page_tables: req.flattened_kv_pages(&self.radix),
                recurrent_pages: req.recurrent_pages.clone(),
                adapter_id: req.spec.namespace.adapter_id,
                grammar_mask: req.spec.grammar_mask,
                sampling: req.spec.sampling.clone(),
                emit_token: true,
            });
            scheduled_req_ids.push(req_id);
            *remaining_budget -= 1;
            idx = cur_idx + 1;
        }
        Ok(())
    }

    fn schedule_running_prefills(
        &mut self,
        remaining_budget: &mut usize,
        seqs: &mut Vec<SeqStep>,
        scheduled_req_ids: &mut Vec<RequestId>,
    ) -> Result<()> {
        for r_idx in 0..self.running.len() {
            if *remaining_budget == 0 {
                break;
            }
            let req_id = self.running[r_idx].spec.req_id;
            if scheduled_req_ids.contains(&req_id) {
                continue;
            }
            let uncomputed = self.running[r_idx]
                .all_tokens
                .len()
                .saturating_sub(self.running[r_idx].computed_tokens);
            if uncomputed == 0 {
                continue;
            }
            let chunk = uncomputed.min(*remaining_budget);
            let needed_blocks = self.additional_kv_blocks_needed(&self.running[r_idx], chunk);
            let pages_needed = needed_blocks * self.kv_pages_per_logical_block();
            if !self.try_ensure_free_pages(pages_needed)? {
                continue;
            }
            self.allocate_additional_kv_blocks(r_idx, needed_blocks)?;
            let req = &self.running[r_idx];
            let start = req.computed_tokens;
            let end = start + chunk;
            let emit_token = end == req.all_tokens.len();
            seqs.push(SeqStep {
                req_id: req.spec.req_id.0,
                token_ids: req.all_tokens[start..end].to_vec(),
                position_offset: start as u32,
                kv_page_tables: req.flattened_kv_pages(&self.radix),
                recurrent_pages: req.recurrent_pages.clone(),
                adapter_id: req.spec.namespace.adapter_id,
                grammar_mask: req.spec.grammar_mask,
                sampling: req.spec.sampling.clone(),
                emit_token,
            });
            scheduled_req_ids.push(req_id);
            *remaining_budget -= chunk;
        }
        Ok(())
    }

    fn admit_waiting_requests(
        &mut self,
        current_step: u64,
        remaining_budget: &mut usize,
        seqs: &mut Vec<SeqStep>,
    ) -> Result<()> {
        while *remaining_budget > 0
            && self.running.len() < self.config.max_concurrency
            && !self.waiting.is_empty()
        {
            let best_wait_idx = self.pick_next_waiting(current_step);
            let candidate = &self.waiting[best_wait_idx];
            // Recurrent state is not restored on prefix reuse: admission allocates
            // fresh recurrent pages and forwards only the uncached suffix, which
            // would silently drop the prefix's recurrent history. Prefix reuse
            // therefore stays disabled for recurrent layouts until checkpoint/
            // restore parity is implemented and qualified. KV blocks are still
            // inserted into the radix on completion (their contents are valid);
            // they are simply never matched here.
            let prefix = if self.layout.has_recurrent_slots() {
                PrefixMatch {
                    nodes: Vec::new(),
                    matched_tokens: 0,
                    pages: Vec::new(),
                }
            } else {
                self.radix
                    .match_prefix(candidate.spec.namespace, &candidate.all_tokens, true)
            };
            let uncached_tokens = candidate.all_tokens.len() - prefix.matched_tokens;
            let chunk = uncached_tokens.min(*remaining_budget);
            let total_after_chunk = prefix.matched_tokens + chunk;
            let blocks_needed_total =
                total_after_chunk.div_ceil(self.layout.kv_block_tokens as usize);
            let new_blocks = blocks_needed_total.saturating_sub(prefix.nodes.len());
            let pages_needed = new_blocks * self.kv_pages_per_logical_block()
                + self.recurrent_pool.pages_per_request();

            // Protect the selected prefix before pressure eviction; otherwise
            // the capacity check can evict the very nodes this plan will use.
            self.radix.pin_nodes(&prefix.nodes)?;
            match self.try_ensure_free_pages(pages_needed) {
                Ok(true) => {}
                Ok(false) => {
                    self.radix.unpin_nodes(&prefix.nodes)?;
                    break;
                }
                Err(err) => {
                    self.radix.unpin_nodes(&prefix.nodes)?;
                    return Err(err);
                }
            }

            // Transactional allocation: the waiting request stays queued and
            // the prefix stays pinned until every page is reserved, so a
            // partial allocation failure (e.g. free pages exist in total but
            // no contiguous run) rolls back cleanly instead of losing the
            // request and leaking pages/pins.
            let recurrent_pages = match self.recurrent_pool.alloc_request(&mut self.arena) {
                Ok(pages) => pages,
                Err(err) => {
                    self.radix.unpin_nodes(&prefix.nodes)?;
                    return Err(err);
                }
            };
            let mut owned_kv_blocks = Vec::with_capacity(new_blocks);
            let mut alloc_err: Option<RibnError> = None;
            for _ in 0..new_blocks {
                match self.alloc_logical_kv_block_set() {
                    Ok(block_set) => owned_kv_blocks.push(block_set),
                    Err(err) => {
                        alloc_err = Some(err);
                        break;
                    }
                }
            }
            if let Some(err) = alloc_err {
                let fence = self.arena.retired_fence();
                let _ = self
                    .recurrent_pool
                    .free_request(&mut self.arena, fence, recurrent_pages);
                for block_set in owned_kv_blocks {
                    for block in block_set {
                        let _ = self.kv_pool.free_block(&mut self.arena, fence, block);
                    }
                }
                self.radix.unpin_nodes(&prefix.nodes)?;
                return Err(err);
            }
            let waiting_req = self.waiting.remove(best_wait_idx);

            let running_req = RunningRequest {
                spec: waiting_req.spec,
                all_tokens: waiting_req.all_tokens,
                prompt_len: waiting_req.prompt_len,
                generated_tokens: waiting_req.generated_tokens,
                computed_tokens: prefix.matched_tokens,
                cached_prefix_tokens: prefix.matched_tokens,
                pinned_nodes: prefix.nodes,
                owned_kv_blocks,
                recurrent_pages,
                admitted_step: current_step,
            };

            let start = running_req.computed_tokens;
            let end = start + chunk;
            let emit_token = end == running_req.all_tokens.len();
            seqs.push(SeqStep {
                req_id: running_req.spec.req_id.0,
                token_ids: running_req.all_tokens[start..end].to_vec(),
                position_offset: start as u32,
                kv_page_tables: running_req.flattened_kv_pages(&self.radix),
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

    /// Validate a completion receipt against the in-flight plan without mutating
    /// any state. A sequence cancelled after planning (no longer in `running`)
    /// may legitimately be absent from the receipt, or present (the runner may
    /// have executed the unfiltered plan); every other emitting sequence must
    /// have exactly one non-empty row, and no other rows may appear.
    fn validate_receipt(&self, plan: &RankStepPlan, output: &StepOutput) -> Result<()> {
        let sampled = &output.sampled_tokens;
        let logprobs = output.top_logprobs.as_deref();
        let is_running = |req_id: u64| self.running.iter().any(|r| r.spec.req_id.0 == req_id);
        let expect_row = |seq: &SeqStep| seq.emit_token && !seq.token_ids.is_empty();
        let mut seen: Vec<u64> = Vec::with_capacity(sampled.len());
        for (req_id, tokens) in sampled {
            if seen.contains(req_id) {
                return Err(RibnError::Execution(format!(
                    "duplicate completion row for request {req_id}"
                )));
            }
            seen.push(*req_id);
            let Some(seq) = plan.seqs.iter().find(|s| s.req_id == *req_id) else {
                return Err(RibnError::Execution(format!(
                    "unexpected completion row for request {req_id} not in plan {}",
                    plan.step_id
                )));
            };
            if !expect_row(seq) && is_running(*req_id) {
                return Err(RibnError::Execution(format!(
                    "unexpected completion row for non-emitting request {req_id}"
                )));
            }
            if tokens.is_empty() && expect_row(seq) && is_running(*req_id) {
                return Err(RibnError::Execution(format!(
                    "malformed completion row for request {req_id}: empty token list"
                )));
            }
        }
        for seq in &plan.seqs {
            if expect_row(seq) && is_running(seq.req_id) && !seen.contains(&seq.req_id) {
                return Err(RibnError::Execution(format!(
                    "missing completion row for emitting request {}",
                    seq.req_id
                )));
            }
        }
        if let Some(rows) = logprobs {
            let mut seen_lp: Vec<u64> = Vec::with_capacity(rows.len());
            for (req_id, _lps) in rows {
                if seen_lp.contains(req_id) {
                    return Err(RibnError::Execution(format!(
                        "duplicate logprob row for request {req_id}"
                    )));
                }
                seen_lp.push(*req_id);
                let Some(seq) = plan.seqs.iter().find(|s| s.req_id == *req_id) else {
                    return Err(RibnError::Execution(format!(
                        "unexpected logprob row for request {req_id} not in plan {}",
                        plan.step_id
                    )));
                };
                if !expect_row(seq) && is_running(*req_id) {
                    return Err(RibnError::Execution(format!(
                        "unexpected logprob row for non-emitting request {req_id}"
                    )));
                }
            }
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
            self.validate_receipt(plan, &output)?;
        }
        let plan = self
            .in_flight_plan
            .take()
            .expect("in-flight plan checked above");

        // Advance hardware completion frontier first (frees any previously deferred pages).
        self.last_fence = output.fence_id;
        self.arena.retire_fence(output.fence_id);

        let mut sampled_map: HashMap<u64, Vec<u32>> = output.sampled_tokens.into_iter().collect();
        let mut logprob_map: HashMap<u64, TokenLogprobs> = output
            .top_logprobs
            .unwrap_or_default()
            .into_iter()
            .collect();

        let mut events = Vec::new();
        let mut completed_ids: Vec<(RequestId, FinishReason)> = Vec::new();
        let block_tokens = self.layout.kv_block_tokens as usize;

        for seq in &plan.seqs {
            let req_id = RequestId(seq.req_id);
            let Some(pos) = self.running.iter().position(|r| r.spec.req_id == req_id) else {
                // Request was cancelled while step was in flight.
                continue;
            };

            self.running[pos].computed_tokens += seq.token_ids.len();

            // Promote any newly completed full owned KV blocks into the salted RadixCache.
            while self.running[pos].computed_tokens
                >= self.running[pos].cached_prefix_tokens + block_tokens
                && !self.running[pos].owned_kv_blocks.is_empty()
            {
                let start = self.running[pos].cached_prefix_tokens;
                let block_toks = self.running[pos].all_tokens[start..start + block_tokens].to_vec();
                let block_set = self.running[pos].owned_kv_blocks.remove(0);
                let pages: Vec<PageId> = block_set.into_iter().flat_map(|b| b.pages).collect();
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
                        self.running[pos].pinned_nodes.push(node_id);
                        self.arena.free_deferred(output.fence_id, duplicate_pages)?;
                    }
                }
                self.running[pos].cached_prefix_tokens += block_tokens;
            }

            if seq.emit_token
                && let Some(tokens) = sampled_map.remove(&seq.req_id)
            {
                let lps = logprob_map.remove(&seq.req_id);
                for (i, tok) in tokens.into_iter().enumerate() {
                    let req = &mut self.running[pos];
                    req.all_tokens.push(tok);
                    req.generated_tokens += 1;
                    events.push(StepEvent::Token {
                        req_id,
                        token_id: tok,
                        logprobs: if i == 0 { lps.clone() } else { None },
                    });

                    let is_eos = req.spec.eos_token_ids.contains(&tok);
                    let hit_max_gen = req.generated_tokens >= req.spec.sampling.max_tokens as usize;
                    let hit_model_len = req.all_tokens.len() >= self.config.max_model_len as usize;
                    if is_eos {
                        completed_ids.push((req_id, FinishReason::Eos));
                        break;
                    }
                    if hit_max_gen || hit_model_len {
                        completed_ids.push((req_id, FinishReason::Length));
                        break;
                    }
                }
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

    fn kv_pages_per_logical_block(&self) -> usize {
        self.kv_pool
            .groups()
            .iter()
            .map(|g| g.pages_per_block)
            .sum()
    }

    fn additional_kv_blocks_needed(&self, req: &RunningRequest, extra_tokens: usize) -> usize {
        let total_tokens_after = req.computed_tokens + extra_tokens;
        let required_blocks = total_tokens_after.div_ceil(self.layout.kv_block_tokens as usize);
        required_blocks.saturating_sub(req.total_kv_blocks_allocated())
    }

    fn alloc_logical_kv_block_set(&mut self) -> Result<Vec<KvBlock>> {
        let group_ids: Vec<KvGroupId> = self.kv_pool.groups().iter().map(|g| g.group_id).collect();
        let mut blocks = Vec::with_capacity(group_ids.len());
        for gid in group_ids {
            match self.kv_pool.alloc_block(&mut self.arena, gid) {
                Ok(block) => blocks.push(block),
                Err(err) => {
                    // Roll back the partially allocated set: its pages are not
                    // yet referenced by any plan or device work, so immediate
                    // reclaim at the retired fence is safe.
                    let fence = self.arena.retired_fence();
                    for block in blocks {
                        let _ = self.kv_pool.free_block(&mut self.arena, fence, block);
                    }
                    return Err(err);
                }
            }
        }
        Ok(blocks)
    }

    fn allocate_additional_kv_blocks(&mut self, running_idx: usize, count: usize) -> Result<()> {
        for _ in 0..count {
            let block_set = self.alloc_logical_kv_block_set()?;
            self.running[running_idx].owned_kv_blocks.push(block_set);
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

    fn ensure_kv_blocks_with_preemption(
        &mut self,
        protected_req_id: RequestId,
        needed_blocks: usize,
        scheduled_req_ids: &[RequestId],
    ) -> Result<bool> {
        let needed_pages = needed_blocks * self.kv_pages_per_logical_block();
        if self.try_ensure_free_pages(needed_pages)? {
            return Ok(true);
        }
        // Preempt most recently admitted running request other than `protected_req_id`.
        while self.arena.free_pages() < needed_pages {
            let victim_pos = self
                .running
                .iter()
                .enumerate()
                .filter(|(_, r)| {
                    r.spec.req_id != protected_req_id && !scheduled_req_ids.contains(&r.spec.req_id)
                })
                .max_by_key(|(_, r)| r.admitted_step)
                .map(|(i, _)| i);
            let Some(vpos) = victim_pos else {
                return Ok(false);
            };
            let victim = self.running.remove(vpos);
            self.preemption_count += 1;
            let req_back = WaitingRequest {
                spec: victim.spec.clone(),
                all_tokens: victim.all_tokens.clone(),
                prompt_len: victim.prompt_len,
                generated_tokens: victim.generated_tokens,
                enqueued_step: victim.admitted_step,
            };
            self.release_running_resources(victim, self.last_fence)?;
            self.waiting.push(req_back);
            // Evict any newly unpinned leaves if needed.
            let _ = self.try_ensure_free_pages(needed_pages)?;
        }
        Ok(self.arena.free_pages() >= needed_pages)
    }

    fn release_running_resources(&mut self, req: RunningRequest, fence_id: FenceId) -> Result<()> {
        if !req.pinned_nodes.is_empty() {
            self.radix.unpin_nodes(&req.pinned_nodes)?;
        }
        for block_set in req.owned_kv_blocks {
            for blk in block_set {
                self.kv_pool.free_block(&mut self.arena, fence_id, blk)?;
            }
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
            let lpm_depth = self
                .radix
                .match_prefix(req.spec.namespace, &req.all_tokens, true)
                .matched_tokens;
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
