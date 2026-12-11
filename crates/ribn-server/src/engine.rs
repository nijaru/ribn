//! Single-worker serving engine: one tokio background task owns the [`Scheduler`] and
//! `Box<dyn ModelRunner>`, dispatching admitted requests over bounded per-request channels.
//!
//! Every admitted request carries a [`RequestGuard`] whose `Drop` cancels the request's
//! `llguidance` matcher and pushes a cancel command to the worker so
//! [`Scheduler::cancel_request`] reclaims pages immediately (fence-gated) with zero leaks.

use std::collections::HashMap;
use std::hash::{Hash, Hasher};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::time::Instant;

use futures_util::Stream;
use serde::Serialize;
use tokio::sync::{mpsc, oneshot};

use ribn_core::{
    CancellableGrammar, FinishReason, GrammarCancelHandle, GrammarFactory, GrammarMaskHandle,
    GrammarMaskRegistry, InputSpan, ModelRunner, PageArena, PrefixNamespace, RequestId,
    RequestSpec, Result, RibnError, SamplingParams, Scheduler, SchedulerConfig, StateLayout,
    StepEvent, StopMatcher, TokenLogprobs, TokenizerBridge, Utf8StreamDecoder,
};

/// Capacity of each per-request event channel.
const REQUEST_CHANNEL_CAPACITY: usize = 64;
/// Capacity of the worker command channel.
const COMMAND_CHANNEL_CAPACITY: usize = 256;

/// Atomic server-wide counters sampled by `/metrics` and verification receipts.
#[derive(Debug, Default)]
pub struct ServerMetrics {
    pub requests_total: AtomicU64,
    pub cancelled_total: AtomicU64,
    pub active_requests: AtomicU64,
    pub waiting_requests: AtomicU64,
    pub arena_free_pages: AtomicU64,
    pub arena_total_pages: AtomicU64,
    pub arena_pending_free_pages: AtomicU64,
    pub prefix_cache_pages: AtomicU64,
    pub ttft_ms_sum: AtomicU64,
    pub ttft_count: AtomicU64,
    pub itl_ms_sum: AtomicU64,
    pub itl_count: AtomicU64,
}

/// Point-in-time [`ServerMetrics`] snapshot.
#[derive(Clone, Copy, Debug, PartialEq, Serialize)]
pub struct MetricsSnapshot {
    pub requests_total: u64,
    pub cancelled_total: u64,
    pub active_requests: u64,
    pub waiting_requests: u64,
    pub arena_free_pages: u64,
    pub arena_total_pages: u64,
    pub arena_pending_free_pages: u64,
    pub prefix_cache_pages: u64,
    pub avg_ttft_ms: Option<f64>,
    pub avg_itl_ms: Option<f64>,
}

impl ServerMetrics {
    /// Take a point-in-time snapshot of all counters.
    #[must_use]
    pub fn snapshot(&self) -> MetricsSnapshot {
        let ttft_count = self.ttft_count.load(Ordering::Relaxed);
        let itl_count = self.itl_count.load(Ordering::Relaxed);
        MetricsSnapshot {
            requests_total: self.requests_total.load(Ordering::Relaxed),
            cancelled_total: self.cancelled_total.load(Ordering::Relaxed),
            active_requests: self.active_requests.load(Ordering::Relaxed),
            waiting_requests: self.waiting_requests.load(Ordering::Relaxed),
            arena_free_pages: self.arena_free_pages.load(Ordering::Relaxed),
            arena_total_pages: self.arena_total_pages.load(Ordering::Relaxed),
            arena_pending_free_pages: self.arena_pending_free_pages.load(Ordering::Relaxed),
            prefix_cache_pages: self.prefix_cache_pages.load(Ordering::Relaxed),
            avg_ttft_ms: (ttft_count > 0)
                .then(|| self.ttft_ms_sum.load(Ordering::Relaxed) as f64 / ttft_count as f64),
            avg_itl_ms: (itl_count > 0)
                .then(|| self.itl_ms_sum.load(Ordering::Relaxed) as f64 / itl_count as f64),
        }
    }

    /// Render a Prometheus text exposition (version 0.0.4).
    #[must_use]
    pub fn render_prometheus(&self) -> String {
        let snap = self.snapshot();
        let mut out = String::new();
        let mut metric = |name: &str, help: &str, kind: &str, value: f64| {
            use std::fmt::Write;
            let _ = writeln!(out, "# HELP ribn_{name} {help}");
            let _ = writeln!(out, "# TYPE ribn_{name} {kind}");
            let _ = writeln!(out, "ribn_{name} {value}");
        };
        metric(
            "requests_total",
            "Total admitted requests.",
            "counter",
            snap.requests_total as f64,
        );
        metric(
            "cancelled_total",
            "Total cancelled requests.",
            "counter",
            snap.cancelled_total as f64,
        );
        metric(
            "active_requests",
            "Requests currently executing.",
            "gauge",
            snap.active_requests as f64,
        );
        metric(
            "waiting_requests",
            "Requests waiting in the scheduler queue.",
            "gauge",
            snap.waiting_requests as f64,
        );
        metric(
            "arena_free_pages",
            "Free physical pages in the KV arena.",
            "gauge",
            snap.arena_free_pages as f64,
        );
        metric(
            "arena_total_pages",
            "Total physical pages in the KV arena.",
            "gauge",
            snap.arena_total_pages as f64,
        );
        metric(
            "arena_pending_free_pages",
            "Pages awaiting fence retirement.",
            "gauge",
            snap.arena_pending_free_pages as f64,
        );
        metric(
            "prefix_cache_pages",
            "Pages held by the prefix (radix) cache.",
            "gauge",
            snap.prefix_cache_pages as f64,
        );
        metric(
            "ttft_ms",
            "Average time to first token.",
            "gauge",
            snap.avg_ttft_ms.unwrap_or(0.0),
        );
        metric(
            "itl_ms",
            "Average inter-token latency.",
            "gauge",
            snap.avg_itl_ms.unwrap_or(0.0),
        );
        out
    }
}

/// Engine admission request handed to [`ServingEngine::submit`].
#[derive(Clone, Debug)]
pub struct EngineRequest {
    /// Raw prompt text; encoded with the engine's [`TokenizerBridge`] unless
    /// `prompt_tokens` is set.
    pub prompt: String,
    /// Pre-tokenized prompt ids (`OpenAI` `prompt: [ids]`); used verbatim when set.
    pub prompt_tokens: Option<Vec<u32>>,
    /// Sampling configuration applied to generated tokens.
    pub sampling: SamplingParams,
    /// Stop sequences (bounded per `ribn-core::text` limits).
    pub stop: Vec<String>,
    /// Optional JSON schema compiled into an `llguidance` grammar.
    pub response_schema: Option<serde_json::Value>,
}

/// Event pushed from the worker to a request's bounded stream channel.
#[derive(Clone, Debug)]
pub enum StreamEvent {
    Token {
        token_id: u32,
        /// Incrementally decoded, stop-trimmed UTF-8 delta.
        text: String,
        /// Sampled-token logprob report when the request asked for logprobs.
        logprobs: Option<TokenLogprobs>,
    },
    Finished {
        reason: FinishReason,
        prompt_tokens: usize,
        completion_tokens: usize,
    },
    Failed {
        message: String,
    },
}

struct RequestGrammar {
    grammar: CancellableGrammar,
    cancel: GrammarCancelHandle,
    handle: GrammarMaskHandle,
}

struct SubmitMsg {
    req_id: RequestId,
    spec: RequestSpec,
    tx: mpsc::Sender<StreamEvent>,
    grammar: Option<RequestGrammar>,
    stop: Option<StopMatcher>,
    enqueued: Instant,
}

enum EngineCommand {
    Submit(Box<SubmitMsg>),
    Cancel { req_id: RequestId },
    Flush(oneshot::Sender<ArenaStats>),
    Drain(oneshot::Sender<DrainReport>),
}

/// Physical arena accounting returned by drain/flush verification.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
pub struct ArenaStats {
    pub free_pages: usize,
    pub total_pages: usize,
    pub pending_free_pages: usize,
    pub in_use_pages: usize,
    pub prefix_cache_pages: usize,
}

/// Outcome of a graceful [`ServingEngine::drain`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
pub struct DrainReport {
    pub completed_requests: u64,
    pub cancelled_requests: u64,
    pub arena: ArenaStats,
}

/// Drop guard binding a live stream to its request: cancels the grammar matcher and enqueues a
/// scheduler cancel so pages are reclaimed even if the client vanishes mid-stream.
pub struct RequestGuard {
    req_id: RequestId,
    grammar_cancel: Option<GrammarCancelHandle>,
    cmd_tx: mpsc::Sender<EngineCommand>,
}

impl RequestGuard {
    fn new(
        req_id: RequestId,
        grammar_cancel: Option<GrammarCancelHandle>,
        cmd_tx: mpsc::Sender<EngineCommand>,
    ) -> Self {
        Self {
            req_id,
            grammar_cancel,
            cmd_tx,
        }
    }

    /// Scheduler request id owned by this guard.
    #[must_use]
    pub const fn req_id(&self) -> RequestId {
        self.req_id
    }
}

impl Drop for RequestGuard {
    fn drop(&mut self) {
        if let Some(cancel) = &self.grammar_cancel {
            cancel.cancel();
        }
        let cmd = EngineCommand::Cancel {
            req_id: self.req_id,
        };
        if let Err(retry) = self.cmd_tx.try_send(cmd) {
            // Channel full: retry without blocking this thread; a closed channel discards
            // the cancel because the worker already exited.
            let tx = self.cmd_tx.clone();
            tokio::spawn(async move {
                let _ = tx.send(retry.into_inner()).await;
            });
        }
    }
}

/// Live stream of [`StreamEvent`]s for one admitted request. Dropping the stream cancels the
/// request (via the embedded [`RequestGuard`]).
pub struct RequestStream {
    rx: mpsc::Receiver<StreamEvent>,
    guard: RequestGuard,
}

impl RequestStream {
    fn new(rx: mpsc::Receiver<StreamEvent>, guard: RequestGuard) -> Self {
        Self { rx, guard }
    }

    /// Scheduler request id serving this stream.
    #[must_use]
    pub const fn req_id(&self) -> RequestId {
        self.guard.req_id()
    }

    /// Split into the raw receiver and the guard (the guard must outlive the receiver).
    #[must_use]
    pub fn into_parts(self) -> (mpsc::Receiver<StreamEvent>, RequestGuard) {
        (self.rx, self.guard)
    }
}

impl Stream for RequestStream {
    type Item = StreamEvent;

    fn poll_next(
        mut self: std::pin::Pin<&mut Self>,
        cx: &mut std::task::Context<'_>,
    ) -> std::task::Poll<Option<Self::Item>> {
        self.rx.poll_recv(cx)
    }
}

struct ActiveRequest {
    tx: mpsc::Sender<StreamEvent>,
    grammar: Option<RequestGrammar>,
    stop: Option<StopMatcher>,
    decoder: Utf8StreamDecoder,
    enqueued: Instant,
    first_token: Option<Instant>,
    last_token: Option<Instant>,
    generated: usize,
}

/// Engine construction options (scheduler sizing, arena, tokenizer, optional grammar factory).
pub struct EngineOptions {
    pub scheduler_config: SchedulerConfig,
    pub arena: PageArena,
    pub tokenizer: Arc<dyn TokenizerBridge>,
    pub grammar_factory: Option<Arc<GrammarFactory>>,
    /// Shared grammar-mask store handed to the runner; `None` creates a
    /// fresh one. The engine publishes each grammar sequence's mask here
    /// before every step and removes it on every terminal path.
    pub grammar_masks: Option<Arc<GrammarMaskRegistry>>,
    /// Human-readable model name used to derive the prefix-cache namespace id.
    pub model_name: String,
    /// Snapshot identity of the loaded weights (0 when the caller cannot
    /// supply one). Mixed into the prefix-cache namespace id so two different
    /// checkpoints served under the same model name never share KV entries:
    /// K/V contents are a function of the weights, not the name.
    pub model_fingerprint: u64,
}

fn model_id_of(name: &str, fingerprint: u64) -> u64 {
    let mut hasher = std::collections::hash_map::DefaultHasher::new();
    name.hash(&mut hasher);
    fingerprint.hash(&mut hasher);
    hasher.finish()
}

fn instant_ms(start: Instant) -> u64 {
    (start.elapsed().as_nanos() as f64 / 1_000_000.0) as u64
}

/// Single-worker serving engine owning the scheduler, runner, and per-request streams.
pub struct ServingEngine {
    cmd_tx: mpsc::Sender<EngineCommand>,
    metrics: Arc<ServerMetrics>,
    tokenizer: Arc<dyn TokenizerBridge>,
    grammar_factory: Option<Arc<GrammarFactory>>,
    model_id: u64,
    next_req_id: AtomicU64,
    draining: AtomicBool,
}

impl ServingEngine {
    /// Spawn the worker task with fresh internal metrics. Requires an active tokio runtime.
    ///
    /// # Errors
    /// Returns an error if the scheduler fails capacity validation against the arena.
    pub fn new(options: EngineOptions, runner: Box<dyn ModelRunner>) -> Result<Self> {
        let metrics = Arc::new(ServerMetrics::default());
        Self::with_metrics(options, runner, metrics)
    }

    /// Spawn the worker task with externally supplied metrics.
    ///
    /// # Errors
    /// Returns an error if the scheduler fails capacity validation against the arena.
    pub fn with_metrics(
        options: EngineOptions,
        mut runner: Box<dyn ModelRunner>,
        metrics: Arc<ServerMetrics>,
    ) -> Result<Self> {
        let EngineOptions {
            scheduler_config,
            arena,
            tokenizer,
            grammar_factory,
            grammar_masks,
            model_name,
            model_fingerprint,
        } = options;
        let layout: StateLayout = runner.state_layout().clone();
        let scheduler = Scheduler::new(scheduler_config, layout, arena)?;
        let grammar_masks = grammar_masks.unwrap_or_default();
        if grammar_factory.is_some() {
            runner.set_grammar_masks(Arc::clone(&grammar_masks));
        }
        let model_id = model_id_of(&model_name, model_fingerprint);
        let worker_tokenizer = Arc::clone(&tokenizer);
        let (cmd_tx, cmd_rx) = mpsc::channel(COMMAND_CHANNEL_CAPACITY);
        let engine = Self {
            cmd_tx,
            tokenizer,
            grammar_factory,
            model_id,
            next_req_id: AtomicU64::new(1),
            draining: AtomicBool::new(false),
            metrics,
        };
        let worker_metrics = Arc::clone(&engine.metrics);
        engine
            .metrics
            .arena_total_pages
            .store(u64::from(scheduler.arena().total_pages), Ordering::Relaxed);
        tokio::spawn(run_worker(
            scheduler,
            runner,
            worker_tokenizer,
            cmd_rx,
            worker_metrics,
            grammar_masks,
        ));
        Ok(engine)
    }

    /// Shared atomic metrics handle.
    #[must_use]
    pub fn metrics(&self) -> Arc<ServerMetrics> {
        Arc::clone(&self.metrics)
    }

    /// True once [`ServingEngine::drain`] has been requested.
    #[must_use]
    pub fn is_draining(&self) -> bool {
        self.draining.load(Ordering::Acquire)
    }

    /// Admit a request, returning its bounded event stream.
    ///
    /// # Errors
    /// Returns an error for empty prompts, unsupported grammars, invalid stop sequences, or a
    /// draining/shutdown server.
    pub async fn submit(&self, request: EngineRequest) -> Result<RequestStream> {
        if self.draining.load(Ordering::Acquire) {
            return Err(RibnError::Execution(
                "server is draining; refusing new requests".into(),
            ));
        }
        // Sampling ranges are validated here; runners implement greedy
        // (device argmax), stochastic (host-side temperature/top-k/top-p,
        // logprobs), and grammar-masked decoding.
        let sampling = &request.sampling;
        if !sampling.temperature.is_finite() || sampling.temperature < 0.0 {
            return Err(RibnError::InvalidArgument(format!(
                "temperature must be finite and >= 0, got {}",
                sampling.temperature
            )));
        }
        if !(0.0 < sampling.top_p && sampling.top_p <= 1.0) {
            return Err(RibnError::InvalidArgument(format!(
                "top_p must be in (0, 1], got {}",
                sampling.top_p
            )));
        }
        if sampling.top_logprobs.is_some_and(|k| k > 20) {
            return Err(RibnError::InvalidArgument(
                "top_logprobs must be at most 20".into(),
            ));
        }
        let tokens = match request.prompt_tokens.as_deref() {
            Some(ids) => ids.to_vec(),
            None => self.tokenizer.encode(&request.prompt, true)?,
        };
        if tokens.is_empty() {
            return Err(RibnError::InvalidArgument(
                "prompt encoded to zero tokens".into(),
            ));
        }
        let req_id = RequestId(self.next_req_id.fetch_add(1, Ordering::Relaxed));
        let grammar = match (&request.response_schema, &self.grammar_factory) {
            (Some(schema), Some(factory)) => {
                let cancellable = factory.compile_json_schema(schema.clone())?;
                let cancel = cancellable.cancel_handle();
                Some(RequestGrammar {
                    grammar: cancellable,
                    cancel,
                    handle: GrammarMaskHandle(req_id.0),
                })
            }
            (Some(_), None) => {
                return Err(RibnError::InvalidArgument(
                    "server was started without a grammar factory; structured output is unavailable"
                        .into(),
                ));
            }
            (None, _) => None,
        };
        let stop = StopMatcher::new(request.stop.clone())?;
        let grammar_cancel = grammar.as_ref().map(|g| g.cancel.clone());
        let (tx, rx) = mpsc::channel(REQUEST_CHANNEL_CAPACITY);
        let spec = RequestSpec {
            req_id,
            namespace: PrefixNamespace {
                model_id: self.model_id,
                adapter_id: None,
                tenant_salt: 0,
            },
            inputs: vec![InputSpan::Tokens(tokens)],
            sampling: request.sampling,
            eos_token_ids: self.tokenizer.eos_token_ids().to_vec(),
            grammar_mask: grammar.as_ref().map(|g| g.handle),
        };
        let msg = Box::new(SubmitMsg {
            req_id,
            spec,
            tx,
            grammar,
            stop,
            enqueued: Instant::now(),
        });
        self.cmd_tx
            .send(EngineCommand::Submit(msg))
            .await
            .map_err(|_| RibnError::Execution("serving engine worker is not running".into()))?;
        self.metrics.requests_total.fetch_add(1, Ordering::Relaxed);
        Ok(RequestStream::new(
            rx,
            RequestGuard::new(req_id, grammar_cancel, self.cmd_tx.clone()),
        ))
    }

    /// Graceful shutdown: stop admitting, let active requests finish, flush the prefix cache,
    /// and return the final arena accounting.
    ///
    /// # Errors
    /// Returns an error if the worker exited unexpectedly.
    pub async fn drain(&self) -> Result<DrainReport> {
        self.draining.store(true, Ordering::SeqCst);
        let (tx, rx) = oneshot::channel();
        self.cmd_tx
            .send(EngineCommand::Drain(tx))
            .await
            .map_err(|_| RibnError::Execution("serving engine worker is not running".into()))?;
        rx.await
            .map_err(|_| RibnError::Execution("worker exited before drain report".into()))
    }

    /// Flush unpinned prefix-cache pages and return exact arena accounting (verification hook).
    ///
    /// # Errors
    /// Returns an error if the worker exited unexpectedly.
    pub async fn flush_and_arena_stats(&self) -> Result<ArenaStats> {
        let (tx, rx) = oneshot::channel();
        self.cmd_tx
            .send(EngineCommand::Flush(tx))
            .await
            .map_err(|_| RibnError::Execution("serving engine worker is not running".into()))?;
        rx.await
            .map_err(|_| RibnError::Execution("worker exited before stats report".into()))
    }
}

/// Worker state owned by the single background task.
struct Worker {
    scheduler: Scheduler,
    runner: Box<dyn ModelRunner>,
    cmd_rx: mpsc::Receiver<EngineCommand>,
    tokenizer: Arc<dyn TokenizerBridge>,
    metrics: Arc<ServerMetrics>,
    grammar_masks: Arc<GrammarMaskRegistry>,
    active: HashMap<RequestId, ActiveRequest>,
    draining: bool,
    drain_tx: Option<oneshot::Sender<DrainReport>>,
    completed_total: u64,
    cancelled_total: u64,
}

impl Worker {
    fn new(
        scheduler: Scheduler,
        runner: Box<dyn ModelRunner>,
        tokenizer: Arc<dyn TokenizerBridge>,
        cmd_rx: mpsc::Receiver<EngineCommand>,
        metrics: Arc<ServerMetrics>,
        grammar_masks: Arc<GrammarMaskRegistry>,
    ) -> Self {
        Self {
            scheduler,
            runner,
            cmd_rx,
            tokenizer,
            metrics,
            grammar_masks,
            active: HashMap::new(),
            draining: false,
            drain_tx: None,
            completed_total: 0,
            cancelled_total: 0,
        }
    }

    fn handle_command(&mut self, cmd: EngineCommand) {
        match cmd {
            EngineCommand::Submit(msg) => {
                if self.draining {
                    let _ = msg.tx.try_send(StreamEvent::Failed {
                        message: "server is draining".into(),
                    });
                    return;
                }
                let SubmitMsg {
                    req_id,
                    spec,
                    tx,
                    grammar,
                    stop,
                    enqueued,
                } = *msg;
                if let Err(err) = self.scheduler.enqueue(spec) {
                    let _ = tx.try_send(StreamEvent::Failed {
                        message: err.to_string(),
                    });
                    self.metrics.requests_total.fetch_sub(1, Ordering::Relaxed);
                    return;
                }
                self.active.insert(
                    req_id,
                    ActiveRequest {
                        tx,
                        grammar,
                        stop,
                        decoder: Utf8StreamDecoder::new(),
                        enqueued,
                        first_token: None,
                        last_token: None,
                        generated: 0,
                    },
                );
            }
            EngineCommand::Cancel { req_id } => {
                self.finish_cancelled(req_id);
            }
            EngineCommand::Flush(tx) => {
                let _ = self.scheduler.flush_unpinned_prefix_cache();
                let _ = tx.send(self.arena_stats());
            }
            EngineCommand::Drain(tx) => {
                self.draining = true;
                self.drain_tx = Some(tx);
            }
        }
    }

    fn arena_stats(&self) -> ArenaStats {
        let arena = self.scheduler.arena();
        ArenaStats {
            free_pages: arena.free_pages(),
            total_pages: arena.total_pages as usize,
            pending_free_pages: arena.pending_free_pages(),
            in_use_pages: arena.in_use_pages(),
            prefix_cache_pages: self.scheduler.radix().cached_pages(),
        }
    }

    /// Remove a finished request's published grammar mask (terminal cleanup).
    fn drop_grammar_mask(ar: &ActiveRequest, registry: &GrammarMaskRegistry) {
        if let Some(g) = &ar.grammar {
            registry.remove(g.handle);
        }
    }

    /// Cancel a request (its grammar was already cancelled by the guard) and reclaim pages.
    fn finish_cancelled(&mut self, req_id: RequestId) {
        if let Some(ar) = self.active.remove(&req_id) {
            Self::drop_grammar_mask(&ar, &self.grammar_masks);
            let _ = self.scheduler.cancel_request(req_id);
            let _ = ar.tx.try_send(StreamEvent::Finished {
                reason: FinishReason::Cancelled,
                prompt_tokens: 0,
                completion_tokens: ar.generated,
            });
            self.cancelled_total += 1;
        } else if matches!(self.scheduler.cancel_request(req_id), Ok(Some(_))) {
            self.cancelled_total += 1;
        }
    }

    fn update_metrics(&mut self) {
        let arena = self.scheduler.arena();
        self.metrics
            .active_requests
            .store(self.active.len() as u64, Ordering::Relaxed);
        self.metrics
            .waiting_requests
            .store(self.scheduler.waiting_len() as u64, Ordering::Relaxed);
        self.metrics
            .arena_free_pages
            .store(arena.free_pages() as u64, Ordering::Relaxed);
        self.metrics
            .arena_pending_free_pages
            .store(arena.pending_free_pages() as u64, Ordering::Relaxed);
        self.metrics.prefix_cache_pages.store(
            self.scheduler.radix().cached_pages() as u64,
            Ordering::Relaxed,
        );
        self.metrics
            .cancelled_total
            .store(self.cancelled_total, Ordering::Relaxed);
    }

    fn drain_ready(&self) -> bool {
        self.draining
            && self.active.is_empty()
            && self.scheduler.waiting_len() == 0
            && self.scheduler.running_len() == 0
    }

    fn idle(&self) -> bool {
        self.active.is_empty() && self.scheduler.waiting_len() == 0 && !self.draining
    }

    /// Run one scheduler step (no-op when idle). Returns `None` on fatal engine errors.
    fn run_step(&mut self) -> Option<bool> {
        if self.active.is_empty() {
            return Some(true);
        }
        let plan = match self.scheduler.plan_step() {
            Ok(Some(plan)) => plan,
            Ok(None) => return Some(false),
            Err(err) => {
                self.fail_all(&err.to_string());
                return None;
            }
        };

        // Pre-step grammar validation: a cancelled matcher aborts the request immediately.
        let cancelled = self.validate_step_grammars(&plan);
        if !cancelled.is_empty() && cancelled.len() == plan.seqs.len() {
            // Every sequence was cancelled pre-step: settle the planned step
            // without executing it, so the scheduler is not left wedged on an
            // in-flight plan that will never complete.
            if let Err(err) = self.scheduler.abandon_in_flight_step() {
                self.fail_all(&err.to_string());
                return None;
            }
            return Some(true);
        }
        // Partial cancellation: execute only the surviving sequences. The
        // scheduler still holds the full plan; `complete_step` treats rows
        // for post-plan-cancelled sequences as legitimately absent.
        let exec_plan = if cancelled.is_empty() {
            plan
        } else {
            ribn_core::RankStepPlan {
                seqs: plan
                    .seqs
                    .iter()
                    .filter(|s| !cancelled.contains(&RequestId(s.req_id)))
                    .cloned()
                    .collect(),
                ..plan
            }
        };

        let output = match self.runner.execute_step(&[exec_plan]) {
            Ok(output) => output,
            Err(err) => {
                self.fail_all(&err.to_string());
                return None;
            }
        };
        let events = match self.scheduler.complete_step(output) {
            Ok(events) => events,
            Err(err) => {
                self.fail_all(&err.to_string());
                return None;
            }
        };
        for event in events {
            self.dispatch_event(&event);
        }
        Some(true)
    }

    /// Validate grammar matchers for every planned sequence, publishing each
    /// sequence's current mask for the runner and cancelling aborted requests.
    /// Returns the cancelled request ids (their scheduler state is already reclaimed).
    fn validate_step_grammars(&mut self, plan: &ribn_core::RankStepPlan) -> Vec<RequestId> {
        let mut cancelled: Vec<RequestId> = Vec::new();
        for seq in &plan.seqs {
            let Some(handle) = seq.grammar_mask else {
                continue;
            };
            let id = RequestId(seq.req_id);
            let mask = self
                .active
                .get_mut(&id)
                .and_then(|ar| ar.grammar.as_mut())
                .map(|g| g.grammar.compute_mask_or_eos());
            match mask {
                Some(Ok(mask)) => self.grammar_masks.set(handle, mask),
                Some(Err(_)) => cancelled.push(id),
                None => {}
            }
        }
        for id in &cancelled {
            self.finish_cancelled(*id);
        }
        cancelled
    }

    fn dispatch_event(&mut self, event: &StepEvent) {
        match event {
            StepEvent::Token {
                req_id,
                token_id,
                logprobs,
            } => {
                self.dispatch_token(*req_id, *token_id, logprobs.clone());
            }
            StepEvent::Finished {
                req_id,
                reason,
                prompt_tokens,
                generated_tokens,
            } => {
                let Some(mut ar) = self.active.remove(req_id) else {
                    return;
                };
                Self::drop_grammar_mask(&ar, &self.grammar_masks);
                let tail = ar.decoder.finish();
                let tail = match ar.stop.as_mut() {
                    Some(stop) => format!("{}{}", stop.finish(), tail),
                    None => tail,
                };
                // Best-effort terminal delivery: the request is already
                // settled in the scheduler, so a saturated mailbox must not
                // stall the execution owner; the channel closing on drop
                // still terminates the client's stream.
                if !tail.is_empty() {
                    let _ = ar.tx.try_send(StreamEvent::Token {
                        token_id: u32::MAX,
                        text: tail,
                        logprobs: None,
                    });
                }
                let _ = ar.tx.try_send(StreamEvent::Finished {
                    reason: *reason,
                    prompt_tokens: *prompt_tokens,
                    completion_tokens: *generated_tokens,
                });
                self.completed_total += 1;
            }
        }
    }

    /// Deliver one sampled token: grammar advance, decoding, stop matching, timings, and
    /// disconnect detection.
    fn dispatch_token(
        &mut self,
        req_id: RequestId,
        token_id: u32,
        logprobs: Option<TokenLogprobs>,
    ) {
        if !self.active.contains_key(&req_id) {
            return;
        }
        // Advance the grammar matcher; violations and cancellations abort the request.
        // EOS terminates generation and is not constrained by the grammar.
        let is_eos = self.tokenizer.eos_token_ids().contains(&token_id);
        let grammar_failed = !is_eos
            && self
                .active
                .get_mut(&req_id)
                .and_then(|ar| ar.grammar.as_mut())
                .is_some_and(|g| g.grammar.consume_token(token_id).is_err());
        if grammar_failed {
            self.finish_cancelled(req_id);
            return;
        }
        // The EOS terminator is not content: never attach a logprobs entry
        // to it (clients see logprobs for generated content tokens only).
        let logprobs = if is_eos { None } else { logprobs };

        let bytes = self.tokenizer.token_bytes(token_id).unwrap_or_default();
        let mut stop_hit = false;
        let text = {
            let ar = self.active.get_mut(&req_id).expect("presence checked");
            let raw = ar.decoder.push_bytes(&bytes);
            match ar.stop.as_mut() {
                Some(stop) => {
                    let safe = stop.push(&raw);
                    stop_hit = stop.is_hit();
                    safe
                }
                None => raw,
            }
        };

        if stop_hit {
            // Publish only the safe prefix, then finish with a `Stop` reason.
            if !text.is_empty() {
                let ar = self.active.get_mut(&req_id).expect("presence checked");
                let _ = ar.tx.try_send(StreamEvent::Token {
                    token_id,
                    text,
                    logprobs,
                });
            }
            if let Some(ar) = self.active.remove(&req_id) {
                Self::drop_grammar_mask(&ar, &self.grammar_masks);
                let _ = self.scheduler.cancel_request(req_id);
                let _ = ar.tx.try_send(StreamEvent::Finished {
                    reason: FinishReason::Stop,
                    prompt_tokens: 0,
                    completion_tokens: ar.generated + 1,
                });
                self.completed_total += 1;
            }
            return;
        }

        let now = Instant::now();
        let ttft_sample;
        let itl_sample;
        {
            let ar = self.active.get_mut(&req_id).expect("presence checked");
            if ar.first_token.is_none() {
                ar.first_token = Some(now);
                ttft_sample = Some(instant_ms(ar.enqueued));
                itl_sample = None;
            } else {
                ttft_sample = None;
                itl_sample = ar.last_token.map(instant_ms);
                ar.last_token = Some(now);
            }
            ar.generated += 1;
        }
        if let Some(ms) = ttft_sample {
            self.metrics.ttft_ms_sum.fetch_add(ms, Ordering::Relaxed);
            self.metrics.ttft_count.fetch_add(1, Ordering::Relaxed);
        }
        if let Some(ms) = itl_sample {
            self.metrics.itl_ms_sum.fetch_add(ms, Ordering::Relaxed);
            self.metrics.itl_count.fetch_add(1, Ordering::Relaxed);
        }

        // A failed or full mailbox means the client dropped or stopped
        // draining; cancel so pages are reclaimed instead of letting one
        // slow client stall the execution owner for every other request.
        let send_failed = {
            let ar = self.active.get_mut(&req_id).expect("presence checked");
            ar.tx
                .try_send(StreamEvent::Token {
                    token_id,
                    text,
                    logprobs,
                })
                .is_err()
        };
        if send_failed {
            self.finish_cancelled(req_id);
        }
    }

    fn fail_all(&mut self, message: &str) {
        for (_, ar) in self.active.drain() {
            Self::drop_grammar_mask(&ar, &self.grammar_masks);
            let _ = ar.tx.try_send(StreamEvent::Failed {
                message: message.to_owned(),
            });
        }
        self.metrics.active_requests.store(0, Ordering::Relaxed);
    }
}

async fn run_worker(
    scheduler: Scheduler,
    runner: Box<dyn ModelRunner>,
    tokenizer: Arc<dyn TokenizerBridge>,
    cmd_rx: mpsc::Receiver<EngineCommand>,
    metrics: Arc<ServerMetrics>,
    grammar_masks: Arc<GrammarMaskRegistry>,
) {
    let mut worker = Worker::new(scheduler, runner, tokenizer, cmd_rx, metrics, grammar_masks);
    let mut drained = false;
    loop {
        // Pump every queued command first: cancels must never wait behind a step.
        while let Ok(cmd) = worker.cmd_rx.try_recv() {
            worker.handle_command(cmd);
        }

        if drained {
            // Post-drain: park and serve final verification commands (e.g. flush stats)
            // until every engine handle is dropped.
            match worker.cmd_rx.recv().await {
                Some(cmd) => worker.handle_command(cmd),
                None => break,
            }
            continue;
        }

        let Some(executed) = worker.run_step() else {
            break;
        };
        worker.update_metrics();

        if worker.drain_ready() {
            let _ = worker.scheduler.flush_unpinned_prefix_cache();
            let report = DrainReport {
                completed_requests: worker.completed_total,
                cancelled_requests: worker.cancelled_total,
                arena: worker.arena_stats(),
            };
            worker.update_metrics();
            if let Some(tx) = worker.drain_tx.take() {
                let _ = tx.send(report);
            }
            drained = true;
            continue;
        }

        if worker.idle() {
            // Park until the next command when nothing is in flight.
            match worker.cmd_rx.recv().await {
                Some(cmd) => worker.handle_command(cmd),
                None => break,
            }
        } else if executed {
            tokio::task::yield_now().await;
        } else {
            // Scheduler could not make progress (e.g., memory pressure): back off briefly.
            tokio::time::sleep(std::time::Duration::from_millis(1)).await;
        }
    }

    worker.fail_all("serving engine worker exited");
    worker.metrics.active_requests.store(0, Ordering::Relaxed);
    worker.metrics.waiting_requests.store(0, Ordering::Relaxed);
}

#[cfg(test)]
mod tests {
    use super::model_id_of;

    #[test]
    fn model_id_distinguishes_snapshots_under_one_name() {
        assert_ne!(model_id_of("ribn", 1), model_id_of("ribn", 2));
        assert_ne!(model_id_of("ribn", 1), model_id_of("other", 1));
        assert_eq!(model_id_of("ribn", 7), model_id_of("ribn", 7));
    }
}
