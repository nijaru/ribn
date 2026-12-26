//! One synchronous execution owner. A shared admission lease spans preparation,
//! queued work, execution and the response mailbox. Receiver closure is the
//! cancellation signal: it cannot be blocked behind a full command channel.

#[cfg(any(target_os = "macos", all(target_os = "linux", feature = "cuda")))]
mod gemma4;
#[cfg(any(target_os = "macos", all(target_os = "linux", feature = "cuda")))]
pub use gemma4::Gemma4Options;
use std::collections::HashMap;
use std::hash::{Hash, Hasher};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Instant;

use futures_core::Stream;

#[cfg(feature = "step-trace")]
mod trace;
#[cfg(feature = "step-trace")]
pub use trace::StepTrace;

#[cfg(all(target_os = "linux", feature = "cuda"))]
mod glimmer;
#[cfg(all(target_os = "linux", feature = "cuda"))]
pub use glimmer::GlimmerOptions;
#[cfg(all(target_os = "linux", feature = "cuda"))]
mod qwen4;
#[cfg(all(target_os = "linux", feature = "cuda"))]
pub use qwen4::Qwen4Options;
use ribn_core::text::{ChatFilter, ChatOutput};
pub use ribn_core::{FinishReason, SamplingParams};
use serde::Serialize;
use tokio::sync::{OwnedSemaphorePermit, Semaphore, mpsc, oneshot, watch};

use ribn_core::{
    CancellableGrammar, GrammarCancelHandle, GrammarFactory, GrammarMaskHandle,
    GrammarMaskRegistry, ModelRunner, PageArena, PrefixNamespace, RequestId, RequestSpec, Result,
    RibnError, Scheduler, SchedulerConfig, StepEvent, StopMatcher, TokenLogprobs, TokenizerBridge,
    Utf8StreamDecoder,
};

/// Two additional slots are reserved for decoder tail and terminal event.
/// The worker is the sole producer, so checking space before a send is sufficient.
const TERMINAL_SLOTS: usize = 2;
const MAX_PROMPT_BYTES: usize = 256 * 1024;
const MAX_SCHEMA_BYTES: usize = 64 * 1024;
const MAX_TOKEN_BYTES: usize = 4096;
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
        /// Absent only for trailing text flushed by decoding or stop matching.
        token_id: Option<u32>,
        /// Incrementally decoded, stop-trimmed UTF-8 delta.
        text: String,
        /// Sampled-token logprob report when the request asked for logprobs.
        logprobs: Option<TokenLogprobs>,
    },
    Finished {
        reason: FinishReason,
        prompt_tokens: usize,
        cached_tokens: Option<usize>,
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

impl RequestGrammar {
    fn compile(factory: Option<&GrammarFactory>, schema: &str, id: RequestId) -> Result<Self> {
        let factory =
            factory.ok_or_else(|| {
                RibnError::InvalidArgument(
            "server was started without a grammar factory; structured output is unavailable".into())
            })?;
        let value = serde_json::from_str(schema)
            .map_err(|err| RibnError::InvalidArgument(err.to_string()))?;
        let grammar = factory
            .compile_json_schema(value)
            .map_err(|err| RibnError::InvalidArgument(err.to_string()))?;
        Ok(Self {
            cancel: grammar.cancel_handle(),
            grammar,
            handle: GrammarMaskHandle(id.0),
        })
    }
}

struct Delivery {
    tx: mpsc::Sender<StreamEvent>,
    _lease: Arc<OwnedSemaphorePermit>,
    prompt_tokens: usize,
    cached_tokens: Option<usize>,
}

impl Delivery {
    fn token(&self, event: StreamEvent) -> bool {
        self.tx.capacity() > TERMINAL_SLOTS && self.tx.try_send(event).is_ok()
    }

    fn terminal(&self, event: StreamEvent) {
        // A disconnected receiver has relinquished delivery, not device ownership.
        if let Err(err) = self.tx.try_send(event) {
            debug_assert!(matches!(err, mpsc::error::TrySendError::Closed(_)));
        }
    }
}

struct SubmitMsg {
    req_id: RequestId,
    spec: RequestSpec,
    delivery: Delivery,
    grammar: Option<RequestGrammar>,
    stop: Option<StopMatcher>,
    enqueued: Instant,
}

enum EngineCommand {
    Submit(Box<SubmitMsg>),
    Flush(oneshot::Sender<ArenaStats>),
    Drain,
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

/// Retain the permit until both execution and the consumer have released it.
/// Keeping the receiver private prevents splitting it from its memory charge.
pub struct RequestStream {
    req_id: RequestId,
    rx: mpsc::Receiver<StreamEvent>,
    grammar_cancel: Option<GrammarCancelHandle>,
    _lease: Arc<OwnedSemaphorePermit>,
    terminal: bool,
    filter: Option<Box<dyn ChatFilter>>,
}

impl RequestStream {
    /// Receive a token or terminal event. Dropping the stream cancels the request.
    pub async fn recv(&mut self) -> Option<StreamEvent> {
        std::future::poll_fn(|cx| std::pin::Pin::new(&mut *self).poll_next(cx)).await
    }

    #[must_use]
    pub const fn req_id(&self) -> RequestId {
        self.req_id
    }
}

impl Drop for RequestStream {
    fn drop(&mut self) {
        self.rx.close();
        if let Some(cancel) = &self.grammar_cancel {
            cancel.cancel();
        }
    }
}

impl Stream for RequestStream {
    type Item = StreamEvent;

    fn poll_next(
        mut self: std::pin::Pin<&mut Self>,
        cx: &mut std::task::Context<'_>,
    ) -> std::task::Poll<Option<Self::Item>> {
        use std::task::Poll;
        if self.terminal {
            return Poll::Ready(None);
        }
        loop {
            let event =
                std::task::ready!(self.rx.poll_recv(cx)).unwrap_or_else(|| StreamEvent::Failed {
                    message: "execution worker exited before completion".into(),
                });
            if let StreamEvent::Token { token_id, text, .. } = &event {
                if let Some(filter) = &mut self.filter {
                    match filter.visible(*token_id, text) {
                        Ok(true) => {}
                        Ok(false) => continue,
                        Err(err) => {
                            self.rx.close();
                            self.terminal = true;
                            return Poll::Ready(Some(StreamEvent::Failed {
                                message: err.to_string(),
                            }));
                        }
                    }
                }
            } else {
                self.terminal = true;
            }
            return Poll::Ready(Some(event));
        }
    }
}

struct ActiveRequest {
    delivery: Delivery,
    grammar: Option<RequestGrammar>,
    stop: Option<StopMatcher>,
    decoder: Utf8StreamDecoder,
    enqueued: Instant,
    last_token: Option<Instant>,
    generated: usize,
}

/// Engine construction options (scheduler sizing, arena, tokenizer, optional grammar factory).
pub struct EngineOptions {
    /// Includes requests preparing, waiting, executing or retaining a response.
    pub max_requests: usize,
    pub max_output_tokens: Option<u32>,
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
    max_model_len: u32,
    max_output_tokens: Option<u32>,
    admission: Arc<Semaphore>,
    // Linearize final publication with drain; never held during preparation or await.
    publication: Mutex<()>,
    drained: watch::Receiver<Option<DrainReport>>,
    #[cfg(feature = "step-trace")]
    trace: Arc<std::sync::OnceLock<StepTrace>>,
}

fn validate_limits(max_requests: usize, max_output_tokens: Option<u32>) -> Result<()> {
    if !(1..=Semaphore::MAX_PERMITS).contains(&max_requests) {
        return Err(RibnError::InvalidConfig("invalid max_requests".into()));
    }
    if max_output_tokens == Some(0) {
        return Err(RibnError::InvalidConfig(
            "max_output_tokens must be positive".into(),
        ));
    }
    Ok(())
}

impl ServingEngine {
    /// Start the synchronous execution thread with fresh metrics.
    ///
    /// # Errors
    /// Returns an error if the scheduler fails capacity validation against the arena.
    pub fn new(options: EngineOptions, runner: Box<dyn ModelRunner + Send>) -> Result<Self> {
        let metrics = Arc::new(ServerMetrics::default());
        Self::with_metrics(options, runner, metrics)
    }

    /// Spawn the worker task with externally supplied metrics.
    ///
    /// # Errors
    /// Returns an error if the scheduler fails capacity validation against the arena.
    pub fn with_metrics(
        options: EngineOptions,
        runner: Box<dyn ModelRunner + Send>,
        metrics: Arc<ServerMetrics>,
    ) -> Result<Self> {
        Self::with_local_runner(options, metrics, (), move |()| Ok(runner))
    }

    /// Prepare a thread-local runner borrowing an owner transferred to the
    /// execution thread. Startup is synchronous; no request can race binding.
    pub fn with_local_runner<W: Send + 'static>(
        options: EngineOptions,
        metrics: Arc<ServerMetrics>,
        mut owner: W,
        prepare: impl for<'a> FnOnce(&'a mut W) -> Result<Box<dyn ModelRunner + 'a>> + Send + 'static,
    ) -> Result<Self> {
        let EngineOptions {
            max_requests,
            max_output_tokens,
            scheduler_config,
            arena,
            tokenizer,
            grammar_factory,
            grammar_masks,
            model_name,
            model_fingerprint,
        } = options;
        validate_limits(max_requests, max_output_tokens)?;
        let max_model_len = scheduler_config.max_model_len;
        let grammar_masks = grammar_masks.unwrap_or_default();
        let constrained = grammar_factory.is_some();
        let (startup, ready) = std::sync::mpsc::sync_channel(1);
        let model_id = model_id_of(&model_name, model_fingerprint);
        let worker_tokenizer = Arc::clone(&tokenizer);
        let (cmd_tx, cmd_rx) = mpsc::channel(COMMAND_CHANNEL_CAPACITY);
        let (report, drained) = watch::channel(None);
        let engine = Self {
            cmd_tx,
            tokenizer,
            grammar_factory,
            model_id,
            next_req_id: AtomicU64::new(1),
            max_model_len,
            max_output_tokens,
            admission: Arc::new(Semaphore::new(max_requests)),
            publication: Mutex::new(()),
            drained,
            #[cfg(feature = "step-trace")]
            trace: Arc::default(),
            metrics,
        };
        #[cfg(feature = "step-trace")]
        let trace = Arc::clone(&engine.trace);
        let worker_metrics = Arc::clone(&engine.metrics);
        engine
            .metrics
            .arena_total_pages
            .store(u64::from(arena.total_pages), Ordering::Relaxed);
        std::thread::Builder::new()
            .name("ribn-execution".into())
            .spawn(move || {
                let (scheduler, mut runner) = match prepare(&mut owner).and_then(|runner| {
                    runner.validate_binding(
                        &scheduler_config,
                        &arena,
                        worker_tokenizer.as_ref(),
                    )?;
                    let scheduler =
                        Scheduler::new(scheduler_config, runner.state_layout().clone(), arena)?;
                    Ok((scheduler, runner))
                }) {
                    Ok(bound) => bound,
                    Err(err) => {
                        let _ = startup.send(Err(err));
                        return;
                    }
                };
                if constrained {
                    runner.set_grammar_masks(Arc::clone(&grammar_masks));
                }
                let mut worker = Worker::new(
                    scheduler,
                    runner,
                    worker_tokenizer,
                    cmd_rx,
                    worker_metrics,
                    grammar_masks,
                );
                // Publish the initial arena state before a caller can observe readiness.
                worker.update_metrics();
                if startup.send(Ok(())).is_err() {
                    return;
                }
                let result = worker.run();
                // A successful drain includes runner teardown, not just logical completion.
                if let Err(err) = &result {
                    worker.cmd_rx.close();
                    worker.fail_all(&err.to_string());
                    eprintln!("ribn: execution owner failed: {err}");
                }
                #[cfg(feature = "step-trace")]
                let timings = std::mem::take(&mut worker.trace);
                drop(worker);
                drop(owner);
                if let Ok(Some(receipt)) = result {
                    #[cfg(feature = "step-trace")]
                    let _ = trace.set(timings);
                    report.send_replace(Some(receipt));
                }
            })?;
        ready
            .recv()
            .map_err(|_| RibnError::Execution("execution worker failed during startup".into()))??;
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
        self.admission.is_closed()
    }

    #[must_use]
    pub fn is_ready(&self) -> bool {
        !self.is_draining() && !self.cmd_tx.is_closed()
    }

    fn reserve_request(&self) -> Result<Arc<OwnedSemaphorePermit>> {
        if !self.is_ready() {
            return Err(RibnError::CapacityExceeded(
                "execution owner unavailable".into(),
            ));
        }
        let lease = Arc::new(
            self.admission
                .clone()
                .try_acquire_owned()
                .map_err(|_| RibnError::CapacityExceeded("request slots exhausted".into()))?,
        );
        Ok(lease)
    }

    /// Share the model's exact processor with an adapter.
    #[must_use]
    pub fn tokenizer(&self) -> Arc<dyn TokenizerBridge> {
        self.tokenizer.clone()
    }

    /// Greedy completion of a literal text prompt. Requires a Tokio runtime.
    pub async fn generate(
        &self,
        prompt: impl Into<String>,
        max_tokens: u32,
    ) -> Result<RequestStream> {
        self.submit(EngineRequest {
            prompt: prompt.into(),
            prompt_tokens: None,
            sampling: SamplingParams {
                max_tokens,
                ..SamplingParams::default()
            },
            stop: Vec::new(),
            response_schema: None,
        })
        .await
    }

    /// Nonblocking admission. Reject excess work before tokenization or grammar compilation.
    pub async fn submit(&self, request: EngineRequest) -> Result<RequestStream> {
        self.submit_reserved(request, self.reserve_request()?, Instant::now())
            .await
    }

    /// Prepare structural IDs under the same admission permit as generation.
    /// Recipient filtering precedes delivery. When a reasoning delimiter is
    /// returned, the caller separates the two visible channels by token ID.
    pub async fn submit_chat(
        &self,
        messages: Vec<(String, String)>,
        effort: Option<String>,
        sampling: SamplingParams,
    ) -> Result<(RequestStream, Option<u32>)> {
        let enqueued = Instant::now();
        let lease = self.reserve_request()?;
        if messages.len() > 2
            || messages
                .iter()
                .any(|(role, content)| role.len() > 16 || content.len() > 32 * 1024)
            || effort.as_ref().is_some_and(|s| s.len() > 16)
        {
            return Err(RibnError::InvalidArgument(
                "single-turn chat input exceeds limits".into(),
            ));
        }
        let messages = messages
            .into_iter()
            .map(|(role, content)| (role.into_boxed_str(), content.into_boxed_str()))
            .collect::<Vec<_>>();
        let effort = effort.map(String::into_boxed_str);
        let tokenizer = self.tokenizer.clone();
        let (lease, prompt) = tokio::task::spawn_blocking(move || {
            let processor = tokenizer
                .token_chat()
                .ok_or_else(|| RibnError::InvalidArgument("structural chat unsupported".into()))?;
            let pairs = messages
                .iter()
                .map(|(role, content)| (role.as_ref(), content.as_ref()))
                .collect::<Vec<_>>();
            processor
                .prepare(&pairs, effort.as_deref())
                .map(|p| (lease, p))
        })
        .await
        .map_err(|err| RibnError::Execution(format!("chat preparation failed: {err}")))??;
        let request = EngineRequest {
            prompt: String::new(),
            prompt_tokens: Some(prompt.ids),
            sampling,
            stop: Vec::new(),
            response_schema: None,
        };
        let mut stream = self.submit_reserved(request, lease, enqueued).await?;
        let end = match prompt.output {
            ChatOutput::Plain => None,
            ChatOutput::ReasoningUntil(id) => Some(id),
            ChatOutput::Filtered(filter) => {
                stream.filter = Some(filter);
                None
            }
        };
        Ok((stream, end))
    }

    async fn submit_reserved(
        &self,
        request: EngineRequest,
        lease: Arc<OwnedSemaphorePermit>,
        enqueued: Instant,
    ) -> Result<RequestStream> {
        let req_id = RequestId(self.next_req_id.fetch_add(1, Ordering::Relaxed));
        let EngineRequest {
            prompt,
            prompt_tokens,
            sampling,
            stop,
            response_schema,
        } = request;
        if self
            .max_output_tokens
            .is_some_and(|cap| sampling.max_tokens > cap)
        {
            return Err(RibnError::InvalidArgument(
                "max_tokens exceeds server limit".into(),
            ));
        }
        let max_model_len = self.max_model_len;
        if prompt.len() > MAX_PROMPT_BYTES
            || prompt_tokens
                .as_ref()
                .is_some_and(|ids| ids.len() > max_model_len as usize)
        {
            return Err(RibnError::InvalidArgument(
                "prompt exceeds input limit".into(),
            ));
        }
        let stop = StopMatcher::new(stop)?;
        let prompt = prompt.into_boxed_str();
        let prompt_tokens = prompt_tokens.map(Vec::into_boxed_slice);
        let schema = response_schema.map(|value| value.to_string());
        if schema.as_ref().is_some_and(|s| s.len() > MAX_SCHEMA_BYTES) {
            return Err(RibnError::InvalidArgument("schema exceeds 64 KiB".into()));
        }
        let tokenizer = self.tokenizer.clone();
        let factory = self.grammar_factory.clone();
        let (lease, tokens, grammar, sampling) = tokio::task::spawn_blocking(move || {
            let tokens = match prompt_tokens {
                Some(ids) => ids.into_vec(),
                None => tokenizer.encode(&prompt, true)?,
            };
            sampling.validate(tokens.len(), max_model_len)?;
            let vocab = tokenizer.vocab_size();
            if tokens.iter().any(|&id| id as usize >= vocab) {
                return Err(RibnError::InvalidArgument(
                    "prompt token outside vocabulary".into(),
                ));
            }
            let grammar = schema
                .map(|s| RequestGrammar::compile(factory.as_deref(), &s, req_id))
                .transpose()?;
            Ok((lease, tokens, grammar, sampling))
        })
        .await
        .map_err(|err| RibnError::Execution(format!("preparation failed: {err}")))??;
        let grammar_cancel = grammar.as_ref().map(|g| g.cancel.clone());
        let (tx, rx) = mpsc::channel(REQUEST_CHANNEL_CAPACITY + TERMINAL_SLOTS);
        let delivery = Delivery {
            tx,
            prompt_tokens: tokens.len(),
            cached_tokens: None,
            _lease: lease.clone(),
        };
        let spec = RequestSpec {
            req_id,
            namespace: PrefixNamespace {
                model_id: self.model_id,
                adapter_id: None,
                tenant_salt: 0,
            },
            prompt: tokens.into_boxed_slice().into_vec(),
            sampling,
            eos_token_ids: self.tokenizer.eos_token_ids().to_vec(),
            grammar_mask: grammar.as_ref().map(|g| g.handle),
        };
        let msg = Box::new(SubmitMsg {
            req_id,
            spec,
            delivery,
            grammar,
            stop,
            enqueued,
        });
        self.publish(msg)?;
        Ok(RequestStream {
            req_id,
            rx,
            grammar_cancel,
            _lease: lease,
            terminal: false,
            filter: None,
        })
    }

    fn publish(&self, msg: Box<SubmitMsg>) -> Result<()> {
        let _guard = self.publication.lock().expect("publication lock");
        if self.is_draining() {
            return Err(RibnError::CapacityExceeded("server draining".into()));
        }
        self.cmd_tx
            .try_send(EngineCommand::Submit(msg))
            .map_err(|_| RibnError::CapacityExceeded("execution queue unavailable".into()))?;
        self.metrics.requests_total.fetch_add(1, Ordering::Relaxed);
        Ok(())
    }

    /// A cancelled waiter cannot lose the drain command. Every waiter, including
    /// a later caller after worker exit, observes the same final report.
    pub async fn drain(&self) -> Result<DrainReport> {
        let mut rx = self.drained.clone();
        if !self.is_draining() {
            let permit = self.cmd_tx.reserve().await;
            let _guard = self.publication.lock().expect("publication lock");
            if !self.is_draining() {
                let permit = permit
                    .map_err(|_| RibnError::Execution("worker exited before drain".into()))?;
                self.admission.close();
                permit.send(EngineCommand::Drain);
            }
        }
        let report = rx
            .wait_for(Option::is_some)
            .await
            .map_err(|_| RibnError::Execution("worker exited before drain report".into()))?;
        Ok(report.expect("checked report"))
    }

    /// Flush unpinned prefix-cache pages and return exact arena accounting (verification hook).
    ///
    /// # Errors
    /// Returns an error if the worker exited unexpectedly.
    pub async fn flush_and_arena_stats(&self) -> Result<ArenaStats> {
        if self.is_draining() {
            return Ok(self.drain().await?.arena);
        }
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
struct Worker<'a> {
    scheduler: Scheduler,
    runner: Box<dyn ModelRunner + 'a>,
    cmd_rx: mpsc::Receiver<EngineCommand>,
    tokenizer: Arc<dyn TokenizerBridge>,
    metrics: Arc<ServerMetrics>,
    grammar_masks: Arc<GrammarMaskRegistry>,
    active: HashMap<RequestId, ActiveRequest>,
    draining: bool,
    completed_total: u64,
    cancelled_total: u64,
    #[cfg(feature = "step-trace")]
    trace: StepTrace,
}

impl<'a> Worker<'a> {
    fn new(
        scheduler: Scheduler,
        runner: Box<dyn ModelRunner + 'a>,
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
            completed_total: 0,
            cancelled_total: 0,
            #[cfg(feature = "step-trace")]
            trace: StepTrace::new(),
        }
    }

    fn handle_command(&mut self, cmd: EngineCommand) -> Result<()> {
        match cmd {
            EngineCommand::Submit(msg) => {
                let SubmitMsg {
                    req_id,
                    spec,
                    delivery,
                    grammar,
                    stop,
                    enqueued,
                } = *msg;
                if delivery.tx.is_closed() {
                    self.cancelled_total += 1;
                    return Ok(());
                }
                if let Err(err) = self.scheduler.enqueue(spec) {
                    delivery.terminal(StreamEvent::Failed {
                        message: err.to_string(),
                    });
                    return Ok(());
                }
                self.active.insert(
                    req_id,
                    ActiveRequest {
                        delivery,
                        grammar,
                        stop,
                        decoder: Utf8StreamDecoder::new(),
                        enqueued,
                        last_token: None,
                        generated: 0,
                    },
                );
            }
            EngineCommand::Flush(tx) => {
                self.scheduler.flush_unpinned_prefix_cache()?;
                let _ = tx.send(self.arena_stats());
            }
            EngineCommand::Drain => self.draining = true,
        }
        Ok(())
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

    /// Never reclaim pages while the synchronous runner is executing.
    fn finish_cancelled(&mut self, req_id: RequestId) -> Result<()> {
        if let Some(ar) = self.active.remove(&req_id) {
            Self::drop_grammar_mask(&ar, &self.grammar_masks);
            self.scheduler.cancel_request(req_id)?;
            ar.delivery.terminal(StreamEvent::Finished {
                reason: FinishReason::Cancelled,
                prompt_tokens: ar.delivery.prompt_tokens,
                cached_tokens: ar.delivery.cached_tokens,
                completion_tokens: ar.generated,
            });
            self.cancelled_total += 1;
        }
        Ok(())
    }

    fn update_metrics(&mut self) {
        let arena = self.scheduler.arena();
        self.metrics
            .active_requests
            .store(self.scheduler.running_len() as u64, Ordering::Relaxed);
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

    fn run_step(&mut self) -> Result<()> {
        let checkpoint = self.runner.checkpoint();
        let track = checkpoint.is_some();
        let plan = self
            .scheduler
            .plan_with_checkpoint(checkpoint)?
            .ok_or_else(|| {
                RibnError::Execution("no progress despite reserved synchronous capacity".into())
            })?;

        // Pre-step grammar validation: a cancelled matcher aborts the request immediately.
        let cancelled = self.validate_step_grammars(&plan)?;
        if !cancelled.is_empty() && cancelled.len() == plan.seqs.len() {
            // Every sequence was cancelled pre-step: settle the planned step
            // without executing it, so the scheduler is not left wedged on an
            // in-flight plan that will never complete.
            return self.scheduler.abandon_in_flight_step();
        }
        // Partial cancellation: execute only the surviving sequences. The
        // scheduler still holds the full plan; `complete_step` treats rows
        // for post-plan-cancelled sequences as legitimately absent.
        let exec_plan = if cancelled.is_empty() {
            plan
        } else {
            ribn_core::StepPlan {
                seqs: plan
                    .seqs
                    .iter()
                    .filter(|s| !cancelled.contains(&RequestId(s.req_id)))
                    .cloned()
                    .collect(),
                step_id: plan.step_id,
            }
            .into()
        };

        #[cfg(feature = "step-trace")]
        let start = Instant::now();
        let output = self.runner.execute_step(&exec_plan)?;
        #[cfg(feature = "step-trace")]
        self.record_step(&exec_plan, start, Instant::now());
        let events = self.scheduler.complete_step(output)?;
        if track {
            for seq in &exec_plan.seqs {
                let restored = matches!(
                    seq.checkpoint,
                    Some(ribn_core::runner::CheckpointOp::Restore(_))
                );
                if (restored || seq.position_offset == 0)
                    && let Some(ar) = self.active.get_mut(&RequestId(seq.req_id))
                {
                    ar.delivery.cached_tokens = Some(seq.position_offset as usize);
                }
            }
        }
        for event in events {
            self.dispatch_event(event)?;
        }
        Ok(())
    }

    /// Validate grammar matchers for every planned sequence, publishing each
    /// sequence's current mask for the runner and cancelling aborted requests.
    /// Returns the cancelled request ids (their scheduler state is already reclaimed).
    fn validate_step_grammars(&mut self, plan: &ribn_core::StepPlan) -> Result<Vec<RequestId>> {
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
            self.finish_cancelled(*id)?;
        }
        Ok(cancelled)
    }

    fn dispatch_event(&mut self, event: StepEvent) -> Result<()> {
        match event {
            StepEvent::Token {
                req_id,
                token_id,
                logprobs,
            } => {
                self.dispatch_token(req_id, token_id, logprobs)?;
            }
            StepEvent::Finished {
                req_id,
                reason,
                prompt_tokens,
                generated_tokens,
            } => {
                let Some(mut ar) = self.active.remove(&req_id) else {
                    return Ok(());
                };
                Self::drop_grammar_mask(&ar, &self.grammar_masks);
                let tail = ar.decoder.finish();
                let tail = match ar.stop.as_mut() {
                    Some(stop) => format!("{}{}", stop.finish(), tail),
                    None => tail,
                };
                if !tail.is_empty() {
                    ar.delivery.terminal(StreamEvent::Token {
                        token_id: None,
                        text: tail,
                        logprobs: None,
                    });
                }
                ar.delivery.terminal(StreamEvent::Finished {
                    reason,
                    prompt_tokens,
                    cached_tokens: ar.delivery.cached_tokens,
                    completion_tokens: generated_tokens,
                });
                self.completed_total += 1;
            }
        }
        Ok(())
    }

    /// Deliver one sampled token: grammar advance, decoding, stop matching, timings, and
    /// disconnect detection.
    fn dispatch_token(
        &mut self,
        req_id: RequestId,
        token_id: u32,
        logprobs: Option<TokenLogprobs>,
    ) -> Result<()> {
        if !self.active.contains_key(&req_id) {
            return Ok(());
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
            self.finish_cancelled(req_id)?;
            return Ok(());
        }
        // The EOS terminator is not content: never attach a logprobs entry
        // to it (clients see logprobs for generated content tokens only).
        let logprobs = if is_eos { None } else { logprobs };

        let bytes = match self.tokenizer.token_bytes(token_id) {
            Ok(bytes) if bytes.len() <= MAX_TOKEN_BYTES => bytes,
            _ => {
                let ar = self.active.remove(&req_id).expect("presence checked");
                Self::drop_grammar_mask(&ar, &self.grammar_masks);
                self.scheduler.cancel_request(req_id)?;
                ar.delivery.terminal(StreamEvent::Failed {
                    message: "invalid or oversized token piece".into(),
                });
                return Ok(());
            }
        };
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
                ar.delivery.terminal(StreamEvent::Token {
                    token_id: Some(token_id),
                    text,
                    logprobs,
                });
            }
            if let Some(ar) = self.active.remove(&req_id) {
                Self::drop_grammar_mask(&ar, &self.grammar_masks);
                self.scheduler.cancel_request(req_id)?;
                ar.delivery.terminal(StreamEvent::Finished {
                    reason: FinishReason::Stop,
                    prompt_tokens: ar.delivery.prompt_tokens,
                    cached_tokens: ar.delivery.cached_tokens,
                    completion_tokens: ar.generated + 1,
                });
                self.completed_total += 1;
            }
            return Ok(());
        }

        let ar = self.active.get_mut(&req_id).expect("presence checked");
        if let Some(previous) = ar.last_token.replace(Instant::now()) {
            self.metrics
                .itl_ms_sum
                .fetch_add(instant_ms(previous), Ordering::Relaxed);
            self.metrics.itl_count.fetch_add(1, Ordering::Relaxed);
        } else {
            self.metrics
                .ttft_ms_sum
                .fetch_add(instant_ms(ar.enqueued), Ordering::Relaxed);
            self.metrics.ttft_count.fetch_add(1, Ordering::Relaxed);
        }
        ar.generated += 1;
        let send_failed = !ar.delivery.token(StreamEvent::Token {
            token_id: Some(token_id),
            text,
            logprobs,
        });
        if send_failed {
            self.finish_cancelled(req_id)?;
        }
        Ok(())
    }

    fn fail_all(&mut self, message: &str) {
        for (_, ar) in self.active.drain() {
            Self::drop_grammar_mask(&ar, &self.grammar_masks);
            ar.delivery.terminal(StreamEvent::Failed {
                message: message.to_owned(),
            });
        }
        self.metrics.active_requests.store(0, Ordering::Relaxed);
    }
}

impl Worker<'_> {
    fn run(&mut self) -> Result<Option<DrainReport>> {
        let mut abandoned = Vec::new();
        loop {
            if self.active.is_empty() && !self.draining {
                let Some(cmd) = self.cmd_rx.blocking_recv() else {
                    break;
                };
                self.handle_command(cmd)?;
            }
            // A producer that continuously refills the channel cannot starve a step.
            for _ in 0..COMMAND_CHANNEL_CAPACITY {
                let Ok(cmd) = self.cmd_rx.try_recv() else {
                    break;
                };
                self.handle_command(cmd)?;
            }
            abandoned.extend(self.active.iter().filter_map(|(&id, ar)| {
                (ar.delivery.tx.is_closed() || ar.delivery.tx.capacity() <= TERMINAL_SLOTS)
                    .then_some(id)
            }));
            for id in abandoned.drain(..) {
                self.finish_cancelled(id)?;
            }
            if !self.active.is_empty() {
                self.run_step()?;
            }
            self.update_metrics();
            if self.drain_ready() {
                self.scheduler.flush_unpinned_prefix_cache()?;
                self.update_metrics();
                let arena = self.arena_stats();
                if arena.free_pages != arena.total_pages {
                    return Err(RibnError::Execution("drain left live pages".into()));
                }
                return Ok(Some(DrainReport {
                    completed_requests: self.completed_total,
                    cancelled_requests: self.cancelled_total,
                    arena,
                }));
            }
        }
        Ok(None)
    }
}

impl Drop for Worker<'_> {
    fn drop(&mut self) {
        self.cmd_rx.close();
        self.fail_all("serving engine worker exited");
        self.metrics.waiting_requests.store(0, Ordering::Relaxed);
    }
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
