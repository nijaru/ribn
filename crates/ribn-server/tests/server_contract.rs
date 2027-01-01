//! Contract tests for the Ribn v2 HTTP serving surface: real `llguidance` grammars over a real
//! `TokTrie`, a byte-level `TokenizerBridge`, a deterministic mock `ModelRunner`, and a real
//! `PageArena`-backed `Scheduler`. Includes the mid-stream disconnect stress test proving zero
//! page leaks after drain + flush.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use axum::body::{Body, HttpBody as _};
use axum::http::{Request, StatusCode};
use futures_util::StreamExt;
use llguidance::toktrie::{TokRxInfo, TokTrie, TokenId, TokenizerEnv};
use ribn_core::text::{ChatFilter, ChatOutput, ChatPrompt, TokenChat};
use ribn_core::{
    DType, GrammarFactory, GrammarMaskRegistry, ModelRunner, PageArena, Result, StateLayout,
    StateSlotSpec, StepOutput, StepPlan, TokenLogprobs, TokenizerBridge,
};
use ribn_engine::{EngineOptions, ServingEngine};
use ribn_server::api::AppState;
use ribn_server::router::build_router;
use serde_json::{Value, json};
use tower::ServiceExt;

const EOS: u32 = 256;
const MODEL: &str = "test-model";

// ---------------------------------------------------------------------------
// Mock model runner
// ---------------------------------------------------------------------------

/// Deterministic runner emitting a fixed byte payload per request, then EOS.
struct MockRunner {
    layout: StateLayout,
    output: Vec<u32>,
    progress: std::collections::HashMap<u64, usize>,
    fence: u64,
    masks: Option<Arc<GrammarMaskRegistry>>,
    mask_seen: Arc<AtomicBool>,
    fail: bool,
}

impl MockRunner {
    fn new(output: Vec<u32>, mask_seen: Arc<AtomicBool>) -> Self {
        Self {
            layout: test_layout(),
            output,
            progress: std::collections::HashMap::new(),
            fence: 0,
            masks: None,
            mask_seen,
            fail: false,
        }
    }
}

impl ModelRunner for MockRunner {
    fn state_layout(&self) -> &StateLayout {
        &self.layout
    }

    fn execute_step(&mut self, plan: &StepPlan) -> Result<StepOutput> {
        if self.fail {
            return Err(ribn_core::RibnError::Execution(
                "injected runner failure".into(),
            ));
        }
        self.fence += 1;
        let mut sampled = Vec::new();
        let mut logprob_rows: Vec<ribn_core::RequestTopLogprobs> = Vec::new();
        {
            for seq in &plan.seqs {
                let entry = self.progress.entry(seq.req_id).or_insert(0);
                if !seq.emit_token {
                    continue;
                }
                // Observe engine-published masks (plumbing proof): the real
                // runners consume these; the mock only records presence.
                if let Some(handle) = seq.grammar_mask
                    && let Some(registry) = &self.masks
                    && registry.get(handle).is_some()
                {
                    self.mask_seen.store(true, Ordering::Relaxed);
                }
                let token = if *entry < self.output.len() {
                    let token = self.output[*entry];
                    *entry += 1;
                    token
                } else {
                    EOS
                };
                sampled.push((seq.req_id, vec![token]));
                if let Some(k) = seq.sampling.top_logprobs {
                    let mut top = vec![(token, -0.5), (0, -1.25)];
                    top.truncate(usize::from(k));
                    logprob_rows.push((
                        seq.req_id,
                        TokenLogprobs {
                            sampled_logprob: -0.5,
                            top,
                        },
                    ));
                }
            }
        }
        Ok(StepOutput {
            step_id: plan.step_id,
            fence_id: ribn_core::FenceId(self.fence),
            sampled_tokens: sampled,
            top_logprobs: (!logprob_rows.is_empty()).then_some(logprob_rows),
        })
    }

    fn retire_request(&mut self, req_id: u64) {
        self.progress
            .remove(&req_id)
            .expect("retired an unknown request");
    }

    fn set_grammar_masks(&mut self, masks: Arc<GrammarMaskRegistry>) {
        self.masks = Some(masks);
    }
}

// ---------------------------------------------------------------------------
// Byte-level tokenizer bridge + grammar tokenizer env
// ---------------------------------------------------------------------------

struct ByteTokenizer;

impl TokenizerBridge for ByteTokenizer {
    fn encode(&self, text: &str, _add_special_tokens: bool) -> Result<Vec<u32>> {
        Ok(text.as_bytes().iter().map(|&b| u32::from(b)).collect())
    }

    fn token_bytes(&self, token_id: u32) -> Result<Vec<u8>> {
        if token_id == EOS {
            Ok(Vec::new())
        } else {
            Ok(vec![u8::try_from(token_id).map_err(|_| {
                ribn_core::RibnError::InvalidArgument(format!("token {token_id} out of byte range"))
            })?])
        }
    }

    fn eos_token_ids(&self) -> &[u32] {
        &[EOS]
    }

    fn vocab_size(&self) -> usize {
        257
    }
}

/// Real `llguidance` `TokTrie` over single-byte tokens (0..=255, EOS = 255 inside the trie).
struct ByteTokEnv {
    trie: TokTrie,
}

impl TokenizerEnv for ByteTokEnv {
    fn tok_trie(&self) -> &TokTrie {
        &self.trie
    }

    fn tokenize_bytes(&self, s: &[u8]) -> Vec<TokenId> {
        s.iter().map(|&b| TokenId::from(b)).collect()
    }
}

fn byte_grammar_factory() -> Arc<GrammarFactory> {
    let words: Vec<Vec<u8>> = (0..=255u8).map(|b| vec![b]).collect();
    let info = TokRxInfo::new(256, 255);
    let trie = TokTrie::from(&info, &words);
    let env: llguidance::toktrie::TokEnv = Arc::new(ByteTokEnv { trie });
    Arc::new(GrammarFactory::new(&env).expect("grammar factory builds"))
}

// ---------------------------------------------------------------------------
// Shared setup
// ---------------------------------------------------------------------------

fn test_layout() -> StateLayout {
    StateLayout::new(
        vec![StateSlotSpec::KvCache {
            num_kv_heads: 1,
            head_dim: 64,
            dtype: DType::Fp16,
            unified_k_as_v: false,
            window: None,
            prefix_cacheable: true,
        }],
        64,
    )
    .expect("valid layout")
}

fn test_arena() -> PageArena {
    PageArena::new(ribn_core::MemoryRegionId(0), ribn_core::PAGE_SIZE_64K, 256)
        .expect("valid arena")
}

fn scheduler_config() -> ribn_core::SchedulerConfig {
    ribn_core::SchedulerConfig {
        max_tokens_per_step: 512,
        max_concurrency: 16,
        max_model_len: 1024,
        max_wait_steps: 16,
        prefill_cap_when_decoding: 0,
        fixed_prefill_chunk: None,
    }
}

#[tokio::test]
async fn local_runner_startup_and_teardown_bracket_readiness() {
    struct Local<'a>(&'a StateLayout, std::rc::Rc<()>);
    impl ModelRunner for Local<'_> {
        fn state_layout(&self) -> &StateLayout {
            self.0
        }
        fn execute_step(&mut self, _: &StepPlan) -> Result<StepOutput> {
            unreachable!()
        }
    }
    impl Drop for Local<'_> {
        fn drop(&mut self) {
            assert_eq!(std::rc::Rc::strong_count(&self.1), 1);
        }
    }

    struct LostOwner(StateLayout);
    impl Drop for LostOwner {
        fn drop(&mut self) {
            panic!("injected owner teardown failure");
        }
    }

    let options = || EngineOptions {
        max_requests: 1,
        max_output_tokens: None,
        scheduler_config: scheduler_config(),
        arena: test_arena(),
        tokenizer: Arc::new(ByteTokenizer),
        grammar_factory: None,
        grammar_masks: None,
        model_name: MODEL.to_owned(),
        model_fingerprint: 0,
    };
    let failed = ServingEngine::with_local_runner(options(), (), |()| {
        Err(ribn_core::RibnError::InvalidConfig("bind failed".into()))
    });
    assert!(matches!(failed,Err(ribn_core::RibnError::InvalidConfig(msg)) if msg=="bind failed"));

    let layout = Arc::new(test_layout());
    let engine = ServingEngine::with_local_runner(options(), layout.clone(), |owner| {
        Ok(Box::new(Local(owner, std::rc::Rc::new(()))))
    })
    .unwrap();
    assert!(engine.is_ready());
    engine.drain().await.unwrap();
    assert_eq!(Arc::strong_count(&layout), 1);

    // Even with every page free, losing the owner during teardown must
    // withhold the receipt from both current and future drain waiters.
    let engine = ServingEngine::with_local_runner(options(), LostOwner(test_layout()), |owner| {
        Ok(Box::new(Local(&owner.0, std::rc::Rc::new(()))))
    })
    .unwrap();
    assert!(engine.drain().await.is_err());
    assert!(engine.drain().await.is_err());
    assert!(!engine.is_ready());
}

/// Spawn an engine serving the mock output payload and wrap it in the HTTP app state.
fn setup(
    output: Vec<u32>,
    grammar: bool,
) -> (Arc<AppState>, Arc<AtomicBool>, Arc<GrammarMaskRegistry>) {
    setup_with(output, grammar, 256, false)
}

fn setup_with(
    output: Vec<u32>,
    grammar: bool,
    max_requests: usize,
    fail: bool,
) -> (Arc<AppState>, Arc<AtomicBool>, Arc<GrammarMaskRegistry>) {
    setup_tokenizer(output, grammar, max_requests, fail, Arc::new(ByteTokenizer))
}

fn setup_tokenizer(
    output: Vec<u32>,
    grammar: bool,
    max_requests: usize,
    fail: bool,
    tokenizer: Arc<dyn TokenizerBridge>,
) -> (Arc<AppState>, Arc<AtomicBool>, Arc<GrammarMaskRegistry>) {
    let mask_seen = Arc::new(AtomicBool::new(false));
    let grammar_masks = Arc::new(GrammarMaskRegistry::default());
    let engine = ServingEngine::new(
        EngineOptions {
            max_requests,
            max_output_tokens: None,
            scheduler_config: scheduler_config(),
            arena: test_arena(),
            tokenizer: tokenizer.clone(),
            grammar_factory: grammar.then(byte_grammar_factory),
            grammar_masks: Some(Arc::clone(&grammar_masks)),
            model_name: MODEL.to_owned(),
            model_fingerprint: 0,
        },
        Box::new(MockRunner {
            fail,
            ..MockRunner::new(output, Arc::clone(&mask_seen))
        }),
    )
    .expect("engine spawns");
    (
        Arc::new(AppState {
            message_routes: true,
            engine,
            tokenizer,
            model_name: MODEL.to_owned(),
            default_max_tokens: 64,
        }),
        mask_seen,
        grammar_masks,
    )
}

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

async fn post(app: &axum::Router, path: &str, body: Value) -> axum::response::Response {
    let request = Request::builder()
        .method("POST")
        .uri(path)
        .header("content-type", "application/json")
        .body(Body::from(serde_json::to_vec(&body).expect("json body")))
        .expect("request builder");
    app.clone().oneshot(request).await.expect("oneshot")
}

async fn body_bytes(response: axum::response::Response) -> Vec<u8> {
    axum::body::to_bytes(response.into_body(), usize::MAX)
        .await
        .expect("body bytes")
        .to_vec()
}

fn chat_body(stream: bool, extra: Value) -> Value {
    let mut body = json!({
        "model": MODEL,
        "messages": [{ "role": "user", "content": "hi" }],
        "stream": stream,
        "max_tokens": 8,
    });
    if let (Value::Object(base), Value::Object(patch)) = (&mut body, extra) {
        for (key, value) in patch {
            base.insert(key, value);
        }
    }
    body
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[tokio::test]
async fn embedded_greedy_stream_finishes_once_and_drain_closes_admission() {
    use ribn_engine::{FinishReason, StreamEvent};
    let (state, _, _) = setup_with(vec![97; 2], false, 1, false);
    let engine = &state.engine;
    let cold = engine.metrics().snapshot();
    assert!(cold.arena_total_pages > 0);
    assert_eq!(cold.arena_page_bytes, ribn_core::PAGE_SIZE_64K as u64);
    assert_eq!(cold.checkpoint_capacity_bytes, 0);
    assert_eq!(cold.arena_free_pages, cold.arena_total_pages);
    assert_eq!(cold.arena_pending_free_pages, 0);
    assert!(engine.generate("hi", 0).await.is_err());
    for _ in 0..2 {
        let mut request = engine.generate("hi", 2).await.unwrap();
        for _ in 0..2 {
            assert!(matches!(request.recv().await,
                Some(StreamEvent::Token { token_id: Some(97), text, .. }) if text == "a"));
        }
        assert!(matches!(
            request.recv().await,
            Some(StreamEvent::Finished {
                reason: FinishReason::Length,
                completion_tokens: 2,
                ..
            })
        ));
        assert!(request.recv().await.is_none());
        drop(request);
        // The worker may still hold its half of the lease after sending Finished.
        engine.flush_and_arena_stats().await.unwrap();
    }
    assert_eq!(engine.drain().await.unwrap().completed_requests, 2);
    assert!(engine.generate("hi", 2).await.is_err());
    let snap = engine.metrics().snapshot();
    assert_eq!(snap.unavailable, 1);
    assert_eq!(snap.requests_total, 2);
    assert_eq!(
        (
            snap.completed_total,
            snap.cancelled_total,
            snap.failed_total
        ),
        (2, 0, 0)
    );
    assert_eq!(snap.slots_exhausted, 0);
    assert_eq!(snap.admission_in_use, 0);
}

#[tokio::test]
async fn settled_inputs_distinguish_prompt_chunks_prefix_hits_and_decode() {
    let (state, _, _) = setup(vec![97; 2], false);
    let engine = &state.engine;
    // Both the cold prompt and the branched suffix need two slices at
    // a 512-row budget. An exact repeat still evaluates the last block.
    let branch = "x".repeat(64) + &"y".repeat(576);
    for (prompt, prefill, reused, decode) in [
        ("x".repeat(640), 640, 0, 1),
        (branch.clone(), 1216, 64, 2),
        (branch, 1280, 640, 3),
    ] {
        let mut stream = engine.generate(prompt, 2).await.unwrap();
        let mut finished = false;
        while let Some(event) = stream.recv().await {
            if let ribn_engine::StreamEvent::Finished { cached_tokens, .. } = event {
                assert_eq!(cached_tokens, None, "radix hits are aggregate only");
                finished = true;
            }
        }
        assert!(finished);
        let snap = engine.metrics().snapshot();
        assert_eq!(snap.prefill_tokens_total, prefill);
        assert_eq!(snap.reused_prompt_tokens_total, reused);
        assert_eq!(snap.decode_tokens_total, decode);
        assert_eq!(snap.preparation.count, snap.completed_total);
        assert_eq!(snap.first_runner_wait.count, snap.completed_total);
    }
    let text = engine.metrics().render_prometheus();
    assert!(text.contains("ribn_prefill_tokens_total 1280\n"));
    assert!(text.contains("ribn_reused_prompt_tokens_total 640\n"));
    assert!(text.contains("ribn_decode_tokens_total 3\n"));
}

#[tokio::test]
async fn retained_delivery_holds_admission_and_full_final_mailbox_finishes() {
    let (state, _, _) = setup_with(vec![97; 64], false, 1, false);
    let app = build_router(state.clone());
    let stream = state
        .engine
        .submit(ribn_engine::EngineRequest {
            prompt: "hi".into(),
            prompt_tokens: None,
            sampling: ribn_core::SamplingParams::default(),
            stop: vec!["ab".into()],
            response_schema: None,
        })
        .await
        .unwrap();
    // Stop matching withholds one 'a' until finish. Both tail and terminal must
    // survive even when all 64 ordinary slots are occupied.
    tokio::time::timeout(std::time::Duration::from_secs(5), async {
        while state.engine.metrics().itl_count.load(Ordering::Relaxed) < 63 {
            tokio::task::yield_now().await;
        }
    })
    .await
    .unwrap();
    // Wait for the worker to settle, independently of consuming the stream.
    state.engine.flush_and_arena_stats().await.unwrap();
    let held = state.engine.metrics().snapshot();
    assert_eq!((held.active_requests, held.waiting_requests), (0, 0));
    assert_eq!((held.admission_in_use, held.admission_limit), (1, 1));
    let blocked = post(&app, "/v1/chat/completions", chat_body(false, json!({}))).await;
    assert_eq!(blocked.status(), StatusCode::SERVICE_UNAVAILABLE);
    let rejected = state.engine.metrics().snapshot();
    assert_eq!(rejected.requests_total, 1);
    assert_eq!(rejected.slots_exhausted, 1);
    assert_eq!((rejected.queue_full, rejected.unavailable), (0, 0));
    let metrics = app
        .clone()
        .oneshot(
            Request::builder()
                .uri("/metrics")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    let metrics = String::from_utf8(body_bytes(metrics).await).unwrap();
    for sample in [
        "ribn_admission_limit 1",
        "ribn_admission_in_use 1",
        "ribn_admission_slots_exhausted_total 1",
    ] {
        assert!(metrics.lines().any(|line| line == sample));
    }
    let events = stream.collect::<Vec<_>>().await;
    assert_eq!(events.len(), 66);
    assert_eq!(state.engine.metrics().snapshot().admission_in_use, 0);
    assert!(matches!(
        &events[64],
        ribn_engine::StreamEvent::Token { token_id: None, text, logprobs: None } if text == "a"
    ));
    assert!(matches!(
        events.last(),
        Some(ribn_engine::StreamEvent::Finished {
            prompt_tokens: 2,
            completion_tokens: 64,
            ..
        })
    ));
    let good = post(&app, "/v1/chat/completions", chat_body(false, json!({}))).await;
    assert_eq!(good.status(), StatusCode::OK);
    let (first, second) = tokio::join!(state.engine.drain(), state.engine.drain());
    let first = first.unwrap();
    assert_eq!(first, second.unwrap());
    assert_eq!(first, state.engine.drain().await.unwrap());
    assert_eq!(first.completed_requests, 2);
}

struct GatedEngine {
    engine: ServingEngine,
    running: tokio::sync::oneshot::Receiver<()>,
    release: std::sync::mpsc::Sender<()>,
    mixed: Arc<AtomicBool>,
    retired: tokio::sync::mpsc::UnboundedReceiver<u64>,
}

fn gated_engine(max_requests: usize, fail: bool) -> GatedEngine {
    gated_output(max_requests, fail, vec![97; 200])
}

fn gated_output(max_requests: usize, fail: bool, output: Vec<u32>) -> GatedEngine {
    struct Blocked {
        runner: MockRunner,
        retired: tokio::sync::mpsc::UnboundedSender<u64>,
        fail: bool,
        mixed: Arc<AtomicBool>,
        entered: Option<tokio::sync::oneshot::Sender<()>>,
        release: std::sync::mpsc::Receiver<()>,
    }
    impl ModelRunner for Blocked {
        fn state_layout(&self) -> &StateLayout {
            self.runner.state_layout()
        }
        fn execute_step(&mut self, plan: &StepPlan) -> Result<StepOutput> {
            if let Some(entered) = self.entered.take() {
                entered.send(()).unwrap();
                self.release
                    .recv_timeout(std::time::Duration::from_secs(10))
                    .unwrap();
            }
            if plan.seqs.len() > 1 {
                self.mixed.store(true, Ordering::Relaxed);
            }
            let output = self.runner.execute_step(plan)?;
            if self.fail {
                return Err(ribn_core::RibnError::Execution(
                    "fault after binding".into(),
                ));
            }
            Ok(output)
        }
        fn retire_request(&mut self, req_id: u64) {
            self.runner.retire_request(req_id);
            let _ = self.retired.send(req_id);
        }
    }
    let (entered, running) = tokio::sync::oneshot::channel();
    let (release, resume) = std::sync::mpsc::channel();
    let (notify, retired) = tokio::sync::mpsc::unbounded_channel();
    let mixed = Arc::new(AtomicBool::new(false));
    let engine = ServingEngine::new(
        EngineOptions {
            max_requests,
            max_output_tokens: None,
            scheduler_config: scheduler_config(),
            arena: test_arena(),
            tokenizer: Arc::new(ByteTokenizer),
            grammar_factory: None,
            grammar_masks: None,
            model_name: MODEL.to_owned(),
            model_fingerprint: 0,
        },
        Box::new(Blocked {
            runner: MockRunner::new(output, Arc::default()),
            fail,
            retired: notify,
            mixed: mixed.clone(),
            entered: Some(entered),
            release: resume,
        }),
    )
    .unwrap();
    GatedEngine {
        engine,
        running,
        release,
        mixed,
        retired,
    }
}

#[tokio::test]
async fn drain_retires_worker_without_releasing_a_blocked_preparation_lease() {
    struct Held {
        entered: tokio::sync::Notify,
        release: std::sync::Mutex<std::sync::mpsc::Receiver<()>>,
    }
    impl TokenizerBridge for Held {
        fn encode(&self, text: &str, special: bool) -> Result<Vec<u32>> {
            self.entered.notify_one();
            self.release
                .lock()
                .unwrap()
                .recv_timeout(std::time::Duration::from_secs(5))
                .unwrap();
            ByteTokenizer.encode(text, special)
        }
        fn token_bytes(&self, id: u32) -> Result<Vec<u8>> {
            ByteTokenizer.token_bytes(id)
        }
        fn eos_token_ids(&self) -> &[u32] {
            ByteTokenizer.eos_token_ids()
        }
        fn vocab_size(&self) -> usize {
            ByteTokenizer.vocab_size()
        }
    }
    let (release, gate) = std::sync::mpsc::channel();
    let held = Arc::new(Held {
        entered: tokio::sync::Notify::new(),
        release: std::sync::Mutex::new(gate),
    });
    let (state, ..) = setup_tokenizer(vec![97], false, 2, false, held.clone());
    let peer = state.clone();
    let preparing = tokio::spawn(async move { peer.engine.generate("blocked", 1).await });
    held.entered.notified().await;
    let engine = &state.engine;
    let report = engine.drain().await.unwrap();
    assert_eq!(report.arena.free_pages, report.arena.total_pages);
    assert_eq!(engine.metrics().snapshot().admission_in_use, 1);
    assert!(engine.generate("late", 1).await.is_err());
    release.send(()).unwrap();
    assert!(preparing.await.unwrap().is_err());
    let snap = engine.metrics().snapshot();
    assert_eq!(
        (snap.requests_total, snap.admission_in_use, snap.unavailable),
        (0, 0, 2)
    );
}

#[tokio::test]
async fn drain_waits_for_execution_and_keeps_published_work() {
    let GatedEngine {
        engine,
        running,
        release,
        ..
    } = gated_engine(3, false);
    let active = engine.generate("active", 1).await.unwrap();
    running.await.unwrap();
    let queued = engine.generate("queued", 1).await.unwrap();
    engine.begin_drain();
    assert!(!engine.is_ready());
    assert!(engine.generate("late", 1).await.is_err());
    tokio::select! {
        biased;
        result = engine.drain() => panic!("premature drain: {result:?}"),
        () = std::future::ready(()) => {}
    }
    release.send(()).unwrap();
    let report = engine.drain().await.unwrap();
    assert_eq!(report.completed_requests, 2);
    assert_eq!(report.arena.free_pages, report.arena.total_pages);
    assert_eq!(engine.metrics().snapshot().admission_in_use, 2);
    drop((active, queued));
    assert_eq!(engine.metrics().snapshot().admission_in_use, 0);
}

#[tokio::test]
async fn disconnect_during_non_emitting_chunk_retires_without_another_step() {
    let GatedEngine {
        engine,
        running,
        release,
        mut retired,
        ..
    } = gated_engine(1, false);
    let stream = engine.generate("a".repeat(600), 1).await.unwrap();
    let id = stream.req_id().0;
    running.await.unwrap();
    drop(stream);
    assert!(retired.try_recv().is_err());
    release.send(()).unwrap();
    // No replacement, drain marker or probe to wake the worker.
    assert_eq!(
        tokio::time::timeout(std::time::Duration::from_secs(5), retired.recv())
            .await
            .unwrap(),
        Some(id)
    );
    let report = engine.drain().await.unwrap();
    assert_eq!(report.cancelled_requests, 1);
    assert_eq!(engine.metrics().snapshot().prefill_tokens_total, 512);
    assert_eq!(retired.recv().await, None);
}

#[tokio::test]
async fn stop_and_local_failure_retire_before_terminal_delivery() {
    use ribn_engine::{FinishReason, StreamEvent};
    for token in [97, 999] {
        let GatedEngine {
            engine,
            running,
            release,
            mut retired,
            ..
        } = gated_output(1, false, vec![token]);
        let mut stream = engine
            .submit(ribn_engine::EngineRequest {
                prompt: "hi".into(),
                prompt_tokens: None,
                sampling: ribn_core::SamplingParams {
                    max_tokens: 1,
                    ..Default::default()
                },
                stop: vec!["a".into()],
                response_schema: None,
            })
            .await
            .unwrap();
        running.await.unwrap();
        release.send(()).unwrap();
        let event = stream.recv().await.unwrap();
        assert!(matches!(
            (token, event),
            (
                97,
                StreamEvent::Finished {
                    reason: FinishReason::Stop,
                    ..
                }
            ) | (999, StreamEvent::Failed { .. })
        ));
        assert_eq!(retired.try_recv().unwrap(), stream.req_id().0);
        let report = engine.drain().await.unwrap();
        assert_eq!(report.arena.free_pages, report.arena.total_pages);
        assert_eq!(retired.recv().await, None);
    }
}

#[tokio::test]
async fn cancelled_while_queued_never_samples_runner_entry() {
    let GatedEngine {
        engine,
        running,
        release,
        mut retired,
        ..
    } = gated_engine(2, false);
    let mut active = engine.generate("active", 1).await.unwrap();
    running.await.unwrap();
    drop(engine.generate("cancel", 1).await.unwrap());
    release.send(()).unwrap();
    while active.recv().await.is_some() {}
    let report = engine.drain().await.unwrap();
    assert_eq!(
        (report.completed_requests, report.cancelled_requests),
        (1, 1)
    );
    assert_eq!(retired.recv().await, Some(active.req_id().0));
    assert_eq!(retired.recv().await, None);
    let snap = engine.metrics().snapshot();
    assert_eq!(snap.requests_total, 2);
    assert_eq!(snap.preparation.count, 1);
    assert_eq!(snap.first_runner_wait.count, 1);
}

#[tokio::test]
async fn worker_failure_accounts_for_active_and_queued_publications_only() {
    let GatedEngine {
        engine,
        running,
        release,
        mut retired,
        ..
    } = gated_engine(512, true);
    let mut streams = vec![engine.generate("active", 1).await.unwrap()];
    running.await.unwrap();
    while let Ok(stream) = engine.generate("queued", 1).await {
        streams.push(stream);
    }
    let published = streams.len() as u64;
    assert!(published > 1);
    let before = engine.metrics().snapshot();
    assert_eq!(before.requests_total, published);
    assert_eq!(before.queue_full, 1);
    assert_eq!(before.failed_total, 0);
    // The first call is still blocked, and queued work has not entered.
    assert_eq!(before.preparation.count, 1);
    assert_eq!(before.first_runner_wait.count, 1);
    // Poll once and abandon the waiter with a full queue and no worker progress.
    tokio::select! {
        biased;
        result = engine.drain() => panic!("premature drain: {result:?}"),
        () = std::future::ready(()) => {}
    }
    assert!(!engine.is_ready());
    assert!(engine.generate("late", 1).await.is_err());
    assert_eq!(engine.metrics().snapshot().unavailable, 1);
    release.send(()).unwrap();
    for mut stream in streams {
        assert!(matches!(
            stream.recv().await,
            Some(ribn_engine::StreamEvent::Failed { .. })
        ));
        assert!(stream.recv().await.is_none());
    }
    assert!(engine.drain().await.is_err());
    assert_eq!(retired.recv().await, None, "called into a faulted owner");
    let after = engine.metrics().snapshot();
    assert_eq!(
        (after.requests_total, after.failed_total),
        (published, published)
    );
    assert_eq!((after.completed_total, after.cancelled_total), (0, 0));
    assert_eq!(after.preparation, before.preparation);
    assert_eq!(after.first_runner_wait, before.first_runner_wait);
    assert_eq!(after.admission_in_use, 0);
}

#[tokio::test]
async fn saturated_worker_keeps_probes_available_and_readmits_after_disconnect() {
    use ribn_engine::StreamEvent;
    let GatedEngine {
        engine,
        running,
        release,
        mixed,
        mut retired,
    } = gated_engine(2, false);
    let state = Arc::new(AppState {
        message_routes: true,
        engine,
        tokenizer: Arc::new(ByteTokenizer),
        model_name: MODEL.to_owned(),
        default_max_tokens: 64,
    });
    let engine = &state.engine;
    let app = build_router(state.clone());
    let slow = engine.generate("unread", 200).await.unwrap();
    running.await.unwrap();
    let mut peer = engine.generate("peer", 1).await.unwrap();
    assert!(engine.generate("overload", 1).await.is_err());
    for path in ["/healthz", "/readyz", "/metrics"] {
        let response = tokio::time::timeout(
            std::time::Duration::from_secs(2),
            app.clone()
                .oneshot(Request::builder().uri(path).body(Body::empty()).unwrap()),
        )
        .await
        .expect("probe waited on blocked worker")
        .unwrap();
        assert_eq!(response.status(), StatusCode::OK);
        if path == "/metrics" {
            let text = String::from_utf8(body_bytes(response).await).unwrap();
            assert!(text.contains("ribn_preparation_seconds_count 1\n"));
            assert!(text.contains("ribn_first_runner_wait_seconds_count 1\n"));
        }
    }
    release.send(()).unwrap();
    tokio::time::timeout(std::time::Duration::from_secs(5), async {
        assert!(matches!(peer.recv().await, Some(StreamEvent::Token { .. })));
        assert!(matches!(
            peer.recv().await,
            Some(StreamEvent::Finished { .. })
        ));
        assert!(mixed.load(Ordering::Relaxed));
        while engine.metrics().snapshot().cancelled_total == 0 {
            tokio::task::yield_now().await;
        }
        // Both responses are retained even though neither needs the runner.
        assert!(engine.generate("retained", 1).await.is_err());
        let slow_id = slow.req_id().0;
        drop(slow);
        while engine.metrics().snapshot().admission_in_use != 1 {
            tokio::task::yield_now().await;
        }
        let mut next = engine.generate("recovered", 1).await.unwrap();
        assert!(matches!(next.recv().await, Some(StreamEvent::Token { .. })));
        assert!(matches!(
            next.recv().await,
            Some(StreamEvent::Finished { .. })
        ));
        let report = engine.drain().await.unwrap();
        assert_eq!(report.arena.free_pages, report.arena.total_pages);
        assert_eq!(retired.recv().await, Some(peer.req_id().0));
        assert_eq!(retired.recv().await, Some(slow_id));
        assert_eq!(retired.recv().await, Some(next.req_id().0));
        assert_eq!(retired.recv().await, None);
        let snap = engine.metrics().snapshot();
        assert_eq!(snap.slots_exhausted, 2);
        assert_eq!(snap.first_runner_wait.count, 3);
        assert_eq!(
            (
                snap.requests_total,
                snap.completed_total,
                snap.cancelled_total,
                snap.failed_total
            ),
            (3, 2, 1, 0)
        );
    })
    .await
    .expect("worker stalled behind unread stream");
}

#[tokio::test]
async fn request_failure_is_counted_once_even_when_the_step_also_finishes() {
    let (state, _, _) = setup(vec![999], false);
    let mut stream = state.engine.generate("hi", 1).await.unwrap();
    assert!(matches!(
        stream.recv().await,
        Some(ribn_engine::StreamEvent::Failed { .. })
    ));
    assert!(stream.recv().await.is_none());
    assert!(state.engine.is_ready());
    let report = state.engine.drain().await.unwrap();
    assert_eq!(
        (
            report.completed_requests,
            report.cancelled_requests,
            report.failed_requests
        ),
        (0, 0, 1)
    );
    let snap = state.engine.metrics().snapshot();
    assert_eq!((snap.requests_total, snap.failed_total), (1, 1));
    assert_eq!(snap.admission_in_use, 1);
}

#[tokio::test]
async fn failed_execution_closes_readiness_and_admission() {
    let (state, _, _) = setup_with(vec![], false, 1, true);
    let app = build_router(state.clone());
    let result = post(&app, "/v1/chat/completions", chat_body(false, json!({}))).await;
    assert_eq!(result.status(), StatusCode::INTERNAL_SERVER_ERROR);
    let ready = app
        .clone()
        .oneshot(
            Request::builder()
                .uri("/readyz")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(ready.status(), StatusCode::SERVICE_UNAVAILABLE);
    let snap = state.engine.metrics().snapshot();
    assert_eq!(snap.prefill_tokens_total, 0);
    assert_eq!(snap.reused_prompt_tokens_total, 0);
    assert_eq!(snap.decode_tokens_total, 0);
    assert!(state.engine.drain().await.is_err());
    assert_eq!(
        post(&app, "/v1/chat/completions", chat_body(false, json!({})))
            .await
            .status(),
        StatusCode::SERVICE_UNAVAILABLE
    );
}

#[tokio::test]
async fn invalid_input_rejects_before_sse_and_stop_preserves_usage() {
    let (state, _, _) = setup_with(vec![97, 98, 99], false, 1, false);
    let app = build_router(state.clone());
    for (ids, cap) in [(vec![1], 0), (vec![257], 1), (vec![1; 1024], 1)] {
        let response = post(
            &app,
            "/v1/completions",
            json!({"model":MODEL,"prompt":ids,"max_tokens":cap,"stream":true}),
        )
        .await;
        assert_eq!(response.status(), StatusCode::BAD_REQUEST);
    }
    let result = post(
        &app,
        "/v1/completions",
        json!({"model":MODEL,"prompt":"abc","max_tokens":4,"stop":"bc"}),
    )
    .await;
    let body: Value = serde_json::from_slice(&body_bytes(result).await).unwrap();
    assert_eq!(body["usage"]["prompt_tokens"], 3);
    assert_eq!(body["choices"][0]["text"], "a");
    assert_eq!(state.engine.drain().await.unwrap().completed_requests, 1);
}

#[tokio::test]
async fn health_and_ready_and_metrics() {
    let (state, _, _) = setup(vec![u32::from(b'h'), u32::from(b'i')], false);
    let app = build_router(state.clone());

    let health = app
        .clone()
        .oneshot(
            Request::builder()
                .uri("/healthz")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(health.status(), StatusCode::OK);

    let ready = app
        .clone()
        .oneshot(
            Request::builder()
                .uri("/readyz")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(ready.status(), StatusCode::OK);

    let metrics = app
        .clone()
        .oneshot(
            Request::builder()
                .uri("/metrics")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(metrics.status(), StatusCode::OK);
    let text = String::from_utf8(body_bytes(metrics).await).unwrap();
    assert!(text.contains("ribn_requests_total"));
    for name in ["completed_total", "cancelled_total", "failed_total"] {
        assert!(text.contains(&format!("ribn_{name} 0\n")));
    }
    assert!(text.contains("ribn_arena_free_pages"));
    assert!(text.contains("ribn_arena_total_pages"));
    assert!(text.contains("ribn_arena_pending_free_pages"));
    assert!(text.contains("ribn_prefix_cache_pages"));
    assert!(text.contains("ribn_arena_page_bytes 65536\n"));
    assert!(text.contains("ribn_checkpoint_capacity_bytes 0\n"));

    // Drain flips readiness to 503 and the arena stays fully reclaimable.
    let report = state.engine.drain().await.expect("drain");
    assert_eq!(report.arena.pending_free_pages, 0);
    let ready = app
        .oneshot(
            Request::builder()
                .uri("/readyz")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(ready.status(), StatusCode::SERVICE_UNAVAILABLE);
}

#[tokio::test]
async fn chat_completions_non_stream_and_stream() {
    let (state, _, _) = setup(vec![u32::from(b'h'), u32::from(b'i')], false);
    let app = build_router(state);

    // Non-streaming.
    let response = post(&app, "/v1/chat/completions", chat_body(false, json!({}))).await;
    assert_eq!(response.status(), StatusCode::OK);
    let value: Value = serde_json::from_slice(&body_bytes(response).await).unwrap();
    assert_eq!(value["choices"][0]["message"]["content"], "hi");
    assert_eq!(value["choices"][0]["finish_reason"], "stop");
    assert_eq!(value["usage"]["completion_tokens"], 3);

    // Streaming SSE.
    let response = post(&app, "/v1/chat/completions", chat_body(true, json!({}))).await;
    assert_eq!(response.status(), StatusCode::OK);
    let sse = String::from_utf8(body_bytes(response).await).unwrap();
    assert!(sse.contains("chat.completion.chunk"));
    assert!(sse.contains("\"content\":\"h\""));
    assert!(sse.contains("\"content\":\"i\""));
    assert!(sse.contains("[DONE]"));
}

#[tokio::test]
async fn chat_completions_json_schema_grammar() {
    let output = br#"{"a":"b"}"#.iter().map(|&b| u32::from(b)).collect::<Vec<_>>();
    let (state, mask_seen, grammar_masks) = setup(output, true);
    let app = build_router(state);

    let schema = json!({
        "type": "object",
        "properties": { "a": { "type": "string" } },
        "required": ["a"],
        "additionalProperties": false,
    });
    let body = chat_body(
        false,
        json!({
            "response_format": { "type": "json_schema", "json_schema": { "name": "pair", "schema": schema } },
            "max_tokens": 16,
        }),
    );
    let response = post(&app, "/v1/chat/completions", body).await;
    assert_eq!(response.status(), StatusCode::OK);
    let value: Value = serde_json::from_slice(&body_bytes(response).await).unwrap();
    assert_eq!(value["choices"][0]["message"]["content"], r#"{"a":"b"}"#);
    // The engine published a mask the runner could observe during the
    // steps, and removed it on the terminal path (no registry leak).
    assert!(mask_seen.load(Ordering::Relaxed));
    assert_eq!(grammar_masks.len(), 0);
}

#[tokio::test]
async fn responses_api() {
    let (state, _, _) = setup(vec![u32::from(b'o'), u32::from(b'k')], false);
    let app = build_router(state);

    let body = json!({ "model": MODEL, "input": "hello", "max_output_tokens": 8 });
    let response = post(&app, "/v1/responses", body).await;
    assert_eq!(response.status(), StatusCode::OK);
    let value: Value = serde_json::from_slice(&body_bytes(response).await).unwrap();
    assert_eq!(value["object"], "response");
    assert_eq!(value["status"], "completed");
    assert_eq!(value["output"][0]["content"][0]["text"], "ok");

    let body = json!({ "model": MODEL, "input": "hello", "stream": true, "max_output_tokens": 8 });
    let response = post(&app, "/v1/responses", body).await;
    assert_eq!(response.status(), StatusCode::OK);
    let sse = String::from_utf8(body_bytes(response).await).unwrap();
    assert!(sse.contains("response.output_text.delta"));
    assert!(sse.contains("response.completed"));
    assert!(sse.contains("[DONE]"));
}

#[tokio::test]
async fn anthropic_messages_and_count_tokens() {
    let (state, _, _) = setup(vec![u32::from(b'o'), u32::from(b'k')], false);
    let app = build_router(state);

    let body = json!({
        "model": MODEL,
        "max_tokens": 8,
        "messages": [{ "role": "user", "content": "hi" }],
    });
    let response = post(&app, "/v1/messages", body).await;
    assert_eq!(response.status(), StatusCode::OK);
    let value: Value = serde_json::from_slice(&body_bytes(response).await).unwrap();
    assert_eq!(value["type"], "message");
    assert_eq!(value["content"][0]["text"], "ok");
    assert_eq!(value["stop_reason"], "end_turn");
    assert_eq!(value["usage"]["output_tokens"], 3);

    // Streaming.
    let body = json!({
        "model": MODEL,
        "max_tokens": 8,
        "stream": true,
        "messages": [{ "role": "user", "content": "hi" }],
    });
    let response = post(&app, "/v1/messages", body).await;
    assert_eq!(response.status(), StatusCode::OK);
    let sse = String::from_utf8(body_bytes(response).await).unwrap();
    assert!(sse.contains("message_start"));
    assert!(sse.contains("content_block_delta"));
    assert!(sse.contains("message_stop"));

    // Count the exact rendered input used for generation, with no trailing newline.
    let input_tokens = value["usage"]["input_tokens"].clone();
    let body = json!({
        "model": MODEL,
        "messages": [{ "role": "user", "content": "hi" }],
    });
    let response = post(&app, "/v1/messages/count_tokens", body).await;
    assert_eq!(response.status(), StatusCode::OK);
    let value: Value = serde_json::from_slice(&body_bytes(response).await).unwrap();
    assert_eq!(value["input_tokens"], 8);
    assert_eq!(value["input_tokens"], input_tokens);
}

#[tokio::test]
async fn chat_completions_stochastic_sampling_admitted_and_validated() {
    let (state, _, _) = setup(vec![u32::from(b'h'), u32::from(b'i')], false);
    let app = build_router(state);

    // Non-greedy sampling parameters are admitted (temperature/top-p/top-k/seed).
    let body = chat_body(
        false,
        json!({ "temperature": 0.7, "top_p": 0.9, "top_k": 5, "seed": 42, "max_tokens": 4 }),
    );
    let response = post(&app, "/v1/chat/completions", body).await;
    assert_eq!(response.status(), StatusCode::OK);
    let value: Value = serde_json::from_slice(&body_bytes(response).await).unwrap();
    assert_eq!(value["choices"][0]["message"]["content"], "hi");

    // Out-of-range sampling parameters are still rejected with 400.
    for extra in [
        json!({ "temperature": -1.0 }),
        json!({ "top_p": 0.0 }),
        json!({ "top_p": 1.5 }),
    ] {
        let body = chat_body(false, extra.clone());
        let response = post(&app, "/v1/chat/completions", body).await;
        assert_eq!(
            response.status(),
            StatusCode::BAD_REQUEST,
            "expected 400 for {extra}"
        );
    }
}

struct AfterHeader {
    seen: bool,
    reject: bool,
}
impl ChatFilter for AfterHeader {
    fn visible(&mut self, id: Option<u32>, _: &str) -> Result<bool> {
        if self.reject {
            return Err(ribn_core::RibnError::Execution("bad header".into()));
        }
        if id == Some(1) {
            self.seen = true;
            return Ok(false);
        }
        Ok(self.seen && id != Some(EOS))
    }
}
struct Structural;
impl TokenizerBridge for Structural {
    fn token_chat(&self) -> Option<&dyn TokenChat> {
        Some(self)
    }
    fn encode(&self, _: &str, _: bool) -> Result<Vec<u32>> {
        panic!("no text roundtrip")
    }
    fn token_bytes(&self, id: u32) -> Result<Vec<u8>> {
        if id == 1 {
            Ok(vec![])
        } else {
            ByteTokenizer.token_bytes(id)
        }
    }
    fn vocab_size(&self) -> usize {
        257
    }
    fn eos_token_ids(&self) -> &[u32] {
        ByteTokenizer.eos_token_ids()
    }
}
impl TokenChat for Structural {
    fn prepare(&self, messages: &[(&str, &str)], effort: Option<&str>) -> Result<ChatPrompt> {
        assert_eq!(messages, [("user", "hi")]);
        let output = match effort {
            None => ChatOutput::ReasoningUntil(1),
            Some("filtered" | "invalid") => ChatOutput::Filtered(Box::new(AfterHeader {
                seen: false,
                reject: effort == Some("invalid"),
            })),
            _ => panic!("unexpected preparation"),
        };
        Ok(ChatPrompt {
            ids: vec![8, 9, 10],
            output,
        })
    }
}

#[tokio::test]
async fn structural_chat_routes_by_id_and_reserves_before_encoding() {
    let output = b"</think>\x01OK".iter().copied().map(u32::from).collect();
    let (mut state, _, _) = setup_tokenizer(output, false, 1, false, Arc::new(Structural));
    Arc::get_mut(&mut state).unwrap().message_routes = false;
    let app = build_router(state.clone());
    let path = "/v1/chat/completions";
    let (mut held, _) = state
        .engine
        .submit_chat(
            vec![("user".into(), "hi".into())],
            None,
            ribn_core::SamplingParams {
                max_tokens: 16,
                ..Default::default()
            },
        )
        .await
        .unwrap();
    let blocked = post(
        &app,
        path,
        chat_body(false, json!({"reasoning_effort":"must-not-encode"})),
    )
    .await;
    assert_eq!(blocked.status(), StatusCode::SERVICE_UNAVAILABLE);
    while held.next().await.is_some() {}
    drop(held);
    let response = post(&app, path, chat_body(false, json!({"max_tokens":16}))).await;
    let value: Value = serde_json::from_slice(&body_bytes(response).await).unwrap();
    assert_eq!(value["usage"]["prompt_tokens"], 3);
    assert_eq!(
        value["choices"][0]["message"],
        json!({"role":"assistant","reasoning_content":"</think>","content":"OK"})
    );
    for streaming in [false, true] {
        let mut body = chat_body(
            streaming,
            json!({"max_tokens":16,"reasoning_effort":"filtered"}),
        );
        if streaming {
            body["stream_options"] = json!({"include_usage":true});
        }
        let response = post(&app, path, body).await;
        assert_eq!(response.status(), StatusCode::OK);
        let text = String::from_utf8(body_bytes(response).await).unwrap();
        assert!(!text.contains("think") && !text.contains("reasoning_content"));
        if streaming {
            let frames: Vec<Value> = text
                .strip_suffix("data: [DONE]\n\n")
                .unwrap()
                .split_terminator("\n\n")
                .map(|frame| serde_json::from_str(frame.strip_prefix("data: ").unwrap()).unwrap())
                .collect();
            assert_eq!(frames.len(), 5);
            assert_eq!(frames[1]["choices"][0]["delta"]["content"], "O");
            assert_eq!(frames[2]["choices"][0]["delta"]["content"], "K");
            assert_eq!(frames[4]["usage"], value["usage"]);
        } else {
            let filtered: Value = serde_json::from_str(&text).unwrap();
            assert_eq!(filtered["choices"][0]["message"]["content"], "OK");
            assert_eq!(filtered["usage"], value["usage"]);
        }
    }
    let failed = post(
        &app,
        path,
        chat_body(false, json!({"reasoning_effort":"invalid"})),
    )
    .await;
    assert_eq!(failed.status(), StatusCode::INTERNAL_SERVER_ERROR);
    assert!(state.engine.is_ready());
    state.engine.drain().await.unwrap();
}

#[tokio::test]
async fn literal_only_service_omits_all_message_routes() {
    let (mut state, _, _) = setup(vec![65], false);
    Arc::get_mut(&mut state).unwrap().message_routes = false;
    let app = build_router(state.clone());
    for path in [
        "/v1/chat/completions",
        "/v1/responses",
        "/v1/messages",
        "/v1/messages/count_tokens",
    ] {
        assert_eq!(
            post(&app, path, json!({})).await.status(),
            StatusCode::NOT_FOUND,
            "{path}"
        );
    }
    let result = post(
        &app,
        "/v1/completions",
        json!({"model": MODEL, "prompt":"hello","max_tokens":1}),
    )
    .await;
    assert_eq!(result.status(), StatusCode::OK);
    drop(result);
    state.engine.drain().await.unwrap();
}

#[tokio::test]
async fn every_post_checks_the_served_model_and_generation_controls() {
    let (state, _, _) = setup(vec![104, 105], false);
    let app = build_router(state);
    for (path, mut body) in [
        (
            "/v1/completions",
            json!({"model":MODEL,"prompt":"hi","max_tokens":1}),
        ),
        (
            "/v1/chat/completions",
            chat_body(false, json!({"max_tokens":1})),
        ),
        (
            "/v1/responses",
            json!({"model":MODEL,"input":"hi","max_output_tokens":1}),
        ),
        ("/v1/messages", chat_body(false, json!({"max_tokens":1}))),
        (
            "/v1/messages/count_tokens",
            json!({"model":MODEL,"messages":[{"role":"user","content":"hi"}]}),
        ),
    ] {
        body["model"] = json!("other");
        assert_eq!(
            post(&app, path, body.clone()).await.status(),
            StatusCode::NOT_FOUND,
            "{path}"
        );
        if path.ends_with("count_tokens") {
            continue;
        }
        body["model"] = json!(MODEL);
        let response = post(&app, path, body.clone()).await;
        assert_eq!(response.status(), StatusCode::OK, "{path}");
        let value: Value = serde_json::from_slice(&body_bytes(response).await).unwrap();
        let usage = &value["usage"];
        assert_eq!(
            usage
                .get("completion_tokens")
                .unwrap_or(&usage["output_tokens"]),
            1,
            "{path}"
        );
        if path == "/v1/responses" {
            assert_eq!(value["status"], "incomplete");
            assert_eq!(value["incomplete_details"]["reason"], "max_output_tokens");
        }
        body["stream"] = json!(true);
        body["top_p"] = json!(0);
        assert_eq!(
            post(&app, path, body).await.status(),
            StatusCode::BAD_REQUEST,
            "{path}"
        );
    }
}

#[tokio::test]
async fn rejects_conflicting_or_unsupported_options() {
    let (state, _, _) = setup(vec![104], false);
    let app = build_router(state);
    for (path, body) in [
        (
            "/v1/completions",
            json!({"model":MODEL,"prompt":"hi","max_tokens":1,"max_completion_tokens":2}),
        ),
        (
            "/v1/chat/completions",
            chat_body(false, json!({"max_completion_tokens":1})),
        ),
        (
            "/v1/chat/completions",
            chat_body(false, json!({"stream_options":{"include_usage":true}})),
        ),
        (
            "/v1/chat/completions",
            chat_body(false, json!({"response_format":{"type":"json_object"}})),
        ),
        (
            "/v1/responses",
            json!({"model":MODEL,"input":[{"type":"tool_call","content":"hi"}]}),
        ),
        (
            "/v1/messages",
            chat_body(
                false,
                json!({"messages":[{"role":"user","content":[{"type":"image","text":"hi"}]}]}),
            ),
        ),
    ] {
        assert_eq!(
            post(&app, path, body).await.status(),
            StatusCode::BAD_REQUEST,
            "{path}"
        );
    }
}

#[tokio::test]
async fn unknown_fields_rejected_with_400() {
    let (state, _, _) = setup(vec![u32::from(b'h')], false);
    let app = build_router(state);

    let cases = [
        (
            "/v1/chat/completions",
            chat_body(false, json!({ "bogus_field": 1 })),
        ),
        (
            "/v1/responses",
            json!({ "model": MODEL, "input": "hi", "bogus_field": 1 }),
        ),
        (
            "/v1/messages",
            json!({
                "model": MODEL,
                "max_tokens": 8,
                "messages": [{ "role": "user", "content": "hi" }],
                "bogus_field": 1,
            }),
        ),
        (
            "/v1/messages/count_tokens",
            json!({
                "model": MODEL,
                "messages": [{ "role": "user", "content": "hi" }],
                "bogus_field": 1,
            }),
        ),
        // Nested unknown field inside response_format.
        (
            "/v1/chat/completions",
            chat_body(
                false,
                json!({
                    "response_format": { "type": "text", "bogus": 1 },
                }),
            ),
        ),
        // Malformed JSON is also a 400.
        ("/v1/chat/completions", json!({ "model": MODEL })),
    ];
    for (path, body) in cases {
        let request = Request::builder()
            .method("POST")
            .uri(path)
            .header("content-type", "application/json")
            .body(Body::from(serde_json::to_vec(&body).unwrap()))
            .unwrap();
        let response = app.clone().oneshot(request).await.unwrap();
        assert_eq!(
            response.status(),
            StatusCode::BAD_REQUEST,
            "expected 400 for {path} with body {body}"
        );
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn mid_stream_disconnect_stress_leaks_no_pages() {
    let output = br#"{"a":"b"}"#.iter().map(|&b| u32::from(b)).collect::<Vec<_>>();
    let (state, _, _) = setup(output, true);
    let app = build_router(state.clone());

    let schema = json!({
        "type": "object",
        "properties": { "a": { "type": "string" } },
        "required": ["a"],
        "additionalProperties": false,
    });
    let body = chat_body(
        true,
        json!({
            "response_format": { "type": "json_schema", "json_schema": { "name": "pair", "schema": schema } },
            "max_tokens": 16,
        }),
    );

    let total = 200usize;
    let mut handles = Vec::with_capacity(total);
    for index in 0..total {
        let app = app.clone();
        let body = body.clone();
        handles.push(tokio::spawn(async move {
            let request = Request::builder()
                .method("POST")
                .uri("/v1/chat/completions")
                .header("content-type", "application/json")
                .body(Body::from(serde_json::to_vec(&body).unwrap()))
                .unwrap();
            let response = app.oneshot(request).await.unwrap();
            assert_eq!(response.status(), StatusCode::OK);
            if index % 2 == 0 {
                // Drop the response body mid-stream: read one SSE frame, then vanish. The
                // scoped body (and the SSE stream behind it) drops at block end, cancelling
                // the request via the engine's drop guard.
                let mut body = std::pin::pin!(response.into_body());
                let _ = futures_util::future::poll_fn(|cx| body.as_mut().poll_frame(cx)).await;
            } else {
                let bytes = body_bytes(response).await;
                assert_ne!(bytes.len(), 0);
                assert!(
                    String::from_utf8_lossy(&bytes).contains("[DONE]"),
                    "completed stream missing [DONE]"
                );
            }
        }));
    }
    for handle in handles {
        handle.await.expect("client task");
    }

    let report = state.engine.drain().await.expect("drain");
    let post_flush = state
        .engine
        .flush_and_arena_stats()
        .await
        .expect("arena stats");
    assert_eq!(
        post_flush.free_pages, post_flush.total_pages,
        "arena must be fully reclaimed after drain"
    );
    assert_eq!(
        post_flush.pending_free_pages, 0,
        "no pages may await fence retirement"
    );
    assert_eq!(post_flush.in_use_pages, 0, "no pages may stay in use");
    assert_eq!(
        post_flush.prefix_cache_pages, 0,
        "prefix cache must be flushed"
    );
    assert_eq!(report.arena.free_pages, post_flush.total_pages);
    assert!(
        report.cancelled_requests > 0,
        "dropped clients must be counted"
    );

    let snapshot = state.engine.metrics().snapshot();
    assert_eq!(snapshot.active_requests, 0);
    assert_eq!(snapshot.waiting_requests, 0);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn slow_client_is_cancelled_without_stalling_engine() {
    // Enough tokens to overflow the bounded per-request mailbox (capacity 64)
    // when the client never polls its stream.
    let output = vec![u32::from(b'a'); 200];
    let (state, _, _) = setup(output, false);

    let slow = state
        .engine
        .submit(ribn_engine::EngineRequest {
            prompt: "hi".to_owned(),
            prompt_tokens: None,
            sampling: ribn_core::SamplingParams {
                max_tokens: 200,
                ..ribn_core::SamplingParams::default()
            },
            stop: Vec::new(),
            response_schema: None,
        })
        .await
        .expect("submit slow request");
    // Deliberately never poll `slow`: its mailbox fills and the execution
    // owner must cancel it instead of blocking behind it forever.
    let report = tokio::time::timeout(std::time::Duration::from_secs(15), state.engine.drain())
        .await
        .expect("engine must not stall behind the slow client")
        .expect("drain");
    assert_eq!(
        (
            report.completed_requests,
            report.cancelled_requests,
            report.failed_requests
        ),
        (0, 1, 0)
    );
    let snap = state.engine.metrics().snapshot();
    assert_eq!((snap.requests_total, snap.cancelled_total), (1, 1));
    assert_eq!(snap.first_runner_wait.count, 1);
    assert_eq!(report.arena.free_pages, report.arena.total_pages);
    assert_eq!(report.arena.pending_free_pages, 0);
    drop(slow);
}

#[tokio::test]
async fn chat_completions_logprobs_shape() {
    let (state, _, _) = setup(vec![u32::from(b'h'), u32::from(b'i')], false);
    let app = build_router(state);

    // logprobs:true + top_logprobs:2 → per-token content entries.
    let body = chat_body(false, json!({ "logprobs": true, "top_logprobs": 2 }));
    let response = post(&app, "/v1/chat/completions", body).await;
    assert_eq!(response.status(), StatusCode::OK);
    let value: Value = serde_json::from_slice(&body_bytes(response).await).unwrap();
    let content = value["choices"][0]["logprobs"]["content"]
        .as_array()
        .expect("logprobs content array");
    assert_eq!(content.len(), 2, "one entry per emitted token: {content:?}");
    assert_eq!(content[0]["token"], "h");
    assert_eq!(content[0]["logprob"], -0.5);
    assert_eq!(content[0]["bytes"], json!([104]));
    let top = content[0]["top_logprobs"].as_array().expect("top array");
    assert_eq!(top.len(), 2);
    assert_eq!(top[0]["token"], "h");
    assert_eq!(top[0]["logprob"], -0.5);
    assert_eq!(top[1]["logprob"], -1.25);

    // logprobs:true without top_logprobs → sampled logprob only.
    let body = chat_body(false, json!({ "logprobs": true }));
    let response = post(&app, "/v1/chat/completions", body).await;
    assert_eq!(response.status(), StatusCode::OK);
    let value: Value = serde_json::from_slice(&body_bytes(response).await).unwrap();
    let content = value["choices"][0]["logprobs"]["content"]
        .as_array()
        .expect("logprobs content array");
    assert_eq!(content[0]["logprob"], -0.5);
    assert_eq!(
        content[0]["top_logprobs"]
            .as_array()
            .expect("top array")
            .len(),
        0
    );

    // Chat usage follows the finish in a separate frame; logprobs are a choice field.
    let body = chat_body(
        true,
        json!({ "logprobs": true, "top_logprobs": 1,
        "stream_options": {"include_usage":true} }),
    );
    let response = post(&app, "/v1/chat/completions", body).await;
    assert_eq!(response.status(), StatusCode::OK);
    let text = String::from_utf8(body_bytes(response).await).unwrap();
    let frames: Vec<Value> = text
        .strip_suffix("data: [DONE]\n\n")
        .unwrap()
        .split_terminator("\n\n")
        .map(|frame| serde_json::from_str(frame.strip_prefix("data: ").unwrap()).unwrap())
        .collect();
    assert_eq!(frames[0]["choices"][0]["delta"]["role"], "assistant");
    let choice = &frames[1]["choices"][0];
    assert_eq!(choice["delta"], json!({"content":"h"}));
    assert_eq!(choice["logprobs"]["content"][0]["token"], "h");
    assert_eq!(
        frames[frames.len() - 2]["choices"][0]["finish_reason"],
        "stop"
    );
    let usage = frames.last().unwrap();
    assert_eq!(usage["choices"], json!([]));
    assert_eq!(usage["usage"]["completion_tokens"], 3);

    // top_logprobs without logprobs:true → 400.
    let body = chat_body(false, json!({ "top_logprobs": 2 }));
    let response = post(&app, "/v1/chat/completions", body).await;
    assert_eq!(response.status(), StatusCode::BAD_REQUEST);

    // top_logprobs above the engine cap → 400.
    let body = chat_body(false, json!({ "logprobs": true, "top_logprobs": 21 }));
    let response = post(&app, "/v1/chat/completions", body).await;
    assert_eq!(response.status(), StatusCode::BAD_REQUEST);

    // No logprobs requested → field omitted entirely.
    let body = chat_body(false, json!({}));
    let response = post(&app, "/v1/chat/completions", body).await;
    assert_eq!(response.status(), StatusCode::OK);
    let value: Value = serde_json::from_slice(&body_bytes(response).await).unwrap();
    assert!(value["choices"][0].get("logprobs").is_none());
}

#[tokio::test]
async fn benchmark_completion_stream_includes_terminal_usage() {
    let (state, _, _) = setup(vec![104, 105], false);
    let app = build_router(state);
    let body = json!({
        "model": MODEL, "prompt": "hi", "stream": true, "temperature": 0,
        "max_tokens": 8, "stream_options": {"include_usage": true},
    });
    let response = post(&app, "/v1/completions", body).await;
    assert_eq!(response.status(), StatusCode::OK);
    let wire = String::from_utf8(body_bytes(response).await).unwrap();
    let finish = wire
        .strip_suffix("\n\ndata: [DONE]\n\n")
        .unwrap()
        .rsplit_once("\n\ndata: ")
        .unwrap()
        .1;
    let frame: Value = serde_json::from_str(finish).unwrap();
    assert_eq!(frame["object"], "text_completion");
    assert_eq!(frame["choices"][0]["finish_reason"], "stop");
    assert_eq!(
        frame["usage"],
        json!({
            "prompt_tokens": 2, "completion_tokens": 3, "total_tokens": 5,
        })
    );
}

#[tokio::test]
async fn completions_logprobs_legacy_shape() {
    let (state, _, _) = setup(vec![u32::from(b'h'), u32::from(b'i')], false);
    let app = build_router(state);

    let body = json!({
        "model": MODEL,
        "prompt": "hi",
        "max_tokens": 8,
        "logprobs": 2,
    });
    let response = post(&app, "/v1/completions", body).await;
    assert_eq!(response.status(), StatusCode::OK);
    let value: Value = serde_json::from_slice(&body_bytes(response).await).unwrap();
    let lp = &value["choices"][0]["logprobs"];
    assert_eq!(lp["tokens"], json!(["h", "i"]));
    assert_eq!(lp["token_logprobs"], json!([-0.5, -0.5]));
    assert_eq!(lp["text_offset"], json!([0, 1]));
    assert_eq!(lp["top_logprobs"][0]["h"], -0.5);
    assert_eq!(lp["top_logprobs"][0]["\u{0}"], -1.25);

    // Streaming legacy chunks carry single-element logprobs arrays.
    let body = json!({
        "model": MODEL,
        "prompt": "hi",
        "max_tokens": 8,
        "logprobs": 1,
        "stream": true,
    });
    let response = post(&app, "/v1/completions", body).await;
    assert_eq!(response.status(), StatusCode::OK);
    let text = String::from_utf8(body_bytes(response).await).unwrap();
    assert!(text.contains("\"token_logprobs\":[-0.5]"), "{text}");
    assert!(text.contains("\"text_offset\":[0]"), "{text}");
    assert!(text.contains("\"text_offset\":[1]"), "{text}");

    // Above the cap → 400. Absent → field omitted.
    let body = json!({ "model": MODEL, "prompt": "hi", "max_tokens": 8, "logprobs": 21 });
    let response = post(&app, "/v1/completions", body).await;
    assert_eq!(response.status(), StatusCode::BAD_REQUEST);

    let body = json!({ "model": MODEL, "prompt": "hi", "max_tokens": 8 });
    let response = post(&app, "/v1/completions", body).await;
    assert_eq!(response.status(), StatusCode::OK);
    let value: Value = serde_json::from_slice(&body_bytes(response).await).unwrap();
    assert!(value["choices"][0].get("logprobs").is_none());
}
