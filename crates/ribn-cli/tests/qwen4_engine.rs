//! Real serving engine and scheduler-driven CUDA runner checks.
#![cfg(all(feature = "cuda", target_os = "linux"))]
use ribn_core::{FinishReason, SamplingParams, TokenizerBridge};
use ribn_cuda::qwen4::{ServingLanes, ServingWeights};
use ribn_models::arch::qwen4::shard::Checkpoint;
use ribn_server::{EngineOptions, EngineRequest, ServingEngine, StreamEvent};
use std::{path::PathBuf, sync::Arc};
use tokio_stream::StreamExt;

fn request(ids: Vec<u32>, max_tokens: u32) -> EngineRequest {
    EngineRequest {
        prompt: String::new(),
        prompt_tokens: Some(ids),
        sampling: SamplingParams {
            max_tokens,
            top_logprobs: Some(2),
            ..Default::default()
        },
        stop: vec![],
        response_schema: None,
    }
}

fn text_request(prompt: &str, n: u32) -> EngineRequest {
    EngineRequest {
        prompt: prompt.into(),
        prompt_tokens: None,
        ..request(vec![], n)
    }
}

async fn complete(engine: &ServingEngine, req: EngineRequest, len: usize) -> (Vec<u32>, String) {
    let n = req.sampling.max_tokens;
    let mut stream = engine.submit(req).await.unwrap();
    let mut tokens = vec![];
    let mut text = String::new();
    while let Some(event) = stream.next().await {
        match event {
            StreamEvent::Token {
                token_id,
                text: delta,
                logprobs,
            } => {
                let report = logprobs.unwrap();
                assert_eq!(report.top.len(), 2);
                assert!(report.sampled_logprob.is_finite());
                tokens.push(token_id);
                text.push_str(&delta);
            }
            StreamEvent::Finished {
                reason,
                prompt_tokens,
                completion_tokens,
            } => {
                assert_eq!(reason, FinishReason::Length);
                assert_eq!((prompt_tokens, completion_tokens), (len, n as usize));
                assert_eq!(tokens.len(), n as usize);
                return (tokens, text);
            }
            StreamEvent::Failed { message } => panic!("{message}"),
        }
    }
    panic!("missing terminal event");
}

fn pressure_request(n: u32) -> EngineRequest {
    // The pinned xhigh control produces 132 tokens before stopping.
    request(
        vec![
            248_045, 8678, 198, 24342, 286, 4879, 369, 716, 310, 830, 11553, 13, 248_046, 198,
            248_045, 846, 198, 20206, 9542, 13, 248_046, 198, 248_045, 74455, 198, 248_068,
        ],
        n,
    )
}

fn process_mib() -> u64 {
    let output = std::process::Command::new("nvidia-smi")
        .args([
            "--query-compute-apps=pid,used_gpu_memory",
            "--format=csv,noheader,nounits",
        ])
        .output()
        .unwrap();
    assert!(output.status.success());
    String::from_utf8(output.stdout)
        .unwrap()
        .lines()
        .filter_map(|line| line.split_once(','))
        .find(|(pid, _)| pid.trim().parse::<u32>() == Ok(std::process::id()))
        .map_or(0, |(_, mib)| mib.trim().parse().unwrap())
}

async fn peer(mut stream: ribn_server::RequestStream) -> Vec<u32> {
    let mut tokens = Vec::new();
    let mut gaps = Vec::new();
    let mut last = None;
    while let Some(event) = stream.next().await {
        match event {
            StreamEvent::Token { token_id, .. } => {
                let now = std::time::Instant::now();
                if let Some(prev) = last.replace(now) {
                    gaps.push(now.duration_since(prev).as_micros());
                }
                tokens.push(token_id);
            }
            StreamEvent::Finished {
                reason: FinishReason::Length,
                completion_tokens: 110,
                ..
            } => {
                assert_eq!(tokens.len(), 110);
                gaps.sort_unstable();
                eprintln!(
                    "peer ITL us median={} p95={} max={}",
                    gaps[54], gaps[103], gaps[108]
                );
                return tokens;
            }
            _ => panic!("peer interrupted"),
        }
    }
    panic!("missing peer terminal")
}

async fn pressure_cycle(engine: &ServingEngine, expected: &[u32]) {
    let live = tokio::spawn(peer(engine.submit(pressure_request(110)).await.unwrap()));
    let mut dropped = engine.submit(pressure_request(100)).await.unwrap();
    assert!(matches!(
        dropped.next().await,
        Some(StreamEvent::Token { .. })
    ));
    let mut stalled = engine.submit(pressure_request(100)).await.unwrap();
    assert!(matches!(
        engine.submit(pressure_request(1)).await,
        Err(ribn_core::RibnError::CapacityExceeded(_))
    ));
    let cancelled = engine.metrics().snapshot().cancelled_total;
    drop(dropped);
    // A stats command alone can precede the worker's closed-mailbox scan.
    while engine.metrics().snapshot().cancelled_total == cancelled {
        tokio::time::sleep(std::time::Duration::from_millis(5)).await;
    }
    for _ in 0..8 {
        let ids = (0..64).map(|i| 100 + (i * 197 + i / 19) % 30000).collect();
        let (tokens, _) = complete(engine, request(ids, 1), 64).await;
        assert_eq!(tokens, [6]);
    }
    assert_eq!(live.await.unwrap(), expected);
    let stats = engine.flush_and_arena_stats().await.unwrap();
    assert_eq!(stats.total_pages, 2700);
    assert_eq!(
        (
            stats.free_pages,
            stats.pending_free_pages,
            stats.in_use_pages
        ),
        (2700, 0, 0)
    );
    // The cancelled mailbox still owns an admission permit, not a history.
    for &id in &expected[..64] {
        assert!(
            matches!(stalled.next().await,Some(StreamEvent::Token{token_id,..}) if token_id==id)
        );
    }
    assert!(matches!(
        stalled.next().await,
        Some(StreamEvent::Finished {
            reason: FinishReason::Cancelled,
            completion_tokens: 64,
            ..
        })
    ));
    assert!(stalled.next().await.is_none());
}

#[test]
#[ignore = "requires pinned Qwen4 shards, nvidia-smi and an idle CUDA device"]
fn pressure_recovery() {
    let path = |key| PathBuf::from(std::env::var_os(key).unwrap());
    let (checkpoint, vocab) =
        Checkpoint::open(&path("RIBN_QWEN4_SHARD"), &path("RIBN_PLE_SHARD")).unwrap();
    let lanes = ServingLanes::Two.indexed();
    let weights = lanes
        .load(
            checkpoint,
            lanes.device_bytes().unwrap(),
            lanes.pinned_bytes().unwrap(),
        )
        .unwrap();
    let options = EngineOptions {
        max_requests: 3,
        max_output_tokens: None,
        scheduler_config: lanes.scheduler_config(),
        arena: lanes.arena().unwrap(),
        tokenizer: Arc::new(vocab),
        grammar_factory: None,
        grammar_masks: None,
        model_name: "qwen4-35b-a3b".into(),
        model_fingerprint: 0x9ac1_d6d2_0765_6af4,
    };
    let engine =
        ServingEngine::with_local_runner(options, Arc::default(), weights, ServingWeights::bind)
            .unwrap();
    tokio::runtime::Runtime::new().unwrap().block_on(async {
        let expected = peer(engine.submit(pressure_request(110)).await.unwrap()).await;
        let mut warm = None;
        for cycle in 0..5 {
            pressure_cycle(&engine, &expected).await;
            let mib = process_mib();
            eprintln!("cycle {cycle}: {mib} MiB");
            assert!(mib > 0);
            assert!(mib <= *warm.get_or_insert(mib) + 1);
        }
        let report = engine.drain().await.unwrap();
        eprintln!("{report:?}");
        assert_eq!(
            (report.completed_requests, report.cancelled_requests),
            (46, 10)
        );
        let retired = process_mib();
        eprintln!("after drain: {retired} MiB");
        assert!(retired + 18000 < warm.unwrap());
    });
}

#[test]
#[ignore = "requires pinned Qwen4 shards and an idle CUDA device"]
fn single_lane() {
    let path = |key| PathBuf::from(std::env::var_os(key).unwrap());
    let (checkpoint, vocab) =
        Checkpoint::open(&path("RIBN_QWEN4_SHARD"), &path("RIBN_PLE_SHARD")).unwrap();
    assert_eq!(vocab.vocab_size(), 248_320);
    assert_eq!(vocab.eos_token_ids(), &[248_046]);
    assert_eq!(vocab.token_bytes(11751).unwrap(), b" Paris");
    assert_eq!(vocab.token_bytes(248_044).unwrap(), b"");
    eprintln!("verified both shards and vocabulary");
    let lanes = ServingLanes::One.dense();
    let device = lanes.device_bytes().unwrap();
    let pinned = lanes.pinned_bytes().unwrap();
    let weights = lanes.load(checkpoint, device, pinned).unwrap();
    let options = EngineOptions {
        max_requests: 2,
        max_output_tokens: None,
        scheduler_config: lanes.scheduler_config(),
        arena: lanes.arena().unwrap(),
        tokenizer: Arc::new(vocab),
        grammar_factory: None,
        grammar_masks: None,
        model_name: "qwen4-35b-a3b".into(),
        model_fingerprint: 0x9ac1_d6d2_0765_6af4,
    };
    let engine =
        ServingEngine::with_local_runner(options, Arc::default(), weights, ServingWeights::bind)
            .unwrap();
    eprintln!("ready: {device} device bytes, {pinned} pinned");
    tokio::runtime::Runtime::new().unwrap().block_on(async {
        let prompt = vec![760, 6511, 314, 9338, 369];
        assert!(engine.submit(request(vec![248_320], 1)).await.is_err());
        assert!(engine.submit(request(vec![1; 2048], 1)).await.is_err());
        let raw = "The capital of France is";
        assert!(
            engine
                .submit(text_request(&"1".repeat(2048), 1))
                .await
                .is_err()
        );
        let mut abandoned = engine.submit(text_request(raw, 128)).await.unwrap();
        assert!(matches!(
            abandoned.next().await,
            Some(StreamEvent::Token {
                token_id: 11751,
                ..
            })
        ));
        drop(abandoned);
        let (tokens, text) = complete(&engine, text_request(raw, 10), prompt.len()).await;
        assert_eq!(
            tokens,
            [11751, 13, 561, 6511, 314, 9564, 369, 19241, 13, 561]
        );
        assert_eq!(text, " Paris. The capital of Germany is Berlin. The");
        eprintln!("cancel and restart: {text}");
        let split = (0..64).map(|i| 100 + (i * 197 + i / 19) % 30000).collect();
        assert_eq!(complete(&engine, request(split, 1), 64).await.0, [6]);
        assert_eq!(
            complete(&engine, request(prompt, 10), 5).await,
            (tokens, text)
        );
        let dense: Vec<_> = (0..2045)
            .map(|i| 100 + (i * 197 + i / 19) % 30000)
            .collect();
        assert!(engine.submit(request(dense.clone(), 4)).await.is_err());
        let mut long = engine.submit(request(dense.clone(), 3)).await.unwrap();
        assert!(matches!(
            long.next().await,
            Some(StreamEvent::Token { token_id: 6, .. })
        ));
        drop(long);
        let (ids, text) = complete(&engine, request(dense, 3), 2045).await;
        assert_eq!(ids, [6, 5, 13]);
        assert_eq!(text, "'&.");
        check_chat(&engine).await;
        let report = engine.drain().await.unwrap();
        assert_eq!(
            (report.completed_requests, report.cancelled_requests),
            (8, 2)
        );
        assert_eq!(report.arena.free_pages, report.arena.total_pages);
        assert_eq!(report.arena.pending_free_pages, 0);
        eprintln!("{report:?}");
    });
}

async fn check_chat(engine: &ServingEngine) {
    for (effort, prompt_len, count) in [
        ("off", 26, 3),
        ("low", 25, 17),
        ("high", 25, 39),
        ("xhigh", 26, 132),
    ] {
        let (mut stream, end) = engine
            .submit_chat(
                vec![("user".into(), "Reply yes.".into())],
                Some(effort.into()),
                SamplingParams {
                    max_tokens: 200,
                    ..Default::default()
                },
            )
            .await
            .unwrap();
        assert_eq!(end, (effort != "off").then_some(248_069));
        let mut ids = Vec::new();
        loop {
            match stream.next().await.unwrap() {
                StreamEvent::Token { token_id, .. } => ids.push(token_id),
                StreamEvent::Finished {
                    prompt_tokens,
                    completion_tokens,
                    ..
                } => {
                    assert_eq!((prompt_tokens, completion_tokens), (prompt_len, count));
                    break;
                }
                StreamEvent::Failed { message } => panic!("{message}"),
            }
        }
        assert_eq!(ids.len(), count);
        assert_eq!(
            ids.iter().position(|&id| Some(id) == end),
            end.map(|_| count - 4)
        );
        assert_eq!(&ids[count - 3..], [9175, 13, 248_046]);
    }
}

#[test]
#[ignore = "requires pinned Qwen4 shards and an idle CUDA device"]
fn indexed_grant_reuse() {
    use ribn_core::{PrefixNamespace, RequestId, RequestSpec, Scheduler};
    let path = |name| PathBuf::from(std::env::var_os(name).unwrap());
    let (checkpoint, vocab) =
        Checkpoint::open(&path("RIBN_QWEN4_SHARD"), &path("RIBN_PLE_SHARD")).unwrap();
    let plan = ServingLanes::Two.indexed();
    let mut weights = plan
        .load(
            checkpoint,
            plan.device_bytes().unwrap(),
            plan.pinned_bytes().unwrap(),
        )
        .unwrap();
    let mut runner = weights.bind().unwrap();
    let config = plan.scheduler_config();
    let arena = plan.arena().unwrap();
    runner.validate_binding(&config, &arena, &vocab).unwrap();
    assert!(
        runner
            .validate_binding(&config, &ServingLanes::Two.dense().arena().unwrap(), &vocab)
            .is_err()
    );
    assert_eq!(arena.total_pages, 2700);
    let mut scheduler = Scheduler::new(config, runner.state_layout().clone(), arena).unwrap();
    for (id, len) in [(1, 2053), (2, 5), (3, 5), (4, 2053)] {
        scheduler
            .enqueue(RequestSpec {
                req_id: RequestId(id),
                namespace: PrefixNamespace {
                    model_id: 1,
                    adapter_id: None,
                    tenant_salt: 0,
                },
                prompt: (0..len).map(|i| 100 + (i * 197 + i / 19) % 30000).collect(),
                sampling: SamplingParams {
                    max_tokens: 6,
                    top_logprobs: Some(2),
                    ..Default::default()
                },
                eos_token_ids: vec![],
                grammar_mask: None,
            })
            .unwrap();
    }
    let mut reports = [const { Vec::new() }; 4];
    let mut cancelled = false;
    let mut recycled = false;
    while scheduler.running_len() + scheduler.waiting_len() > 0 {
        let step = scheduler.plan_step().unwrap().unwrap();
        if let [survivor, fresh] = step.seqs.as_slice()
            && fresh.req_id == 3
            && fresh.position_offset == 0
        {
            assert!(cancelled);
            assert_eq!((survivor.req_id, survivor.position_offset), (2, 6));
            assert_eq!(survivor.recurrent_pages[0].0, 1350);
            assert_eq!(fresh.recurrent_pages[0].0, 0);
            // A stale continuation must fail before consuming the surviving slot.
            let mut stale = (*step).clone();
            stale.seqs[1].position_offset = 2054;
            assert!(runner.execute_step(&stale).is_err());
            recycled = true;
        }
        let output = runner.execute_step(&step).unwrap();
        for (id, report) in output.top_logprobs.iter().flatten() {
            reports[*id as usize - 1].push(report.clone());
        }
        scheduler.complete_step(output).unwrap();
        if !cancelled && reports[0].len() == 2 {
            scheduler.cancel_request(RequestId(1)).unwrap().unwrap();
            cancelled = true;
        }
    }
    assert!(recycled);
    assert_eq!(reports[1].len(), 6);
    assert_eq!(reports[1], reports[2]);
    assert_eq!(reports[3].len(), 6);
    assert_eq!(reports[0], reports[3][..2]);
    assert_eq!(scheduler.arena().free_pages(), 2700);
    assert_eq!(scheduler.arena().pending_free_pages(), 0);
}

fn enqueue_mixed_prompts(scheduler: &mut ribn_core::Scheduler) {
    use ribn_core::{PrefixNamespace, RequestId, RequestSpec};
    for (id, len) in [(1, 5), (2, 9), (3, 17), (4, 64)] {
        scheduler
            .enqueue(RequestSpec {
                req_id: RequestId(id),
                namespace: PrefixNamespace {
                    model_id: 1,
                    adapter_id: None,
                    tenant_salt: 0,
                },
                prompt: (0..len)
                    .map(|i| {
                        if id == 4 {
                            100 + i * 197 + i / 19
                        } else {
                            100 * id as u32 + i * 197
                        }
                    })
                    .collect(),
                sampling: SamplingParams {
                    max_tokens: if id == 3 { 12 } else { 8 },
                    top_logprobs: Some(2),
                    ..Default::default()
                },
                eos_token_ids: vec![],
                grammar_mask: None,
            })
            .unwrap();
    }
}

#[test]
#[ignore = "requires pinned Qwen4 shards and an idle CUDA device"]
fn two_lanes() {
    use ribn_core::{RequestId, Scheduler, StepPlan};
    let path = |name| PathBuf::from(std::env::var_os(name).unwrap());
    let (checkpoint, vocab) =
        Checkpoint::open(&path("RIBN_QWEN4_SHARD"), &path("RIBN_PLE_SHARD")).unwrap();
    let lanes = ServingLanes::Two.dense();
    let mut weights = lanes
        .load(
            checkpoint,
            lanes.device_bytes().unwrap(),
            lanes.pinned_bytes().unwrap(),
        )
        .unwrap();
    let mut runner = weights.bind().unwrap();
    let arena = lanes.arena().unwrap();
    let config = lanes.scheduler_config();
    runner.validate_binding(&config, &arena, &vocab).unwrap();
    let mut scheduler = Scheduler::new(config, runner.state_layout().clone(), arena).unwrap();
    enqueue_mixed_prompts(&mut scheduler);
    let mut steps = Vec::new();
    let mut paired = 0;
    while scheduler.running_len() + scheduler.waiting_len() > 0 {
        let plan = scheduler.plan_step().unwrap().unwrap();
        if steps.len() == 1 {
            assert_eq!(
                plan.seqs
                    .iter()
                    .map(|s| s.position_offset)
                    .collect::<Vec<_>>(),
                [5, 9]
            );
        }
        if steps.len() == 2 {
            let [b, c] = plan.seqs.as_slice() else {
                panic!("expected surviving and recycled slots")
            };
            assert_eq!(
                (b.req_id, b.position_offset, c.req_id, c.position_offset),
                (2, 10, 3, 0)
            );
            assert!(b.emit_token && c.emit_token);
            assert!(b.recurrent_pages[0].0 > 0);
            assert_eq!(c.recurrent_pages[0].0, 0);
        }
        if plan.seqs.len() == 2 && plan.total_tokens() == 2 {
            paired += 1;
        }
        let output = runner.execute_step(&plan).unwrap();
        for seq in plan
            .seqs
            .iter()
            .filter(|s| s.req_id == 4 && s.position_offset < 64)
        {
            assert_eq!(seq.token_ids.len(), 32);
            assert_eq!(plan.total_tokens(), 33);
            assert_eq!(plan.seqs[0].req_id, 3);
            if seq.emit_token {
                assert_eq!(output.sampled_tokens.last(), Some(&(4, vec![6])));
            }
        }
        scheduler.complete_step(output.clone()).unwrap();
        steps.push((plan, output));
        if steps.len() == 2 {
            scheduler.cancel_request(RequestId(1)).unwrap().unwrap();
        }
    }
    assert!(paired >= 2);
    assert_eq!(
        scheduler.arena().free_pages(),
        scheduler.arena().total_pages as usize
    );
    assert_eq!(scheduler.arena().pending_free_pages(), 0);
    // Replay identical chunks and inputs one sequence at a time. Every
    // request starts from reset, including C after reusing A's grant.
    for (plan, expected) in steps {
        let mut tokens = Vec::new();
        let mut reports = Vec::new();
        for seq in &plan.seqs {
            let single = runner
                .execute_step(&StepPlan {
                    step_id: plan.step_id,
                    seqs: vec![seq.clone()],
                })
                .unwrap();
            tokens.extend(single.sampled_tokens);
            reports.extend(single.top_logprobs.unwrap_or_default());
        }
        assert_eq!(tokens, expected.sampled_tokens);
        assert_eq!(reports, expected.top_logprobs.unwrap_or_default());
    }
    eprintln!("{paired} shared decode steps matched serial replay");
}
