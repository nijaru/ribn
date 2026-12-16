//! Real single-lane engine, not a standalone decoder loop.
#![cfg(all(feature = "cuda", target_os = "linux"))]
use ribn_core::{FinishReason, SamplingParams, TokenizerBridge};
use ribn_cuda::qwen4::ServingWeights;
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

async fn complete(engine: &ServingEngine, ids: Vec<u32>, n: u32) -> (Vec<u32>, String) {
    let len = ids.len();
    let mut stream = engine.submit(request(ids, n)).await.unwrap();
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
    let device = ServingWeights::device_bytes().unwrap();
    let pinned = ServingWeights::pinned_bytes().unwrap();
    let weights = ServingWeights::load(checkpoint, device, pinned).unwrap();
    let options = EngineOptions {
        max_requests: 2,
        max_output_tokens: None,
        scheduler_config: ServingWeights::scheduler_config(),
        arena: ServingWeights::arena().unwrap(),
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
        assert!(engine.submit(request(vec![1; 256], 1)).await.is_err());
        let mut unsupported = request(vec![], 1);
        unsupported.prompt_tokens = None;
        unsupported.prompt = "text".into();
        assert!(engine.submit(unsupported).await.is_err());
        let mut abandoned = engine.submit(request(prompt.clone(), 128)).await.unwrap();
        assert!(matches!(
            abandoned.next().await,
            Some(StreamEvent::Token {
                token_id: 11751,
                ..
            })
        ));
        drop(abandoned);
        let (tokens, text) = complete(&engine, prompt.clone(), 10).await;
        assert_eq!(
            tokens,
            [11751, 13, 561, 6511, 314, 9564, 369, 19241, 13, 561]
        );
        assert_eq!(text, " Paris. The capital of Germany is Berlin. The");
        eprintln!("cancel and restart: {text}");
        let split = (0..64).map(|i| 100 + (i * 197 + i / 19) % 30000).collect();
        assert_eq!(complete(&engine, split, 1).await.0, [6]);
        assert_eq!(complete(&engine, prompt, 1).await.0, [11751]);
        let report = engine.drain().await.unwrap();
        assert_eq!(
            (report.completed_requests, report.cancelled_requests),
            (3, 1)
        );
        assert_eq!(report.arena.free_pages, report.arena.total_pages);
        assert_eq!(report.arena.pending_free_pages, 0);
        eprintln!("{report:?}");
    });
}
