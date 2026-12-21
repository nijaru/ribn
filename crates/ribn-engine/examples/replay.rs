//! Direct token-ID replay. The driver owns the schedule and output oracle.
use ribn_core::RibnError;
use ribn_engine::{EngineRequest, FinishReason, SamplingParams, ServingEngine, StreamEvent};
use serde::Deserialize;
use serde_json::{Value, json};
use std::{sync::Arc, time::Duration};
use tokio::time::{Instant, sleep_until};

type Result<T> = std::result::Result<T, Box<dyn std::error::Error + Send + Sync>>;

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Offer {
    planned_ms: u64,
    kind: String,
    prompt: Vec<u32>,
    max_tokens: u32,
    disconnect_after: Option<usize>,
}

async fn offer(engine: Arc<ServingEngine>, origin: Instant, spec: Offer) -> Result<Value> {
    let expected_prompt = spec.prompt.len();
    let request = EngineRequest {
        prompt: String::new(),
        prompt_tokens: Some(spec.prompt),
        sampling: SamplingParams {
            max_tokens: spec.max_tokens,
            ..Default::default()
        },
        stop: vec![],
        response_schema: None,
    };
    let now = || origin.elapsed().as_secs_f64() * 1000.;
    sleep_until(origin + Duration::from_millis(spec.planned_ms)).await;
    let sent = now();
    let mut pieces = Vec::new();
    let mut arrivals = Vec::new();
    let mut request_id = None;
    let outcome = match engine.submit(request).await {
        Err(RibnError::CapacityExceeded(message)) if message == "request slots exhausted" => {
            "rejected"
        }
        Err(error) => return Err(error.into()),
        Ok(mut stream) => {
            request_id = Some(stream.req_id().0);
            loop {
                match stream.recv().await.ok_or("missing finish")? {
                    StreamEvent::Token { text, .. } => {
                        if !text.is_empty() {
                            arrivals.push(now());
                            pieces.push(text);
                            if Some(pieces.len()) == spec.disconnect_after {
                                break "disconnect";
                            }
                        }
                    }
                    StreamEvent::Finished {
                        reason: FinishReason::Length,
                        completion_tokens,
                        prompt_tokens,
                        ..
                    } if completion_tokens == spec.max_tokens as usize
                        && prompt_tokens == expected_prompt =>
                    {
                        break "completed";
                    }
                    event => return Err(format!("unexpected stream event: {event:?}").into()),
                }
            }
        }
    };
    let end = now();
    Ok(
        json!({"request":request_id,"kind":spec.kind, "planned_ms":spec.planned_ms, "sent_ms":sent, "end_ms":end,
        "pieces":pieces, "arrivals_ms":arrivals, "outcome":outcome}),
    )
}

async fn replay(engine: Arc<ServingEngine>, offers: Vec<Offer>) -> Result<Value> {
    let origin = Instant::now() + Duration::from_millis(100);
    let tasks: Vec<_> = offers
        .into_iter()
        .map(|s| tokio::spawn(offer(engine.clone(), origin, s)))
        .collect();
    let mut rows = Vec::new();
    for task in tasks {
        rows.push(task.await??);
    }
    let report = engine.drain().await?;
    let arena = report.arena;
    if arena.free_pages != arena.total_pages
        || arena.pending_free_pages != 0
        || arena.total_pages == 0
    {
        return Err("incomplete arena recovery".into());
    }
    let result = json!({"rows": rows,"completed": report.completed_requests,"cancelled":report.cancelled_requests,"pages":arena.total_pages});
    #[cfg(feature = "step-trace")]
    let result = {
        let mut result = result;
        result["trace"] = serde_json::to_value(engine.step_trace().ok_or("missing step trace")?)?;
        result
    };
    Ok(result)
}

#[cfg(all(target_os = "linux", feature = "cuda"))]
fn main() -> Result<()> {
    use std::env::{args, var};
    let offers = serde_json::from_reader(std::io::stdin())?;
    let engine = ribn_engine::Qwen4Options {
        max_concurrency: args().nth(1).ok_or("expected lane count")?.parse()?,
        max_requests: 3,
        ..Default::default()
    }
    .load(var("RIBN_QWEN4_SHARD")?, var("RIBN_PLE_SHARD")?)?;
    let result = tokio::runtime::Builder::new_current_thread()
        .enable_time()
        .build()?
        .block_on(replay(Arc::new(engine), offers))?;
    println!("{result}");
    Ok(())
}

#[cfg(not(all(target_os = "linux", feature = "cuda")))]
fn main() -> Result<()> {
    let _ = replay;
    Err("replay requires Linux CUDA".into())
}
