//! Direct chat counterpart to `benchmarks/glimmer_workload.py`. No output text in receipts.
use ribn_engine::{FinishReason, RequestStream, SamplingParams, ServingEngine, StreamEvent};
use serde::Deserialize;
use serde_json::{Value, json};
use std::{sync::Arc, time::Duration};
use tokio::time::{Instant, sleep, sleep_until, timeout};

type Result<T> = std::result::Result<T, Box<dyn std::error::Error + Send + Sync>>;

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Case {
    messages: Vec<(String, String)>,
    max_tokens: u32,
    expected: String,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Workload {
    count: Case,
    digit: Case,
    groups: Vec<Vec<(u64, bool)>>,
}

async fn submit(engine: &ServingEngine, case: &Case) -> Result<RequestStream> {
    let (stream, reasoning) = engine
        .submit_chat(
            case.messages.clone(),
            Some("low".into()),
            SamplingParams {
                max_tokens: case.max_tokens,
                ..Default::default()
            },
        )
        .await?;
    if reasoning.is_some() {
        return Err("expected filtered chat".into());
    }
    Ok(stream)
}

fn ms(start: Instant) -> f64 {
    start.elapsed().as_secs_f64() * 1000.
}

async fn collect(mut stream: RequestStream, sent: Instant, case: &Case) -> Result<Value> {
    let mut arrivals = Vec::new();
    let mut text = String::new();
    loop {
        match stream.recv().await {
            Some(StreamEvent::Token { text: delta, .. }) => {
                if !delta.is_empty() {
                    arrivals.push(ms(sent));
                    text.push_str(&delta);
                }
            }
            Some(StreamEvent::Finished {
                reason: FinishReason::Eos | FinishReason::Stop,
                prompt_tokens,
                completion_tokens,
                cached_tokens: None | Some(0),
            }) => {
                let elapsed = ms(sent);
                if text != case.expected || arrivals.is_empty() {
                    return Err("unexpected visible answer".into());
                }
                return Ok(
                    json!({"request": stream.req_id().0, "prompt": prompt_tokens,
                    "generated": completion_tokens, "finish": "stop", "arrivals": arrivals, "elapsed_ms": elapsed}),
                );
            }
            _ => return Err("missing successful uncached finish".into()),
        }
    }
}

async fn waiting(engine: &ServingEngine, queued: u64, cancelled: u64) -> Result<()> {
    let metrics = engine.metrics();
    timeout(Duration::from_secs(1), async {
        loop {
            let snapshot = metrics.snapshot();
            if (
                snapshot.active_requests,
                snapshot.waiting_requests,
                snapshot.cancelled_total,
            ) == (1, queued, cancelled)
            {
                break;
            }
            sleep(Duration::from_millis(2)).await;
        }
    })
    .await?;
    Ok(())
}

async fn contention(engine: &ServingEngine, spec: &Workload) -> Result<Value> {
    use std::sync::atomic::Ordering::Relaxed;
    // Only the count can execute between these two samples. The first
    // sampled token contributes TTFT; each following token increments ITL.
    let metrics = engine.metrics();
    let before = metrics.itl_count.load(Relaxed);
    let mut active = submit(engine, &spec.count).await?;
    loop {
        match active.recv().await {
            Some(StreamEvent::Token { text, .. }) if text.is_empty() => (),
            Some(StreamEvent::Token { text, .. }) if spec.count.expected.starts_with(&text) => {
                break;
            }
            _ => return Err("missing first count text".into()),
        }
    }
    let abandoned = submit(engine, &spec.digit).await?;
    let sent = Instant::now();
    let survivor = submit(engine, &spec.digit).await?;
    waiting(engine, 2, 0).await?;
    if !matches!(engine.generate("overflow", 1).await,
        Err(ribn_core::RibnError::CapacityExceeded(message)) if message == "request slots exhausted")
    {
        return Err("expected refusal at three live streams".into());
    }
    let queued = abandoned.req_id().0;
    drop(abandoned);
    waiting(engine, 1, 1).await?;
    // Replace the queued request while the original generation is still live.
    let admitted = Instant::now();
    let replacement = submit(engine, &spec.digit).await?;
    waiting(engine, 2, 1).await?;
    let running = active.req_id().0;
    let sampled = 1 + metrics.itl_count.load(Relaxed) - before;
    drop(active);
    waiting(engine, 1, 2).await?;
    // Both surviving streams still hold their permits. This submission
    // must use the slot released by the cancelled running request.
    let restored = Instant::now();
    let last = submit(engine, &spec.digit).await?;
    let peers = [
        collect(survivor, sent, &spec.digit).await?,
        collect(replacement, admitted, &spec.digit).await?,
        collect(last, restored, &spec.digit).await?,
    ];
    Ok(json!({"queued": queued, "active": running, "sampled_before_drop": sampled, "peers": peers}))
}

async fn replay(engine: Arc<ServingEngine>, spec: Arc<Workload>) -> Result<Value> {
    let mut rows = Vec::new();
    for group in &spec.groups {
        let origin = Instant::now() + Duration::from_millis(50);
        let mut jobs = Vec::new();
        for &(offset, count) in group {
            let engine = engine.clone();
            let spec = spec.clone();
            jobs.push(tokio::spawn(async move {
                let case = if count { &spec.count } else { &spec.digit };
                sleep_until(origin + Duration::from_millis(offset)).await;
                let sent = Instant::now();
                let stream = submit(&engine, case).await?;
                let mut row = collect(stream, sent, case).await?;
                row["sent_ms"] = json!((sent - origin).as_secs_f64() * 1000.);
                Result::Ok(row)
            }));
        }
        for job in jobs {
            rows.push(job.await??);
        }
    }
    let cancellation = contention(&engine, &spec).await?;
    let report = engine.drain().await?;
    let arena = report.arena;
    if report.cancelled_requests != 2
        || report.completed_requests != rows.len() as u64 + 3
        || arena.total_pages == 0
        || arena.free_pages != arena.total_pages
        || arena.pending_free_pages != 0
    {
        return Err("unexpected settlement or arena recovery".into());
    }
    Ok(
        json!({"rows": rows, "cancellation": cancellation, "pages": arena.total_pages,
        "completed": report.completed_requests, "cancelled": report.cancelled_requests,
        "trace": engine.step_trace().ok_or("missing drained trace")?}),
    )
}

#[cfg(all(target_os = "linux", feature = "cuda"))]
fn main() -> Result<()> {
    let spec = serde_json::from_reader(std::io::stdin())?;
    let engine = ribn_engine::GlimmerOptions {
        max_requests: 3,
        ..Default::default()
    }
    .load(std::env::var("RIBN_GLIMMER_GGUF")?)?;
    let result = tokio::runtime::Builder::new_current_thread()
        .enable_time()
        .build()?
        .block_on(replay(Arc::new(engine), Arc::new(spec)))?;
    println!("{result}");
    Ok(())
}

#[cfg(not(all(target_os = "linux", feature = "cuda")))]
fn main() -> Result<()> {
    let _ = replay;
    Err("Glimmer replay requires Linux CUDA".into())
}
