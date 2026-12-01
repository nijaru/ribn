//! Exercise the actual TCP/HTTP entry point, real tokenizer, facade and driver.
//! Only device execution is substituted; these are not GPU qualification tests.
mod support;

use std::sync::Arc;
use std::sync::atomic::Ordering;
use std::time::Duration;

use ribn_server::{Readiness, Server, ServerConfig, ServerError};
use ribn_text::TextError;
use serde_json::{Value, json};
use support::{Plan, Running, exchange, first_delta, owner, post, read_reply, wait_until};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::sync::oneshot;

fn prompt(stream: bool, tokens: u32) -> String {
    json!({"model": "ribn", "prompt": "a", "stream": stream, "max_tokens": tokens}).to_string()
}

#[tokio::test]
#[ignore = "requires RIBN_OPENAI_NODE and RIBN_OPENAI_SDK (installed official SDK)"]
async fn openai_sdk_protocol_and_usage() {
    let sdk = support::sdk::Client::configured();
    let running = Running::start(ServerConfig::default(), Arc::new(Plan::default()), 2).await;
    let result = sdk.run(running.address, "protocol").await;
    let (_, stopped) = running.stop().await;
    assert!(stopped.is_ok(), "{stopped:?}");
    let report = result.expect("official SDK protocol gate");
    assert_eq!(report["requests"], 8);
    assert_eq!(report["hidden_eos_usage"]["completion_tokens"], 1);
}

#[tokio::test]
#[ignore = "requires RIBN_OPENAI_NODE and RIBN_OPENAI_SDK (installed official SDK)"]
async fn openai_sdk_break_abandons_before_client_exit_and_recovers() {
    let sdk = support::sdk::Client::configured();
    let plan = Arc::new(Plan::default());
    plan.hold.store(true, Ordering::SeqCst);
    let running = Running::start(
        ServerConfig {
            max_requests: 1,
            ..ServerConfig::default()
        },
        plan.clone(),
        1,
    )
    .await;
    let abandoned = sdk.run(running.address, "abort").await;
    plan.hold.store(false, Ordering::SeqCst);
    let retired = tokio::time::timeout(Duration::from_secs(3), async {
        while plan.live.load(Ordering::SeqCst) != 0 {
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
    })
    .await;
    let cancelled_produced = plan.produced.load(Ordering::SeqCst);
    let recovered = if retired.is_ok() {
        Some(sdk.run(running.address, "recover").await)
    } else {
        None
    };
    let (_, stopped) = running.stop().await;
    assert!(stopped.is_ok(), "{stopped:?}");
    assert!(
        retired.is_ok(),
        "retirement timed out; SDK result: {abandoned:?}"
    );
    assert_eq!(
        abandoned.expect("official SDK abort gate")["observed_abandoned_before_exit"],
        true
    );
    assert!(
        cancelled_produced <= 2,
        "SDK break must not finish 50 tokens"
    );
    assert_eq!(
        recovered
            .expect("retired owner permits recovery")
            .expect("official SDK recovery gate")["recovered"],
        true
    );
    assert_eq!(plan.live.load(Ordering::SeqCst), 0);
}

#[tokio::test]
async fn completion_chat_streaming_and_usage_have_one_ordered_terminal() {
    let running = Running::start(ServerConfig::default(), Arc::new(Plan::default()), 2).await;
    for (path, body, text_key) in [
        ("/v1/completions", prompt(true, 3), "text"),
        (
            "/v1/chat/completions",
            json!({"model":"ribn", "messages":[{"role":"user", "content":"a"}],
            "stream":true, "max_tokens":3, "stream_options":{"include_usage":true}})
            .to_string(),
            "content",
        ),
    ] {
        let reply = running.post(path, &body).await;
        assert_eq!(reply.status, 200);
        let mut chunks = reply
            .body
            .split("\n\n")
            .filter_map(|s| s.strip_prefix("data: "))
            .collect::<Vec<_>>();
        assert_eq!(chunks.pop(), Some("[DONE]"));
        let values = chunks
            .iter()
            .map(|s| serde_json::from_str::<Value>(s).unwrap())
            .collect::<Vec<_>>();
        let finishes = values
            .iter()
            .filter(|v| v["choices"][0]["finish_reason"] == "length")
            .collect::<Vec<_>>();
        assert_eq!(finishes.len(), 1);
        let mut text = String::new();
        for value in &values {
            let choice = &value["choices"][0];
            if let Some(delta) = choice[text_key]
                .as_str()
                .or_else(|| choice["delta"][text_key].as_str())
            {
                text.push_str(delta);
            }
        }
        assert_eq!(text, "xxx");
        if text_key == "content" {
            assert_eq!(values[0]["choices"][0]["delta"]["role"], "assistant");
            assert_eq!(values.last().unwrap()["usage"]["completion_tokens"], 3);
            assert_eq!(values.last().unwrap()["choices"], json!([]));
        }
    }
    let reply = running.post("/v1/completions", &prompt(false, 2)).await;
    let value: Value = serde_json::from_str(&reply.body).unwrap();
    assert_eq!(reply.status, 200);
    assert_eq!(value["choices"][0]["text"], "xx");
    assert_eq!(value["usage"]["total_tokens"], 3);
    assert!(
        running
            .get("/metrics")
            .await
            .body
            .contains("ribn_requests_completed_total 3\n")
    );
    assert!(running.stop().await.1.is_ok());
}

fn aiperf_capture(running: &Running, case: &str) -> (tokio::process::Command, std::path::PathBuf) {
    let python = std::path::PathBuf::from(
        std::env::var_os("RIBN_AIPERF_PYTHON").expect("RIBN_AIPERF_PYTHON"),
    );
    assert!(python.is_absolute() && python.is_file());
    let output = std::path::PathBuf::from(
        std::env::var_os("RIBN_AIPERF_OUTPUT").expect("RIBN_AIPERF_OUTPUT"),
    );
    assert!(output.is_absolute() && !output.exists());
    let mut command = tokio::process::Command::new(python);
    command
        .arg(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../benchmarks/endpoint_timing_integration.py"
        ))
        .arg(case)
        .arg(format!("http://{}", running.address))
        .arg(&output)
        .env("PYTHONDONTWRITEBYTECODE", "1")
        .env_remove("HF_HUB_OFFLINE")
        .env_remove("TRANSFORMERS_OFFLINE")
        .kill_on_drop(true);
    (command, output)
}

#[tokio::test]
#[ignore = "requires pinned RIBN_AIPERF_PYTHON and a new RIBN_AIPERF_OUTPUT directory"]
async fn aiperf_captures_ribn_server_timing() {
    let running = Running::start(ServerConfig::default(), Arc::new(Plan::default()), 2).await;
    let (mut command, _) = aiperf_capture(&running, "timing");
    let result = tokio::time::timeout(Duration::from_secs(130), command.status()).await;
    assert!(running.stop().await.1.is_ok());
    assert!(result.expect("AIPerf timing deadline").unwrap().success());
}

fn counter(metrics: &str, metric: &str) -> u64 {
    metrics
        .lines()
        .filter_map(|line| line.split_once(' '))
        .find_map(|(key, value)| (key == metric).then_some(value))
        .unwrap_or_else(|| panic!("missing {metric} in {metrics}"))
        .parse()
        .unwrap()
}

#[tokio::test]
#[ignore = "requires pinned RIBN_AIPERF_PYTHON and a new RIBN_AIPERF_OUTPUT directory"]
async fn aiperf_reconciles_adapter_overload_and_recovery() {
    let plan = Arc::new(Plan::default());
    plan.defer.store(true, Ordering::SeqCst);
    // Four runtime permits, one HTTP generation slot. Hold actual model
    // admission so the transport slot stays charged until all four arrive.
    let running = Running::start(
        ServerConfig {
            max_requests: 1,
            ..ServerConfig::default()
        },
        plan.clone(),
        4,
    )
    .await;
    let (mut command, output) = aiperf_capture(&running, "overload");
    let mut client = command.spawn().unwrap();
    let blocked = tokio::select! {
        status = client.wait() => panic!("AIPerf exited before overload was observed: {status:?}"),
        snapshot = tokio::time::timeout(Duration::from_secs(85), async {
            loop {
                let metrics = running.get("/metrics").await.body;
                if counter(&metrics, "ribn_requests_rejected_total") >= 3
                    && plan.deferred_attempts.load(Ordering::SeqCst) > 0
                {
                    return metrics;
                }
                tokio::time::sleep(Duration::from_millis(50)).await;
            }
        }) => snapshot,
    };
    let deferred = plan.deferred_attempts.load(Ordering::SeqCst);
    let admitted_while_blocked = plan.admitted.load(Ordering::SeqCst);
    plan.defer.store(false, Ordering::SeqCst);
    plan.admission.publish();
    let status = tokio::time::timeout(Duration::from_secs(45), client.wait()).await;
    let blocked = blocked.expect("adapter never reached saturated state");
    std::fs::write(output.join("saturated.prom"), &blocked).unwrap();
    assert!(status.expect("AIPerf exit deadline").unwrap().success());
    assert_eq!(counter(&blocked, "ribn_ready"), 1);
    assert_eq!(counter(&blocked, "ribn_requests_total"), 4);
    assert_eq!(counter(&blocked, "ribn_requests_active"), 1);
    assert_eq!(counter(&blocked, "ribn_requests_rejected_total"), 3);
    assert_eq!(counter(&blocked, "ribn_requests_completed_total"), 0);
    assert_eq!(admitted_while_blocked, 0);

    let settled = running.get("/metrics").await.body;
    std::fs::write(output.join("settled.prom"), &settled).unwrap();
    let audited: Value =
        serde_json::from_slice(&std::fs::read(output.join("revalidated.json")).unwrap()).unwrap();
    for (name, expected) in [
        ("requests_total", &audited["attempted_requests"]),
        ("requests_rejected_total", &audited["failed_requests"]),
        (
            "requests_completed_total",
            &audited["terminal_usage"]["verified_requests"],
        ),
        (
            "prompt_tokens_total",
            &audited["terminal_usage"]["prompt_tokens"],
        ),
        (
            "completion_tokens_total",
            &audited["terminal_usage"]["completion_tokens"],
        ),
    ] {
        assert_eq!(
            counter(&settled, &format!("ribn_{name}")),
            expected.as_u64().unwrap(),
            "{name}"
        );
    }
    let admitted_after_burst = plan.admitted.load(Ordering::SeqCst);
    assert_eq!(admitted_after_burst, 1);
    assert_eq!(plan.live.load(Ordering::SeqCst), 0);

    check_overload_recovery(&running, &output, &settled).await;
    let admitted_after_recovery = plan.admitted.load(Ordering::SeqCst);
    assert_eq!(admitted_after_recovery, 2);
    assert_eq!(plan.live.load(Ordering::SeqCst), 0);
    assert!(running.stop().await.1.is_ok());
    std::fs::write(
        output.join("engine-admission.json"),
        json!({
            "deferrals_while_blocked": deferred,
            "admitted_while_blocked": admitted_while_blocked,
            "admitted_after_burst": admitted_after_burst,
            "admitted_after_recovery": admitted_after_recovery,
        })
        .to_string(),
    )
    .unwrap();
}

async fn check_overload_recovery(running: &Running, output: &std::path::Path, settled: &str) {
    // Recovery is outside the profiled burst and charged separately.
    let body = json!({"model":"ribn","prompt":"a","stream":true,"max_tokens":3,
        "stream_options":{"include_usage":true}});
    let recovered = running.post("/v1/completions", &body.to_string()).await;
    std::fs::write(output.join("recovery.sse"), &recovered.body).unwrap();
    assert_eq!(recovered.status, 200);
    assert!(recovered.body.contains("\"text\":\"x\""));
    assert!(recovered.body.contains("\"finish_reason\":\"length\""));
    assert!(recovered.body.contains("\"completion_tokens\":3"));
    assert!(recovered.body.ends_with("data: [DONE]\n\n"));
    let final_metrics = running.get("/metrics").await.body;
    std::fs::write(output.join("recovered.prom"), &final_metrics).unwrap();
    for metrics in [settled, &final_metrics] {
        for name in [
            "requests_active",
            "requests_failed_total",
            "requests_abandoned_total",
            "connections_rejected_total",
            "connection_deadlines_total",
        ] {
            assert_eq!(counter(metrics, &format!("ribn_{name}")), 0, "{name}");
        }
        assert_eq!(counter(metrics, "ribn_ready"), 1);
    }
    for (name, delta) in [
        ("requests_total", 1),
        ("requests_rejected_total", 0),
        ("requests_completed_total", 1),
        ("prompt_tokens_total", 1),
        ("completion_tokens_total", 3),
    ] {
        let name = format!("ribn_{name}");
        assert_eq!(
            counter(&final_metrics, &name),
            counter(settled, &name) + delta,
            "{name}"
        );
    }
}

fn timed_post(body: &str) -> String {
    post("/v1/completions", body).replacen("Host:", "X-Ribn-Timing: capture\r\nHost:", 1)
}

#[tokio::test]
async fn timing_receipt_separates_body_wait_actual_admission_and_first_token() {
    let plan = Arc::new(Plan::default());
    plan.defer.store(true, Ordering::SeqCst);
    plan.hold_prefill.store(true, Ordering::SeqCst);
    let running = Running::start(ServerConfig::default(), plan.clone(), 1).await;
    let request = timed_post(&prompt(true, 3));
    let mut socket = tokio::net::TcpStream::connect(running.address)
        .await
        .unwrap();
    let (partial, remainder) = request.split_at(request.len() - 1);
    socket.write_all(partial.as_bytes()).await.unwrap();
    wait_until(|| async {
        running
            .get("/metrics")
            .await
            .body
            .contains("ribn_requests_active 1\n")
    })
    .await;
    let pause = Duration::from_millis(25);
    tokio::time::sleep(pause).await;
    socket.write_all(remainder.as_bytes()).await.unwrap();

    wait_until(|| async { plan.deferred_attempts.load(Ordering::SeqCst) > 0 }).await;
    assert_eq!(plan.live.load(Ordering::SeqCst), 0);
    tokio::time::sleep(pause).await;
    plan.defer.store(false, Ordering::SeqCst);
    plan.admission.publish();

    wait_until(|| async { plan.submitted.load(Ordering::SeqCst) == 1 }).await;
    assert_eq!(plan.live.load(Ordering::SeqCst), 1);
    assert_eq!(plan.produced.load(Ordering::SeqCst), 0);
    tokio::time::sleep(pause).await;
    plan.hold_prefill.store(false, Ordering::SeqCst);

    let reply = read_reply(&mut socket).await;
    assert_eq!(reply.status, 200);
    assert_eq!(reply.body.matches("\"ribn_timing\"").count(), 1);
    let first: Value = serde_json::from_str(
        reply
            .body
            .lines()
            .next()
            .unwrap()
            .strip_prefix("data: ")
            .unwrap(),
    )
    .unwrap();
    assert_eq!(first["choices"][0]["text"], "x");
    assert!(first["id"].as_str().unwrap().starts_with("ribn-"));
    let t = &first["ribn_timing"];
    let marks = [
        "body_ready_ns",
        "enqueued_ns",
        "admitted_ns",
        "first_prefill_submit_ns",
        "first_token_ns",
        "first_sse_ns",
    ]
    .map(|name| t[name].as_u64().unwrap());
    assert!(marks.is_sorted(), "{marks:?}");
    let min = 20_000_000;
    assert!(marks[0] >= min, "slot-to-body {marks:?}");
    assert!(marks[2] - marks[1] >= min, "enqueue-to-admit {marks:?}");
    assert!(marks[4] - marks[3] >= min, "submit-to-output {marks:?}");
    assert!(reply.body.ends_with("data: [DONE]\n\n"));

    let untimed = running.post("/v1/completions", &prompt(true, 2)).await;
    let collected = exchange(running.address, &timed_post(&prompt(false, 2))).await;
    let hidden_eos = exchange(
        running.address,
        &timed_post(
            &json!({"model":"ribn","prompt":"e","stream":true,"max_tokens":2,
            "stream_options":{"include_usage":true}})
            .to_string(),
        ),
    )
    .await;
    for response in [&untimed, &collected, &hidden_eos] {
        assert_eq!(response.status, 200);
        assert!(!response.body.contains("ribn_timing"));
    }
    assert!(hidden_eos.body.contains("\"finish_reason\":\"stop\""));
    assert!(hidden_eos.body.ends_with("data: [DONE]\n\n"));
    assert!(running.stop().await.1.is_ok());
}

#[tokio::test]
async fn timing_receipt_does_not_confuse_first_token_with_visible_sse() {
    let plan = Arc::new(Plan::default());
    plan.hold.store(true, Ordering::SeqCst);
    let running = Running::start(ServerConfig::default(), plan.clone(), 1).await;
    let body = json!({"model":"ribn","prompt":"a","stream":true,"max_tokens":2,"stop":["xy"]});
    let timed = timed_post(&body.to_string());
    let address = running.address;
    let task = tokio::spawn(async move { exchange(address, &timed).await });
    wait_until(|| async { plan.produced.load(Ordering::SeqCst) == 1 }).await;
    // The first `x` is held as a possible stop prefix. A second `x` reveals
    // visible content; the receipt must measure that later event.
    tokio::time::sleep(Duration::from_millis(25)).await;
    plan.hold.store(false, Ordering::SeqCst);
    let reply = task.await.unwrap();
    assert_eq!(reply.status, 200);
    assert_eq!(reply.body.matches("\"ribn_timing\"").count(), 1);
    let first: Value = serde_json::from_str(
        reply
            .body
            .lines()
            .next()
            .unwrap()
            .strip_prefix("data: ")
            .unwrap(),
    )
    .unwrap();
    assert_eq!(first["choices"][0]["text"], "x");
    let t = &first["ribn_timing"];
    let gap = t["first_sse_ns"].as_u64().unwrap() - t["first_token_ns"].as_u64().unwrap();
    assert!(gap >= 20_000_000, "token-to-visible-SSE gap: {gap}");
    assert!(running.stop().await.1.is_ok());
}

#[tokio::test]
async fn timing_receipt_yields_to_the_original_frame_limit() {
    let running = Running::start(ServerConfig::default(), Arc::new(Plan::default()), 1).await;
    let body = json!({"model":"ribn","prompt":"b","stream":true,"max_tokens":1}).to_string();
    let ordinary = running.post("/v1/completions", &body).await;
    let first = ordinary.body.lines().next().unwrap();
    let content: Value = serde_json::from_str(first.strip_prefix("data: ").unwrap()).unwrap();
    assert_eq!(content["choices"][0]["text"].as_str().unwrap().len(), 4096);
    assert!(running.stop().await.1.is_ok());

    let capped = Running::start(
        ServerConfig {
            max_response_bytes: first.len() + 32,
            ..ServerConfig::default()
        },
        Arc::new(Plan::default()),
        1,
    )
    .await;
    let timed = timed_post(&body);
    let reply = exchange(capped.address, &timed).await;
    assert_eq!(reply.status, 200);
    let first: Value = serde_json::from_str(
        reply
            .body
            .lines()
            .next()
            .unwrap()
            .strip_prefix("data: ")
            .unwrap(),
    )
    .unwrap();
    assert_eq!(first["choices"][0]["text"], content["choices"][0]["text"]);
    assert!(!reply.body.contains("ribn_timing"));
    assert!(reply.body.contains("\"finish_reason\":\"length\""));
    assert!(reply.body.ends_with("data: [DONE]\n\n"));
    assert!(capped.stop().await.1.is_ok());
}

#[tokio::test]
async fn permanent_admission_rejection_is_a_client_error_in_both_modes() {
    let running = Running::start(
        ServerConfig::default(),
        Arc::new(Plan {
            rejected_prompt_byte: Some(b'r'),
            ..Plan::default()
        }),
        2,
    )
    .await;
    let rejected = |stream| {
        json!({
            "model": "ribn", "prompt": "r", "max_tokens": 3, "stream": stream
        })
        .to_string()
    };
    let collected = running.post("/v1/completions", &rejected(false)).await;
    assert_eq!(collected.status, 400);
    let error: Value = serde_json::from_str(&collected.body).unwrap();
    assert_eq!(error["error"]["code"], "invalid_request");
    assert!(error.get("usage").is_none());
    assert!(!collected.body.contains("fixture-specific"));

    let streamed = running.post("/v1/completions", &rejected(true)).await;
    assert_eq!(
        streamed.status, 200,
        "SSE headers precede backend admission"
    );
    let frames: Vec<_> = streamed
        .body
        .split("\n\n")
        .filter_map(|frame| frame.strip_prefix("data: "))
        .collect();
    assert_eq!(frames.len(), 2);
    let error: Value = serde_json::from_str(frames[0]).unwrap();
    assert_eq!(error["error"]["code"], "invalid_request");
    assert!(error.get("usage").is_none());
    assert!(!streamed.body.contains("fixture-specific"));
    assert_eq!(frames[1], "[DONE]");

    assert_eq!(running.get("/ready").await.status, 200);
    assert_eq!(
        running
            .post("/v1/completions", &prompt(false, 1))
            .await
            .status,
        200
    );
    let metrics = running.get("/metrics").await.body;
    for (name, expected) in [
        ("ribn_requests_total", 3),
        ("ribn_requests_rejected_total", 2),
        ("ribn_requests_failed_total", 0),
        ("ribn_requests_completed_total", 1),
        ("ribn_requests_active", 0),
    ] {
        assert_eq!(counter(&metrics, name), expected, "{metrics}");
    }
    assert!(running.stop().await.1.is_ok());
}

#[tokio::test]
async fn malformed_unsupported_and_oversized_bodies_do_not_poison_peers() {
    let config = ServerConfig {
        max_body_bytes: 512,
        ..ServerConfig::default()
    };
    let running = Running::start(config, Arc::new(Plan::default()), 2).await;
    for body in [
        "{",
        r#"{"model":"ribn","prompt":"a","tools":[]}"#,
        r#"{"model":"ribn","prompt":"a","temperature":1}"#,
        r#"{"model":"other","prompt":"a"}"#,
        r#"{"model":"ribn","messages":[],"prompt":"a"}"#,
        r#"{"model":"ribn","prompt":"a","max_tokens":0}"#,
        r#"{"model":"ribn","prompt":"a","repetition_penalty":1.1}"#,
        r#"{"model":"ribn","prompt":"a","logprobs":0}"#,
        r#"{"model":"ribn","prompt":"a","stop":""}"#,
        r#"{"model":"ribn","prompt":"a","stop":["a","b","c","d","e"]}"#,
        r#"{"model":"ribn","prompt":"a","stop":1}"#,
        r#"{"model":"ribn","prompt":"a","stop":"xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx"}"#,
        r#"{"model":"ribn","prompt":"a","stream":false,"stream_options":{"include_usage":true}}"#,
    ] {
        assert_eq!(
            running.post("/v1/completions", body).await.status,
            400,
            "{body}"
        );
    }
    assert_eq!(
        running
            .post("/v1/completions", &"a".repeat(513))
            .await
            .status,
        413
    );
    let chunked = format!(
        "POST /v1/completions HTTP/1.1\r\nHost: local\r\nContent-Type: application/json\r\nTransfer-Encoding: chunked\r\n\r\n201\r\n{}\r\n0\r\n\r\n",
        "a".repeat(513)
    );
    assert_eq!(exchange(running.address, &chunked).await.status, 413);
    let body =
        json!({"model":"ribn","messages":[{"role":"user","content":[{"type":"image_url"}]}]})
            .to_string();
    assert_eq!(
        running.post("/v1/chat/completions", &body).await.status,
        400
    );
    for body in [
        r#"{"model":"ribn","prompt":"a","max_tokens":1,"repetition_penalty":1,"logprobs":null,"ignore_eos":false}"#,
        r#"{"model":"ribn","prompt":"a","max_tokens":1,"stop":"x","seed":7,"ignore_eos":true}"#,
        r#"{"model":"ribn","prompt":"a","max_tokens":1,"stop":["x","y"]}"#,
    ] {
        assert_eq!(
            running.post("/v1/completions", body).await.status,
            200,
            "{body}"
        );
    }
    assert!(running.stop().await.1.is_ok());
}

#[tokio::test]
async fn token_id_prompts_match_text_and_invalid_ids_do_not_reach_admission() {
    let plan = Arc::new(Plan::default());
    let running = Running::start(ServerConfig::default(), Arc::clone(&plan), 2).await;
    for stream in [false, true] {
        for prompt in [
            json!([]),
            json!([257]),
            json!([u32::MAX]),
            json!([-1]),
            json!([97.0]),
            json!(["a"]),
            json!([[97]]),
        ] {
            let body = json!({"model":"ribn", "prompt":prompt, "stream":stream, "max_tokens":2});
            let reply = running.post("/v1/completions", &body.to_string()).await;
            assert_eq!(reply.status, 400, "{body}: {}", reply.body);
            let value: Value = serde_json::from_str(&reply.body).unwrap();
            assert_eq!(value["error"]["code"], "invalid_request");
        }
    }
    let chat =
        json!({"model":"ribn", "prompt":[98,97], "messages":[{"role":"user","content":"ba"}]});
    assert_eq!(
        running
            .post("/v1/chat/completions", &chat.to_string())
            .await
            .status,
        400
    );
    assert_eq!(plan.admitted.load(Ordering::SeqCst), 0);

    let body = json!({"model":"ribn", "prompt":"ba", "max_tokens":2});
    let control = running.post("/v1/completions", &body.to_string()).await;
    assert_eq!(control.status, 200);
    let control: Value = serde_json::from_str(&control.body).unwrap();
    assert_eq!(control["usage"]["prompt_tokens"], 2);
    let body = json!({"model":"ribn", "prompt":[98,97], "max_tokens":2});
    let reply = running.post("/v1/completions", &body.to_string()).await;
    assert_eq!(reply.status, 200, "{}", reply.body);
    let value: Value = serde_json::from_str(&reply.body).unwrap();
    assert_eq!(value["choices"], control["choices"]);
    assert_eq!(value["usage"], control["usage"]);

    let body = json!({"model":"ribn", "prompt":[98,97], "max_tokens":2, "stream":true,
        "stream_options":{"include_usage":true}});
    let reply = running.post("/v1/completions", &body.to_string()).await;
    assert_eq!(reply.status, 200, "{}", reply.body);
    assert!(reply.body.contains("data: [DONE]"));
    let events: Vec<Value> = reply
        .body
        .lines()
        .filter_map(|line| line.strip_prefix("data: "))
        .filter(|line| *line != "[DONE]")
        .map(|line| serde_json::from_str(line).unwrap())
        .collect();
    assert_eq!(events.last().unwrap()["usage"], control["usage"]);
    let text: String = events
        .iter()
        .filter_map(|event| event["choices"][0]["text"].as_str())
        .collect();
    assert_eq!(Some(text.as_str()), control["choices"][0]["text"].as_str());
    assert!(
        events
            .iter()
            .any(|event| event["choices"][0]["finish_reason"] == "length")
    );
    assert_eq!(plan.admitted.load(Ordering::SeqCst), 3);
    let metrics = running.get("/metrics").await.body;
    for (name, expected) in [
        ("ribn_requests_total", 18),
        ("ribn_requests_rejected_total", 15),
        ("ribn_requests_completed_total", 3),
        ("ribn_requests_failed_total", 0),
        ("ribn_requests_active", 0),
    ] {
        assert_eq!(counter(&metrics, name), expected, "{metrics}");
    }
    assert!(running.stop().await.1.is_ok());
}

#[tokio::test]
async fn tokenize_returns_exact_prompt_ids_without_execution() {
    let plan = Arc::new(Plan::default());
    let running = Running::start(ServerConfig::default(), Arc::clone(&plan), 1).await;
    let reply = running
        .post("/tokenize", r#"{"content":"ba", "model":"ribn"}"#)
        .await;
    assert_eq!(reply.status, 200);
    let value: Value = serde_json::from_str(&reply.body).unwrap();
    assert_eq!(value, json!({"tokens":[98,97]}));
    for body in [
        r#"{"content":"ba","model":"other"}"#,
        r#"{"content":[1]}"#,
        r#"{"content":"ba","add_special":true}"#,
    ] {
        assert_eq!(running.post("/tokenize", body).await.status, 400, "{body}");
    }
    assert_eq!(plan.admitted.load(Ordering::SeqCst), 0);
    assert_eq!(plan.submitted.load(Ordering::SeqCst), 0);
    let metrics = running.get("/metrics").await.body;
    assert_eq!(counter(&metrics, "ribn_requests_total"), 0);
    let body = json!({"model":"ribn", "prompt":value["tokens"], "max_tokens":1}).to_string();
    let reply = running.post("/v1/completions", &body).await;
    assert_eq!(reply.status, 200);
    let value: Value = serde_json::from_str(&reply.body).unwrap();
    assert_eq!(value["usage"]["prompt_tokens"], 2);
    assert_eq!(plan.admitted.load(Ordering::SeqCst), 1);
    assert!(running.stop().await.1.is_ok());
}

#[tokio::test]
async fn tokenize_response_cap_and_generation_slot_are_shared() {
    let plan = Arc::new(Plan::default());
    let running = Running::start(
        ServerConfig {
            max_response_bytes: 1024,
            max_requests: 1,
            ..ServerConfig::default()
        },
        Arc::clone(&plan),
        2,
    )
    .await;
    let body = json!({"content":"a".repeat(1024)}).to_string();
    assert_eq!(running.post("/tokenize", &body).await.status, 413);
    plan.hold.store(true, Ordering::SeqCst);
    let mut active = running.stream("/v1/completions", &prompt(true, 50)).await;
    first_delta(&mut active).await;
    assert_eq!(
        running.post("/tokenize", r#"{"content":"a"}"#).await.status,
        503
    );
    drop(active);
    plan.hold.store(false, Ordering::SeqCst);
    wait_until(|| async { plan.live.load(Ordering::SeqCst) == 0 }).await;
    assert_eq!(
        running.post("/tokenize", r#"{"content":"a"}"#).await.status,
        200
    );
    assert!(running.stop().await.1.is_ok());
}

#[tokio::test]
async fn overlong_token_array_rejects_before_admission() {
    let plan = Arc::new(Plan::default());
    let running = Running::start(
        ServerConfig {
            max_body_bytes: 512 * 1024,
            ..ServerConfig::default()
        },
        Arc::clone(&plan),
        1,
    )
    .await;
    let body = json!({"model":"ribn", "prompt": vec![0;65_537], "max_tokens":1}).to_string();
    let reply = running.post("/v1/completions", &body).await;
    assert_eq!(reply.status, 400, "{}", reply.body);
    assert_eq!(plan.admitted.load(Ordering::SeqCst), 0);
    assert_eq!(
        running
            .post("/v1/completions", &prompt(false, 1))
            .await
            .status,
        200
    );
    assert!(running.stop().await.1.is_ok());
}

#[tokio::test]
async fn disconnect_cancels_with_saturated_transport_and_runtime_admission() {
    for (stream, tail) in [(true, ""), (false, ""), (true, "x"), (false, "x")] {
        let plan = Arc::new(Plan::default());
        plan.hold.store(true, Ordering::SeqCst);
        let running = Running::start(
            ServerConfig {
                max_requests: 1,
                ..ServerConfig::default()
            },
            plan.clone(),
            1,
        )
        .await;
        let mut socket = running
            .stream_with_tail("/v1/completions", &prompt(stream, 50), tail)
            .await;
        if stream {
            first_delta(&mut socket).await;
        }
        wait_until(|| async { plan.produced.load(Ordering::SeqCst) > 0 }).await;
        assert_eq!(
            running
                .post("/v1/completions", &prompt(false, 1))
                .await
                .status,
            503
        );
        assert_eq!(running.get("/ready").await.status, 200);
        drop(socket);
        // The transport must abandon interest before pending device work settles.
        wait_until(|| async {
            running
                .get("/metrics")
                .await
                .body
                .contains("ribn_requests_abandoned_total 1\n")
        })
        .await;
        assert_eq!(plan.live.load(Ordering::SeqCst), 1);
        plan.hold.store(false, Ordering::SeqCst);
        wait_until(|| async { plan.live.load(Ordering::SeqCst) == 0 }).await;
        assert!(
            plan.produced.load(Ordering::SeqCst) <= 2,
            "disconnect must not finish 50 tokens"
        );
        assert_eq!(
            running
                .post("/v1/completions", &prompt(false, 1))
                .await
                .status,
            200
        );
        assert!(running.stop().await.1.is_ok());
    }
}

#[tokio::test]
async fn stalled_client_preserves_healthy_progress_and_deadline_reclaims_interest() {
    let plan = Arc::new(Plan::default());
    let config = ServerConfig {
        connection_deadline: Duration::from_secs(2),
        ..ServerConfig::default()
    };
    let running = Running::start(config, plan.clone(), 2).await;
    let slow = running
        .stream(
            "/v1/completions",
            &json!({"model":"ribn","prompt":"b","stream":true,"max_tokens":4096}).to_string(),
        )
        .await;
    // Each token decodes to 4 KiB. Leave a response much larger than socket
    // buffers unread; the real body stream must eventually stop pulling events.
    wait_until(|| async { plan.produced.load(Ordering::SeqCst) >= 100 }).await;
    assert_eq!(
        running
            .post("/v1/completions", &prompt(false, 2))
            .await
            .status,
        200
    );
    wait_until(|| async {
        running
            .get("/metrics")
            .await
            .body
            .contains("ribn_connection_deadlines_total 1\n")
    })
    .await;
    wait_until(|| async { plan.live.load(Ordering::SeqCst) == 0 }).await;
    assert!(
        plan.produced.load(Ordering::SeqCst) < 4096,
        "stalled response should not collect all output"
    );
    drop(slow);
    assert!(running.stop().await.1.is_ok());
}

#[tokio::test]
async fn connection_limit_and_body_deadline_have_no_waiter_queue() {
    let config = ServerConfig {
        max_connections: 1,
        connection_deadline: Duration::from_millis(200),
        ..ServerConfig::default()
    };
    let running = Running::start(config, Arc::new(Plan::default()), 1).await;
    let mut slow = tokio::net::TcpStream::connect(running.address)
        .await
        .unwrap();
    slow.write_all(b"POST /v1/completions HTTP/1.1\r\nHost: local\r\nContent-Type: application/json\r\nContent-Length: 50\r\n\r\n{").await.unwrap();
    tokio::time::sleep(Duration::from_millis(20)).await;
    let mut rejected = tokio::net::TcpStream::connect(running.address)
        .await
        .unwrap();
    let mut bytes = Vec::new();
    assert_eq!(rejected.read_to_end(&mut bytes).await.unwrap(), 0);
    assert_eq!(slow.read_to_end(&mut bytes).await.unwrap(), 0);
    assert_eq!(running.get("/ready").await.status, 200);
    assert!(running.stop().await.1.is_ok());
}

#[tokio::test]
async fn owner_fault_emits_error_not_success_and_shutdown_keeps_retry_owner() {
    let plan = Arc::new(Plan::default());
    plan.hold.store(true, Ordering::SeqCst);
    let running = Running::start(ServerConfig::default(), plan.clone(), 1).await;
    let mut socket = running.stream("/v1/completions", &prompt(true, 50)).await;
    first_delta(&mut socket).await;
    plan.fail.store(true, Ordering::SeqCst);
    let mut rest = String::new();
    socket.read_to_string(&mut rest).await.unwrap();
    assert_eq!(rest.matches("\"error\"").count(), 1);
    assert_eq!(rest.matches("[DONE]").count(), 1);
    assert!(!rest.contains("\"usage\""));
    let ready = running.get("/ready").await;
    assert_eq!(ready.status, 503);
    assert!(ready.body.contains("faulted"));
    assert_eq!(
        running
            .post("/v1/completions", &prompt(false, 1))
            .await
            .status,
        503
    );
    plan.fail_sync.store(true, Ordering::SeqCst);
    let (mut server, result) = running.stop().await;
    assert!(matches!(result, Err(ServerError::Shutdown(_))));
    assert_eq!(server.readiness(), Readiness::Faulted);
    plan.fail_sync.store(false, Ordering::SeqCst);
    server.shutdown_async().await.unwrap();
    assert_eq!(server.readiness(), Readiness::Closing);
}

#[tokio::test]
async fn response_limit_is_request_local() {
    let running = Running::start(
        ServerConfig {
            max_response_bytes: 1024,
            ..ServerConfig::default()
        },
        Arc::new(Plan::default()),
        2,
    )
    .await;
    let reply = running
        .post(
            "/v1/completions",
            &json!({"model":"ribn","prompt":"b","max_tokens":1}).to_string(),
        )
        .await;
    assert_eq!(reply.status, 413);
    let reply = running
        .post(
            "/v1/completions",
            &json!({"model":"ribn","prompt":"b","max_tokens":1,"stream":true}).to_string(),
        )
        .await;
    assert_eq!(reply.status, 200);
    assert!(reply.body.contains("\"error\""));
    assert!(reply.body.contains("[DONE]"));
    assert_eq!(running.get("/ready").await.status, 200);
    assert_eq!(
        running
            .post("/v1/completions", &prompt(false, 1))
            .await
            .status,
        200
    );
    assert!(running.stop().await.1.is_ok());
}

#[tokio::test]
async fn terminal_usage_overflow_never_publishes_success() {
    let name = "\u{1}".repeat(144);
    let running = Running::start(
        ServerConfig {
            model_name: name.clone(),
            max_response_bytes: 1024,
            ..ServerConfig::default()
        },
        Arc::new(Plan::default()),
        1,
    )
    .await;
    let reply = running
        .post(
            "/v1/completions",
            &json!({"model":name,"prompt":"a","max_tokens":1,
        "stream":true,"stream_options":{"include_usage":true}})
            .to_string(),
        )
        .await;
    assert_eq!(reply.status, 200);
    assert!(reply.body.contains("\"error\""));
    assert!(!reply.body.contains("\"finish_reason\":\"length\""));
    assert!(!reply.body.contains("\"usage\""));
    let metrics = running.get("/metrics").await.body;
    assert!(metrics.contains("ribn_requests_completed_total 0\n"));
    assert!(metrics.contains("ribn_requests_failed_total 1\n"));
    assert!(metrics.contains("ribn_completion_tokens_total 0\n"));
    assert!(running.stop().await.1.is_ok());
}

#[tokio::test]
async fn facade_byte_and_message_limits_reject_locally_with_capacity_recovery() {
    let running = Running::start(
        ServerConfig {
            max_body_bytes: 512 * 1024,
            max_output_tokens: 8192,
            ..ServerConfig::default()
        },
        Arc::new(Plan::default()),
        2,
    )
    .await;
    // First exceeds the text payload limit; second fits that payload but encoded
    // tokens plus artifact/runtime stop copies exceed the driver's envelope.
    for length in [256 * 1024 + 1, 65_536] {
        let body = json!({"model":"ribn", "prompt":"a".repeat(length), "max_tokens":1}).to_string();
        assert_eq!(running.post("/v1/completions", &body).await.status, 413);
    }
    // The transport permits this output budget, but prompt plus generation
    // cannot fit the model context. This is permanent request rejection, not 503.
    assert_eq!(
        running
            .post("/v1/completions", &prompt(false, 8192))
            .await
            .status,
        400
    );
    for (count, status) in [(128, 200), (129, 400)] {
        let messages = vec![json!({"role":"user", "content":"a"}); count];
        let body = json!({"model":"ribn", "messages":messages,"max_tokens":1}).to_string();
        assert_eq!(
            running.post("/v1/chat/completions", &body).await.status,
            status
        );
    }
    assert_eq!(
        running
            .post("/v1/completions", &prompt(false, 1))
            .await
            .status,
        200
    );
    assert!(running.stop().await.1.is_ok());
}

#[tokio::test]
async fn invalid_transport_configuration_is_rejected_without_panicking() {
    for config in [
        ServerConfig {
            bind: "0.0.0.0:0".parse().unwrap(),
            ..ServerConfig::default()
        },
        ServerConfig {
            max_requests: tokio::sync::Semaphore::MAX_PERMITS + 1,
            max_body_bytes: 1,
            max_connections: 1,
            max_response_bytes: 1024,
            ..ServerConfig::default()
        },
        ServerConfig {
            max_response_bytes: usize::MAX,
            ..ServerConfig::default()
        },
    ] {
        assert!(Server::bind(config).await.is_err());
    }
}

#[tokio::test]
async fn cancelled_run_and_cleanup_retain_pending_load_for_retry() {
    let mut server = Server::bind(ServerConfig {
        bind: "127.0.0.1:0".parse().unwrap(),
        ..ServerConfig::default()
    })
    .await
    .unwrap();
    let (loaded, load) = oneshot::channel();
    assert!(
        tokio::time::timeout(
            Duration::from_millis(20),
            server.run(async { load.await.unwrap() }, std::future::pending())
        )
        .await
        .is_err()
    );
    assert!(
        tokio::time::timeout(Duration::from_millis(20), server.shutdown_async())
            .await
            .is_err()
    );
    assert_eq!(server.readiness(), Readiness::Closing);
    loaded
        .send(Ok(owner(Arc::new(Plan::default()), 1)))
        .ok()
        .unwrap();
    server.shutdown_async().await.unwrap();
    assert_eq!(server.readiness(), Readiness::Closing);
}

#[tokio::test]
async fn loading_failed_load_and_shutdown_during_load_are_observable() {
    for fail in [false, true] {
        let mut server = Server::bind(ServerConfig {
            bind: "127.0.0.1:0".parse().unwrap(),
            ..ServerConfig::default()
        })
        .await
        .unwrap();
        let address = server.local_addr();
        let (loaded, load) = oneshot::channel();
        let (stop, shutdown) = oneshot::channel();
        let task = tokio::spawn(async move {
            let result = server
                .run(async { load.await.unwrap() }, async {
                    let _ = shutdown.await;
                })
                .await;
            (server, result)
        });
        let ready = exchange(address, "GET /ready HTTP/1.1\r\nHost: local\r\n\r\n").await;
        assert_eq!(ready.status, 503);
        assert!(ready.body.contains("loading"));
        assert_eq!(
            exchange(address, "GET /health HTTP/1.1\r\nHost: local\r\n\r\n")
                .await
                .status,
            200
        );
        if fail {
            loaded
                .send(Err(TextError::InvalidInput("fixture load failure")))
                .ok()
                .unwrap();
            let (mut server, result) = tokio::time::timeout(Duration::from_secs(2), task)
                .await
                .expect("startup failure must exit without a shutdown signal")
                .unwrap();
            assert!(matches!(
                result,
                Err(ServerError::Load(TextError::InvalidInput(
                    "fixture load failure"
                )))
            ));
            assert_eq!(server.readiness(), Readiness::Closing);
            assert!(tokio::net::TcpStream::connect(address).await.is_err());
            server.shutdown_async().await.unwrap();
        } else {
            stop.send(()).unwrap();
            tokio::time::sleep(Duration::from_millis(20)).await;
            assert!(
                !task.is_finished(),
                "cleanup must wait for pending load ownership"
            );
            loaded
                .send(Ok(owner(Arc::new(Plan::default()), 1)))
                .ok()
                .unwrap();
            let (server, result) = task.await.unwrap();
            assert!(result.is_ok());
            assert_eq!(server.readiness(), Readiness::Closing);
        }
    }
}

#[tokio::test]
async fn stop_sequences_trim_text_and_report_stop_for_both_responses() {
    let running = Running::start(ServerConfig::default(), Arc::new(Plan::default()), 2).await;
    // The fixture emits one `x` per token, so a two-character stop matches both
    // of them and leaves no visible text.
    let body = json!({"model": "ribn", "prompt": "a", "max_tokens": 5, "stop": "xx"});
    let reply = running.post("/v1/completions", &body.to_string()).await;
    assert_eq!(reply.status, 200);
    let value: Value = serde_json::from_str(&reply.body).unwrap();
    assert_eq!(value["choices"][0]["text"], "");
    assert_eq!(value["choices"][0]["finish_reason"], "stop");

    let body = json!({"model": "ribn", "prompt": "a", "max_tokens": 5,
        "stream": true, "stop": ["xx"]});
    let reply = running.post("/v1/completions", &body.to_string()).await;
    assert_eq!(reply.status, 200);
    let mut text = String::new();
    let mut finishes = Vec::new();
    for chunk in reply
        .body
        .split("\n\n")
        .filter_map(|s| s.strip_prefix("data: "))
    {
        if chunk == "[DONE]" {
            continue;
        }
        let value: Value = serde_json::from_str(chunk).unwrap();
        let choice = &value["choices"][0];
        if let Some(delta) = choice["text"].as_str() {
            text.push_str(delta);
        }
        if let Some(reason) = choice["finish_reason"].as_str() {
            finishes.push(reason.to_owned());
        }
    }
    assert_eq!(text, "");
    assert_eq!(finishes, ["stop"]);
    assert!(running.stop().await.1.is_ok());
}

#[tokio::test]
async fn sampling_capable_executor_accepts_valid_params_and_rejects_invalid() {
    let plan = Arc::new(Plan {
        supports_sampling: true,
        ..Plan::default()
    });
    let running = Running::start(ServerConfig::default(), plan, 2).await;
    for body in [
        r#"{"model":"ribn","prompt":"a","max_tokens":2,"temperature":0.7,"top_p":0.9,"top_k":40,"seed":42}"#,
        r#"{"model":"ribn","prompt":"a","max_tokens":2,"temperature":0.0}"#,
        r#"{"model":"ribn","prompt":"a","max_tokens":2,"temperature":1.2,"top_p":1.0,"stream":true}"#,
    ] {
        assert_eq!(
            running.post("/v1/completions", body).await.status,
            200,
            "{body}"
        );
    }
    let chat = json!({
        "model": "ribn",
        "messages": [{"role": "user", "content": "a"}],
        "max_tokens": 2,
        "temperature": 0.6,
        "top_p": 0.95,
        "top_k": 32,
        "seed": 7,
        "stream": true
    })
    .to_string();
    assert_eq!(
        running.post("/v1/chat/completions", &chat).await.status,
        200
    );
    for bad in [
        r#"{"model":"ribn","prompt":"a","max_tokens":1,"temperature":-0.1}"#,
        r#"{"model":"ribn","prompt":"a","max_tokens":1,"top_p":0.0}"#,
        r#"{"model":"ribn","prompt":"a","max_tokens":1,"top_p":1.5}"#,
        r#"{"model":"ribn","prompt":"a","max_tokens":1,"top_p":-0.2}"#,
    ] {
        assert_eq!(
            running.post("/v1/completions", bad).await.status,
            400,
            "{bad}"
        );
    }
    assert!(running.stop().await.1.is_ok());
}

#[tokio::test]
#[expect(
    clippy::too_many_lines,
    reason = "end-to-end TCP test covering /v1/models lifecycle, chat compatibility fields, and /metrics latency counters"
)]
async fn openai_models_endpoint_chat_compat_and_latency_metrics() {
    // 1. Verify /v1/models returns 503 while loading
    let mut server = Server::bind(ServerConfig {
        bind: "127.0.0.1:0".parse().unwrap(),
        model_name: "demo-model".to_owned(),
        ..ServerConfig::default()
    })
    .await
    .unwrap();
    let addr = server.local_addr();
    let (load_tx, load_rx) = oneshot::channel();
    let (stop_tx, stop_rx) = oneshot::channel();
    let task = tokio::spawn(async move {
        let res = server
            .run(async move { load_rx.await.unwrap() }, async move {
                let _ = stop_rx.await;
            })
            .await;
        (server, res)
    });

    let loading_reply = exchange(
        addr,
        "GET /v1/models HTTP/1.1\r\nHost: local\r\nConnection: close\r\n\r\n",
    )
    .await;
    assert_eq!(loading_reply.status, 503);

    load_tx
        .send(Ok(owner(Arc::new(Plan::default()), 2)))
        .ok()
        .unwrap();
    wait_until(|| async {
        exchange(
            addr,
            "GET /ready HTTP/1.1\r\nHost: local\r\nConnection: close\r\n\r\n",
        )
        .await
        .status
            == 200
    })
    .await;

    // 2. GET /v1/models and GET /v1/models/{id}
    let list_reply = exchange(
        addr,
        "GET /v1/models HTTP/1.1\r\nHost: local\r\nConnection: close\r\n\r\n",
    )
    .await;
    assert_eq!(list_reply.status, 200);
    let list: Value = serde_json::from_str(&list_reply.body).unwrap();
    assert_eq!(list["object"], "list");
    assert_eq!(list["data"][0]["id"], "demo-model");
    assert_eq!(list["data"][0]["object"], "model");
    assert_eq!(list["data"][0]["owned_by"], "ribn");

    let one_reply = exchange(
        addr,
        "GET /v1/models/demo-model HTTP/1.1\r\nHost: local\r\nConnection: close\r\n\r\n",
    )
    .await;
    assert_eq!(one_reply.status, 200);
    let one: Value = serde_json::from_str(&one_reply.body).unwrap();
    assert_eq!(one["id"], "demo-model");

    let missing_reply = exchange(
        addr,
        "GET /v1/models/other HTTP/1.1\r\nHost: local\r\nConnection: close\r\n\r\n",
    )
    .await;
    assert_eq!(missing_reply.status, 404);

    let query_reply = exchange(
        addr,
        "GET /v1/models?x=1 HTTP/1.1\r\nHost: local\r\nConnection: close\r\n\r\n",
    )
    .await;
    assert_eq!(query_reply.status, 400);

    // 3. max_completion_tokens, zero presence/frequency penalties, and text-part arrays
    let post = |path: &str, body: &str| {
        let req = format!(
            "POST {path} HTTP/1.1\r\nHost: local\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
            body.len()
        );
        async move { exchange(addr, &req).await }
    };

    let chat_ok = json!({
        "model": "demo-model",
        "messages": [
            {"role": "user", "content": [{"type": "text", "text": "a"}, {"type": "text", "text": ""}]}
        ],
        "max_completion_tokens": 2,
        "presence_penalty": 0.0,
        "frequency_penalty": 0.0,
    })
    .to_string();
    let ok_reply = post("/v1/chat/completions", &chat_ok).await;
    assert_eq!(ok_reply.status, 200, "{}", ok_reply.body);
    let ok_json: Value = serde_json::from_str(&ok_reply.body).unwrap();
    assert_eq!(ok_json["choices"][0]["message"]["content"], "xx");

    for (path, bad) in [
        (
            "/v1/completions",
            r#"{"model":"demo-model","prompt":"a","max_completion_tokens":2}"#,
        ),
        (
            "/v1/chat/completions",
            r#"{"model":"demo-model","messages":[{"role":"user","content":"a"}],"max_tokens":2,"max_completion_tokens":2}"#,
        ),
        (
            "/v1/completions",
            r#"{"model":"demo-model","prompt":"a","presence_penalty":0.5}"#,
        ),
        (
            "/v1/completions",
            r#"{"model":"demo-model","prompt":"a","frequency_penalty":-0.1}"#,
        ),
        (
            "/v1/chat/completions",
            r#"{"model":"demo-model","messages":[{"role":"user","content":[]}]}"#,
        ),
        (
            "/v1/chat/completions",
            r#"{"model":"demo-model","messages":[{"role":"user","content":[{"type":"image_url","text":"x"}]}]}"#,
        ),
    ] {
        assert_eq!(post(path, bad).await.status, 400, "{path} {bad}");
    }

    // 4. Latency telemetry in /metrics
    let metrics = exchange(
        addr,
        "GET /metrics HTTP/1.1\r\nHost: local\r\nConnection: close\r\n\r\n",
    )
    .await;
    assert_eq!(metrics.status, 200);
    assert!(
        metrics.body.contains("ribn_ttft_seconds_count 1\n"),
        "{}",
        metrics.body
    );
    assert!(
        metrics.body.contains("ribn_ttft_seconds_sum "),
        "{}",
        metrics.body
    );
    assert!(
        metrics
            .body
            .contains("ribn_request_duration_seconds_count 1\n"),
        "{}",
        metrics.body
    );
    assert!(
        metrics.body.contains("ribn_request_duration_seconds_sum "),
        "{}",
        metrics.body
    );

    let _ = stop_tx.send(());
    let (_, res) = task.await.unwrap();
    assert!(res.is_ok(), "{res:?}");
}

#[tokio::test]
async fn metrics_exports_live_prefix_cache_and_kv_pool_stats_when_supported() {
    let plan = Arc::new(Plan {
        prefix_cache_stats: Some(ribn::PrefixCacheStats {
            num_blocks: 2048,
            free_blocks: 1900,
            cached_blocks: 136,
            pinned_blocks: 12,
            prefix_hit_tokens: 4096,
            prefix_miss_tokens: 512,
            evictions: 3,
        }),
        ..Plan::default()
    });
    let running = Running::start(ServerConfig::default(), plan, 2).await;
    let body = running.get("/metrics").await.body;
    for expected in [
        "ribn_kv_blocks_total 2048\n",
        "ribn_kv_blocks_free 1900\n",
        "ribn_kv_blocks_cached 136\n",
        "ribn_kv_blocks_pinned 12\n",
        "ribn_prefix_cache_hit_tokens_total 4096\n",
        "ribn_prefix_cache_miss_tokens_total 512\n",
        "ribn_prefix_cache_evictions_total 3\n",
    ] {
        assert!(body.contains(expected), "missing {expected:?} in:\n{body}");
    }
    assert!(running.stop().await.1.is_ok());

    // Without prefix-cache support, KV metrics are omitted cleanly.
    let unpaged = Running::start(ServerConfig::default(), Arc::new(Plan::default()), 2).await;
    let unpaged_body = unpaged.get("/metrics").await.body;
    assert!(!unpaged_body.contains("ribn_kv_blocks_total"));
    assert!(!unpaged_body.contains("ribn_model_work_"));
    assert!(unpaged.stop().await.1.is_ok());
}

#[tokio::test]
async fn metrics_export_settled_work_before_delivery_and_not_for_a_failed_offer() {
    let plan = Arc::new(Plan {
        hold: std::sync::atomic::AtomicBool::new(true),
        track_model_work: true,
        ..Plan::default()
    });
    let running = Running::start(ServerConfig::default(), plan.clone(), 1).await;
    let mut client = tokio::net::TcpStream::connect(running.address)
        .await
        .unwrap();
    client
        .write_all(post("/v1/completions", &prompt(true, 3)).as_bytes())
        .await
        .unwrap();
    // First-token prefill settles and the next decode is now in flight.
    wait_until(|| async { plan.submitted.load(Ordering::SeqCst) == 2 }).await;
    let before = running.get("/metrics").await.body;
    for (name, value) in [
        ("submissions", 1),
        ("forwards", 1),
        ("prefill_tokens", 1),
        ("decode_tokens", 0),
        ("shared_prefill_tokens", 0),
        ("shared_decode_tokens", 0),
    ] {
        assert_eq!(
            counter(&before, &format!("ribn_model_work_{name}_total")),
            value
        );
    }
    plan.fail.store(true, Ordering::SeqCst);
    wait_until(|| async { running.get("/ready").await.status == 503 }).await;
    let after = running.get("/metrics").await.body;
    for line in before
        .lines()
        .filter(|line| line.starts_with("ribn_model_work_"))
    {
        assert!(
            after.lines().any(|actual| actual == line),
            "changed receipt: {line}"
        );
    }
    assert!(running.stop().await.1.is_ok());
}

#[tokio::test]
async fn model_retrieval_strips_exactly_one_route_prefix() {
    let running = Running::start(ServerConfig::default(), Arc::new(Plan::default()), 1).await;
    assert_eq!(running.get("/v1/models/ribn").await.status, 200);
    assert_eq!(running.get("/v1/models//v1/models/ribn").await.status, 404);
    assert!(running.stop().await.1.is_ok());
}

#[tokio::test]
async fn successful_server_shutdown_releases_the_processor_while_server_is_retained() {
    let running = Running::start(ServerConfig::default(), Arc::new(Plan::default()), 1).await;
    let processor = running.processor.clone();
    assert!(processor.upgrade().is_some());
    let (mut server, shutdown) = running.stop().await;
    shutdown.unwrap();
    server.shutdown_async().await.unwrap();
    assert!(processor.upgrade().is_none());
    assert_eq!(server.readiness(), Readiness::Closing);
}

#[tokio::test]
async fn failed_generations_and_pre_start_rejections_each_settle_once() {
    let plan = Arc::new(Plan::default());
    let running = Running::start(ServerConfig::default(), plan.clone(), 1).await;
    assert_eq!(running.post("/v1/completions", "{").await.status, 400);
    assert_eq!(
        running
            .post("/v1/completions", &prompt(false, 1))
            .await
            .status,
        200
    );
    // Valid JSON can exceed a text-preparation limit before a stream exists.
    let long_prompt = json!({"model":"ribn", "prompt":"a".repeat(90_000), "max_tokens":1});
    assert_eq!(
        running
            .post("/v1/completions", &long_prompt.to_string())
            .await
            .status,
        413
    );
    // Polling an admitted request can fail after the stream has been created.
    plan.fail.store(true, Ordering::SeqCst);
    assert_eq!(
        running
            .post("/v1/completions", &prompt(false, 1))
            .await
            .status,
        503
    );

    let metrics = running.get("/metrics").await.body;
    for expected in [
        "ribn_requests_total 4\n",
        "ribn_requests_rejected_total 2\n",
        "ribn_requests_completed_total 1\n",
        "ribn_requests_failed_total 1\n",
        "ribn_requests_abandoned_total 0\n",
        "ribn_requests_active 0\n",
    ] {
        assert!(
            metrics.contains(expected),
            "missing {expected:?} in:\n{metrics}"
        );
    }
    assert!(running.stop().await.1.is_ok());
}
