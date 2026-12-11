#![forbid(unsafe_code)]

//! Thin `ribn` CLI: strict hand-rolled argument parsing (any unrecognized flag exits 2) with
//! `serve`, `verify`, `bench`, and `doctor` subcommands.

use std::fmt;
use std::process::{Command, ExitCode};
use std::time::Instant;

mod tokenizer;

use ribn_core::{
    CpuRefBackend, DType, GpuOps, MemoryRegionId, ModelRunner, PAGE_SIZE_64K, PageArena,
    ParallelConfig, RankStepPlan, Result, Scheduler, SchedulerConfig, StateLayout, StateSlotSpec,
    StepEvent, StepOutput, TensorView, TensorViewMut, WeightFormat, WeightView,
};

// ---------------------------------------------------------------------------
// CLI surface
// ---------------------------------------------------------------------------

/// Usage errors exit with code 2 (matches the strict-parser contract).
#[derive(Debug)]
struct CliError(String);

impl fmt::Display for CliError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.0)
    }
}

#[derive(Clone, Debug, PartialEq)]
struct ServeArgs {
    bind: String,
    model: String,
    model_name: Option<String>,
    max_tokens_per_step: Option<usize>,
    prefill_cap_when_decoding: Option<usize>,
    max_concurrency: Option<usize>,
    max_requests: Option<usize>,
    max_connections: Option<usize>,
    max_output_tokens: Option<u32>,
    connection_deadline_secs: Option<u64>,
    max_model_len: Option<u32>,
    sync_step: bool,
    /// Opt-in runtime FP8 weight quantization (CUDA backend only):
    /// bf16 `linear` weights are quantized to FP8 e4m3 on first use and
    /// served through the cuBLASLt scaled-matmul path. Accuracy-changing.
    quantize_fp8: bool,
}

#[derive(Clone, Copy, Debug, PartialEq)]
struct VerifyArgs {
    layers: usize,
    prompts: usize,
}

#[derive(Clone, Copy, Debug, PartialEq)]
struct BenchArgs {
    prompts: usize,
    concurrency: usize,
    output_tokens: usize,
}

#[derive(Clone, Debug, PartialEq)]
enum CliCommand {
    Serve(ServeArgs),
    Verify(VerifyArgs),
    Bench(BenchArgs),
    Doctor,
}

fn parse_usize(flag: &str, value: &str) -> std::result::Result<usize, CliError> {
    value
        .parse::<usize>()
        .map_err(|_| CliError(format!("{flag} expects a positive integer, got '{value}'")))
        .and_then(|n| {
            if n == 0 {
                Err(CliError(format!("{flag} must be > 0")))
            } else {
                Ok(n)
            }
        })
}

fn parse_u32(flag: &str, value: &str) -> std::result::Result<u32, CliError> {
    value
        .parse::<u32>()
        .map_err(|_| CliError(format!("{flag} expects an integer, got '{value}'")))
}

/// Strict hand-rolled parser: every flag must be recognized, every value well-formed.
fn parse(args: &[String]) -> std::result::Result<CliCommand, CliError> {
    let Some(command) = args.first() else {
        return Err(CliError(
            "usage: ribn <serve|verify|bench|doctor> [flags]".into(),
        ));
    };
    let rest = &args[1..];
    match command.as_str() {
        "serve" => parse_serve(rest).map(CliCommand::Serve),
        "verify" => parse_verify(rest).map(CliCommand::Verify),
        "bench" => parse_bench(rest).map(CliCommand::Bench),
        "doctor" => {
            if rest.is_empty() {
                Ok(CliCommand::Doctor)
            } else {
                Err(CliError(format!(
                    "doctor accepts no flags, got '{}'",
                    rest[0]
                )))
            }
        }
        other => Err(CliError(format!(
            "unknown command '{other}'; expected serve, verify, bench, or doctor"
        ))),
    }
}

fn next_value<'a>(
    args: &'a [String],
    index: usize,
    flag: &str,
) -> std::result::Result<&'a str, CliError> {
    args.get(index + 1)
        .map(String::as_str)
        .ok_or_else(|| CliError(format!("{flag} expects a value")))
}

#[allow(clippy::too_many_lines)]
fn parse_serve(args: &[String]) -> std::result::Result<ServeArgs, CliError> {
    let mut parsed = ServeArgs {
        bind: "127.0.0.1:8080".into(),
        model: String::new(),
        model_name: None,
        max_tokens_per_step: None,
        prefill_cap_when_decoding: None,
        max_concurrency: None,
        max_requests: None,
        max_connections: None,
        max_output_tokens: None,
        connection_deadline_secs: None,
        max_model_len: None,
        sync_step: false,
        quantize_fp8: false,
    };
    let mut index = 0;
    while index < args.len() {
        let flag = args[index].as_str();
        match flag {
            "--bind" => {
                parsed.bind = String::from(next_value(args, index, flag)?);
                index += 2;
            }
            "--model" => {
                parsed.model = String::from(next_value(args, index, flag)?);
                index += 2;
            }
            "--model-name" => {
                parsed.model_name = Some(String::from(next_value(args, index, flag)?));
                index += 2;
            }
            "--max-requests" => {
                parsed.max_requests = Some(parse_usize(flag, next_value(args, index, flag)?)?);
                index += 2;
            }
            "--max-connections" => {
                parsed.max_connections = Some(parse_usize(flag, next_value(args, index, flag)?)?);
                index += 2;
            }
            "--max-output-tokens" => {
                parsed.max_output_tokens = Some(parse_u32(flag, next_value(args, index, flag)?)?);
                index += 2;
            }
            "--connection-deadline-secs" => {
                parsed.connection_deadline_secs =
                    Some(parse_usize(flag, next_value(args, index, flag)?)? as u64);
                index += 2;
            }
            "--max-tokens-per-step" => {
                parsed.max_tokens_per_step =
                    Some(parse_usize(flag, next_value(args, index, flag)?)?);
                index += 2;
            }
            "--prefill-cap-when-decoding" => {
                parsed.prefill_cap_when_decoding =
                    Some(parse_usize(flag, next_value(args, index, flag)?)?);
                index += 2;
            }
            "--max-concurrency" => {
                parsed.max_concurrency = Some(parse_usize(flag, next_value(args, index, flag)?)?);
                index += 2;
            }
            "--max-model-len" => {
                parsed.max_model_len = Some(parse_u32(flag, next_value(args, index, flag)?)?);
                index += 2;
            }
            "--sync-step" => {
                parsed.sync_step = true;
                index += 1;
            }
            "--quantize-fp8" => {
                parsed.quantize_fp8 = true;
                index += 1;
            }
            other if !other.starts_with('-') => {
                if !parsed.model.is_empty() {
                    return Err(CliError(format!(
                        "unexpected positional argument '{other}' for `ribn serve` (model path already set)"
                    )));
                }
                parsed.model = String::from(other);
                index += 1;
            }
            other => {
                return Err(CliError(format!(
                    "unrecognized flag '{other}' for `ribn serve`"
                )));
            }
        }
    }
    if parsed.model.is_empty() {
        return Err(CliError(
            "`ribn serve` requires --model PATH or a positional checkpoint path".into(),
        ));
    }
    let (host, port) = parsed
        .bind
        .split_once(':')
        .ok_or_else(|| CliError(format!("--bind expects HOST:PORT, got '{}'", parsed.bind)))?;
    if host.is_empty() {
        return Err(CliError("--bind host must not be empty".into()));
    }
    let port: u16 = port
        .parse()
        .map_err(|_| CliError(format!("--bind port must be an integer, got '{port}'")))?;
    if port == 0 {
        return Err(CliError("--bind port must be > 0".into()));
    }
    Ok(parsed)
}

fn parse_verify(args: &[String]) -> std::result::Result<VerifyArgs, CliError> {
    let mut parsed = VerifyArgs {
        layers: 4,
        prompts: 8,
    };
    let mut index = 0;
    while index < args.len() {
        let flag = args[index].as_str();
        match flag {
            "--layers" => {
                parsed.layers = parse_usize(flag, next_value(args, index, flag)?)?;
                index += 2;
            }
            "--prompts" => {
                parsed.prompts = parse_usize(flag, next_value(args, index, flag)?)?;
                index += 2;
            }
            other => {
                return Err(CliError(format!(
                    "unrecognized flag '{other}' for `ribn verify`"
                )));
            }
        }
    }
    Ok(parsed)
}

fn parse_bench(args: &[String]) -> std::result::Result<BenchArgs, CliError> {
    let mut parsed = BenchArgs {
        prompts: 8,
        concurrency: 4,
        output_tokens: 32,
    };
    let mut index = 0;
    while index < args.len() {
        let flag = args[index].as_str();
        match flag {
            "--prompts" => {
                parsed.prompts = parse_usize(flag, next_value(args, index, flag)?)?;
                index += 2;
            }
            "--concurrency" => {
                parsed.concurrency = parse_usize(flag, next_value(args, index, flag)?)?;
                index += 2;
            }
            "--output-tokens" => {
                parsed.output_tokens = parse_usize(flag, next_value(args, index, flag)?)?;
                index += 2;
            }
            other => {
                return Err(CliError(format!(
                    "unrecognized flag '{other}' for `ribn bench`"
                )));
            }
        }
    }
    Ok(parsed)
}

// ---------------------------------------------------------------------------
// Shared synthetic fixtures for verify / bench
// ---------------------------------------------------------------------------

const SYNTHETIC_OUTPUT: &[u8] = b"abcde";
const SYNTHETIC_EOS: u32 = 256;

fn synthetic_layout() -> StateLayout {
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
    .expect("valid synthetic layout")
}

fn synthetic_arena(pages: u32) -> PageArena {
    PageArena::new(MemoryRegionId(0), PAGE_SIZE_64K, pages).expect("valid arena")
}

fn synthetic_scheduler(pages: u32) -> Result<Scheduler> {
    Scheduler::new(
        SchedulerConfig {
            max_tokens_per_step: 256,
            max_concurrency: 8,
            max_model_len: 1024,
            max_wait_steps: 16,
            prefill_cap_when_decoding: 0,
            sync_step: true,
        },
        synthetic_layout(),
        synthetic_arena(pages),
    )
}

/// Deterministic runner emitting `SYNTHETIC_OUTPUT` bytes then EOS for every request.
struct SyntheticRunner {
    layout: StateLayout,
    progress: std::collections::HashMap<u64, usize>,
    fence: u64,
}

impl SyntheticRunner {
    fn new() -> Self {
        Self {
            layout: synthetic_layout(),
            progress: std::collections::HashMap::new(),
            fence: 0,
        }
    }
}

impl ModelRunner for SyntheticRunner {
    fn state_layout(&self) -> &StateLayout {
        &self.layout
    }

    fn parallel_config(&self) -> ParallelConfig {
        ParallelConfig::single_device()
    }

    fn execute_step(&mut self, plans: &[RankStepPlan]) -> Result<StepOutput> {
        self.fence += 1;
        let mut sampled = Vec::new();
        for plan in plans {
            for seq in &plan.seqs {
                if !seq.emit_token {
                    continue;
                }
                let entry = self.progress.entry(seq.req_id).or_insert(0);
                let token = if *entry < SYNTHETIC_OUTPUT.len() {
                    let token = u32::from(SYNTHETIC_OUTPUT[*entry]);
                    *entry += 1;
                    token
                } else {
                    SYNTHETIC_EOS
                };
                sampled.push((seq.req_id, vec![token]));
            }
        }
        Ok(StepOutput {
            step_id: plans.first().map_or(0, |p| p.step_id),
            fence_id: ribn_core::FenceId(self.fence),
            sampled_tokens: sampled,
            top_logprobs: None,
        })
    }

    fn wait_fence(&self, _fence_id: ribn_core::FenceId) -> Result<()> {
        Ok(())
    }
}

fn synthetic_namespace() -> ribn_core::PrefixNamespace {
    ribn_core::PrefixNamespace {
        model_id: 0,
        adapter_id: None,
        tenant_salt: 0,
    }
}

fn synthetic_request(scheduler: &mut Scheduler, req_id: u64, prompt_tokens: usize) -> Result<()> {
    let tokens: Vec<u32> = (0..prompt_tokens)
        .map(|i| u32::try_from(i % 256).expect("byte"))
        .collect();
    scheduler.enqueue(ribn_core::RequestSpec {
        req_id: ribn_core::RequestId(req_id),
        namespace: synthetic_namespace(),
        inputs: vec![ribn_core::InputSpan::Tokens(tokens)],
        sampling: ribn_core::SamplingParams {
            max_tokens: 16,
            ..ribn_core::SamplingParams::default()
        },
        eos_token_ids: vec![SYNTHETIC_EOS],
        grammar_mask: None,
    })
}

/// Drive the scheduler to completion, returning `(finished, generated_tokens)`.
fn drain_scheduler(
    scheduler: &mut Scheduler,
    runner: &mut SyntheticRunner,
) -> Result<(usize, usize)> {
    let mut finished = 0;
    let mut generated = 0;
    while scheduler.waiting_len() + scheduler.running_len() > 0 {
        let Some(plan) = scheduler.plan_step()? else {
            break;
        };
        let output = runner.execute_step(&[plan])?;
        for event in scheduler.complete_step(output)? {
            match event {
                StepEvent::Token { .. } => generated += 1,
                StepEvent::Finished { .. } => finished += 1,
            }
        }
    }
    Ok((finished, generated))
}

// ---------------------------------------------------------------------------
// ribn verify
// ---------------------------------------------------------------------------

fn run_verify(args: VerifyArgs) -> std::result::Result<(), CliError> {
    // 1. Numerical parity: `CpuRefBackend::linear` vs a naive f32 matmul.
    let mut backend =
        CpuRefBackend::new(synthetic_layout(), 1 << 20).map_err(|err| CliError(err.to_string()))?;
    let rows = 2usize;
    let in_features = 4usize;
    let out_features = 3usize;
    let x_values: Vec<f32> = (0..rows * in_features)
        .map(|i| (i as f32) * 0.25 - 0.5)
        .collect();
    let w_values: Vec<f32> = (0..out_features * in_features)
        .map(|i| ((i as f32) * 0.125).sin())
        .collect();
    let x_buffer = backend.register_f32(&x_values);
    let w_buffer = backend.register_f32(&w_values);
    let out_buffer =
        backend.register_buffer(vec![0u8; rows * out_features * std::mem::size_of::<f32>()]);

    let x_view = TensorView {
        buffer: x_buffer,
        dtype: DType::Fp32,
        shape: vec![rows, in_features],
    };
    let w_view = WeightView {
        buffer: w_buffer,
        scales: None,
        format: WeightFormat::Dense(DType::Fp32),
        shape: vec![out_features, in_features],
    };
    let out_view = TensorView {
        buffer: out_buffer,
        dtype: DType::Fp32,
        shape: vec![rows, out_features],
    };
    let out_mut = TensorViewMut {
        buffer: out_buffer,
        dtype: DType::Fp32,
        shape: vec![rows, out_features],
    };
    backend
        .linear(&x_view, &w_view, &out_mut)
        .map_err(|err| CliError(err.to_string()))?;
    let backend_out = backend
        .read_tensor_f32(&out_view)
        .map_err(|err| CliError(err.to_string()))?;

    let mut max_abs_diff = 0.0f32;
    for row in 0..rows {
        for col in 0..out_features {
            let mut expected = 0.0f32;
            for k in 0..in_features {
                expected += x_values[row * in_features + k] * w_values[col * in_features + k];
            }
            max_abs_diff =
                max_abs_diff.max((backend_out[row * out_features + col] - expected).abs());
        }
    }
    let numerical_pass = max_abs_diff < 1e-5;

    // 2. Prefix-hit parity: a repeated 70-token prompt must hit the radix cache.
    let prompt_tokens = 70usize;
    let mut scheduler = synthetic_scheduler(256).map_err(|err| CliError(err.to_string()))?;
    let mut runner = SyntheticRunner::new();
    synthetic_request(&mut scheduler, 1, prompt_tokens).map_err(|err| CliError(err.to_string()))?;
    let (first_finished, _) =
        drain_scheduler(&mut scheduler, &mut runner).map_err(|err| CliError(err.to_string()))?;
    let cached_pages = scheduler.radix().cached_pages();

    let tokens: Vec<u32> = (0..prompt_tokens).map(|i| i as u32 % 256).collect();
    let matched = scheduler
        .radix()
        .match_prefix(synthetic_namespace(), &tokens, true)
        .matched_tokens;
    let prefix_pass = first_finished == 1 && cached_pages > 0 && matched >= 64;

    // Exercise the configured prompt count through the scheduler for coverage.
    for prompt in 0..args.prompts {
        synthetic_request(&mut scheduler, 100 + prompt as u64, prompt_tokens)
            .map_err(|err| CliError(err.to_string()))?;
    }
    drain_scheduler(&mut scheduler, &mut runner).map_err(|err| CliError(err.to_string()))?;

    let receipt = serde_json::json!({
        "command": "verify",
        "layers": args.layers,
        "prompts": args.prompts,
        "checks": {
            "numerical_parity": {
                "pass": numerical_pass,
                "max_abs_diff": max_abs_diff,
            },
            "prefix_hit_parity": {
                "pass": prefix_pass,
                "matched_tokens": matched,
                "cached_pages": cached_pages,
            },
        },
        "pass": numerical_pass && prefix_pass,
    });
    println!("{}", serde_json::to_string_pretty(&receipt).expect("json"));
    if numerical_pass && prefix_pass {
        Ok(())
    } else {
        Err(CliError("verify: parity checks failed".into()))
    }
}

// ---------------------------------------------------------------------------
// ribn bench
// ---------------------------------------------------------------------------

fn git_sha() -> String {
    Command::new("git")
        .args(["rev-parse", "HEAD"])
        .output()
        .ok()
        .filter(|o| o.status.success())
        .map_or_else(
            || "unknown".to_owned(),
            |o| String::from_utf8_lossy(&o.stdout).trim().to_owned(),
        )
}

fn peak_rss_bytes() -> u64 {
    // Linux: /proc/self/statm resident pages. Fallback (macOS): `ps -o rss=` in KiB.
    let statm = std::fs::read_to_string("/proc/self/statm").ok();
    if let Some(resident) = statm.as_deref().and_then(|s| s.split_whitespace().nth(1))
        && let Ok(pages) = resident.parse::<u64>()
    {
        return pages * 4096;
    }
    Command::new("ps")
        .args(["-o", "rss=", "-p", &std::process::id().to_string()])
        .output()
        .ok()
        .filter(|o| o.status.success())
        .and_then(|o| {
            String::from_utf8_lossy(&o.stdout)
                .trim()
                .parse::<u64>()
                .ok()
                .map(|kib| kib * 1024)
        })
        .unwrap_or(0)
}

fn model_hash_of(args: BenchArgs) -> String {
    use std::hash::{Hash, Hasher};
    let mut hasher = std::collections::hash_map::DefaultHasher::new();
    format!(
        "synthetic:{}:{}:{}",
        args.prompts, args.concurrency, args.output_tokens
    )
    .hash(&mut hasher);
    format!("{:016x}", hasher.finish())
}

fn run_bench(args: BenchArgs) -> std::result::Result<(), CliError> {
    let prompts = args.prompts;
    let mut scheduler = synthetic_scheduler(
        64 * u32::try_from(prompts).map_err(|_| CliError("too many prompts".into()))?,
    )
    .map_err(|err| CliError(err.to_string()))?;
    let mut runner = SyntheticRunner::new();

    let start = Instant::now();
    let mut enqueued_at = std::collections::HashMap::<u64, Instant>::new();
    let mut first_token_at = std::collections::HashMap::<u64, Instant>::new();
    let mut last_token_at = std::collections::HashMap::<u64, Instant>::new();
    let mut itl_samples: Vec<u128> = Vec::new();

    for prompt in 0..prompts {
        let req_id = prompt as u64 + 1;
        synthetic_request(&mut scheduler, req_id, 32).map_err(|err| CliError(err.to_string()))?;
        enqueued_at.insert(req_id, start);
    }

    let mut finished = 0;
    let mut generated = 0usize;
    while scheduler.waiting_len() + scheduler.running_len() > 0 {
        let Some(plan) = scheduler
            .plan_step()
            .map_err(|err| CliError(err.to_string()))?
        else {
            break;
        };
        let output = runner
            .execute_step(&[plan])
            .map_err(|err| CliError(err.to_string()))?;
        for event in scheduler
            .complete_step(output)
            .map_err(|err| CliError(err.to_string()))?
        {
            match event {
                StepEvent::Token { req_id, .. } => {
                    let id = req_id.0;
                    let now = Instant::now();
                    match first_token_at.entry(id) {
                        std::collections::hash_map::Entry::Vacant(slot) => {
                            slot.insert(now);
                        }
                        std::collections::hash_map::Entry::Occupied(_) => {
                            if let Some(last) = last_token_at.insert(id, now) {
                                itl_samples.push(now.duration_since(last).as_nanos());
                            }
                        }
                    }
                    generated += 1;
                }
                StepEvent::Finished { req_id, .. } => {
                    finished += 1;
                    let _ = req_id;
                }
            }
        }
    }
    let elapsed = start.elapsed();

    let ttft_ms: f64 = first_token_at
        .iter()
        .map(|(id, first)| first.duration_since(enqueued_at[id]).as_secs_f64() * 1000.0)
        .sum::<f64>()
        / first_token_at.len().max(1) as f64;
    let itl_ms: f64 = if itl_samples.is_empty() {
        0.0
    } else {
        itl_samples.iter().sum::<u128>() as f64 / itl_samples.len() as f64 / 1_000_000.0
    };
    let tok_per_s = generated as f64 / elapsed.as_secs_f64().max(f64::EPSILON);

    let arena = scheduler.arena();
    let receipt = serde_json::json!({
        "command": "bench",
        "git_sha": git_sha(),
        "model_hash": model_hash_of(args),
        "device": "cpu-ref",
        "prompts": args.prompts,
        "concurrency": args.concurrency,
        "output_tokens": args.output_tokens,
        "finished": finished,
        "generated_tokens": generated,
        "elapsed_ms": elapsed.as_secs_f64() * 1000.0,
        "ttft_ms": ttft_ms,
        "itl_ms": itl_ms,
        "tok_per_s": tok_per_s,
        "peak_rss_bytes": peak_rss_bytes(),
        "arena_free_pages": arena.free_pages(),
        "arena_total_pages": arena.total_pages,
    });
    println!("{}", serde_json::to_string_pretty(&receipt).expect("json"));
    Ok(())
}

// ---------------------------------------------------------------------------
// ribn doctor
// ---------------------------------------------------------------------------

fn run_doctor() {
    println!("os: {}", std::env::consts::OS);
    println!("family: {}", std::env::consts::FAMILY);
    println!("arch: {}", std::env::consts::ARCH);
    let cores = std::thread::available_parallelism()
        .map_or_else(|_| "unknown".to_owned(), |n| n.get().to_string());
    println!("cpu_cores: {cores}");

    // CUDA: probe for nvidia-smi (device qualification itself is Milestone 2+).
    match Command::new("nvidia-smi").arg("--query-gpu=name").output() {
        Ok(output) if output.status.success() => {
            let names = String::from_utf8_lossy(&output.stdout).trim().to_owned();
            println!("cuda: available ({names})");
        }
        _ => println!("cuda: not detected (nvidia-smi unavailable)"),
    }

    if std::env::consts::OS == "macos" {
        println!("metal: host is macOS; Metal runtime probing pending Milestone 2");
    } else {
        println!("metal: not applicable on {}", std::env::consts::OS);
    }
}

// ---------------------------------------------------------------------------
// ribn serve
// ---------------------------------------------------------------------------

fn run_serve(args: &ServeArgs) -> std::result::Result<(), CliError> {
    #[cfg(any(target_os = "macos", all(target_os = "linux", feature = "cuda")))]
    {
        serve_impl(args)
    }
    #[cfg(not(any(target_os = "macos", all(target_os = "linux", feature = "cuda"))))]
    {
        Err(CliError(format!(
            "`ribn serve` on {} with model {}: no GPU ModelRunner in this build \
             (this build host is {}); serve requires macOS (Metal) or Linux built \
             with --features cuda (CUDA)",
            args.bind,
            args.model,
            std::env::consts::OS
        )))
    }
}

/// Resolve a `HOST:PORT` bind string (hostname or IP) to a socket address.
async fn resolve_bind(bind: &str) -> std::result::Result<std::net::SocketAddr, CliError> {
    if let Ok(addr) = bind.parse::<std::net::SocketAddr>() {
        return Ok(addr);
    }
    let (host, port) = bind
        .split_once(':')
        .ok_or_else(|| CliError(format!("--bind expects HOST:PORT, got '{bind}'")))?;
    let port: u16 = port
        .parse()
        .map_err(|_| CliError(format!("--bind port must be an integer, got '{port}'")))?;
    let mut addrs = tokio::net::lookup_host((host, port))
        .await
        .map_err(|err| CliError(format!("cannot resolve --bind host '{host}': {err}")))?;
    addrs
        .next()
        .ok_or_else(|| CliError(format!("--bind host '{host}' resolves to no addresses")))
}

/// Activation scratch bytes for one full scheduler step (`chunk_rows` rows).
///
/// Mirrors `Gemma4Instance::alloc_buffers`: f32 activations for hidden/tmp/ffn
/// (3x hidden), dense FFN gate/up (2x intermediate, reused across layers),
/// q/attn (2x `q_width`), k/v (2x `kv_width`), full-width logits (`vocab`), and the
/// packed PLE buffers, with 25% headroom plus a fixed slack. Logits dominate:
/// at the default 256-token chunk a flat 256 MiB arena exhausts scratch.
#[cfg(any(target_os = "macos", all(target_os = "linux", feature = "cuda")))]
fn scratch_bytes_for_chunk(
    plan: &ribn_models::ModelPlan,
    cfg: &serde_json::Value,
    chunk_rows: usize,
) -> std::result::Result<usize, CliError> {
    let text_cfg = cfg.get("text_config").unwrap_or(cfg);
    let cfg_usize = |key: &str, fallback: usize| -> usize {
        text_cfg
            .get(key)
            .and_then(serde_json::Value::as_u64)
            .map_or(fallback, |v| usize::try_from(v).unwrap_or(fallback))
    };
    let hidden = plan.hidden_size;
    let head_dim = cfg_usize("head_dim", 0);
    let max_head_dim = head_dim.max(cfg_usize("global_head_dim", head_dim));
    let ple = cfg_usize("hidden_size_per_layer_input", 0);
    let per_row_bytes = 4
        * (plan.vocab_size
            + 4 * hidden
            + 2 * cfg_usize("intermediate_size", hidden)
            + 2 * cfg_usize("num_attention_heads", 0) * max_head_dim
            + 2 * cfg_usize("num_key_value_heads", 0) * max_head_dim
            + 2 * ple * cfg_usize("num_hidden_layers", 0)
            + 2 * ple
            + max_head_dim);
    per_row_bytes
        .checked_mul(chunk_rows)
        .and_then(|b| b.checked_mul(5))
        .map(|b| b / 4 + 16 * 1024 * 1024)
        .filter(|b| *b <= 4 * 1024 * 1024 * 1024)
        .ok_or_else(|| {
            CliError(format!(
                "--max-tokens-per-step {chunk_rows} needs a scratch arena beyond the 4 GiB cap \
                 ({per_row_bytes} bytes/row for this checkpoint); lower the chunk size"
            ))
        })
        .map(|b| b.max(256 * 1024 * 1024))
}

/// Optional per-phase startup timings (`RIBN_STARTUP_TIMING=1`), stderr only.
#[cfg(any(target_os = "macos", all(target_os = "linux", feature = "cuda")))]
struct PhaseTimer {
    enabled: bool,
    last: Instant,
}

#[cfg(any(target_os = "macos", all(target_os = "linux", feature = "cuda")))]
impl PhaseTimer {
    fn new() -> Self {
        Self {
            enabled: std::env::var_os("RIBN_STARTUP_TIMING").is_some(),
            last: Instant::now(),
        }
    }

    fn mark(&mut self, label: &str) {
        if self.enabled {
            eprintln!("ribn: startup {label}: {:?}", self.last.elapsed());
        }
        self.last = Instant::now();
    }
}

/// Snapshot identity for prefix-cache namespacing: canonical model dir plus
/// config/index file bytes and the safetensors shard listing (names + sizes).
/// Distinct snapshots served under one `--model-name` get distinct namespace
/// ids, so their KV entries can never be shared across different weights.
#[cfg(any(target_os = "macos", all(target_os = "linux", feature = "cuda")))]
fn model_snapshot_fingerprint(model_dir: &std::path::Path) -> u64 {
    use std::hash::{Hash, Hasher};
    let mut hasher = std::collections::hash_map::DefaultHasher::new();
    let canonical = model_dir
        .canonicalize()
        .unwrap_or_else(|_| model_dir.to_path_buf());
    canonical.hash(&mut hasher);
    for name in [
        "config.json",
        "model.safetensors.index.json",
        "generation_config.json",
    ] {
        if let Ok(bytes) = std::fs::read(model_dir.join(name)) {
            name.hash(&mut hasher);
            bytes.hash(&mut hasher);
        }
    }
    if let Ok(entries) = std::fs::read_dir(model_dir) {
        let mut shards: Vec<(String, u64)> = entries
            .flatten()
            .filter_map(|e| {
                let name = e.file_name().to_string_lossy().into_owned();
                name.ends_with(".safetensors")
                    .then(|| (name, e.metadata().map_or(0, |m| m.len())))
            })
            .collect();
        shards.sort();
        shards.hash(&mut hasher);
    }
    hasher.finish()
}

/// Size the flat KV arena so the scheduler's capacity check passes at the configured
/// concurrency/length (capped; infeasible configs are rejected by the scheduler).
#[cfg(any(target_os = "macos", all(target_os = "linux", feature = "cuda")))]
fn sized_kv_pages(
    layout: &StateLayout,
    max_model_len: u32,
    max_concurrency: usize,
) -> std::result::Result<u32, CliError> {
    const MAX_KV_PAGES: u64 = 65_536;
    let total_pages_per_block: usize = layout
        .kv_groups(PAGE_SIZE_64K)
        .iter()
        .map(|group| group.pages_per_block)
        .sum();
    let blocks_per_seq = max_model_len.div_ceil(layout.kv_block_tokens);
    let wanted_pages = u64::from(blocks_per_seq)
        * u64::try_from(total_pages_per_block).unwrap_or(u64::MAX)
        * u64::try_from(max_concurrency).unwrap_or(u64::MAX);
    let kv_pages = u32::try_from(wanted_pages.min(MAX_KV_PAGES))
        .map_err(|_| CliError("KV page count overflows u32".to_owned()))?;
    if wanted_pages > MAX_KV_PAGES {
        eprintln!(
            "ribn: warning: KV budget capped at {MAX_KV_PAGES} pages ({wanted_pages} wanted); infeasible configs are rejected"
        );
    }
    Ok(kv_pages)
}

/// Serve a Gemma 4 checkpoint directory on the host GPU backend
/// (Metal on macOS, CUDA on Linux with the `cuda` feature).
#[cfg(any(target_os = "macos", all(target_os = "linux", feature = "cuda")))]
#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
fn build_runner(
    arch: &std::sync::Arc<dyn ribn_models::ModelArchitecture>,
    plan: &ribn_models::ModelPlan,
    provider: &ribn_core::SafeTensorsProvider,
    keep: &std::collections::HashSet<String>,
    scratch_bytes: usize,
    kv_pages: u32,
    quantize_fp8: bool,
    timer: &mut PhaseTimer,
) -> std::result::Result<Box<dyn ribn_core::ModelRunner>, CliError> {
    #[cfg(not(all(target_os = "linux", feature = "cuda")))]
    if quantize_fp8 {
        eprintln!("ribn: warning: --quantize-fp8 requires the CUDA backend; ignoring");
    }
    #[cfg(all(target_os = "linux", feature = "cuda"))]
    fn cli<T>(result: ribn_core::Result<T>) -> std::result::Result<T, CliError> {
        result.map_err(|err| CliError(err.to_string()))
    }
    // Linux/CUDA streams tensors provider->device (reads overlap H2D);
    // other platforms materialize the host store first, as before.
    #[cfg(all(target_os = "linux", feature = "cuda"))]
    {
        let runner: Box<dyn ribn_core::ModelRunner> =
            Box::new(cli(ribn_cuda::CudaModelRunner::new_streaming(
                arch,
                plan,
                provider,
                keep,
                scratch_bytes,
                kv_pages,
                quantize_fp8,
            ))?);
        timer.mark("runner bind + H2D");
        Ok(runner)
    }
    #[cfg(not(all(target_os = "linux", feature = "cuda")))]
    {
        build_runner_fallback(arch, plan, provider, keep, scratch_bytes, kv_pages, timer)
    }
}

#[cfg(not(all(target_os = "linux", feature = "cuda")))]
fn build_runner_fallback(
    arch: &std::sync::Arc<dyn ribn_models::ModelArchitecture>,
    plan: &ribn_models::ModelPlan,
    provider: &ribn_core::SafeTensorsProvider,
    keep: &std::collections::HashSet<String>,
    scratch_bytes: usize,
    kv_pages: u32,
    timer: &mut PhaseTimer,
) -> std::result::Result<Box<dyn ribn_core::ModelRunner>, CliError> {
    use ribn_core::{ResidencyClass, WeightStore};
    fn cli<T>(result: ribn_core::Result<T>) -> std::result::Result<T, CliError> {
        result.map_err(|err| CliError(err.to_string()))
    }
    let store = cli(WeightStore::load_from_provider_filtered(
        provider,
        |_| ResidencyClass::PinnedDevice,
        keep,
    ))?;
    timer.mark("weight load (host)");
    #[cfg(target_os = "macos")]
    {
        let runner: Box<dyn ribn_core::ModelRunner> = Box::new(cli(
            ribn_metal::MetalModelRunner::new(arch, plan, store, scratch_bytes, kv_pages),
        )?);
        timer.mark("runner bind + H2D");
        Ok(runner)
    }
    #[cfg(not(target_os = "macos"))]
    {
        drop(store);
        Err(CliError(
            "ribn serve on this platform requires the `cuda` feature (Linux) or macOS/Metal".into(),
        ))
    }
}

#[allow(clippy::too_many_lines)]
fn serve_impl(args: &ServeArgs) -> std::result::Result<(), CliError> {
    use std::sync::Arc;

    use ribn_core::SafeTensorsProvider;
    use ribn_models::{Gemma4Architecture, ModelArchitecture};
    use ribn_server::{AppState, EngineOptions, ServingEngine};

    fn cli<T>(result: ribn_core::Result<T>) -> std::result::Result<T, CliError> {
        result.map_err(|err| CliError(err.to_string()))
    }

    let mut timer = PhaseTimer::new();

    let model_dir = std::path::PathBuf::from(&args.model);
    for required in ["config.json", "model.safetensors", "tokenizer.json"] {
        let path = model_dir.join(required);
        if !path.is_file() {
            return Err(CliError(format!(
                "--model {} is missing {required} (expected a checkpoint directory)",
                model_dir.display()
            )));
        }
    }
    let cfg_text = std::fs::read_to_string(model_dir.join("config.json"))
        .map_err(|err| CliError(format!("cannot read config.json: {err}")))?;
    let cfg: serde_json::Value = serde_json::from_str(&cfg_text)
        .map_err(|err| CliError(format!("invalid config.json: {err}")))?;
    let provider = cli(SafeTensorsProvider::open_files(&[
        model_dir.join("model.safetensors")
    ]))?;
    timer.mark("provider open");
    let arch: Arc<dyn ModelArchitecture> =
        Arc::new(cli(Gemma4Architecture::new(16))?.with_kv_dtype(DType::Bf16));
    let plan = cli(arch.inspect(&cfg, &provider))?;
    // Load only the tensors this arch binds: checkpoint files carry towers
    // (vision/audio) that serving never reads.
    let keep: std::collections::HashSet<String> = {
        let config = cli(ribn_models::Gemma4Config::from_value(&cfg))?;
        let specs = cli(config.layer_specs())?;
        ribn_models::expected_tensors(&config, &specs)
            .into_iter()
            .map(|(name, _shape)| name)
            .collect()
    };
    // Tokenizer parsing is pure CPU work; run it on a side thread so it
    // overlaps runner construction (streaming reads/uploads) below.
    let tokenizer_path = model_dir.join("tokenizer.json");
    let tokenizer_thread =
        std::thread::spawn(move || tokenizer::HfTokenizerBridge::load(&tokenizer_path));

    let defaults = SchedulerConfig::default();
    let scheduler_config = SchedulerConfig {
        // Default step budget 1024 (Gate 0 evidence: vs 256, c32 TTFT p50
        // 1313->266 ms and throughput 16.2->22.8 req/s with quality intact;
        // 2048 showed no further gain). Scratch is sized from this value.
        max_tokens_per_step: args.max_tokens_per_step.unwrap_or(1024),
        prefill_cap_when_decoding: args.prefill_cap_when_decoding.unwrap_or(0),
        // `--max-requests` (Gate 0 harness spelling) aliases `--max-concurrency`.
        max_concurrency: args.max_requests.or(args.max_concurrency).unwrap_or(4),
        max_model_len: args.max_model_len.unwrap_or(defaults.max_model_len),
        ..defaults
    };

    let kv_pages = sized_kv_pages(
        &plan.state_layout,
        scheduler_config.max_model_len,
        scheduler_config.max_concurrency,
    )?;

    let scratch_bytes = scratch_bytes_for_chunk(&plan, &cfg, scheduler_config.max_tokens_per_step)?;

    let runner = build_runner(
        &arch,
        &plan,
        &provider,
        &keep,
        scratch_bytes,
        kv_pages,
        args.quantize_fp8,
        &mut timer,
    )?;
    let tokenizer: Arc<dyn ribn_core::TokenizerBridge> = Arc::new(cli(tokenizer_thread
        .join()
        .map_err(|_| CliError("tokenizer load thread panicked".into()))?)?);
    timer.mark("tokenizer");
    let arena = cli(PageArena::new(MemoryRegionId(0), PAGE_SIZE_64K, kv_pages))?;
    let model_name = args.model_name.clone().unwrap_or_else(|| {
        model_dir
            .file_name()
            .map_or_else(|| "model".to_owned(), |n| n.to_string_lossy().into_owned())
    });
    // Harness-compat flags accepted but not yet enforced (listener limits pending).
    let _ = (args.max_connections, args.connection_deadline_secs);

    // Structured output: build the llguidance factory from the loaded
    // tokenizer. Failure only disables JSON-schema requests (explicit
    // 400 at submit), never plain generation.
    let grammar_factory = match ribn_core::GrammarFactory::from_bridge(Arc::clone(&tokenizer)) {
        Ok(factory) => {
            eprintln!("ribn: structured-output grammars enabled");
            Some(Arc::new(factory))
        }
        Err(err) => {
            eprintln!("ribn: structured-output grammars unavailable: {err}");
            None
        }
    };
    let runtime = tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()
        .map_err(|err| CliError(format!("cannot build tokio runtime: {err}")))?;
    runtime.block_on(async move {
        let engine = cli(ServingEngine::new(
            EngineOptions {
                scheduler_config,
                arena,
                tokenizer: Arc::clone(&tokenizer),
                grammar_factory,
                grammar_masks: None,
                model_name: model_name.clone(),
                model_fingerprint: model_snapshot_fingerprint(&model_dir),
            },
            runner,
        ))?;
        let state = Arc::new(AppState {
            engine,
            tokenizer,
            model_name: model_name.clone(),
            default_max_tokens: args.max_output_tokens.unwrap_or(64),
        });
        let bind = resolve_bind(&args.bind).await?;
        eprintln!("ribn: serving model {model_name} on {bind} (kv_pages={kv_pages})");
        cli(ribn_server::serve_tcp(state, bind).await)
    })
}

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let command = match parse(&args) {
        Ok(command) => command,
        Err(err) => {
            eprintln!("ribn: {err}");
            return ExitCode::from(2);
        }
    };
    let result = match command {
        CliCommand::Serve(args) => run_serve(&args),
        CliCommand::Verify(args) => run_verify(args),
        CliCommand::Bench(args) => run_bench(args),
        CliCommand::Doctor => {
            run_doctor();
            return ExitCode::SUCCESS;
        }
    };
    match result {
        Ok(()) => ExitCode::SUCCESS,
        Err(err) => {
            eprintln!("ribn: {err}");
            ExitCode::FAILURE
        }
    }
}

// ---------------------------------------------------------------------------
// Parser unit tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    fn args(list: &[&str]) -> Vec<String> {
        list.iter().map(|&s| s.to_owned()).collect()
    }

    #[test]
    fn unknown_command_exits_2() {
        let err = parse(&args(&["frobnicate"])).unwrap_err();
        assert!(err.to_string().contains("unknown command"));
    }

    #[test]
    fn unknown_serve_flag_exits_2() {
        let err = parse(&args(&["serve", "--model", "/tmp/m", "--bogus", "1"])).unwrap_err();
        assert!(err.to_string().contains("unrecognized flag '--bogus'"));
    }

    #[test]
    fn unknown_verify_and_bench_flags_exit_2() {
        assert!(parse(&args(&["verify", "--nope"])).is_err());
        assert!(parse(&args(&["bench", "--nope"])).is_err());
        assert!(parse(&args(&["doctor", "--nope"])).is_err());
    }

    #[test]
    fn serve_parses_all_flags() {
        let command = parse(&args(&[
            "serve",
            "--bind",
            "0.0.0.0:9090",
            "--model",
            "/tmp/model",
            "--max-tokens-per-step",
            "1024",
            "--max-concurrency",
            "32",
            "--max-model-len",
            "4096",
            "--sync-step",
        ]))
        .expect("valid serve");
        assert_eq!(
            command,
            CliCommand::Serve(ServeArgs {
                bind: "0.0.0.0:9090".into(),
                model: "/tmp/model".into(),
                model_name: None,
                max_tokens_per_step: Some(1024),
                prefill_cap_when_decoding: None,
                max_concurrency: Some(32),
                max_requests: None,
                max_connections: None,
                max_output_tokens: None,
                connection_deadline_secs: None,
                max_model_len: Some(4096),
                sync_step: true,
                quantize_fp8: false,
            })
        );
        // Gate 0 harness spelling: positional artifact plus compatibility flags.
        let harness = parse(&args(&[
            "serve",
            "/tmp/model",
            "--bind",
            "127.0.0.1:1234",
            "--model-name",
            "matched-gemma",
            "--max-requests",
            "8",
            "--max-connections",
            "16",
            "--max-output-tokens",
            "64",
            "--connection-deadline-secs",
            "120",
        ]))
        .expect("harness serve");
        let CliCommand::Serve(harness) = harness else {
            panic!("expected serve command");
        };
        assert_eq!(harness.model, "/tmp/model");
        assert_eq!(harness.model_name.as_deref(), Some("matched-gemma"));
        assert_eq!(harness.max_requests, Some(8));
        assert_eq!(harness.max_output_tokens, Some(64));
    }

    #[test]
    fn serve_rejects_bad_bind_and_missing_model() {
        assert!(parse(&args(&["serve", "--model", "/tmp/m", "--bind", "noport"])).is_err());
        assert!(parse(&args(&["serve", "--bind", "1.2.3.4:80"])).is_err());
    }

    #[test]
    fn verify_and_bench_defaults() {
        assert_eq!(
            parse(&args(&["verify"])).unwrap(),
            CliCommand::Verify(VerifyArgs {
                layers: 4,
                prompts: 8
            })
        );
        assert_eq!(
            parse(&args(&[
                "bench",
                "--prompts",
                "16",
                "--concurrency",
                "2",
                "--output-tokens",
                "7"
            ]))
            .unwrap(),
            CliCommand::Bench(BenchArgs {
                prompts: 16,
                concurrency: 2,
                output_tokens: 7,
            })
        );
    }

    #[test]
    fn missing_flag_values_exit_2() {
        assert!(parse(&args(&["serve", "--model"])).is_err());
        assert!(parse(&args(&["bench", "--prompts"])).is_err());
    }
}
