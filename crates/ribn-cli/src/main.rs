#![forbid(unsafe_code)]

//! Thin `ribn` CLI: strict hand-rolled argument parsing (any unrecognized flag exits 2) with
//! `generate`, `serve`, `verify`, and `doctor` subcommands.

mod generate;

use std::fmt;
use std::process::{Command, ExitCode};

use ribn_core::{
    CpuRefBackend, DType, GpuOps, MemoryRegionId, PAGE_SIZE_64K, PageArena, Result, Scheduler,
    SchedulerConfig, StateLayout, StateSlotSpec, StepEvent, StepOutput, TensorView, TensorViewMut,
    WeightFormat, WeightView,
};

// ---------------------------------------------------------------------------
// CLI surface
// ---------------------------------------------------------------------------

/// Usage errors exit with code 2 (matches the strict-parser contract).
#[derive(Debug)]
struct CliError(String);

impl From<ribn_core::RibnError> for CliError {
    fn from(err: ribn_core::RibnError) -> Self {
        Self(err.to_string())
    }
}

impl fmt::Display for CliError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.0)
    }
}

#[derive(Clone, Debug, PartialEq)]
struct ServeArgs {
    bind: String,
    model: String,
    ple_shard: Option<String>,
    model_name: Option<String>,
    max_tokens_per_step: Option<usize>,
    prefill_cap_when_decoding: Option<usize>,
    max_concurrency: Option<usize>,
    prefix_checkpoint: Option<usize>,
    max_requests: Option<usize>,
    max_connections: Option<usize>,
    max_output_tokens: Option<u32>,
    connection_deadline_secs: Option<u64>,
    max_model_len: Option<u32>,
    /// Opt-in runtime FP8 weight quantization (CUDA backend only):
    /// bf16 `linear` weights are quantized to FP8 e4m3 on first use and
    /// served through the cuBLASLt scaled-matmul path. Accuracy-changing.
    quantize_fp8: bool,
}

#[derive(Clone, Debug, PartialEq)]
enum CliCommand {
    Help,
    Serve(Box<ServeArgs>),
    Generate(generate::Args),
    Verify,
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
            "usage: ribn <generate|serve|verify|doctor> [flags]".into(),
        ));
    };
    let rest = &args[1..];
    match command.as_str() {
        "--help" | "-h" if rest.is_empty() => Ok(CliCommand::Help),
        "generate" | "serve" if matches!(rest, [flag] if flag == "--help" || flag == "-h") => {
            Ok(CliCommand::Help)
        }
        "generate" => generate::parse(rest).map(CliCommand::Generate),
        "serve" => parse_serve(rest).map(Box::new).map(CliCommand::Serve),
        "verify" if rest.is_empty() => Ok(CliCommand::Verify),
        "doctor" if rest.is_empty() => Ok(CliCommand::Doctor),
        "verify" | "doctor" => Err(CliError(format!(
            "{command} accepts no flags, got '{}'",
            rest[0]
        ))),
        other => Err(CliError(format!(
            "unknown command '{other}'; expected generate, serve, verify, or doctor"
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
        ple_shard: None,
        model_name: None,
        max_tokens_per_step: None,
        prefill_cap_when_decoding: None,
        max_concurrency: None,
        prefix_checkpoint: None,
        max_requests: None,
        max_connections: None,
        max_output_tokens: None,
        connection_deadline_secs: None,
        max_model_len: None,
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
            "--ple-shard" => {
                parsed.ple_shard = Some(next_value(args, index, flag)?.into());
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
            "--prefix-checkpoint" => {
                parsed.prefix_checkpoint = Some(parse_usize(flag, next_value(args, index, flag)?)?);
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
    if parsed.max_output_tokens == Some(0) || parsed.max_model_len == Some(0) {
        return Err(CliError("token and context limits must be positive".into()));
    }
    if parsed.model.is_empty() {
        return Err(CliError(
            "`ribn serve` requires --model PATH or a positional checkpoint path".into(),
        ));
    }
    if let Some(width) = parsed.prefix_checkpoint
        && (parsed.ple_shard.is_none()
            || !matches!(width, 768 | 1024)
            || parsed.max_concurrency.unwrap_or(1) != 1
            || parsed.max_model_len.unwrap_or(2048) != 2048)
    {
        return Err(CliError(
            "--prefix-checkpoint needs 768 or 1024 and single-lane dense Qwen4".into(),
        ));
    }
    if parsed.ple_shard.is_some()
        && (parsed.quantize_fp8
            || parsed
                .max_concurrency
                .is_some_and(|n| !(1..=2).contains(&n))
            || !matches!(parsed.max_model_len, None | Some(2048 | 2112))
            || parsed.max_tokens_per_step.is_some()
            || parsed.prefill_cap_when_decoding.is_some())
    {
        return Err(CliError("packed Qwen4 supports concurrency 1 or 2 and context 2048 or 2112; omit step, prefill and FP8 overrides".into()));
    }
    if parsed.ple_shard.is_none()
        && std::path::Path::new(&parsed.model).is_file()
        && (parsed.quantize_fp8
            || parsed.max_concurrency.unwrap_or(1) != 1
            || parsed.max_model_len.unwrap_or(2048) != 2048
            || parsed.max_tokens_per_step.is_some()
            || parsed.prefill_cap_when_decoding.is_some())
    {
        return Err(CliError("packed Glimmer requires concurrency 1 and context 2048; omit step, prefill and FP8 overrides".into()));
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

// Fixed synthetic host checks for `ribn verify`.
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
            fixed_prefill_chunk: None,
        },
        synthetic_layout(),
        synthetic_arena(pages),
    )
}

fn synthetic_namespace() -> ribn_core::PrefixNamespace {
    ribn_core::PrefixNamespace {
        model_id: 0,
        adapter_id: None,
        tenant_salt: 0,
    }
}

fn check_prefix() -> Result<(bool, usize, usize)> {
    let mut scheduler = synthetic_scheduler(256)?;
    let tokens: Vec<u32> = (0..70).collect();
    scheduler.enqueue(ribn_core::RequestSpec {
        req_id: ribn_core::RequestId(1),
        namespace: synthetic_namespace(),
        prompt: tokens.clone(),
        sampling: ribn_core::SamplingParams {
            max_tokens: 16,
            ..ribn_core::SamplingParams::default()
        },
        eos_token_ids: vec![SYNTHETIC_EOS],
        grammar_mask: None,
    })?;
    let plan = scheduler.plan_step()?.ok_or_else(|| {
        ribn_core::RibnError::Execution("verify: scheduler produced no prefill".into())
    })?;
    let events = scheduler.complete_step(StepOutput {
        step_id: plan.step_id,
        fence_id: ribn_core::FenceId(1),
        sampled_tokens: vec![(1, vec![SYNTHETIC_EOS])],
        top_logprobs: None,
    })?;
    let finished = matches!(
        events.as_slice(),
        [
            StepEvent::Token {
                token_id: SYNTHETIC_EOS,
                ..
            },
            StepEvent::Finished {
                reason: ribn_core::FinishReason::Eos,
                ..
            }
        ]
    );
    let cached_pages = scheduler.radix().cached_pages();
    let matched = scheduler
        .radix()
        .match_prefix(synthetic_namespace(), &tokens, true)
        .matched_tokens;
    Ok((
        finished && cached_pages > 0 && matched == 64,
        matched,
        cached_pages,
    ))
}

// ---------------------------------------------------------------------------
// ribn verify
// ---------------------------------------------------------------------------

fn run_verify() -> std::result::Result<(), CliError> {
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

    if backend_out.len() != rows * out_features || !backend_out.iter().all(|x| x.is_finite()) {
        return Err(CliError("verify: invalid CPU linear output".into()));
    }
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

    let (prefix_pass, matched, cached_pages) =
        check_prefix().map_err(|err| CliError(err.to_string()))?;

    let receipt = serde_json::json!({
        "command": "verify",
        "scope": "synthetic_host",
        "checks": {
            "cpu_linear": {
                "pass": numerical_pass,
                "max_abs_diff": max_abs_diff,
            },
            "scheduler_prefix_lookup": {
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
        Err(CliError("verify: synthetic host checks failed".into()))
    }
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

    // Inventory only: nvidia-smi cannot establish runtime or kernel support.
    if cfg!(all(target_os = "linux", feature = "cuda")) {
        println!("cuda: compiled in; runtime not probed");
    } else {
        println!("cuda: unavailable in this build (requires Linux and --features cuda)");
    }
    match Command::new("nvidia-smi")
        .args([
            "--query-gpu=name,driver_version,memory.total,memory.free",
            "--format=csv",
        ])
        .output()
    {
        Ok(output) if output.status.success() => {
            println!(
                "nvidia-smi:\n{}",
                String::from_utf8_lossy(&output.stdout).trim()
            );
        }
        Ok(output) => println!(
            "nvidia-smi: query failed ({}): {}",
            output.status,
            String::from_utf8_lossy(&output.stderr).trim()
        ),
        Err(err) => println!("nvidia-smi: unavailable ({err})"),
    }

    if std::env::consts::OS == "macos" {
        println!("metal: macOS build; runtime not probed");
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
#[cfg(any(target_os = "macos", all(target_os = "linux", feature = "cuda")))]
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

#[cfg(any(target_os = "macos", all(target_os = "linux", feature = "cuda")))]
fn serve_impl(args: &ServeArgs) -> std::result::Result<(), CliError> {
    if let Some(ple) = &args.ple_shard {
        #[cfg(target_os = "macos")]
        return Err(CliError(format!(
            "packed Qwen4 (--ple-shard {ple}) requires Linux CUDA"
        )));
        #[cfg(all(target_os = "linux", feature = "cuda"))]
        return serve_qwen4(args, ple);
    }
    if std::path::Path::new(&args.model).is_file() {
        #[cfg(target_os = "macos")]
        return Err(CliError("packed Glimmer requires Linux CUDA".into()));
        #[cfg(target_os = "linux")]
        {
            let mut options = ribn_engine::GlimmerOptions::default();
            if let Some(name) = &args.model_name {
                options.model_name.clone_from(name);
            }
            options.max_requests = args.max_requests.unwrap_or(options.max_requests);
            options.max_output_tokens = args.max_output_tokens;
            let model_name = options.model_name.clone();
            let engine = options.load(&args.model)?;
            // Streaming every layer can exhaust the connection deadline at 64 tokens.
            return serve_engine(args, engine, model_name, false, 8);
        }
    }
    let options = ribn_engine::Gemma4Options {
        model_name: args.model_name.clone(),
        max_requests: args.max_requests,
        max_output_tokens: args.max_output_tokens,
        max_tokens_per_step: args.max_tokens_per_step,
        max_model_len: args.max_model_len,
        max_concurrency: args.max_concurrency,
        prefill_cap_when_decoding: args.prefill_cap_when_decoding,
        quantize_fp8: args.quantize_fp8,
    };
    let model_name = options.model_id(std::path::Path::new(&args.model));
    let engine = options.load(&args.model)?;
    serve_engine(args, engine, model_name, true, 64)
}

#[cfg(all(target_os = "linux", feature = "cuda"))]
fn serve_qwen4(args: &ServeArgs, ple: &str) -> std::result::Result<(), CliError> {
    let mut options = ribn_engine::Qwen4Options::default();
    if let Some(name) = &args.model_name {
        options.model_name.clone_from(name);
    }
    options.max_concurrency = args.max_concurrency.unwrap_or(options.max_concurrency);
    options.prefix_checkpoint = args.prefix_checkpoint;
    options.max_model_len = args.max_model_len.unwrap_or(options.max_model_len);
    options.max_requests = args.max_requests.unwrap_or(options.max_requests);
    options.max_output_tokens = args.max_output_tokens;
    let model_name = options.model_name.clone();
    let engine = options.load(&args.model, ple)?;
    serve_engine(args, engine, model_name, false, 64)
}

#[cfg(any(target_os = "macos", all(target_os = "linux", feature = "cuda")))]
fn serve_engine(
    args: &ServeArgs,
    engine: ribn_engine::ServingEngine,
    model_name: String,
    message_routes: bool,
    default_tokens: u32,
) -> std::result::Result<(), CliError> {
    use std::sync::Arc;
    let runtime = tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()
        .map_err(|err| CliError(format!("cannot build tokio runtime: {err}")))?;
    runtime.block_on(async move {
        let state = Arc::new(ribn_server::AppState {
            message_routes,
            tokenizer: engine.tokenizer(),
            engine,
            model_name: model_name.clone(),
            default_max_tokens: args
                .max_output_tokens
                .unwrap_or(default_tokens)
                .min(default_tokens),
        });
        let bind = resolve_bind(&args.bind).await?;
        eprintln!("ribn: serving model {model_name} on {bind}");
        #[cfg(feature = "step-trace")]
        let trace_state = Arc::clone(&state);
        ribn_server::serve_tcp(
            state,
            bind,
            args.max_connections.unwrap_or(256),
            std::time::Duration::from_secs(args.connection_deadline_secs.unwrap_or(300)),
        )
        .await
        .map_err(|err| CliError(err.to_string()))?;
        #[cfg(feature = "step-trace")]
        {
            use std::io::Write;
            let trace = trace_state
                .engine
                .step_trace()
                .ok_or_else(|| CliError("missing step trace after drain".into()))?;
            let mut out = std::io::stdout().lock();
            serde_json::to_writer(&mut out, trace).map_err(|err| CliError(err.to_string()))?;
            out.flush().map_err(|err| CliError(err.to_string()))?;
        }
        Ok(())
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
        CliCommand::Help => {
            println!(
                "Usage: ribn <generate|serve|verify|doctor>
  generate Gemma 4 directory, Glimmer GGUF or Qwen4 pair (GGUF: Linux CUDA)
  verify   Fixed synthetic host checks (not a benchmark)
  doctor   Host inventory, not device qualification
  serve    Gemma 4 directory, Glimmer GGUF or Qwen4 pair (GGUF: Linux CUDA)

ribn generate MODEL [--ple-shard SECOND] --prompt TEXT [--max-tokens N] [--json]
  Literal greedy text, 64 new tokens by default. Context: Gemma 8192, GGUF 2048.
  Glimmer preloads weights with 18 GiB free, otherwise streams them (slow).
  --json reports token IDs, text, counts and finish reason instead of streaming.

ribn serve PATH [options]  (or --model PATH)
  --ple-shard PATH              Qwen4 second shard; supply first as model (1 or 2 lanes, 2048 default or 2112 indexed context, 32 per prompt)
  --model-name NAME             API model ID (default: directory name)
  --bind HOST:PORT              Loopback only (127.0.0.1:8080)
  --max-connections N           HTTP connections (256)
  --connection-deadline-secs N  Absolute connection lifetime (300)
  --max-requests N              Admitted through delivery (256)
  --max-concurrency N           Running sequences (Gemma: 4; Qwen4: 1, maximum 2; Glimmer: 1)
  --prefix-checkpoint N         Share one prefix within a trusted dense Qwen4 server (1 lane; 768 or 1024; default off)
  --max-model-len N             Prompt plus generation (Gemma: 8192; GGUF: 2048)
  --max-output-tokens N         Optional generation ceiling
  --max-tokens-per-step N       Combined token budget (1024)
  --prefill-cap-when-decoding N Optional mixed-step prefill limit
  --quantize-fp8                Experimental CUDA only; changes accuracy"
            );
            return ExitCode::SUCCESS;
        }
        CliCommand::Serve(args) => run_serve(&args),
        CliCommand::Generate(args) => generate::run(args),
        CliCommand::Verify => run_verify(),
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
    fn prefix_checkpoint_requires_single_dense_pair() {
        let mut flags = args(&["first", "--prefix-checkpoint", "768"]);
        assert!(parse_serve(&flags).is_err());
        flags.extend(args(&["--ple-shard", "second"]));
        assert_eq!(parse_serve(&flags).unwrap().prefix_checkpoint, Some(768));
        for (flag, value) in [("--max-concurrency", "2"), ("--max-model-len", "2112")] {
            let mut invalid = flags.clone();
            invalid.extend(args(&[flag, value]));
            assert!(parse_serve(&invalid).is_err());
        }
        flags[2] = "769".into();
        assert!(parse_serve(&flags).is_err());
    }

    #[test]
    fn packed_pair_limits_concurrency() {
        let mut flags = args(&["serve", "first", "--ple-shard", "second"]);
        assert_eq!(
            parse_serve(&flags[1..]).unwrap().ple_shard.as_deref(),
            Some("second")
        );
        flags.extend(args(&["--max-model-len", "2113"]));
        assert!(parse(&flags).is_err());
        *flags.last_mut().unwrap() = "2112".into();
        flags.extend(args(&["--max-concurrency", "2"]));
        assert_eq!(parse_serve(&flags[1..]).unwrap().max_concurrency, Some(2));
        *flags.last_mut().unwrap() = "3".into();
        assert!(parse(&flags).is_err());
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
        ]))
        .expect("valid serve");
        assert_eq!(
            command,
            CliCommand::Serve(Box::new(ServeArgs {
                bind: "0.0.0.0:9090".into(),
                model: "/tmp/model".into(),
                ple_shard: None,
                model_name: None,
                max_tokens_per_step: Some(1024),
                prefill_cap_when_decoding: None,
                max_concurrency: Some(32),
                prefix_checkpoint: None,
                max_requests: None,
                max_connections: None,
                max_output_tokens: None,
                connection_deadline_secs: None,
                max_model_len: Some(4096),
                quantize_fp8: false,
            }))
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
    fn missing_flag_values_exit_2() {
        assert!(parse(&args(&["serve", "--model"])).is_err());
    }
}
