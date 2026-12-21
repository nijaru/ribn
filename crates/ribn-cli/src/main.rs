#![forbid(unsafe_code)]

//! Thin `ribn` CLI: strict hand-rolled argument parsing (any unrecognized flag exits 2) with
//! `generate`, `serve`, `verify`, and `doctor` subcommands.

mod generate;

use std::fmt;
use std::process::{Command, ExitCode};

#[cfg(any(target_os = "macos", all(target_os = "linux", feature = "cuda")))]
use std::time::Instant;

#[cfg(any(target_os = "macos", all(target_os = "linux", feature = "cuda")))]
mod tokenizer;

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
    match Command::new("nvidia-smi").arg("--query-gpu=name").output() {
        Ok(output) if output.status.success() => {
            let names = String::from_utf8_lossy(&output.stdout).trim().to_owned();
            println!("nvidia-smi: detected ({names})");
        }
        _ => println!("cuda: not detected (nvidia-smi unavailable)"),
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

#[cfg(any(target_os = "macos", all(target_os = "linux", feature = "cuda")))]
fn build_runner(
    prepared: &ribn_models::PreparedModel,
    provider: ribn_core::SafeTensorsProvider,
    quantize_fp8: bool,
    timer: &mut PhaseTimer,
) -> std::result::Result<Box<dyn ribn_core::ModelRunner + Send>, CliError> {
    fn cli<T>(result: ribn_core::Result<T>) -> std::result::Result<T, CliError> {
        result.map_err(|err| CliError(err.to_string()))
    }
    #[cfg(all(target_os = "linux", feature = "cuda"))]
    let runner = cli(ribn_cuda::CudaModelRunner::new_streaming(
        &prepared.architecture,
        &prepared.plan,
        &provider,
        &prepared.tensors,
        prepared.scratch_bytes,
        prepared.kv_pages,
        quantize_fp8,
    ))?;
    #[cfg(target_os = "macos")]
    let runner = {
        use ribn_core::{ResidencyClass, WeightStore};
        if quantize_fp8 {
            return Err(CliError("--quantize-fp8 requires CUDA".into()));
        }
        let store = cli(WeightStore::load_from_provider_filtered(
            provider,
            |_| ResidencyClass::PinnedDevice,
            &prepared.tensors,
        ))?;
        timer.mark("weight load (host)");
        cli(ribn_metal::MetalModelRunner::new(
            &prepared.architecture,
            &prepared.plan,
            store,
            prepared.scratch_bytes,
            prepared.kv_pages,
        ))?
    };
    // CUDA streams from borrowed descriptors; close them after the upload
    // workers join. Metal transferred ownership to the placement loader.
    #[cfg(all(target_os = "linux", feature = "cuda"))]
    drop(provider);
    timer.mark("runner bind + H2D");
    Ok(Box::new(runner))
}

#[cfg(any(target_os = "macos", all(target_os = "linux", feature = "cuda")))]
fn serve_impl(args: &ServeArgs) -> std::result::Result<(), CliError> {
    use std::sync::Arc;

    use ribn_core::SafeTensorsProvider;
    use ribn_engine::{EngineOptions, ServingEngine};
    use ribn_models::{Gemma4Architecture, GpuBackend};

    fn cli<T>(result: ribn_core::Result<T>) -> std::result::Result<T, CliError> {
        result.map_err(|err| CliError(err.to_string()))
    }

    if let Some(ple) = &args.ple_shard {
        #[cfg(target_os = "macos")]
        return Err(CliError(format!(
            "packed Qwen4 (--ple-shard {ple}) requires Linux CUDA"
        )));
        #[cfg(all(target_os = "linux", feature = "cuda"))]
        return serve_qwen4(args, ple);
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
    let defaults = SchedulerConfig::default();
    let scheduler_config = SchedulerConfig {
        // Default step budget 1024 (Gate 0 evidence: vs 256, c32 TTFT p50
        // 1313->266 ms and throughput 16.2->22.8 req/s with quality intact;
        // 2048 showed no further gain). Scratch is sized from this value.
        max_tokens_per_step: args.max_tokens_per_step.unwrap_or(1024),
        prefill_cap_when_decoding: args.prefill_cap_when_decoding.unwrap_or(0),
        max_concurrency: args.max_concurrency.unwrap_or(4),
        max_model_len: args.max_model_len.unwrap_or(defaults.max_model_len),
        ..defaults
    };

    #[cfg(target_os = "macos")]
    let backend = GpuBackend::Metal;
    #[cfg(all(target_os = "linux", feature = "cuda"))]
    let backend = GpuBackend::Cuda;
    let prepared =
        cli(Gemma4Architecture::default().prepare(&cfg, &provider, &scheduler_config, backend))?;
    let kv_pages = prepared.kv_pages;
    let arena = cli(PageArena::new(MemoryRegionId(0), PAGE_SIZE_64K, kv_pages))?;
    // Tokenizer parsing is pure CPU work; run it on a side thread so it
    // overlaps runner construction (streaming reads/uploads) below.
    let tokenizer_path = model_dir.join("tokenizer.json");
    let tokenizer_thread =
        std::thread::spawn(move || tokenizer::HfTokenizerBridge::load(&tokenizer_path));

    let runner = build_runner(&prepared, provider, args.quantize_fp8, &mut timer)?;
    let tokenizer: Arc<dyn ribn_core::TokenizerBridge> = Arc::new(cli(tokenizer_thread
        .join()
        .map_err(|_| CliError("tokenizer load thread panicked".into()))?)?);
    timer.mark("tokenizer");
    let model_name = args.model_name.clone().unwrap_or_else(|| {
        model_dir
            .file_name()
            .map_or_else(|| "model".to_owned(), |n| n.to_string_lossy().into_owned())
    });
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
    let engine = cli(ServingEngine::new(
        EngineOptions {
            max_requests: args.max_requests.unwrap_or(256),
            max_output_tokens: args.max_output_tokens,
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
    serve_engine(args, engine, tokenizer, model_name, true)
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
    let tokenizer = engine.tokenizer();
    serve_engine(args, engine, tokenizer, model_name, false)
}

#[cfg(any(target_os = "macos", all(target_os = "linux", feature = "cuda")))]
fn serve_engine(
    args: &ServeArgs,
    engine: ribn_engine::ServingEngine,
    tokenizer: std::sync::Arc<dyn ribn_core::TokenizerBridge>,
    model_name: String,
    message_routes: bool,
) -> std::result::Result<(), CliError> {
    use std::sync::Arc;
    let runtime = tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()
        .map_err(|err| CliError(format!("cannot build tokio runtime: {err}")))?;
    runtime.block_on(async move {
        let state = Arc::new(ribn_server::AppState {
            message_routes,
            engine,
            tokenizer,
            model_name: model_name.clone(),
            default_max_tokens: args.max_output_tokens.unwrap_or(64).min(64),
        });
        let bind = resolve_bind(&args.bind).await?;
        eprintln!("ribn: serving model {model_name} on {bind}");
        ribn_server::serve_tcp(
            state,
            bind,
            args.max_connections.unwrap_or(256),
            std::time::Duration::from_secs(args.connection_deadline_secs.unwrap_or(300)),
        )
        .await
        .map_err(|err| CliError(err.to_string()))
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
  generate Local packed Qwen4 completion without a server (Linux CUDA)
  verify   Fixed synthetic host checks (not a benchmark)
  doctor   Host inventory, not device qualification
  serve    Gemma 4 directory or packed Qwen4 GGUF pair (Linux CUDA only for Qwen4)

ribn generate FIRST --ple-shard SECOND --prompt TEXT [--max-tokens N] [--json]
  Literal greedy text, 64 new tokens by default, 2048 including prompt.
  --json reports token IDs, text, counts and finish reason instead of streaming.

ribn serve PATH [options]  (or --model PATH)
  --ple-shard PATH              Qwen4 second shard; supply first as model (1 or 2 lanes, 2048 default or 2112 indexed context, 32 per prompt)
  --model-name NAME             API model ID (default: directory name)
  --bind HOST:PORT              Loopback only (127.0.0.1:8080)
  --max-connections N           HTTP connections (256)
  --connection-deadline-secs N  Absolute connection lifetime (300)
  --max-requests N              Admitted through delivery (256)
  --max-concurrency N           Running sequences (Gemma: 4; Qwen4: 1, maximum 2)
  --prefix-checkpoint N         Share one prefix within a trusted dense Qwen4 server (1 lane; 768 or 1024; default off)
  --max-model-len N             Prompt plus generation (8192)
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
