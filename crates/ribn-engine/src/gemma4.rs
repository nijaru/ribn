use super::{EngineOptions, ServingEngine};
use ribn_core::{
    MemoryRegionId, PAGE_SIZE_64K, PageArena, RibnError, SafeTensorsProvider, SchedulerConfig,
};
use ribn_models::{Gemma4Architecture, GpuBackend};
use std::{path::Path, sync::Arc, time::Instant};
mod tokenizer;

struct PhaseTimer {
    enabled: bool,
    last: Instant,
}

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

fn build_runner(
    prepared: &ribn_models::PreparedModel,
    provider: ribn_core::SafeTensorsProvider,
    quantize_fp8: bool,
    timer: &mut PhaseTimer,
) -> ribn_core::Result<Box<dyn ribn_core::ModelRunner + Send>> {
    #[cfg(all(target_os = "linux", feature = "cuda"))]
    let runner = ribn_cuda::CudaModelRunner::new_streaming(
        &prepared.architecture,
        &prepared.plan,
        &provider,
        &prepared.tensors,
        prepared.scratch_bytes,
        prepared.kv_pages,
        quantize_fp8,
    )?;
    #[cfg(target_os = "macos")]
    let runner = {
        use ribn_core::{ResidencyClass, WeightStore};
        if quantize_fp8 {
            return Err(RibnError::Execution("--quantize-fp8 requires CUDA".into()));
        }
        let store = WeightStore::load_from_provider_filtered(
            provider,
            |_| ResidencyClass::PinnedDevice,
            &prepared.tensors,
        )?;
        timer.mark("weight load (host)");
        ribn_metal::MetalModelRunner::new(
            &prepared.architecture,
            &prepared.plan,
            store,
            prepared.scratch_bytes,
            prepared.kv_pages,
        )?
    };
    // CUDA streams from borrowed descriptors; close them after the upload
    // workers join. Metal transferred ownership to the placement loader.
    #[cfg(all(target_os = "linux", feature = "cuda"))]
    drop(provider);
    timer.mark("runner bind + H2D");
    Ok(Box::new(runner))
}

/// Gemma 4 text inference from a single-file `SafeTensors` checkpoint.
/// Unset limits use the serving defaults.
#[derive(Debug, Default, Clone)]
pub struct Gemma4Options {
    pub model_name: Option<String>,
    pub max_requests: Option<usize>,
    pub max_output_tokens: Option<u32>,
    pub max_tokens_per_step: Option<usize>,
    pub max_model_len: Option<u32>,
    pub max_concurrency: Option<usize>,
    pub prefill_cap_when_decoding: Option<usize>,
    pub quantize_fp8: bool,
}
impl Gemma4Options {
    #[must_use]
    pub fn model_id(&self, model_dir: &Path) -> String {
        self.model_name.clone().unwrap_or_else(|| {
            model_dir
                .file_name()
                .map_or_else(|| "model".to_owned(), |n| n.to_string_lossy().into_owned())
        })
    }
    /// Blocks through checkpoint preparation, device upload and worker startup.
    pub fn load(&self, dir: impl AsRef<Path>) -> ribn_core::Result<ServingEngine> {
        let model_dir = dir.as_ref();
        let mut timer = PhaseTimer::new();

        for required in ["config.json", "model.safetensors", "tokenizer.json"] {
            let path = model_dir.join(required);
            if !path.is_file() {
                return Err(RibnError::Execution(format!(
                    "--model {} is missing {required} (expected a checkpoint directory)",
                    model_dir.display()
                )));
            }
        }
        let cfg_text = std::fs::read_to_string(model_dir.join("config.json"))
            .map_err(|err| RibnError::Execution(format!("cannot read config.json: {err}")))?;
        let cfg: serde_json::Value = serde_json::from_str(&cfg_text)
            .map_err(|err| RibnError::Execution(format!("invalid config.json: {err}")))?;
        let provider = SafeTensorsProvider::open_files(&[model_dir.join("model.safetensors")])?;
        timer.mark("provider open");
        let defaults = SchedulerConfig::default();
        let scheduler_config = SchedulerConfig {
            // Default step budget 1024 (Gate 0 evidence: vs 256, c32 TTFT p50
            // 1313->266 ms and throughput 16.2->22.8 req/s with quality intact;
            // 2048 showed no further gain). Scratch is sized from this value.
            max_tokens_per_step: self.max_tokens_per_step.unwrap_or(1024),
            prefill_cap_when_decoding: self.prefill_cap_when_decoding.unwrap_or(0),
            max_concurrency: self.max_concurrency.unwrap_or(4),
            max_model_len: self.max_model_len.unwrap_or(defaults.max_model_len),
            ..defaults
        };

        #[cfg(target_os = "macos")]
        let backend = GpuBackend::Metal;
        #[cfg(all(target_os = "linux", feature = "cuda"))]
        let backend = GpuBackend::Cuda;
        let prepared =
            Gemma4Architecture::default().prepare(&cfg, &provider, &scheduler_config, backend)?;
        let kv_pages = prepared.kv_pages;
        let arena = PageArena::new(MemoryRegionId(0), PAGE_SIZE_64K, kv_pages)?;
        // Tokenizer parsing is pure CPU work; run it on a side thread so it
        // overlaps runner construction (streaming reads/uploads) below.
        let tokenizer_path = model_dir.join("tokenizer.json");
        let tokenizer_thread =
            std::thread::spawn(move || tokenizer::HfTokenizerBridge::load(&tokenizer_path));

        let runner = build_runner(&prepared, provider, self.quantize_fp8, &mut timer)?;
        let tokenizer: Arc<dyn ribn_core::TokenizerBridge> = Arc::new(
            tokenizer_thread
                .join()
                .map_err(|_| RibnError::Execution("tokenizer load thread panicked".into()))??,
        );
        timer.mark("tokenizer");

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
        ServingEngine::new(
            EngineOptions {
                max_requests: self.max_requests.unwrap_or(256),
                max_output_tokens: self.max_output_tokens,
                scheduler_config,
                arena,
                tokenizer,
                grammar_factory,
                grammar_masks: None,
                model_name: self.model_id(model_dir),
                model_fingerprint: model_snapshot_fingerprint(model_dir),
            },
            runner,
        )
    }
}
