//! Ordinary package loading for the Gemma 4 executors.

use crate::{GemmaProcessor, ProcessorLimits, TextConfig, TextError, TextOwner};
use engine_gemma4::{Gemma4Executor, Gemma4Source};
use ribn::driver::{Driver, DriverConfig};
use ribn::{Engine, GenerationExecutor};
use ribn_hf::LocalModelPackage;
use std::sync::Arc;

/// The selected Gemma 4 loader's byte counts, not process memory or peak usage.
#[derive(Clone, Copy, Debug)]
pub struct GemmaLoadReport {
    /// Materialized weights, excluding runtime buffers and driver overhead.
    pub model_bytes: u64,
    /// Present only for the native model-wide Metal path.
    pub metal_residency: Option<GemmaMetalResidency>,
}

/// Requested buffer lengths and page capacity on native model-wide Metal.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct GemmaMetalResidency {
    /// Total charged bytes, including the KV arena.
    pub buffer_bytes: u64,
    /// Charged KV arena bytes, independent of page occupancy.
    pub kv_bytes: u64,
    /// Maximum number of shared 16-token KV pages.
    pub kv_blocks: usize,
    /// Prepared and active sequence limit, independent of HTTP permits.
    pub max_sequences: usize,
}

#[cfg(feature = "cuda")]
const CUDA_POOL_BYTES: u64 = 20 << 30;
#[cfg(feature = "cuda")]
const CUDA_MAX_POSITIONS: usize = 4096;
#[cfg(feature = "cuda")]
// A 2 MiB BF16 attention-scratch ceiling; preparation charges only its chosen lane.
const CUDA_SCRATCH_ENTRIES: usize = 1 << 20;

#[cfg(all(feature = "metal", target_os = "macos"))]
#[derive(Clone, Copy, Default)]
pub(crate) struct NativeMetalLimits {
    pub max_sequences: Option<std::num::NonZeroUsize>,
    pub kv_blocks: Option<std::num::NonZeroU32>,
}

#[cfg(all(feature = "metal", target_os = "macos"))]
pub(crate) fn native_metal_config(
    quant: engine_gemma4::Gemma4MetalQuant,
    limits: NativeMetalLimits,
) -> engine_gemma4::Gemma4MetalModelWideConfig {
    let mut config = engine_gemma4::Gemma4MetalModelWideConfig {
        quant,
        ..engine_gemma4::Gemma4MetalModelWideConfig::default()
    };
    if let Some(blocks) = limits.kv_blocks {
        config.num_kv_blocks = blocks.get() as usize;
    }
    if let Some(sequences) = limits.max_sequences {
        config.max_sequences = sequences.get();
    }
    config
}

impl TextOwner {
    /// Load one unchanged Gemma 4 package with an explicit model-local FFN policy.
    ///
    /// Automatically uses the package's native weight precision (`Bf16` for BF16
    /// packages; native `Q4`/`Q8` for pre-quantized MLX affine group-64 packages).
    /// `Gemma4MetalFfn::Native` is the default policy. `ExperimentalGraph` opts
    /// into the bounded M3 Max/E4B lane; unsupported preparation rejects before
    /// weight loading. CLI/HTTP loading continues to choose native execution.
    ///
    /// # Errors
    /// Rejects invalid package assets, weight loading or Metal preparation, and
    /// text-owner assembly failures.
    #[cfg(all(feature = "metal", target_os = "macos"))]
    pub fn load_gemma(
        path: impl Into<std::path::PathBuf>,
        ffn: engine_gemma4::Gemma4MetalFfn,
    ) -> Result<(Self, GemmaLoadReport), TextError> {
        Self::load_gemma_metal(path, ffn, None, None, NativeMetalLimits::default())
    }

    /// Load one unchanged Gemma 4 package on Metal with an explicit FFN policy and
    /// weight quantization policy (`Bf16`, `Q8`, or `Q4` affine group-64).
    ///
    /// On a BF16 package, `Q8`/`Q4` performs streaming load-time quantization. On a
    /// pre-quantized affine group-64 package, `quant` must match the package's native
    /// precision or loading rejects explicitly. Quantized execution requires the
    /// model-wide `Native` path (`head_dim <= 512`) and fails explicitly instead of
    /// silently falling back to BF16.
    ///
    /// # Errors
    /// Rejects invalid package assets, unsupported quantization/FFN combinations,
    /// weight loading or Metal preparation failures, and text-owner assembly failures.
    #[cfg(all(feature = "metal", target_os = "macos"))]
    pub fn load_gemma_with_quant(
        path: impl Into<std::path::PathBuf>,
        ffn: engine_gemma4::Gemma4MetalFfn,
        quant: engine_gemma4::Gemma4MetalQuant,
    ) -> Result<(Self, GemmaLoadReport), TextError> {
        Self::load_gemma_metal(path, ffn, Some(quant), None, NativeMetalLimits::default())
    }

    /// Load Gemma 4 on native model-wide Metal under a caller-supplied
    /// resident buffer authority. Omit `quant` to use native package precision.
    ///
    /// # Errors
    /// Rejects unsupported shapes, incompatible package precision, insufficient
    /// authority, or preparation/assembly failure. Does not fall back.
    #[cfg(all(feature = "metal", target_os = "macos"))]
    pub fn load_gemma_with_resident_authority(
        path: impl Into<std::path::PathBuf>,
        quant: Option<engine_gemma4::Gemma4MetalQuant>,
        authority: &Arc<ribn_foundation::BytePool>,
    ) -> Result<(Self, GemmaLoadReport), TextError> {
        Self::load_gemma_metal(
            path,
            engine_gemma4::Gemma4MetalFfn::Native,
            quant,
            Some(authority),
            NativeMetalLimits::default(),
        )
    }

    #[cfg(all(feature = "metal", target_os = "macos"))]
    pub(crate) fn load_gemma_metal(
        path: impl Into<std::path::PathBuf>,
        ffn: engine_gemma4::Gemma4MetalFfn,
        requested_quant: Option<engine_gemma4::Gemma4MetalQuant>,
        authority: Option<&Arc<ribn_foundation::BytePool>>,
        limits: NativeMetalLimits,
    ) -> Result<(Self, GemmaLoadReport), TextError> {
        let package = LocalModelPackage::open(path).map_err(TextError::processor)?;
        let source = Gemma4Source::open(&package).map_err(TextError::processor)?;
        let quant =
            engine_gemma4::Gemma4MetalQuant::resolve_for_source(requested_quant, source.encoding())
                .map_err(TextError::processor)?;
        let model_bytes = u64::try_from(source.encoded_bytes()).map_err(TextError::processor)?;
        let modelwide_eligible = ffn == engine_gemma4::Gemma4MetalFfn::Native
            && source.config().layers().iter().all(|l| l.head_dim <= 512);
        if modelwide_eligible {
            use engine_gemma4::Gemma4MetalModelWide;
            let config = native_metal_config(quant, limits);
            let model = match authority {
                Some(pool) => {
                    Gemma4MetalModelWide::load_with_resident_authority(&source, config, pool)
                }
                None => Gemma4MetalModelWide::load(&source, config),
            }
            .map_err(TextError::processor)?;
            let report = GemmaLoadReport {
                model_bytes: model.weights_bytes(),
                metal_residency: Some(GemmaMetalResidency {
                    buffer_bytes: model.resident_bytes(),
                    kv_bytes: model.kv_resident_bytes(),
                    kv_blocks: model.kv_pool_total_blocks(),
                    max_sequences: config.max_sequences,
                }),
            };
            let executor = engine_gemma4::Gemma4MetalModelWideExecutor::new(model)
                .map_err(TextError::processor)?;
            return assemble_batched(&package, executor, report);
        }
        if authority.is_some() || limits.kv_blocks.is_some() || limits.max_sequences.is_some() {
            return Err(TextError::InvalidInput(
                "sequence, resident buffer and KV block controls require native model-wide Gemma Metal (head_dim <= 512)",
            ));
        }
        if quant != engine_gemma4::Gemma4MetalQuant::Bf16 {
            return Err(TextError::InvalidInput(
                "quantized Metal execution requires Gemma4MetalFfn::Native and head_dim <= 512",
            ));
        }
        let model = Arc::new(
            engine_gemma4::Gemma4MetalModel::load(&source, ffn).map_err(TextError::processor)?,
        );
        let executor = Gemma4Executor::metal(model).map_err(TextError::processor)?;
        assemble(&package, executor, model_bytes)
    }

    /// Load one unchanged Gemma 4 package on the default CUDA device.
    ///
    /// The device cache is bounded to 4K positions and a 20 GiB shared pool;
    /// longer requests reject at admission. This is the experimental greedy path.
    /// Model-wide execution is selected only within its measured device and
    /// configuration scope; other configurations retain serial execution.
    ///
    /// # Errors
    /// Rejects invalid package assets, CUDA device preparation, weight upload or
    /// text-owner assembly failures.
    #[cfg(feature = "cuda")]
    pub fn load_gemma_cuda(
        path: impl Into<std::path::PathBuf>,
    ) -> Result<(Self, GemmaLoadReport), TextError> {
        let package = LocalModelPackage::open(path).map_err(TextError::processor)?;
        let source = Gemma4Source::open(&package).map_err(TextError::processor)?;
        let model_bytes = u64::try_from(source.encoded_bytes()).map_err(TextError::processor)?;
        let context = cudarc::driver::CudaContext::new(0).map_err(TextError::processor)?;
        let device = context.name().map_err(TextError::processor)?;
        let pool = ribn_foundation::BytePool::new(CUDA_POOL_BYTES).shared();
        if engine_gemma4::Gemma4CudaModelWide::matches_qualification_scope(
            source.config(),
            &device,
            CUDA_MAX_POSITIONS,
        ) {
            // Selection precedes construction. A selected backend's owning load
            // error must propagate, not trigger a second serial weight upload.
            let model = engine_gemma4::Gemma4CudaModelWide::load(
                &source,
                &context,
                &pool,
                CUDA_MAX_POSITIONS,
                CUDA_SCRATCH_ENTRIES,
            )
            .map_err(TextError::processor)?;
            let executor =
                engine_gemma4::Gemma4CudaExecutor::new(model).map_err(TextError::processor)?;
            return assemble(&package, executor, model_bytes);
        }
        let stream = context.new_stream().map_err(TextError::processor)?;
        let model = engine_gemma4::Gemma4CudaModel::load(
            &source,
            stream,
            &pool,
            CUDA_MAX_POSITIONS,
            CUDA_SCRATCH_ENTRIES,
        )
        .map_err(TextError::processor)?;
        let model = Arc::new(std::sync::Mutex::new(model));
        let executor = Gemma4Executor::cuda(&model).map_err(TextError::processor)?;
        assemble(&package, executor, model_bytes)
    }
}

#[cfg(all(feature = "metal", target_os = "macos"))]
fn assemble_batched<E>(
    package: &LocalModelPackage,
    executor: E,
    report: GemmaLoadReport,
) -> Result<(TextOwner, GemmaLoadReport), TextError>
where
    E: GenerationExecutor + 'static,
{
    let limits = executor.info().limits;
    let config = ribn::EngineConfig {
        max_active_requests: limits.max_sequences,
        max_queued_requests: 64,
        max_buffered_events: 2048,
        max_events_per_request: 64,
        ..ribn::EngineConfig::default()
    };
    let policy = ribn::SchedulePolicy {
        max_batch_tokens: limits.max_batch_tokens.min(512),
        prefill_chunk_tokens: limits.max_batch_tokens.min(512),
        prefill_scheduling: ribn::PrefillScheduling::Mixed,
        decode_tokens: 1,
        max_decode_only_steps: 8,
    };
    let engine = Engine::new(executor, config, policy).map_err(TextError::Engine)?;
    let driver = DriverConfig::for_engine(&engine);
    let (shutdown, handle) = Driver::spawn(engine, driver).map_err(TextError::Owner)?;
    let processor = Arc::new(
        GemmaProcessor::open(package, ProcessorLimits::default()).map_err(TextError::processor)?,
    );
    let owner = TextOwner::new(processor, shutdown, handle, TextConfig::default())?;
    Ok((owner, report))
}

fn assemble<E>(
    package: &LocalModelPackage,
    executor: E,
    model_bytes: u64,
) -> Result<(TextOwner, GemmaLoadReport), TextError>
where
    E: GenerationExecutor + 'static,
{
    let engine = Engine::with_defaults(executor).map_err(TextError::Engine)?;
    let driver = DriverConfig::for_engine(&engine);
    let (shutdown, handle) = Driver::spawn(engine, driver).map_err(TextError::Owner)?;
    let processor = Arc::new(
        GemmaProcessor::open(package, ProcessorLimits::default()).map_err(TextError::processor)?,
    );
    let owner = TextOwner::new(processor, shutdown, handle, TextConfig::default())?;
    Ok((
        owner,
        GemmaLoadReport {
            model_bytes,
            metal_residency: None,
        },
    ))
}
