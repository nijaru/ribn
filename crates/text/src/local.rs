//! Local artifact dispatch for ordinary text generation and serving.

use std::num::{NonZeroU32, NonZeroU64};

/// An explicit Gemma weight-precision override. Omit it to use the package's
/// native precision. The model loader validates the supported representations.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum WeightPrecision {
    Bf16,
    Q8,
    Q4,
}

/// Overrides accepted by the ordinary local loader. An explicit setting that
/// the selected model/backend does not support is rejected, even if it equals
/// that loader's default.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct LocalModelOptions {
    /// Qwen CUDA device ordinal.
    pub device: Option<u16>,
    /// Qwen prepared context capacity (tokens).
    pub context_tokens: Option<u32>,
    /// Prepared and active sequence capacity for Qwen CUDA or native Gemma Metal.
    pub max_sequences: Option<usize>,
    /// Opt into experimental 16-token prefill on Qwen CUDA.
    pub experimental_wide_prefill: bool,
    /// Gemma weight precision override.
    pub quantize: Option<WeightPrecision>,
    /// Upper limit on native Gemma Metal's requested resident buffer lengths.
    pub max_resident_bytes: Option<NonZeroU64>,
    /// Fixed number of shared 16-token KV pages on native Gemma Metal.
    pub metal_kv_blocks: Option<NonZeroU32>,
}

#[cfg(any(feature = "cuda", all(feature = "metal", target_os = "macos")))]
mod dispatch {
    use std::{fs, path::PathBuf, sync::Arc};

    #[cfg(all(feature = "metal", target_os = "macos"))]
    use super::NonZeroU64;
    use super::{LocalModelOptions, WeightPrecision};
    #[cfg(all(feature = "metal", target_os = "macos"))]
    use crate::gemma_load::NativeMetalLimits;
    use crate::{GemmaLoadReport, TextError, TextOwner};

    /// What the selected loader measured during preparation. These values are
    /// not interchangeable or process-resident/peak memory measurements.
    #[derive(Clone, Copy, Debug)]
    pub enum LocalModelReport {
        Qwen {
            max_sequences: usize,
            reserved_sequence_bytes: u64,
            free_after_preparation_bytes: u64,
        },
        Gemma(GemmaLoadReport),
    }

    /// An ordinary compatible loader selected without opening weights or
    /// initializing a device. This is not a validated executable snapshot.
    pub struct LocalModelLoad {
        path: PathBuf,
        backend: Backend,
    }

    enum Backend {
        #[cfg(feature = "cuda")]
        Qwen(crate::QwenCudaLoadOptions),
        #[cfg(all(feature = "metal", target_os = "macos"))]
        GemmaMetal {
            quant: Option<engine_gemma4::Gemma4MetalQuant>,
            max_resident_bytes: Option<NonZeroU64>,
            limits: NativeMetalLimits,
        },
        #[cfg(all(feature = "cuda", not(all(feature = "metal", target_os = "macos"))))]
        GemmaCuda,
    }

    impl LocalModelLoad {
        /// Select by local artifact form, not by filename or CLI command. A
        /// regular file selects Qwen GGUF/CUDA; a package directory selects
        /// Gemma Metal on macOS builds with Metal, otherwise Gemma CUDA. The
        /// selected model loader checks the actual format and architecture.
        ///
        /// # Errors
        /// Rejects unavailable paths, non-file/directory paths, and options
        /// or build features incompatible with the selected loader.
        pub fn resolve(
            path: impl Into<PathBuf>,
            options: LocalModelOptions,
        ) -> Result<Self, TextError> {
            let path: PathBuf = path.into();
            let metadata = fs::metadata(&path).map_err(|source| TextError::ModelPath {
                path: path.clone(),
                source: Arc::new(source),
            })?;
            let backend = if metadata.is_file() {
                qwen(options)?
            } else if metadata.is_dir() {
                gemma(options)?
            } else {
                return Err(TextError::InvalidInput(
                    "model artifact must be a regular GGUF file or a package directory",
                ));
            };
            Ok(Self { path, backend })
        }

        /// Label of the selected loader, before model validation or device work.
        #[must_use]
        pub const fn backend_name(&self) -> &'static str {
            match self.backend {
                #[cfg(feature = "cuda")]
                Backend::Qwen(_) => "Qwen CUDA",
                #[cfg(all(feature = "metal", target_os = "macos"))]
                Backend::GemmaMetal { .. } => "Gemma 4 Metal",
                #[cfg(all(feature = "cuda", not(all(feature = "metal", target_os = "macos"))))]
                Backend::GemmaCuda => "Gemma 4 CUDA",
            }
        }

        /// Calculate the native Gemma Metal layout without opening a device,
        /// reading weight payloads or assembling a tokenizer/owner.
        ///
        /// # Errors
        /// Rejects other backends, packages not eligible for native model-wide
        /// Metal, invalid layouts and plans beyond an explicitly supplied cap.
        #[cfg(all(feature = "metal", target_os = "macos"))]
        pub fn plan_metal(&self) -> Result<engine_gemma4::Gemma4MetalLayoutReport, TextError> {
            use engine_gemma4::{Gemma4MetalModelWide, Gemma4MetalQuant, Gemma4Source};
            let (quant, max_resident_bytes, limits) = match self.backend {
                Backend::GemmaMetal {
                    quant,
                    max_resident_bytes,
                    limits,
                } => (quant, max_resident_bytes, limits),
                #[cfg(feature = "cuda")]
                Backend::Qwen(_) => {
                    return Err(TextError::InvalidInput(
                        "layout planning requires a Gemma Metal package",
                    ));
                }
            };
            let package =
                ribn_hf::LocalModelPackage::open(&self.path).map_err(TextError::processor)?;
            let source = Gemma4Source::open(&package).map_err(TextError::processor)?;
            let quant = Gemma4MetalQuant::resolve_for_source(quant, source.encoding())
                .map_err(TextError::processor)?;
            let report = Gemma4MetalModelWide::plan_layout(
                &source,
                crate::gemma_load::native_metal_config(quant, limits),
            )
            .map_err(TextError::processor)?;
            if let Some(cap) = max_resident_bytes
                && report.resident_bytes > cap.get()
            {
                return Err(TextError::processor(
                    ribn_foundation::ReserveError::TooLarge {
                        requested: report.resident_bytes,
                        capacity: cap.get(),
                    },
                ));
            }
            Ok(report)
        }

        /// Prepare the selected device and start the one owning text runtime.
        /// A preparation failure never triggers another backend or a second
        /// load of the artifact.
        ///
        /// # Errors
        /// Propagates model validation, device preparation, and owner errors.
        pub fn load(self) -> Result<(TextOwner, LocalModelReport), TextError> {
            match self.backend {
                #[cfg(feature = "cuda")]
                Backend::Qwen(options) => {
                    let (owner, report) = TextOwner::load_qwen_cuda(self.path, options)?;
                    Ok((
                        owner,
                        LocalModelReport::Qwen {
                            max_sequences: options.max_sequences,
                            reserved_sequence_bytes: report.reserved_sequence_bytes,
                            free_after_preparation_bytes: report.free_after_preparation_bytes,
                        },
                    ))
                }
                #[cfg(all(feature = "metal", target_os = "macos"))]
                Backend::GemmaMetal {
                    quant,
                    max_resident_bytes,
                    limits,
                } => {
                    let authority = max_resident_bytes
                        .map(|limit| ribn_foundation::BytePool::new(limit.get()).shared());
                    let (owner, report) = TextOwner::load_gemma_metal(
                        self.path,
                        engine_gemma4::Gemma4MetalFfn::Native,
                        quant,
                        authority.as_ref(),
                        limits,
                    )?;
                    Ok((owner, LocalModelReport::Gemma(report)))
                }
                #[cfg(all(feature = "cuda", not(all(feature = "metal", target_os = "macos"))))]
                Backend::GemmaCuda => {
                    let (owner, report) = TextOwner::load_gemma_cuda(self.path)?;
                    Ok((owner, LocalModelReport::Gemma(report)))
                }
            }
        }
    }

    fn reject_metal_controls(options: LocalModelOptions) -> Result<(), TextError> {
        if options.max_resident_bytes.is_some() {
            return Err(TextError::InvalidInput(
                "--max-resident-bytes is supported only for native Gemma Metal packages",
            ));
        }
        if options.metal_kv_blocks.is_some() {
            return Err(TextError::InvalidInput(
                "--kv-blocks is supported only for native Gemma Metal packages",
            ));
        }
        Ok(())
    }

    fn qwen(options: LocalModelOptions) -> Result<Backend, TextError> {
        reject_metal_controls(options)?;
        if options.quantize.is_some() {
            return Err(TextError::InvalidInput(
                "--quantize is not supported for GGUF files; use the artifact's existing encoding",
            ));
        }
        if options.context_tokens == Some(0) || options.max_sequences == Some(0) {
            return Err(TextError::InvalidInput(
                "Qwen context and sequence limits must be nonzero",
            ));
        }
        #[cfg(feature = "cuda")]
        {
            let defaults = crate::QwenCudaLoadOptions::default();
            Ok(Backend::Qwen(crate::QwenCudaLoadOptions {
                device: options.device.unwrap_or(defaults.device),
                context_tokens: options.context_tokens.unwrap_or(defaults.context_tokens),
                max_sequences: options.max_sequences.unwrap_or(defaults.max_sequences),
                prefill_chunk_members: if options.experimental_wide_prefill {
                    Some(16)
                } else {
                    defaults.prefill_chunk_members
                },
                ..defaults
            }))
        }
        #[cfg(not(feature = "cuda"))]
        Err(TextError::InvalidInput(
            "Qwen GGUF loading requires --features cuda",
        ))
    }

    fn gemma(options: LocalModelOptions) -> Result<Backend, TextError> {
        if options.experimental_wide_prefill {
            return Err(TextError::InvalidInput(
                "--experimental-wide-prefill is not supported for Gemma packages",
            ));
        }
        if options.device.is_some() {
            return Err(TextError::InvalidInput(
                "--device is not supported for Gemma packages",
            ));
        }
        if options.context_tokens.is_some() {
            return Err(TextError::InvalidInput(
                "--context-length is not supported for Gemma packages",
            ));
        }
        #[cfg(all(feature = "metal", target_os = "macos"))]
        {
            use engine_gemma4::{DEFAULT_METAL_MAX_SEQUENCES, Gemma4MetalQuant as Quant};
            let max_sequences = options
                .max_sequences
                .map(|value| {
                    std::num::NonZeroUsize::new(value)
                        .filter(|count| count.get() <= DEFAULT_METAL_MAX_SEQUENCES)
                        .ok_or(TextError::InvalidInput(
                            "--max-sequences must be in 1..=16 for Gemma Metal",
                        ))
                })
                .transpose()?;
            Ok(Backend::GemmaMetal {
                quant: options.quantize.map(|q| match q {
                    WeightPrecision::Bf16 => Quant::Bf16,
                    WeightPrecision::Q8 => Quant::Q8,
                    WeightPrecision::Q4 => Quant::Q4,
                }),
                max_resident_bytes: options.max_resident_bytes,
                limits: NativeMetalLimits {
                    max_sequences,
                    kv_blocks: options.metal_kv_blocks,
                },
            })
        }
        #[cfg(all(feature = "cuda", not(all(feature = "metal", target_os = "macos"))))]
        {
            reject_metal_controls(options)?;
            if options.max_sequences.is_some() {
                return Err(TextError::InvalidInput(
                    "--max-sequences is not supported for Gemma CUDA packages",
                ));
            }
            if matches!(
                options.quantize,
                Some(WeightPrecision::Q4 | WeightPrecision::Q8)
            ) {
                return Err(TextError::InvalidInput(
                    "--quantize q8/q4 is currently supported only on Metal",
                ));
            }
            Ok(Backend::GemmaCuda)
        }
    }
}

#[cfg(any(feature = "cuda", all(feature = "metal", target_os = "macos")))]
pub use dispatch::{LocalModelLoad, LocalModelReport};
