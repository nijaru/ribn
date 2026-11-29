//! Full-model weight staging for the pinned Qwen3.8-27B GGUF artifact.
//!
//! Stages bounded F32 streams and native quantized payloads in a
//! `CudaWeightStore`, with a byte-budget preflight and one GEMV kernel
//! per encountered quantized value type. Format adapters own decoding and
//! encoded ranges; the backend does not depend on engine-gguf.

use std::io::Read;
use std::sync::Arc;

use cudarc::driver::{CudaContext, CudaSlice, CudaStream};

use crate::cuda::{
    CudaF32Weight, CudaQuantizedWeight, CudaWeightError, CudaWeightStore, encoded_weight_bytes,
    f32_weight_bytes,
};
use crate::quantized::{
    CudaIq3SGemv, CudaIq4NlGemv, CudaIq4XsGemv, CudaQ3KGemv, CudaQ4KGemv, CudaQ5KGemv, CudaQ6KGemv,
    CudaQ8_0Gemv, CudaQuantizedKernelError,
};
use ribn_foundation::{F32BlockStream, WeightTensorSpec};

/// Errors returned while staging the full model onto the device.
#[derive(Debug)]
pub enum CudaWeightStagingError {
    Weight(CudaWeightError),
    Kernel(CudaQuantizedKernelError),
    /// A required tensor is missing from the source.
    MissingTensor(String),
    /// The staging set's total byte count does not fit in u64.
    TotalByteLengthOverflow,
    /// The staged weights exceed the caller-supplied device byte budget.
    BudgetExceeded {
        required_bytes: u64,
        budget_bytes: u64,
    },
}

impl std::fmt::Display for CudaWeightStagingError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Weight(error) => write!(f, "weight staging error: {error}"),
            Self::Kernel(error) => write!(f, "quantized kernel error: {error}"),
            Self::MissingTensor(name) => write!(f, "required tensor {name:?} is missing"),
            Self::TotalByteLengthOverflow => {
                f.write_str("total staged weight byte length overflowed")
            }
            Self::BudgetExceeded {
                required_bytes,
                budget_bytes,
            } => write!(
                f,
                "staged weights need {required_bytes} bytes, exceeding the {budget_bytes}-byte device budget"
            ),
        }
    }
}

impl std::error::Error for CudaWeightStagingError {}

impl From<CudaWeightError> for CudaWeightStagingError {
    fn from(error: CudaWeightError) -> Self {
        Self::Weight(error)
    }
}

impl From<CudaQuantizedKernelError> for CudaWeightStagingError {
    fn from(error: CudaQuantizedKernelError) -> Self {
        Self::Kernel(error)
    }
}

/// One tensor to stage. The selected representation owns its metadata:
/// F32 has only the stream's spec; encoded has only the bounded reader and
/// its upload metadata. Choosing one cannot retain a conflicting source.
pub struct StagedTensorSource<'a>(Source<'a>);

enum Source<'a> {
    F32(Box<dyn F32BlockStream<Error = String> + 'a>),
    Encoded {
        spec: WeightTensorSpec,
        value_type: u32,
        encoded_bytes: u64,
        reader: Box<dyn Read + 'a>,
    },
}

impl<'a> StagedTensorSource<'a> {
    /// Stage canonical F32 blocks using the stream's own descriptor.
    #[must_use]
    pub fn f32<S>(stream: S) -> Self
    where
        S: F32BlockStream + 'a,
        S::Error: std::fmt::Display,
    {
        Self(Source::F32(Box::new(ErasedF32Stream(stream))))
    }

    /// Stage the declared byte range unchanged. The format adapter supplies
    /// the bounded reader, its exact length, and its quantized value type.
    #[must_use]
    pub fn encoded(
        spec: WeightTensorSpec,
        value_type: u32,
        encoded_bytes: u64,
        reader: impl Read + 'a,
    ) -> Self {
        Self(Source::Encoded {
            spec,
            value_type,
            encoded_bytes,
            reader: Box::new(reader),
        })
    }
}

type GemvLoader =
    fn(&Arc<CudaContext>, Arc<CudaStream>) -> Result<QwenGemvKernel, CudaQuantizedKernelError>;

/// Preflight payload sizes and select one loader per quant family, in
/// first-use order. This must not consume any payload or touch CUDA.
fn plan_staging(
    tensors: &[StagedTensorSource<'_>],
    budget_bytes: u64,
) -> Result<Vec<(u32, GemvLoader)>, CudaWeightStagingError> {
    let mut required_bytes = 0_u64;
    let mut loaders = Vec::new();
    for StagedTensorSource(source) in tensors {
        let bytes = match source {
            Source::F32(blocks) => {
                // f32_weight_bytes checks the u64 spec size before converting to usize.
                u64::try_from(f32_weight_bytes(blocks.spec())?).expect("spec size fits u64")
            }
            Source::Encoded {
                spec,
                value_type,
                encoded_bytes,
                ..
            } => {
                encoded_weight_bytes(spec, *encoded_bytes)?;
                if !loaders.iter().any(|(seen, _)| seen == value_type) {
                    loaders.push((*value_type, QwenGemvKernel::loader(*value_type)?));
                }
                *encoded_bytes
            }
        };
        required_bytes = required_bytes
            .checked_add(bytes)
            .ok_or(CudaWeightStagingError::TotalByteLengthOverflow)?;
    }
    if required_bytes > budget_bytes {
        return Err(CudaWeightStagingError::BudgetExceeded {
            required_bytes,
            budget_bytes,
        });
    }
    Ok(loaders)
}

/// The per-value-type GEMV kernel entry compiled once during staging.
///
/// Each variant owns context-local functions loaded from shared compiled PTX;
/// the dispatcher picks by value type.
pub enum QwenGemvKernel {
    Q3K(CudaQ3KGemv),
    Q4K(CudaQ4KGemv),
    Q5K(CudaQ5KGemv),
    Q6K(CudaQ6KGemv),
    Q8_0(CudaQ8_0Gemv),
    Iq4Nl(CudaIq4NlGemv),
    Iq3S(CudaIq3SGemv),
    Iq4Xs(CudaIq4XsGemv),
}

impl QwenGemvKernel {
    /// Compile the kernel for one quant family by GGUF value type.
    ///
    /// # Errors
    ///
    /// Returns [`CudaQuantizedKernelError`] when the family has no kernel
    /// implementation or compilation fails.
    pub fn from_value_type(
        value_type: u32,
        context: &Arc<CudaContext>,
        stream: Arc<CudaStream>,
    ) -> Result<Self, CudaQuantizedKernelError> {
        Self::loader(value_type)?(context, stream)
    }

    fn loader(value_type: u32) -> Result<GemvLoader, CudaQuantizedKernelError> {
        Ok(match value_type {
            8 => |ctx, stream| Ok(Self::Q8_0(CudaQ8_0Gemv::from_context(ctx, stream)?)),
            11 => |ctx, stream| Ok(Self::Q3K(CudaQ3KGemv::from_context(ctx, stream)?)),
            12 => |ctx, stream| Ok(Self::Q4K(CudaQ4KGemv::from_context(ctx, stream)?)),
            13 => |ctx, stream| Ok(Self::Q5K(CudaQ5KGemv::from_context(ctx, stream)?)),
            14 => |ctx, stream| Ok(Self::Q6K(CudaQ6KGemv::from_context(ctx, stream)?)),
            20 => |ctx, stream| Ok(Self::Iq4Nl(CudaIq4NlGemv::from_context(ctx, stream)?)),
            21 => |ctx, stream| Ok(Self::Iq3S(CudaIq3SGemv::from_context(ctx, stream)?)),
            23 => |ctx, stream| Ok(Self::Iq4Xs(CudaIq4XsGemv::from_context(ctx, stream)?)),
            other => {
                return Err(CudaQuantizedKernelError::UnsupportedValueType {
                    expected: 0,
                    actual: other,
                });
            }
        })
    }

    /// Run the GEMV for one tensor.
    ///
    /// # Errors
    ///
    /// Returns the kernel's error when shape or launch validation fails.
    pub fn execute(
        &self,
        weight: &CudaQuantizedWeight,
        input: &CudaSlice<f32>,
        output: &mut CudaSlice<f32>,
    ) -> Result<(), CudaQuantizedKernelError> {
        match self {
            Self::Q3K(kernel) => kernel.execute(weight, input, output),
            Self::Q4K(kernel) => kernel.execute(weight, input, output),
            Self::Q5K(kernel) => kernel.execute(weight, input, output),
            Self::Q6K(kernel) => kernel.execute(weight, input, output),
            Self::Q8_0(kernel) => kernel.execute(weight, input, output),
            Self::Iq4Nl(kernel) => kernel.execute(weight, input, output),
            Self::Iq3S(kernel) => kernel.execute(weight, input, output),
            Self::Iq4Xs(kernel) => kernel.execute(weight, input, output),
        }
    }

    /// Run the warp-cooperative GEMV variant for one tensor. The scalar
    /// [`Self::execute`] remains the correctness oracle.
    ///
    /// # Errors
    ///
    /// Returns the kernel's error when the family lacks a warp variant or
    /// shape/launch validation fails.
    pub fn execute_warp(
        &self,
        weight: &CudaQuantizedWeight,
        input: &CudaSlice<f32>,
        output: &mut CudaSlice<f32>,
    ) -> Result<(), CudaQuantizedKernelError> {
        match self {
            Self::Q3K(kernel) => kernel.execute_warp(weight, input, output),
            Self::Q4K(kernel) => kernel.execute_warp(weight, input, output),
            Self::Q5K(kernel) => kernel.execute_warp(weight, input, output),
            Self::Q6K(kernel) => kernel.execute_warp(weight, input, output),
            Self::Q8_0(kernel) => kernel.execute_warp(weight, input, output),
            Self::Iq4Nl(kernel) => kernel.execute_warp(weight, input, output),
            Self::Iq3S(kernel) => kernel.execute_warp(weight, input, output),
            Self::Iq4Xs(kernel) => kernel.execute_warp(weight, input, output),
        }
    }

    /// Run the batched warp-cooperative GEMV variant over `members`
    /// batch-major input/output rows. The batch-1 warp path remains the
    /// correctness oracle.
    ///
    /// # Errors
    ///
    /// Returns the kernel's error when the family lacks a batched variant or
    /// shape/launch validation fails.
    pub fn execute_warp_batch(
        &self,
        weight: &CudaQuantizedWeight,
        input: &CudaSlice<f32>,
        output: &mut CudaSlice<f32>,
        members: usize,
    ) -> Result<(), CudaQuantizedKernelError> {
        match self {
            Self::Q3K(kernel) => kernel.execute_warp_batch(weight, input, output, members),
            Self::Q4K(kernel) => kernel.execute_warp_batch(weight, input, output, members),
            Self::Q5K(kernel) => kernel.execute_warp_batch(weight, input, output, members),
            Self::Q6K(kernel) => kernel.execute_warp_batch(weight, input, output, members),
            Self::Q8_0(kernel) => kernel.execute_warp_batch(weight, input, output, members),
            Self::Iq4Nl(kernel) => kernel.execute_warp_batch(weight, input, output, members),
            Self::Iq3S(kernel) => kernel.execute_warp_batch(weight, input, output, members),
            Self::Iq4Xs(kernel) => kernel.execute_warp_batch(weight, input, output, members),
        }
    }

    #[must_use]
    pub const fn value_type(&self) -> u32 {
        match self {
            Self::Q3K(_) => 11,
            Self::Q4K(_) => 12,
            Self::Q5K(_) => 13,
            Self::Q6K(_) => 14,
            Self::Q8_0(_) => 8,
            Self::Iq4Nl(_) => 20,
            Self::Iq3S(_) => 21,
            Self::Iq4Xs(_) => 23,
        }
    }
}

/// Full text-path weight staging for the pinned Qwen3.8-27B artifact.
///
/// `stage` uploads F32 blocks and native encoded bytes, then compiles one
/// GEMV kernel per encountered quantized value type. The caller supplies
/// the tensor set, so MTP (`blk.64.*`) and vision tensors stay excluded by
/// construction.
pub struct CudaQwen35Weights {
    store: CudaWeightStore,
    gemv: Vec<QwenGemvKernel>,
}

impl CudaQwen35Weights {
    /// Stage the supplied tensors, first checking that their device bytes fit
    /// within `budget_bytes`.
    ///
    /// # Errors
    ///
    /// Returns an error when the budget check, upload, or kernel
    /// compilation fails.
    pub fn stage(
        context: &Arc<CudaContext>,
        stream: &Arc<CudaStream>,
        budget_bytes: u64,
        tensors: Vec<StagedTensorSource<'_>>,
    ) -> Result<Self, CudaWeightStagingError> {
        let loaders = plan_staging(&tensors, budget_bytes)?;
        let mut store = CudaWeightStore::new(stream.clone());
        for StagedTensorSource(source) in tensors {
            match source {
                Source::F32(mut blocks) => {
                    store.materialize_f32(blocks.as_mut())?;
                }
                Source::Encoded {
                    spec,
                    value_type,
                    encoded_bytes,
                    mut reader,
                } => {
                    store.materialize_quantized(spec, value_type, encoded_bytes, &mut reader)?;
                }
            }
        }
        let gemv = loaders
            .into_iter()
            .map(|(_, load)| load(context, stream.clone()))
            .collect::<Result<_, _>>()?;
        Ok(Self { store, gemv })
    }

    /// Look up the staged F32 tensor for a name.
    #[must_use]
    pub fn f32_tensor(&self, name: &str) -> Option<&CudaF32Weight> {
        self.store.tensor(name)
    }

    /// Look up the staged encoded weight for a tensor name.
    #[must_use]
    pub fn quantized_tensor(&self, name: &str) -> Option<&CudaQuantizedWeight> {
        self.store.quantized_tensor(name)
    }

    /// Look up the compiled GEMV kernel for a value type.
    #[must_use]
    pub fn gemv_for(&self, value_type: u32) -> Option<&QwenGemvKernel> {
        self.gemv
            .iter()
            .find(|kernel| kernel.value_type() == value_type)
    }
}

/// Erase the source error without changing its descriptor or blocks.
struct ErasedF32Stream<S>(S);

impl<S> F32BlockStream for ErasedF32Stream<S>
where
    S: F32BlockStream,
    S::Error: std::fmt::Display,
{
    type Error = String;

    fn spec(&self) -> &WeightTensorSpec {
        self.0.spec()
    }

    fn next_block(&mut self) -> Result<Option<Vec<f32>>, Self::Error> {
        self.0.next_block().map_err(|error| error.to_string())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ribn_foundation::ScalarType;
    use std::convert::Infallible;

    struct UnreadBlocks(WeightTensorSpec);

    impl F32BlockStream for UnreadBlocks {
        type Error = Infallible;

        fn spec(&self) -> &WeightTensorSpec {
            &self.0
        }

        fn next_block(&mut self) -> Result<Option<Vec<f32>>, Self::Error> {
            panic!("planning must not read the stream");
        }
    }

    struct UnreadBytes;

    impl Read for UnreadBytes {
        fn read(&mut self, _: &mut [u8]) -> std::io::Result<usize> {
            panic!("planning must not read encoded bytes");
        }
    }

    fn f32_source(elements: u64, dtype: ScalarType) -> StagedTensorSource<'static> {
        let spec = WeightTensorSpec::new("norm", vec![elements], dtype).unwrap();
        StagedTensorSource::f32(UnreadBlocks(spec))
    }

    fn encoded_source(value_type: u32, encoded_bytes: u64) -> StagedTensorSource<'static> {
        let spec = WeightTensorSpec::new("projection", vec![256, 2], ScalarType::F32).unwrap();
        StagedTensorSource::encoded(spec, value_type, encoded_bytes, UnreadBytes)
    }

    #[test]
    fn mixed_budget_uses_f32_stream_spec_and_native_encoded_length() {
        // 512 canonical F32 values and two native Q4_K blocks (144 bytes each).
        let tensors = [f32_source(512, ScalarType::F32), encoded_source(12, 288)];
        assert!(matches!(
            plan_staging(&tensors, 2_335),
            Err(CudaWeightStagingError::BudgetExceeded {
                required_bytes: 2_336,
                budget_bytes: 2_335,
            })
        ));
        assert!(plan_staging(&tensors, 2_336).is_ok());
    }

    #[test]
    fn reject_noncanonical_stream_spec_before_reading() {
        // Previously an outer F32 spec hid this invalid stream spec from
        // both budgeting and the upload's dtype check.
        let tensors = [f32_source(16, ScalarType::F16)];
        assert!(matches!(
            plan_staging(&tensors, u64::MAX),
            Err(CudaWeightStagingError::Weight(CudaWeightError::UnsupportedDtype {
                name,
                dtype: ScalarType::F16,
            })) if name == "norm"
        ));
    }

    #[test]
    fn reject_materialized_byte_overflow_before_reading() {
        let tensors = [f32_source(u64::MAX / 4 + 1, ScalarType::F32)];
        assert!(matches!(
            plan_staging(&tensors, u64::MAX),
            Err(CudaWeightStagingError::Weight(CudaWeightError::F32LengthOverflow(name)))
                if name == "norm"
        ));
    }

    #[test]
    #[cfg(target_pointer_width = "64")]
    fn reject_total_byte_overflow_even_at_max_budget() {
        let tensors = [encoded_source(12, u64::MAX), f32_source(1, ScalarType::F32)];
        assert!(matches!(
            plan_staging(&tensors, u64::MAX),
            Err(CudaWeightStagingError::TotalByteLengthOverflow)
        ));
    }

    #[test]
    fn reject_empty_encoded_range_before_reading() {
        assert!(matches!(
            plan_staging(&[encoded_source(12, 0)], u64::MAX),
            Err(CudaWeightStagingError::Weight(CudaWeightError::EmptyEncoding(name)))
                if name == "projection"
        ));
    }

    #[test]
    fn dispatch_plan_selects_only_encoded_types_in_first_use_order() {
        let tensors = [
            encoded_source(14, 420),
            f32_source(512, ScalarType::F32),
            encoded_source(12, 288),
            encoded_source(14, 420),
            encoded_source(13, 352),
        ];
        let loaders = plan_staging(&tensors, u64::MAX).unwrap();
        assert!(loaders.iter().map(|(ty, _)| *ty).eq([14, 12, 13]));
    }

    #[test]
    fn reject_nonquantized_value_type_on_encoded_path() {
        assert!(matches!(
            plan_staging(&[encoded_source(0, 64)], u64::MAX),
            Err(CudaWeightStagingError::Kernel(
                CudaQuantizedKernelError::UnsupportedValueType { actual: 0, .. }
            ))
        ));
    }
}
