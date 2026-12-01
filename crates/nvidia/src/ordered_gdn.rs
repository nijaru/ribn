//! Ordered Qwen GDN recurrence over one sequence span of a prefill tile.

use std::sync::{Arc, OnceLock};

use cudarc::driver::{
    CudaFunction, CudaSlice, CudaStream, CudaView, CudaViewMut, DeviceSlice, LaunchConfig,
    PushKernelArg,
};
use cudarc::nvrtc::{Ptx, compile_ptx};

use crate::model_ops::CudaModelKernelError;
use crate::qwen_reference::{GDN_HEAD_DIM, GDN_K_HEADS, GDN_V_HEADS};

const TILE_TOKENS: usize = 16;
const BLOCK_THREADS: u32 = 32;
const QK_STRIDE: usize = GDN_K_HEADS * GDN_HEAD_DIM;
const V_STRIDE: usize = GDN_V_HEADS * GDN_HEAD_DIM;
const CONV_STRIDE: usize = 2 * QK_STRIDE + V_STRIDE;
const MATRIX_LEN: usize = V_STRIDE * GDN_HEAD_DIM;

// The register candidate hardcodes these dimensions in CUDA.
const _: () = {
    assert!(GDN_HEAD_DIM == 128);
    assert!(GDN_V_HEADS == 48);
    assert!(GDN_K_HEADS == 16);
};

static PTX: OnceLock<Result<Ptx, String>> = OnceLock::new();

pub(crate) struct OrderedGdnPrefill {
    stream: Arc<CudaStream>,
    kernel: CudaFunction,
}

impl OrderedGdnPrefill {
    pub(crate) fn new(stream: Arc<CudaStream>) -> Result<Self, CudaModelKernelError> {
        let ptx = PTX
            .get_or_init(|| {
                compile_ptx(include_str!("kernels/ordered_gdn.cu"))
                    .map_err(|error| error.to_string())
            })
            .as_ref()
            .map_err(|error| CudaModelKernelError::Nvrtc(error.clone()))?
            .clone();
        let module = stream
            .context()
            .load_module(ptx)
            .map_err(|error| CudaModelKernelError::Driver(error.to_string()))?;
        let kernel = module
            .load_function("ordered_gdn_128")
            .map_err(|error| CudaModelKernelError::Driver(error.to_string()))?;
        Ok(Self { stream, kernel })
    }

    /// Enqueue an ordered recurrence for one sequence on the owning stream.
    /// Inputs and output are token-major. The persistent matrix is laid out
    /// as `[value head][key row][value column]` and updated in place.
    #[allow(
        clippy::too_many_arguments,
        reason = "one GDN state update's concrete buffers"
    )]
    pub(crate) fn execute(
        &self,
        matrix: &mut CudaSlice<f32>,
        q: &CudaView<'_, f32>,
        k: &CudaView<'_, f32>,
        conv: &CudaView<'_, f32>,
        decay: &CudaView<'_, f32>,
        beta: &CudaView<'_, f32>,
        output: &mut CudaViewMut<'_, f32>,
    ) -> Result<(), CudaModelKernelError> {
        for stream in [
            matrix.stream(),
            q.stream(),
            k.stream(),
            conv.stream(),
            decay.stream(),
            beta.stream(),
            output.stream(),
        ] {
            if !Arc::ptr_eq(stream, &self.stream) {
                return Err(CudaModelKernelError::ContextMismatch);
            }
        }
        let span = q.len() / QK_STRIDE;
        if !(1..=TILE_TOKENS).contains(&span) {
            return Err(CudaModelKernelError::ShapeOverflow);
        }
        for (actual, expected) in [
            (matrix.len(), MATRIX_LEN),
            (q.len(), span * QK_STRIDE),
            (k.len(), span * QK_STRIDE),
            (conv.len(), span * CONV_STRIDE),
            (decay.len(), span * GDN_V_HEADS),
            (beta.len(), span * GDN_V_HEADS),
        ] {
            if actual != expected {
                return Err(CudaModelKernelError::InputLength { expected, actual });
            }
        }
        let expected = span * V_STRIDE;
        if output.len() != expected {
            return Err(CudaModelKernelError::OutputLength {
                expected,
                actual: output.len(),
            });
        }

        // Match the prototype's signed CUDA arguments and one warp per block.
        let tokens = i32::try_from(span).map_err(|_| CudaModelKernelError::ShapeOverflow)?;
        let head_dim =
            i32::try_from(GDN_HEAD_DIM).map_err(|_| CudaModelKernelError::ShapeOverflow)?;
        let columns = u32::try_from(V_STRIDE).map_err(|_| CudaModelKernelError::ShapeOverflow)?;
        let config = LaunchConfig {
            grid_dim: (columns.div_ceil(BLOCK_THREADS), 1, 1),
            block_dim: (BLOCK_THREADS, 1, 1),
            shared_mem_bytes: 0,
        };
        // SAFETY: Exact F32 lengths and fixed geometry bound every access.
        // Each thread writes a disjoint state column and output element per
        // token; the other arguments are read-only. The typed launch uses
        // the buffers' owning stream, ordering accesses and eventual frees.
        unsafe {
            self.stream
                .launch_builder(&self.kernel)
                .arg(matrix)
                .arg(q)
                .arg(k)
                .arg(conv)
                .arg(decay)
                .arg(beta)
                .arg(output)
                .arg(&tokens)
                .arg(&head_dim)
                .launch(config)
                .map_err(|error| CudaModelKernelError::Driver(error.to_string()))?;
        }
        Ok(())
    }
}
