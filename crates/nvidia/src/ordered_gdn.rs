//! Experimental ordered Qwen GDN prefill for complete 16-token tiles.

use std::sync::{Arc, OnceLock};

use cudarc::driver::{CudaFunction, CudaSlice, CudaStream, LaunchConfig, PushKernelArg};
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

    /// Enqueue an ordered recurrence for one full tile on the owning stream.
    /// Inputs and output are token-major. The persistent matrix is laid out
    /// as `[value head][key row][value column]` and updated in place.
    #[allow(
        clippy::too_many_arguments,
        reason = "one GDN state update's concrete buffers"
    )]
    pub(crate) fn execute(
        &self,
        matrix: &mut CudaSlice<f32>,
        q: &CudaSlice<f32>,
        k: &CudaSlice<f32>,
        conv: &CudaSlice<f32>,
        decay: &CudaSlice<f32>,
        beta: &CudaSlice<f32>,
        output: &mut CudaSlice<f32>,
    ) -> Result<(), CudaModelKernelError> {
        let context = self.stream.context().as_ref();
        for buffer in [&*matrix, q, k, conv, decay, beta, &*output] {
            if buffer.context().as_ref() != context || !Arc::ptr_eq(buffer.stream(), &self.stream) {
                return Err(CudaModelKernelError::ContextMismatch);
            }
        }
        for (buffer, expected) in [
            (&*matrix, MATRIX_LEN),
            (q, TILE_TOKENS * QK_STRIDE),
            (k, TILE_TOKENS * QK_STRIDE),
            (conv, TILE_TOKENS * CONV_STRIDE),
            (decay, TILE_TOKENS * GDN_V_HEADS),
            (beta, TILE_TOKENS * GDN_V_HEADS),
        ] {
            if buffer.len() != expected {
                return Err(CudaModelKernelError::InputLength {
                    expected,
                    actual: buffer.len(),
                });
            }
        }
        let expected = TILE_TOKENS * V_STRIDE;
        if output.len() != expected {
            return Err(CudaModelKernelError::OutputLength {
                expected,
                actual: output.len(),
            });
        }

        // Match the prototype's signed CUDA arguments and one warp per block.
        let tokens = i32::try_from(TILE_TOKENS).map_err(|_| CudaModelKernelError::ShapeOverflow)?;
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
