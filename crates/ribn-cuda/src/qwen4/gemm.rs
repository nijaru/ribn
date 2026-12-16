//! Prepared column-major `WᵀX` for router scores and PLE projections.
use super::{Arc, CudaSlice, CudaStream, CudaView, Result, RibnError};
use cudarc::{
    cublas::sys::cublasOperation_t,
    cublaslt::{result as lt, sys},
    driver::{DevicePtr, DevicePtrMut, DeviceRepr, DeviceSlice},
};
use std::ptr;

const HIDDEN: usize = 2048;

// Only these two storage types can back a GEMM result. Their element
// sizes must agree with the C layout used by the unsafe matmul call.
mod sealed {
    pub trait Output {}
    impl Output for f32 {}
    impl Output for u16 {}
}

pub(super) trait Output: DeviceRepr + sealed::Output {
    const TYPE: sys::cudaDataType;
}
impl Output for f32 {
    const TYPE: sys::cudaDataType = sys::cudaDataType::CUDA_R_32F;
}
impl Output for u16 {
    const TYPE: sys::cudaDataType = sys::cudaDataType::CUDA_R_16BF;
}

fn error(e: cudarc::driver::DriverError) -> RibnError {
    RibnError::Execution(format!("Qwen4 GEMM: {e}"))
}
pub(super) const WORKSPACE: usize = 32 << 20;

fn blas(e: lt::CublasError) -> RibnError {
    RibnError::Execution(format!("Qwen4 cuBLASLt: {e:?}"))
}

// Own each descriptor immediately so partial preparation also releases it.
macro_rules! owner {
    ($name:ident, $ty:ty, $destroy:ident) => {
        struct $name($ty);
        impl Drop for $name {
            fn drop(&mut self) {
                // SAFETY: unique owner of a successfully created Lt object.
                unsafe {
                    let _ = lt::$destroy(self.0);
                }
            }
        }
    };
}
owner!(Handle, sys::cublasLtHandle_t, destroy_handle);
owner!(Layout, sys::cublasLtMatrixLayout_t, destroy_matrix_layout);
owner!(Op, sys::cublasLtMatmulDesc_t, destroy_matmul_desc);
owner!(
    Preference,
    sys::cublasLtMatmulPreference_t,
    destroy_matmul_pref
);

pub(super) struct Gemm<T> {
    handle: Handle,
    op: Op,
    w: Layout,
    shapes: Vec<Shape>,
    output: std::marker::PhantomData<T>,
    cols: usize,
    stream: Arc<CudaStream>,
}

struct Shape {
    x: Layout,
    y: Layout,
    algo: sys::cublasLtMatmulAlgo_t,
}

impl<T: Output> Gemm<T> {
    pub(super) fn new(stream: &Arc<CudaStream>, rows: usize, cols: usize) -> Result<Self> {
        use sys::{
            cublasLtMatmulPreferenceAttributes_t as Pref,
            cudaDataType::{CUDA_R_16BF, CUDA_R_32F},
        };
        stream.context().bind_to_thread().map_err(error)?;
        let handle = Handle(lt::create_handle().map_err(blas)?);
        let op = Op(lt::create_matmul_desc(
            sys::cublasComputeType_t::CUBLAS_COMPUTE_32F,
            CUDA_R_32F,
        )
        .map_err(blas)?);
        let layout = |ty, n, m| {
            lt::create_matrix_layout(ty, n, m, i64::try_from(n).unwrap())
                .map(Layout)
                .map_err(blas)
        };
        let w = layout(CUDA_R_16BF, 2048, cols as u64)?;
        let pref = Preference(lt::create_matmul_pref().map_err(blas)?);
        let transpose = cublasOperation_t::CUBLAS_OP_T;
        let reduction =
            sys::cublasLtReductionScheme_t::CUBLASLT_REDUCTION_SCHEME_COMPUTE_TYPE as u32;
        // SAFETY: live descriptors, attributes use the indicated C scalar types.
        unsafe {
            lt::set_matmul_desc_attribute(
                op.0,
                sys::cublasLtMatmulDescAttributes_t::CUBLASLT_MATMUL_DESC_TRANSA,
                ptr::from_ref(&transpose).cast(),
                size_of_val(&transpose),
            )
            .map_err(blas)?;
            lt::set_matmul_pref_attribute(
                pref.0,
                Pref::CUBLASLT_MATMUL_PREF_REDUCTION_SCHEME_MASK,
                ptr::from_ref(&reduction).cast(),
                size_of_val(&reduction),
            )
            .map_err(blas)?;
            lt::set_matmul_pref_attribute(
                pref.0,
                Pref::CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
                ptr::from_ref(&WORKSPACE).cast(),
                size_of::<usize>(),
            )
            .map_err(blas)?;
        }
        // The scheduler may end a prefill with any shorter chunk. Bind
        // exact layouts in advance; padding would change the reduction path.
        let mut shapes = Vec::with_capacity(rows - 1);
        for n in 2..=rows {
            let x = layout(CUDA_R_16BF, 2048, n as u64)?;
            let y = layout(T::TYPE, cols as u64, n as u64)?;
            // SAFETY: all descriptors are live and use the checked dimensions.
            let choice = unsafe {
                lt::get_matmul_algo_heuristic(handle.0, op.0, w.0, x.0, y.0, y.0, pref.0)
                    .map_err(blas)?
            };
            shapes.push(Shape {
                x,
                y,
                algo: choice.algo,
            });
        }
        Ok(Self {
            handle,
            op,
            w,
            shapes,
            output: std::marker::PhantomData,
            stream: stream.clone(),
            cols,
        })
    }

    pub(super) fn project(
        &mut self,
        matrix: &CudaView<'_, u16>,
        input: &CudaView<'_, u16>,
        output: &mut CudaSlice<T>,
        workspace: &mut CudaSlice<u8>,
    ) -> Result<()> {
        let stream = self.stream.clone();
        if workspace.len() < WORKSPACE
            || [
                matrix.stream(),
                input.stream(),
                output.stream(),
                workspace.stream(),
            ]
            .iter()
            .any(|s| !Arc::ptr_eq(s, &stream))
        {
            return Err(RibnError::InvalidArgument(
                "invalid Qwen4 GEMM workspace or stream".into(),
            ));
        }
        stream.context().bind_to_thread().map_err(error)?;
        let output_len = output.len();
        let (w, _w) = matrix.device_ptr(&stream);
        let (x, _x) = input.device_ptr(&stream);
        let (y, _y) = output.device_ptr_mut(&stream);
        let (scratch, _scratch) = workspace.device_ptr_mut(&stream);
        let rows = input.len() / HIDDEN;
        let shape = self
            .shapes
            .get(rows.wrapping_sub(2))
            .ok_or_else(|| RibnError::InvalidArgument("unprepared Qwen4 GEMM rows".into()))?;
        if matrix.len() < HIDDEN * self.cols
            || input.len() != rows * HIDDEN
            || output_len < rows * self.cols
            || (w | x | y) % 256 != 0
        {
            return Err(RibnError::InvalidArgument(
                "invalid Qwen4 GEMM shape or alignment".into(),
            ));
        }
        // SAFETY: fixed shapes and default 256-byte alignment checked above;
        // checked stream identity. C and D are identical with beta=0.
        // Guards record all uses on the same stream before buffers can be reused.
        unsafe {
            lt::matmul(
                self.handle.0,
                self.op.0,
                ptr::from_ref(&1f32).cast(),
                ptr::from_ref(&0f32).cast(),
                w as _,
                self.w.0,
                x as _,
                shape.x.0,
                y as _,
                shape.y.0,
                y as _,
                shape.y.0,
                &raw const shape.algo,
                scratch as _,
                WORKSPACE,
                stream.cu_stream().cast(),
            )
            .map_err(blas)
        }
    }
}
