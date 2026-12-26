//! CUDA execution via deferred kernel launches and vendor libraries on Linux.
//! Host-only builds expose the same runner but reject device construction.

#![cfg_attr(not(feature = "cuda"), forbid(unsafe_code))]

#[cfg(all(test, feature = "cuda", target_os = "linux"))]
mod glimmer;
pub mod ops;
#[cfg(all(feature = "cuda", target_os = "linux"))]
pub mod qwen4;
pub mod runner;

// A copied executable must never pick up another build's kernel ABI or launch geometry.
#[cfg(all(feature = "cuda", target_os = "linux"))]
fn kernels() -> Result<cudarc::nvrtc::Ptx> {
    let bytes: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/ribn_kernels.cubin"));
    if bytes.is_empty() {
        return Err(RibnError::Execution(
            "no embedded CUDA kernels; rebuild with nvcc".into(),
        ));
    }
    Ok(cudarc::nvrtc::Ptx::from_binary(bytes.to_vec()))
}

pub use ops::{CudaGpuOps, LaunchArg, PendingLaunch};
pub use ribn_core::{
    DType, FenceId, ModelRunner, Result, RibnError, SamplingParams, SeqStep, StateLayout,
    StateSlotSpec, StepOutput, StepPlan,
};
pub use runner::{CudaModelRunner, cuda_device_available};
