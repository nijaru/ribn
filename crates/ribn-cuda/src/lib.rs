//! CUDA execution via deferred kernel launches and vendor libraries on Linux.
//! Host-only builds expose the same runner but reject device construction.

#![cfg_attr(not(feature = "cuda"), forbid(unsafe_code))]

pub mod ops;
#[cfg(all(feature = "cuda", target_os = "linux"))]
pub mod qwen4;
pub mod runner;

pub use ops::{CudaGpuOps, LaunchArg, PendingLaunch};
pub use ribn_core::{
    DType, FenceId, ModelRunner, Result, RibnError, SamplingParams, SeqStep, StateLayout,
    StateSlotSpec, StepOutput, StepPlan,
};
pub use runner::{CudaModelRunner, cuda_device_available};
