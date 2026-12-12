//! CUDA execution via deferred kernel launches and vendor libraries on Linux.
//! Host-only builds expose the same runner but reject device construction.

#![cfg_attr(not(feature = "cuda"), forbid(unsafe_code))]

pub mod comm;
pub mod ops;
pub mod runner;

pub use comm::{CudaComm, MAX_TP_SIZE};
pub use ops::{CudaGpuOps, LaunchArg, PendingLaunch};
pub use ribn_core::{
    Comm, DType, FenceId, ModelRunner, ParallelConfig, RankStepPlan, Result, RibnError,
    SamplingParams, SeqStep, StateLayout, StateSlotSpec, StepOutput,
};
pub use runner::{CudaModelRunner, cuda_device_available};
