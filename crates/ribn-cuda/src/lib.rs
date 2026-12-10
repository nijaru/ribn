//! Tier 1 production CUDA backend (Linux, `sm_80`+, CUDA 13.3+).
//!
//! Milestone 1 foundation: persistent cubin cache, vendor fast-path policy, and
//! single-process multi-GPU communicator scaffolding. Milestone 2 bring-up: `CudaGpuOps`
//! (deferred-launch `GpuOps` over nvcc-compiled `kernels/kernels.cu` cubins, `sm_89` target)
//! and `CudaModelRunner` execute sync-step Gemma 4 on a real device, gated behind the
//! `cuda` feature (Linux). The crate compiles with ZERO CUDA SDKs on any host; without the
//! feature (or a device) runners fail fast rather than faking execution.

#![cfg_attr(not(feature = "cuda"), forbid(unsafe_code))]

pub mod comm;
pub mod cutile_kernels;
pub mod ops;
pub mod runner;
pub mod vendor_fastpath;

pub use comm::{CudaComm, MAX_TP_SIZE};
pub use cutile_kernels::cache::{CubinCache, CubinCacheMetrics, CubinKey};
pub use cutile_kernels::{CUTILE_KERNEL_SPECS, CutileKernelSpec, GpuOpId, MIN_SM_ARCH};
pub use ops::{CudaGpuOps, LaunchArg, PendingLaunch};
pub use ribn_core::{
    Comm, DType, FenceId, ModelRunner, ParallelConfig, RankStepPlan, Result, RibnError,
    SamplingParams, SeqStep, StateLayout, StateSlotSpec, StepOutput,
};
pub use runner::{
    CudaModelRunner, CudaRunnerConfig, DECODE_GRAPH_BATCH_BUCKETS, DEFAULT_CUDA_SCRATCH_BYTES,
    STEP_METADATA_SLOT_BYTES, StepMetadataDescriptor, cuda_device_available,
};
pub use vendor_fastpath::{
    PROFILED_GAP_THRESHOLD_PERCENT, VENDOR_FAST_PATH_DESCRIPTORS, VendorFastPathDescriptor,
    VendorFastPathKind, VendorFastPathPolicy,
};
