//! Tier 1 production CUDA backend (Linux, `sm_80`+, CUDA 13.3+).
//!
//! Milestone 1 foundation: persistent `cutile` cubin cache, vendor fast-path policy,
//! single-process multi-GPU communicator scaffolding, and the CUDA `ModelRunner` contract.
//! The crate compiles with ZERO CUDA SDKs on any host; real device execution is gated behind
//! the `cuda` feature (Linux `sm_80`+ / CUDA 13.3+ wired in Milestone 2) and runners fail fast
//! rather than faking GPU execution.

#![cfg_attr(not(feature = "cuda"), forbid(unsafe_code))]

pub mod comm;
pub mod cutile_kernels;
pub mod ops;
pub mod runner;
pub mod vendor_fastpath;

pub use comm::{MAX_TP_SIZE, CudaComm};
pub use cutile_kernels::cache::{CubinCache, CubinCacheMetrics, CubinKey};
pub use cutile_kernels::{CUTILE_KERNEL_SPECS, MIN_SM_ARCH, CutileKernelSpec, GpuOpId};
pub use ops::{CudaGpuOps, LaunchArg, PendingLaunch};
pub use ribn_core::{
    Comm, DType, FenceId, ModelRunner, ParallelConfig, RankStepPlan, Result, RibnError,
    SamplingParams, SeqStep, StateLayout, StateSlotSpec, StepOutput,
};
pub use runner::{
    DECODE_GRAPH_BATCH_BUCKETS, DEFAULT_CUDA_SCRATCH_BYTES, STEP_METADATA_SLOT_BYTES,
    CudaModelRunner, CudaRunnerConfig, StepMetadataDescriptor, cuda_device_available,
};
pub use vendor_fastpath::{
    PROFILED_GAP_THRESHOLD_PERCENT, VENDOR_FAST_PATH_DESCRIPTORS, VendorFastPathDescriptor,
    VendorFastPathKind, VendorFastPathPolicy,
};
