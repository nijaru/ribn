//! Tier 1 production CUDA backend (Linux, `sm_80`+, CUDA 13.3+).

pub mod comm;
pub mod cutile_kernels;
pub mod runner;
pub mod vendor_fastpath;
