//! Tier 2 Apple Silicon Metal backend (macOS).
//!
//! On non-macOS hosts the `runner` module is empty, so the crate builds with zero GPU
//! dependencies.

pub mod runner;

#[cfg(target_os = "macos")]
pub use runner::{MetalGpuOps, MetalModelRunner, PendingDispatch};
