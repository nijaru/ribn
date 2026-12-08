//! Pure-Rust model registry, composable layers, and architectures (zero GPU SDKs).

pub mod arch;
pub mod layers;
pub mod registry;

pub use registry::{ModelArchitecture, ModelInstance, ModelPlan, ModelRegistry};
