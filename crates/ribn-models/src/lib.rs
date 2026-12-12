//! Pure-Rust model registry, composable layers, and architectures (zero GPU SDKs).

pub mod arch;
pub mod cpu_runner;
pub mod layers;
pub mod registry;

pub use arch::gemma4::{GpuBackend, PreparedModel};
pub use arch::{
    AttentionKind, Gemma4Architecture, Gemma4Config, Gemma4Instance, Gemma4LayerSpec,
    HiddenActivation, expected_tensors,
};
pub use cpu_runner::CpuRefModelRunner;
pub use layers::moe::pack_experts;
pub use layers::{
    GeGluFfn, MoeBlock, PagedAttention, RmsNorm, RopeLayer, RopeMode, SwiGluFfn, WeightBindings,
};
pub use registry::{ModelArchitecture, ModelInstance, ModelPlan, ModelRegistry};
