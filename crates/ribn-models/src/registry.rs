//! Open `ModelRegistry`, `ModelArchitecture`, and `ModelInstance` contracts.
//!
//! External crates can register custom or closed architectures directly without modifying
//! `ribn-core` or `ribn-server`.

use std::collections::HashMap;
use std::sync::Arc;

use ribn_core::{
    DeviceTensor, GpuOps, RankStepPlan, Result, RibnError, StateLayout, TensorProvider, WeightStore,
};

/// Architecture-validated plan describing state layout and weight residency requirements.
#[derive(Clone, Debug)]
pub struct ModelPlan {
    pub arch_name: String,
    pub vocab_size: usize,
    pub hidden_size: usize,
    pub max_position_embeddings: u32,
    pub state_layout: StateLayout,
}

/// Library-first model architecture factory registered in [`ModelRegistry`].
pub trait ModelArchitecture: Send + Sync {
    fn arch_names(&self) -> &'static [&'static str];
    fn inspect(&self, cfg: &serde_json::Value, provider: &dyn TensorProvider) -> Result<ModelPlan>;
    fn build(&self, plan: &ModelPlan, store: Arc<WeightStore>) -> Result<Box<dyn ModelInstance>>;
}

/// Instantiated model executable over any zero-alloc [`GpuOps`] backend.
pub trait ModelInstance: Send + Sync {
    fn state_layout(&self) -> &StateLayout;
    /// Must NOT allocate memory or sync to host. Uses `ops.scratch()` for all intermediates.
    fn forward_step(&self, plan: &RankStepPlan, ops: &mut dyn GpuOps) -> Result<DeviceTensor>;
}

/// Open registry mapping Hugging Face `architectures` strings to [`ModelArchitecture`] factories.
#[derive(Default)]
pub struct ModelRegistry {
    by_name: HashMap<String, Arc<dyn ModelArchitecture>>,
}

impl ModelRegistry {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Register a model architecture implementation for all of its advertised `arch_names()`.
    pub fn register(&mut self, arch: &Arc<dyn ModelArchitecture>) -> Result<()> {
        for &name in arch.arch_names() {
            if self.by_name.contains_key(name) {
                return Err(RibnError::InvalidConfig(format!(
                    "model architecture already registered: {name}"
                )));
            }
            self.by_name.insert(name.to_owned(), Arc::clone(arch));
        }
        Ok(())
    }

    #[must_use]
    pub fn resolve(&self, arch_name: &str) -> Option<Arc<dyn ModelArchitecture>> {
        self.by_name.get(arch_name).cloned()
    }

    #[must_use]
    pub fn registered_names(&self) -> Vec<&str> {
        let mut names: Vec<&str> = self.by_name.keys().map(String::as_str).collect();
        names.sort_unstable();
        names
    }
}
