//! Composable pure-Rust model layer primitives.
//!
//! Every layer is a stateless descriptor over named weights plus an execution method that only
//! touches [`ribn_core::GpuOps`] and the pre-allocated [`ribn_core::ScratchArena`] reachable from
//! `ops.scratch()`. Layers never own buffers, so an architecture composes them per layer without
//! allocating inside `ModelInstance::forward_step`.

pub mod attention;
pub mod ffn;
pub mod moe;
pub mod norm;
pub mod rope;

pub use attention::PagedAttention;
pub use ffn::{GeGluFfn, SwiGluFfn};
pub use moe::MoeBlock;
pub use norm::RmsNorm;
pub use rope::{RopeLayer, RopeMode};

use ribn_core::{
    DType, GpuOps, Result, RibnError, ScratchSlice, TensorView, WeightFormat, WeightView,
};

/// Borrowed execution context handed to every layer: resolved weight buffers plus the op surface.
pub struct LayerCtx<'a> {
    weights: &'a WeightBindings,
    ops: &'a mut dyn GpuOps,
}

impl<'a> LayerCtx<'a> {
    /// Borrow resolved weights and the op surface for one step.
    pub(super) const fn new(weights: &'a WeightBindings, ops: &'a mut dyn GpuOps) -> Self {
        Self { weights, ops }
    }

    /// Borrow the resolved weight table.
    ///
    /// The returned reference outlives `&self`, so a resolved weight can be held across `ops()`
    /// calls without a borrow conflict.
    #[must_use]
    pub fn weights(&self) -> &'a WeightBindings {
        self.weights
    }

    /// Borrow the op surface.
    pub(super) fn ops(&mut self) -> &mut dyn GpuOps {
        self.ops
    }
}

/// Resolved weight buffer handles keyed by checkpoint tensor name.
///
/// A backend materializes each [`ribn_core::StoredWeight`] once (at runner construction) and the
/// resulting [`ribn_core::WeightView`]s are shared by every layer for the model's lifetime, so
/// `forward_step` only performs map lookups instead of registering buffers.
#[derive(Clone, Debug, Default)]
pub struct WeightBindings {
    views: std::collections::HashMap<String, WeightView>,
    tensors: std::collections::HashMap<String, TensorView>,
}

impl WeightBindings {
    /// Empty binding table.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Bind one resolved weight view, caching its dense tensor view for norm-style ops.
    ///
    /// Quantized payloads are stored as views only: ops that consume a [`TensorView`] need dense
    /// weights, and [`Self::tensor`] reports that instead of handing back a mis-typed view.
    pub fn insert(&mut self, name: String, view: WeightView) {
        if let WeightFormat::Dense(dtype) = view.format {
            let tensor = TensorView {
                buffer: view.buffer,
                dtype,
                shape: view.shape.clone(),
            };
            self.tensors.insert(name.clone(), tensor);
        }
        self.views.insert(name, view);
    }

    /// Look up a bound weight view.
    ///
    /// # Errors
    /// Returns `NotFound` when the tensor was never registered with the backend.
    pub fn get(&self, name: &str) -> Result<&WeightView> {
        self.views
            .get(name)
            .ok_or_else(|| RibnError::NotFound(format!("weight not bound: {name}")))
    }

    /// Look up a bound *dense* weight as an immutable tensor view without allocating.
    ///
    /// # Errors
    /// Returns `NotFound` for unknown tensors and `InvalidConfig` for quantized payloads.
    pub fn tensor(&self, name: &str) -> Result<&TensorView> {
        let view = self.get(name)?;
        if !matches!(view.format, WeightFormat::Dense(_)) {
            return Err(RibnError::InvalidConfig(format!(
                "tensor view for {name} requires a dense weight format"
            )));
        }
        self.tensors
            .get(name)
            .ok_or_else(|| RibnError::NotFound(format!("weight not bound: {name}")))
    }

    /// Number of bound tensors.
    #[must_use]
    pub fn len(&self) -> usize {
        self.views.len()
    }

    /// True when no weight is bound.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.views.is_empty()
    }
}

/// Reserve `elems` elements of `dtype` inside the step scratch arena.
pub(super) fn scratch_slice(
    ops: &mut dyn GpuOps,
    elems: usize,
    dtype: DType,
) -> Result<ScratchSlice> {
    let bytes = elems
        .checked_mul(dtype.byte_size())
        .ok_or_else(|| RibnError::OutOfMemory("scratch element count overflow".into()))?;
    ops.scratch().alloc_range(bytes)
}

/// Immutable scratch view of `shape`.
#[must_use]
pub fn view(slice: ScratchSlice, dtype: DType, shape: Vec<usize>) -> TensorView {
    TensorView {
        buffer: ribn_core::BufferRef::Scratch(slice),
        dtype,
        shape,
    }
}

/// Mutable scratch view of `shape`.
#[must_use]
pub fn view_mut(slice: ScratchSlice, dtype: DType, shape: Vec<usize>) -> ribn_core::TensorViewMut {
    ribn_core::TensorViewMut {
        buffer: ribn_core::BufferRef::Scratch(slice),
        dtype,
        shape,
    }
}
