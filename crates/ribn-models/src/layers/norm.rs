//! RMS normalization layers.

use ribn_core::{Result, TensorView, TensorViewMut};

use crate::layers::LayerCtx;

/// Root-mean-square normalization over the last dimension.
///
/// The bound weight is normalized per row when it spans the full hidden size and per head when it
/// is one `head_dim` vector (Gemma 4 normalizes `q_norm` / `k_norm` per head).
#[derive(Clone, Debug, PartialEq)]
pub struct RmsNorm {
    weight_name: String,
    eps: f32,
}

impl RmsNorm {
    /// Bind the normalization gain to checkpoint tensor `weight_name`.
    #[must_use]
    pub fn new(weight_name: impl Into<String>, eps: f32) -> Self {
        Self {
            weight_name: weight_name.into(),
            eps,
        }
    }

    /// Checkpoint tensor name of the normalization gain.
    #[must_use]
    pub fn weight_name(&self) -> &str {
        &self.weight_name
    }

    /// RMS normalization epsilon.
    #[must_use]
    pub const fn eps(&self) -> f32 {
        self.eps
    }

    /// Normalize `x` into `out` (`out` may alias `x`).
    ///
    /// # Errors
    /// Propagates unbound weights and backend execution failures.
    pub fn apply(&self, ctx: &mut LayerCtx<'_>, x: &TensorView, out: &TensorViewMut) -> Result<()> {
        let weight = ctx.weights().tensor(&self.weight_name)?;
        ctx.ops().rms_norm(x, weight, self.eps, out)
    }

    /// Add `res` into `x` in place, then normalize the sum into `out`.
    ///
    /// # Errors
    /// Propagates unbound weights and backend execution failures.
    pub fn apply_residual(
        &self,
        ctx: &mut LayerCtx<'_>,
        x: &TensorViewMut,
        res: &TensorView,
        out: &TensorViewMut,
    ) -> Result<()> {
        let weight = ctx.weights().tensor(&self.weight_name)?;
        ctx.ops().add_rms_norm(x, res, weight, self.eps, out)
    }
}
