//! RMS normalization layers.

use ribn_core::ops::RmsMerge;
use ribn_core::{GpuOps, Result, TensorView, TensorViewMut};

/// Portable expansion uses one temporary the size of the output. It may
/// reuse x for a full, unscaled input, or next for the final normalize.
pub(crate) fn merge(ops: &mut dyn GpuOps, m: &RmsMerge<'_>, tmp: &TensorViewMut) -> Result<()> {
    if ops.try_rms_merge(m)? {
        return Ok(());
    }
    let read = |v: &TensorViewMut| TensorView {
        buffer: v.buffer,
        dtype: v.dtype,
        shape: v.shape.clone(),
    };
    if m.out.buffer != m.skip.buffer {
        ops.narrow_copy(m.skip, m.offset, m.skip_scale, m.out)?;
    }
    let normalized = read(tmp);
    if m.offset == 0 && m.x.shape == m.out.shape && m.x_scale.to_bits() == 1.0f32.to_bits() {
        ops.rms_norm(m.x, m.weight, m.eps, tmp)?;
    } else {
        ops.narrow_copy(m.x, m.offset, m.x_scale, tmp)?;
        ops.rms_norm(&normalized, m.weight, m.eps, tmp)?;
    }
    ops.residual_add(m.out, &normalized, m.scale)?;
    if let Some((weight, dst)) = m.next {
        ops.rms_norm(&read(m.out), weight, m.eps, dst)?;
    }
    Ok(())
}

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
