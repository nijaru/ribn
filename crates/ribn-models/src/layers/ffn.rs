//! Gated feed-forward layers (`GeGLU` and `SwiGLU`).

use ribn_core::{DType, Result, RibnError, ScratchSlice, TensorView, TensorViewMut};

use crate::layers::{LayerCtx, scratch_slice, view, view_mut};

/// Gated activation applied between the fused gate/up projection and the down projection.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum GatedActivation {
    /// `gelu_tanh(gate) * up` (Gemma 4 dense MLP).
    #[default]
    GeGlu,
    /// `silu(gate) * up` (`SwiGLU`).
    SwiGl,
}

/// Shared gated MLP execution using caller-provided or freshly allocated `[rows, intermediate]`
/// gate and up scratch buffers.
#[allow(clippy::too_many_arguments)]
fn gated_forward(
    ctx: &mut LayerCtx<'_>,
    activation: GatedActivation,
    gate_name: &str,
    up_name: &str,
    down_name: &str,
    x: &TensorView,
    out: &TensorViewMut,
    reuse: Option<(ScratchSlice, ScratchSlice)>,
) -> Result<()> {
    let rows = *x
        .shape
        .first()
        .ok_or_else(|| RibnError::InvalidArgument("FFN input must carry a row dimension".into()))?;
    let dtype = x.dtype;
    let gate_w = ctx.weights().get(gate_name)?;
    let up_w = ctx.weights().get(up_name)?;
    let down_w = ctx.weights().get(down_name)?;
    if gate_w.shape.len() != 2 || up_w.shape.len() != 2 {
        return Err(RibnError::InvalidConfig(
            "gate/up weights must be 2D [intermediate, hidden]".into(),
        ));
    }
    let intermediate = gate_w.shape[0];
    if up_w.shape[0] != intermediate {
        return Err(RibnError::InvalidConfig(
            "gate and up projections must share the intermediate dimension".into(),
        ));
    }

    let elems = rows.saturating_mul(intermediate);
    let needed_bytes = elems.saturating_mul(dtype.byte_size());
    let (gate, up) = match reuse {
        Some((g, u)) if g.len >= needed_bytes && u.len >= needed_bytes => (g, u),
        Some((g, u)) => {
            return Err(RibnError::InvalidArgument(format!(
                "reused FFN scratch too small: need {needed_bytes} bytes, got gate={} up={}",
                g.len, u.len
            )));
        }
        None => (
            scratch_slice(ctx.ops(), elems, dtype)?,
            scratch_slice(ctx.ops(), elems, dtype)?,
        ),
    };
    let gate_mut = view_mut(gate, dtype, vec![rows, intermediate]);
    let up_mut = view_mut(up, dtype, vec![rows, intermediate]);
    ctx.ops().linear(x, gate_w, &gate_mut)?;
    ctx.ops().linear(x, up_w, &up_mut)?;

    let gate_view = view(gate, dtype, vec![rows, intermediate]);
    let up_view = view(up, dtype, vec![rows, intermediate]);
    // Split elementwise activation writes in-place into `gate`, avoiding a third `[rows, intermediate]`
    // buffer and preserving per-row indexing across batched (`rows > 1`) steps.
    match activation {
        GatedActivation::GeGlu => ctx.ops().geglu(&gate_view, Some(&up_view), &gate_mut)?,
        GatedActivation::SwiGl => ctx.ops().silu_mul(&gate_view, Some(&up_view), &gate_mut)?,
    }
    ctx.ops().linear(&gate_view, down_w, out)
}

/// Dense `GeGLU` feed-forward block (`gelu_tanh(gate) * up`, then down projection).
#[derive(Clone, Debug, PartialEq)]
#[allow(clippy::struct_field_names)]
pub struct GeGluFfn {
    gate_name: String,
    up_name: String,
    down_name: String,
}

impl GeGluFfn {
    /// Bind gate, up, and down projection tensors.
    #[must_use]
    pub fn new(
        gate_name: impl Into<String>,
        up_name: impl Into<String>,
        down_name: impl Into<String>,
    ) -> Self {
        Self {
            gate_name: gate_name.into(),
            up_name: up_name.into(),
            down_name: down_name.into(),
        }
    }

    /// Gate projection tensor name.
    #[must_use]
    pub fn gate_name(&self) -> &str {
        &self.gate_name
    }

    /// Up projection tensor name.
    #[must_use]
    pub fn up_name(&self) -> &str {
        &self.up_name
    }

    /// Down projection tensor name.
    #[must_use]
    pub fn down_name(&self) -> &str {
        &self.down_name
    }

    /// Projection weights this block reads, in execution order.
    #[must_use]
    pub fn weight_names(&self) -> [&str; 3] {
        [&self.gate_name, &self.up_name, &self.down_name]
    }

    /// Run the block over `x` into `out` (`[rows, hidden]`).
    ///
    /// # Errors
    /// Propagates unbound weights, shape mismatches, and backend failures.
    pub fn forward(
        &self,
        ctx: &mut LayerCtx<'_>,
        x: &TensorView,
        out: &TensorViewMut,
    ) -> Result<()> {
        gated_forward(
            ctx,
            GatedActivation::GeGlu,
            &self.gate_name,
            &self.up_name,
            &self.down_name,
            x,
            out,
            None,
        )
    }

    /// Run the block reusing pre-allocated `[rows, intermediate]` gate/up scratch slices.
    ///
    /// # Errors
    /// Propagates unbound weights, shape mismatches, scratch undersizing, and backend failures.
    pub fn forward_with_scratch(
        &self,
        ctx: &mut LayerCtx<'_>,
        x: &TensorView,
        gate: ScratchSlice,
        up: ScratchSlice,
        out: &TensorViewMut,
    ) -> Result<()> {
        gated_forward(
            ctx,
            GatedActivation::GeGlu,
            &self.gate_name,
            &self.up_name,
            &self.down_name,
            x,
            out,
            Some((gate, up)),
        )
    }
}

/// Dense `SwiGLU` feed-forward block (`silu(gate) * up`, then down projection).
#[derive(Clone, Debug, PartialEq)]
#[allow(clippy::struct_field_names)]
pub struct SwiGluFfn {
    gate_name: String,
    up_name: String,
    down_name: String,
}

impl SwiGluFfn {
    /// Bind gate, up, and down projection tensors.
    #[must_use]
    pub fn new(
        gate_name: impl Into<String>,
        up_name: impl Into<String>,
        down_name: impl Into<String>,
    ) -> Self {
        Self {
            gate_name: gate_name.into(),
            up_name: up_name.into(),
            down_name: down_name.into(),
        }
    }

    /// Gate projection tensor name.
    #[must_use]
    pub fn gate_name(&self) -> &str {
        &self.gate_name
    }

    /// Up projection tensor name.
    #[must_use]
    pub fn up_name(&self) -> &str {
        &self.up_name
    }

    /// Down projection tensor name.
    #[must_use]
    pub fn down_name(&self) -> &str {
        &self.down_name
    }

    /// Projection weights this block reads, in execution order.
    #[must_use]
    pub fn weight_names(&self) -> [&str; 3] {
        [&self.gate_name, &self.up_name, &self.down_name]
    }

    /// Run the block over `x` into `out` (`[rows, hidden]`).
    ///
    /// # Errors
    /// Propagates unbound weights, shape mismatches, and backend failures.
    pub fn forward(
        &self,
        ctx: &mut LayerCtx<'_>,
        x: &TensorView,
        out: &TensorViewMut,
    ) -> Result<()> {
        gated_forward(
            ctx,
            GatedActivation::SwiGl,
            &self.gate_name,
            &self.up_name,
            &self.down_name,
            x,
            out,
            None,
        )
    }

    /// Run the block reusing pre-allocated `[rows, intermediate]` gate/up scratch slices.
    ///
    /// # Errors
    /// Propagates unbound weights, shape mismatches, scratch undersizing, and backend failures.
    pub fn forward_with_scratch(
        &self,
        ctx: &mut LayerCtx<'_>,
        x: &TensorView,
        gate: ScratchSlice,
        up: ScratchSlice,
        out: &TensorViewMut,
    ) -> Result<()> {
        gated_forward(
            ctx,
            GatedActivation::SwiGl,
            &self.gate_name,
            &self.up_name,
            &self.down_name,
            x,
            out,
            Some((gate, up)),
        )
    }
}

/// Activation dtype used by `ribn-models` scratch intermediates.
///
/// The `CpuRefBackend` oracle accumulates in f32 and its `MoE` routing weights are f32-encoded, so
/// every composable layer keeps activations in f32 and lets the backend dequantize weights.
pub const ACTIVATION_DTYPE: DType = DType::Fp32;
