//! Gated feed-forward layers (`GeGLU` and `SwiGLU`).

use ribn_core::ops::{ProjectionInput, RmsMerge};
use ribn_core::{BufferRef, DType, Result, RibnError, ScratchSlice, TensorView, TensorViewMut};

use crate::layers::{LayerCtx, view, view_mut};

/// Gated activation applied between the gate/up projections and the down projection.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum GatedActivation {
    /// `gelu_tanh(gate) * up` (Gemma 4 dense MLP).
    #[default]
    GeGlu,
    /// `silu(gate) * up` (`SwiGLU`).
    SwiGl,
}

#[cfg(test)]
mod tests;

struct Workspace<'a> {
    merge: Option<&'a RmsMerge<'a>>,
    gate: ScratchSlice,
    up: ScratchSlice,
    // A diagnostic that consumes the raw gate must supply a third destination.
    activated: Option<ScratchSlice>,
}

fn bytes(rows: usize, width: usize) -> Result<usize> {
    rows.checked_mul(width)
        .and_then(|n| n.checked_mul(ACTIVATION_DTYPE.byte_size()))
        .ok_or_else(|| RibnError::InvalidArgument("FFN matrix size overflow".into()))
}

fn check_buffers<const N: usize>(used: usize, buffers: [(BufferRef, usize); N]) -> Result<()> {
    for (i, &(buffer, needed)) in buffers.iter().enumerate() {
        if let BufferRef::Scratch(s) = buffer
            && (s.len < needed
                || !s.offset.is_multiple_of(ACTIVATION_DTYPE.byte_size())
                || s.offset.checked_add(s.len).is_none_or(|end| end > used))
        {
            return Err(RibnError::InvalidArgument(
                "invalid FFN scratch range".into(),
            ));
        }
        for &(other, size) in &buffers[..i] {
            let overlaps = match (buffer, other) {
                (BufferRef::Scratch(a), BufferRef::Scratch(b)) => {
                    a.offset < b.offset + size && b.offset < a.offset + needed
                }
                _ => buffer == other,
            };
            if overlaps {
                return Err(RibnError::InvalidArgument("overlapping FFN buffers".into()));
            }
        }
    }
    Ok(())
}

fn check_weight(weight: &ribn_core::WeightView, out: &TensorViewMut) -> Result<()> {
    // Persistent model weights cannot be step scratch or a writable destination.
    for buffer in [Some(weight.buffer), weight.scales].into_iter().flatten() {
        if matches!(buffer, BufferRef::Scratch(_)) || buffer == out.buffer {
            return Err(RibnError::InvalidConfig(
                "FFN weights require immutable storage".into(),
            ));
        }
    }
    Ok(())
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
    reuse: Option<Workspace<'_>>,
) -> Result<()> {
    let &[rows, hidden] = x.shape.as_slice() else {
        return Err(RibnError::InvalidArgument(
            "expected FFN input [rows, hidden]".into(),
        ));
    };
    let dtype = ACTIVATION_DTYPE;
    if rows == 0 || hidden == 0 || out.shape != x.shape || x.dtype != dtype || out.dtype != dtype {
        return Err(RibnError::InvalidArgument(
            "expected matching nonempty FP32 FFN views".into(),
        ));
    }
    let gate_w = ctx.weights().get(gate_name)?;
    let up_w = ctx.weights().get(up_name)?;
    let down_w = ctx.weights().get(down_name)?;
    let intermediate = gate_w.shape.first().copied().unwrap_or_default();
    if intermediate == 0
        || gate_w.shape != [intermediate, hidden]
        || up_w.shape != gate_w.shape
        || down_w.shape != [hidden, intermediate]
    {
        return Err(RibnError::InvalidConfig(
            "expected FFN weights [I,H], [I,H], [H,I]".into(),
        ));
    }
    for weight in [gate_w, up_w, down_w] {
        check_weight(weight, out)?;
    }
    bytes(hidden, intermediate)?;
    let io = bytes(rows, hidden)?;
    let work = bytes(rows, intermediate)?;
    let arena = ctx.ops().scratch();
    let input = (x.buffer, io);
    let output = (out.buffer, io);
    let Workspace {
        merge,
        gate,
        up,
        activated,
    } = if let Some(workspace) = reuse {
        workspace
    } else {
        check_buffers(arena.used(), [input, output])?;
        Workspace {
            merge: None,
            gate: arena.alloc_range(work)?,
            up: arena.alloc_range(work)?,
            activated: None,
        }
    };
    let g = (BufferRef::Scratch(gate), work);
    let u = (BufferRef::Scratch(up), work);
    if let Some(dst) = activated {
        check_buffers(
            arena.used(),
            [input, output, g, u, (BufferRef::Scratch(dst), work)],
        )?;
    } else {
        check_buffers(arena.used(), [input, output, g, u])?;
    }
    let gate_mut = view_mut(gate, dtype, vec![rows, intermediate]);
    let up_mut = view_mut(up, dtype, vec![rows, intermediate]);
    let mut projected = false;
    if let Some(update) = merge {
        projected = ctx.ops().try_project(
            ProjectionInput::Merge(update),
            &[(gate_w, &gate_mut), (up_w, &up_mut)],
        )?;
        if !projected {
            crate::layers::norm::merge(ctx.ops(), update, out)?;
        }
    }
    if !projected {
        ctx.ops().linear(x, gate_w, &gate_mut)?;
        ctx.ops().linear(x, up_w, &up_mut)?;
    }

    let gate_view = view(gate, dtype, vec![rows, intermediate]);
    let up_view = view(up, dtype, vec![rows, intermediate]);
    if activation == GatedActivation::GeGlu
        && activated.is_none()
        && ctx.ops().try_project(
            ProjectionInput::GeGlu {
                gate: &gate_view,
                up: &up_view,
            },
            &[(down_w, out)],
        )?
    {
        return Ok(());
    }
    // Only gate is a documented in-place destination for split activation.
    let dst = activated.map(|s| view_mut(s, dtype, vec![rows, intermediate]));
    let dst = dst.as_ref().unwrap_or(&gate_mut);
    match activation {
        GatedActivation::GeGlu => ctx.ops().geglu(&gate_view, Some(&up_view), dst)?,
        GatedActivation::SwiGl => ctx.ops().silu_mul(&gate_view, Some(&up_view), dst)?,
    }
    let mut projected = gate_view;
    projected.buffer = dst.buffer;
    ctx.ops().linear(&projected, down_w, out)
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
            Some(Workspace {
                merge: None,
                gate,
                up,
                activated: None,
            }),
        )
    }

    pub(crate) fn forward_after_merge(
        &self,
        ctx: &mut LayerCtx<'_>,
        update: &RmsMerge<'_>,
        gate: ScratchSlice,
        up: ScratchSlice,
        out: &TensorViewMut,
    ) -> Result<()> {
        let (_, next) = update.next.ok_or_else(|| {
            RibnError::InvalidArgument("FFN requires a normalized merge result".into())
        })?;
        let x = TensorView {
            buffer: next.buffer,
            dtype: next.dtype,
            shape: next.shape.clone(),
        };
        gated_forward(
            ctx,
            GatedActivation::GeGlu,
            &self.gate_name,
            &self.up_name,
            &self.down_name,
            &x,
            out,
            Some(Workspace {
                merge: Some(update),
                gate,
                up,
                activated: None,
            }),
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
            Some(Workspace {
                merge: None,
                gate,
                up,
                activated: None,
            }),
        )
    }
}

/// Activation dtype used by `ribn-models` scratch intermediates.
///
/// The `CpuRefBackend` oracle accumulates in f32 and its `MoE` routing weights are f32-encoded, so
/// every composable layer keeps activations in f32 and lets the backend dequantize weights.
pub const ACTIVATION_DTYPE: DType = DType::Fp32;
