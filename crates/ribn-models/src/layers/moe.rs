//! Mixture-of-experts block: on-device top-k routing plus grouped expert GEMMs.

#[cfg(test)]
mod tests;

use ribn_core::{
    BufferRef, MoeProjection, MoeRoutingBuf, Result, RibnError, StoredWeight, TensorView,
    TensorViewMut, WeightFormat, WeightStore,
};

use crate::layers::ffn::{ACTIVATION_DTYPE, GatedActivation};
use crate::layers::{LayerCtx, view, view_mut};

/// Suffix of the packed expert gate/up tensor produced by [`pack_experts`].
pub const PACKED_GATE_UP_SUFFIX: &str = "mlp.experts.gate_up.weight";
/// Suffix of the packed expert down tensor produced by [`pack_experts`].
pub const PACKED_DOWN_SUFFIX: &str = "mlp.experts.down.weight";

/// Routed expert block consuming `top_k_route` + `moe_grouped_gemm`.
///
/// Expert weights must already be packed into `[num_experts, out, in]` tensors (see
/// [`pack_experts`]) so a single grouped GEMM serves every expert with on-device token counts.
#[derive(Clone, Debug, PartialEq)]
pub struct MoeBlock {
    router_name: String,
    gate_up_name: String,
    down_name: String,
    num_experts: u32,
    top_k: u32,
    activation: GatedActivation,
}

impl MoeBlock {
    pub(crate) fn alloc_buffers(
        &self,
        rows: usize,
        expert_dim: usize,
        dtype: ribn_core::DType,
        mut alloc: impl FnMut(usize) -> Result<ribn_core::ScratchSlice>,
    ) -> Result<[ribn_core::ScratchSlice; 6]> {
        let count = self.num_experts as usize;
        let matrix = |n: usize, width: usize, ty: ribn_core::DType| {
            n.checked_mul(width)
                .and_then(|v| v.checked_mul(ty.byte_size()))
                .ok_or_else(|| RibnError::OutOfMemory("MoE scratch overflow".into()))
        };
        let route = matrix(rows, self.top_k as usize, ACTIVATION_DTYPE)?;
        let routes = rows
            .checked_mul(self.top_k as usize)
            .ok_or_else(|| RibnError::OutOfMemory("MoE route count overflow".into()))?;
        let act = matrix(routes, expert_dim, dtype)?;
        Ok([
            alloc(matrix(rows, count, ACTIVATION_DTYPE)?)?,
            alloc(route)?,
            alloc(route)?,
            alloc(matrix(1, count, ACTIVATION_DTYPE)?)?,
            alloc(
                act.checked_mul(2)
                    .ok_or_else(|| RibnError::OutOfMemory("MoE gate overflow".into()))?,
            )?,
            alloc(act)?,
        ])
    }

    /// Bind router, packed expert gate/up, and packed expert down tensors.
    ///
    /// # Errors
    /// Rejects empty expert sets or `top_k` outside `1..=num_experts`.
    pub fn new(
        router_name: impl Into<String>,
        gate_up_name: impl Into<String>,
        down_name: impl Into<String>,
        num_experts: u32,
        top_k: u32,
        activation: GatedActivation,
    ) -> Result<Self> {
        if num_experts == 0 {
            return Err(RibnError::InvalidConfig(
                "MoeBlock requires at least one expert".into(),
            ));
        }
        if top_k == 0 || top_k > num_experts {
            return Err(RibnError::InvalidConfig(format!(
                "MoeBlock top_k {top_k} must be in 1..={num_experts}"
            )));
        }
        Ok(Self {
            router_name: router_name.into(),
            gate_up_name: gate_up_name.into(),
            down_name: down_name.into(),
            num_experts,
            top_k,
            activation,
        })
    }

    /// Router projection tensor name.
    #[must_use]
    pub fn router_name(&self) -> &str {
        &self.router_name
    }

    /// Packed expert gate/up tensor name.
    #[must_use]
    pub fn gate_up_name(&self) -> &str {
        &self.gate_up_name
    }

    /// Packed expert down tensor name.
    #[must_use]
    pub fn down_name(&self) -> &str {
        &self.down_name
    }

    /// Expert count.
    #[must_use]
    pub const fn num_experts(&self) -> u32 {
        self.num_experts
    }

    /// Experts selected per token.
    #[must_use]
    pub const fn top_k(&self) -> u32 {
        self.top_k
    }

    /// Router, packed gate/up, and packed down tensor names in execution order.
    #[must_use]
    pub fn weight_names(&self) -> [&str; 3] {
        [&self.router_name, &self.gate_up_name, &self.down_name]
    }

    /// Route `x` to its top-k experts and apply them into `out` (`[rows, hidden]`).
    ///
    /// # Errors
    /// Propagates unbound weights, routing buffer failures, and backend errors.
    pub fn forward(
        &self,
        ctx: &mut LayerCtx<'_>,
        x: &TensorView,
        out: &TensorViewMut,
    ) -> Result<()> {
        let &[rows, hidden] = x.shape.as_slice() else {
            return Err(RibnError::InvalidArgument(
                "expected MoE input [rows, hidden]".into(),
            ));
        };
        if rows == 0
            || hidden == 0
            || out.shape != x.shape
            || x.dtype != ACTIVATION_DTYPE
            || out.dtype != x.dtype
        {
            return Err(RibnError::InvalidArgument(
                "expected matching nonempty FP32 MoE views".into(),
            ));
        }
        let routes = rows
            .checked_mul(self.top_k as usize)
            .ok_or_else(|| RibnError::OutOfMemory("MoE route count overflow".into()))?;
        let dtype = x.dtype;
        let expert_count = self.num_experts as usize;

        let router_w = ctx.weights().get(&self.router_name)?;
        let gate_up_w = ctx.weights().get(&self.gate_up_name)?;
        let down_w = ctx.weights().get(&self.down_name)?;
        let expert_dim = gate_up_w.shape.get(1).copied().unwrap_or_default() / 2;
        if expert_dim == 0
            || router_w.shape != [expert_count, hidden]
            || gate_up_w.shape != [expert_count, 2 * expert_dim, hidden]
            || down_w.shape != [expert_count, hidden, expert_dim]
        {
            return Err(RibnError::InvalidConfig(
                "expected MoE weights [E,H], [E,2I,H], [E,H,I]".into(),
            ));
        }

        // Router logits: `[rows, num_experts]` in f32 (routing weights are f32-encoded).
        let [router_slice, ids, weights, counts, gate_up, act] =
            self.alloc_buffers(rows, expert_dim, dtype, |bytes| {
                ctx.ops().scratch().alloc_range(bytes)
            })?;
        let router_mut = view_mut(router_slice, ACTIVATION_DTYPE, vec![rows, expert_count]);
        ctx.ops().linear(x, router_w, &router_mut)?;
        let router_view = view(router_slice, ACTIVATION_DTYPE, vec![rows, expert_count]);

        // Routing metadata stays on device: `top_k_route` writes ids/weights/counts and
        // `moe_grouped_gemm` consumes them without a host sync.
        let mut routing = MoeRoutingBuf {
            expert_ids: BufferRef::Scratch(ids),
            expert_weights: BufferRef::Scratch(weights),
            token_counts: BufferRef::Scratch(counts),
            num_tokens: rows,
            top_k: self.top_k,
            num_experts: self.num_experts,
        };
        ctx.ops()
            .top_k_route(&router_view, self.top_k, &mut routing)?;

        let gate_up_mut = view_mut(gate_up, dtype, vec![routes, expert_dim * 2]);
        ctx.ops()
            .moe_grouped_gemm(x, gate_up_w, &routing, MoeProjection::Expand, &gate_up_mut)?;

        let act_mut = view_mut(act, dtype, vec![routes, expert_dim]);
        let gate_up_view = view(gate_up, dtype, vec![routes, expert_dim * 2]);
        match self.activation {
            GatedActivation::GeGlu => ctx.ops().geglu(&gate_up_view, None, &act_mut)?,
            GatedActivation::SwiGl => ctx.ops().silu_mul(&gate_up_view, None, &act_mut)?,
        }
        let act_view = view(act, dtype, vec![routes, expert_dim]);
        ctx.ops()
            .moe_grouped_gemm(&act_view, down_w, &routing, MoeProjection::Reduce, out)
    }
}

/// Pack per-expert `gate`/`up`/`down` tensors into the two stacked tensors [`MoeBlock`] consumes.
///
/// Reads `{prefix}.mlp.experts.{e}.{gate,up,down}_proj.weight` for `e < num_experts` and inserts
/// `{prefix}.mlp.experts.gate_up.weight` shaped `[num_experts, 2 * intermediate, hidden]` plus
/// `{prefix}.mlp.experts.down.weight` shaped `[num_experts, hidden, intermediate]`.
///
/// # Errors
/// Rejects missing per-expert tensors, unexpected shapes, or byte lengths that do not match
/// `format`.
pub fn pack_experts(
    store: &mut WeightStore,
    prefix: &str,
    num_experts: u32,
    format: WeightFormat,
    intermediate: usize,
    hidden: usize,
) -> Result<()> {
    let gate_up_elems = num_experts as usize * intermediate * 2 * hidden;
    let down_elems = num_experts as usize * hidden * intermediate;
    let mut gate_up_bytes = Vec::with_capacity(format.payload_bytes(gate_up_elems)?);
    let mut down_bytes = Vec::with_capacity(format.payload_bytes(down_elems)?);

    for expert in 0..num_experts {
        let base = format!("{prefix}.mlp.experts.{expert}");
        let gate = read_raw(
            store,
            &format!("{base}.gate_proj.weight"),
            format,
            intermediate * hidden,
        )?;
        let up = read_raw(
            store,
            &format!("{base}.up_proj.weight"),
            format,
            intermediate * hidden,
        )?;
        let down = read_raw(
            store,
            &format!("{base}.down_proj.weight"),
            format,
            hidden * intermediate,
        )?;
        gate_up_bytes.extend_from_slice(&gate);
        gate_up_bytes.extend_from_slice(&up);
        down_bytes.extend_from_slice(&down);
    }

    store.insert(StoredWeight {
        name: format!("{prefix}.{PACKED_GATE_UP_SUFFIX}"),
        shape: vec![num_experts as usize, intermediate * 2, hidden],
        format,
        data: gate_up_bytes.into(),
        scales: None,
    })?;
    store.insert(StoredWeight {
        name: format!("{prefix}.{PACKED_DOWN_SUFFIX}"),
        shape: vec![num_experts as usize, hidden, intermediate],
        format,
        data: down_bytes.into(),
        scales: None,
    })?;
    Ok(())
}

fn read_raw(
    store: &WeightStore,
    name: &str,
    format: WeightFormat,
    elems: usize,
) -> Result<Vec<u8>> {
    let weight = store
        .get(name)
        .ok_or_else(|| RibnError::NotFound(format!("missing expert tensor: {name}")))?;
    let expected = format.payload_bytes(elems)?;
    if weight.data.len() != expected {
        return Err(RibnError::TensorFormat(format!(
            "tensor {name} has {} bytes, expected {expected} for {elems} elements",
            weight.data.len()
        )));
    }
    Ok(weight.data.to_vec())
}
