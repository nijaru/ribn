//! CPU reference for the pinned GGUF feed-forward path.
//! Packed matrices stay in GGML row order. Only the selected expert slices
//! need to be accessible together with the shared and hyper-connection weights.
use super::packed::{
    Activation, Format, down_q4, prefill_down_q4, prefill_iq4_xs, quantize, quantize_with, round,
    tree_sum,
};
use super::projections::DenseBatch;
use super::shard::{Kind, Shard};
use super::{Math, Pointwise};
use ribn_core::dtype::{bf16_to_f32 as bf, f32_to_bf16 as bits};
use ribn_core::{Result, RibnError};

pub type Hidden = [u16; 2048];
pub type Branches = [Hidden; 4];

/// Inject the same projected update into four independently weighted branches.
pub fn inject(state: &mut Branches, update: &Hidden, weights: [f32; 4]) {
    for (branch, w) in state.iter_mut().zip(weights) {
        for (dst, &x) in branch.iter_mut().zip(update) {
            *dst = bits(w.mul_add(bf(x), bf(*dst)));
        }
    }
}

#[derive(Clone, Copy)]
enum Reduction {
    Standalone,
    Fused,
}

pub(super) fn normalize_standalone(
    state: &Branches,
    weights: &[f32],
    math: &mut Math<'_>,
) -> Vec<u16> {
    normalize_with(state, weights, math, Reduction::Standalone)
}

fn normalize_with(
    state: &Branches,
    weights: &[f32],
    math: &mut Math<'_>,
    reduction: Reduction,
) -> Vec<u16> {
    let mut inv = state.each_ref().map(|branch| {
        // Match the grouped RMS reduction before BF16 and Q8 rounding:
        // eight channels per lane, 32 lanes per warp. Only the fused
        // residual kernel adds adjacent warp pairs in sequence.
        let mut sums = [0f32; 8];
        for (warp, chunk) in branch.as_chunks::<256>().0.iter().enumerate() {
            let mut lanes = [0f32; 32];
            for (dst, x) in lanes.iter_mut().zip(chunk.as_chunks::<8>().0) {
                *dst = x.iter().fold(0., |sum, &v| bf(v).mul_add(bf(v), sum));
            }
            for width in [16, 8, 4, 2, 1] {
                for i in 0..width {
                    lanes[i] += lanes[i + width];
                }
            }
            sums[warp] = lanes[0];
        }
        let ss = match reduction {
            Reduction::Standalone => tree_sum(sums),
            Reduction::Fused => sums
                .as_chunks::<2>()
                .0
                .iter()
                .map(|p| p[0] + p[1])
                .sum::<f32>(),
        };
        ss / 2048. + super::EPS
    });
    math(Pointwise::Rsqrt, &mut inv);
    let mut normalized = Vec::with_capacity(8192);
    for ((branch, weight), inv) in state.iter().zip(weights.as_chunks::<2048>().0).zip(inv) {
        normalized.extend(
            branch
                .iter()
                .zip(weight)
                .map(|(&x, w)| bits(bf(x) * inv * w)),
        );
    }

    normalized
}

pub struct Mixer {
    reduction: Reduction,
    norm: Vec<f32>,
    down_inject_q8: Vec<u8>,
    up_q6: Vec<u8>,
}
impl Mixer {
    pub fn attention(shard: &mut Shard, layer: usize) -> Result<Self> {
        Self::load(shard, layer, "attn")
    }
    pub fn feed_forward(shard: &mut Shard, layer: usize) -> Result<Self> {
        Self::load(shard, layer, "ffn")
    }
    fn load(shard: &mut Shard, layer: usize, part: &str) -> Result<Self> {
        Ok(Self {
            // No fused residual precedes the embedding or the PLE update.
            reduction: if part == "attn" && layer <= 1 {
                Reduction::Standalone
            } else {
                Reduction::Fused
            },
            norm: shard.floats(layer, &format!("hc_{part}_norm"), &[8192])?,
            down_inject_q8: shard.matrix(
                layer,
                &format!("hc_{part}_down_inject"),
                Kind::Q8,
                &[8192, 260],
                None,
            )?,
            up_q6: shard.matrix(
                layer,
                &format!("hc_{part}_up"),
                Kind::Q6K,
                &[256, 8192],
                None,
            )?,
        })
    }

    /// Normalize each branch separately. The fused down projection ends with
    /// four injection logits, not additional low-rank hidden channels.
    pub fn mix(&self, state: &Branches) -> Result<(Hidden, [f32; 4])> {
        self.mix_with(state, &mut Pointwise::host)
    }

    pub fn mix_with(&self, state: &Branches, math: &mut Math<'_>) -> Result<(Hidden, [f32; 4])> {
        self.mix_batch(state, DenseBatch::Short, math)
    }

    pub fn mix_batch(
        &self,
        state: &Branches,
        batch: DenseBatch,
        math: &mut Math<'_>,
    ) -> Result<(Hidden, [f32; 4])> {
        let normalized = normalize_with(state, &self.norm, math, self.reduction);
        let raw = batch
            .q8(16)
            .project(&self.down_inject_q8, &quantize(&normalized)?, 260)?;
        let mut inject = std::array::from_fn(|i| raw[256 + i] * 0.25);
        math(Pointwise::Sigmoid, &mut inject);
        let inject = inject.map(|x| 2. * x);
        Ok((
            mix_branches(&normalized, &raw, Format::Q6K, &self.up_q6, math)?,
            inject,
        ))
    }
}

fn mix_branches(
    normalized: &[u16],
    raw: &[f32],
    format: Format,
    up: &[u8],
    math: &mut Math<'_>,
) -> Result<Hidden> {
    let mut lo: Vec<_> = raw[..256].iter().map(|v| v * 0.25).collect();
    math(Pointwise::Silu, &mut lo);
    let lo: Vec<_> = lo.into_iter().map(bits).collect();
    let mut gates = format.project(up, &quantize(&lo)?, 8192)?;
    math(Pointwise::Sigmoid, &mut gates);
    let mixed = std::array::from_fn(|j| {
        let v = |branch: usize| {
            let i = j + 2048 * branch;
            bf(normalized[i]) * gates[i]
        };
        bits(((v(0) + v(1)) + (v(2) + v(3))) * 0.25)
    });

    Ok(mixed)
}

/// The final mixer has no injection logits. Both low-rank matrices are Q8,
/// and the vocabulary projection widens BF16-rounded scores into FP32.
pub struct OutputHead {
    norm: Vec<f32>,
    down: Vec<u8>,
    up: Vec<u8>,
    vocab: Vec<u8>,
}
impl OutputHead {
    pub fn load(shard: &mut Shard) -> Result<Self> {
        Ok(Self {
            norm: shard
                .output("output_hc_norm.weight", Kind::F32, &[8192])?
                .as_chunks::<4>()
                .0
                .iter()
                .copied()
                .map(f32::from_le_bytes)
                .collect(),
            down: shard.output("output_hc_down.weight", Kind::Q8, &[8192, 256])?,
            up: shard.output("output_hc_up.weight", Kind::Q8, &[256, 8192])?,
            vocab: shard.output("output.weight", Kind::Q6K, &[2048, 248_320])?,
        })
    }
    pub fn mix(&self, state: &Branches) -> Result<Hidden> {
        self.mix_with(state, &mut Pointwise::host)
    }
    pub fn mix_with(&self, state: &Branches, math: &mut Math<'_>) -> Result<Hidden> {
        let normalized = normalize_with(state, &self.norm, math, Reduction::Fused);
        let raw = Format::Q8(16).project(&self.down, &quantize(&normalized)?, 256)?;
        mix_branches(&normalized, &raw, Format::Q8GatedMix, &self.up, math)
    }
    pub fn logits(&self, x: &Hidden) -> Result<Vec<f32>> {
        Format::Q6K.project(&self.vocab, &quantize(x)?, 248_320)
    }
}

#[derive(Debug)]
pub struct Routing {
    experts: [(usize, f32); 8],
    shared_logit: f32,
}

impl Routing {
    #[must_use]
    pub fn experts(&self) -> &[(usize, f32); 8] {
        &self.experts
    }
    #[must_use]
    pub fn shared_logit(&self) -> f32 {
        self.shared_logit
    }
}

pub struct Router {
    weights: Vec<u16>,
    shared: Vec<u16>,
}
impl Router {
    pub fn load(shard: &mut Shard, layer: usize) -> Result<Self> {
        let convert = |v: Vec<f32>| v.into_iter().map(bits).collect();
        Ok(Self {
            weights: convert(shard.floats(layer, "ffn_gate_inp", &[2048, 256])?),
            shared: convert(shard.floats(layer, "ffn_gate_inp_shexp", &[2048])?),
        })
    }

    /// Expert-major BF16 matrix for batched prefill projection.
    #[must_use]
    pub fn weights(&self) -> &[Hidden; 256] {
        self.weights.as_chunks::<2048>().0.try_into().unwrap()
    }

    /// Combine a prefill GEMM score row with the independent shared gate.
    pub fn dispatch_prefill(
        &self,
        x: &Hidden,
        scores: [f32; 256],
        math: &mut Math<'_>,
    ) -> Result<Routing> {
        with_shared_gate(
            prefill_gate(x, self.shared.as_slice().try_into().unwrap()),
            select_prefill(scores, math)?,
        )
    }

    /// Decode-order BF16 dot products before expert selection or normalization.
    #[must_use]
    pub fn scores(&self, x: &Hidden) -> [f32; 256] {
        router_scores(x, self.weights())
    }

    pub fn dispatch(&self, x: &Hidden, math: &mut Math<'_>) -> Result<Routing> {
        route(
            x,
            self.weights(),
            self.shared.as_slice().try_into().unwrap(),
            math,
        )
    }
}

/// Scale only the selected logits to unit mass. Shared gating is independent.
pub fn route(
    x: &Hidden,
    router: &[Hidden; 256],
    shared: &Hidden,
    math: &mut Math<'_>,
) -> Result<Routing> {
    let scores = router_scores(x, router);
    with_shared_gate(router_dot(x, shared), select_decode(scores, math)?)
}

fn with_shared_gate(dot: f32, experts: [(usize, f32); 8]) -> Result<Routing> {
    let shared_logit = round(dot);
    if !shared_logit.is_finite() {
        return Err(RibnError::Execution("non-finite Qwen4 shared gate".into()));
    }
    Ok(Routing {
        experts,
        shared_logit,
    })
}

fn router_tiles(x: &Hidden, w: &Hidden, order: [usize; 8]) -> [f32; 8] {
    std::array::from_fn(|tile| {
        let lanes: [f32; 32] = std::array::from_fn(|lane| {
            let base = tile * 256 + lane * 8;
            order.into_iter().fold(0., |acc, offset| {
                let j = base + offset;
                bf(x[j]).mul_add(bf(w[j]), acc)
            })
        });
        tree_sum(lanes)
    })
}

fn router_dot(x: &Hidden, w: &Hidden) -> f32 {
    router_tiles(x, w, [0, 1, 2, 3, 4, 5, 6, 7])
        .into_iter()
        .sum()
}

// The standalone prefill gate reverses each pair and reduces tiles as a tree.
fn prefill_gate(x: &Hidden, w: &Hidden) -> f32 {
    tree_sum(router_tiles(x, w, [1, 0, 3, 2, 5, 4, 7, 6]))
}

#[test]
fn shared_gate_distinguishes_pair_and_tile_order() {
    let w = [bits(1.); 2048];
    let large = 33_554_432.;
    for (second, third) in [(2, 3), (256, 512)] {
        let mut x = [0; 2048];
        x[0] = bits(large);
        x[second] = bits(-large);
        x[third] = bits(1.);
        assert_eq!(router_dot(&x, &w).to_bits(), 1f32.to_bits());
        assert_eq!(prefill_gate(&x, &w).to_bits(), 0);
    }
}

fn router_scores(x: &Hidden, router: &[Hidden; 256]) -> [f32; 256] {
    std::array::from_fn(|i| router_dot(x, &router[i]))
}

fn top_eight(scores: &[f32; 256]) -> [(usize, f32); 8] {
    let mut ranked: Vec<_> = scores.iter().copied().enumerate().collect();
    ranked.sort_unstable_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
    ranked[..8].try_into().unwrap()
}

fn check_scores(scores: &[f32; 256]) -> Result<()> {
    if scores.iter().all(|s| s.is_finite()) {
        Ok(())
    } else {
        Err(RibnError::Execution("non-finite Qwen4 router".into()))
    }
}

/// Apply decode normalization to fixed router logits.
pub fn select_decode(scores: [f32; 256], math: &mut Math<'_>) -> Result<[(usize, f32); 8]> {
    check_scores(&scores)?;
    let mut experts = top_eight(&scores);
    let best = experts[0].1;
    let mut mass = experts.map(|(_, score)| score - best);
    math(Pointwise::Exp, &mut mass);
    let inv = tree_sum(mass).recip();
    for ((_, s), value) in experts.iter_mut().zip(mass) {
        *s = value * inv;
    }
    Ok(experts)
}

/// Prefill normalizes all experts before selection, then renormalizes the
/// selected probabilities in rank order. Both roundings affect BF16 sums.
pub fn select_prefill(mut scores: [f32; 256], math: &mut Math<'_>) -> Result<[(usize, f32); 8]> {
    check_scores(&scores)?;
    let best = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    for s in &mut scores {
        *s -= best;
    }
    math(Pointwise::Exp, &mut scores);
    let groups: [f32; 8] = std::array::from_fn(|i| tree_sum(scores.as_chunks::<32>().0[i]));
    let inv = tree_sum(groups).recip();
    let mut experts = top_eight(&scores.map(|s| s * inv));
    let scale = experts.iter().map(|e| e.1).sum::<f32>().recip();
    for (_, p) in &mut experts {
        *p *= scale;
    }
    Ok(experts)
}

/// A single packed `SwiGLU` expert. Shared uses `Q8_0` throughout; routed uses
/// `IQ4_XS` gate/up and `Q4_K` down. The loader need not stage all 256 experts.
pub struct Expert {
    pub gate: Vec<u8>,
    pub up: Vec<u8>,
    pub down: Vec<u8>,
}
impl Expert {
    fn forward(
        &self,
        x: &[Activation],
        shared_batch: Option<DenseBatch>,
        math: &mut Math<'_>,
    ) -> Result<Vec<f32>> {
        let shared = shared_batch.is_some();
        let first = match shared_batch {
            None => Format::Iq4Xs,
            Some(DenseBatch::Short) => Format::Q8SharedSwiGlu,
            Some(DenseBatch::Unsplit) => Format::Q8(1),
        };
        let mut gate = first.project(&self.gate, x, 512)?;
        let up = first.project(&self.up, x, 512)?;
        // Shared dense SiLU divides directly. Routed SwiGLU rounds the
        // sigmoid first, then multiplies the gate and up values in order.
        if shared {
            math(Pointwise::Silu, &mut gate);
        } else {
            let mut sig = gate.clone();
            math(Pointwise::Sigmoid, &mut sig);
            for (g, s) in gate.iter_mut().zip(sig) {
                *g *= s;
            }
        }
        let act: Vec<_> = gate.into_iter().zip(up).map(|(g, u)| bits(g * u)).collect();
        if shared {
            Format::Q8(1).project(&self.down, &quantize(&act)?, 2048)
        } else {
            self.routed_down(&act)
        }
    }

    /// Single routed decode expert, before weighting and rank reduction.
    pub fn routed_decode(&self, x: &Hidden, math: &mut Math<'_>) -> Result<Vec<f32>> {
        self.forward(&quantize_with(x, true)?, None, math)
    }

    /// Prefill routed gate/up activation on a decoded hidden row.
    pub fn routed_prefill_activation(&self, x: &Hidden, math: &mut Math<'_>) -> Result<Vec<u16>> {
        let input = quantize(x)?;
        let mut gate = prefill_iq4_xs(&self.gate, &input, 512)?;
        let up = prefill_iq4_xs(&self.up, &input, 512)?;
        let mut sig = gate.clone();
        math(Pointwise::Sigmoid, &mut sig);
        for (g, s) in gate.iter_mut().zip(sig) {
            *g *= s;
        }
        Ok(gate.into_iter().zip(up).map(|(g, u)| bits(g * u)).collect())
    }

    /// Prefill routed expert on a decoded hidden row using the Q8-Q4_K path.
    pub fn routed_prefill(&self, x: &Hidden, math: &mut Math<'_>) -> Result<Vec<f32>> {
        let activation = self.routed_prefill_activation(x, math)?;
        self.prefill_routed_down(&activation)
    }

    /// Prefill shared expert on a decoded hidden row.
    pub fn shared_prefill(&self, x: &Hidden, math: &mut Math<'_>) -> Result<Vec<f32>> {
        let activation = quantize(x)?;
        self.forward(&activation, Some(DenseBatch::Short), math)
    }

    /// Decode a routed expert's BF16 activation with the direct `Q4_K` kernel arithmetic.
    pub fn routed_down(&self, activation: &[u16]) -> Result<Vec<f32>> {
        down_q4(&self.down, activation)
    }

    /// Prefill a routed expert's BF16 activation with the Q8-quantized `Q4_K` kernel arithmetic.
    pub fn prefill_routed_down(&self, activation: &[u16]) -> Result<Vec<f32>> {
        prefill_down_q4(&self.down, activation)
    }
}

/// Reduce one token's eight BF16 down-projection rows in router rank order.
/// Seppia's prefill combine kernel rounds each product and sum to FP32
/// separately, then rounds once to BF16 before adding the shared expert.
/// Decode instead uses two interleaved partial sums in the `Q4_K` down path.
pub fn prefill_routed(slots: &[Hidden; 8], weights: &[f32; 8]) -> Result<Hidden> {
    let mut sums = slots[0].map(|x| bf(x) * weights[0]);
    for (slot, weight) in slots[1..].iter().zip(&weights[1..]) {
        for (sum, &value) in sums.iter_mut().zip(slot) {
            *sum += bf(value) * weight;
        }
    }
    let row = sums.map(bits);
    if row.iter().any(|&x| !bf(x).is_finite()) {
        return Err(RibnError::Execution("non-finite prefill expert sum".into()));
    }
    Ok(row)
}

/// Prefill routed sum in router rank order.
pub fn prefill_routed_update(
    x: &Hidden,
    routing: &Routing,
    math: &mut Math<'_>,
    mut load: impl FnMut(usize) -> Result<Expert>,
) -> Result<Hidden> {
    let mut slots = vec![[0u16; 2048]; 8];
    for (rank, (id, _)) in routing.experts.into_iter().enumerate() {
        let values = load(id)?.routed_prefill(x, math)?;
        slots[rank] = std::array::from_fn(|i| bits(values[i]));
    }
    let weights: [f32; 8] = std::array::from_fn(|i| routing.experts[i].1);
    prefill_routed(slots.as_slice().try_into().unwrap(), &weights)
}

// Group only the evaluation order. Each result returns to its original
// (token, rank) slot before any weighted sum, including when ranks change.
fn expert_groups(routes: &[Routing]) -> Vec<Vec<(usize, usize)>> {
    let mut groups = vec![Vec::new(); 256];
    for (row, route) in routes.iter().enumerate() {
        for (rank, (id, _)) in route.experts.into_iter().enumerate() {
            groups[id].push((row, rank));
        }
    }
    groups
}

/// One packed expert at a time, plus eight BF16 rows per prompt token
/// (2 MiB of slots at the 64-token reference limit).
pub(super) fn prefill_grouped(
    inputs: &[Hidden],
    routes: &[Routing],
    math: &mut Math<'_>,
    mut load: impl FnMut(usize) -> Result<Expert>,
) -> Result<Vec<Hidden>> {
    assert_eq!(inputs.len(), routes.len());
    let mut slots = vec![[0u16; 2048]; routes.len() * 8];
    for (id, group) in expert_groups(routes).into_iter().enumerate() {
        if group.is_empty() {
            continue;
        }
        let expert = load(id)?;
        for (row, rank) in group {
            let values = expert.routed_prefill(&inputs[row], math)?;
            slots[row * 8 + rank] = std::array::from_fn(|i| bits(values[i]));
        }
    }
    slots
        .as_chunks::<8>()
        .0
        .iter()
        .zip(routes)
        .map(|(rows, route)| prefill_routed(rows, &route.experts.map(|(_, weight)| weight)))
        .collect()
}

#[test]
fn grouping_preserves_token_and_rank_for_reused_experts() {
    let route = |ids: [usize; 8]| Routing {
        experts: ids.map(|id| (id, 0.125)),
        shared_logit: 0.,
    };
    let groups = expert_groups(&[
        route([255, 2, 3, 4, 5, 6, 7, 8]),
        route([8, 0, 255, 3, 4, 5, 6, 7]),
    ]);
    assert_eq!(groups.iter().filter(|g| !g.is_empty()).count(), 9);
    assert_eq!(groups.iter().map(Vec::len).sum::<usize>(), 16);
    assert_eq!(groups[255], [(0, 0), (1, 2)]);
    assert_eq!(groups[8], [(0, 7), (1, 0)]);
    assert_eq!(groups[0], [(1, 1)]);
}

/// Full prefill mixture-of-experts update before branch injection. Shared and routed terms
/// are combined once in order with the prefill kernel's rounding.
pub fn combine_prefill(
    x: &Hidden,
    batch: DenseBatch,
    routing: &Routing,
    shared: &Expert,
    math: &mut Math<'_>,
    mut load: impl FnMut(usize) -> Result<Expert>,
) -> Result<Hidden> {
    let routed = prefill_routed_update(x, routing, math, &mut load)?;
    add_shared(x, batch, routing, shared, &routed, math)
}

pub(super) fn add_shared(
    x: &Hidden,
    batch: DenseBatch,
    routing: &Routing,
    shared: &Expert,
    routed: &Hidden,
    math: &mut Math<'_>,
) -> Result<Hidden> {
    let shared_out = shared.forward(&quantize(x)?, Some(batch), math)?;
    let gate = Pointwise::Sigmoid.scalar(math, routing.shared_logit);
    Ok(std::array::from_fn(|i| {
        bits(gate.mul_add(shared_out[i], bf(routed[i])))
    }))
}

/// A complete routed expert on one decode row, before rank reduction.
pub trait DecodeExpert {
    fn project(&mut self, expert: &Expert, x: &Hidden) -> Result<Hidden>;
}

pub fn combine(
    x: &Hidden,
    routing: &Routing,
    shared: &Expert,
    math: &mut Math<'_>,
    mut load: impl FnMut(usize) -> Result<Expert>,
) -> Result<Hidden> {
    let act = quantize_with(x, true)?;
    combine_with(x, routing, shared, math, |id, math| {
        load(id)?.forward(&act, None, math)
    })
}

pub(super) fn combine_with<Row: IntoIterator<Item = f32>>(
    x: &Hidden,
    routing: &Routing,
    shared: &Expert,
    math: &mut Math<'_>,
    mut project: impl FnMut(usize, &mut Math<'_>) -> Result<Row>,
) -> Result<Hidden> {
    let act = quantize(x)?;
    let shared = shared.forward(&act, Some(DenseBatch::Short), math)?;
    let mut routed = [[0.; 2048]; 2];
    for (rank, (id, weight)) in routing.experts.into_iter().enumerate() {
        let values = project(id, math)?;
        for (dst, v) in routed[rank % 2].iter_mut().zip(values) {
            *dst += weight * v;
        }
    }
    let gate = Pointwise::Sigmoid.scalar(math, routing.shared_logit);
    let combined =
        std::array::from_fn(|i| bits(gate.mul_add(shared[i], round(routed[0][i] + routed[1][i]))));
    if combined.iter().any(|&v| !bf(v).is_finite()) {
        return Err(RibnError::Execution("non-finite expert output".into()));
    }
    Ok(combined)
}
