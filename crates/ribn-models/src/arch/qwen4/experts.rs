//! Single-token CPU reference for the pinned GGUF feed-forward path.
//! Packed matrices stay in GGML row order. Only the selected expert slices
//! need to be accessible together with the shared and hyper-connection weights.
use super::Activation as Pointwise;
use super::packed::{Activation, Format, down_q4, quantize, quantize_with, round, tree_sum};
use super::shard::{Kind, Shard};
use ribn_core::dtype::{bf16_to_f32 as bf, f32_to_bf16 as bits};
use ribn_core::{Result, RibnError};

pub type Hidden = [u16; 2048];
pub type Branches = [Hidden; 4];

fn sigmoid(x: f32) -> f32 {
    1. / (1. + (-x).exp())
}

/// Inject the same projected update into four independently weighted branches.
pub fn inject(state: &mut Branches, update: &Hidden, weights: [f32; 4]) {
    for (branch, w) in state.iter_mut().zip(weights) {
        for (dst, &x) in branch.iter_mut().zip(update) {
            *dst = bits(w.mul_add(bf(x), bf(*dst)));
        }
    }
}

pub(super) fn normalize(state: &Branches, weights: &[f32]) -> Vec<u16> {
    let mut normalized = Vec::with_capacity(8192);
    for (branch, weight) in state.iter().zip(weights.as_chunks::<2048>().0) {
        // Match the grouped RMS reduction before BF16 and Q8 rounding:
        // eight channels per lane, 32 lanes per warp, then four warp pairs.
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
        let ss = sums
            .as_chunks::<2>()
            .0
            .iter()
            .map(|p| p[0] + p[1])
            .sum::<f32>();
        let inv = f64::from(ss / 2048. + super::EPS).sqrt().recip() as f32;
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
        self.mix_with(state, Pointwise::host)
    }

    pub fn mix_with(
        &self,
        state: &Branches,
        mut activate: impl FnMut(Pointwise, &mut [f32]),
    ) -> Result<(Hidden, [f32; 4])> {
        let normalized = normalize(state, &self.norm);
        let raw = Format::Q8(16).project(&self.down_inject_q8, &quantize(&normalized)?, 260)?;
        let mut inject = std::array::from_fn(|i| raw[256 + i] * 0.25);
        activate(Pointwise::Sigmoid, &mut inject);
        let inject = inject.map(|x| 2. * x);
        Ok((
            mix_branches(&normalized, &raw, Format::Q6K, &self.up_q6, activate)?,
            inject,
        ))
    }
}

fn mix_branches(
    normalized: &[u16],
    raw: &[f32],
    format: Format,
    up: &[u8],
    mut activate: impl FnMut(Pointwise, &mut [f32]),
) -> Result<Hidden> {
    let mut lo: Vec<_> = raw[..256].iter().map(|v| v * 0.25).collect();
    activate(Pointwise::Silu, &mut lo);
    let lo: Vec<_> = lo.into_iter().map(bits).collect();
    let mut gates = format.project(up, &quantize(&lo)?, 8192)?;
    activate(Pointwise::Sigmoid, &mut gates);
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
        let normalized = normalize(state, &self.norm);
        let raw = Format::Q8(16).project(&self.down, &quantize(&normalized)?, 256)?;
        mix_branches(&normalized, &raw, Format::Q8(1), &self.up, Pointwise::host)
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
    pub fn dispatch(&self, x: &Hidden) -> Result<Routing> {
        route(
            x,
            self.weights.as_chunks::<2048>().0.try_into().unwrap(),
            self.shared.as_slice().try_into().unwrap(),
        )
    }
}

/// Scale only the selected logits to unit mass. Shared gating is independent.
pub fn route(x: &Hidden, router: &[Hidden; 256], shared: &Hidden) -> Result<Routing> {
    let dot = |w: &Hidden| {
        x.as_chunks::<256>()
            .0
            .iter()
            .zip(w.as_chunks::<256>().0)
            .map(|(x, w)| {
                let lanes: [f32; 32] = std::array::from_fn(|i| {
                    (i * 8..i * 8 + 8).fold(0., |acc, j| bf(x[j]).mul_add(bf(w[j]), acc))
                });
                tree_sum(lanes)
            })
            .sum::<f32>()
    };
    let mut scores: Vec<_> = router.iter().map(dot).enumerate().collect();
    let shared_logit = round(dot(shared));
    if !shared_logit.is_finite() || scores.iter().any(|(_, s)| !s.is_finite()) {
        return Err(RibnError::Execution("non-finite Qwen4 router".into()));
    }
    scores.sort_unstable_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
    let mut experts: [(usize, f32); 8] = scores[..8].try_into().unwrap();
    let best = experts[0].1;
    for (_, s) in &mut experts {
        *s = (*s - best).exp();
    }
    let inv = tree_sum(experts.map(|p| p.1)).recip();
    for (_, s) in &mut experts {
        *s *= inv;
    }
    Ok(Routing {
        experts,
        shared_logit,
    })
}

/// A single packed `SwiGLU` expert. Shared uses `Q8_0` throughout; routed uses
/// `IQ4_XS` gate/up and `Q4_K` down. The loader need not stage all 256 experts.
pub struct Expert {
    pub gate: Vec<u8>,
    pub up: Vec<u8>,
    pub down: Vec<u8>,
}
impl Expert {
    fn forward(&self, x: &[Activation], shared: bool) -> Result<Vec<f32>> {
        let first = if shared { Format::Q8(8) } else { Format::Iq4Xs };
        let gate = first.project(&self.gate, x, 512)?;
        let up = first.project(&self.up, x, 512)?;
        let act: Vec<_> = gate
            .into_iter()
            .zip(up)
            .map(|(g, u)| bits(g * sigmoid(g) * u))
            .collect();
        if shared {
            Format::Q8(1).project(&self.down, &quantize(&act)?, 2048)
        } else {
            down_q4(&self.down, &act)
        }
    }
}

pub fn combine(
    x: &Hidden,
    routing: &Routing,
    shared: &Expert,
    mut load: impl FnMut(usize) -> Result<Expert>,
) -> Result<Hidden> {
    let act = quantize(x)?;
    let shared = shared.forward(&act, true)?;
    let act = quantize_with(x, true)?;
    let mut routed = [[0.; 2048]; 2];
    for (rank, (id, weight)) in routing.experts.into_iter().enumerate() {
        let values = load(id)?.forward(&act, false)?;
        for (dst, v) in routed[rank % 2].iter_mut().zip(values) {
            *dst += weight * v;
        }
    }
    let gate = sigmoid(routing.shared_logit);
    let combined =
        std::array::from_fn(|i| bits(gate.mul_add(shared[i], round(routed[0][i] + routed[1][i]))));
    if combined.iter().any(|&v| !bf(v).is_finite()) {
        return Err(RibnError::Execution("non-finite expert output".into()));
    }
    Ok(combined)
}
