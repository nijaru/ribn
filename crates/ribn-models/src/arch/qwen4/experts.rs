//! Single-token CPU reference for the pinned GGUF feed-forward path.
//! Packed matrices stay in GGML row order. Only the selected expert slices
//! need to be accessible together with the shared and hyper-connection weights.
use ribn_core::dtype::{bf16_to_f32 as bf, f32_to_bf16 as bits, fp16_to_f32};
use ribn_core::weights::IQ4_LEVELS;
use ribn_core::{Result, RibnError};

pub type Hidden = [u16; 2048];
pub type Branches = [Hidden; 4];

fn round(x: f32) -> f32 {
    bf(bits(x))
}
fn sigmoid(x: f32) -> f32 {
    1. / (1. + (-x).exp())
}
fn half(x: &[u8]) -> f32 {
    fp16_to_f32(u16::from_le_bytes([x[0], x[1]]))
}

struct Activation {
    scale: f32,
    values: [i32; 32],
}
fn quantize(x: &[u16]) -> Result<Vec<Activation>> {
    if x.iter().any(|&v| !bf(v).is_finite()) {
        return Err(RibnError::Execution("non-finite Q8 activation".into()));
    }
    let (blocks, rest) = x.as_chunks::<32>();
    assert!(rest.is_empty());
    Ok(blocks
        .iter()
        .map(|b| {
            let max = b.iter().map(|&v| bf(v).abs()).fold(0., f32::max);
            let inv = if max > 0. { 127. / max } else { 0. };
            Activation {
                scale: max * (1. / 127.),
                values: b.map(|v| {
                    let scaled = if inv.is_finite() {
                        bf(v) * inv
                    } else {
                        bf(v) / max * 127.
                    };
                    scaled.round_ties_even() as i32
                }),
            }
        })
        .collect())
}

#[derive(Clone, Copy)]
enum Format {
    Q8,
    Q6K,
    Iq4Xs,
}
impl Format {
    fn bytes(self) -> usize {
        match self {
            Self::Q8 => 34,
            Self::Q6K => 210,
            Self::Iq4Xs => 136,
        }
    }
    fn dot(self, b: &[u8], xs: &[Activation]) -> f32 {
        if matches!(self, Self::Q8) {
            let dot: i32 = xs[0]
                .values
                .iter()
                .zip(&b[2..])
                .map(|(x, &w)| x * i32::from(w.cast_signed()))
                .sum();
            return (xs[0].scale * half(b)) * dot as f32;
        }
        let mut sum = 0.;
        for (g, x) in xs.iter().enumerate() {
            let mut dot = 0;
            let scale = match self {
                Self::Q8 => unreachable!(),
                Self::Q6K => {
                    // Two independent 16-element scales per activation group.
                    for (j, &a) in x.values.iter().enumerate() {
                        let lo = (b[g / 4 * 64 + g % 2 * 32 + j] >> (g / 2 % 2 * 4)) & 15;
                        let hi = (b[128 + g / 4 * 32 + j] >> (g % 4 * 2)) & 3;
                        dot += a
                            * (i32::from(lo | hi << 4) - 32)
                            * i32::from(b[192 + g * 2 + j / 16].cast_signed());
                    }
                    half(&b[208..])
                }
                Self::Iq4Xs => {
                    let lo = (b[4 + g / 2] >> (g % 2 * 4)) & 15;
                    let hi = (b[2 + g / 4] >> (g % 4 * 2)) & 3;
                    for (j, &a) in x.values.iter().enumerate() {
                        let code = (b[8 + 16 * g + j % 16] >> (j / 16 * 4)) & 15;
                        dot += a * i32::from(IQ4_LEVELS[usize::from(code)]);
                    }
                    half(b) * (f32::from(lo | hi << 4) - 32.)
                }
            };
            sum += (scale * x.scale) * dot as f32;
        }
        sum
    }
    fn project(self, data: &[u8], x: &[Activation], rows: usize) -> Result<Vec<f32>> {
        let stride = if matches!(self, Self::Q8) { 1 } else { 8 };
        let width = x.len() / stride * self.bytes();
        if width == 0 || !x.len().is_multiple_of(stride) || data.len() != width * rows {
            return Err(RibnError::TensorFormat(
                "wrong packed Qwen4 matrix size".into(),
            ));
        }
        data.chunks_exact(width)
            .map(|row| {
                let y = row
                    .chunks_exact(self.bytes())
                    .zip(x.chunks_exact(stride))
                    .map(|(b, xs)| self.dot(b, xs))
                    .sum();
                let y = round(y);
                if !y.is_finite() {
                    return Err(RibnError::Execution("non-finite packed projection".into()));
                }
                Ok(y)
            })
            .collect()
    }
}

/// Inject the same projected update into four independently weighted branches.
pub fn inject(state: &mut Branches, update: &Hidden, weights: [f32; 4]) {
    for (branch, w) in state.iter_mut().zip(weights) {
        for (dst, &x) in branch.iter_mut().zip(update) {
            *dst = bits(w.mul_add(bf(x), bf(*dst)));
        }
    }
}

pub struct Mixer<'a> {
    pub norm: &'a [[f32; 2048]; 4],
    pub down_inject_q8: &'a [u8],
    pub up_q6: &'a [u8],
}
impl Mixer<'_> {
    /// Normalize each branch separately. The fused down projection ends with
    /// four injection logits, not additional low-rank hidden channels.
    pub fn mix(&self, state: &Branches) -> Result<(Hidden, [f32; 4])> {
        let mut normalized = Vec::with_capacity(8192);
        for (branch, weight) in state.iter().zip(self.norm) {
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
            let inv = (ss / 2048. + super::EPS).sqrt().recip();
            normalized.extend(
                branch
                    .iter()
                    .zip(weight)
                    .map(|(&x, w)| bits(bf(x) * inv * w)),
            );
        }
        let raw = Format::Q8.project(self.down_inject_q8, &quantize(&normalized)?, 260)?;
        let inject = std::array::from_fn(|i| 2. * sigmoid(raw[256 + i] * 0.25));
        let lo: Vec<_> = raw[..256]
            .iter()
            .map(|v| {
                let x = v * 0.25;
                bits(x / (1. + (-x).exp()))
            })
            .collect();
        let gates = Format::Q6K.project(self.up_q6, &quantize(&lo)?, 8192)?;
        let mixed = std::array::from_fn(|j| {
            let mut sum = 0.;
            for i in (j..8192).step_by(2048) {
                sum = bf(normalized[i]).mul_add(sigmoid(gates[i]), sum);
            }
            bits(sum * 0.25)
        });
        Ok((mixed, inject))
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

/// Scale only the selected logits to unit mass. Shared gating is independent.
pub fn route(x: &Hidden, router: &[Hidden; 256], shared: &Hidden) -> Result<Routing> {
    let dot = |w: &Hidden| x.iter().zip(w).map(|(&a, &b)| bf(a) * bf(b)).sum::<f32>();
    let mut scores: Vec<_> = router.iter().map(dot).enumerate().collect();
    let shared_logit = round(dot(shared));
    if !shared_logit.is_finite() || scores.iter().any(|(_, s)| !s.is_finite()) {
        return Err(RibnError::Execution("non-finite Qwen4 router".into()));
    }
    scores.sort_unstable_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
    let mut experts: [(usize, f32); 8] = scores[..8].try_into().unwrap();
    let best = experts[0].1;
    let mut sum = 0.;
    for (_, s) in &mut experts {
        *s = (*s - best).exp();
        sum += *s;
    }
    for (_, s) in &mut experts {
        *s /= sum;
    }
    Ok(Routing {
        experts,
        shared_logit,
    })
}

// The pinned one-token Q4_K down kernel consumes BF16 directly, not
// requantized Q8. It accumulates even/odd elements separately in BF16.
fn down_q4(data: &[u8], x: &[u16]) -> Result<Vec<f32>> {
    if data.len() != 2048 * 288 || x.len() != 512 {
        return Err(RibnError::TensorFormat("wrong Q4_K down size".into()));
    }
    data.as_chunks::<288>()
        .0
        .iter()
        .map(|row| {
            let mut partial = [0f32; 16];
            for (block, b) in row.as_chunks::<144>().0.iter().enumerate() {
                for g in 0..8 {
                    let (sc, min) = if g < 4 {
                        (b[4 + g] & 63, b[8 + g] & 63)
                    } else {
                        (
                            (b[8 + g] & 15) | ((b[g] >> 6) << 4),
                            (b[8 + g] >> 4) | ((b[4 + g] >> 6) << 4),
                        )
                    };
                    let scale = half(b) * f32::from(sc);
                    let offset = half(&b[2..]) * f32::from(min);
                    for part in 0..2 {
                        let mut dot = [0.; 2];
                        let mut sum = [0.; 2];
                        for j in (16 * part..16 * part + 16).step_by(4) {
                            let base = 256 * block + 32 * g + j;
                            for lane in 0..2 {
                                let a = bf(x[base + lane]);
                                let c = bf(x[base + lane + 2]);
                                sum[lane] = round(sum[lane] + round(a + c));
                                for (i, v) in [(j + lane, a), (j + lane + 2, c)] {
                                    let q = (b[16 + 32 * (g / 2) + i] >> (4 * (g % 2))) & 15;
                                    dot[lane] = round(f32::from(q).mul_add(v, dot[lane]));
                                }
                            }
                        }
                        partial[block * 8 + g / 2 * 2 + part] +=
                            scale.mul_add(dot[0] + dot[1], -offset * (sum[0] + sum[1]));
                    }
                }
            }
            for width in [8, 4, 2, 1] {
                for i in 0..width {
                    partial[i] += partial[i + width];
                }
            }
            let value = round(partial[0]);
            if !value.is_finite() {
                return Err(RibnError::Execution("non-finite Q4_K projection".into()));
            }
            Ok(value)
        })
        .collect()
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
        let first = if shared { Format::Q8 } else { Format::Iq4Xs };
        let gate = first.project(&self.gate, x, 512)?;
        let up = first.project(&self.up, x, 512)?;
        let act: Vec<_> = gate
            .into_iter()
            .zip(up)
            .map(|(g, u)| bits(g * sigmoid(g) * u))
            .collect();
        if shared {
            Format::Q8.project(&self.down, &quantize(&act)?, 2048)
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
    let mut routed = [0.; 2048];
    for (id, weight) in routing.experts {
        let values = load(id)?.forward(&act, false)?;
        for (dst, v) in routed.iter_mut().zip(values) {
            *dst += weight * v;
        }
    }
    let gate = sigmoid(routing.shared_logit);
    let combined = std::array::from_fn(|i| bits(gate.mul_add(shared[i], round(routed[i]))));
    if combined.iter().any(|&v| !bf(v).is_finite()) {
        return Err(RibnError::Execution("non-finite expert output".into()));
    }
    Ok(combined)
}

#[cfg(test)]
mod tests {
    use super::*;

    // Independent dot products from gguf 0.19.0 dequantize_blocks.
    fn block(n: usize) -> Vec<u8> {
        let mut b: Vec<_> = (0..n).map(|i| (i * 29 + 13) as u8).collect();
        let j = if n == 210 { 208 } else { 0 };
        b[j..j + 2].copy_from_slice(&[0, 40]);
        b
    }

    #[test]
    fn packed_dot_products() {
        let x: Vec<_> = (0..256)
            .map(|i| {
                bits(if i % 32 == 0 {
                    127.
                } else {
                    (i * 17 % 253) as f32 - 126.
                })
            })
            .collect();
        let q = quantize(&x).unwrap();
        for (format, expected) in [
            (Format::Iq4Xs, -6760.75f32),
            (Format::Q6K, -340_377. / 32.),
            (Format::Q8, 601.6875),
        ] {
            let b = block(format.bytes());
            let act = if matches!(format, Format::Q8) {
                &q[..1]
            } else {
                &q
            };
            assert_eq!(format.dot(&b, act).to_bits(), expected.to_bits());
            assert!(format.project(&b[1..], act, 1).is_err());
        }
        assert!(quantize(&[bits(f32::NAN); 32]).is_err());
        assert_eq!(quantize(&[1; 32]).unwrap()[0].values, [127; 32]);
        assert_eq!(quantize(&[0; 32]).unwrap()[0].values, [0; 32]);
    }

    #[test]
    fn direct_q4_down_uses_both_scales_and_signed_activations() {
        let mut b = block(144);
        b[2..4].copy_from_slice(&[0, 36]);
        let mut x = [0; 512];
        for (i, v) in x[..256].iter_mut().enumerate() {
            *v = bits((i * 17 % 9) as f32 - 4.);
        }
        assert!(down_q4(&b, &x).is_err());
        let y = down_q4(&b.repeat(4096), &x).unwrap();
        assert!(y.iter().all(|&v| bits(v) == bits(108.375)));
    }
}
