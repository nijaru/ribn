//! Single-token CPU oracles between the input and output projections.
//! Shapes and head order are specific to the pinned GGUF, not `SafeTensors`.
use super::{EPS, IndexTail, delta_step, pack, select_blocks};
use ribn_core::dtype::{bf16_to_f32 as bf, f32_to_bf16 as bits, fp8_e4m3_to_f32};
use ribn_core::dtype::{f32_to_fp16, fp16_to_f32};
use ribn_core::{Result, RibnError};

pub type Matrix = [[f32; 128]; 128];
pub type Heads = [[u16; 128]; 32];

pub struct GdnWeights<'a> {
    pub filter: &'a [[f32; 4]; 8192],
    pub negative_rate: &'a [f32; 32],
    pub bias: &'a [f32; 32],
    pub norm: &'a [f32; 128],
}

pub struct GdnInput<'a> {
    pub qkv: &'a [u16; 8192],
    pub z: &'a Heads,
    pub a: &'a [u16; 32],
    pub b: &'a [u16; 32],
}

fn sigmoid(x: f32) -> f32 {
    1. / (1. + (-x).exp())
}

/// Consume the oldest history row, then append the raw (not convolved) input.
pub fn recurrent(
    weights: &GdnWeights<'_>,
    input: &GdnInput<'_>,
    history: &mut [[f32; 8192]; 3],
    state: &mut [Matrix; 32],
    conv: &mut [[u16; 128]; 64],
    out: &mut Heads,
    activate: impl FnOnce(super::Activation, &mut [f32]),
) {
    let mut sums = vec![0.; 8192];
    for (i, dst) in sums.iter_mut().enumerate() {
        let w = weights.filter[i];
        let x = bf(input.qkv[i]);
        let mut sum = w[0] * history[0][i];
        sum = w[1].mul_add(history[1][i], sum);
        sum = w[2].mul_add(history[2][i], sum);
        sum = w[3].mul_add(x, sum);
        *dst = sum;
        history[0][i] = history[1][i];
        history[1][i] = history[2][i];
        history[2][i] = x;
    }
    activate(super::Activation::Silu, &mut sums);
    for (dst, value) in conv.as_flattened_mut().iter_mut().zip(sums) {
        *dst = bits(value);
    }
    for h in 0..32 {
        let a = bf(input.a[h]) + weights.bias[h];
        let softplus = a.max(0.) + (-a.abs()).exp().ln_1p();
        // The second group of 16 value heads reuses the same 16 Q/K heads.
        let key = h % 16;
        let y = delta_step(
            &mut state[h],
            &conv[key],
            &conv[16 + key],
            &conv[32 + h],
            weights.negative_rate[h] * softplus,
            sigmoid(bf(input.b[h])),
        )
        .map(|x| bf(bits(x)));
        let inv = (super::warp_dot(&y, &y) / 128. + EPS).sqrt().recip();
        for (i, &v) in y.iter().enumerate() {
            out[h][i] = bits(v * inv * weights.norm[i] * sigmoid(bf(input.z[h][i])));
        }
    }
}

/// Unlike the pooled key path, the projected heads round to BF16 before rotation.
fn prepare<const N: usize>(src: &[u16], weight: &[f32; N], position: usize) -> [u16; N] {
    let mut sums = [0.; 8];
    for (sum, warp) in sums.iter_mut().zip(src.as_chunks::<32>().0) {
        *sum = super::packed::tree_sum(warp.map(|v| bf(v) * bf(v)));
    }
    let ss = super::packed::tree_sum(sums);
    let inv = (ss / N as f32 + EPS).sqrt().recip();
    let mut dst = std::array::from_fn(|j| bits(bf(src[j]) * inv * weight[j]));
    let step = (-10_000_000f64.ln() / 32.) as f32;
    for j in 0..32 {
        let (s, c) = (position as f32 * (j as f32 * step).exp()).sin_cos();
        let (x, y) = (bf(dst[j]), bf(dst[j + 32]));
        dst[j] = bits(x.mul_add(c, -y * s));
        dst[j + 32] = bits(x.mul_add(s, y * c));
    }
    dst
}

pub struct AttentionWeights<'a> {
    pub query: &'a [f32; 256],
    pub key: &'a [f32; 256],
    pub index_query: &'a [f32; 128],
    pub index_key: &'a [f32; 128],
}

pub struct AttentionInput<'a> {
    pub query_gate: &'a [[u16; 512]; 16],
    pub key: &'a [[u16; 256]; 2],
    pub value: &'a [[u16; 256]; 2],
    pub index_query: &'a [[u16; 128]; 4],
    pub index_key: &'a [u16; 128],
}

pub type KvRow = [[u8; 256]; 2];
pub type AttentionHeads = [[u16; 256]; 16];

/// Contiguous CPU reference history for one layer, not a device allocation plan.
pub struct AttentionHistory {
    keys: Vec<KvRow>,
    values: Vec<KvRow>,
    pool: Vec<[u8; 128]>,
    tail: IndexTail,
}

// Model the warp MMA's eight-product groups: align to a shared exponent,
// truncate shifted mantissas and normalize the sum toward zero.
fn mma8(acc: f32, products: [f32; 8]) -> f32 {
    if !acc.is_finite() || products.iter().any(|p| !p.is_finite()) {
        return f32::NAN;
    }
    let max = products.iter().map(|p| p.abs()).fold(acc.abs(), f32::max);
    if max == 0. {
        return 0.;
    }
    let unit = f64::from_bits((u64::from(max.to_bits() >> 23) + 1023 - 127 - 24) << 52);
    let sum = products
        .iter()
        .chain([&acc])
        .map(|&p| (f64::from(p) / unit) as i64)
        .sum::<i64>() as f64
        * unit;
    let rounded = sum as f32;
    if f64::from(rounded).abs() > sum.abs() {
        f32::from_bits(rounded.to_bits() - 1)
    } else {
        rounded
    }
}
impl AttentionHistory {
    /// Restore only complete keys and the unpooled raw suffix, oldest first.
    pub fn restore(
        keys: Vec<KvRow>,
        values: Vec<KvRow>,
        pool: Vec<[u8; 128]>,
        suffix: &[[f32; 128]],
    ) -> Result<Self> {
        let n = keys.len();
        if values.len() != n || pool.len() != n / 4 || suffix.len() != n % 4 || n > 262_144 {
            return Err(RibnError::InvalidArgument(
                "inconsistent QSA continuation".into(),
            ));
        }
        let mut tail = IndexTail {
            tokens: n as u32,
            ..Default::default()
        };
        for raw in suffix {
            for (x, y) in tail.sum.iter_mut().zip(raw) {
                *x += y;
            }
        }
        Ok(Self {
            keys,
            values,
            pool,
            tail,
        })
    }

    #[must_use]
    pub fn pool(&self) -> &[[u8; 128]] {
        &self.pool
    }

    #[must_use]
    pub fn last_kv(&self) -> Option<(&KvRow, &KvRow)> {
        self.keys.last().zip(self.values.last())
    }

    /// Return complete blocks in history order for dense attention and rank
    /// order for sparse attention. The unpooled suffix
    /// always participates in attention, independently of the block budget.
    pub fn step(
        &mut self,
        weights: &AttentionWeights<'_>,
        input: &AttentionInput<'_>,
        out: &mut AttentionHeads,
    ) -> Result<Vec<usize>> {
        let pos = self.keys.len();
        if pos >= 262_144 {
            return Err(RibnError::CapacityExceeded(
                "QSA reference context exceeded".into(),
            ));
        }
        let mut tail = self.tail.clone();
        if let Some(block) = tail.push(input.index_key, weights.index_key) {
            self.pool.push(block);
        }
        let n = pos + 1;
        let selected: Vec<usize> = if n > 2048 {
            let q = input
                .index_query
                .map(|head| prepare(&head, weights.index_query, pos));
            match select_blocks(&q, &self.pool, n) {
                Ok(scores) => scores.into_iter().map(|pair| pair.0).collect(),
                Err(e) => {
                    self.pool.truncate(pos / 4);
                    return Err(e);
                }
            }
        } else {
            (0..n / 4).collect()
        };
        self.tail = tail;
        self.keys.push(
            input
                .key
                .map(|head| prepare(&head, weights.key, pos).map(|k| pack(bf(k)))),
        );
        self.values
            .push(input.value.map(|head| head.map(|v| pack(bf(v)))));
        let positions: Vec<_> = selected
            .iter()
            .flat_map(|&b| 4 * b..4 * b + 4)
            .chain(n - n % 4..n)
            .collect();
        for (h, head) in out.iter_mut().enumerate() {
            let (raw, gate) = input.query_gate[h].split_at(256);
            let q = prepare(raw, weights.query, pos).map(bf);
            let group = h / 8;
            let (sums, denom) = self.attend(&q, group, &positions);
            *head = std::array::from_fn(|j| bits(sums[j] * denom.recip() * sigmoid(bf(gate[j]))));
        }
        Ok(selected)
    }

    // Match the pinned FP8 cooperative decode path. Each split has its own
    // running maximum. Only the probability operand of P*V rounds to FP16;
    // rounding a globally normalized probability gives a different result.
    fn attend(&self, query: &[f32; 256], group: usize, positions: &[usize]) -> ([f32; 256], f32) {
        let split_len = positions.len().div_ceil(32).next_multiple_of(16);
        let mut total = [0.; 256];
        let mut denom = 0.;
        let mut partials = Vec::with_capacity(32);
        for split in positions.chunks(split_len) {
            let mut local = [0.; 256];
            let mut mass = 0f32;
            let mut peak = f32::NEG_INFINITY;
            for tile in split.chunks(16) {
                let mut scores = [f32::NEG_INFINITY; 16];
                for (&t, score) in tile.iter().zip(&mut scores) {
                    let parts: [f32; 4] = std::array::from_fn(|i| {
                        let start = i * 64;
                        (start..start + 64).step_by(8).fold(0., |acc, j| {
                            mma8(
                                acc,
                                std::array::from_fn(|k| {
                                    query[j + k] * fp8_e4m3_to_f32(self.keys[t][group][j + k])
                                }),
                            )
                        })
                    });
                    *score = ((parts[0] + parts[1]) + (parts[2] + parts[3]))
                        * (std::f32::consts::LOG2_E / 16.);
                }
                let next = scores.iter().copied().fold(peak, f32::max);
                let factor = (peak - next).exp2();
                peak = next;
                let probabilities = scores.map(|s| (s - peak).exp2());
                mass = mass.mul_add(factor, super::packed::tree_sum(probabilities));
                let half = probabilities.map(|p| fp16_to_f32(f32_to_fp16(p)));
                for (j, v) in local.iter_mut().enumerate() {
                    *v *= factor;
                    for base in [0, 8] {
                        *v = mma8(
                            *v,
                            std::array::from_fn(|k| {
                                tile.get(base + k).map_or(0., |&t| {
                                    half[base + k] * fp8_e4m3_to_f32(self.values[t][group][j])
                                })
                            }),
                        );
                    }
                }
            }
            partials.push((peak, mass, local));
        }
        let global_max = partials
            .iter()
            .map(|p| p.0)
            .fold(f32::NEG_INFINITY, f32::max);
        for (peak, mass, local) in partials {
            let weight = (peak - global_max).exp2();
            denom = mass.mul_add(weight, denom);
            for (acc, v) in total.iter_mut().zip(local) {
                *acc = weight.mul_add(v, *acc);
            }
        }
        (total, denom)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn aligned_products_truncate_before_and_after_accumulation() {
        let tiny = 2f32.powi(-25);
        assert_eq!(mma8(1., [tiny; 8]).to_bits(), 1f32.to_bits());
        let mut terms = [0.; 8];
        terms[0] = -3. * tiny;
        assert_eq!(mma8(-1., terms).to_bits(), (-1f32).to_bits());
        assert!(mma8(f32::NAN, [0.; 8]).is_nan());
    }

    #[test]
    fn attention_rounds_only_local_value_weights() {
        let mut keys = vec![[[0; 256]; 2]; 17];
        let mut values = keys.clone();
        let mut q = [0.; 256];
        q[0] = 16.;
        keys[1][0][0] = pack(-1.);
        values[1][0][0] = pack(1.);
        keys[16][0][0] = pack(1.);
        let history =
            AttentionHistory::restore(keys, values, vec![[0; 128]; 4], &[[0.; 128]]).unwrap();
        let (sum, mass) = history.attend(&q, 0, &(0..17).collect::<Vec<_>>());
        // First split: 15 unit weights and exp(-1). Second: a new maximum.
        let p = (-1f32).exp();
        assert!((sum[0] - 0.367_919_92 * p).abs() < 1e-7);
        assert!((mass - (1. + (15. + p) * p)).abs() < 1e-6);
    }
}
