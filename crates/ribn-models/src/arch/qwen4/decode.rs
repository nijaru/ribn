//! Single-token CPU oracles between the input and output projections.
//! Shapes and head order are specific to the pinned GGUF, not `SafeTensors`.
use super::{EPS, IndexTail, delta_step, pack, select_blocks};
use ribn_core::dtype::{bf16_to_f32 as bf, f32_to_bf16 as bits, fp8_e4m3_to_f32};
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
) {
    for (i, dst) in conv.iter_mut().flatten().enumerate() {
        let w = weights.filter[i];
        let x = bf(input.qkv[i]);
        let mut sum = w[0] * history[0][i];
        sum = w[1].mul_add(history[1][i], sum);
        sum = w[2].mul_add(history[2][i], sum);
        sum = w[3].mul_add(x, sum);
        // Direct division matters: multiplying by the rounded reciprocal can
        // change a BF16 midpoint and every subsequent state update.
        *dst = bits(sum / (1. + (-sum).exp()));
        history[0][i] = history[1][i];
        history[1][i] = history[2][i];
        history[2][i] = x;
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
        let inv = (super::dot(&y, &y) / 128. + EPS).sqrt().recip();
        for (i, &v) in y.iter().enumerate() {
            out[h][i] = bits(v * inv * weights.norm[i] * sigmoid(bf(input.z[h][i])));
        }
    }
}

/// Unlike the pooled key path, the projected heads round to BF16 before rotation.
fn prepare<const N: usize>(src: &[u16], weight: &[f32; N], position: usize) -> [u16; N] {
    let ss = src.iter().map(|&x| bf(x) * bf(x)).sum::<f32>();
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
            let logits: Vec<_> = positions
                .iter()
                .map(|&t| {
                    let k = &self.keys[t][group];
                    q.iter()
                        .zip(k)
                        .map(|(a, &b)| a * fp8_e4m3_to_f32(b))
                        .sum::<f32>()
                        / 16.
                })
                .collect();
            let max = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let mut sums = [0f32; 256];
            let mut denom = 0.;
            for (logit, t) in logits.into_iter().zip(&positions) {
                let p = (logit - max).exp();
                denom += p;
                for (acc, &v) in sums.iter_mut().zip(&self.values[*t][group]) {
                    *acc += p * fp8_e4m3_to_f32(v);
                }
            }
            *head = std::array::from_fn(|j| bits(sums[j] / denom * sigmoid(bf(gate[j]))));
        }
        Ok(selected)
    }
}
