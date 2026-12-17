//! Single-token CPU oracles between the input and output projections.
//! Shapes and head order are specific to the pinned GGUF, not `SafeTensors`.
use super::{
    EPS, IndexTail, Math, Pointwise, SCALE, delta_normalized, pack, qk_norms, select_blocks,
};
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

impl GdnWeights<'_> {
    /// Per-head log decay and update weight, before applying the recurrence.
    pub fn gates(&self, input: &GdnInput<'_>, math: &mut Math<'_>) -> ([f32; 32], [f32; 32]) {
        let mut rates: [f32; 32] = std::array::from_fn(|h| bf(input.a[h]) + self.bias[h]);
        math(Pointwise::Softplus, &mut rates);
        let mut beta = input.b.map(bf);
        math(Pointwise::Sigmoid, &mut beta);
        (
            std::array::from_fn(|h| self.negative_rate[h] * rates[h]),
            beta,
        )
    }
}

/// Consume the oldest history row, then append the raw (not convolved) input.
pub fn recurrent(
    weights: &GdnWeights<'_>,
    input: &GdnInput<'_>,
    history: &mut [[f32; 8192]; 3],
    state: &mut [Matrix; 32],
    conv: &mut [[u16; 128]; 64],
    out: &mut Heads,
    math: &mut Math<'_>,
) {
    recurrent_core(weights, input, history, state, conv, out, math);
    gate_core(weights.norm, input.z, out, math);
}

/// Advance convolution history independently of the choice of GDN scan.
pub fn convolve(
    weights: &GdnWeights<'_>,
    input: &GdnInput<'_>,
    history: &mut [[f32; 8192]; 3],
    conv: &mut [[u16; 128]; 64],
    math: &mut Math<'_>,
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
    math(Pointwise::Silu, &mut sums);
    for (dst, value) in conv.as_flattened_mut().iter_mut().zip(sums) {
        *dst = bits(value);
    }
}

/// Advance the recurrence and materialize its BF16 output before gated `RMSNorm`.
pub fn recurrent_core(
    weights: &GdnWeights<'_>,
    input: &GdnInput<'_>,
    history: &mut [[f32; 8192]; 3],
    state: &mut [Matrix; 32],
    conv: &mut [[u16; 128]; 64],
    core: &mut Heads,
    math: &mut Math<'_>,
) {
    convolve(weights, input, history, conv, math);
    let (log_decay, beta) = weights.gates(input, math);
    recurrent_update(state, conv, &log_decay, &beta, core, math);
}

/// Replay one delta update independently of projection and convolution arithmetic.
pub fn recurrent_update(
    state: &mut [Matrix; 32],
    conv: &[[u16; 128]; 64],
    log_decay: &[f32; 32],
    beta: &[f32; 32],
    core: &mut Heads,
    math: &mut Math<'_>,
) {
    let mut inv = qk_norms(conv);
    math(Pointwise::Rsqrt, &mut inv);
    let qk: [[f32; 128]; 32] = std::array::from_fn(|h| {
        let scale = if h < 16 { SCALE * inv[h] } else { inv[h] };
        conv[h].map(|v| bf(v) * scale)
    });
    let mut decay = *log_decay;
    math(Pointwise::Exp, &mut decay);
    for h in 0..32 {
        let key = h % 16;
        core[h] = delta_normalized(
            &mut state[h],
            &qk[key],
            &qk[16 + key],
            &conv[32 + h],
            decay[h],
            beta[h],
        )
        .map(bits);
    }
}

/// Normalize and gate an already rounded core without advancing the carry.
pub fn gate_core(norm: &[f32; 128], z: &Heads, core: &mut Heads, math: &mut Math<'_>) {
    let mut gates = z.map(|row| row.map(bf));
    math(Pointwise::Sigmoid, gates.as_flattened_mut());
    let mut inv = core.each_ref().map(|head| {
        let y = head.map(bf);
        super::warp_dot(&y, &y) / 128. + EPS
    });
    math(Pointwise::Rsqrt, &mut inv);
    for h in 0..32 {
        for (i, v) in core[h].iter_mut().enumerate() {
            *v = bits(bf(*v) * inv[h] * norm[i] * gates[h][i]);
        }
    }
}

// All projected heads use the same 32 rotation pairs at this position.
// Reduce by a split 2π before evaluating the device's fast sine and cosine.
struct Rotation {
    sin: [f32; 32],
    cos: [f32; 32],
}

impl Rotation {
    fn new(position: usize, math: &mut Math<'_>) -> Self {
        let step = (-10_000_000f64.ln() / 32.) as f32;
        let mut freq: [f32; 32] = std::array::from_fn(|j| j as f32 * step);
        math(Pointwise::Exp, &mut freq);
        let mut sin = freq.map(|f| {
            let angle = position as f32 * f;
            let turns = -(angle * std::f32::consts::TAU.recip()).round_ties_even();
            let hi = f32::from_bits(0x40c9_0fda);
            turns.mul_add(3.019_916e-7, turns.mul_add(hi, angle))
        });
        let mut cos = sin;
        math(Pointwise::Sin, &mut sin);
        math(Pointwise::Cos, &mut cos);
        Self { sin, cos }
    }
}

/// Unlike the pooled key path, the projected heads round to BF16 before rotation.
fn prepare<const N: usize>(
    src: &[u16],
    weight: &[f32; N],
    rotation: &Rotation,
    math: &mut Math<'_>,
) -> [u16; N] {
    let mut sums = [0.; 8];
    for (sum, warp) in sums.iter_mut().zip(src.as_chunks::<32>().0) {
        *sum = super::packed::tree_sum(warp.map(|v| bf(v) * bf(v)));
    }
    let ss = super::packed::tree_sum(sums);
    let inv = Pointwise::Rsqrt.scalar(math, ss / N as f32 + EPS);
    let mut dst = std::array::from_fn(|j| bits(bf(src[j]) * inv * weight[j]));
    for j in 0..32 {
        let (s, c) = (rotation.sin[j], rotation.cos[j]);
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
#[derive(Default)]
pub struct AttentionHistory {
    keys: Vec<KvRow>,
    values: Vec<KvRow>,
    pool: Vec<[u8; 128]>,
    tail: IndexTail,
}

// Model the warp MMA's eight-product groups: align to a shared exponent,
// truncate shifted mantissas and normalize the sum toward zero.
// Tensor cores align the operands' exponent sums before normalization.
fn prefill_mma(acc: f32, pairs: [(f32, f32); 8]) -> f32 {
    let exponent = |x: f32| (x.abs().to_bits() >> 23).cast_signed() - 127;
    let mut largest = exponent(acc);
    let products = pairs.map(|(a, b)| {
        if a != 0. && b != 0. {
            largest = largest.max(exponent(a).max(-126) + exponent(b).max(-126));
        }
        a * b
    });
    aligned_sum(acc, products, largest)
}

fn mma8(acc: f32, products: [f32; 8]) -> f32 {
    let max = products.iter().map(|p| p.abs()).fold(acc.abs(), f32::max);
    aligned_sum(acc, products, (max.to_bits() >> 23).cast_signed() - 127)
}

pub(super) fn aligned_sum(acc: f32, products: [f32; 8], exponent: i32) -> f32 {
    if !acc.is_finite() || products.iter().any(|p| !p.is_finite()) {
        return f32::NAN;
    }
    let unit = f64::from_bits(u64::from((exponent + 1023 - 24).cast_unsigned()) << 52);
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
        math: &mut Math<'_>,
    ) -> Result<Vec<usize>> {
        self.step_inner(weights, input, out, math, false)
    }

    /// Dense prefill control: BF16 matrix products and tiled FP32 softmax.
    pub fn step_dense_prefill(
        &mut self,
        weights: &AttentionWeights<'_>,
        input: &AttentionInput<'_>,
        out: &mut AttentionHeads,
        math: &mut Math<'_>,
    ) -> Result<()> {
        if self.keys.len() >= 2048 {
            return Err(RibnError::InvalidArgument(
                "dense attention control requires at most 2048 keys".into(),
            ));
        }
        self.step_inner(weights, input, out, math, true).map(|_| ())
    }

    fn step_inner(
        &mut self,
        weights: &AttentionWeights<'_>,
        input: &AttentionInput<'_>,
        out: &mut AttentionHeads,
        math: &mut Math<'_>,
        prefill: bool,
    ) -> Result<Vec<usize>> {
        let pos = self.keys.len();
        if pos >= 262_144 {
            return Err(RibnError::CapacityExceeded(
                "QSA reference context exceeded".into(),
            ));
        }
        let rotation = Rotation::new(pos, math);
        let mut tail = self.tail.clone();
        if let Some(block) = tail.push(input.index_key, weights.index_key) {
            self.pool.push(block);
        }
        let n = pos + 1;
        let selected: Vec<usize> = if n > 2048 {
            let q = input
                .index_query
                .map(|head| prepare(&head, weights.index_query, &rotation, math));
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
                .map(|head| prepare(&head, weights.key, &rotation, math).map(|k| pack(bf(k)))),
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
            let q = prepare(raw, weights.query, &rotation, math).map(bf);
            let group = h / 8;
            let (sums, denom) = if prefill {
                self.attend_prefill(&q, group, math)
            } else if n <= 256 {
                self.attend_short(&q, group, math)
            } else if n <= 2048 {
                self.attend_dense(&q, group, math)
            } else {
                self.attend(&q, group, &positions, math)
            };
            // Sparse attention uses a base-2 fast sigmoid, unlike the mixers.
            let mut exp: [f32; 256] =
                std::array::from_fn(|j| -bf(gate[j]) * std::f32::consts::LOG2_E);
            math(Pointwise::Exp2, &mut exp);
            let inv = Pointwise::FastRecip.scalar(math, denom);
            *head = std::array::from_fn(|j| bits(sums[j] * inv * (1. + exp[j]).recip()));
        }
        Ok(selected)
    }

    // Dense prefill traverses 32-key tiles. Rescale the running numerator
    // and four partial masses together when a new tile raises the maximum.
    fn attend_prefill(
        &self,
        query: &[f32; 256],
        group: usize,
        math: &mut Math<'_>,
    ) -> ([f32; 256], f32) {
        let mut sums = [0.; 256];
        let mut masses = [0.; 4];
        let mut peak = f32::NEG_INFINITY;
        for (keys, values) in self.keys.chunks(32).zip(self.values.chunks(32)) {
            let mut p = [0.; 32];
            let active = &mut p[..keys.len()];
            for (score, key) in active.iter_mut().zip(keys) {
                let dot = (0..256).step_by(8).fold(0., |acc, j| {
                    prefill_mma(
                        acc,
                        std::array::from_fn(|i| (query[j + i], fp8_e4m3_to_f32(key[group][j + i]))),
                    )
                });
                *score = dot * (std::f32::consts::LOG2_E / 16.);
            }
            let next = active.iter().copied().fold(peak, f32::max);
            let alpha = Pointwise::Exp2.scalar(math, peak - next);
            peak = next;
            for score in &mut *active {
                *score -= peak;
            }
            math(Pointwise::Exp2, active);
            for (lane, mass) in masses.iter_mut().enumerate() {
                let partial = |i: usize| p[i] + p[i + 1] + p[i + 8] + p[i + 9];
                *mass = alpha.mul_add(*mass, partial(2 * lane)) + partial(16 + 2 * lane);
            }
            let weights = p.map(|x| bf(bits(x)));
            for (j, sum) in sums.iter_mut().enumerate() {
                *sum *= alpha;
                for (tile, rows) in values.chunks(8).enumerate() {
                    let mut pairs = [(0., 0.); 8];
                    for (i, row) in rows.iter().enumerate() {
                        pairs[i] = (weights[tile * 8 + i], fp8_e4m3_to_f32(row[group][j]));
                    }
                    *sum = prefill_mma(*sum, pairs);
                }
            }
        }
        (sums, (masses[0] + masses[1]) + (masses[2] + masses[3]))
    }

    // The short FP8 path distributes tokens over four warps. Each keeps
    // its own online softmax in FP32. Decode keeps the merge in FP32 too.
    fn attend_short(
        &self,
        query: &[f32; 256],
        group: usize,
        math: &mut Math<'_>,
    ) -> ([f32; 256], f32) {
        let mut peaks = [f32::NEG_INFINITY; 4];
        // Running peaks depend only on scores. Batch the independent exp2
        // operands before accumulating values in the original warp order.
        let mut factors = Vec::with_capacity(self.keys.len());
        for (t, keys) in self.keys.iter().enumerate() {
            let w = t % 4;
            let lanes: [f32; 32] = std::array::from_fn(|lane| {
                [0, 128].into_iter().fold(0., |acc, offset| {
                    let start = offset + lane * 4;
                    (start..start + 4).rev().fold(acc, |sum, j| {
                        query[j].mul_add(fp8_e4m3_to_f32(keys[group][j]), sum)
                    })
                })
            });
            let score = super::packed::tree_sum(lanes) * (std::f32::consts::LOG2_E / 16.);
            let peak = peaks[w].max(score);
            factors.push([peaks[w] - peak, score - peak]);
            peaks[w] = peak;
        }
        math(Pointwise::Exp2, factors.as_flattened_mut());
        let mut masses = [0f32; 4];
        let mut sums = [[0f32; 256]; 4];
        for (t, ([scale, p], values)) in factors.into_iter().zip(&self.values).enumerate() {
            let w = t % 4;
            masses[w] = scale.mul_add(masses[w], p);
            for (dst, &v) in sums[w].iter_mut().zip(&values[group]) {
                *dst = scale.mul_add(*dst, p * fp8_e4m3_to_f32(v));
            }
        }
        let peak = peaks.into_iter().fold(f32::NEG_INFINITY, f32::max);
        let mut factors = peaks.map(|p| p - peak);
        math(Pointwise::Exp2, &mut factors);
        let mut total = [0.; 256];
        let mut denom = 0.;
        for ((weight, mass), row) in factors.into_iter().zip(masses).zip(sums) {
            denom = weight.mul_add(mass, denom);
            for (dst, v) in total.iter_mut().zip(row) {
                *dst = weight.mul_add(v, *dst);
            }
        }
        (total, denom)
    }

    // Dense decode gives each tile its own maximum. Merge tiles within
    // each split first, then merge splits. Sparse cooperative decode below
    // uses a different dot order and carries its maximum across tiles.
    fn attend_dense(
        &self,
        query: &[f32; 256],
        group: usize,
        math: &mut Math<'_>,
    ) -> ([f32; 256], f32) {
        let n = self.keys.len();
        let width = n.div_ceil(512);
        let mut rows = vec![[f32::NEG_INFINITY; 16]; n.div_ceil(16)];
        let mut peaks = Vec::with_capacity(rows.len());
        for (keys, row) in self.keys.chunks(16).zip(&mut rows) {
            for (key, score) in keys.iter().zip(row.iter_mut()) {
                let dot = (0..256).step_by(8).fold(0., |acc, j| {
                    mma8(
                        acc,
                        std::array::from_fn(|k| query[j + k] * fp8_e4m3_to_f32(key[group][j + k])),
                    )
                });
                *score = dot * (std::f32::consts::LOG2_E / 16.);
            }
            let peak = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            peaks.push(peak);
            for score in row {
                *score -= peak;
            }
        }
        math(Pointwise::Exp2, rows.as_flattened_mut());
        let mut splits = Vec::new();
        for tile_peaks in peaks.chunks_mut(width) {
            let peak = tile_peaks.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            splits.push(peak);
            for x in tile_peaks {
                *x -= peak;
            }
        }
        let max = splits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        for x in &mut splits {
            *x -= max;
        }
        math(Pointwise::Exp2, &mut peaks);
        math(Pointwise::Exp2, &mut splits);
        let mut total = [0.; 256];
        let mut denom = 0.;
        for (s, weight) in splits.into_iter().enumerate() {
            let mut local = [0.; 256];
            let mut mass = 0.;
            for i in s * width..((s + 1) * width).min(rows.len()) {
                let mut p = rows[i];
                for stride in [8, 1, 2, 4] {
                    for j in 0..8 {
                        if j & stride == 0 {
                            p[j] += p[j + stride];
                        }
                    }
                }
                mass = peaks[i].mul_add(p[0], mass);
                let half = rows[i].map(|v| fp16_to_f32(f32_to_fp16(v)));
                for (j, acc) in local.iter_mut().enumerate() {
                    let mut tile = 0.;
                    for base in [0, 8] {
                        tile = mma8(
                            tile,
                            std::array::from_fn(|k| {
                                self.values
                                    .get(i * 16 + base + k)
                                    .map_or(0., |v| half[base + k] * fp8_e4m3_to_f32(v[group][j]))
                            }),
                        );
                    }
                    *acc = peaks[i].mul_add(tile, *acc);
                }
            }
            denom = weight.mul_add(mass, denom);
            for (acc, v) in total.iter_mut().zip(local) {
                *acc = weight.mul_add(v, *acc);
            }
        }
        (total, denom)
    }

    // Match the pinned FP8 cooperative decode path. Each split has its own
    // running maximum. Only the probability operand of P*V rounds to FP16;
    // rounding a globally normalized probability gives a different result.
    fn attend(
        &self,
        query: &[f32; 256],
        group: usize,
        positions: &[usize],
        math: &mut Math<'_>,
    ) -> ([f32; 256], f32) {
        let split_len = positions.len().div_ceil(32).next_multiple_of(16);
        // Save 17 exponents per tile instead of a 256-channel partial
        // output per split. The pointwise probe needs only two round trips.
        let mut factors = Vec::with_capacity(positions.len().div_ceil(16));
        let mut peaks = Vec::with_capacity(32);
        for split in positions.chunks(split_len) {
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
                let mut row = [0.; 17];
                row[0] = peak - next;
                peak = next;
                row[1..].copy_from_slice(&scores.map(|s| s - peak));
                factors.push(row);
            }
            peaks.push(peak);
        }
        math(Pointwise::Exp2, factors.as_flattened_mut());
        let global_max = peaks.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        for peak in &mut peaks {
            *peak -= global_max;
        }
        math(Pointwise::Exp2, &mut peaks);

        let mut total = [0.; 256];
        let mut denom = 0.;
        let tiles_per_split = split_len / 16;
        for ((split, rows), weight) in positions
            .chunks(split_len)
            .zip(factors.chunks(tiles_per_split))
            .zip(peaks)
        {
            let mut local = [0.; 256];
            let mut mass = 0f32;
            for (tile, row) in split.chunks(16).zip(rows) {
                let factor = row[0];
                let probabilities: [f32; 16] = row[1..].try_into().unwrap();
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
    fn batched_gdn_matches_individual_heads_and_carry() {
        let conv: [[u16; 128]; 64] = std::array::from_fn(|h| {
            std::array::from_fn(|i| bits(((h * 17 + i * 5) % 101) as f32 / 32. - 1.))
        });
        let decay = std::array::from_fn(|h| -(h as f32) / 32.);
        let beta = std::array::from_fn(|h| (h + 1) as f32 / 32.);
        let mut state: Vec<Matrix> = (0..32)
            .map(|h| std::array::from_fn(|_| [h as f32 / 64.; 128]))
            .collect();
        let mut expected = state.clone();
        let mut core = [[0; 128]; 32];
        let mut calls = Vec::new();
        let mut math = |op: Pointwise, x: &mut [f32]| {
            calls.push(x.len());
            op.host(x);
        };
        recurrent_update(
            state.as_mut_slice().try_into().unwrap(),
            &conv,
            &decay,
            &beta,
            &mut core,
            &mut math,
        );
        let z = std::array::from_fn(|h| conv[h]);
        let norm = std::array::from_fn(|i| i as f32 / 128.);
        let mut output = core;
        gate_core(&norm, &z, &mut output, &mut math);
        assert_eq!(calls, [32, 32, 4096, 32]);
        for h in 0..32 {
            let row = super::super::delta_step(
                &mut expected[h],
                &conv[h % 16],
                &conv[16 + h % 16],
                &conv[32 + h],
                decay[h],
                beta[h],
            )
            .map(bits);
            assert_eq!(core[h], row);
            let y = row.map(bf);
            let inv = Pointwise::Rsqrt.scalar(
                &mut Pointwise::host,
                super::super::warp_dot(&y, &y) / 128. + EPS,
            );
            let mut gates = z[h].map(bf);
            Pointwise::Sigmoid.host(&mut gates);
            assert_eq!(
                output[h],
                std::array::from_fn(|i| bits(y[i] * inv * norm[i] * gates[i]))
            );
        }
        assert!(
            state
                .as_flattened()
                .as_flattened()
                .iter()
                .zip(expected.as_flattened().as_flattened())
                .all(|(a, b)| a.to_bits() == b.to_bits())
        );
    }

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
    fn short_attention_rescales_a_warp_before_merging_in_fp32() {
        let mut keys = vec![[[0; 256]; 2]; 5];
        let mut values = keys.clone();
        let mut q = [0.; 256];
        q[128] = 16.;
        keys[4][1][128] = pack(1.);
        values[0][1][0] = pack(1.);
        values[1][1][1] = pack(1.);
        let history =
            AttentionHistory::restore(keys, values, vec![[0; 128]], &[[0.; 128]]).unwrap();
        let (sum, mass) = history.attend_short(&q, 1, &mut Pointwise::host);
        // Token 4 raises warp 0's maximum. Token 1 rescales only at merge.
        let p = (-1f32).exp();
        assert!((sum[0] - p).abs() < 1e-7);
        assert!((sum[1] - p).abs() < 1e-7);
        assert!((mass - (1. + 4. * p)).abs() < 1e-6);
    }

    #[test]
    fn four_token_prefill_rounds_the_numerator_but_not_the_mass() {
        let mut keys = vec![[[0; 256]; 2]; 4];
        let mut values = keys.clone();
        let mut q = [0.; 256];
        q[0] = 16.;
        keys[3][0][0] = pack(1.);
        values[1][0][0] = pack(1.);
        let history = AttentionHistory::restore(keys, values, vec![[0; 128]], &[]).unwrap();
        let (prefill, mass) = history.attend_prefill(&q, 0, &mut Pointwise::host);
        let p = (-std::f32::consts::LOG2_E).exp2();
        assert_eq!(mass.to_bits(), ((p + p) + (p + 1.)).to_bits());
        assert_ne!(p.to_bits(), prefill[0].to_bits());
        assert_eq!(prefill[0].to_bits(), bf(bits(p)).to_bits());
    }

    #[test]
    fn second_prefill_tile_rescales_prior_values_and_mass() {
        let mut keys = vec![[[0; 256]; 2]; 33];
        let mut values = keys.clone();
        let mut q = [0.; 256];
        q[0] = 16.;
        keys[32][0][0] = pack(1.);
        values[0][0][0] = pack(1.);
        values[32][0][1] = pack(1.);
        let history =
            AttentionHistory::restore(keys, values, vec![[0; 128]; 8], &[[0.; 128]]).unwrap();
        let (sum, mass) = history.attend_prefill(&q, 0, &mut Pointwise::host);
        let p = (-std::f32::consts::LOG2_E).exp2();
        assert!((sum[0] - p).abs() < 1e-7);
        assert_eq!(sum[1].to_bits(), 1f32.to_bits());
        assert!((mass - (32. * p + 1.)).abs() < 2e-6);
    }

    #[test]
    fn dense_tile_weights_round_before_split_rescaling() {
        let mut keys = vec![[[0; 256]; 2]; 513];
        let mut values = keys.clone();
        let mut query = [0.; 256];
        query[0] = 16.;
        keys[0][0][0] = pack(1.);
        values[16][0][0] = pack(1.);
        let history =
            AttentionHistory::restore(keys, values, vec![[0; 128]; 128], &[[0.; 128]]).unwrap();
        let (dense, _) = history.attend_dense(&query, 0, &mut Pointwise::host);
        let (sparse, _) = history.attend(
            &query,
            0,
            &(0..513).collect::<Vec<_>>(),
            &mut Pointwise::host,
        );
        assert!((dense[0] - (-1f32).exp()).abs() < 1e-7);
        assert!((sparse[0] - 0.367_919_92).abs() < 1e-7);
    }

    #[test]
    fn batched_factors_preserve_running_peaks_and_partial_tiles() {
        // 513 positions give 16 two-tile splits and one trailing token.
        let mut keys = vec![[[0; 256]; 2]; 513];
        let mut values = keys.clone();
        let mut q = [0.; 256];
        q[0] = 16.;
        keys[16][0][0] = pack(1.);
        keys[512][0][0] = pack(2.);
        for (t, j) in [(0, 0), (16, 1), (32, 2), (512, 3)] {
            values[t][0][j] = pack(1.);
        }
        let history =
            AttentionHistory::restore(keys, values, vec![[0; 128]; 128], &[[0.; 128]]).unwrap();
        let mut batches = Vec::new();
        let (sum, mass) = history.attend(&q, 0, &(0..513).collect::<Vec<_>>(), &mut |op, row| {
            assert!(matches!(op, Pointwise::Exp2));
            batches.push(row.len());
            op.host(row);
        });
        assert_eq!(batches, [33 * 17, 17]);
        let p = (-1f32).exp();
        for (got, want) in sum.into_iter().zip([p * p, p, p * p, 1.]) {
            assert!((got - want).abs() < 1e-6);
        }
        assert!((mass - (511. * p * p + p + 1.)).abs() < 1e-4);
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
        let (sum, mass) = history.attend(&q, 0, &(0..17).collect::<Vec<_>>(), &mut Pointwise::host);
        // First split: 15 unit weights and exp(-1). Second: a new maximum.
        let p = (-1f32).exp();
        assert!((sum[0] - 0.367_919_92 * p).abs() < 1e-7);
        assert!((mass - (1. + (15. + p) * p)).abs() < 1e-6);
    }
}
