//! Text-only reference operations for the pinned Qwen4-35B-A3B UD-IQ4_XS
//! artifact. Not a registered architecture. See benchmarks/qwen4-qualification.md.
mod chat;
pub mod decode;
pub mod experts;
mod packed;
pub mod ple;
pub mod prefill;
pub mod projections;
pub mod sequence;
pub mod shard;

use ribn_core::dtype::{bf16_to_f32, fp8_e4m3_to_f32};
use ribn_core::{HostTable, Result, RibnError};

const PLE_EOS: u32 = 248_044;
const DIM: usize = 128;
const EPS: f32 = 1e-6;
const SCALE: f32 = 0.088_388_346; // 1/sqrt(128)

/// FP32 operations whose device rounding can change a subsequent BF16 or
/// quantized value. The differential probe only sees these scalar operands.
#[derive(Clone, Copy)]
pub enum Pointwise {
    Sigmoid,
    Silu,
    Rsqrt,
    Exp2,
    FastRecip,
    Exp,
    Softplus,
    Sin,
    Cos,
}

pub type Math<'a> = dyn FnMut(Pointwise, &mut [f32]) + 'a;

impl Pointwise {
    pub fn host(self, row: &mut [f32]) {
        for x in row {
            *x = match self {
                Self::Sigmoid => 1. / (1. + (-*x).exp()),
                // Direct division and multiplication by sigmoid round differently.
                Self::Silu => *x / (1. + (-*x).exp()),
                Self::Rsqrt => f64::from(*x).sqrt().recip() as f32,
                Self::Exp2 => x.exp2(),
                Self::FastRecip => x.recip(),
                Self::Exp => x.exp(),
                Self::Softplus if *x > 20. => *x,
                Self::Softplus => x.exp().ln_1p(),
                Self::Sin => x.sin(),
                Self::Cos => x.cos(),
            };
        }
    }

    fn scalar(self, math: &mut Math<'_>, mut x: f32) -> f32 {
        math(self, std::slice::from_mut(&mut x));
        x
    }
}

/// Newest token first. PLE boundaries differ from generation stops.
#[derive(Clone, Copy, Debug)]
pub struct PleHistory([u32; 2]);

impl Default for PleHistory {
    fn default() -> Self {
        Self([PLE_EOS; 2])
    }
}

impl PleHistory {
    /// Eight bigrams then eight trigrams. The final 498 padded rows are unused.
    pub fn push(&mut self, token: u32) -> Result<[usize; 16]> {
        // qwen4exp.ple.layer_multipliers and contiguous head boundaries from shard 1.
        const M: [u64; 3] = [23_703_573_157_769, 20_109_073_645_365, 8_052_911_324_071];
        const START: [u64; 17] = [
            0,
            10_000_019,
            20_000_098,
            30_000_201,
            40_000_322,
            50_000_461,
            60_000_602,
            70_000_771,
            80_000_960,
            90_001_183,
            100_001_412,
            110_001_659,
            120_001_912,
            130_002_173,
            140_002_444,
            150_002_747,
            160_003_086,
        ];
        if token >= 248_320 {
            return Err(RibnError::InvalidArgument(
                "Qwen4 token outside vocabulary".into(),
            ));
        }
        let bigram = (u64::from(token) * M[0]) ^ (u64::from(self.0[0]) * M[1]);
        let trigram = bigram ^ (u64::from(self.0[1]) * M[2]);
        *self = if token == PLE_EOS {
            Self::default()
        } else {
            Self([token, self.0[0]])
        };
        Ok(std::array::from_fn(|i| {
            let hash = if i < 8 { bigram } else { trigram };
            (START[i] + hash % (START[i + 1] - START[i])) as usize
        }))
    }

    /// Advance only after all 16 lookups succeed. Discard the output on error.
    pub fn gather(
        &mut self,
        token: u32,
        table: &HostTable,
        out: &mut [[f32; DIM]; 16],
    ) -> Result<()> {
        if table.rows() != 160_003_584 {
            return Err(RibnError::TensorFormat(
                "unexpected Qwen4 PLE row count".into(),
            ));
        }
        let mut next = *self;
        let mut packed = [0; 72];
        for (row, dst) in next.push(token)?.into_iter().zip(out) {
            table.read_iq4_nl(row, &mut packed, dst)?;
        }
        *self = next;
        Ok(())
    }
}

fn dot(x: &[f32; DIM], y: &[f32; DIM]) -> f32 {
    x.iter().zip(y).map(|(a, b)| a * b).sum()
}

// One warp per row, with four contiguous elements per lane.
fn warp_dot(x: &[f32; DIM], y: &[f32; DIM]) -> f32 {
    let lanes: [f32; 32] = std::array::from_fn(|lane| {
        (lane * 4..lane * 4 + 4)
            .rev()
            .fold(0., |s, i| x[i].mul_add(y[i], s))
    });
    packed::tree_sum(lanes)
}

/// One value head after convolution and gate computation. BF16 inputs are
/// bit patterns; state is FP32 in [value, key] order. Output precedes gating.
pub fn delta_step(
    state: &mut [[f32; DIM]; DIM],
    q: &[u16; DIM],
    k: &[u16; DIM],
    v: &[u16; DIM],
    log_decay: f32,
    beta: f32,
) -> [f32; DIM] {
    let normalize = |x: [f32; DIM], gain: f32| {
        let scale = gain * Pointwise::Rsqrt.scalar(&mut Pointwise::host, warp_dot(&x, &x) + EPS);
        x.map(|a| a * scale)
    };
    let q = normalize(q.map(bf16_to_f32), SCALE);
    let k = normalize(k.map(bf16_to_f32), 1.);
    delta_normalized(state, &q, &k, v, log_decay.exp(), beta)
}

// The first 32 convolution rows are 16 queries followed by 16 keys.
// Both groups of value heads share them, but not their decay or state.
fn qk_norms(conv: &[[u16; DIM]; 64]) -> [f32; 32] {
    std::array::from_fn(|h| {
        let x = conv[h].map(bf16_to_f32);
        warp_dot(&x, &x) + EPS
    })
}

fn delta_normalized(
    state: &mut [[f32; DIM]; DIM],
    q: &[f32; DIM],
    k: &[f32; DIM],
    v: &[u16; DIM],
    decay: f32,
    beta: f32,
) -> [f32; DIM] {
    std::array::from_fn(|j| {
        let row = &mut state[j];
        for x in &mut *row {
            *x *= decay;
        }
        let correction = beta * (bf16_to_f32(v[j]) - warp_dot(row, k));
        for (x, key) in row.iter_mut().zip(k) {
            *x = key.mul_add(correction, *x);
        }
        warp_dot(row, q)
    })
}

// Nearest finite E4M3 with ties to even. Subnormals have a 2^-9 step.
fn pack(value: f32) -> u8 {
    if !value.is_finite() {
        return 0x7f;
    }
    let sign = if value.is_sign_negative() { 128 } else { 0 };
    let x = value.abs().min(448.);
    let bits = if x < 1. / 64. {
        (x * 512.).round_ties_even() as u8
    } else {
        let shifted = x.to_bits() - (120 << 23);
        ((shifted + 0x7_ffff + ((shifted >> 20) & 1)) >> 20) as u8
    };
    sign | bits
}

/// One sparse index head. Retain the partial sum separately from
/// the page-backed, complete FP8 keys. The caller owns the key stream.
#[derive(Clone, Debug)]
pub struct IndexTail {
    sum: [f32; DIM],
    tokens: u32,
}

impl Default for IndexTail {
    fn default() -> Self {
        Self {
            sum: [0.; DIM],
            tokens: 0,
        }
    }
}

// Pin the reference's sm_89 __expf(i * float(-ln(1e7)/32)).
// A one-ulp frequency change can move a rotated key across an FP8 midpoint.
const FREQ: [u32; 32] = [
    0x3f80_0000,
    0x3f1a_b32b,
    0x3eba_f81a,
    0x3e61_f834,
    0x3e08_8d77,
    0x3da5_0957,
    0x3d47_763e,
    0x3cf1_1176,
    0x3c91_ad39,
    0x3c30_104f,
    0x3bd4_ca16,
    0x3b80_967f,
    0x3b1b_690c,
    0x3abb_d3e8,
    0x3a63_01e2,
    0x3a09_2e06,
    0x39a5_cb61,
    0x3948_60be,
    0x38f2_2cdc,
    0x3892_5884,
    0x3830_df55,
    0x37d5_c442,
    0x3781_2db0,
    0x371c_1fcc,
    0x36bc_b0bf,
    0x3664_0cca,
    0x3609_cf45,
    0x35a6_8e57,
    0x3549_4c57,
    0x34f3_49a4,
    0x3493_0496,
    0x3431_af52,
];

impl IndexTail {
    /// Mean, weighted RMS normalization, half-split `RoPE` at block start, FP8.
    pub fn push(&mut self, key: &[u16; DIM], weight: &[f32; DIM]) -> Option<[u8; DIM]> {
        for (x, &k) in self.sum.iter_mut().zip(key) {
            *x += bf16_to_f32(k);
        }
        self.tokens += 1;
        if !self.tokens.is_multiple_of(4) {
            return None;
        }
        let mut mean = self.sum.map(|x| x * 0.25);
        self.sum.fill(0.);
        let rms = (dot(&mean, &mean) / 128. + EPS).sqrt().recip();
        for (x, w) in mean.iter_mut().zip(weight) {
            *x *= rms * w;
        }
        for (i, freq) in FREQ.into_iter().enumerate() {
            let angle = (self.tokens - 4) as f32 * f32::from_bits(freq);
            let (s, c) = angle.sin_cos();
            let (a, b) = (mean[i], mean[i + 32]);
            mean[i] = a.mul_add(c, -b * s);
            mean[i + 32] = a.mul_add(s, b * c);
        }
        Some(mean.map(pack))
    }
}

/// Scores for complete blocks only. Queries are already normalized and rotated.
/// Returns up to 512 block IDs, descending score then ascending block ID.
pub fn select_blocks(
    query: &[[u16; DIM]; 4],
    keys: &[[u8; DIM]],
    visible_tokens: usize,
) -> Result<Vec<(usize, f32)>> {
    let visible = keys
        .get(..visible_tokens / 4)
        .ok_or_else(|| RibnError::InvalidArgument("missing complete QSA blocks".into()))?;
    let q = query.map(|head| head.map(bf16_to_f32));
    let mut scores = Vec::with_capacity(visible.len());
    for (id, packed) in visible.iter().enumerate() {
        let key = packed.map(fp8_e4m3_to_f32);
        let mut score = 0.;
        for head in &q {
            let d = warp_dot(head, &key);
            if !d.is_finite() {
                return Err(RibnError::Execution("non-finite QSA dot product".into()));
            }
            score += d.max(0.);
        }
        if !score.is_finite() {
            return Err(RibnError::Execution("QSA score overflow".into()));
        }
        scores.push((id, score * SCALE));
    }
    // Break ties by block ID during partitioning too, including at the cutoff.
    let rank = |a: &(usize, f32), b: &(usize, f32)| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0));
    if scores.len() > 512 {
        scores.select_nth_unstable_by(512, rank);
        scores.truncate(512);
    }
    scores.sort_unstable_by(rank);
    Ok(scores)
}
