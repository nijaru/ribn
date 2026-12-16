//! Differential GDN replay for a four-token prompt starting at empty state.
//! This models a split-FP16 tensor-core evaluation, not the accuracy oracle.
use super::decode::{Heads, Matrix, aligned_sum};
use super::{EPS, Math, Pointwise, SCALE, warp_dot};
use ribn_core::dtype::{bf16_to_f32 as bf, f32_to_bf16 as bits, f32_to_fp16, fp16_to_f32};

pub struct GdnRow {
    pub conv: [[u16; 128]; 64],
    pub log_decay: [f32; 32],
    pub beta: [f32; 32],
}

#[derive(Clone, Copy)]
struct Split {
    hi: f32,
    lo: f32,
}

fn split(x: f32) -> Split {
    let half = |v| fp16_to_f32(f32_to_fp16(v));
    let hi = half(x);
    Split {
        hi,
        lo: half(x - hi),
    }
}

// A power-of-two scale keeps the high and residual halves in range without
// rounding the FP32 input. Scaling is shared across a whole operand tile.
fn scale(values: &[f32]) -> f32 {
    let peak = values.iter().copied().map(f32::abs).fold(0., f32::max);
    if peak <= 1e-30 {
        return 1.;
    }
    let exponent = (peak.to_bits() >> 23).cast_signed() - 127;
    2f32.powi((14 - exponent).clamp(-110, 110))
}

// Each 16-column product contributes low-high, high-low and high-high in
// that order. The four-token tile has only one nonzero group of eight.
fn product<const N: usize>(a: &[Split; N], b: &[Split; N]) -> f32 {
    let mut sum = 0f32;
    for start in (0..N).step_by(16) {
        for pass in 0..3 {
            for base in (start..(start + 16).min(N)).step_by(8) {
                // Ada aligns FP16 products before normalizing their significands.
                // A product that crosses a power of two must not shift the whole group.
                let exponent = |x: f32| (x.abs().to_bits() >> 23).cast_signed() - 127;
                let mut largest = exponent(sum);
                let products = std::array::from_fn(|i| {
                    let j = base + i;
                    if j >= N {
                        return 0.;
                    }
                    let left = if pass == 0 { a[j].lo } else { a[j].hi };
                    let right = if pass == 1 { b[j].lo } else { b[j].hi };
                    // A nonzero subnormal retains the minimum normal exponent.
                    if left != 0. && right != 0. {
                        largest = largest.max(exponent(left).max(-14) + exponent(right).max(-14));
                    }
                    left * right
                });
                sum = aligned_sum(sum, products, largest);
            }
        }
    }
    sum
}

fn normalized(x: &[u16; 128], gain: f32, math: &mut Math<'_>) -> [Split; 128] {
    let row = x.map(bf);
    let inv = Pointwise::Rsqrt.scalar(math, warp_dot(&row, &row) + EPS) * gain;
    row.map(|v| split(v * inv))
}

// Multiply 16 value channels by the same time mixing matrix. Each input
// channel is a row of four time steps. Output has the same layout.
fn mix(x: &[[f32; 4]; 16], matrix: &[[f32; 4]; 4]) -> [[f32; 4]; 16] {
    let sx = scale(x.as_flattened());
    let sm = scale(matrix.as_flattened());
    let m = matrix.map(|row| row.map(|v| split(v * sm)));
    x.map(|row| {
        let a = row.map(|v| split(v * sx));
        m.map(|b| product(&a, &b) * (sx.recip() * sm.recip()))
    })
}

/// Compute all four pre-gate cores and overwrite the final `[value, key]`
/// carry. No prior state participates. Query and key heads repeat twice.
pub fn four_token_gdn(
    rows: &[GdnRow; 4],
    carry: &mut [Matrix; 32],
    cores: &mut [Heads; 4],
    math: &mut Math<'_>,
) {
    const K: f32 = 16384.;
    const Q: f32 = 131_072.;
    for (h, state) in carry.iter_mut().enumerate() {
        let q: [_; 4] = std::array::from_fn(|t| normalized(&rows[t].conv[h % 16], Q * SCALE, math));
        let k: [_; 4] = std::array::from_fn(|t| normalized(&rows[t].conv[16 + h % 16], K, math));
        let g = rows.each_ref().map(|row| row.log_decay[h]);
        // Inclusive parallel scan, including the order at the fourth token.
        let prefix = [
            g[0],
            g[1] + g[0],
            (g[2] + g[1]) + g[0],
            (g[3] + g[2]) + (g[1] + g[0]),
        ];
        let mut decay = prefix.map(|end| prefix.map(|start| (end - start).min(0.)));
        math(Pointwise::Exp, decay.as_flattened_mut());

        // Invert the unit lower triangular system for the delta corrections.
        let mut inverse = [[0f32; 4]; 4];
        let mut readout = [[0f32; 4]; 4];
        for t in 0..4 {
            inverse[t][t] = 1.;
            for j in 0..=t {
                readout[t][j] = decay[t][j] * (product(&q[t], &k[j]) / (Q * K));
                if j < t {
                    let factor = rows[t].beta[h] * decay[t][j] * (product(&k[t], &k[j]) / (K * K));
                    for i in 0..=j {
                        inverse[t][i] = (-factor).mul_add(inverse[j][i], inverse[t][i]);
                    }
                }
            }
        }
        for (tile, block) in state.as_chunks_mut::<16>().0.iter_mut().enumerate() {
            let values = std::array::from_fn(|i| {
                rows.each_ref()
                    .map(|row| row.beta[h] * bf(row.conv[32 + h][tile * 16 + i]))
            });
            let updates = mix(&values, &inverse);
            let output = mix(&updates, &readout);
            let weighted =
                updates.map(|row| std::array::from_fn::<_, 4, _>(|t| row[t] * decay[3][t]));
            let factor = scale(weighted.as_flattened());
            for i in 0..16 {
                for t in 0..4 {
                    cores[t][h][tile * 16 + i] = bits(output[i][t]);
                }
                let delta = weighted[i].map(|x| split(x * factor));
                block[i] = std::array::from_fn(|j| {
                    let column = std::array::from_fn(|t| k[t][j]);
                    product(&delta, &column) * (factor.recip() / K)
                });
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fp16_alignment_precedes_normalizing_the_product() {
        // 1.5² crosses an exponent boundary. The smaller product still
        // contributes one guard bit before the sum rounds toward zero.
        let x = [1.5, -2f32.powi(-12)].map(split);
        let y = [1.5, 2f32.powi(-12)].map(split);
        assert_eq!(product(&x, &y).to_bits(), 2.25f32.to_bits() - 1);
    }

    #[test]
    fn fp16_subnormals_share_the_minimum_normal_exponent() {
        let tiny = 2f32.powi(-24);
        let x = [tiny, -2f32.powi(-20)].map(split);
        let y = [1., 2f32.powi(-19)].map(split);
        assert_eq!(product(&x, &y).to_bits(), tiny.to_bits());
    }
}
