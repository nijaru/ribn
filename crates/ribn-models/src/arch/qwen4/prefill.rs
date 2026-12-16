//! Differential GDN replay for short prompts in 32-token chunks.
//! This models a split-FP16 tensor-core evaluation, not the accuracy oracle.
use super::decode::{Heads, Matrix, aligned_sum};
use super::{Math, Pointwise, SCALE, qk_norms};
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
// that order. Inactive columns in a partial tile contribute zero.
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

fn tile_inverses(rows: &[GdnRow], math: &mut Math<'_>) -> Vec<[f32; 32]> {
    let mut inv: Vec<_> = rows.iter().map(|r| qk_norms(&r.conv)).collect();
    math(Pointwise::Rsqrt, inv.as_flattened_mut());
    inv
}

const TILE: usize = 32;
const K: f32 = 16_384.;
const Q: f32 = 131_072.;
type TimeRows = [[f32; TILE]; 16];

// Multiply 16 value channels by the same time mixing matrix.
fn mix(x: &TimeRows, matrix: &[[f32; TILE]; TILE]) -> TimeRows {
    let sx = scale(x.as_flattened());
    let sm = scale(matrix.as_flattened());
    let m = matrix.map(|row| row.map(|v| split(v * sm)));
    x.map(|row| {
        let a = row.map(|v| split(v * sx));
        m.each_ref()
            .map(|b| product(&a, b) * (sx.recip() * sm.recip()))
    })
}

// Scale 16 x 64 carry tiles independently. Combine the two partial dots
// only after undoing both operand scales.
fn incoming(
    block: &[[f32; 128]; 16],
    k: &[[Split; 128]],
    q: &[[Split; 128]],
) -> (TimeRows, TimeRows) {
    let mut prediction = [[0.; TILE]; 16];
    let mut readout = [[0.; TILE]; 16];
    for start in [0, 64] {
        let half =
            |row: &[Split; 128]| -> [Split; 64] { row[start..start + 64].try_into().unwrap() };
        let peak = block
            .iter()
            .flat_map(|row| &row[start..start + 64])
            .copied()
            .map(f32::abs)
            .fold(0., f32::max);
        let factor = scale(&[peak]);
        for (i, row) in block.iter().enumerate() {
            let state = std::array::from_fn(|j| split(row[start + j] * factor));
            for t in 0..k.len() {
                prediction[i][t] += product(&state, &half(&k[t])) * (factor.recip() / K);
                readout[i][t] += product(&state, &half(&q[t])) * (factor.recip() / Q);
            }
        }
    }
    (prediction, readout)
}

/// Advance the supplied `[value, key]` carry. Zero it only at request reset.
/// Each call starts a fresh tile, not a fresh sequence.
pub fn chunked_gdn(rows: &[GdnRow], carry: &mut [Matrix; 32], math: &mut Math<'_>) -> Vec<Heads> {
    let mut cores = vec![[[0; 128]; 32]; rows.len()];
    for (index, (chunk, out)) in rows.chunks(TILE).zip(cores.chunks_mut(TILE)).enumerate() {
        let inv = tile_inverses(chunk, math);
        for (h, state) in carry.iter_mut().enumerate() {
            let prior = index != 0 || state.as_flattened().iter().any(|&v| v != 0.);
            scan_head(chunk, &inv, out, state, h, prior, math);
        }
    }
    cores
}

fn scan_head(
    rows: &[GdnRow],
    inv: &[[f32; 32]],
    cores: &mut [Heads],
    state: &mut Matrix,
    h: usize,
    has_prior: bool,
    math: &mut Math<'_>,
) {
    let n = rows.len();
    let normalized = |head: usize, gain: f32| {
        rows.iter()
            .zip(inv)
            .map(|(row, scales)| {
                let scale = scales[head] * gain;
                row.conv[head].map(|v| split(bf(v) * scale))
            })
            .collect::<Vec<_>>()
    };
    let q = normalized(h % 16, Q * SCALE);
    let k = normalized(16 + h % 16, K);
    // Inclusive parallel scan. Descending indices preserve the previous round.
    let mut prefix = [0.; TILE];
    for (t, row) in rows.iter().enumerate() {
        prefix[t] = row.log_decay[h];
    }
    for stride in [1, 2, 4, 8, 16] {
        for t in (stride..n).rev() {
            prefix[t] += prefix[t - stride];
        }
    }
    let mut decay = [[0.; TILE]; TILE];
    for t in 0..n {
        for j in 0..=t {
            decay[t][j] = prefix[t] - prefix[j];
        }
    }
    math(Pointwise::Exp, decay.as_flattened_mut());
    math(Pointwise::Exp, &mut prefix[..n]);
    // Invert the unit lower triangular system for the delta corrections.
    let mut inverse = [[0f32; TILE]; TILE];
    let mut readout = [[0f32; TILE]; TILE];
    for t in 0..n {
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
        let (mut values, prior) = if has_prior {
            incoming(block, &k, &q)
        } else {
            ([[0.; TILE]; 16], [[0.; TILE]; 16])
        };
        for (i, channel) in values.iter_mut().enumerate() {
            for (t, row) in rows.iter().enumerate() {
                let value = bf(row.conv[32 + h][tile * 16 + i]);
                channel[t] = row.beta[h] * (-prefix[t]).mul_add(channel[t], value);
            }
        }
        let mut updates = mix(&values, &inverse);
        let output = mix(&updates, &readout);
        for i in 0..16 {
            for t in 0..n {
                cores[t][h][tile * 16 + i] = bits(output[i][t] + prefix[t] * prior[i][t]);
                updates[i][t] *= decay[n - 1][t];
            }
        }
        let factor = scale(updates.as_flattened());
        for (i, channel) in block.iter_mut().enumerate() {
            let delta = updates[i].map(|x| split(x * factor));
            for (j, cell) in channel.iter_mut().enumerate() {
                let column = std::array::from_fn(|t| if t < n { k[t][j] } else { split(0.) });
                *cell = product(&delta, &column).mul_add(factor.recip() / K, *cell * prefix[n - 1]);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn unit_key_rows(n: usize, coordinate: usize) -> Vec<GdnRow> {
        (0..n)
            .map(|_| {
                let mut conv = [[0; 128]; 64];
                conv[0][coordinate] = bits(1.);
                conv[16][coordinate] = bits(1.);
                GdnRow {
                    conv,
                    log_decay: [0.; 32],
                    beta: [0.; 32],
                }
            })
            .collect()
    }

    // Only head zero is active in these fixtures.
    fn scan_two_chunks(rows: &[GdnRow]) -> (Vec<Heads>, Vec<[f32; 128]>) {
        let mut state = vec![[0.; 128]; 128];
        let mut cores = vec![[[0; 128]; 32]; rows.len()];
        for (i, (chunk, out)) in rows.chunks(TILE).zip(cores.chunks_mut(TILE)).enumerate() {
            scan_head(
                chunk,
                &tile_inverses(chunk, &mut Pointwise::host),
                out,
                state.as_mut_slice().try_into().unwrap(),
                0,
                i != 0,
                &mut Pointwise::host,
            );
        }
        (cores, state)
    }

    #[test]
    fn separate_call_reads_incoming_carry() {
        let mut rows = unit_key_rows(1, 97);
        rows[0].beta[0] = 0.5;
        let mut state: Vec<Matrix> = (0..32)
            .map(|_| std::array::from_fn(|_| [0.; 128]))
            .collect();
        state[0][0][97] = 8.;
        let out = chunked_gdn(
            &rows,
            state.as_mut_slice().try_into().unwrap(),
            &mut Pointwise::host,
        );
        assert_eq!(out[0][0][0], bits(4. * SCALE));
        assert!((state[0][0][97] - 4.).abs() < 1e-5);
    }

    #[test]
    fn tail_reads_and_corrects_the_previous_chunk() {
        let mut rows = unit_key_rows(33, 0);
        rows[31].beta[0] = 1.;
        rows[31].conv[32][0] = bits(2.);
        rows[32].beta[0] = 0.5;
        let (cores, state) = scan_two_chunks(&rows);
        assert_eq!(cores[31][0][0], bits(2. * SCALE));
        assert_eq!(cores[32][0][0], bits(SCALE));
        assert!((state[0][0] - 1.).abs() < 1e-5);
    }

    #[test]
    fn full_second_chunk_combines_prior_state_and_interacting_updates() {
        // One active coordinate in the second 64-key tile. In the unit-key
        // limit each correction averages the decayed state with the value.
        let mut rows = unit_key_rows(64, 97);
        rows[31].beta[0] = 1.;
        rows[31].conv[32][0] = bits(8.);
        rows[32].log_decay[0] = -std::f32::consts::LN_2;
        rows[32].beta[0] = 0.5;
        rows[32].conv[32][0] = bits(2.);
        rows[48].beta[0] = 0.5;
        rows[48].conv[32][0] = bits(-1.);
        rows[63].log_decay[0] = -std::f32::consts::LN_2;
        let (cores, carry) = scan_two_chunks(&rows);
        for (t, expected) in [(31, 8.), (32, 3.), (47, 3.), (48, 1.), (62, 1.), (63, 0.5)] {
            assert_eq!(cores[t][0][0], bits(expected * SCALE), "token {t}");
        }
        assert!((carry[0][97] - 0.5).abs() < 1e-5);
    }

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
