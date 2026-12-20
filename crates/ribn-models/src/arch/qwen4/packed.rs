//! Single-token GGML matrix products shared by both halves of a block.
use rayon::prelude::*;
use ribn_core::dtype::{bf16_to_f32 as bf, f32_to_bf16 as bits, fp16_to_f32};
use ribn_core::weights::IQ4_LEVELS;
use ribn_core::{Result, RibnError};

pub(super) fn round(x: f32) -> f32 {
    bf(bits(x))
}

// Q4_K and Q5_K share twelve packed bytes for eight pairs of six-bit fields.
fn scale_min(b: &[u8], g: usize) -> (u8, u8) {
    if g < 4 {
        (b[4 + g] & 63, b[8 + g] & 63)
    } else {
        (
            (b[8 + g] & 15) | ((b[g] >> 6) << 4),
            (b[8 + g] >> 4) | ((b[4 + g] >> 6) << 4),
        )
    }
}

// The pinned S8 tensor-core layout stores expanded K-quant subscales
// in binary16, even though the scale multiplication itself runs in FP32.
fn subscale(base: f32, scale: f32) -> f32 {
    fp16_to_f32(ribn_core::dtype::f32_to_fp16(base * scale))
}
fn half(x: &[u8]) -> f32 {
    fp16_to_f32(u16::from_le_bytes([x[0], x[1]]))
}

fn q5(b: &[u8], g: usize, i: usize) -> u8 {
    let low = (b[48 + 32 * (g / 2) + i] >> (4 * (g % 2))) & 15;
    low | (((b[16 + i] >> g) & 1) << 4)
}

// Expand one packed dense weight row before finding its E4M3 scale.
pub(super) fn expand_q8(data: &[u8], dst: &mut [f32]) {
    assert_eq!(data.len(), dst.len() / 32 * 34);
    for (block, values) in data
        .as_chunks::<34>()
        .0
        .iter()
        .zip(dst.as_chunks_mut::<32>().0)
    {
        let scale = half(block);
        for (v, &code) in values.iter_mut().zip(&block[2..]) {
            *v = scale * f32::from(code.cast_signed());
        }
    }
}

pub(super) fn expand_q5k(data: &[u8], dst: &mut [f32]) {
    assert_eq!(data.len(), dst.len() / 256 * 176);
    for (block, values) in data
        .as_chunks::<176>()
        .0
        .iter()
        .zip(dst.as_chunks_mut::<256>().0)
    {
        for (g, group) in values.as_chunks_mut::<32>().0.iter_mut().enumerate() {
            let (s, m) = scale_min(block, g);
            let scale = subscale(half(block), f32::from(s));
            let min = subscale(half(&block[2..]), f32::from(m));
            for (i, v) in group.iter_mut().enumerate() {
                *v = scale.mul_add(f32::from(q5(block, g, i)), -min);
            }
        }
    }
}

// Direct lookup uses the file's scales, not the S8 GEMV repack.
pub(super) fn embedding(row: &[u8; 1408]) -> Result<super::experts::Hidden> {
    let mut out = [0; 2048];
    for (dst, b) in out
        .as_chunks_mut::<256>()
        .0
        .iter_mut()
        .zip(row.as_chunks::<176>().0)
    {
        for (g, chunk) in dst.as_chunks_mut::<32>().0.iter_mut().enumerate() {
            let (s, m) = scale_min(b, g);
            let scale = half(b) * f32::from(s);
            let min = half(&b[2..]) * f32::from(m);
            for (i, v) in chunk.iter_mut().enumerate() {
                *v = bits(scale.mul_add(f32::from(q5(b, g, i)), -min));
                if !bf(*v).is_finite() {
                    return Err(RibnError::TensorFormat("non-finite token embedding".into()));
                }
            }
        }
    }
    Ok(out)
}

pub(super) struct Activation {
    scale: f32,
    values: [i32; 32],
}
pub(super) fn quantize(x: &[u16]) -> Result<Vec<Activation>> {
    quantize_with(x, false)
}
pub(super) fn quantize_with(x: &[u16], routed: bool) -> Result<Vec<Activation>> {
    if x.iter().any(|&v| !bf(v).is_finite()) {
        return Err(RibnError::Execution("non-finite Q8 activation".into()));
    }
    let (blocks, rest) = x.as_chunks::<32>();
    assert_eq!(rest.len(), 0);
    Ok(blocks
        .iter()
        .map(|b| {
            let max = b.iter().map(|&v| bf(v).abs()).fold(0., f32::max);
            let inv = if max == 0. {
                0.
            } else if routed {
                127. * max.recip()
            } else {
                127. / max
            };
            Activation {
                scale: max * (1. / 127.),
                values: b.map(|v| {
                    let scaled = if inv.is_finite() {
                        bf(v) * inv
                    } else {
                        bf(v) / max * 127.
                    };
                    (scaled.round_ties_even() as i32).clamp(-127, 127)
                }),
            }
        })
        .collect())
}

#[derive(Clone, Copy)]
pub(super) enum Format {
    Q8(usize),
    Q8GatedMix,
    Q8SharedSwiGlu,
    Q5K,
    Q6K,
    Iq4Xs,
}
fn q8_accumulate(acc: f32, b: &[u8], a: &Activation) -> f32 {
    let dot: i32 = a
        .values
        .iter()
        .zip(&b[2..])
        .map(|(x, &w)| x * i32::from(w.cast_signed()))
        .sum();
    (a.scale * half(b)).mul_add(dot as f32, acc)
}

// Four interleaved accumulators within each split, then a second
// four-way reduction across splits, except the ordered shared SwiGLU fold.
fn q8_row<const ORDERED: bool>(row: &[u8], x: &[Activation], splits: usize) -> f32 {
    fn reduce(v: [f32; 4]) -> f32 {
        (v[0] + v[1]) + (v[2] + v[3])
    }
    let per = x.len() / splits;
    let mut partial = [0.; 4];
    for (s, chunk) in x.chunks_exact(per).enumerate() {
        let mut lanes = [0.; 4];
        for (i, a) in chunk.iter().enumerate() {
            let offset = (s * per + i) * 34;
            let b = &row[offset..offset + 34];
            lanes[i % 4] = q8_accumulate(lanes[i % 4], b, a);
        }
        if splits == 1 {
            return lanes.into_iter().sum();
        }
        partial[if ORDERED { 0 } else { s % 4 }] += reduce(lanes);
    }
    if ORDERED { partial[0] } else { reduce(partial) }
}
pub(super) fn tree_sum<const N: usize>(mut lanes: [f32; N]) -> f32 {
    const {
        assert!(N.is_power_of_two());
    }
    let mut width = N / 2;
    while width > 0 {
        for i in 0..width {
            lanes[i] += lanes[i + width];
        }
        width /= 2;
    }
    lanes[0]
}

// Only split independent output rows. Indexed collection preserves vocabulary
// and channel order, and each dot retains its own reduction and rounding.
fn project_rows<T: Send>(
    rows: impl IndexedParallelIterator<Item = T>,
    dot: impl Fn(T) -> f32 + Sync + Send,
) -> Result<Vec<f32>> {
    let output: Vec<_> = rows.with_min_len(128).map(dot).collect();
    if output.iter().any(|x| !x.is_finite()) {
        return Err(RibnError::Execution("non-finite packed projection".into()));
    }
    Ok(output)
}

/// Seppia's prefill Q8 gate/up accumulates each 32-column sub-block with one
/// sequential fused multiply-add. The decode `IQ4_XS` GEMV uses a tree sum.
pub(super) fn prefill_iq4_xs(data: &[u8], x: &[Activation], rows: usize) -> Result<Vec<f32>> {
    let width = x.len() / 8 * 136;
    if width == 0 || !x.len().is_multiple_of(8) || data.len() != width * rows {
        return Err(RibnError::TensorFormat(
            "wrong packed Qwen4 prefill matrix size".into(),
        ));
    }
    project_rows(data.par_chunks_exact(width), |row| {
        let mut acc = 0f32;
        for (b, xs) in row.as_chunks::<136>().0.iter().zip(x.as_chunks::<8>().0) {
            for (g, a) in xs.iter().enumerate() {
                let lo = (b[4 + g / 2] >> (g % 2 * 4)) & 15;
                let hi = (b[2 + g / 4] >> (g % 4 * 2)) & 3;
                let scale = half(b) * (f32::from(lo | hi << 4) - 32.);
                let mut dot = 0i32;
                for (j, &value) in a.values.iter().enumerate() {
                    let code = (b[8 + 16 * g + j % 16] >> (j / 16 * 4)) & 15;
                    dot += value * i32::from(IQ4_LEVELS[usize::from(code)]);
                }
                acc = (scale * a.scale).mul_add(dot as f32, acc);
            }
        }
        round(acc)
    })
}

impl Format {
    fn bytes(self) -> usize {
        match self {
            Self::Q8(_) | Self::Q8GatedMix | Self::Q8SharedSwiGlu => 34,
            Self::Q5K => 176,
            Self::Q6K => 210,
            Self::Iq4Xs => 136,
        }
    }
    fn dot(self, row: &[u8], x: &[Activation]) -> f32 {
        if let Self::Q8(splits) = self {
            return q8_row::<false>(row, x, splits);
        }
        if let Self::Q8SharedSwiGlu = self {
            return q8_row::<true>(row, x, 8);
        }
        if let Self::Q8GatedMix = self {
            // s8tc_gated_mix_kernel feeds all eight 32-column tiles into
            // one FP32 accumulator, unlike the general Q8 projection.
            return row
                .as_chunks::<34>()
                .0
                .iter()
                .zip(x)
                .fold(0., |acc, (b, a)| q8_accumulate(acc, b, a));
        }
        let x_len = x.len();
        let mut lanes = [0f32; 32];
        for (block, (b, xs)) in row
            .chunks_exact(self.bytes())
            .zip(x.as_chunks::<8>().0)
            .enumerate()
        {
            for (g, x) in xs.iter().enumerate() {
                match self {
                    Self::Q8(_) | Self::Q8GatedMix | Self::Q8SharedSwiGlu => unreachable!(),
                    Self::Q5K => {
                        let mut dot = 0;
                        let (scale, min) = scale_min(b, g);
                        for (i, &a) in x.values.iter().enumerate() {
                            dot += a * i32::from(q5(b, g, i));
                        }

                        let min = subscale(half(&b[2..]), f32::from(min));
                        let scale = subscale(half(b), f32::from(scale));
                        let acc = &mut lanes[g % 4];
                        let y = (-min).mul_add(x.scale * x.values.iter().sum::<i32>() as f32, *acc);
                        *acc = (scale * x.scale).mul_add(dot as f32, y);
                    }
                    Self::Q6K => {
                        // Two independent 16-element scales per activation group.
                        let mut dots = [0i32; 2];
                        for (j, &a) in x.values.iter().enumerate() {
                            let lo = (b[g / 4 * 64 + g % 2 * 32 + j] >> (g / 2 % 2 * 4)) & 15;
                            let hi = (b[128 + g / 4 * 32 + j] >> (g % 4 * 2)) & 3;
                            dots[j / 16] += a * (i32::from(lo | hi << 4) - 32);
                        }
                        let scale = |i: usize| {
                            subscale(half(&b[208..]), f32::from(b[192 + g * 2 + i].cast_signed()))
                        };
                        let pair = scale(0).mul_add(dots[0] as f32, scale(1) * dots[1] as f32);

                        // The short mixer uses one warp. The vocabulary GEMV
                        // interleaves 32-channel groups over four warps.
                        let lane = if x_len <= 8 { 0 } else { g % 4 };
                        lanes[lane] = x.scale.mul_add(pair, lanes[lane]);
                    }
                    Self::Iq4Xs => {
                        let lo = (b[4 + g / 2] >> (g % 2 * 4)) & 15;
                        let hi = (b[2 + g / 4] >> (g % 4 * 2)) & 3;
                        let scale = half(b) * (f32::from(lo | hi << 4) - 32.);
                        let mut dots = [0; 2];
                        for (j, &a) in x.values.iter().enumerate() {
                            let code = (b[8 + 16 * g + j % 16] >> (j / 16 * 4)) & 15;
                            dots[j / 8 % 2] += a * i32::from(IQ4_LEVELS[usize::from(code)]);
                        }
                        for (i, dot) in dots.into_iter().enumerate() {
                            let acc = &mut lanes[block * 4 + g % 2 * 2 + i];
                            *acc = (scale * x.scale).mul_add(dot as f32, *acc);
                        }
                    }
                }
            }
        }
        if matches!(self, Self::Iq4Xs) {
            tree_sum(lanes)
        } else {
            lanes[..4].iter().sum()
        }
    }
    pub(super) fn project(self, data: &[u8], x: &[Activation], rows: usize) -> Result<Vec<f32>> {
        let stride = if matches!(self, Self::Q8(_) | Self::Q8GatedMix | Self::Q8SharedSwiGlu) {
            1
        } else {
            8
        };
        let width = x.len() / stride * self.bytes();
        if (matches!(self, Self::Iq4Xs) && x.len() > 64)
            || matches!(self,Self::Q8(n) if !n.is_power_of_two() || !x.len().is_multiple_of(n))
            || (matches!(self, Self::Q8SharedSwiGlu) && x.len() != 64)
            || (matches!(self, Self::Q8GatedMix) && x.len() != 8)
            || width == 0
            || !x.len().is_multiple_of(stride)
            || data.len() != width * rows
        {
            return Err(RibnError::TensorFormat(
                "wrong packed Qwen4 matrix size".into(),
            ));
        }
        project_rows(data.par_chunks_exact(width), |row| round(self.dot(row, x)))
    }
}

// The pinned one-token Q4_K down kernel consumes BF16 directly, not
// requantized Q8. It accumulates even/odd elements separately in BF16.
pub(super) fn down_q4(data: &[u8], x: &[u16]) -> Result<Vec<f32>> {
    if data.len() != 2048 * 288 || x.len() != 512 {
        return Err(RibnError::TensorFormat("wrong Q4_K down size".into()));
    }
    project_rows(data.as_chunks::<288>().0.par_iter(), |row| {
        let mut partial = [0f32; 16];
        for (block, b) in row.as_chunks::<144>().0.iter().enumerate() {
            for g in 0..8 {
                let (sc, min) = scale_min(b, g);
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
                                dot[lane] = q4_fma(f32::from(q) * v, dot[lane]);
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
        round(partial[0])
    })
}

// A four-bit integer times BF16 is exact in FP32. When the addition
// lands on a BF16 midpoint, recover its discarded residual (FastTwoSum)
// so we round only once, like the native BF16 fused multiply-add.
fn q4_fma(product: f32, carry: f32) -> f32 {
    let sum = product + carry;
    if sum.to_bits() & 0xffff != 0x8000 {
        return round(sum);
    }
    let (big, small) = if product.abs() >= carry.abs() {
        (product, carry)
    } else {
        (carry, product)
    };
    let residual = small - (sum - big);
    round(if residual > 0. {
        sum.next_up()
    } else if residual < 0. {
        sum.next_down()
    } else {
        sum
    })
}

#[test]
fn direct_down_carry_breaks_bf16_midpoint_ties() {
    // 3 * (1 + 1/128) is halfway between two BF16 values at this exponent.
    let product = 3. * (1. + 1. / 128.);
    for sign in [-1., 1.] {
        let x = sign * product;
        assert_eq!(q4_fma(x, 0.).to_bits(), round(x).to_bits());
        assert_eq!(q4_fma(x, 1e-9).to_bits(), round(x.next_up()).to_bits());
        assert_eq!(q4_fma(x, -1e-9).to_bits(), round(x.next_down()).to_bits());
    }
}

// Prefill routes Q4_K down through quantize_q8_kernel + wgemm_q8_kernel
// (single sequential FP32 accumulator across groups, FP32 block scales without
// binary16 subscale rounding), whereas decode down_q4 consumes BF16 directly.
pub(super) fn prefill_down_q4(data: &[u8], x: &[u16]) -> Result<Vec<f32>> {
    if data.len() != 2048 * 288 || x.len() != 512 {
        return Err(RibnError::TensorFormat("wrong Q4_K down size".into()));
    }
    let q = quantize(x)?;
    project_rows(data.as_chunks::<288>().0.par_iter(), |row| {
        let mut acc = 0f32;
        for (b, xs) in row.as_chunks::<144>().0.iter().zip(q.as_chunks::<8>().0) {
            for (g, a) in xs.iter().enumerate() {
                let (sc, mv) = scale_min(b, g);
                let dw = half(b) * f32::from(sc);
                let mw = half(&b[2..]) * f32::from(mv);
                let mut dot = 0i32;
                for (i, &v) in a.values.iter().enumerate() {
                    let q4 = (b[16 + 32 * (g / 2) + i] >> (4 * (g % 2))) & 15;
                    dot += v * i32::from(q4);
                }
                let ar_y = a.scale * a.values.iter().sum::<i32>() as f32;
                acc = (-ar_y).mul_add(mw, acc);
                acc = (dot as f32).mul_add(dw * a.scale, acc);
            }
        }
        round(acc)
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    // Independent dot products from gguf 0.19.0 dequantize_blocks.
    fn block(n: usize) -> Vec<u8> {
        let mut b: Vec<_> = (0..n).map(|i| (i * 29 + 13) as u8).collect();
        let j = if n == 210 { 208 } else { 0 };
        if n == 176 {
            b[2..4].copy_from_slice(&[0, 36]);
        }
        b[j..j + 2].copy_from_slice(&[0, 40]);
        b
    }

    #[test]
    fn embedding_uses_high_bits_and_packed_minima() {
        let mut row = [0; 1408];
        row[..4].copy_from_slice(&[0, 0x3c, 0, 0x38]); // d=1, dmin=0.5
        row[4] = 0x42; // group 0 scale 2 and group 4 high bits
        row[8] = 0x83; // group 0 min 3 and group 4 high bits
        row[12] = 0x21; // group 4 scale 17 and min 34
        row[16] = 0x11;
        row[48] = 3;
        row[112] = 2;
        let out = embedding(&row).unwrap();
        assert_eq!(out[0], bits(36.5));
        assert_eq!(out[128], bits(289.));
        assert_eq!(out[256], 0);
        row[1] = 0x7c;
        assert!(embedding(&row).is_err());
    }

    #[test]
    fn expanded_scales_round_before_activation_products() {
        // Exactly halfway between two FP16 values, ties to even.
        assert_eq!(
            subscale(1.000_976_6, 3.).to_bits(),
            3.003_906_3f32.to_bits()
        );
        assert_eq!(tree_sum([1e8, 1., -1e8, 2.]).to_bits(), 3f32.to_bits());
    }

    #[test]
    fn shared_swiglu_folds_split_totals_in_order() {
        let mut row = [0; 64 * 34];
        let x = std::array::from_fn::<_, 64, _>(|_| Activation {
            scale: 1.,
            values: [1; 32],
        });
        // The second split rounds away at half an ULP before the fifth
        // cancels the first. A four-way interleave instead preserves it.
        for (split, scale) in [(0, 0x3c00u16), (1, 1), (4, 0xbc00)] {
            let start = split * 8 * 34;
            row[start..start + 2].copy_from_slice(&scale.to_le_bytes());
            row[start + 2] = 1;
        }
        assert_eq!(Format::Q8SharedSwiGlu.dot(&row, &x).to_bits(), 0);
        assert_eq!(
            Format::Q8(8).dot(&row, &x).to_bits(),
            2f32.powi(-24).to_bits()
        );
    }

    #[test]
    fn output_gate_accumulates_q8_tiles_in_order() {
        let mut row = [0; 8 * 34];
        let x = [1., 1., 0., 0., 1., 0., 0., 0.].map(|scale| Activation {
            scale,
            values: [1; 32],
        });
        // 1 + 2^-24 rounds back to 1 before tile four cancels it.
        for (i, scale) in [(0, 0x3c00u16), (1, 1), (4, 0xbc00)] {
            row[i * 34..][..2].copy_from_slice(&scale.to_le_bytes());
            row[i * 34 + 2] = 1;
        }
        assert_eq!(Format::Q8GatedMix.dot(&row, &x).to_bits(), 0);
        assert_eq!(
            Format::Q8(1).dot(&row, &x).to_bits(),
            2f32.powi(-24).to_bits()
        );
    }

    #[test]
    fn routed_and_shared_decode_need_distinct_q8_codes() {
        // The same BF16 row feeds both experts. Dividing by the maximum
        // and multiplying by its rounded reciprocal straddle the 63.5 tie.
        let mut row = [0; 32];
        row[..3].copy_from_slice(&[152., 76., -76.].map(bits));
        let shared = quantize(&row).unwrap();
        let routed = quantize_with(&row, true).unwrap();
        assert_eq!(shared[0].scale.to_bits(), routed[0].scale.to_bits());
        assert_eq!(shared[0].values[..3], [127, 63, -63]);
        assert_eq!(routed[0].values[..3], [127, 64, -64]);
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
            (Format::Q8(1), 601.6875),
            (Format::Q5K, 15948.125),
        ] {
            let b = block(format.bytes());
            let act = if matches!(format, Format::Q8(_)) {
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
    fn parallel_projection_preserves_row_order_and_rejects_nonfinite_tail() {
        let x = quantize(&[bits(1.); 32]).unwrap();
        let format = Format::Q8(1);
        let mut data = block(34).repeat(513);
        for (i, row) in data.as_chunks_mut::<34>().0.iter_mut().enumerate() {
            row[2] = i as u8;
        }
        let got = format.project(&data, &x, 513).unwrap();
        assert_eq!(got.len(), 513);
        for (v, row) in got.iter().zip(data.as_chunks::<34>().0) {
            assert_eq!(v.to_bits(), round(format.dot(row, &x)).to_bits());
        }
        data[512 * 34..][..2].copy_from_slice(&0x7e00u16.to_le_bytes());
        assert!(matches!(
            format.project(&data, &x, 513),
            Err(RibnError::Execution(_))
        ));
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

    #[test]
    fn prefill_q4_down_quantizes_activations_and_accumulates_in_order() {
        let mut b = [0u8; 144];
        b[..4].copy_from_slice(&[0, 0x3c, 0, 0x38]); // d=1, dmin=0.5
        b[4] = 2; // group 0 scale 2
        b[8] = 3; // group 0 min 3
        b[16] = 5; // group 0 element 0 = 5
        b[17..32].fill(15); // group 0 elements 1..16 = 15

        let mut x = [0u16; 512];
        x[0] = bits(127.);
        x[1..16].fill(bits(0.6)); // direct BF16 keeps 0.6015625; Q8 rounds to 1 (scale 1.0)
        assert!(prefill_down_q4(&b, &x).is_err());
        assert!(prefill_down_q4(&b.repeat(4096), &x[..256]).is_err());

        let weights = b.repeat(4096);
        let prefill = prefill_down_q4(&weights, &x).unwrap();
        let decode = down_q4(&weights, &x).unwrap();
        // Q8: q = [127, 1 x 15, 0..], scale = 1.0, sum_q = 142, dot = 127*5 + 15*15 = 860.
        // acc = -142 * (0.5 * 3) + 860 * (1 * 2) = -213 + 1720 = 1507 -> BF16 1504.
        assert!(prefill.iter().all(|&v| bits(v) == bits(1504.)));
        assert_ne!(bits(prefill[0]), bits(decode[0]));

        // Group 0 (+33_292_288) absorbs group 2 (~1) before group 4 cancels it
        // in wgemm_q8_kernel's single sequential accumulator, unlike down_q4's
        // tree reduction across partial lanes.
        let mut order = [0u8; 144];
        order[..2].copy_from_slice(&[0, 0x3c]); // d=1, dmin=0
        order[4] = 2; // g0 scale 2
        order[6] = 1; // g2 scale 1
        order[12] = 2; // g4 scale 2
        order[16] = 1; // g0[0] = 1
        order[48] = 1; // g2[0] = 1
        order[80] = 1; // g4[0] = 1
        let mut ox = [0u16; 512];
        ox[0] = bits(127. * 131_072.);
        ox[64] = bits(127. / 128.);
        ox[128] = bits(-127. * 131_072.);
        let order_weights = order.repeat(4096);
        assert_eq!(bits(prefill_down_q4(&order_weights, &ox).unwrap()[0]), 0);
        assert_eq!(
            bits(down_q4(&order_weights, &ox).unwrap()[0]),
            bits(127. / 128.)
        );

        ox[0] = bits(f32::NAN);
        assert!(prefill_down_q4(&weights, &ox).is_err());
    }
}
