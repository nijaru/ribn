//! Single-token GGML matrix products shared by both halves of a block.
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

fn half(x: &[u8]) -> f32 {
    fp16_to_f32(u16::from_le_bytes([x[0], x[1]]))
}

pub(super) struct Activation {
    scale: f32,
    values: [i32; 32],
}
pub(super) fn quantize(x: &[u16]) -> Result<Vec<Activation>> {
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
pub(super) enum Format {
    Q8,
    Q5K,
    Q6K,
    Iq4Xs,
}
impl Format {
    fn bytes(self) -> usize {
        match self {
            Self::Q8 => 34,
            Self::Q5K => 176,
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
                Self::Q5K => {
                    let (scale, min) = scale_min(b, g);
                    for (i, &a) in x.values.iter().enumerate() {
                        let low = (b[48 + 32 * (g / 2) + i] >> (4 * (g % 2))) & 15;
                        let high = (b[16 + i] >> g) & 1;
                        dot += a * i32::from(low | (high << 4));
                    }
                    sum -= half(&b[2..])
                        * f32::from(min)
                        * x.scale
                        * x.values.iter().sum::<i32>() as f32;
                    half(b) * f32::from(scale)
                }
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
    pub(super) fn project(self, data: &[u8], x: &[Activation], rows: usize) -> Result<Vec<f32>> {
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

// The pinned one-token Q4_K down kernel consumes BF16 directly, not
// requantized Q8. It accumulates even/odd elements separately in BF16.
pub(super) fn down_q4(data: &[u8], x: &[u16]) -> Result<Vec<f32>> {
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
            (Format::Q5K, 15948.125),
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
