//! Scalar data types, per-tensor mixed-precision weight formats, and exact float conversions.

use serde::{Deserialize, Serialize};

use crate::error::{Result, RibnError};

/// Dense scalar element data type.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum DType {
    Bf16,
    Fp16,
    Fp32,
    Fp8E4M3,
    Fp8E5M2,
}

impl DType {
    /// Element storage width in bytes.
    #[must_use]
    pub const fn byte_size(self) -> usize {
        match self {
            Self::Fp32 => 4,
            Self::Bf16 | Self::Fp16 => 2,
            Self::Fp8E4M3 | Self::Fp8E5M2 => 1,
        }
    }

    /// Parse from a `SafeTensors` dtype name.
    pub fn from_safetensors_dtype(dtype: safetensors::Dtype) -> Result<Self> {
        match dtype {
            safetensors::Dtype::BF16 => Ok(Self::Bf16),
            safetensors::Dtype::F16 => Ok(Self::Fp16),
            safetensors::Dtype::F32 => Ok(Self::Fp32),
            safetensors::Dtype::F8_E4M3 => Ok(Self::Fp8E4M3),
            safetensors::Dtype::F8_E5M2 => Ok(Self::Fp8E5M2),
            other => Err(RibnError::TensorFormat(format!(
                "unsupported safetensors dtype: {other:?}"
            ))),
        }
    }
}

/// Per-tensor weight encoding format (SafeTensors-native mixed precision).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum WeightFormat {
    /// Dense unquantized elements.
    Dense(DType),
    /// Microscaling FP8 with shared E8M0 block scale per `block_size` elements (e.g., 32).
    Mxfp8 { block_size: u16 },
    /// NVIDIA FP4 (E2M1) with shared block scale per `block_size` elements (e.g., 16).
    Nvfp4 { block_size: u16 },
}

impl WeightFormat {
    /// Compute the payload byte length (excluding separate scale tensors) for `elements`.
    pub fn payload_bytes(self, elements: usize) -> Result<usize> {
        match self {
            Self::Dense(dt) => elements.checked_mul(dt.byte_size()).ok_or_else(|| {
                RibnError::InvalidArgument("dense tensor byte size overflow".into())
            }),
            Self::Mxfp8 { block_size } => {
                if block_size == 0 || !elements.is_multiple_of(usize::from(block_size)) {
                    return Err(RibnError::InvalidArgument(format!(
                        "mxfp8 elements {elements} not divisible by block_size {block_size}"
                    )));
                }
                Ok(elements)
            }
            Self::Nvfp4 { block_size } => {
                if block_size == 0
                    || block_size % 2 != 0
                    || !elements.is_multiple_of(usize::from(block_size))
                {
                    return Err(RibnError::InvalidArgument(format!(
                        "nvfp4 elements {elements} not divisible by even block_size {block_size}"
                    )));
                }
                Ok(elements / 2)
            }
        }
    }

    /// Number of scale elements required for `elements` (0 for dense formats).
    pub fn scale_count(self, elements: usize) -> Result<usize> {
        match self {
            Self::Dense(_) => Ok(0),
            Self::Mxfp8 { block_size } | Self::Nvfp4 { block_size } => {
                if block_size == 0 || !elements.is_multiple_of(usize::from(block_size)) {
                    return Err(RibnError::InvalidArgument(format!(
                        "quantized elements {elements} not divisible by block_size {block_size}"
                    )));
                }
                Ok(elements / usize::from(block_size))
            }
        }
    }
}

/// Supported KV cache storage data types.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum KvDtype {
    Bf16,
    Fp16,
    Fp8E4M3,
    Fp8E5M2,
}

impl From<KvDtype> for DType {
    fn from(value: KvDtype) -> Self {
        match value {
            KvDtype::Bf16 => Self::Bf16,
            KvDtype::Fp16 => Self::Fp16,
            KvDtype::Fp8E4M3 => Self::Fp8E4M3,
            KvDtype::Fp8E5M2 => Self::Fp8E5M2,
        }
    }
}

impl TryFrom<DType> for KvDtype {
    type Error = RibnError;

    fn try_from(value: DType) -> Result<Self> {
        match value {
            DType::Bf16 => Ok(Self::Bf16),
            DType::Fp16 => Ok(Self::Fp16),
            DType::Fp8E4M3 => Ok(Self::Fp8E4M3),
            DType::Fp8E5M2 => Ok(Self::Fp8E5M2),
            DType::Fp32 => Err(RibnError::InvalidConfig(
                "fp32 is not a supported KV cache dtype".into(),
            )),
        }
    }
}

/// Convert IEEE bfloat16 bits to `f32`.
#[must_use]
pub const fn bf16_to_f32(bits: u16) -> f32 {
    f32::from_bits((bits as u32) << 16)
}

/// Convert `f32` to IEEE bfloat16 bits using round-to-nearest-even (RNE).
#[must_use]
pub const fn f32_to_bf16(value: f32) -> u16 {
    let bits = value.to_bits();
    let exp = bits & 0x7f80_0000;
    let frac = bits & 0x007f_ffff;
    if exp == 0x7f80_0000 && frac != 0 {
        // Quiet NaN
        return ((bits >> 16) | 0x0040) as u16;
    }
    let lsb = (bits >> 16) & 1;
    let rounded = bits.wrapping_add(0x7fff + lsb);
    (rounded >> 16) as u16
}

/// Convert IEEE 754 binary16 (FP16) bits to `f32`.
#[must_use]
pub fn fp16_to_f32(bits: u16) -> f32 {
    let sign = u32::from(bits & 0x8000) << 16;
    let exp = u32::from((bits >> 10) & 0x1f);
    let frac = u32::from(bits & 0x03ff);
    let f32_bits = if exp == 0 {
        if frac == 0 {
            sign
        } else {
            // Subnormal binary16 -> normalize to f32
            let mut m = frac;
            let mut e: i32 = -14;
            while (m & 0x0400) == 0 {
                m <<= 1;
                e -= 1;
            }
            m &= 0x03ff;
            let f32_exp = ((e + 127) as u32) << 23;
            sign | f32_exp | (m << 13)
        }
    } else if exp == 31 {
        if frac == 0 {
            sign | 0x7f80_0000
        } else {
            sign | 0x7fc0_0000 | (frac << 13)
        }
    } else {
        let f32_exp = (exp + (127 - 15)) << 23;
        sign | f32_exp | (frac << 13)
    };
    f32::from_bits(f32_bits)
}

/// Convert `f32` to IEEE 754 binary16 (FP16) bits using round-to-nearest-even (RNE).
#[must_use]
pub fn f32_to_fp16(value: f32) -> u16 {
    let bits = value.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xff).cast_signed();
    let frac = bits & 0x007f_ffff;

    if exp == 255 {
        return if frac == 0 {
            sign | 0x7c00
        } else {
            sign | 0x7e00 | ((frac >> 13) as u16)
        };
    }

    let unbiased = exp - 127;
    if unbiased > 15 {
        return sign | 0x7c00; // Overflow to infinity
    }
    if unbiased < -25 {
        return sign; // Underflow to signed zero
    }
    if unbiased < -14 {
        // Subnormal binary16
        let shift = (-14 - unbiased) as u32;
        let mant = 0x0080_0000 | frac;
        let total_shift = shift + 13;
        let truncated = mant >> total_shift;
        let rem = mant & ((1u32 << total_shift) - 1);
        let half = 1u32 << (total_shift - 1);
        let round_up = rem > half || (rem == half && (truncated & 1) != 0);
        let result = truncated + u32::from(round_up);
        return sign | (result as u16);
    }

    let h_exp = ((unbiased + 15) as u32) << 10;
    let h_frac = frac >> 13;
    let rem = frac & 0x1fff;
    let round_up = rem > 0x1000 || (rem == 0x1000 && (h_frac & 1) != 0);
    let combined = h_exp + h_frac + u32::from(round_up);
    sign | (combined as u16)
}

/// Decode FP8 E4M3 (FNUZ=false, OCP E4M3FN) to `f32`.
#[must_use]
pub fn fp8_e4m3_to_f32(bits: u8) -> f32 {
    // Decode once at compile time rather than exponentiating for every KV byte.
    static VALUES: [f32; 256] = {
        let mut values = [0.; 256];
        let mut i = 0;
        while i < 256 {
            let exp = (i >> 3) & 15;
            let mant = i & 7;
            let sign = if i < 128 { 1. } else { -1. };
            values[i] = match (exp, mant) {
                (15, 7) => f32::NAN,
                (0, _) => sign * mant as f32 / 512.,
                _ => sign * ((8 + mant) << exp) as f32 / 1024.,
            };
            i += 1;
        }
        values
    };
    VALUES[usize::from(bits)]
}

/// Decode FP8 E5M2 (IEEE-like) to `f32`.
#[must_use]
pub fn fp8_e5m2_to_f32(bits: u8) -> f32 {
    let sign = if (bits & 0x80) != 0 {
        -1.0_f32
    } else {
        1.0_f32
    };
    let exp = (bits >> 2) & 0x1f;
    let mant = bits & 0x03;
    if exp == 0x1f {
        return if mant == 0 {
            sign * f32::INFINITY
        } else {
            f32::NAN
        };
    }
    if exp == 0 {
        sign * (f32::from(mant) / 4.0) * 2.0_f32.powi(-14)
    } else {
        sign * (1.0 + f32::from(mant) / 4.0) * 2.0_f32.powi(i32::from(exp) - 15)
    }
}

/// Compute total element count of a tensor shape with overflow checking.
pub fn checked_numel(shape: &[usize]) -> Result<usize> {
    shape.iter().try_fold(1_usize, |acc, &dim| {
        acc.checked_mul(dim)
            .ok_or_else(|| RibnError::InvalidArgument("tensor shape element count overflow".into()))
    })
}
