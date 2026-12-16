//! Packed, single-token CPU projections for the pinned Qwen4 GGUF.
//! Inputs and results use BF16 bits, as do the decode and residual paths.
use super::{
    decode::{AttentionHeads, AttentionInput, AttentionWeights, GdnInput, GdnWeights, Heads},
    experts::Hidden,
    packed::{Activation, Format, quantize},
    shard::{Kind, Shard},
};
use ribn_core::{
    Result, RibnError,
    dtype::{bf16_to_f32 as bf, f32_to_bf16 as bits},
};

fn project<const N: usize>(format: Format, data: &[u8], x: &[Activation]) -> Result<[u16; N]> {
    let values = format.project(data, x, N)?;
    Ok(std::array::from_fn(|i| bits(values[i])))
}

// The reference loads floating indexer and PLE weights as row-scaled INT8.
// Activations stay BF16; this is not the grouped Q8_0 matrix path.
pub(super) struct Int8Row {
    codes: [i8; 2048],
    scale: f32,
}

pub(super) fn int8_rows(data: &[u8]) -> Result<Vec<Int8Row>> {
    let (rows, tail) = data.as_chunks::<4096>();
    if !tail.is_empty() {
        return Err(RibnError::TensorFormat("wrong INT8 projection size".into()));
    }
    rows.iter()
        .map(|row| {
            let w: [f32; 2048] =
                std::array::from_fn(|i| bf(u16::from_le_bytes([row[2 * i], row[2 * i + 1]])));
            if !w.iter().all(|v| v.is_finite()) {
                return Err(RibnError::TensorFormat("non-finite INT8 weight".into()));
            }
            let scale = w.iter().map(|v| v.abs()).fold(0., f32::max) / 127.;
            let codes = if scale > 0. {
                w.map(|v| (v / scale).round_ties_even() as i8)
            } else {
                [0; 2048]
            };
            Ok(Int8Row { codes, scale })
        })
        .collect()
}

pub(super) fn int8_project<const N: usize>(rows: &[Int8Row], x: &Hidden) -> Result<[u16; N]> {
    let mut out = [0; N];
    if rows.len() != N {
        return Err(RibnError::TensorFormat("wrong index row count".into()));
    }
    for (y, row) in out.iter_mut().zip(rows) {
        // Decode interleaves the two halves of each 16-column vector,
        // then reduces the 16 lane totals before applying the row scale.
        let lanes: [f32; 16] = std::array::from_fn(|lane| {
            let mut sum = 0.;
            for base in (lane * 16..2048).step_by(256) {
                for j in base..base + 8 {
                    for i in [j, j + 8] {
                        sum = f32::from(row.codes[i]).mul_add(bf(x[i]), sum);
                    }
                }
            }
            sum
        });
        let sum = super::packed::tree_sum(lanes);
        *y = bits(sum * row.scale);
        if !bf(*y).is_finite() {
            return Err(RibnError::Execution("non-finite INT8 projection".into()));
        }
    }
    Ok(out)
}

// Beyond the decode batch the dense path expands INT8 rows to BF16
// before the matrix product, rather than scaling the dot product.
pub(super) fn expanded(rows: &[Int8Row]) -> Vec<Hidden> {
    rows.iter()
        .map(|r| r.codes.map(|code| bits(f32::from(code) * r.scale)))
        .collect()
}

pub struct GdnProjections {
    filter: Vec<f32>,
    rate: Vec<f32>,
    bias: Vec<f32>,
    norm: Vec<f32>,
    qkv_z: Vec<u8>,
    beta_alpha: Vec<u8>,
    output: Vec<u8>,
}

pub struct GdnRows {
    qkv_z: [u16; 12288],
    beta_alpha: [u16; 64],
}

impl GdnRows {
    #[must_use]
    pub fn input(&self) -> GdnInput<'_> {
        let (qkv, z) = self.qkv_z.split_at(8192);
        let [b, a] = self.beta_alpha.as_chunks::<32>().0 else {
            unreachable!()
        };
        GdnInput {
            qkv: qkv.try_into().unwrap(),
            z: z.as_chunks::<128>().0.try_into().unwrap(),
            a,
            b,
        }
    }
}

/// Reduction used by the packed dense kernels in the numerical replay.
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum DenseBatch {
    Short,
    Unsplit,
}

impl DenseBatch {
    #[must_use]
    pub fn for_rows(rows: usize) -> Self {
        if rows <= 8 {
            Self::Short
        } else {
            Self::Unsplit
        }
    }

    pub(super) fn q8(self, short_splits: usize) -> Format {
        Format::Q8(if self == Self::Short { short_splits } else { 1 })
    }
}

impl GdnProjections {
    pub fn load(shard: &mut Shard, layer: usize) -> Result<Self> {
        Ok(Self {
            filter: shard.floats(layer, "ssm_conv1d", &[4, 8192])?,
            rate: shard.floats(layer, "ssm_a", &[32])?,
            bias: shard.floats(layer, "ssm_dt.bias", &[32])?,
            norm: shard.floats(layer, "ssm_norm", &[128])?,
            qkv_z: shard.matrix(layer, "attn_qkv_gate", Kind::Q5K, &[2048, 12288], None)?,
            beta_alpha: shard.matrix(layer, "ssm_beta_alpha", Kind::Q8, &[2048, 64], None)?,
            output: shard.matrix(layer, "ssm_out", Kind::Q8, &[4096, 2048], None)?,
        })
    }
    #[must_use]
    pub fn weights(&self) -> GdnWeights<'_> {
        GdnWeights {
            filter: self.filter.as_chunks::<4>().0.try_into().unwrap(),
            negative_rate: self.rate.as_slice().try_into().unwrap(),
            bias: self.bias.as_slice().try_into().unwrap(),
            norm: self.norm.as_slice().try_into().unwrap(),
        }
    }
    pub fn input(&self, x: &Hidden) -> Result<GdnRows> {
        self.input_batch(x, DenseBatch::Short)
    }
    pub fn input_batch(&self, x: &Hidden, batch: DenseBatch) -> Result<GdnRows> {
        let q = quantize(x)?;
        Ok(GdnRows {
            qkv_z: project(Format::Q5K, &self.qkv_z, &q)?,
            beta_alpha: project(batch.q8(16), &self.beta_alpha, &q)?,
        })
    }
    pub fn output(&self, heads: &Heads) -> Result<Hidden> {
        self.output_batch(heads, DenseBatch::Short)
    }
    pub fn output_batch(&self, heads: &Heads, batch: DenseBatch) -> Result<Hidden> {
        project(batch.q8(2), &self.output, &quantize(heads.as_flattened())?)
    }
}

pub struct AttentionProjections {
    q_norm: Vec<f32>,
    k_norm: Vec<f32>,
    iq_norm: Vec<f32>,
    ik_norm: Vec<f32>,
    query_gate: Vec<u8>,
    key: Vec<u8>,
    value: Vec<u8>,
    index_query: Vec<Int8Row>,
    index_key: Vec<Int8Row>,
    output: Vec<u8>,
}
pub struct AttentionRows {
    query_gate: [u16; 8192],
    key: [u16; 512],
    value: [u16; 512],
    index_query: [u16; 512],
    index_key: [u16; 128],
}
impl AttentionRows {
    #[must_use]
    pub fn input(&self) -> AttentionInput<'_> {
        AttentionInput {
            query_gate: self.query_gate.as_chunks::<512>().0.try_into().unwrap(),
            key: self.key.as_chunks::<256>().0.try_into().unwrap(),
            value: self.value.as_chunks::<256>().0.try_into().unwrap(),
            index_query: self.index_query.as_chunks::<128>().0.try_into().unwrap(),
            index_key: &self.index_key,
        }
    }
}
impl AttentionProjections {
    pub fn load(shard: &mut Shard, layer: usize) -> Result<Self> {
        Ok(Self {
            q_norm: shard.floats(layer, "attn_q_norm", &[256])?,
            k_norm: shard.floats(layer, "attn_k_norm", &[256])?,
            iq_norm: shard.floats(layer, "indexer.q_norm", &[128])?,
            ik_norm: shard.floats(layer, "indexer.k_norm", &[128])?,
            query_gate: shard.matrix(layer, "attn_q", Kind::Q8, &[2048, 8192], None)?,
            key: shard.matrix(layer, "attn_k", Kind::Q8, &[2048, 512], None)?,
            value: shard.matrix(layer, "attn_v", Kind::Q8, &[2048, 512], None)?,
            index_query: int8_rows(&shard.matrix(
                layer,
                "indexer.q_proj",
                Kind::Bf16,
                &[2048, 512],
                None,
            )?)?,
            index_key: int8_rows(&shard.matrix(
                layer,
                "indexer.k_proj",
                Kind::Bf16,
                &[2048, 128],
                None,
            )?)?,
            output: shard.matrix(layer, "attn_output", Kind::Q8, &[4096, 2048], None)?,
        })
    }
    #[must_use]
    pub fn weights(&self) -> AttentionWeights<'_> {
        AttentionWeights {
            query: self.q_norm.as_slice().try_into().unwrap(),
            key: self.k_norm.as_slice().try_into().unwrap(),
            index_query: self.iq_norm.as_slice().try_into().unwrap(),
            index_key: self.ik_norm.as_slice().try_into().unwrap(),
        }
    }
    pub fn input(&self, x: &Hidden) -> Result<AttentionRows> {
        let q = quantize(x)?;
        Ok(AttentionRows {
            // The reference stacks all three into a single unsplit GEMV.
            query_gate: project(Format::Q8(1), &self.query_gate, &q)?,
            key: project(Format::Q8(1), &self.key, &q)?,
            value: project(Format::Q8(1), &self.value, &q)?,
            index_query: int8_project(&self.index_query, x)?,
            index_key: int8_project(&self.index_key, x)?,
        })
    }
    pub fn output(&self, heads: &AttentionHeads) -> Result<Hidden> {
        self.output_batch(heads, DenseBatch::Short)
    }
    pub fn output_batch(&self, heads: &AttentionHeads, batch: DenseBatch) -> Result<Hidden> {
        project(batch.q8(2), &self.output, &quantize(heads.as_flattened())?)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fused_recurrent_rows_are_qkv_then_gate_and_beta_then_alpha() {
        let rows = GdnRows {
            qkv_z: std::array::from_fn(|i| i as u16),
            beta_alpha: std::array::from_fn(|i| i as u16),
        };
        let input = rows.input();
        assert_eq!(input.qkv[8191], 8191);
        assert_eq!(input.z[0][0], 8192);
        assert_eq!(input.z[31][127], 12287);
        assert_eq!(input.b[31], 31);
        assert_eq!(input.a[0], 32);
    }

    #[test]
    fn index_weights_use_one_scale_per_row_and_keep_bf16_activations() {
        let mut x = [0; 2048];
        x[0] = bits(128.);
        x[1] = bits(0.125);
        let mut row = [0; 4096];
        row[2..4].copy_from_slice(&bits(-2.).to_le_bytes());
        row[4094..].copy_from_slice(&bits(127.).to_le_bytes());
        row[4..6].copy_from_slice(&bits(0.25).to_le_bytes());
        x[2] = bits(1.);
        assert_eq!(
            int8_project::<1>(&int8_rows(&row).unwrap(), &x).unwrap(),
            [bits(-0.25)]
        );
        assert!(int8_rows(&row[..4095]).is_err());
        row[2..4].copy_from_slice(&bits(f32::INFINITY).to_le_bytes());
        assert!(int8_rows(&row).is_err());
    }
}
