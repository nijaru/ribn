//! Packed, single-token CPU projections for the pinned Qwen4 GGUF.
//! Inputs and results use BF16 bits, as do the decode and residual paths.
use super::{
    decode::{AttentionHeads, AttentionInput, GdnInput, Heads},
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

fn index<const N: usize>(data: &[u8], x: &Hidden) -> Result<[u16; N]> {
    let (rows, tail) = data.as_chunks::<4096>();
    if rows.len() != N || !tail.is_empty() {
        return Err(RibnError::TensorFormat(
            "wrong index projection size".into(),
        ));
    }
    let mut out = [0; N];
    for (y, row) in out.iter_mut().zip(rows) {
        let dot = row
            .as_chunks::<2>()
            .0
            .iter()
            .zip(x)
            .map(|(&w, &v)| bf(u16::from_le_bytes(w)) * bf(v))
            .sum::<f32>();
        *y = bits(dot);
        if !bf(*y).is_finite() {
            return Err(RibnError::Execution("non-finite index projection".into()));
        }
    }
    Ok(out)
}

pub struct GdnProjections {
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

impl GdnProjections {
    pub fn load(shard: &mut Shard, layer: usize) -> Result<Self> {
        Ok(Self {
            qkv_z: shard.matrix(layer, "attn_qkv_gate", Kind::Q5K, &[2048, 12288], None)?,
            beta_alpha: shard.matrix(layer, "ssm_beta_alpha", Kind::Q8, &[2048, 64], None)?,
            output: shard.matrix(layer, "ssm_out", Kind::Q8, &[4096, 2048], None)?,
        })
    }
    pub fn input(&self, x: &Hidden) -> Result<GdnRows> {
        let q = quantize(x)?;
        Ok(GdnRows {
            qkv_z: project(Format::Q5K, &self.qkv_z, &q)?,
            beta_alpha: project(Format::Q8, &self.beta_alpha, &q)?,
        })
    }
    pub fn output(&self, heads: &Heads) -> Result<Hidden> {
        project(Format::Q8, &self.output, &quantize(heads.as_flattened())?)
    }
}

pub struct AttentionProjections {
    query_gate: Vec<u8>,
    key: Vec<u8>,
    value: Vec<u8>,
    index_query: Vec<u8>,
    index_key: Vec<u8>,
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
            query_gate: shard.matrix(layer, "attn_q", Kind::Q8, &[2048, 8192], None)?,
            key: shard.matrix(layer, "attn_k", Kind::Q8, &[2048, 512], None)?,
            value: shard.matrix(layer, "attn_v", Kind::Q8, &[2048, 512], None)?,
            index_query: shard.matrix(layer, "indexer.q_proj", Kind::Bf16, &[2048, 512], None)?,
            index_key: shard.matrix(layer, "indexer.k_proj", Kind::Bf16, &[2048, 128], None)?,
            output: shard.matrix(layer, "attn_output", Kind::Q8, &[4096, 2048], None)?,
        })
    }
    pub fn input(&self, x: &Hidden) -> Result<AttentionRows> {
        let q = quantize(x)?;
        Ok(AttentionRows {
            query_gate: project(Format::Q8, &self.query_gate, &q)?,
            key: project(Format::Q8, &self.key, &q)?,
            value: project(Format::Q8, &self.value, &q)?,
            index_query: index(&self.index_query, x)?,
            index_key: index(&self.index_key, x)?,
        })
    }
    pub fn output(&self, heads: &AttentionHeads) -> Result<Hidden> {
        project(Format::Q8, &self.output, &quantize(heads.as_flattened())?)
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
    fn index_projection_uses_bf16_without_q8_rounding() {
        let mut x = [0; 2048];
        x[0] = bits(128.);
        x[1] = bits(0.125);
        let mut row = [0; 4096];
        row[2..4].copy_from_slice(&bits(-2.).to_le_bytes());
        assert_eq!(index::<1>(&row, &x).unwrap(), [bits(-0.25)]);
        assert!(index::<1>(&row[..4095], &x).is_err());
        row[2..4].copy_from_slice(&bits(f32::INFINITY).to_le_bytes());
        assert!(index::<1>(&row, &x).is_err());
    }
}
