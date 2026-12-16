//! Row-scaled dense prefill control for the 64-token Ada fixture.
use super::{
    AttentionProjections, AttentionRows, GdnProjections, GdnRows, Hidden, bf, bits, int8_project,
};
use crate::arch::qwen4::{
    Math, Pointwise,
    experts::Expert,
    pack,
    packed::{expand_q5k, expand_q8},
};
use ribn_core::Result;

/// Row-major E4M3 `[n,k]` weights and `[m,k]` inputs to unscaled BF16 `[m,n]`.
pub trait Gemm {
    fn multiply(&mut self, shape: [usize; 3], weights: &[u8], inputs: &[u8]) -> Vec<u16>;
}

fn append(row: &[f32], bytes: &mut Vec<u8>) -> f32 {
    assert!(row.iter().all(|x| x.is_finite()));
    let peak = row.iter().copied().map(f32::abs).fold(0., f32::max);
    let inv = if peak == 0. { 0. } else { 448. / peak };
    bytes.extend(row.iter().map(|&x| pack(x * inv)));
    peak * (1. / 448.)
}

fn project<const N: usize>(
    gemm: &mut dyn Gemm,
    expand: fn(&[u8], &mut [f32]),
    weights: &[u8],
    x: &[u16],
    k: usize,
) -> Vec<[u16; N]> {
    assert_eq!(x.len(), 64 * k);
    assert_eq!(weights.len() % N, 0);
    let mut row = vec![0.; k];
    let mut w = Vec::with_capacity(N * k);
    let mut a = Vec::with_capacity(x.len());
    let cols: Vec<_> = weights
        .chunks_exact(weights.len() / N)
        .map(|src| {
            expand(src, &mut row);
            append(&row, &mut w)
        })
        .collect();
    let rows: Vec<_> = x
        .chunks_exact(k)
        .map(|src| {
            for (v, &b) in row.iter_mut().zip(src) {
                *v = bf(b);
            }
            append(&row, &mut a)
        })
        .collect();
    let output = gemm.multiply([rows.len(), N, k], &w, &a);
    assert_eq!(output.len(), rows.len() * N);
    assert!(output.iter().all(|&v| bf(v).is_finite()));
    output
        .as_chunks::<N>()
        .0
        .iter()
        .zip(rows)
        .map(|(values, scale)| std::array::from_fn(|i| bits(bf(values[i]) * (scale * cols[i]))))
        .collect()
}

impl GdnProjections {
    pub fn fp8_inputs(&self, gemm: &mut dyn Gemm, x: &[Hidden]) -> Vec<GdnRows> {
        let qkv = project(gemm, expand_q5k, &self.qkv_z, x.as_flattened(), 2048);
        let gates = project(gemm, expand_q8, &self.beta_alpha, x.as_flattened(), 2048);
        qkv.into_iter()
            .zip(gates)
            .map(|(qkv_z, beta_alpha)| GdnRows { qkv_z, beta_alpha })
            .collect()
    }

    pub fn fp8_outputs(&self, gemm: &mut dyn Gemm, heads: &[u16]) -> Vec<Hidden> {
        project(gemm, expand_q8, &self.output, heads, 4096)
    }
}

impl AttentionProjections {
    pub fn fp8_inputs(&self, gemm: &mut dyn Gemm, x: &[Hidden]) -> Result<Vec<AttentionRows>> {
        // Preserve the merged shape: the GEMM reduction can depend on N.
        let weights = [self.query_gate.as_slice(), &self.key, &self.value].concat();
        project::<9216>(gemm, expand_q8, &weights, x.as_flattened(), 2048)
            .iter()
            .zip(x)
            .map(|(qkv, row)| {
                Ok(AttentionRows {
                    query_gate: qkv[..8192].try_into().unwrap(),
                    key: qkv[8192..8704].try_into().unwrap(),
                    value: qkv[8704..].try_into().unwrap(),
                    index_query: int8_project(&self.index_query, row)?,
                    index_key: int8_project(&self.index_key, row)?,
                })
            })
            .collect()
    }

    pub fn fp8_outputs(&self, gemm: &mut dyn Gemm, heads: &[u16]) -> Vec<Hidden> {
        project(gemm, expand_q8, &self.output, heads, 4096)
    }
}

impl Expert {
    pub fn fp8_shared(
        &self,
        gemm: &mut dyn Gemm,
        x: &[Hidden],
        math: &mut Math<'_>,
    ) -> Vec<Hidden> {
        let gate = project::<512>(gemm, expand_q8, &self.gate, x.as_flattened(), 2048);
        let up = project::<512>(gemm, expand_q8, &self.up, x.as_flattened(), 2048);
        let mut act = Vec::with_capacity(x.len() * 512);
        for (g, u) in gate.into_iter().zip(up) {
            let mut g = g.map(bf);
            math(Pointwise::Silu, &mut g);
            act.extend(g.into_iter().zip(u).map(|(g, u)| bits(g * bf(u))));
        }
        project(gemm, expand_q8, &self.down, &act, 512)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn e4m3_scaling_is_per_row_and_zero_safe() {
        let mut bytes = Vec::new();
        let zero = append(&[0., 0.], &mut bytes);
        let first = append(&[-2., 1.], &mut bytes);
        let second = append(&[-8., 4.], &mut bytes);
        assert_eq!(bytes, [0, 0, 0xfe, 0x76, 0xfe, 0x76]);
        assert_eq!(zero.to_bits(), 0);
        assert_eq!(first.to_bits(), (2f32 / 448.).to_bits());
        assert_eq!(second.to_bits(), (8f32 / 448.).to_bits());
    }
}
