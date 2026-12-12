//! Per-layer n-gram embedding update before block 1's attention mixer.
use super::{
    PleHistory,
    experts::{Branches, Hidden, normalize},
    packed::tree_sum,
    projections::{Int8Row, int8_project, int8_rows},
    shard::{Kind, Shard},
};
use ribn_core::{
    HostTable, Result, RibnError,
    dtype::{bf16_to_f32 as bf, f32_to_bf16 as bits, fp16_to_f32},
};

pub struct Ple {
    key: Vec<Int8Row>,
    value: Vec<Int8Row>,
    norm_key: Vec<f32>,
    norm_query: Vec<f32>,
    norm_conv: Vec<f32>,
    filter: Vec<[f32; 4]>,
}

/// Nine prior normalized gate rows, oldest first, and the matching token suffix.
pub struct PleState {
    tokens: PleHistory,
    history: Vec<[f32; 8192]>,
}

impl Default for PleState {
    fn default() -> Self {
        Self {
            tokens: PleHistory::default(),
            history: (0..9).map(|_| std::array::from_fn(|_| 0.)).collect(),
        }
    }
}

impl PleState {
    pub fn restore(tokens: PleHistory, history: Vec<[f32; 8192]>) -> Result<Self> {
        if history.len() != 9 || !history.as_flattened().iter().all(|v| v.is_finite()) {
            return Err(RibnError::InvalidArgument(
                "invalid PLE convolution history".into(),
            ));
        }
        Ok(Self { tokens, history })
    }
    #[must_use]
    pub fn history(&self) -> &[[f32; 8192]] {
        &self.history
    }
}

fn gate(k: &Hidden, q: &Hidden) -> f32 {
    let warps: [f32; 8] = std::array::from_fn(|w| {
        let lanes: [f32; 32] = std::array::from_fn(|lane| {
            (w * 32 + lane..2048)
                .step_by(256)
                .fold(0., |sum, i| bf(k[i]).mul_add(bf(q[i]), sum))
        });
        tree_sum(lanes)
    });
    let score = tree_sum(warps) * 2048f32.sqrt().recip();
    let logit = if score == 0. {
        0.
    } else {
        score.abs().max(1e-6).sqrt().copysign(score)
    };
    1. / (1. + (-logit).exp())
}

fn convolve(w: [f32; 4], prior: &[[f32; 8192]], i: usize, x: f32) -> f32 {
    let early = w[1].mul_add(prior[3][i], w[0] * prior[0][i]);
    let z = w[3].mul_add(x, w[2].mul_add(prior[6][i], early));
    z / (1. + (-z).exp())
}

impl Ple {
    pub fn load(shard: &mut Shard) -> Result<Self> {
        let filter = shard
            .matrix(1, "ple_conv1d", Kind::F16, &[4, 8192], None)?
            .as_chunks::<8>()
            .0
            .iter()
            .map(|b| {
                std::array::from_fn(|i| fp16_to_f32(u16::from_le_bytes([b[2 * i], b[2 * i + 1]])))
            })
            .collect();
        Ok(Self {
            key: int8_rows(&shard.matrix(1, "ple_key", Kind::Bf16, &[2048, 8192], None)?)?,
            value: int8_rows(&shard.matrix(1, "ple_value", Kind::Bf16, &[2048, 2048], None)?)?,
            norm_key: shard.floats(1, "ple_norm_key", &[8192])?,
            norm_query: shard.floats(1, "ple_norm_query", &[8192])?,
            norm_conv: shard.floats(1, "ple_norm_conv", &[8192])?,
            filter,
        })
    }

    /// Commit both histories and all four branches only after the update succeeds.
    pub fn step(
        &self,
        table: &HostTable,
        state: &mut PleState,
        token: u32,
        branches: &mut Branches,
    ) -> Result<()> {
        let mut next = state.tokens;
        let mut rows = [[0.; 128]; 16];
        next.gather(token, table, &mut rows)?;
        let x: Hidden = std::array::from_fn(|i| bits(rows.as_flattened()[i]));
        let key = int8_project::<8192>(&self.key, &x)?;
        let val: Hidden = int8_project(&self.value, &x)?;
        let k = normalize(
            key.as_chunks::<2048>().0.try_into().unwrap(),
            &self.norm_key,
        );
        let q = normalize(branches, &self.norm_query);
        let mut gated = [[0; 2048]; 4];
        for ((dst, k), q) in gated
            .iter_mut()
            .zip(k.as_chunks::<2048>().0)
            .zip(q.as_chunks::<2048>().0)
        {
            let g = gate(k, q);
            *dst = val.map(|v| bits(bf(v) * g));
        }
        let normalized = normalize(&gated, &self.norm_conv);
        let mut output = *branches;
        for (i, v) in output.as_flattened_mut().iter_mut().enumerate() {
            let conv = convolve(self.filter[i], &state.history, i, bf(normalized[i]));
            *v = bits(bf(*v) + bf(gated.as_flattened()[i]) + conv);
            if !bf(*v).is_finite() {
                return Err(RibnError::Execution("non-finite PLE output".into()));
            }
        }
        state.history.rotate_left(1);
        state.history[8] = std::array::from_fn(|i| bf(normalized[i]));
        state.tokens = next;
        *branches = output;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn dilated_history_and_signed_gate() {
        let mut state = PleState::default();
        for (i, row) in state.history.iter_mut().enumerate() {
            row[7] = i as f32 + 1.;
        }
        let y = convolve([1., -1., 1., -1.], &state.history, 7, 3.);
        assert!((y - 0.731_058_6).abs() < 1e-6);
        let mut k = [0; 2048];
        let q = [bits(1.); 2048];
        assert_eq!(gate(&k, &q).to_bits(), 0.5f32.to_bits());
        k[2047] = bits(-1.);
        assert!(gate(&k, &q) < 0.5);
        assert!(PleState::restore(PleHistory::default(), vec![]).is_err());
    }
}
