//! Compare split-half and recurrent arithmetic on identical convolution and gates.
use super::{Capture, GdnProjections, Heads, Hidden, Math, Matrix, bf};
use ribn_models::arch::qwen4::decode::{convolve, gate_core};
use ribn_models::arch::qwen4::prefill::{GdnRow, chunked_gdn};

pub(super) fn project(
    proj: &GdnProjections,
    inputs: &[(Hidden, [f32; 4])],
    history: &mut [[f32; 8192]; 3],
    carry: &mut [Matrix; 32],
    math: &mut Math<'_>,
    mut fp8: Option<&mut super::fp8::Probe>,
) -> ribn_core::Result<Vec<Hidden>> {
    let weights = proj.weights();
    let batch = super::DenseBatch::for_rows(inputs.len());
    let mut rows = Vec::with_capacity(inputs.len());
    let mut gates = Vec::with_capacity(inputs.len());
    let projected = if let Some(probe) = &mut fp8 {
        let x: Vec<_> = inputs.iter().map(|(x, _)| *x).collect();
        proj.fp8_inputs(*probe, &x)
    } else {
        inputs
            .iter()
            .map(|(x, _)| proj.input_batch(x, batch))
            .collect::<ribn_core::Result<Vec<_>>>()?
    };
    for projected in projected {
        let input = projected.input();
        let mut conv = [[0; 128]; 64];
        convolve(&weights, &input, history, &mut conv, math);
        let (log_decay, beta) = weights.gates(&input, math);
        rows.push(GdnRow {
            conv,
            log_decay,
            beta,
        });
        gates.push(*input.z);
    }
    let mut cores = chunked_gdn(&rows, carry, math);
    for (core, z) in cores.iter_mut().zip(&gates) {
        gate_core(weights.norm, z, core, math);
    }
    if let Some(probe) = fp8 {
        Ok(proj.fp8_outputs(probe, cores.as_flattened().as_flattened()))
    } else {
        cores
            .iter()
            .map(|core| proj.output_batch(core, batch))
            .collect()
    }
}

#[derive(Default)]
pub(super) struct Comparison {
    core_changes: usize,
    carry_changes: usize,
    // [recurrent, chunk]. Compare BF16 outputs to unrounded FP64, not to
    // FP64 rounded through FP32 at a potentially disputed midpoint.
    closer: [usize; 2],
    worst_carry: [f64; 2],
}

impl Comparison {
    pub(super) fn check(
        &mut self,
        layer: usize,
        capture: &Capture,
        rows: &[GdnRow],
        recurrent: &[Heads],
        state: &[Matrix],
        math: &mut Math<'_>,
    ) {
        let n = rows.len();
        let mut carry = vec![[[0.; 128]; 128]; 32];
        let chunk = chunked_gdn(rows, carry.as_mut_slice().try_into().unwrap(), math);
        let expected = capture.read(
            &format!("prefill-{layer}-core"),
            n * 4096,
            u16::from_le_bytes,
        );
        let prefix = if layer == 0 {
            String::new()
        } else {
            format!("{layer}-")
        };
        let bytes = std::fs::read(capture.0.join(format!("{n}-{prefix}state"))).unwrap();
        assert_eq!(bytes.len(), 32 * 128 * 128 * 4);
        let mut changes = [0usize; 2];
        let mut error = [0.; 2];
        let mut energy = 0.;
        for h in 0..32 {
            let mut exact = vec![[0f64; 128]; 128];
            for (t, row) in rows.iter().enumerate() {
                let normalize = |v: &[u16; 128]| {
                    let x = v.map(|b| f64::from(bf(b)));
                    let norm = (x.iter().map(|v| v * v).sum::<f64>() + 1e-6).sqrt();
                    x.map(|v| v / norm)
                };
                let query = normalize(&row.conv[h % 16]);
                let key = normalize(&row.conv[16 + h % 16]);
                let decay = f64::from(row.log_decay[h]).exp();
                for (i, channel) in exact.iter_mut().enumerate() {
                    let dot = |a: &[f64; 128], b: &[f64; 128]| {
                        a.iter().zip(b).map(|(x, y)| x * y).sum::<f64>()
                    };
                    let value = f64::from(bf(row.conv[32 + h][i]));
                    let delta = f64::from(row.beta[h]) * (value - decay * dot(channel, &key));
                    for (v, k) in channel.iter_mut().zip(key) {
                        *v = decay * *v + delta * k;
                    }
                    let target = dot(channel, &query) / 128f64.sqrt();
                    let a = f64::from(bf(recurrent[t][h][i]));
                    let b = f64::from(bf(chunk[t][h][i]));
                    assert!(a.is_finite() && b.is_finite() && target.is_finite());
                    let da = (a - target).abs();
                    let db = (b - target).abs();
                    self.closer[0] += usize::from(da < db);
                    self.closer[1] += usize::from(db < da);
                    changes[0] += usize::from(chunk[t][h][i] != expected[t * 4096 + h * 128 + i]);
                }
            }
            for (j, &reference) in exact.as_flattened().iter().enumerate() {
                let want = bytes.as_chunks::<4>().0[h * 128 * 128 + j];
                let candidate = carry[h].as_flattened()[j];
                changes[1] += usize::from(candidate.to_le_bytes() != want);
                energy += reference * reference;
                for (sum, x) in error
                    .iter_mut()
                    .zip([state[h].as_flattened()[j], candidate])
                {
                    assert!(x.is_finite());
                    *sum += (f64::from(x) - reference).powi(2);
                }
            }
        }
        for (worst, sum) in self.worst_carry.iter_mut().zip(error) {
            let relative = (sum / energy).sqrt();
            assert!(relative.is_finite());
            *worst = worst.max(relative);
        }
        if changes != [0, 0] {
            println!("layer {layer}: chunk core/carry changes {changes:?}");
        }
        self.core_changes += changes[0];
        self.carry_changes += changes[1];
    }

    pub(super) fn verify(self) {
        println!(
            "chunk core/carry changes {}/{}; closer to FP64 [recurrent, chunk] {:?}; worst carry relative L2 {:?}",
            self.core_changes, self.carry_changes, self.closer, self.worst_carry
        );
        assert_eq!((self.core_changes, self.carry_changes), (0, 0));
    }
}
