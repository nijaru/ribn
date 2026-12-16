//! Synchronous, single-request reference forward on the pinned packed shards.
//! Calls consume their continuation: a failed layer or output drops the whole
//! request rather than exposing a partially advanced set of histories.
use super::{
    Math, Pointwise,
    decode::{AttentionHistory, Matrix, convolve, gate_core, recurrent},
    experts::{
        Branches, Hidden, Mixer, OutputHead, Router, combine, combine_prefill, inject,
        prefill_routed_update,
    },
    ple::{Ple, PleState},
    prefill::{GdnRow, chunked_gdn},
    projections::{AttentionProjections, DenseBatch, GdnProjections, fp8::Gemm},
    shard::Shard,
};
use ribn_core::{
    HostTable, Result, RibnError,
    dtype::{bf16_to_f32 as bf, f32_to_bf16 as bits},
};

/// Numerical adapters for one prompt batch. Decode needs only pointwise math.
pub trait PrefillKernels {
    fn router(&mut self, router: &Router, inputs: &[Hidden]) -> Vec<[f32; 256]>;
    fn ple(&mut self, weights: &[Hidden], inputs: &[Hidden]) -> Vec<u16>;
    fn fp8(&mut self) -> &mut dyn Gemm;
}

pub struct Head {
    pub mixed: Hidden,
    pub logits: Vec<f32>,
}

enum Layer {
    Gdn {
        history: Box<[[f32; 8192]; 3]>,
        carry: Box<[Matrix; 32]>,
    },
    Attention(Box<AttentionHistory>),
}

// Construct one row at a time: a layer's carry alone is 2 MiB.
fn boxed_rows<T, const N: usize>(row: impl FnMut() -> T) -> Box<[T; N]> {
    std::iter::repeat_with(row)
        .take(N)
        .collect::<Box<[_]>>()
        .try_into()
        .ok()
        .unwrap()
}

pub struct Sequence<'a> {
    shard: &'a mut Shard,
    table: &'a HostTable,
    ple: Ple,
    ple_state: PleState,
    head: OutputHead,
    layers: [Layer; 40],
    position: usize,
}

impl<'a> Sequence<'a> {
    pub fn new(shard: &'a mut Shard, table: &'a HostTable) -> Result<Self> {
        Ok(Self {
            ple: Ple::load(shard)?,
            head: OutputHead::load(shard)?,
            shard,
            table,
            ple_state: PleState::default(),
            layers: std::array::from_fn(|i| {
                if i % 4 == 3 {
                    Layer::Attention(Box::default())
                } else {
                    Layer::Gdn {
                        history: boxed_rows(|| std::array::from_fn(|_| 0.)),
                        carry: boxed_rows(|| std::array::from_fn(|_| [0.; 128])),
                    }
                }
            }),
            position: 0,
        })
    }

    #[must_use]
    pub fn position(&self) -> usize {
        self.position
    }

    /// Append a dense prompt batch and return the last row's head.
    /// Only the packed path through 33 rows and the 64-row FP8 path
    /// are implemented. Single tokens use `decode`.
    pub fn prefill(
        self,
        tokens: &[u32],
        kernels: &mut dyn PrefillKernels,
        math: &mut Math<'_>,
    ) -> Result<(Self, Head)> {
        if !matches!(tokens.len(), 2..=33 | 64) || self.position + tokens.len() > 2048 {
            return Err(RibnError::InvalidArgument(
                "unsupported dense Qwen4 prefill shape".into(),
            ));
        }
        self.forward(tokens, Some(kernels), math)
    }

    pub fn decode(self, token: u32, math: &mut Math<'_>) -> Result<(Self, Head)> {
        self.forward(&[token], None, math)
    }

    fn forward(
        mut self,
        tokens: &[u32],
        mut kernels: Option<&mut dyn PrefillKernels>,
        math: &mut Math<'_>,
    ) -> Result<(Self, Head)> {
        let batch = DenseBatch::for_rows(tokens.len());
        let mut states: Vec<Branches> = tokens
            .iter()
            .map(|&token| Ok([self.shard.embedding(token)?; 4]))
            .collect::<Result<_>>()?;
        for (layer, cache) in self.layers.iter_mut().enumerate() {
            if layer == 1 {
                if let Some(k) = &mut kernels
                    && batch == DenseBatch::Unsplit
                {
                    self.ple.prefill(
                        self.table,
                        &mut self.ple_state,
                        tokens,
                        &mut states,
                        math,
                        |w, x| k.ple(w, x),
                    )?;
                } else {
                    for (&token, state) in tokens.iter().zip(&mut states) {
                        self.ple
                            .step_with(self.table, &mut self.ple_state, token, state, math)?;
                    }
                }
            }
            let (inputs, injects) =
                mix(&Mixer::attention(self.shard, layer)?, &states, batch, math)?;
            let fp8 = kernels
                .as_mut()
                .filter(|_| tokens.len() == 64)
                .map(|k| k.fp8());
            let updates = cache.project(self.shard, layer, &inputs, fp8, math)?;
            for ((state, output), add) in states.iter_mut().zip(&updates).zip(injects) {
                inject(state, output, add);
            }
            let (inputs, injects) = mix(
                &Mixer::feed_forward(self.shard, layer)?,
                &states,
                batch,
                math,
            )?;
            let router = Router::load(self.shard, layer)?;
            let shared = self.shard.expert(layer, None)?;
            let scores = kernels.as_mut().map(|k| k.router(&router, &inputs));
            if let Some(rows) = &scores
                && rows.len() != inputs.len()
            {
                return Err(RibnError::InvalidArgument(
                    "wrong Qwen4 router row count".into(),
                ));
            }
            let shared_rows = kernels
                .as_mut()
                .filter(|_| tokens.len() == 64)
                .map(|k| shared.fp8_shared(k.fp8(), &inputs, math));
            for (i, ((state, x), add)) in states.iter_mut().zip(&inputs).zip(injects).enumerate() {
                let load = |id| self.shard.expert(layer, Some(id));
                let update = if let Some(rows) = &scores {
                    let routing = router.dispatch_prefill(x, rows[i], math)?;
                    if let Some(shared) = &shared_rows {
                        let update = prefill_routed_update(x, &routing, math, load)?;
                        let gate = Pointwise::Sigmoid.scalar(math, routing.shared_logit());
                        std::array::from_fn(|j| bits(gate.mul_add(bf(shared[i][j]), bf(update[j]))))
                    } else {
                        combine_prefill(x, batch, &routing, &shared, math, load)?
                    }
                } else {
                    let routing = router.dispatch(x, math)?;
                    combine(x, &routing, &shared, math, load)?
                };
                inject(state, &update, add);
            }
        }
        let mixed = self.head.mix_with(states.last().unwrap(), math)?;
        let logits = self.head.logits(&mixed)?;
        if logits.iter().any(|x| !x.is_finite()) {
            return Err(RibnError::InvalidArgument("nonfinite Qwen4 logits".into()));
        }
        self.position += tokens.len();
        Ok((self, Head { mixed, logits }))
    }
}

fn mix(
    mixer: &Mixer,
    states: &[Branches],
    batch: DenseBatch,
    math: &mut Math<'_>,
) -> Result<(Vec<Hidden>, Vec<[f32; 4]>)> {
    states
        .iter()
        .map(|state| mixer.mix_batch(state, batch, math))
        .collect()
}

impl Layer {
    fn project(
        &mut self,
        shard: &mut Shard,
        layer: usize,
        inputs: &[Hidden],
        mut fp8: Option<&mut dyn Gemm>,
        math: &mut Math<'_>,
    ) -> Result<Vec<Hidden>> {
        let batch = DenseBatch::for_rows(inputs.len());
        match self {
            Self::Gdn { history, carry } => {
                let proj = GdnProjections::load(shard, layer)?;
                if let [x] = inputs {
                    let mut heads = [[0; 128]; 32];
                    recurrent(
                        &proj.weights(),
                        &proj.input(x)?.input(),
                        history,
                        carry,
                        &mut [[0; 128]; 64],
                        &mut heads,
                        math,
                    );
                    Ok(vec![proj.output(&heads)?])
                } else {
                    gdn_prefill(&proj, inputs, history, carry, math, fp8)
                }
            }
            Self::Attention(hist) => {
                let proj = AttentionProjections::load(shard, layer)?;
                let rows = if let Some(gemm) = &mut fp8 {
                    proj.fp8_inputs(*gemm, inputs)?
                } else {
                    inputs
                        .iter()
                        .map(|x| proj.input(x))
                        .collect::<Result<_>>()?
                };
                let mut heads = vec![[[0; 256]; 16]; inputs.len()];
                for (row, out) in rows.iter().zip(&mut heads) {
                    if inputs.len() == 1 {
                        hist.step(&proj.weights(), &row.input(), out, math)?;
                    } else {
                        hist.step_dense_prefill(&proj.weights(), &row.input(), out, math)?;
                    }
                }
                if let Some(gemm) = fp8 {
                    Ok(proj.fp8_outputs(gemm, heads.as_flattened().as_flattened()))
                } else {
                    heads.iter().map(|h| proj.output_batch(h, batch)).collect()
                }
            }
        }
    }
}

fn gdn_prefill(
    proj: &GdnProjections,
    inputs: &[Hidden],
    history: &mut [[f32; 8192]; 3],
    carry: &mut [Matrix; 32],
    math: &mut Math<'_>,
    mut fp8: Option<&mut dyn Gemm>,
) -> Result<Vec<Hidden>> {
    let weights = proj.weights();
    let batch = DenseBatch::for_rows(inputs.len());
    let mut rows = Vec::with_capacity(inputs.len());
    let mut gates = Vec::with_capacity(inputs.len());
    let projected = if let Some(probe) = &mut fp8 {
        proj.fp8_inputs(*probe, inputs)
    } else {
        inputs
            .iter()
            .map(|x| proj.input_batch(x, batch))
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
