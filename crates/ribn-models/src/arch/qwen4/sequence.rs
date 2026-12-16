//! Synchronous, single-request reference forward on the pinned packed shards.
//! Calls consume their continuation: a failed layer or output drops the whole
//! request rather than exposing a partially advanced set of histories.
use super::{
    Math, Pointwise,
    decode::{AttentionHistory, Matrix, convolve, gate_core, recurrent},
    experts::{
        Branches, DecodeExpert, Expert, Hidden, Mixer, OutputHead, Router, add_shared, combine,
        combine_with, inject, prefill_grouped,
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

enum Pass<'a> {
    Prefill(&'a mut dyn PrefillKernels),
    Decode(Option<&'a mut dyn DecodeExpert>),
}

/// Numerical adapters for one prompt batch.
pub trait PrefillKernels {
    fn router(&mut self, router: &Router, inputs: &[Hidden]) -> Vec<[f32; 256]>;
    fn ple(&mut self, weights: &[Hidden], inputs: &[Hidden]) -> Vec<u16>;
    fn fp8(&mut self) -> &mut dyn Gemm;
}

pub struct Head {
    pub mixed: Hidden,
    pub logits: Vec<f32>,
}

struct Block {
    attention: Mixer,
    feed_forward: Mixer,
    router: Router,
    shared: Expert,
    projection: Projection,
}

enum Projection {
    Gdn(GdnProjections),
    Attention(AttentionProjections),
}

enum Layer<'a> {
    Gdn {
        proj: &'a GdnProjections,
        history: Box<[[f32; 8192]; 3]>,
        carry: Box<[Matrix; 32]>,
    },
    Attention(&'a AttentionProjections, Box<AttentionHistory>),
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

/// Resident non-routed weights for the pinned pair. Token embeddings and
/// selected experts are still read from the shard as needed.
pub struct Model {
    shard: Shard,
    table: HostTable,
    ple: Ple,
    head: OutputHead,
    blocks: Vec<Block>,
}

impl Model {
    pub fn load(mut shard: Shard, table: HostTable) -> Result<Self> {
        let mut blocks = Vec::with_capacity(40);
        for layer in 0..40 {
            blocks.push(Block {
                attention: Mixer::attention(&mut shard, layer)?,
                feed_forward: Mixer::feed_forward(&mut shard, layer)?,
                router: Router::load(&mut shard, layer)?,
                shared: shard.expert(layer, None)?,
                projection: if layer % 4 == 3 {
                    Projection::Attention(AttentionProjections::load(&mut shard, layer)?)
                } else {
                    Projection::Gdn(GdnProjections::load(&mut shard, layer)?)
                },
            });
        }
        Ok(Self {
            ple: Ple::load(&mut shard)?,
            head: OutputHead::load(&mut shard)?,
            shard,
            table,
            blocks,
        })
    }

    /// Start from empty histories, including after a failed forward. The
    /// mutable shard cursor permits one live request at a time.
    pub fn sequence(&mut self) -> Sequence<'_> {
        Sequence {
            shard: &mut self.shard,
            table: &self.table,
            ple: &self.ple,
            head: &self.head,
            ple_state: PleState::default(),
            layers: self
                .blocks
                .iter()
                .map(|block| {
                    let cache = match &block.projection {
                        Projection::Attention(proj) => Layer::Attention(proj, Box::default()),
                        Projection::Gdn(proj) => Layer::Gdn {
                            proj,
                            history: boxed_rows(|| std::array::from_fn(|_| 0.)),
                            carry: boxed_rows(|| std::array::from_fn(|_| [0.; 128])),
                        },
                    };
                    (block, cache)
                })
                .collect(),
            position: 0,
        }
    }
}

pub struct Sequence<'a> {
    shard: &'a mut Shard,
    table: &'a HostTable,
    ple: &'a Ple,
    ple_state: PleState,
    head: &'a OutputHead,
    layers: Vec<(&'a Block, Layer<'a>)>,
    position: usize,
}

impl Sequence<'_> {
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
        self.forward(tokens, Pass::Prefill(kernels), math)
    }

    pub fn decode(self, token: u32, math: &mut Math<'_>) -> Result<(Self, Head)> {
        self.forward(&[token], Pass::Decode(None), math)
    }

    /// Decode with an explicit packed routed-expert adapter. All routing,
    /// weighting and request histories remain model-owned.
    pub fn decode_with(
        self,
        token: u32,
        expert: &mut dyn DecodeExpert,
        math: &mut Math<'_>,
    ) -> Result<(Self, Head)> {
        self.forward(&[token], Pass::Decode(Some(expert)), math)
    }

    fn forward(
        mut self,
        tokens: &[u32],
        pass: Pass<'_>,
        math: &mut Math<'_>,
    ) -> Result<(Self, Head)> {
        let (mut kernels, mut expert) = match pass {
            Pass::Prefill(k) => (Some(k), None),
            Pass::Decode(e) => (None, e),
        };
        let batch = DenseBatch::for_rows(tokens.len());
        let mut states: Vec<Branches> = tokens
            .iter()
            .map(|&token| Ok([self.shard.embedding(token)?; 4]))
            .collect::<Result<_>>()?;
        for (layer, (block, cache)) in self.layers.iter_mut().enumerate() {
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
            let (inputs, injects) = mix(&block.attention, &states, batch, math)?;
            let fp8 = kernels
                .as_mut()
                .filter(|_| tokens.len() == 64)
                .map(|k| k.fp8());
            let updates = cache.project(&inputs, fp8, math)?;
            for ((state, output), add) in states.iter_mut().zip(&updates).zip(injects) {
                inject(state, output, add);
            }
            let (inputs, injects) = mix(&block.feed_forward, &states, batch, math)?;
            let router = &block.router;
            let shared = &block.shared;
            let mut load = |id| self.shard.expert(layer, Some(id));
            if let Some(k) = &mut kernels {
                let scores = k.router(router, &inputs);
                if scores.len() != inputs.len() {
                    return Err(RibnError::InvalidArgument(
                        "wrong Qwen4 router row count".into(),
                    ));
                }
                let selections = inputs
                    .iter()
                    .zip(scores)
                    .map(|(x, row)| router.dispatch_prefill(x, row, math))
                    .collect::<Result<Vec<_>>>()?;
                let sums = prefill_grouped(&inputs, &selections, math, load)?;
                let shared_rows =
                    (tokens.len() == 64).then(|| shared.fp8_shared(k.fp8(), &inputs, math));
                for (i, (state, add)) in states.iter_mut().zip(injects).enumerate() {
                    let update = if let Some(rows) = &shared_rows {
                        let gate = Pointwise::Sigmoid.scalar(math, selections[i].shared_logit());
                        std::array::from_fn(|j| bits(gate.mul_add(bf(rows[i][j]), bf(sums[i][j]))))
                    } else {
                        add_shared(&inputs[i], batch, &selections[i], shared, &sums[i], math)?
                    };
                    inject(state, &update, add);
                }
            } else {
                let routing = router.dispatch(&inputs[0], math)?;
                let x = &inputs[0];
                let update = if let Some(kernel) = &mut expert {
                    combine_with(x, &routing, shared, math, |id, _| {
                        Ok(kernel.project(&load(id)?, x)?.into_iter().map(bf))
                    })?
                } else {
                    combine(x, &routing, shared, math, load)?
                };
                inject(&mut states[0], &update, injects[0]);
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

impl Layer<'_> {
    fn project(
        &mut self,
        inputs: &[Hidden],
        mut fp8: Option<&mut dyn Gemm>,
        math: &mut Math<'_>,
    ) -> Result<Vec<Hidden>> {
        let batch = DenseBatch::for_rows(inputs.len());
        match self {
            Self::Gdn {
                proj,
                history,
                carry,
            } => {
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
                    gdn_prefill(proj, inputs, history, carry, math, fp8)
                }
            }
            Self::Attention(proj, hist) => {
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
