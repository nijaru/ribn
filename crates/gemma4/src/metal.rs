//! Prepared Gemma weights resident on one Metal device.
//!
//! Loading reads the preflighted source directly into shared storage without
//! conversion and keeps the tied head as the single token-embedding buffer.

use crate::{Gemma4Config, Gemma4Error, Gemma4Source, LayerParameter, ParameterId};
use engine_metal::{MetalBf16Buffer, MetalBf16Executor};
use std::collections::BTreeMap;
use std::sync::Arc;

/// Every active BF16 parameter uploaded once to one Metal device.
pub struct Gemma4MetalWeights {
    parameters: BTreeMap<ParameterId, MetalBf16Buffer>,
    bytes: u64,
    config: Gemma4Config,
}

impl Gemma4MetalWeights {
    /// Read the complete preflighted source directly into immutable Shared buffers.
    /// # Errors
    /// Rejects allocation/read failures and short/trailing sources. No partial
    /// set is published and no CPU inventory or parameter-sized staging is retained.
    pub fn load(source: &Gemma4Source, executor: &MetalBf16Executor) -> Result<Self, Gemma4Error> {
        source.require_bf16("Metal weight")?;
        let expected = u64::try_from(source.encoded_bytes())
            .map_err(|_| Gemma4Error::new("Metal weight", "source bytes exceed u64"))?;
        let mut parameters = BTreeMap::new();
        let mut bytes = 0_u64;
        for (&id, parameter) in source.parameters() {
            let length = parameter.spec().byte_len()?;
            let buffer = executor
                .read_bf16(length / 2, &mut parameter.bf16_reader()?)
                .map_err(|error| Gemma4Error::new(&parameter.spec().name, error.to_string()))?;
            bytes =
                bytes
                    .checked_add(u64::try_from(length).map_err(|_| {
                        Gemma4Error::new("Metal weight", "parameter bytes exceed u64")
                    })?)
                    .ok_or_else(|| Gemma4Error::new("Metal weight", "total bytes overflow"))?;
            parameters.insert(id, buffer);
        }
        if bytes != expected {
            return Err(Gemma4Error::new("Metal weight", "inventory bytes disagree"));
        }
        Ok(Self {
            parameters,
            bytes,
            config: source.config().clone(),
        })
    }

    #[must_use]
    pub fn parameter(&self, id: ParameterId) -> Option<&MetalBf16Buffer> {
        self.parameters.get(&id)
    }

    /// Decoder-layer parameter; inactive shared-tail roles are absent by design.
    /// # Errors
    /// Rejects an unknown layer or role instead of substituting another owner.
    pub fn layer(
        &self,
        layer: usize,
        parameter: LayerParameter,
    ) -> Result<&MetalBf16Buffer, Gemma4Error> {
        self.parameter(ParameterId::Layer { layer, parameter })
            .ok_or_else(|| {
                Gemma4Error::new(
                    "Metal weight",
                    format!("layer {layer} has no active {parameter:?} parameter"),
                )
            })
    }

    /// Encoded bytes uploaded once; tied-head aliasing does not double count.
    #[must_use]
    pub const fn bytes(&self) -> u64 {
        self.bytes
    }

    #[must_use]
    pub fn len(&self) -> usize {
        self.parameters.len()
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.parameters.is_empty()
    }

    #[must_use]
    pub const fn config(&self) -> &Gemma4Config {
        &self.config
    }
}

impl std::fmt::Debug for Gemma4MetalWeights {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("Gemma4MetalWeights")
            .field("parameters", &self.parameters.len())
            .field("bytes", &self.bytes)
            .finish_non_exhaustive()
    }
}

use crate::cpu::{add, argmax, factors, multiply, ple_combine, scale, softcap};

mod activation;
mod attention;
#[cfg(test)]
mod graph_tests;
mod kv_pool;
mod modelwide;
mod modelwide_executor;
use activation::GeluTable;
use attention::attention_forward;
use engine_metal::{
    MetalAttentionConfig, MetalBf16Error, MetalFfnWeights, MetalLinearShape, MetalProjectionNorm,
};
pub use kv_pool::{KV_PAGE_TOKENS, PrefixCacheStats};
pub use modelwide::{
    DEFAULT_METAL_KV_BLOCKS, DEFAULT_METAL_MAX_BATCH_TOKENS, DEFAULT_METAL_MAX_POSITIONS,
    DEFAULT_METAL_MAX_SEQUENCES, Gemma4MetalLayoutReport, Gemma4MetalModelWide,
    Gemma4MetalModelWideConfig, Gemma4MetalQuant, PackedStepItem, PackedStepOutput,
};
pub use modelwide_executor::Gemma4MetalModelWideExecutor;

// Bound the encoded packed RMS upload, native result and host result to 2 MiB each.
// Larger prompt chunks or PLE geometries retain layer-at-a-time normalization.
const MAX_PACKED_PLE_TOKENS: usize = 64;
const MAX_PACKED_PLE_ELEMENTS: usize = 1 << 20;

/// Host orchestration for one Metal decoder step.
struct MetalOps<'a> {
    executor: &'a MetalBf16Executor,
    gelu: &'a GeluTable,
    gelu_device: Option<&'a MetalBf16Buffer>,
}

fn metal_error(error: &MetalBf16Error) -> Gemma4Error {
    Gemma4Error::new("Metal decoder", error.to_string())
}

impl MetalOps<'_> {
    fn linear_input(
        &self,
        input: &[u16],
        rows: usize,
        weight: &MetalBf16Buffer,
    ) -> Result<(MetalBf16Buffer, MetalLinearShape), Gemma4Error> {
        if rows == 0 || !input.len().is_multiple_of(rows) {
            return Err(Gemma4Error::new("Metal decoder", "linear input rows"));
        }
        let inner = input.len() / rows;
        if inner == 0 || !weight.elements().is_multiple_of(inner) {
            return Err(Gemma4Error::new("Metal decoder", "linear weight shape"));
        }
        let shape = MetalLinearShape {
            rows,
            columns: weight.elements() / inner,
            inner,
        };
        let buffer = self
            .executor
            .upload(input)
            .map_err(|error| metal_error(&error))?;
        Ok((buffer, shape))
    }

    fn linear(
        &self,
        input: &[u16],
        rows: usize,
        weight: &MetalBf16Buffer,
    ) -> Result<Vec<u16>, Gemma4Error> {
        let (buffer, shape) = self.linear_input(input, rows, weight)?;
        let output = self
            .executor
            .linear(&buffer, weight, shape)
            .map_err(|error| metal_error(&error))?;
        Ok(output.bits())
    }

    fn project_normalized(
        &self,
        input: &[u16],
        rows: usize,
        weight: &MetalBf16Buffer,
        norm: MetalProjectionNorm<'_>,
    ) -> Result<Vec<u16>, Gemma4Error> {
        let (buffer, shape) = self.linear_input(input, rows, weight)?;
        let output = self
            .executor
            .project_normalized(&buffer, weight, shape, norm)
            .map_err(|error| metal_error(&error))?;
        Ok(output.bits())
    }

    fn rms_linear_pair(
        &self,
        input: &[u16],
        rows: usize,
        weights: (&MetalBf16Buffer, &MetalBf16Buffer),
        epsilon: f32,
        scale: Option<&MetalBf16Buffer>,
    ) -> Result<(Vec<u16>, Vec<u16>), Gemma4Error> {
        let (buffer, shape) = self.linear_input(input, rows, weights.0)?;
        let (left, right) = self
            .executor
            .rms_linear_pair(&buffer, weights.0, weights.1, shape, epsilon, scale)
            .map_err(|error| metal_error(&error))?;
        drop(buffer);
        // Retire each native output after its copy, rather than retaining both
        // native outputs alongside both CPU vectors during the second copy.
        let left_bits = left.bits();
        drop(left);
        Ok((left_bits, right.bits()))
    }

    fn rms(
        &self,
        input: &[u16],
        rows: usize,
        width: usize,
        epsilon: f32,
        scale: Option<&MetalBf16Buffer>,
    ) -> Result<Vec<u16>, Gemma4Error> {
        let buffer = self
            .executor
            .upload(input)
            .map_err(|error| metal_error(&error))?;
        let output = self
            .executor
            .rms_norm(&buffer, rows, width, epsilon, scale)
            .map_err(|error| metal_error(&error))?;
        Ok(output.bits())
    }

    fn rotary_factors(
        &self,
        config: &Gemma4Config,
        layer: usize,
        positions: &[u32],
    ) -> Result<(MetalBf16Buffer, MetalBf16Buffer), Gemma4Error> {
        let (cosine, sine) = factors(config, layer, positions)?;
        let cosine = self
            .executor
            .upload(&cosine)
            .map_err(|error| metal_error(&error))?;
        let sine = self
            .executor
            .upload(&sine)
            .map_err(|error| metal_error(&error))?;
        Ok((cosine, sine))
    }

    fn attention(
        &self,
        query: &[u16],
        keys: &[u16],
        values: &[u16],
        config: MetalAttentionConfig,
        query_start: usize,
        key_start: usize,
    ) -> Result<Vec<u16>, Gemma4Error> {
        let query = self
            .executor
            .upload(query)
            .map_err(|error| metal_error(&error))?;
        let keys = self
            .executor
            .upload(keys)
            .map_err(|error| metal_error(&error))?;
        let values = self
            .executor
            .upload(values)
            .map_err(|error| metal_error(&error))?;
        let output = self
            .executor
            .attention(&query, &keys, &values, config, query_start, key_start)
            .map_err(|error| metal_error(&error))?;
        Ok(output.bits())
    }
}

struct OwnerCache {
    keys: Vec<u16>,
    values: Vec<u16>,
}

/// Model-local FFN preparation policy. Native remains the default.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum Gemma4MetalFfn {
    #[default]
    Native,
    /// BF16 Graph pairs at 16/64 rows and Down at 64 rows, native elsewhere.
    /// Experimental M3 Max/E4B scope; not a physical-memory or serving guarantee.
    ExperimentalGraph,
}

/// Prepared Gemma weights and execution resources on one Metal device.
///
/// Matmuls, normalization, rotary and attention run on the GPU. Qualified native
/// main FFNs also retain exact activation/products on device; embeddings, other
/// elementwise algebra and the soft cap run on the CPU. Every sequence shares one
/// immutable weight inventory in CPU-accessible Metal storage. Loading uses bounded
/// scratch, without constructing a CPU weight inventory.
pub struct Gemma4MetalModel {
    metal: Gemma4MetalWeights,
    executor: MetalBf16Executor,
    gelu: GeluTable,
    gelu_device: Option<MetalBf16Buffer>,
}

impl Gemma4MetalModel {
    /// Materialize the preflighted source directly in shared Metal storage.
    /// # Errors
    /// Rejects source reads, allocations or Metal preparation failures.
    pub fn load(source: &Gemma4Source, ffn: Gemma4MetalFfn) -> Result<Self, Gemma4Error> {
        let config = source.config();
        let executor = match ffn {
            Gemma4MetalFfn::Native => MetalBf16Executor::new(),
            Gemma4MetalFfn::ExperimentalGraph => {
                if config.hidden_size() != 2560 || config.intermediate_size() != 10240 {
                    return Err(Gemma4Error::new(
                        "Metal FFN",
                        "experimental Graph requires E4B 2560/10240 geometry",
                    ));
                }
                MetalBf16Executor::with_ffn_graphs(config.hidden_size(), config.intermediate_size())
            }
        }
        .map_err(|error| metal_error(&error))?;
        let gelu = GeluTable::new()?;
        let gelu_device = executor
            .native_ffn_supported(1, config.hidden_size(), config.intermediate_size())
            .then(|| executor.upload(gelu.values()))
            .transpose()
            .map_err(|error| metal_error(&error))?;
        let metal = Gemma4MetalWeights::load(source, &executor)?;
        Ok(Self {
            metal,
            executor,
            gelu,
            gelu_device,
        })
    }

    #[must_use]
    pub fn config(&self) -> &Gemma4Config {
        self.metal.config()
    }

    /// Observe physical completion without reopening a failed model.
    /// # Errors
    /// Unresolved work stays model-owned until explicit retry or quarantine.
    pub fn retire_failure(&self) -> Result<(), Gemma4Error> {
        self.executor
            .retire_failure()
            .map_err(|error| metal_error(&error))
    }
}

/// One sequence over a shared Metal model, retaining complete per-owner KV history.
/// Sliding layers mask local spans without evicting them.
pub struct Gemma4MetalDecoder {
    model: Arc<Gemma4MetalModel>,
    caches: Vec<Option<OwnerCache>>,
    position: usize,
}

impl Gemma4MetalDecoder {
    /// Materialize the source and prepare decoder state.
    /// # Errors
    /// Rejects source reads, allocations or Metal preparation failures.
    pub fn load(source: &Gemma4Source) -> Result<Self, Gemma4Error> {
        Self::shared(Arc::new(Gemma4MetalModel::load(
            source,
            Gemma4MetalFfn::Native,
        )?))
    }

    /// Prepare one sequence over an already-loaded model.
    /// # Errors
    /// Rejects a key/value owner that follows its consumer.
    pub fn shared(model: Arc<Gemma4MetalModel>) -> Result<Self, Gemma4Error> {
        model
            .executor
            .check_healthy()
            .map_err(|error| metal_error(&error))?;
        let config = model.config();
        let mut caches = Vec::with_capacity(config.layers().len());
        for (layer, geometry) in config.layers().iter().enumerate() {
            if geometry.kv_owner > layer {
                return Err(Gemma4Error::new(
                    "Metal decoder",
                    "key/value owner must not follow its consumer",
                ));
            }
            caches.push((geometry.kv_owner == layer).then(|| OwnerCache {
                keys: Vec::new(),
                values: Vec::new(),
            }));
        }
        Ok(Self {
            model,
            caches,
            position: 0,
        })
    }

    #[must_use]
    pub const fn position(&self) -> usize {
        self.position
    }

    /// Clear continuation state; weights stay bound.
    pub fn reset(&mut self) {
        for cache in self.caches.iter_mut().flatten() {
            cache.keys.clear();
            cache.values.clear();
        }
        self.position = 0;
    }

    /// Process a prompt chunk and return post-soft-cap logits for its last token.
    /// # Errors
    /// Rejects empty/out-of-range or media tokens and a chunk past the context.
    pub fn prefill(&mut self, tokens: &[u32]) -> Result<Vec<u16>, Gemma4Error> {
        self.step(tokens)
    }

    /// Process one token and return its post-soft-cap logits.
    /// # Errors
    /// As [`Self::prefill`].
    pub fn decode(&mut self, token: u32) -> Result<Vec<u16>, Gemma4Error> {
        self.step(&[token])
    }

    fn step(&mut self, tokens: &[u32]) -> Result<Vec<u16>, Gemma4Error> {
        self.model
            .executor
            .check_healthy()
            .map_err(|error| metal_error(&error))?;
        let sequence = tokens.len();
        let end = self
            .position
            .checked_add(sequence)
            .ok_or_else(|| Gemma4Error::new("Metal decoder", "position overflow"))?;
        let config = self.model.config();
        if sequence == 0
            || end > config.max_position_embeddings()
            || tokens
                .iter()
                .any(|&token| token as usize >= config.vocab_size())
        {
            return Err(Gemma4Error::new(
                "Metal decoder",
                "empty, overlong or out-of-range token chunk",
            ));
        }
        config.validate_text_tokens(tokens)?;
        let lengths: Vec<_> = self
            .caches
            .iter()
            .map(|cache| {
                cache
                    .as_ref()
                    .map(|cache| (cache.keys.len(), cache.values.len()))
            })
            .collect();
        let position = self.position;
        let result = run_step(
            &self.model.metal,
            &MetalOps {
                executor: &self.model.executor,
                gelu: &self.model.gelu,
                gelu_device: self.model.gelu_device.as_ref(),
            },
            &mut self.caches,
            position,
            tokens,
        );
        let result = result.and_then(|logits| {
            self.model
                .executor
                .check_healthy()
                .map_err(|error| metal_error(&error))?;
            Ok(logits)
        });
        match result {
            Ok(logits) => {
                self.position = end;
                Ok(logits)
            }
            Err(error) => {
                for (cache, lengths) in self.caches.iter_mut().zip(lengths) {
                    if let (Some(cache), Some((keys, values))) = (cache, lengths) {
                        cache.keys.truncate(keys);
                        cache.values.truncate(values);
                    }
                }
                Err(error)
            }
        }
    }
}

fn run_step(
    metal: &Gemma4MetalWeights,
    ops: &MetalOps<'_>,
    caches: &mut [Option<OwnerCache>],
    position: usize,
    tokens: &[u32],
) -> Result<Vec<u16>, Gemma4Error> {
    let config = metal.config();
    let sequence = tokens.len();
    let hidden_size = config.hidden_size();
    let ple = config.ple_dim();
    let packed = config.packed_ple_dim();
    let epsilon = config.rms_norm_eps();
    let embedding = metal
        .parameter(ParameterId::TokenEmbedding)
        .ok_or_else(|| Gemma4Error::new("Metal decoder", "missing token embedding"))?;
    let embed_scale = f32_value(bf16_f32(usize_to_f32(hidden_size).sqrt()));
    let mut hidden = Vec::with_capacity(sequence * hidden_size);
    for &token in tokens {
        let row = token_row(embedding, token as usize, hidden_size)?;
        hidden.extend(scale(row, embed_scale)?);
    }
    let ple_embedding = metal
        .parameter(ParameterId::PleEmbedding)
        .ok_or_else(|| Gemma4Error::new("Metal decoder", "missing per-layer embedding"))?;
    let ple_scale = f32_value(bf16_f32(usize_to_f32(ple).sqrt()));
    let mut identity = Vec::with_capacity(sequence * packed);
    for &token in tokens {
        let row = token_row(ple_embedding, token as usize, packed)?;
        identity.extend(scale(row, ple_scale)?);
    }
    let mut projection = ops.linear(
        &hidden,
        sequence,
        metal
            .parameter(ParameterId::PleProjection)
            .ok_or_else(|| Gemma4Error::new("Metal decoder", "missing PLE projection"))?,
    )?;
    projection = scale(&projection, 1.0 / usize_to_f32(hidden_size).sqrt())?;
    let ple_norm = metal
        .parameter(ParameterId::PleNorm)
        .ok_or_else(|| Gemma4Error::new("Metal decoder", "missing PLE norm"))?;
    // [token, layer, PLE] contains independent contiguous RMS groups sharing one scale.
    // Keep each group's reduction unchanged without growing scratch with long chunks.
    let packed_ple =
        sequence <= MAX_PACKED_PLE_TOKENS && projection.len() <= MAX_PACKED_PLE_ELEMENTS;
    if packed_ple {
        projection = ops.rms(
            &projection,
            sequence * config.layers().len(),
            ple,
            epsilon,
            Some(ple_norm),
        )?;
    }
    let mut per_layer = Vec::with_capacity(config.layers().len());
    for layer in 0..config.layers().len() {
        let mut slice = Vec::with_capacity(sequence * ple);
        let mut token_slice = Vec::with_capacity(sequence * ple);
        for token in 0..sequence {
            let base = token * packed + layer * ple;
            slice.extend_from_slice(&projection[base..base + ple]);
            token_slice.extend_from_slice(&identity[base..base + ple]);
        }
        let context = if packed_ple {
            slice
        } else {
            ops.rms(&slice, sequence, ple, epsilon, Some(ple_norm))?
        };
        per_layer.push(ple_combine(&context, &token_slice)?);
    }

    let positions: Vec<u32> = (position..position + sequence)
        .map(|value| {
            u32::try_from(value)
                .map_err(|_| Gemma4Error::new("Metal decoder", "position exceeds u32"))
        })
        .collect::<Result<_, _>>()?;
    for (layer, geometry) in config.layers().iter().enumerate() {
        hidden = layer_forward(
            config,
            metal,
            caches,
            ops,
            geometry,
            layer,
            position,
            sequence,
            epsilon,
            &positions,
            &hidden,
            &per_layer[layer],
        )?;
    }
    let last = &hidden[(sequence - 1) * hidden_size..];
    let normalized = ops.rms(
        last,
        1,
        hidden_size,
        epsilon,
        Some(
            metal
                .parameter(ParameterId::FinalNorm)
                .ok_or_else(|| Gemma4Error::new("Metal decoder", "missing final norm"))?,
        ),
    )?;
    let logits = ops.linear(&normalized, 1, embedding_buffer(metal)?)?;
    softcap(&logits, config.final_logit_softcapping())
}

fn embedding_buffer(metal: &Gemma4MetalWeights) -> Result<&MetalBf16Buffer, Gemma4Error> {
    metal
        .parameter(ParameterId::TokenEmbedding)
        .ok_or_else(|| Gemma4Error::new("Metal decoder", "missing token embedding"))
}

fn token_row(
    parameter: &MetalBf16Buffer,
    token: usize,
    width: usize,
) -> Result<&[u16], Gemma4Error> {
    if width == 0
        || !parameter.elements().is_multiple_of(width)
        || token >= parameter.elements() / width
    {
        return Err(Gemma4Error::new(
            "Metal decoder",
            "token exceeds its embedding table",
        ));
    }
    Ok(&parameter.as_slice()[token * width..(token + 1) * width])
}

#[expect(
    clippy::cast_precision_loss,
    reason = "model dimensions are small positive integers"
)]
fn usize_to_f32(value: usize) -> f32 {
    value as f32
}

fn bf16_f32(value: f32) -> u16 {
    crate::bf16(value)
}

fn f32_value(bits: u16) -> f32 {
    f32::from_bits(u32::from(bits) << 16)
}

#[expect(
    clippy::too_many_arguments,
    reason = "one decoder layer's semantic inputs, kept explicit"
)]
fn layer_forward(
    config: &Gemma4Config,
    metal: &Gemma4MetalWeights,
    caches: &mut [Option<OwnerCache>],
    ops: &MetalOps<'_>,
    geometry: &crate::LayerGeometry,
    layer: usize,
    position: usize,
    sequence: usize,
    epsilon: f32,
    positions: &[u32],
    hidden: &[u16],
    per_layer: &[u16],
) -> Result<Vec<u16>, Gemma4Error> {
    let hidden = attention_forward(
        config, metal, caches, ops, geometry, layer, position, sequence, epsilon, positions, hidden,
    )?;
    feedforward_forward(metal, ops, layer, sequence, epsilon, &hidden, per_layer)
}

fn feedforward_forward(
    metal: &Gemma4MetalWeights,
    ops: &MetalOps<'_>,
    layer: usize,
    sequence: usize,
    epsilon: f32,
    hidden: &[u16],
    per_layer: &[u16],
) -> Result<Vec<u16>, Gemma4Error> {
    let hidden_size = metal
        .layer(layer, LayerParameter::PreFeedforwardNorm)?
        .elements();
    let residual = hidden.to_vec();
    // Qualified M3 Max/E4B chunks retain the complete main FFN on device.
    // <=64 rows owns <=5 MiB +4 bytes of native per-call buffers including
    // the input upload (plus the prepared 128 KiB table); no shared pool grant.
    let normed = if let Some(table) = ops.gelu_device.filter(|_| sequence <= 64) {
        let output = ops
            .executor
            .native_ffn(
                hidden,
                MetalFfnWeights {
                    gate: metal.layer(layer, LayerParameter::Gate)?,
                    up: metal.layer(layer, LayerParameter::Up)?,
                    down: metal.layer(layer, LayerParameter::Down)?,
                    table,
                    input_scale: metal.layer(layer, LayerParameter::PreFeedforwardNorm)?,
                    output_scale: metal.layer(layer, LayerParameter::PostFeedforwardNorm)?,
                },
                MetalLinearShape {
                    rows: sequence,
                    columns: metal.config().intermediate_size(),
                    inner: hidden_size,
                },
                epsilon,
            )
            .map_err(|e| metal_error(&e))?;
        output.bits()
    } else {
        let (gate, up) = ops.rms_linear_pair(
            hidden,
            sequence,
            (
                metal.layer(layer, LayerParameter::Gate)?,
                metal.layer(layer, LayerParameter::Up)?,
            ),
            epsilon,
            Some(metal.layer(layer, LayerParameter::PreFeedforwardNorm)?),
        )?;
        let product = multiply(&ops.gelu.apply(&gate)?, &up)?;
        ops.project_normalized(
            &product,
            sequence,
            metal.layer(layer, LayerParameter::Down)?,
            MetalProjectionNorm {
                width: hidden_size,
                epsilon,
                scale: Some(metal.layer(layer, LayerParameter::PostFeedforwardNorm)?),
                rotary: None,
            },
        )?
    };
    let hidden = add(&residual, &normed)?;
    let residual = hidden.clone();
    let gate = ops.linear(
        &hidden,
        sequence,
        metal.layer(layer, LayerParameter::PleGate)?,
    )?;
    let product = multiply(&ops.gelu.apply(&gate)?, per_layer)?;
    let normed = ops.project_normalized(
        &product,
        sequence,
        metal.layer(layer, LayerParameter::PleProjection)?,
        MetalProjectionNorm {
            width: hidden_size,
            epsilon,
            scale: Some(metal.layer(layer, LayerParameter::PostPleNorm)?),
            rotary: None,
        },
    )?;
    let hidden = add(&residual, &normed)?;
    let scalar = metal.layer(layer, LayerParameter::LayerScalar)?.bits();
    scale(&hidden, f32_value(scalar[0]))
}

/// Token index of the largest soft-capped logit.
/// # Errors
/// Rejects an empty logit row.
pub fn metal_argmax(logits: &[u16]) -> Result<u32, Gemma4Error> {
    argmax(logits).ok_or_else(|| Gemma4Error::new("Metal decoder", "empty logits"))
}
