//! Decode-step executor for the pinned Qwen3.8-27B text path.
//!
//! Assembles one batch-1, host-driven, greedy-first decode step over the
//! staged encoded weights: embedding lookup, per-layer GDN/full-attention
//! sequencing across [`CudaHybridState`], FFN, and the greedy output head.
//! Layer sequencing mirrors `host_gdn_ar_step`/`host_full_attn_ar_step`,
//! which are llama.cpp-verified at `cc83d7b48`; each launch is the
//! corresponding parity-tested CUDA kernel. Serving prefills a prompt with the
//! same-sequence chunk path below, which batches token-independent work while
//! keeping recurrent and KV updates causal, and leaves the final sampling token
//! on the batch-1 step; `benchmarks/qwen-prefill-qualification.md` records the
//! parity and serving gates behind that selection.
//!
//! The executor defines its own [`QwenLayerKind`] so `engine-gguf` remains
//! optional; model providers translate their layer catalogs into this
//! data-only plan.

use std::ops::Range;
use std::sync::Arc;

use cudarc::driver::{
    CudaContext, CudaEvent, CudaSlice, CudaStream, CudaView, CudaViewMut, PinnedHostSlice,
};
use engine_core::DataType;

use crate::activation::CudaQ8_1Quantizer;
use crate::cuda::{CudaF32Weight, CudaQuantizedWeight};
use crate::member_descriptor::DescriptorLayout;
use crate::model_ops::member::MemberOps;
use crate::model_ops::{CudaModelKernelError, CudaQwen35Ops};
use crate::ordered_gdn::OrderedGdnPrefill;
use crate::quantized::{
    CudaIq4XsQ8_1Gemv, CudaQ4KEmbedding, CudaQ4KQ8_1Gemv, CudaQ5KQ8_1Gemv, CudaQ6KQ8_1Gemv,
    CudaQ8_0Q8_1Gemv, CudaQuantizedKernelError, MAX_BATCH_MEMBERS, WIDE_PREFILL_MEMBERS,
    WidePrefillProjector,
};
use crate::staging::{CudaQwen35Weights, QwenGemvKernel};
use crate::state::descriptor::DescriptorWorkspace;

mod member_state;
use crate::state::{CudaHybridState, CudaStateError};
use member_state::BatchStates;

use crate::{
    ATTN_HEAD_DIM, ATTN_KV_HEADS, ATTN_Q_HEADS, ATTN_ROPE_BASE, ATTN_ROT_DIMS, GDN_D_CONV,
    GDN_HEAD_DIM, GDN_INNER, GDN_K_HEADS, GDN_QKV_DIM, GDN_V_HEADS, N_EMBD, N_FF,
};

/// First q/k channel offset inside the joint GDN qkv projection output.
const GDN_K_OFFSET: usize = GDN_K_HEADS * GDN_HEAD_DIM;
/// First v channel offset inside the joint GDN qkv projection output.
const GDN_V_OFFSET: usize = 2 * GDN_K_OFFSET;

const RECURRENT_LAYER_TENSORS: &[&str] = &[
    "attn_gate.weight",
    "attn_norm.weight",
    "attn_qkv.weight",
    "ffn_down.weight",
    "ffn_gate.weight",
    "ffn_up.weight",
    "post_attention_norm.weight",
    "ssm_a",
    "ssm_alpha.weight",
    "ssm_beta.weight",
    "ssm_conv1d.weight",
    "ssm_dt.bias",
    "ssm_norm.weight",
    "ssm_out.weight",
];

const FULL_ATTENTION_LAYER_TENSORS: &[&str] = &[
    "attn_k.weight",
    "attn_k_norm.weight",
    "attn_norm.weight",
    "attn_output.weight",
    "attn_q.weight",
    "attn_q_norm.weight",
    "attn_v.weight",
    "ffn_down.weight",
    "ffn_gate.weight",
    "ffn_up.weight",
    "post_attention_norm.weight",
];

/// Which decoder block geometry a language layer uses.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum QwenLayerKind {
    /// Gated-DeltaNet recurrent block.
    Recurrent,
    /// Standard full-attention block.
    FullAttention,
}

/// Errors surfaced by the decode-step executor.
#[derive(Debug)]
pub enum CudaDecodeError {
    /// A weight tensor is missing from the staged set.
    MissingTensor(String),
    /// A required GEMV kernel was not compiled during staging.
    MissingKernel(u32),
    /// The layer plan or the physical state does not match the pinned
    /// geometry.
    InvalidPlan(String),
    /// The physical state rejected a typed access.
    State(CudaStateError),
    /// A quantized GEMV or embedding kernel failed.
    Kernel(CudaQuantizedKernelError),
    /// A model-op kernel failed.
    Ops(CudaModelKernelError),
    /// A device allocation or copy failed.
    Driver(String),
    /// The token position exceeded the KV token capacity.
    PositionOverflow { position: u32, capacity: u32 },
}

impl std::fmt::Display for CudaDecodeError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::MissingTensor(name) => write!(f, "staged weights lack {name:?}"),
            Self::MissingKernel(value_type) => {
                write!(f, "no staged GEMV kernel for value type {value_type}")
            }
            Self::InvalidPlan(message) => write!(f, "invalid decode plan: {message}"),
            Self::State(error) => write!(f, "physical state error: {error}"),
            Self::Kernel(error) => write!(f, "quantized kernel error: {error}"),
            Self::Ops(error) => write!(f, "model-op kernel error: {error}"),
            Self::Driver(message) => write!(f, "CUDA driver error: {message}"),
            Self::PositionOverflow { position, capacity } => write!(
                f,
                "token position {position} exceeds KV capacity {capacity}"
            ),
        }
    }
}

impl std::error::Error for CudaDecodeError {}

impl From<CudaStateError> for CudaDecodeError {
    fn from(error: CudaStateError) -> Self {
        Self::State(error)
    }
}

impl From<CudaQuantizedKernelError> for CudaDecodeError {
    fn from(error: CudaQuantizedKernelError) -> Self {
        Self::Kernel(error)
    }
}

impl From<CudaModelKernelError> for CudaDecodeError {
    fn from(error: CudaModelKernelError) -> Self {
        Self::Ops(error)
    }
}

struct CommonLayerTensorNames {
    attn_norm: String,
    post_attention_norm: String,
    ffn_gate: String,
    ffn_up: String,
    ffn_down: String,
}

struct RecurrentLayerTensorNames {
    attn_qkv: String,
    attn_gate: String,
    ssm_beta: String,
    ssm_alpha: String,
    ssm_dt_bias: String,
    ssm_a: String,
    ssm_conv1d: String,
    ssm_norm: String,
    ssm_out: String,
}

struct FullAttentionLayerTensorNames {
    q: String,
    q_norm: String,
    k: String,
    k_norm: String,
    v: String,
    output: String,
}

enum AttentionLayerTensorNames {
    Recurrent(RecurrentLayerTensorNames),
    FullAttention(FullAttentionLayerTensorNames),
}

struct LayerTensorNames {
    common: CommonLayerTensorNames,
    attention: AttentionLayerTensorNames,
}

impl LayerTensorNames {
    fn new(layer: usize, kind: QwenLayerKind) -> Self {
        let prefix = format!("blk.{layer}.");
        let common = CommonLayerTensorNames {
            attn_norm: format!("{prefix}attn_norm.weight"),
            post_attention_norm: format!("{prefix}post_attention_norm.weight"),
            ffn_gate: format!("{prefix}ffn_gate.weight"),
            ffn_up: format!("{prefix}ffn_up.weight"),
            ffn_down: format!("{prefix}ffn_down.weight"),
        };
        let attention = match kind {
            QwenLayerKind::Recurrent => {
                AttentionLayerTensorNames::Recurrent(RecurrentLayerTensorNames {
                    attn_qkv: format!("{prefix}attn_qkv.weight"),
                    attn_gate: format!("{prefix}attn_gate.weight"),
                    ssm_beta: format!("{prefix}ssm_beta.weight"),
                    ssm_alpha: format!("{prefix}ssm_alpha.weight"),
                    ssm_dt_bias: format!("{prefix}ssm_dt.bias"),
                    ssm_a: format!("{prefix}ssm_a"),
                    ssm_conv1d: format!("{prefix}ssm_conv1d.weight"),
                    ssm_norm: format!("{prefix}ssm_norm.weight"),
                    ssm_out: format!("{prefix}ssm_out.weight"),
                })
            }
            QwenLayerKind::FullAttention => {
                AttentionLayerTensorNames::FullAttention(FullAttentionLayerTensorNames {
                    q: format!("{prefix}attn_q.weight"),
                    q_norm: format!("{prefix}attn_q_norm.weight"),
                    k: format!("{prefix}attn_k.weight"),
                    k_norm: format!("{prefix}attn_k_norm.weight"),
                    v: format!("{prefix}attn_v.weight"),
                    output: format!("{prefix}attn_output.weight"),
                })
            }
        };
        Self { common, attention }
    }
}

/// Batch-1 decode-step runner for the staged Qwen3.8-27B text path.
///
/// The runner owns scratch buffers sized for the pinned geometry and
/// sequences one token's model-state transition: embed → layer blocks (GDN or
/// full attention by [`QwenLayerKind`]) and optionally the greedy output head.
/// The caller owns the physical state, token loop, and positions.
///
/// State layer mapping matches the distinct state families: full-attention
/// layers share one KV family indexed by their order among full-attention
/// layers, recurrent layers likewise index the recurrent family.
pub struct CudaQwen35Decode {
    stream: Arc<CudaStream>,
    ops: Arc<CudaQwen35Ops>,
    embedding: Arc<CudaQ4KEmbedding>,
    weights: Arc<CudaQwen35Weights>,
    layer_kinds: Vec<QwenLayerKind>,
    tensor_names: Arc<[LayerTensorNames]>,
    kv_slot: Vec<u32>,
    recurrent_slot: Vec<u32>,
    epsilon: f32,
    hidden: CudaSlice<f32>,
    normed: CudaSlice<f32>,
    attn_incr: CudaSlice<f32>,
    ffn_incr: CudaSlice<f32>,
    qkv_mixed: CudaSlice<f32>,
    z_gate: CudaSlice<f32>,
    beta_raw: CudaSlice<f32>,
    alpha_raw: CudaSlice<f32>,
    decay: CudaSlice<f32>,
    beta: CudaSlice<f32>,
    conv_out: CudaSlice<f32>,
    gdn_q: CudaSlice<f32>,
    gdn_k: CudaSlice<f32>,
    state_out: CudaSlice<f32>,
    gated: CudaSlice<f32>,
    q_raw: CudaSlice<f32>,
    q_packed: CudaSlice<f32>,
    k_raw: CudaSlice<f32>,
    k_normed: CudaSlice<f32>,
    v_raw: CudaSlice<f32>,
    attn_out: CudaSlice<f32>,
    ffn_gate_buf: CudaSlice<f32>,
    ffn_up_buf: CudaSlice<f32>,
    ffn_act: CudaSlice<f32>,
    logits: CudaSlice<f32>,
    selected_token: CudaSlice<u32>,
    /// Attention score scratch, `[q_heads][token capacity]`, allocated on
    /// first use once the KV capacity is known.
    scores: Option<CudaSlice<f32>>,
    scores_stride: usize,
    gemv_mode: GemvMode,
    /// See [`CudaQwen35BatchDecode`]: the chunk-parallel recurrent scan is
    /// opt-in because it changes the lane's summation order.
    gdn_chunk_scan: bool,
    /// Lazily built integer-dot state for [`GemvMode::IntegerDot`]; `None`
    /// until the first integer-dot step so float modes pay no staging cost.
    int_dot: Option<CudaIntDotProjector>,
}

/// Which `GEMV` kernel variant the executor launches for quantized
/// projections.
///
/// `Warp` is the default: the warp-cooperative kernels (one warp per output
/// row, coalesced weight/input reads) are hardware-qualified against the
/// scalar oracle by per-family parity tests and a full-model greedy replay.
/// `Scalar` remains available as the parity-tested correctness oracle.
/// `IntegerDot` is the explicit opt-in experimental path: supported families
/// run the lossy `Q8_1` integer-dot kernels (implemented by `CudaIntDotProjector`),
/// and every other family transparently falls back to the warp float path.
/// Integer-dot packing is lossy, so this mode is never token-identical to
/// the float modes; it exists for measured throughput comparison, not as a
/// qualified default.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum GemvMode {
    /// One-thread-per-output-row scalar kernels (correctness oracle).
    Scalar,
    /// Warp-cooperative row kernels (default qualified path).
    #[default]
    Warp,
    /// Experimental lossy integer-dot kernels with float fallback.
    IntegerDot,
}

struct ValidatedModelPlan {
    tensor_names: Arc<[LayerTensorNames]>,
    kv_slot: Vec<u32>,
    recurrent_slot: Vec<u32>,
    vocab: usize,
}

fn validate_model_plan(
    context: &Arc<CudaContext>,
    weights: &CudaQwen35Weights,
    layer_kinds: &[QwenLayerKind],
    epsilon: f32,
) -> Result<ValidatedModelPlan, CudaDecodeError> {
    if layer_kinds.is_empty() || layer_kinds.len() > u16::MAX as usize {
        return Err(CudaDecodeError::InvalidPlan(
            "the layer plan must contain 1..=65535 layers".to_owned(),
        ));
    }
    if !epsilon.is_finite() || epsilon <= 0.0 {
        return Err(CudaDecodeError::InvalidPlan(
            "epsilon must be positive and finite".to_owned(),
        ));
    }
    for (layer, kind) in layer_kinds.iter().enumerate() {
        let prefix = format!("blk.{layer}.");
        let tensors = match kind {
            QwenLayerKind::Recurrent => RECURRENT_LAYER_TENSORS,
            QwenLayerKind::FullAttention => FULL_ATTENTION_LAYER_TENSORS,
        };
        for tensor in tensors {
            validate_staged(context, weights, &format!("{prefix}{tensor}"))?;
        }
    }
    validate_staged(context, weights, "token_embd.weight")?;
    validate_staged(context, weights, "output.weight")?;
    validate_staged(context, weights, "output_norm.weight")?;

    let output_weight = weights
        .quantized_tensor("output.weight")
        .ok_or_else(|| CudaDecodeError::MissingTensor("output.weight".to_owned()))?;
    let vocab = validate_output_dimensions(output_weight.spec().dimensions())?;
    let embedding = weights
        .quantized_tensor("token_embd.weight")
        .expect("validated presence");
    validate_dimensions(
        "token_embd.weight",
        embedding.spec().dimensions(),
        &[N_EMBD, vocab],
    )?;
    if embedding.value_type() != 12 {
        return Err(CudaDecodeError::InvalidPlan(
            "token embedding requires Q4_K encoding".to_owned(),
        ));
    }

    let tensor_names: Arc<[LayerTensorNames]> = layer_kinds
        .iter()
        .copied()
        .enumerate()
        .map(|(layer, kind)| LayerTensorNames::new(layer, kind))
        .collect::<Vec<_>>()
        .into();
    let mut kv_slot = Vec::with_capacity(layer_kinds.len());
    let mut recurrent_slot = Vec::with_capacity(layer_kinds.len());
    let mut kv_count = 0_u32;
    let mut recurrent_count = 0_u32;
    // Both slot tables are indexed by absolute layer index; a layer of
    // one family records the next unused slot of its own family only.
    for kind in layer_kinds {
        match kind {
            QwenLayerKind::Recurrent => {
                recurrent_slot.push(recurrent_count);
                recurrent_count += 1;
                kv_slot.push(kv_count);
            }
            QwenLayerKind::FullAttention => {
                kv_slot.push(kv_count);
                kv_count += 1;
                recurrent_slot.push(recurrent_count);
            }
        }
    }

    Ok(ValidatedModelPlan {
        tensor_names,
        kv_slot,
        recurrent_slot,
        vocab,
    })
}

impl CudaQwen35Decode {
    /// Build the executor over staged weights and a layer plan.
    ///
    /// # Errors
    ///
    /// Returns [`CudaDecodeError`] when the plan is empty, epsilon is not
    /// positive and finite, a required tensor is missing from the staged
    /// set on its expected route, or kernel compilation/allocation fails.
    #[allow(
        clippy::too_many_lines,
        reason = "one validation pass plus slot construction; splitting it hides the plan contract"
    )]
    pub fn new(
        context: &Arc<CudaContext>,
        stream: Arc<CudaStream>,
        weights: Arc<CudaQwen35Weights>,
        layer_kinds: Vec<QwenLayerKind>,
        epsilon: f32,
    ) -> Result<Self, CudaDecodeError> {
        let ValidatedModelPlan {
            tensor_names,
            kv_slot,
            recurrent_slot,
            vocab,
        } = validate_model_plan(context, &weights, &layer_kinds, epsilon)?;

        let ops = Arc::new(CudaQwen35Ops::from_context(context, stream.clone())?);
        let embedding = Arc::new(CudaQ4KEmbedding::from_context(context, stream.clone())?);
        let scratch = alloc_scratch(&stream, vocab)?;
        let selected_token = stream
            .alloc_zeros::<u32>(1)
            .map_err(|error| CudaDecodeError::Driver(error.to_string()))?;

        Ok(Self {
            stream,
            ops,
            embedding,
            weights,
            layer_kinds,
            tensor_names,
            kv_slot,
            recurrent_slot,
            epsilon,
            scores: None,
            scores_stride: 0,
            gemv_mode: GemvMode::default(),
            gdn_chunk_scan: false,
            int_dot: None,
            hidden: scratch.hidden,
            normed: scratch.normed,
            attn_incr: scratch.attn_incr,
            ffn_incr: scratch.ffn_incr,
            qkv_mixed: scratch.qkv_mixed,
            z_gate: scratch.z_gate,
            beta_raw: scratch.beta_raw,
            alpha_raw: scratch.alpha_raw,
            decay: scratch.decay,
            beta: scratch.beta,
            conv_out: scratch.conv_out,
            gdn_q: scratch.gdn_q,
            gdn_k: scratch.gdn_k,
            state_out: scratch.state_out,
            gated: scratch.gated,
            q_raw: scratch.q_raw,
            q_packed: scratch.q_packed,
            k_raw: scratch.k_raw,
            k_normed: scratch.k_normed,
            v_raw: scratch.v_raw,
            attn_out: scratch.attn_out,
            ffn_gate_buf: scratch.ffn_gate_buf,
            ffn_up_buf: scratch.ffn_up_buf,
            ffn_act: scratch.ffn_act,
            logits: scratch.logits,
            selected_token,
        })
    }

    /// Advance model state for one known prompt token without producing logits.
    ///
    /// Intermediate prefill tokens do not need an output projection or sampled
    /// token: the next input is already supplied by the prompt. This path
    /// therefore skips output `RMSNorm`, vocabulary projection, argmax, and the
    /// device-to-host token copy. Launches remain ordered on the decoder stream,
    /// so a following prefill or decode step observes the updated model state.
    ///
    /// # Errors
    ///
    /// Returns [`CudaDecodeError`] when state/geometry is invalid or execution
    /// fails.
    pub fn prefill_step(
        &mut self,
        state: &mut CudaHybridState,
        token: u32,
        position: u32,
    ) -> Result<(), CudaDecodeError> {
        self.run_step(state, token, position)
    }

    /// Run one full forward pass for `token` at absolute sequence `position`
    /// and return the greedy token choice.
    ///
    /// The output-token readback is an intentional blocking host boundary on
    /// the current correctness path.
    ///
    /// # Errors
    ///
    /// Returns [`CudaDecodeError`] when state/geometry is invalid or execution
    /// or output selection fails.
    pub fn decode_step(
        &mut self,
        state: &mut CudaHybridState,
        token: u32,
        position: u32,
    ) -> Result<u32, CudaDecodeError> {
        self.run_step(state, token, position)?;
        self.select_greedy_token()
    }

    /// Run one full forward pass for `token` at absolute sequence
    /// `position` and stream-order the greedy selection into one `u32` of
    /// pinned host memory.
    ///
    /// Unlike [`Self::decode_step`], the host is not blocked on the result:
    /// the device-to-host copy is enqueued on the decoder stream and the
    /// caller reads `destination` only after a recorded completion event
    /// covers it. The shared device argmax slot is reused by later rows, so
    /// each row needs its own pinned destination to preserve its result
    /// until completion.
    ///
    /// # Errors
    ///
    /// Returns [`CudaDecodeError`] when state/geometry is invalid or execution
    /// or the stream-ordered copy fails.
    pub fn decode_step_into_pinned(
        &mut self,
        state: &mut CudaHybridState,
        token: u32,
        position: u32,
        destination: &mut PinnedHostSlice<u32>,
    ) -> Result<(), CudaDecodeError> {
        self.run_step(state, token, position)?;
        self.select_greedy_token_into_pinned(destination)
    }

    fn run_step(
        &mut self,
        state: &mut CudaHybridState,
        token: u32,
        position: u32,
    ) -> Result<(), CudaDecodeError> {
        // Lazily staging the quantizer and integer-dot kernels here (rather
        // than in the constructor) keeps float-mode startup costs unchanged.
        // This borrows nothing else, so later projections can split borrows
        // across `int_dot`, weights, and scratch buffers.
        if self.gemv_mode == GemvMode::IntegerDot && self.int_dot.is_none() {
            self.int_dot = Some(CudaIntDotProjector::new(self.stream.clone())?);
        }
        validate_state(self.stream.context(), &self.layer_kinds, state)?;
        validate_token(token, self.logits.len())?;
        let capacity = state
            .kv()
            .map_or(u32::MAX, |kv| kv.spec().capacity_tokens());
        if position >= capacity {
            return Err(CudaDecodeError::PositionOverflow { position, capacity });
        }
        if state.kv().is_some() && self.scores_stride < capacity as usize {
            let stride = capacity as usize;
            self.scores = Some(
                self.stream
                    .alloc_zeros::<f32>(ATTN_Q_HEADS * stride)
                    .map_err(|error| CudaDecodeError::Driver(error.to_string()))?,
            );
            self.scores_stride = stride;
        }

        let embedding_weight = self
            .weights
            .quantized_tensor("token_embd.weight")
            .ok_or_else(|| CudaDecodeError::MissingTensor("token_embd.weight".to_owned()))?;
        self.embedding
            .execute(embedding_weight, token, &mut self.hidden)?;

        let tensor_names = Arc::clone(&self.tensor_names);
        for (layer, names) in tensor_names.iter().enumerate() {
            self.ops.rms_norm(
                &self.hidden,
                f32_slice(&self.weights, &names.common.attn_norm)?,
                &mut self.normed,
                self.epsilon,
            )?;
            match &names.attention {
                AttentionLayerTensorNames::Recurrent(attention) => {
                    self.recurrent_layer(state, layer, attention)?;
                }
                AttentionLayerTensorNames::FullAttention(attention) => {
                    self.full_attention_layer(state, layer, attention, position)?;
                }
            }
            self.ops.rms_norm(
                &self.hidden,
                f32_slice(&self.weights, &names.common.post_attention_norm)?,
                &mut self.normed,
                self.epsilon,
            )?;
            gemv(
                &self.weights,
                &names.common.ffn_gate,
                &self.normed,
                &mut self.ffn_gate_buf,
                self.gemv_mode,
                self.int_dot.as_mut(),
            )?;
            gemv(
                &self.weights,
                &names.common.ffn_up,
                &self.normed,
                &mut self.ffn_up_buf,
                self.gemv_mode,
                self.int_dot.as_mut(),
            )?;
            self.ops
                .silu_mul(&self.ffn_gate_buf, &self.ffn_up_buf, &mut self.ffn_act)?;
            gemv(
                &self.weights,
                &names.common.ffn_down,
                &self.ffn_act,
                &mut self.ffn_incr,
                self.gemv_mode,
                self.int_dot.as_mut(),
            )?;
            self.ops.residual_add(&mut self.hidden, &self.ffn_incr)?;
        }

        Ok(())
    }

    fn select_greedy_token(&mut self) -> Result<u32, CudaDecodeError> {
        self.run_output_head()?;
        // The host needs the selected token before it can schedule the next
        // autoregressive step, so this remains an intentional blocking
        // completion boundary. Copy into stack storage rather than allocating
        // a new Vec for every token.
        let mut selected = [0_u32; 1];
        self.stream
            .memcpy_dtoh(&self.selected_token, &mut selected)
            .map_err(|error| CudaDecodeError::Driver(error.to_string()))?;
        Ok(selected[0])
    }

    /// Run the output head and stream-order an async greedy selection copy
    /// into one `u32` of pinned host memory.
    ///
    /// Unlike [`Self::decode_step`], the host is not blocked on the selected
    /// token: the copy is enqueued on the decoder stream, and the caller reads
    /// `destination` only after a recorded completion event covers it. The
    /// shared device argmax slot is reused by later rows; the pinned
    /// destination preserves each row's result until completion.
    ///
    /// # Errors
    ///
    /// Returns [`CudaDecodeError`] when the output head or the stream-ordered
    /// copy into pinned memory fails.
    fn select_greedy_token_into_pinned(
        &mut self,
        destination: &mut PinnedHostSlice<u32>,
    ) -> Result<(), CudaDecodeError> {
        self.run_output_head()?;
        self.stream
            .memcpy_dtoh(&self.selected_token, destination)
            .map_err(|error| CudaDecodeError::Driver(error.to_string()))?;
        Ok(())
    }

    /// Output `RMSNorm`, vocabulary projection, and device-side argmax over the
    /// current residual stream, writing the winning token into the shared
    /// device result slot.
    ///
    /// # Errors
    ///
    /// Returns [`CudaDecodeError`] when a kernel launch fails.
    fn run_output_head(&mut self) -> Result<(), CudaDecodeError> {
        self.ops.rms_norm(
            &self.hidden,
            f32_slice(&self.weights, "output_norm.weight")?,
            &mut self.normed,
            self.epsilon,
        )?;
        gemv(
            &self.weights,
            "output.weight",
            &self.normed,
            &mut self.logits,
            self.gemv_mode,
            self.int_dot.as_mut(),
        )?;
        self.ops
            .argmax_into(&self.logits, &mut self.selected_token)?;
        Ok(())
    }

    /// Copy the current residual stream to the host. The copy is
    /// stream-ordered and synchronized; it exists for parity debugging
    /// against the host reference.
    ///
    /// # Errors
    ///
    /// Returns [`CudaDecodeError::Driver`] when the device copy fails.
    /// Select which `GEMV` kernel variant subsequent steps launch.
    ///
    /// `Warp` is the qualified default; `Scalar` is the correctness oracle.
    /// Mode changes take effect for the next launched step and never mutate
    /// in-flight launches.
    #[must_use]
    pub const fn gemv_mode(&self) -> GemvMode {
        self.gemv_mode
    }

    pub(crate) fn stream(&self) -> &Arc<CudaStream> {
        &self.stream
    }

    /// The staged weights this executor runs over.
    #[must_use]
    pub const fn weights(&self) -> &Arc<CudaQwen35Weights> {
        &self.weights
    }

    /// The layer plan this executor was built with.
    #[must_use]
    pub fn layer_kinds(&self) -> &[QwenLayerKind] {
        &self.layer_kinds
    }

    /// The `RMSNorm` epsilon this executor applies.
    #[must_use]
    pub const fn epsilon(&self) -> f32 {
        self.epsilon
    }

    /// Set the `GEMV` kernel variant used by subsequent steps.
    pub fn set_gemv_mode(&mut self, mode: GemvMode) {
        self.gemv_mode = mode;
    }

    /// Whether the prefill lane routes recurrent layers through the
    /// chunk-parallel scan.
    #[must_use]
    pub const fn gdn_chunk_scan(&self) -> bool {
        self.gdn_chunk_scan
    }

    /// Route (or stop routing) the prefill lane's recurrent layers through the
    /// chunk-parallel scan. Off by default; see the field comment on
    /// [`CudaQwen35BatchDecode`] for why selecting it is a qualification
    /// decision rather than a kernel detail.
    pub fn set_gdn_chunk_scan(&mut self, enabled: bool) {
        self.gdn_chunk_scan = enabled;
    }

    /// Copy the current residual stream to the host. The copy is
    /// stream-ordered and synchronized; it exists for parity debugging
    /// against the host reference.
    ///
    /// # Errors
    ///
    /// Returns [`CudaDecodeError::Driver`] when the device copy fails.
    pub fn copy_hidden(&self) -> Result<Vec<f32>, CudaDecodeError> {
        self.stream
            .clone_dtoh(&self.hidden)
            .map_err(|error| CudaDecodeError::Driver(error.to_string()))
    }

    /// Copy the vocabulary logits of the most recent output head to the host.
    ///
    /// The copy is stream-ordered and synchronized. It exists so parity work can
    /// compare greedy margins with a reference engine's log-probabilities, which
    /// an argmax alone cannot distinguish from a different distribution that
    /// happens to agree on the winner.
    ///
    /// # Errors
    ///
    /// Returns [`CudaDecodeError::Driver`] when the device copy fails.
    pub fn copy_logits(&self) -> Result<Vec<f32>, CudaDecodeError> {
        self.stream
            .clone_dtoh(&self.logits)
            .map_err(|error| CudaDecodeError::Driver(error.to_string()))
    }

    /// Sample the final prompt token from a prefill chunk's last row.
    ///
    /// The chunk already advanced every persistent component for that token, so
    /// this only moves the row's residual stream into the batch-1 executor's
    /// storage and runs the ordinary output head. It never consumes the token a
    /// second time. Chunk rows are bit-identical to the batch-1 warp rows, so the
    /// selected token equals the serial final step's result when the lane
    /// reports [`CudaQwen35BatchDecode::can_sample_final_chunk`].
    ///
    /// # Errors
    ///
    /// Returns [`CudaDecodeError`] when the row/geometry is invalid or a copy or
    /// launch fails.
    pub fn sample_prefill_chunk_row(
        &mut self,
        lane: &CudaQwen35BatchDecode,
        member: usize,
    ) -> Result<u32, CudaDecodeError> {
        lane.copy_hidden_row_into(member, &mut self.hidden)?;
        self.select_greedy_token()
    }

    /// Sample a prefill chunk's final row into pinned memory, stream-ordered
    /// with the chunk's kernels. See [`Self::sample_prefill_chunk_row`].
    ///
    /// # Errors
    ///
    /// Returns [`CudaDecodeError`] under the same conditions, plus a failed
    /// stream-ordered copy.
    pub fn sample_prefill_chunk_row_into_pinned(
        &mut self,
        lane: &CudaQwen35BatchDecode,
        member: usize,
        destination: &mut PinnedHostSlice<u32>,
    ) -> Result<(), CudaDecodeError> {
        lane.copy_hidden_row_into(member, &mut self.hidden)?;
        self.select_greedy_token_into_pinned(destination)
    }

    /// Record a completion event covering everything queued on the decoder
    /// stream so far.
    ///
    /// The event is a single one-stream ordering point: all kernels and
    /// stream-ordered copies of the submission, including pinned output
    /// copies, precede it. Polling the event's completion therefore covers
    /// every resource the submission still owns.
    ///
    /// # Errors
    ///
    /// Returns [`CudaDecodeError::Driver`] when event creation or recording
    /// fails.
    pub fn record_completion_event(&self) -> Result<CudaEvent, CudaDecodeError> {
        self.stream
            .record_event(None)
            .map_err(|error| CudaDecodeError::Driver(error.to_string()))
    }

    #[allow(
        clippy::too_many_lines,
        reason = "one block sequence per llama.cpp-verified host step"
    )]
    fn recurrent_layer(
        &mut self,
        state: &mut CudaHybridState,
        layer: usize,
        names: &RecurrentLayerTensorNames,
    ) -> Result<(), CudaDecodeError> {
        let slot = self.recurrent_slot[layer];
        let recurrent = state.recurrent_mut().ok_or(missing_recurrent())?;
        let (matrix_buffer, conv_buffer) = recurrent.layer_mut(slot).ok_or_else(|| {
            CudaDecodeError::InvalidPlan(format!("recurrent state lacks slot {slot}"))
        })?;
        let matrix = matrix_buffer.as_f32_mut().ok_or_else(|| {
            CudaDecodeError::InvalidPlan("recurrent matrix must be F32".to_owned())
        })?;
        let history = conv_buffer.as_f32_mut().ok_or_else(|| {
            CudaDecodeError::InvalidPlan("recurrent convolution history must be F32".to_owned())
        })?;

        gemv(
            &self.weights,
            &names.attn_qkv,
            &self.normed,
            &mut self.qkv_mixed,
            self.gemv_mode,
            self.int_dot.as_mut(),
        )?;
        gemv(
            &self.weights,
            &names.attn_gate,
            &self.normed,
            &mut self.z_gate,
            self.gemv_mode,
            self.int_dot.as_mut(),
        )?;
        gemv(
            &self.weights,
            &names.ssm_beta,
            &self.normed,
            &mut self.beta_raw,
            self.gemv_mode,
            self.int_dot.as_mut(),
        )?;
        gemv(
            &self.weights,
            &names.ssm_alpha,
            &self.normed,
            &mut self.alpha_raw,
            self.gemv_mode,
            self.int_dot.as_mut(),
        )?;
        let dt_bias = f32_slice(&self.weights, &names.ssm_dt_bias)?;
        let ssm_a = f32_slice(&self.weights, &names.ssm_a)?;
        let conv_weight = f32_slice(&self.weights, &names.ssm_conv1d)?;
        let ssm_norm = f32_slice(&self.weights, &names.ssm_norm)?;

        self.ops.gdn_scalar_gate(
            &self.alpha_raw,
            &self.beta_raw,
            dt_bias,
            ssm_a,
            &mut self.decay,
            &mut self.beta,
        )?;
        self.ops
            .gdn_conv_silu(&self.qkv_mixed, conv_weight, history, &mut self.conv_out)?;

        copy_range(
            &self.stream,
            &self.conv_out,
            0..GDN_K_OFFSET,
            &mut self.gdn_q,
        )?;
        copy_range(
            &self.stream,
            &self.conv_out,
            GDN_K_OFFSET..GDN_V_OFFSET,
            &mut self.gdn_k,
        )?;
        self.ops
            .l2_norm_heads(&mut self.gdn_q, GDN_K_HEADS, GDN_HEAD_DIM, self.epsilon)?;
        self.ops
            .l2_norm_heads(&mut self.gdn_k, GDN_K_HEADS, GDN_HEAD_DIM, self.epsilon)?;

        self.ops.gdn_state_update(
            matrix,
            &self.gdn_q,
            &self.gdn_k,
            &self.conv_out,
            &self.decay,
            &self.beta,
            &mut self.state_out,
            GDN_V_HEADS,
            GDN_K_HEADS,
            GDN_HEAD_DIM,
            GDN_V_OFFSET,
        )?;
        self.ops.gdn_gated_norm(
            &self.state_out,
            &self.z_gate,
            ssm_norm,
            &mut self.gated,
            GDN_V_HEADS,
            GDN_HEAD_DIM,
            self.epsilon,
        )?;
        gemv(
            &self.weights,
            &names.ssm_out,
            &self.gated,
            &mut self.attn_incr,
            self.gemv_mode,
            self.int_dot.as_mut(),
        )?;
        self.ops.residual_add(&mut self.hidden, &self.attn_incr)?;
        Ok(())
    }

    #[allow(
        clippy::too_many_lines,
        reason = "one block sequence per llama.cpp-verified host step"
    )]
    fn full_attention_layer(
        &mut self,
        state: &mut CudaHybridState,
        layer: usize,
        names: &FullAttentionLayerTensorNames,
        position: u32,
    ) -> Result<(), CudaDecodeError> {
        let slot = self.kv_slot[layer];
        gemv(
            &self.weights,
            &names.q,
            &self.normed,
            &mut self.q_raw,
            self.gemv_mode,
            self.int_dot.as_mut(),
        )?;
        let q_norm = f32_slice(&self.weights, &names.q_norm)?;
        self.ops.q_gate_norm(
            &self.q_raw,
            q_norm,
            &mut self.q_packed,
            ATTN_Q_HEADS,
            ATTN_HEAD_DIM,
            self.epsilon,
        )?;
        gemv(
            &self.weights,
            &names.k,
            &self.normed,
            &mut self.k_raw,
            self.gemv_mode,
            self.int_dot.as_mut(),
        )?;
        let k_norm = f32_slice(&self.weights, &names.k_norm)?;
        self.ops.strided_rms_norm(
            &self.k_raw,
            k_norm,
            &mut self.k_normed,
            ATTN_KV_HEADS,
            ATTN_HEAD_DIM,
            self.epsilon,
        )?;
        gemv(
            &self.weights,
            &names.v,
            &self.normed,
            &mut self.v_raw,
            self.gemv_mode,
            self.int_dot.as_mut(),
        )?;
        self.ops.rope_neox(
            &mut self.q_packed,
            u64::from(position),
            ATTN_Q_HEADS,
            ATTN_HEAD_DIM,
            ATTN_ROT_DIMS,
            ATTN_ROPE_BASE,
        )?;
        self.ops.rope_neox(
            &mut self.k_normed,
            u64::from(position),
            ATTN_KV_HEADS,
            ATTN_HEAD_DIM,
            ATTN_ROT_DIMS,
            ATTN_ROPE_BASE,
        )?;

        let kv = state.kv_mut().ok_or(missing_kv())?;
        let page_tokens = usize::try_from(kv.spec().page_tokens())
            .map_err(|_| CudaDecodeError::InvalidPlan("KV page size overflows usize".to_owned()))?;
        let physical = kv.physical_token(position).ok_or_else(|| {
            CudaDecodeError::InvalidPlan("KV page table lacks the token's page".to_owned())
        })?;
        let (table, keys_buffer, values_buffer) = kv
            .layer_paged_mut(slot)
            .ok_or_else(|| CudaDecodeError::InvalidPlan(format!("KV state lacks slot {slot}")))?;
        {
            let keys = keys_buffer
                .as_f16_mut()
                .ok_or_else(|| CudaDecodeError::InvalidPlan("KV cache must be F16".to_owned()))?;
            let values = values_buffer
                .as_f16_mut()
                .ok_or_else(|| CudaDecodeError::InvalidPlan("KV cache must be F16".to_owned()))?;
            self.ops.kv_append_f16(
                &self.k_normed,
                &self.v_raw,
                keys,
                values,
                physical,
                ATTN_KV_HEADS,
                ATTN_HEAD_DIM,
            )?;
        }
        let keys = keys_buffer
            .as_f16()
            .ok_or_else(|| CudaDecodeError::InvalidPlan("KV cache must be F16".to_owned()))?;
        let values = values_buffer
            .as_f16()
            .ok_or_else(|| CudaDecodeError::InvalidPlan("KV cache must be F16".to_owned()))?;
        let tokens = position as usize + 1;
        let scores = self
            .scores
            .as_mut()
            .ok_or_else(|| CudaDecodeError::InvalidPlan("score scratch is unset".to_owned()))?;
        self.ops.attn_score_gqa_paged(
            &self.q_packed,
            keys,
            values,
            table,
            page_tokens,
            &self.q_raw,
            scores,
            &mut self.attn_out,
            tokens,
            1,
            self.scores_stride,
            ATTN_Q_HEADS,
            ATTN_KV_HEADS,
            ATTN_HEAD_DIM,
        )?;
        gemv(
            &self.weights,
            &names.output,
            &self.attn_out,
            &mut self.attn_incr,
            self.gemv_mode,
            self.int_dot.as_mut(),
        )?;
        self.ops.residual_add(&mut self.hidden, &self.attn_incr)?;
        Ok(())
    }
}

fn validate_state(
    context: &Arc<CudaContext>,
    layer_kinds: &[QwenLayerKind],
    state: &CudaHybridState,
) -> Result<(), CudaDecodeError> {
    let full_count = layer_kinds
        .iter()
        .filter(|kind| **kind == QwenLayerKind::FullAttention)
        .count();
    let recurrent_count = layer_kinds.len() - full_count;
    if full_count > 0 {
        let kv = state.kv().ok_or(missing_kv())?;
        let spec = kv.spec();
        if usize::from(spec.layer_count()) != full_count
            || usize::from(spec.kv_heads()) != ATTN_KV_HEADS
            || usize::from(spec.head_dim()) != ATTN_HEAD_DIM
            || spec.dtype() != DataType::F16
        {
            return Err(CudaDecodeError::InvalidPlan(format!(
                "KV state must hold {full_count} layers with {ATTN_KV_HEADS} heads, head dim {ATTN_HEAD_DIM}, F16"
            )));
        }
    }
    if recurrent_count > 0 {
        let recurrent = state.recurrent().ok_or(missing_recurrent())?;
        let spec = recurrent.spec();
        let matrix = spec.matrix();
        let convolution = spec.convolution();
        // The state matrix is one [k_dim][v_dim] F32 block per v head
        // (`gdn_state_update` indexes [v_head][k][v]); the convolution
        // buffer holds d_conv - 1 history elements per channel
        // (`gdn_conv_silu` validates channels * 3).
        if usize::from(spec.layer_count()) != recurrent_count
            || usize::from(matrix.matrix_count()) != GDN_V_HEADS
            || usize::from(matrix.rows()) != GDN_HEAD_DIM
            || usize::from(matrix.columns()) != GDN_HEAD_DIM
            || u64::from(convolution.channels()) != GDN_QKV_DIM as u64
            || usize::from(convolution.history_tokens()) != GDN_D_CONV - 1
            || spec.matrix_dtype() != DataType::F32
            || spec.convolution_dtype() != DataType::F32
        {
            return Err(CudaDecodeError::InvalidPlan(format!(
                "recurrent state must hold {recurrent_count} layers with per-v-head [128x128] F32 matrices and {GDN_QKV_DIM}x3 F32 convolution history"
            )));
        }
    }
    for layer in 0..u32::try_from(full_count).expect("validated layer count") {
        let kv = state.kv().ok_or(missing_kv())?;
        let elements = usize::try_from(kv.spec().capacity_tokens())
            .ok()
            .and_then(|capacity| capacity.checked_mul(ATTN_KV_HEADS * ATTN_HEAD_DIM))
            .ok_or_else(|| {
                CudaDecodeError::InvalidPlan("KV allocation shape overflows usize".to_owned())
            })?;
        for buffer in [kv.layer_keys(layer), kv.layer_values(layer)] {
            validate_state_buffer(context, buffer, DataType::F16, elements)?;
        }
    }
    for layer in 0..u32::try_from(recurrent_count).expect("validated layer count") {
        let recurrent = state.recurrent().ok_or(missing_recurrent())?;
        validate_state_buffer(
            context,
            recurrent.layer_matrix(layer),
            DataType::F32,
            GDN_V_HEADS * GDN_HEAD_DIM * GDN_HEAD_DIM,
        )?;
        validate_state_buffer(
            context,
            recurrent.layer_convolution(layer),
            DataType::F32,
            GDN_QKV_DIM * (GDN_D_CONV - 1),
        )?;
    }
    Ok(())
}

fn validate_state_buffer(
    context: &Arc<CudaContext>,
    buffer: Option<&crate::state::CudaStateBuffer>,
    dtype: DataType,
    elements: usize,
) -> Result<(), CudaDecodeError> {
    let buffer = buffer
        .ok_or_else(|| CudaDecodeError::InvalidPlan("state lacks a layer buffer".to_owned()))?;
    if buffer.dtype() != dtype || buffer.len() != elements {
        return Err(CudaDecodeError::InvalidPlan(format!(
            "state allocation must contain {elements} {dtype:?} elements, got {} {:?}",
            buffer.len(),
            buffer.dtype()
        )));
    }
    let actual = match buffer {
        crate::state::CudaStateBuffer::F16(buffer) => buffer.context(),
        crate::state::CudaStateBuffer::F32(buffer) => buffer.context(),
    };
    if context.as_ref() != actual.as_ref() {
        return Err(CudaDecodeError::InvalidPlan(
            "state belongs to another CUDA context".to_owned(),
        ));
    }
    Ok(())
}

/// The state matrix and history access for one recurrent layer slot.
fn missing_recurrent() -> CudaDecodeError {
    CudaDecodeError::State(CudaStateError::MissingFamily {
        family: "recurrent state",
    })
}

/// The KV cache access for one full-attention layer slot.
fn missing_kv() -> CudaDecodeError {
    CudaDecodeError::State(CudaStateError::MissingFamily {
        family: "full-attention KV",
    })
}

/// One persistent F32 scratch buffer set for the pinned geometry.
struct DecodeScratch {
    hidden: CudaSlice<f32>,
    normed: CudaSlice<f32>,
    attn_incr: CudaSlice<f32>,
    ffn_incr: CudaSlice<f32>,
    qkv_mixed: CudaSlice<f32>,
    z_gate: CudaSlice<f32>,
    beta_raw: CudaSlice<f32>,
    alpha_raw: CudaSlice<f32>,
    decay: CudaSlice<f32>,
    beta: CudaSlice<f32>,
    conv_out: CudaSlice<f32>,
    gdn_q: CudaSlice<f32>,
    gdn_k: CudaSlice<f32>,
    state_out: CudaSlice<f32>,
    gated: CudaSlice<f32>,
    q_raw: CudaSlice<f32>,
    q_packed: CudaSlice<f32>,
    k_raw: CudaSlice<f32>,
    k_normed: CudaSlice<f32>,
    v_raw: CudaSlice<f32>,
    attn_out: CudaSlice<f32>,
    ffn_gate_buf: CudaSlice<f32>,
    ffn_up_buf: CudaSlice<f32>,
    ffn_act: CudaSlice<f32>,
    logits: CudaSlice<f32>,
}

/// Allocate one F32 scratch buffer.
fn alloc(stream: &Arc<CudaStream>, length: usize) -> Result<CudaSlice<f32>, CudaDecodeError> {
    stream
        .alloc_zeros::<f32>(length)
        .map_err(|error| CudaDecodeError::Driver(error.to_string()))
}

/// Allocate every decode-step scratch buffer for the pinned geometry.
fn alloc_scratch(stream: &Arc<CudaStream>, vocab: usize) -> Result<DecodeScratch, CudaDecodeError> {
    Ok(DecodeScratch {
        hidden: alloc(stream, N_EMBD)?,
        normed: alloc(stream, N_EMBD)?,
        attn_incr: alloc(stream, N_EMBD)?,
        ffn_incr: alloc(stream, N_EMBD)?,
        qkv_mixed: alloc(stream, GDN_QKV_DIM)?,
        z_gate: alloc(stream, GDN_INNER)?,
        beta_raw: alloc(stream, GDN_V_HEADS)?,
        alpha_raw: alloc(stream, GDN_V_HEADS)?,
        decay: alloc(stream, GDN_V_HEADS)?,
        beta: alloc(stream, GDN_V_HEADS)?,
        conv_out: alloc(stream, GDN_QKV_DIM)?,
        gdn_q: alloc(stream, GDN_K_HEADS * GDN_HEAD_DIM)?,
        gdn_k: alloc(stream, GDN_K_HEADS * GDN_HEAD_DIM)?,
        state_out: alloc(stream, GDN_INNER)?,
        gated: alloc(stream, GDN_INNER)?,
        q_raw: alloc(stream, ATTN_Q_HEADS * 2 * ATTN_HEAD_DIM)?,
        q_packed: alloc(stream, ATTN_Q_HEADS * ATTN_HEAD_DIM)?,
        k_raw: alloc(stream, ATTN_KV_HEADS * ATTN_HEAD_DIM)?,
        k_normed: alloc(stream, ATTN_KV_HEADS * ATTN_HEAD_DIM)?,
        v_raw: alloc(stream, ATTN_KV_HEADS * ATTN_HEAD_DIM)?,
        attn_out: alloc(stream, ATTN_Q_HEADS * ATTN_HEAD_DIM)?,
        ffn_gate_buf: alloc(stream, N_FF)?,
        ffn_up_buf: alloc(stream, N_FF)?,
        ffn_act: alloc(stream, N_FF)?,
        logits: alloc(stream, vocab)?,
    })
}

/// Whether a tensor name stages through the F32 route (small norms,
/// biases, conv weights) rather than the quantized route.
fn is_f32_staged(name: &str) -> bool {
    name.ends_with("norm.weight")
        || name.ends_with("ssm_dt.bias")
        || name.ends_with("ssm_a")
        || name.ends_with("ssm_conv1d.weight")
}

fn validate_staged(
    context: &Arc<CudaContext>,
    weights: &CudaQwen35Weights,
    name: &str,
) -> Result<(), CudaDecodeError> {
    let dimensions = if is_f32_staged(name) {
        let weight = weights
            .f32_tensor(name)
            .ok_or_else(|| CudaDecodeError::MissingTensor(name.to_owned()))?;
        if context.as_ref() != weight.data().context().as_ref() {
            return Err(CudaDecodeError::InvalidPlan(format!(
                "{name} belongs to another CUDA context"
            )));
        }
        weight.spec().dimensions()
    } else {
        let weight = weights
            .quantized_tensor(name)
            .ok_or_else(|| CudaDecodeError::MissingTensor(name.to_owned()))?;
        if context.as_ref() != weight.encoded_data().context().as_ref() {
            return Err(CudaDecodeError::InvalidPlan(format!(
                "{name} belongs to another CUDA context"
            )));
        }
        if weights.gemv_for(weight.value_type()).is_none() {
            return Err(CudaDecodeError::MissingKernel(weight.value_type()));
        }
        weight.spec().dimensions()
    };
    let leaf = name
        .strip_prefix("blk.")
        .and_then(|name| name.split_once('.').map(|(_, leaf)| leaf))
        .unwrap_or(name);
    let shape: &[usize] = match leaf {
        "attn_norm.weight" | "post_attention_norm.weight" | "output_norm.weight" => &[N_EMBD],
        "ffn_gate.weight" | "ffn_up.weight" => &[N_EMBD, N_FF],
        "ffn_down.weight" => &[N_FF, N_EMBD],
        "attn_gate.weight" => &[N_EMBD, GDN_INNER],
        "attn_qkv.weight" => &[N_EMBD, GDN_QKV_DIM],
        "ssm_alpha.weight" | "ssm_beta.weight" => &[N_EMBD, GDN_V_HEADS],
        "ssm_a" | "ssm_dt.bias" => &[GDN_V_HEADS],
        "ssm_conv1d.weight" => &[GDN_D_CONV, GDN_QKV_DIM],
        "ssm_norm.weight" => &[GDN_HEAD_DIM],
        "ssm_out.weight" => &[GDN_INNER, N_EMBD],
        "attn_q.weight" => &[N_EMBD, ATTN_Q_HEADS * 2 * ATTN_HEAD_DIM],
        "attn_k.weight" | "attn_v.weight" => &[N_EMBD, ATTN_KV_HEADS * ATTN_HEAD_DIM],
        "attn_q_norm.weight" | "attn_k_norm.weight" => &[ATTN_HEAD_DIM],
        "attn_output.weight" => &[ATTN_Q_HEADS * ATTN_HEAD_DIM, N_EMBD],
        "token_embd.weight" | "output.weight" => return Ok(()),
        _ => {
            return Err(CudaDecodeError::InvalidPlan(format!(
                "unknown model tensor {name}"
            )));
        }
    };
    validate_dimensions(name, dimensions, shape)
}

fn validate_output_dimensions(dimensions: &[u64]) -> Result<usize, CudaDecodeError> {
    if dimensions.len() != 2 {
        return Err(CudaDecodeError::InvalidPlan(
            "output.weight must be a rank-2 tensor".to_owned(),
        ));
    }
    let input_width = usize::try_from(dimensions[0]).map_err(|_| {
        CudaDecodeError::InvalidPlan("output input width does not fit the host".to_owned())
    })?;
    if input_width != N_EMBD {
        return Err(CudaDecodeError::InvalidPlan(format!(
            "output.weight input width is {input_width}, expected {N_EMBD}"
        )));
    }
    let vocab = usize::try_from(dimensions[1]).map_err(|_| {
        CudaDecodeError::InvalidPlan("output vocabulary does not fit the host".to_owned())
    })?;

    if vocab == 0 || vocab > i32::MAX as usize {
        return Err(CudaDecodeError::InvalidPlan(
            "vocabulary must fit a positive kernel dimension".to_owned(),
        ));
    }
    Ok(vocab)
}

fn validate_dimensions(
    name: &str,
    actual: &[u64],
    expected: &[usize],
) -> Result<(), CudaDecodeError> {
    if actual.len() != expected.len() || actual.iter().zip(expected).any(|(&a, &e)| a != e as u64) {
        return Err(CudaDecodeError::InvalidPlan(format!(
            "{name} dimensions are {actual:?}, expected {expected:?}"
        )));
    }
    Ok(())
}

fn f32_slice<'a>(
    weights: &'a CudaQwen35Weights,
    name: &str,
) -> Result<&'a CudaSlice<f32>, CudaDecodeError> {
    weights
        .f32_tensor(name)
        .map(CudaF32Weight::data)
        .ok_or_else(|| CudaDecodeError::MissingTensor(name.to_owned()))
}

/// Executor-side integer-dot projection state for [`GemvMode::IntegerDot`].
///
/// Owns the shared `Q8_1` activation quantizer, one integer-dot kernel per
/// supported family (`Q4_K`, `Q5_K`, `Q6_K`, `IQ4_XS`), and a growable
/// packed-activation scratch buffer reused across projections in stream
/// order. The executor creates this lazily on the first integer-dot step,
/// so the float modes pay no staging cost and never observe it.
struct CudaIntDotProjector {
    stream: Arc<CudaStream>,
    quantizer: CudaQ8_1Quantizer,
    q4k: CudaQ4KQ8_1Gemv,
    q5k: CudaQ5KQ8_1Gemv,
    q6k: CudaQ6KQ8_1Gemv,
    iq4xs: CudaIq4XsQ8_1Gemv,
    q8_0: CudaQ8_0Q8_1Gemv,
    packed: Option<CudaSlice<u32>>,
}

impl CudaIntDotProjector {
    fn new(stream: Arc<CudaStream>) -> Result<Self, CudaDecodeError> {
        Ok(Self {
            quantizer: CudaQ8_1Quantizer::new(stream.clone())?,
            q4k: CudaQ4KQ8_1Gemv::new(stream.clone())?,
            q5k: CudaQ5KQ8_1Gemv::new(stream.clone())?,
            q6k: CudaQ6KQ8_1Gemv::new(stream.clone())?,
            iq4xs: CudaIq4XsQ8_1Gemv::new(stream.clone())?,
            q8_0: CudaQ8_0Q8_1Gemv::new(stream.clone())?,
            stream,
            packed: None,
        })
    }

    /// Run one projection: integer-dot for supported families, float warp
    /// for the rest. Returns [`CudaDecodeError`] when packing, geometry, or
    /// either launch path fails.
    fn project(
        &mut self,
        weight: &CudaQuantizedWeight,
        kernel: &QwenGemvKernel,
        input: &CudaSlice<f32>,
        output: &mut CudaSlice<f32>,
    ) -> Result<(), CudaDecodeError> {
        let int_kernel = match weight.value_type() {
            8 => Some(4),
            12 => Some(0),
            13 => Some(1),
            14 => Some(2),
            23 => Some(3),
            _ => None,
        };
        let Some(selector) = int_kernel else {
            // Families without an integer-dot variant (Q3_K, IQ4_NL,
            // IQ3_S) stay on the qualified warp float path; correctness is
            // unchanged, only the covered families accelerate.
            return Ok(kernel.execute_warp(weight, input, output)?);
        };
        let needed = input.len().div_ceil(32).checked_mul(9).ok_or_else(|| {
            CudaDecodeError::Driver("int-dot packed length overflowed".to_owned())
        })?;
        // The kernels validate exact packed lengths and take whole slices
        // (not views), so the scratch is reallocated when the projection
        // width changes. Only a handful of distinct widths occur per step,
        // and dropping the old buffer is stream-safe: the driver defers the
        // free until queued work that reads it completes.
        let current = self.packed.as_ref().map_or(0, CudaSlice::len);
        if current != needed {
            self.packed = Some(
                self.stream
                    .alloc_zeros::<u32>(needed)
                    .map_err(|error| CudaDecodeError::Driver(error.to_string()))?,
            );
        }
        let packed = self
            .packed
            .as_mut()
            .ok_or_else(|| CudaDecodeError::Driver("int-dot packed scratch is unset".to_owned()))?;
        // Stream order guarantees the previous projection consumed the
        // scratch before this pack overwrites it.
        self.quantizer.execute(input, packed)?;
        match selector {
            0 => Ok(self.q4k.execute(weight, packed, output)?),
            1 => Ok(self.q5k.execute(weight, packed, output)?),
            2 => Ok(self.q6k.execute(weight, packed, output)?),
            3 => Ok(self.iq4xs.execute(weight, packed, output)?),
            _ => Ok(self.q8_0.execute(weight, packed, output)?),
        }
    }

    /// Batched variant of [`Self::project`] for `members` batch-major input
    /// and output rows. All members pack in one quantizer launch over the
    /// combined activation stream, then one weights-read-once integer-dot
    /// launch consumes it.
    #[allow(clippy::too_many_arguments)]
    fn project_batch(
        &mut self,
        weight: &CudaQuantizedWeight,
        kernel: &QwenGemvKernel,
        input: &CudaSlice<f32>,
        output: &mut CudaSlice<f32>,
        members: usize,
        per_row_input: usize,
    ) -> Result<(), CudaDecodeError> {
        let int_kernel = match weight.value_type() {
            8 => Some(4),
            12 => Some(0),
            13 => Some(1),
            14 => Some(2),
            23 => Some(3),
            _ => None,
        };
        let Some(selector) = int_kernel else {
            return Ok(kernel.execute_warp_batch(weight, input, output, members)?);
        };
        let per_member_words = per_row_input.div_ceil(32).checked_mul(9).ok_or_else(|| {
            CudaDecodeError::Driver("int-dot packed length overflowed".to_owned())
        })?;
        let needed = per_member_words.checked_mul(members).ok_or_else(|| {
            CudaDecodeError::Driver("int-dot batched length overflowed".to_owned())
        })?;
        // Exact-length scratch per (members, width) pair: the batch kernels
        // validate whole-slice lengths, and the stream-ordered drop is safe
        // (see `project`). Widths alternate a handful of times per step, so
        // the realloc churn mirrors the batch-1 projector.
        let current = self.packed.as_ref().map_or(0, CudaSlice::len);
        if current != needed {
            self.packed = Some(
                self.stream
                    .alloc_zeros::<u32>(needed)
                    .map_err(|error| CudaDecodeError::Driver(error.to_string()))?,
            );
        }
        let packed = self
            .packed
            .as_mut()
            .ok_or_else(|| CudaDecodeError::Driver("int-dot packed scratch is unset".to_owned()))?;
        self.quantizer.execute(input, packed)?;
        match selector {
            0 => Ok(self.q4k.execute_batch(weight, packed, output, members)?),
            1 => Ok(self.q5k.execute_batch(weight, packed, output, members)?),
            2 => Ok(self.q6k.execute_batch(weight, packed, output, members)?),
            3 => Ok(self.iq4xs.execute_batch(weight, packed, output, members)?),
            _ => Ok(self.q8_0.execute_batch(weight, packed, output, members)?),
        }
    }
}

fn gemv(
    weights: &CudaQwen35Weights,
    name: &str,
    input: &CudaSlice<f32>,
    output: &mut CudaSlice<f32>,
    mode: GemvMode,
    int_dot: Option<&mut CudaIntDotProjector>,
) -> Result<(), CudaDecodeError> {
    let weight = weights
        .quantized_tensor(name)
        .ok_or_else(|| CudaDecodeError::MissingTensor(name.to_owned()))?;
    let kernel = weights
        .gemv_for(weight.value_type())
        .ok_or(CudaDecodeError::MissingKernel(weight.value_type()))?;
    match mode {
        GemvMode::Scalar => kernel.execute(weight, input, output),
        GemvMode::Warp => kernel.execute_warp(weight, input, output),
        GemvMode::IntegerDot => {
            let projector = int_dot
                .ok_or_else(|| CudaDecodeError::Driver("int-dot projector is unset".to_owned()))?;
            projector.project(weight, kernel, input, output)?;
            Ok(())
        }
    }?;
    Ok(())
}

/// Run one quantized projection for `members` batch-major rows in a single
/// batched warp launch.
#[cfg_attr(
    feature = "cuda",
    allow(
        clippy::too_many_arguments,
        reason = "batch executor plumbing threads weights, buffers, geometry, mode, and projector"
    )
)]
fn gemv_batch(
    weights: &CudaQwen35Weights,
    name: &str,
    input: &CudaSlice<f32>,
    output: &mut CudaSlice<f32>,
    members: usize,
    per_row_input: usize,
    mode: GemvMode,
    int_dot: Option<&mut CudaIntDotProjector>,
) -> Result<(), CudaDecodeError> {
    let weight = weights
        .quantized_tensor(name)
        .ok_or_else(|| CudaDecodeError::MissingTensor(name.to_owned()))?;
    let kernel = weights
        .gemv_for(weight.value_type())
        .ok_or(CudaDecodeError::MissingKernel(weight.value_type()))?;
    // Float modes never take the projector path; passing `None` keeps the
    // call sites uniform.
    let Some(int_dot) = int_dot else {
        return match mode {
            // Scalar has no batched variant; the warp-batch path is the only
            // float batch executor and also serves as the Scalar-mode batch
            // fallback, mirroring the batch-1 seam.
            GemvMode::Scalar | GemvMode::Warp => {
                kernel.execute_warp_batch(weight, input, output, members)?;
                Ok(())
            }
            GemvMode::IntegerDot => Err(CudaDecodeError::Driver(
                "int-dot projector is unset".to_owned(),
            )),
        };
    };
    match mode {
        GemvMode::Scalar | GemvMode::Warp => {
            kernel.execute_warp_batch(weight, input, output, members)?;
            Ok(())
        }
        GemvMode::IntegerDot => {
            int_dot.project_batch(weight, kernel, input, output, members, per_row_input)?;
            Ok(())
        }
    }
}

struct WidePrefill {
    projection: WidePrefillProjector,
    recurrence: OrderedGdnPrefill,
}

// W16 changes the projection tile, not the sequence-local KV path.
#[allow(
    clippy::too_many_arguments,
    reason = "same operands and policies as gemv_batch"
)]
fn prefill_gemv_batch(
    wide: Option<&WidePrefill>,
    weights: &CudaQwen35Weights,
    name: &str,
    input: &CudaSlice<f32>,
    output: &mut CudaSlice<f32>,
    members: usize,
    per_row_input: usize,
    mode: GemvMode,
    int_dot: Option<&mut CudaIntDotProjector>,
) -> Result<(), CudaDecodeError> {
    if let Some(wide) = wide {
        let weight = weights
            .quantized_tensor(name)
            .ok_or_else(|| CudaDecodeError::MissingTensor(name.to_owned()))?;
        wide.projection.execute(weight, input, output)?;
        return Ok(());
    }
    gemv_batch(
        weights,
        name,
        input,
        output,
        members,
        per_row_input,
        mode,
        int_dot,
    )
}

fn copy_range(
    stream: &Arc<CudaStream>,
    source: &CudaSlice<f32>,
    range: Range<usize>,
    destination: &mut CudaSlice<f32>,
) -> Result<(), CudaDecodeError> {
    let view = source.try_slice(range.clone()).ok_or_else(|| {
        CudaDecodeError::Driver(format!("source slice {range:?} is out of bounds"))
    })?;
    stream
        .memcpy_dtod(&view, destination)
        .map_err(|error| CudaDecodeError::Driver(error.to_string()))
}

// ---------------------------------------------------------------------------
// Batched decode executor: one launch per (layer, op) over all scheduler-batch
// members, batch-major scratch. State families stay per member — each member
// owns its own CudaHybridState, and the per-member state kernels receive
// view-sliced member rows of the batch scratch. The batch-1 executor above
// remains the correctness oracle; this path is opt-in until qualified.

/// Batch-major scratch for `members` concurrent decode rows.
struct BatchScratch {
    tokens: CudaSlice<u32>,
    positions: CudaSlice<i64>,
    hidden: CudaSlice<f32>,
    normed: CudaSlice<f32>,
    attn_incr: CudaSlice<f32>,
    ffn_incr: CudaSlice<f32>,
    qkv_mixed: CudaSlice<f32>,
    z_gate: CudaSlice<f32>,
    beta_raw: CudaSlice<f32>,
    alpha_raw: CudaSlice<f32>,
    decay: CudaSlice<f32>,
    beta: CudaSlice<f32>,
    conv_out: CudaSlice<f32>,
    gdn_q: CudaSlice<f32>,
    gdn_k: CudaSlice<f32>,
    state_out: CudaSlice<f32>,
    gated: CudaSlice<f32>,
    q_raw: CudaSlice<f32>,
    q_packed: CudaSlice<f32>,
    k_raw: CudaSlice<f32>,
    k_normed: CudaSlice<f32>,
    v_raw: CudaSlice<f32>,
    attn_out: CudaSlice<f32>,
    ffn_gate_buf: CudaSlice<f32>,
    ffn_up_buf: CudaSlice<f32>,
    ffn_act: CudaSlice<f32>,
    logits: CudaSlice<f32>,
    selected: CudaSlice<u32>,
    /// Unused GDN matrix pointer slots for members beyond the lane count;
    /// never dereferenced (grid.y stops at the member count) but each needs a
    /// distinct slice so the launch builder holds separate borrows.
    gdn_matrix_pads: Vec<CudaSlice<f32>>,
    /// Attention scores: `[query_rows][q_heads][stride]` for same-sequence
    /// prefill, or one reused `[q_heads][stride]` row for sequential member attention.
    scores: Option<CudaSlice<f32>>,
}

struct MemberDecode {
    workspace: DescriptorWorkspace,
    ops: Arc<MemberOps>,
    enabled: bool,
}

/// Multi-member Qwen3.8 decode executor over shared staged weights.
///
/// `decode_step_batch` advances every member's model state by one token and
/// returns each member's greedy selection in one submission's worth of
/// launches: projections, norms, gates, rope, embedding, and argmax run as
/// single batched kernels; the per-member GDN/attention state kernels run
/// with view-sliced member rows of the batch scratch.
pub struct CudaQwen35BatchDecode {
    stream: Arc<CudaStream>,
    ops: Arc<CudaQwen35Ops>,
    embedding: Arc<CudaQ4KEmbedding>,
    weights: Arc<CudaQwen35Weights>,
    tensor_names: Arc<[LayerTensorNames]>,
    kv_slot: Vec<u32>,
    recurrent_slot: Vec<u32>,
    epsilon: f32,
    members: usize,
    layer_kinds: Vec<QwenLayerKind>,
    scratch: BatchScratch,
    gemv_mode: GemvMode,
    /// Route the prefill lane's recurrent layers through the chunk-parallel
    /// scan. Off by default: the chunked form is a *different summation order*
    /// than the per-token recurrence, so selecting it turns the lane's
    /// chunked-versus-serial agreement from bit-identical into a tolerance and
    /// is a qualification decision, not a kernel detail. Device gates:
    /// `gdn_chunk_scan_matches_*` in `crates/nvidia/tests/cuda_reference.rs`.
    gdn_chunk_scan: bool,
    /// Let the batch-1 executor sample the final sampling token from this
    /// lane's last chunk row instead of consuming it a second time. Off by
    /// default: the path is implemented and host-tested but awaits its device
    /// and endpoint qualification (see the roadmap experiment). Qualified only
    /// with [`GemvMode::Warp`] and [`Self::gdn_chunk_scan`] disabled, whose
    /// rows are bit-identical to the batch-1 warp rows.
    sampled_final_chunk: bool,
    /// Experimental indirect state access; absent on the qualified path.
    member_decode: Option<MemberDecode>,
    wide_prefill: Option<WidePrefill>,
    /// Lazily built integer-dot state for [`GemvMode::IntegerDot`], shared
    /// shape with the batch-1 projector but holding batch-major scratch:
    /// one packed `[members][K/32*9]` buffer per distinct projection width.
    int_dot: Option<CudaIntDotProjector>,
}

/// Input to the physical prompt lane. Each state owns exactly one causal span.
pub(crate) struct PrefillInput<'a> {
    pub state: &'a mut CudaHybridState,
    pub tokens: &'a [u32],
    pub position: u32,
}

struct PrefillSpan<'a> {
    state: &'a mut CudaHybridState,
    rows: Range<usize>,
}

impl CudaQwen35BatchDecode {
    /// Build the batched executor over staged weights for `members` rows.
    ///
    /// # Errors
    ///
    /// Returns [`CudaDecodeError`] under the same conditions as the batch-1
    /// executor's constructor, plus when `members` is zero or scratch
    /// allocation fails.
    pub fn new(
        context: &Arc<CudaContext>,
        stream: Arc<CudaStream>,
        weights: Arc<CudaQwen35Weights>,
        layer_kinds: &[QwenLayerKind],
        epsilon: f32,
        members: usize,
    ) -> Result<Self, CudaDecodeError> {
        validate_batch_members(members)?;
        let plan = validate_model_plan(context, &weights, layer_kinds, epsilon)?;
        let ops = Arc::new(CudaQwen35Ops::from_context(context, stream.clone())?);
        let embedding = Arc::new(CudaQ4KEmbedding::from_context(context, stream.clone())?);
        Self::prepare(
            stream,
            weights,
            epsilon,
            members,
            plan,
            ops,
            embedding,
            GemvMode::default(),
            false,
            None,
        )
    }

    /// Prepare a lane on the single executor's stream, reusing its validated
    /// model bindings and compiled kernels. No NVRTC compilation occurs here.
    ///
    /// # Errors
    /// Returns an error for an unsupported member count or allocation failure.
    pub fn from_decode(single: &CudaQwen35Decode, members: usize) -> Result<Self, CudaDecodeError> {
        validate_batch_members(members)?;
        Self::prepare_from_decode(single, members, None)
    }

    /// Prepare a same-sequence prefill lane. Width 16 is experimental and
    /// prefill-only; it requires Warp projections and the ordered recurrence.
    /// Smaller widths use the ordinary lanes.
    ///
    /// # Errors
    /// Returns an error for unsupported width/mode or failed preparation.
    pub fn from_decode_prefill(
        single: &CudaQwen35Decode,
        members: usize,
    ) -> Result<Self, CudaDecodeError> {
        if members != WIDE_PREFILL_MEMBERS {
            return Self::from_decode(single, members);
        }
        validate_wide_prefill_mode(single.gemv_mode, single.gdn_chunk_scan)?;
        let wide = WidePrefill {
            projection: WidePrefillProjector::new(Arc::clone(single.stream()))?,
            recurrence: OrderedGdnPrefill::new(Arc::clone(single.stream()))?,
        };
        Self::prepare_from_decode(single, members, Some(wide))
    }

    fn prepare_from_decode(
        single: &CudaQwen35Decode,
        members: usize,
        wide_prefill: Option<WidePrefill>,
    ) -> Result<Self, CudaDecodeError> {
        let plan = ValidatedModelPlan {
            tensor_names: Arc::clone(&single.tensor_names),
            kv_slot: single.kv_slot.clone(),
            recurrent_slot: single.recurrent_slot.clone(),
            vocab: single.logits.len(),
        };
        let gemv_mode = single.gemv_mode;
        let gdn_chunk_scan = single.gdn_chunk_scan;
        Self::prepare(
            Arc::clone(single.stream()),
            Arc::clone(&single.weights),
            single.epsilon,
            members,
            plan,
            Arc::clone(&single.ops),
            Arc::clone(&single.embedding),
            gemv_mode,
            gdn_chunk_scan,
            wide_prefill,
        )
    }

    #[allow(
        clippy::too_many_arguments,
        reason = "private preparation receives shared model resources and lane geometry"
    )]
    fn prepare(
        stream: Arc<CudaStream>,
        weights: Arc<CudaQwen35Weights>,
        epsilon: f32,
        members: usize,
        plan: ValidatedModelPlan,
        ops: Arc<CudaQwen35Ops>,
        embedding: Arc<CudaQ4KEmbedding>,
        gemv_mode: GemvMode,
        gdn_chunk_scan: bool,
        wide_prefill: Option<WidePrefill>,
    ) -> Result<Self, CudaDecodeError> {
        let ValidatedModelPlan {
            tensor_names,
            kv_slot,
            recurrent_slot,
            vocab,
        } = plan;
        let m = members;
        let alloc = |length: usize| -> Result<CudaSlice<f32>, CudaDecodeError> {
            alloc(&stream, length * m)
        };
        let scratch = BatchScratch {
            tokens: stream
                .alloc_zeros::<u32>(m)
                .map_err(|error| CudaDecodeError::Driver(error.to_string()))?,
            positions: stream
                .alloc_zeros::<i64>(m)
                .map_err(|error| CudaDecodeError::Driver(error.to_string()))?,
            hidden: alloc(N_EMBD)?,
            normed: alloc(N_EMBD)?,
            attn_incr: alloc(N_EMBD)?,
            ffn_incr: alloc(N_EMBD)?,
            qkv_mixed: alloc(GDN_QKV_DIM)?,
            z_gate: alloc(GDN_INNER)?,
            beta_raw: alloc(GDN_V_HEADS)?,
            alpha_raw: alloc(GDN_V_HEADS)?,
            decay: alloc(GDN_V_HEADS)?,
            beta: alloc(GDN_V_HEADS)?,
            conv_out: alloc(GDN_QKV_DIM)?,
            gdn_q: alloc(GDN_K_HEADS * GDN_HEAD_DIM)?,
            gdn_k: alloc(GDN_K_HEADS * GDN_HEAD_DIM)?,
            state_out: alloc(GDN_INNER)?,
            gated: alloc(GDN_INNER)?,
            q_raw: alloc(ATTN_Q_HEADS * 2 * ATTN_HEAD_DIM)?,
            q_packed: alloc(ATTN_Q_HEADS * ATTN_HEAD_DIM)?,
            k_raw: alloc(ATTN_KV_HEADS * ATTN_HEAD_DIM)?,
            k_normed: alloc(ATTN_KV_HEADS * ATTN_HEAD_DIM)?,
            v_raw: alloc(ATTN_KV_HEADS * ATTN_HEAD_DIM)?,
            attn_out: alloc(ATTN_Q_HEADS * ATTN_HEAD_DIM)?,
            ffn_gate_buf: alloc(N_FF)?,
            ffn_up_buf: alloc(N_FF)?,
            ffn_act: alloc(N_FF)?,
            logits: alloc(vocab)?,
            selected: stream
                .alloc_zeros::<u32>(m)
                .map_err(|error| CudaDecodeError::Driver(error.to_string()))?,
            gdn_matrix_pads: (0..if wide_prefill.is_some() {
                0
            } else {
                MAX_BATCH_MEMBERS
            })
                .map(|_| alloc(1))
                .collect::<Result<Vec<_>, _>>()?,
            scores: None,
        };

        Ok(Self {
            stream,
            ops,
            embedding,
            weights,
            tensor_names: Arc::clone(&tensor_names),
            kv_slot,
            recurrent_slot,
            epsilon,
            members,
            layer_kinds: tensor_names
                .iter()
                .map(|names| {
                    if matches!(names.attention, AttentionLayerTensorNames::Recurrent(_)) {
                        QwenLayerKind::Recurrent
                    } else {
                        QwenLayerKind::FullAttention
                    }
                })
                .collect(),
            scratch,
            gemv_mode,
            gdn_chunk_scan,
            sampled_final_chunk: false,
            member_decode: None,
            wide_prefill,
            int_dot: None,
        })
    }

    /// Select which `GEMV` kernel variant subsequent batched steps launch.
    ///
    /// Mirrors the batch-1 executor's [`GemvMode`] seam: `Warp` is the
    /// qualified default, `Scalar` the oracle, `IntegerDot` the explicit
    /// opt-in lossy path. Mode changes take effect for the next launched
    /// step and never mutate in-flight launches.
    pub fn set_gemv_mode(&mut self, mode: GemvMode) {
        self.gemv_mode = mode;
    }

    /// Opt into unqualified member-dimension state kernels for decode only.
    /// Same-sequence prefill retains the qualified path. No automatic selection
    /// is allowed until numerical, retirement and workload gates pass on device.
    ///
    /// # Errors
    /// Returns a compilation/allocation error without changing the selected path.
    pub fn set_member_descriptors(&mut self, enabled: bool) -> Result<(), CudaDecodeError> {
        if enabled && self.member_decode.is_none() {
            self.prepare_member_descriptors(Arc::new(MemberOps::new(Arc::clone(&self.stream))?))?;
        }
        if let Some(member) = self.member_decode.as_mut() {
            // Keep allocated workspace/kernels resident when disabled: prior
            // asynchronous enqueues may still refer to them.
            member.enabled = enabled;
        }
        Ok(())
    }

    pub(crate) fn prepare_member_descriptors(
        &mut self,
        ops: Arc<MemberOps>,
    ) -> Result<(), CudaDecodeError> {
        if let Some(member) = self.member_decode.as_mut() {
            member.enabled = true;
            return Ok(());
        }
        let kv = self
            .layer_kinds
            .iter()
            .filter(|&&kind| kind == QwenLayerKind::FullAttention)
            .count();
        let layout = DescriptorLayout::new(self.members, kv, self.layer_kinds.len() - kv)
            .map_err(|message| CudaDecodeError::InvalidPlan(message.to_owned()))?;
        self.member_decode = Some(MemberDecode {
            ops,
            workspace: DescriptorWorkspace::new(&self.stream, layout)?,
            enabled: true,
        });
        Ok(())
    }

    /// Whether this lane routes its recurrent layers through the
    /// chunk-parallel scan.
    #[must_use]
    pub const fn gdn_chunk_scan(&self) -> bool {
        self.gdn_chunk_scan
    }

    /// Route (or stop routing) this lane's recurrent layers through the
    /// chunk-parallel scan. Off by default; see the field comment for why
    /// selecting it is a qualification decision rather than a kernel detail.
    pub fn set_gdn_chunk_scan(&mut self, enabled: bool) {
        self.gdn_chunk_scan = enabled;
    }

    /// Whether the batch-1 executor may sample this lane's final chunk row
    /// instead of running the final prompt token again.
    ///
    /// Qualified only for the warp projection lane without the chunk-parallel
    /// recurrent scan: those settings compute rows bit-identical to the batch-1
    /// warp path, so the scalar output head sees exactly the residual the
    /// serial final step would produce. The scalar mode's batch projection is
    /// the warp-batch kernel rather than the single-row scalar kernel, and the
    /// chunk scan reorders recurrent summation; both keep the serial final step.
    #[must_use]
    pub const fn can_sample_final_chunk(&self) -> bool {
        self.sampled_final_chunk && matches!(self.gemv_mode, GemvMode::Warp) && !self.gdn_chunk_scan
    }

    /// Opt into (or out of) sampling the final prompt token from the last
    /// prefill chunk. Selection still requires the warp projection without the
    /// chunk-parallel scan, because those settings compute rows bit-identical
    /// to the batch-1 warp path; every other mode keeps the serial final step.
    pub fn set_sampled_final_chunk(&mut self, enabled: bool) {
        self.sampled_final_chunk = enabled;
    }

    /// Number of batch rows this executor was built for.
    #[must_use]
    pub const fn members(&self) -> usize {
        self.members
    }

    /// Upload `[members]` tokens and positions into the batch buffers.
    fn upload_tokens(&mut self, tokens: &[u32], positions: &[u32]) -> Result<(), CudaDecodeError> {
        self.stream
            .memcpy_htod(tokens, &mut self.scratch.tokens)
            .map_err(|error| CudaDecodeError::Driver(error.to_string()))?;
        let positions: Vec<i64> = positions.iter().map(|&p| i64::from(p)).collect();
        self.stream
            .memcpy_htod(&positions, &mut self.scratch.positions)
            .map_err(|error| CudaDecodeError::Driver(error.to_string()))?;
        Ok(())
    }

    /// One batched decode step: advance every member's state by its token at
    /// its position and return each member's greedy selection.
    ///
    /// # Errors
    ///
    /// Returns [`CudaDecodeError`] when state/geometry is invalid or any
    /// batched launch fails.
    #[allow(
        clippy::too_many_lines,
        reason = "one batched sequence per llama.cpp-verified host step; splitting it hides the step"
    )]
    pub fn decode_step_batch(
        &mut self,
        states: &mut [&mut CudaHybridState],
        tokens: &[u32],
        positions: &[u32],
    ) -> Result<Vec<u32>, CudaDecodeError> {
        self.run_step_batch(states, tokens, positions)?;
        let selected = self
            .stream
            .clone_dtoh(&self.scratch.selected)
            .map_err(|error| CudaDecodeError::Driver(error.to_string()))?;
        Ok(selected)
    }

    /// Enqueue one batched decode step without any host readback.
    ///
    /// All kernels are stream-ordered; the caller copies member selections
    /// out through [`Self::copy_selected_into_pinned`], records one
    /// completion event, and polls it. State positions are not advanced by
    /// this call.
    ///
    /// # Errors
    ///
    /// Returns [`CudaDecodeError`] under the same conditions as
    /// [`Self::decode_step_batch`].
    pub fn decode_step_batch_enqueue(
        &mut self,
        states: &mut [&mut CudaHybridState],
        tokens: &[u32],
        positions: &[u32],
    ) -> Result<(), CudaDecodeError> {
        self.run_step_batch(states, tokens, positions)
    }

    /// Copy one member's greedy selection from the last batched step into a
    /// pinned host slot, stream-ordered with the step's kernels.
    ///
    /// # Errors
    ///
    /// Returns [`CudaDecodeError`] when the member index is out of range or
    /// the copy fails to enqueue.
    pub fn copy_selected_into_pinned(
        &self,
        member: usize,
        destination: &mut PinnedHostSlice<u32>,
    ) -> Result<(), CudaDecodeError> {
        let slot = self
            .scratch
            .selected
            .try_slice(member..=member)
            .ok_or_else(|| {
                CudaDecodeError::Driver("selected token slot out of range".to_owned())
            })?;
        self.stream
            .memcpy_dtoh(&slot, destination)
            .map_err(|error| CudaDecodeError::Driver(error.to_string()))
    }

    /// Copy one member's residual stream to the host. The copy is
    /// stream-ordered and synchronized; it exists for parity debugging
    /// against the batch-1 reference.
    ///
    /// # Errors
    ///
    /// Returns [`CudaDecodeError::Driver`] when the device copy fails.
    pub fn copy_hidden_member(&self, member: usize) -> Result<Vec<f32>, CudaDecodeError> {
        let row = member_row(&self.scratch.hidden, member, N_EMBD)
            .ok_or_else(|| CudaDecodeError::Driver("hidden row out of range".to_owned()))?;
        self.stream
            .clone_dtoh(&row)
            .map_err(|error| CudaDecodeError::Driver(error.to_string()))
    }

    /// Copy one chunk row's residual stream into a batch-1 executor's row
    /// storage on the same stream. The destination only needs to hold one
    /// model row; a wider buffer keeps its unused tail untouched.
    pub(crate) fn copy_hidden_row_into(
        &self,
        member: usize,
        destination: &mut CudaSlice<f32>,
    ) -> Result<(), CudaDecodeError> {
        let row = member_row(&self.scratch.hidden, member, N_EMBD)
            .ok_or_else(|| CudaDecodeError::Driver("hidden row out of range".to_owned()))?;
        self.stream
            .memcpy_dtod(&row, destination)
            .map_err(|error| CudaDecodeError::Driver(error.to_string()))
    }

    /// Advance one sequence through a small known prompt chunk without an output head.
    ///
    /// The fixed batch rows represent consecutive tokens of the **same** sequence,
    /// not independent requests. Token-independent projections, norms, and FFNs run
    /// batch-major; convolution, recurrent-state updates, KV append, and causal
    /// attention remain ordered by token inside each layer. This is the
    /// serving-selected prefill path, qualified against the batch-1 oracle by
    /// `benchmarks/qwen-prefill-qualification.md`; the dispatcher sizes the lane
    /// independently of request concurrency and keeps the final sampling token
    /// on the batch-1 step.
    ///
    /// Physical state buffers are updated, but the mirrored prefix in
    /// [`CudaHybridState`] is not committed here, matching [`CudaQwen35Decode::prefill_step`].
    /// The caller may advance the prefix only after completion is established.
    ///
    /// # Errors
    ///
    /// Returns [`CudaDecodeError`] when the chunk length does not match this
    /// executor's fixed row count, positions overflow, state/geometry is invalid,
    /// or any CUDA launch fails. A launch failure can leave physical state partially
    /// updated; callers must treat that state as uncertain rather than rolling it back.
    pub fn prefill_chunk(
        &mut self,
        state: &mut CudaHybridState,
        tokens: &[u32],
        start_position: u32,
    ) -> Result<(), CudaDecodeError> {
        if tokens.len() != self.members {
            return Err(CudaDecodeError::InvalidPlan(format!(
                "prefill chunk requires {} tokens, got {}",
                self.members,
                tokens.len()
            )));
        }
        self.run_prefill(&mut [PrefillInput {
            state,
            tokens,
            position: start_position,
        }])
    }

    pub(crate) fn prefill_packed(
        &mut self,
        inputs: &mut [PrefillInput<'_>],
    ) -> Result<(), CudaDecodeError> {
        if self.wide_prefill.is_none()
            || inputs.len() < 2
            || inputs
                .iter()
                .any(|row| row.state.token_position() != row.position)
        {
            return Err(CudaDecodeError::InvalidPlan("packed prefill requires a wide lane and independent states at their offered prefixes".to_owned()));
        }
        self.run_prefill(inputs)
    }

    pub(crate) fn prepare_prefill_scores(&mut self, capacity: u32) -> Result<(), CudaDecodeError> {
        self.ensure_attention_scores(self.members, capacity as usize)
    }

    /// Validation plus all batched launches for one step, shared by the
    /// host-readback and submit-only variants.
    ///
    /// # Errors
    ///
    /// Returns [`CudaDecodeError`] when member geometry is invalid, a
    /// required tensor is missing, or any launch fails.
    #[allow(
        clippy::too_many_lines,
        reason = "one batched sequence per llama.cpp-verified host step; splitting it hides the step"
    )]
    fn run_step_batch(
        &mut self,
        states: &mut [&mut CudaHybridState],
        tokens: &[u32],
        positions: &[u32],
    ) -> Result<(), CudaDecodeError> {
        if self.wide_prefill.is_some() {
            return Err(CudaDecodeError::InvalidPlan(
                "width-16 lane is for same-sequence prefill only".to_owned(),
            ));
        }
        if states.len() != self.members || tokens.len() != self.members {
            return Err(CudaDecodeError::InvalidPlan(format!(
                "batch step requires {} states and tokens, got {} and {}",
                self.members,
                states.len(),
                tokens.len()
            )));
        }
        if positions.len() != self.members {
            return Err(CudaDecodeError::InvalidPlan(format!(
                "batch step requires {} positions, got {}",
                self.members,
                positions.len()
            )));
        }
        // Lazily staging the integer-dot projector here keeps float-mode
        // costs unchanged; see the batch-1 executor's `run_step`.
        if self.gemv_mode == GemvMode::IntegerDot && self.int_dot.is_none() {
            self.int_dot = Some(CudaIntDotProjector::new(self.stream.clone())?);
        }
        // Validate every member's position against its own state's KV
        // capacity before any launch, mirroring the batch-1 executor's guard.
        for (state, &position) in states.iter().zip(positions) {
            validate_state(self.stream.context(), &self.layer_kinds, state)?;
            let capacity = state
                .kv()
                .map_or(u32::MAX, |kv| kv.spec().capacity_tokens());
            if position >= capacity {
                return Err(CudaDecodeError::PositionOverflow { position, capacity });
            }
        }
        let descriptor_mode = self
            .member_decode
            .as_ref()
            .is_some_and(|member| member.enabled);
        // The qualified path reuses one row on this stream; the candidate
        // executes members concurrently and needs a disjoint score row each.
        // Neither path pads continuation allocations to the largest capacity.
        if let Some(capacity) = states
            .iter()
            .filter_map(|state| state.kv().map(|kv| kv.spec().capacity_tokens() as usize))
            .max()
        {
            self.ensure_attention_scores(if descriptor_mode { self.members } else { 1 }, capacity)?;
        }
        for &token in tokens {
            validate_token(token, self.scratch.logits.len() / self.members)?;
        }
        // Keep the workspace outside `self` while its binding exclusively
        // borrows state. Restore it even after a partial enqueue error; the
        // lane and serving retirement owner retain all device-visible storage.
        let mut member_decode = if descriptor_mode {
            self.member_decode.take()
        } else {
            None
        };
        let stream = Arc::clone(&self.stream);
        let result = (|| {
            let mut states = if let Some(member) = member_decode.as_mut() {
                BatchStates::Descriptor(
                    member.workspace.bind(states, positions, &stream)?,
                    &member.ops,
                )
            } else {
                BatchStates::PerMember(states)
            };
            self.upload_tokens(tokens, positions)?;

            let embedding_weight = self
                .weights
                .quantized_tensor("token_embd.weight")
                .ok_or_else(|| CudaDecodeError::MissingTensor("token_embd.weight".to_owned()))?;
            self.embedding.execute_batch(
                embedding_weight,
                &self.scratch.tokens,
                &mut self.scratch.hidden,
            )?;

            let tensor_names = Arc::clone(&self.tensor_names);
            for (layer, names) in tensor_names.iter().enumerate() {
                self.ops.rms_norm_batch(
                    &self.scratch.hidden,
                    f32_slice(&self.weights, &names.common.attn_norm)?,
                    &mut self.scratch.normed,
                    N_EMBD,
                    self.epsilon,
                )?;
                match &names.attention {
                    AttentionLayerTensorNames::Recurrent(attention) => {
                        self.recurrent_layer_batch(&mut states, layer, attention)?;
                    }
                    AttentionLayerTensorNames::FullAttention(attention) => {
                        self.full_attention_layer_batch(&mut states, layer, attention, positions)?;
                    }
                }
                self.ops.rms_norm_batch(
                    &self.scratch.hidden,
                    f32_slice(&self.weights, &names.common.post_attention_norm)?,
                    &mut self.scratch.normed,
                    N_EMBD,
                    self.epsilon,
                )?;
                gemv_batch(
                    &self.weights,
                    &names.common.ffn_gate,
                    &self.scratch.normed,
                    &mut self.scratch.ffn_gate_buf,
                    self.members,
                    N_EMBD,
                    self.gemv_mode,
                    self.int_dot.as_mut(),
                )?;
                gemv_batch(
                    &self.weights,
                    &names.common.ffn_up,
                    &self.scratch.normed,
                    &mut self.scratch.ffn_up_buf,
                    self.members,
                    N_EMBD,
                    self.gemv_mode,
                    self.int_dot.as_mut(),
                )?;
                self.ops.silu_mul(
                    &self.scratch.ffn_gate_buf,
                    &self.scratch.ffn_up_buf,
                    &mut self.scratch.ffn_act,
                )?;
                gemv_batch(
                    &self.weights,
                    &names.common.ffn_down,
                    &self.scratch.ffn_act,
                    &mut self.scratch.ffn_incr,
                    self.members,
                    N_FF,
                    self.gemv_mode,
                    self.int_dot.as_mut(),
                )?;
                self.ops
                    .residual_add(&mut self.scratch.hidden, &self.scratch.ffn_incr)?;
            }

            // Output head over all members, then one batched argmax.
            self.ops.rms_norm_batch(
                &self.scratch.hidden,
                f32_slice(&self.weights, "output_norm.weight")?,
                &mut self.scratch.normed,
                N_EMBD,
                self.epsilon,
            )?;
            gemv_batch(
                &self.weights,
                "output.weight",
                &self.scratch.normed,
                &mut self.scratch.logits,
                self.members,
                N_EMBD,
                self.gemv_mode,
                self.int_dot.as_mut(),
            )?;
            self.ops
                .argmax_into_batch(&self.scratch.logits, &mut self.scratch.selected)?;
            Ok(())
        })();
        if let Some(member) = member_decode {
            self.member_decode = Some(member);
        }
        result
    }

    fn ensure_attention_scores(
        &mut self,
        query_rows: usize,
        capacity: usize,
    ) -> Result<(), CudaDecodeError> {
        let required = attention_scratch_elements(query_rows, capacity)?;
        if self
            .scratch
            .scores
            .as_ref()
            .is_none_or(|scores| scores.len() < required)
        {
            self.scratch.scores = Some(alloc(&self.stream, required)?);
        }
        Ok(())
    }

    /// Share the weight-heavy work across the tile, while causal operations
    /// use the disjoint sequence spans and their own continuation state.
    #[allow(
        clippy::too_many_lines,
        reason = "the serving prefill path mirrors the layer sequence while keeping causal state updates explicit"
    )]
    fn run_prefill(&mut self, inputs: &mut [PrefillInput<'_>]) -> Result<(), CudaDecodeError> {
        if self.wide_prefill.is_some() {
            validate_wide_prefill_mode(self.gemv_mode, self.gdn_chunk_scan)?;
        }
        let mut spans = Vec::with_capacity(inputs.len());
        let mut tokens = Vec::with_capacity(self.members);
        let mut positions = Vec::with_capacity(self.members);
        let mut max_capacity = 0;
        let vocab = self.scratch.logits.len() / self.members;
        for input in inputs {
            let start = tokens.len();
            let count = input.tokens.len();
            if count == 0 || count > self.members - start {
                return Err(CudaDecodeError::InvalidPlan(
                    "prefill span is empty or exceeds the tile".to_owned(),
                ));
            }
            validate_state(self.stream.context(), &self.layer_kinds, input.state)?;
            let end = input
                .position
                .checked_add(u32::try_from(count).map_err(|_| {
                    CudaDecodeError::InvalidPlan("prefill count overflowed u32".to_owned())
                })?)
                .ok_or_else(|| {
                    CudaDecodeError::InvalidPlan("prefill end overflowed u32".to_owned())
                })?;
            if let Some(kv) = input.state.kv() {
                let capacity = kv.spec().capacity_tokens();
                if end > capacity {
                    return Err(CudaDecodeError::PositionOverflow {
                        position: end - 1,
                        capacity,
                    });
                }
                max_capacity = max_capacity.max(capacity);
            }
            for &token in input.tokens {
                validate_token(token, vocab)?;
            }
            tokens.extend_from_slice(input.tokens);
            positions.extend(input.position..end);
            spans.push(PrefillSpan {
                state: &mut *input.state,
                rows: start..tokens.len(),
            });
        }
        if tokens.len() != self.members {
            return Err(CudaDecodeError::InvalidPlan(
                "prefill spans do not exactly fill the tile".to_owned(),
            ));
        }
        if self.gemv_mode == GemvMode::IntegerDot && self.int_dot.is_none() {
            self.int_dot = Some(CudaIntDotProjector::new(self.stream.clone())?);
        }
        if max_capacity != 0 {
            self.prepare_prefill_scores(max_capacity)?;
        }

        self.upload_tokens(&tokens, &positions)?;
        let embedding_weight = self
            .weights
            .quantized_tensor("token_embd.weight")
            .ok_or_else(|| CudaDecodeError::MissingTensor("token_embd.weight".to_owned()))?;
        self.embedding.execute_batch(
            embedding_weight,
            &self.scratch.tokens,
            &mut self.scratch.hidden,
        )?;

        let tensor_names = Arc::clone(&self.tensor_names);
        for (layer, names) in tensor_names.iter().enumerate() {
            self.ops.rms_norm_batch(
                &self.scratch.hidden,
                f32_slice(&self.weights, &names.common.attn_norm)?,
                &mut self.scratch.normed,
                N_EMBD,
                self.epsilon,
            )?;
            match &names.attention {
                AttentionLayerTensorNames::Recurrent(attention) => {
                    self.recurrent_layer_prefill(&mut spans, layer, attention)?;
                }
                AttentionLayerTensorNames::FullAttention(attention) => {
                    self.full_attention_layer_prefill(&mut spans, layer, attention, &positions)?;
                }
            }
            self.ops.rms_norm_batch(
                &self.scratch.hidden,
                f32_slice(&self.weights, &names.common.post_attention_norm)?,
                &mut self.scratch.normed,
                N_EMBD,
                self.epsilon,
            )?;
            prefill_gemv_batch(
                self.wide_prefill.as_ref(),
                &self.weights,
                &names.common.ffn_gate,
                &self.scratch.normed,
                &mut self.scratch.ffn_gate_buf,
                self.members,
                N_EMBD,
                self.gemv_mode,
                self.int_dot.as_mut(),
            )?;
            prefill_gemv_batch(
                self.wide_prefill.as_ref(),
                &self.weights,
                &names.common.ffn_up,
                &self.scratch.normed,
                &mut self.scratch.ffn_up_buf,
                self.members,
                N_EMBD,
                self.gemv_mode,
                self.int_dot.as_mut(),
            )?;
            self.ops.silu_mul(
                &self.scratch.ffn_gate_buf,
                &self.scratch.ffn_up_buf,
                &mut self.scratch.ffn_act,
            )?;
            prefill_gemv_batch(
                self.wide_prefill.as_ref(),
                &self.weights,
                &names.common.ffn_down,
                &self.scratch.ffn_act,
                &mut self.scratch.ffn_incr,
                self.members,
                N_FF,
                self.gemv_mode,
                self.int_dot.as_mut(),
            )?;
            self.ops
                .residual_add(&mut self.scratch.hidden, &self.scratch.ffn_incr)?;
        }
        Ok(())
    }

    /// Same-sequence recurrent layer for a prompt chunk. Projection and norm
    /// work is batched, but convolution history and the GDN matrix are advanced
    /// token-by-token in prompt order so recurrence is never treated as an
    /// independent batch dimension.
    #[allow(
        clippy::too_many_lines,
        reason = "one causal GDN chunk sequence over batched projection scratch"
    )]
    fn recurrent_layer_prefill(
        &mut self,
        spans: &mut [PrefillSpan<'_>],
        layer: usize,
        names: &RecurrentLayerTensorNames,
    ) -> Result<(), CudaDecodeError> {
        let m = self.members;
        prefill_gemv_batch(
            self.wide_prefill.as_ref(),
            &self.weights,
            &names.attn_qkv,
            &self.scratch.normed,
            &mut self.scratch.qkv_mixed,
            m,
            N_EMBD,
            self.gemv_mode,
            self.int_dot.as_mut(),
        )?;
        prefill_gemv_batch(
            self.wide_prefill.as_ref(),
            &self.weights,
            &names.attn_gate,
            &self.scratch.normed,
            &mut self.scratch.z_gate,
            m,
            N_EMBD,
            self.gemv_mode,
            self.int_dot.as_mut(),
        )?;
        prefill_gemv_batch(
            self.wide_prefill.as_ref(),
            &self.weights,
            &names.ssm_beta,
            &self.scratch.normed,
            &mut self.scratch.beta_raw,
            m,
            N_EMBD,
            self.gemv_mode,
            self.int_dot.as_mut(),
        )?;
        prefill_gemv_batch(
            self.wide_prefill.as_ref(),
            &self.weights,
            &names.ssm_alpha,
            &self.scratch.normed,
            &mut self.scratch.alpha_raw,
            m,
            N_EMBD,
            self.gemv_mode,
            self.int_dot.as_mut(),
        )?;
        let dt_bias = f32_slice(&self.weights, &names.ssm_dt_bias)?;
        let ssm_a = f32_slice(&self.weights, &names.ssm_a)?;
        let conv_weight = f32_slice(&self.weights, &names.ssm_conv1d)?;
        let ssm_norm = f32_slice(&self.weights, &names.ssm_norm)?;
        self.ops.gdn_scalar_gate_batch(
            &self.scratch.alpha_raw,
            &self.scratch.beta_raw,
            dt_bias,
            ssm_a,
            &mut self.scratch.decay,
            &mut self.scratch.beta,
            GDN_V_HEADS,
        )?;

        // Convolution history is one sequence-local recurrence. Produce each
        // token row in order before normalizing q/k in a single batch launch.
        for span in &mut *spans {
            let slot = self.recurrent_slot[layer];
            let recurrent = span.state.recurrent_mut().ok_or(missing_recurrent())?;
            let (_matrix_buffer, conv_buffer) = recurrent.layer_mut(slot).ok_or_else(|| {
                CudaDecodeError::InvalidPlan(format!("recurrent state lacks slot {slot}"))
            })?;
            let history = conv_buffer.as_f32_mut().ok_or_else(|| {
                CudaDecodeError::InvalidPlan("recurrent convolution history must be F32".to_owned())
            })?;
            for member in span.rows.clone() {
                let qkv = member_row(&self.scratch.qkv_mixed, member, GDN_QKV_DIM)
                    .ok_or_else(|| CudaDecodeError::Driver("qkv row out of range".to_owned()))?;
                let mut conv_out = member_row_mut(&mut self.scratch.conv_out, member, GDN_QKV_DIM)
                    .ok_or_else(|| {
                        CudaDecodeError::Driver("conv_out row out of range".to_owned())
                    })?;
                self.ops.gdn_conv_silu_views(
                    &qkv,
                    conv_weight,
                    history,
                    &mut conv_out,
                    GDN_QKV_DIM,
                )?;
            }
        }

        for member in 0..m {
            let row = member.checked_mul(GDN_QKV_DIM).ok_or_else(|| {
                CudaDecodeError::Driver("GDN batch row offset overflowed".to_owned())
            })?;
            let conv_q = self
                .scratch
                .conv_out
                .try_slice(row..row + GDN_K_OFFSET)
                .ok_or_else(|| CudaDecodeError::Driver("conv q slice out of range".to_owned()))?;
            let mut gdn_q = member_row_mut(&mut self.scratch.gdn_q, member, GDN_K_OFFSET)
                .ok_or_else(|| CudaDecodeError::Driver("gdn_q row out of range".to_owned()))?;
            self.stream
                .memcpy_dtod(&conv_q, &mut gdn_q)
                .map_err(|error| CudaDecodeError::Driver(error.to_string()))?;
            let conv_k = self
                .scratch
                .conv_out
                .try_slice(row + GDN_K_OFFSET..row + GDN_V_OFFSET)
                .ok_or_else(|| CudaDecodeError::Driver("conv k slice out of range".to_owned()))?;
            let mut gdn_k = member_row_mut(&mut self.scratch.gdn_k, member, GDN_K_OFFSET)
                .ok_or_else(|| CudaDecodeError::Driver("gdn_k row out of range".to_owned()))?;
            self.stream
                .memcpy_dtod(&conv_k, &mut gdn_k)
                .map_err(|error| CudaDecodeError::Driver(error.to_string()))?;
        }
        self.ops.l2_norm_heads_batch(
            &mut self.scratch.gdn_q,
            GDN_K_HEADS,
            GDN_HEAD_DIM,
            self.epsilon,
        )?;
        self.ops.l2_norm_heads_batch(
            &mut self.scratch.gdn_k,
            GDN_K_HEADS,
            GDN_HEAD_DIM,
            self.epsilon,
        )?;

        // The recurrent matrix is also one sequence-local recurrence. Each
        // state update consumes the matrix produced by the previous prompt row.
        for span in spans {
            let slot = self.recurrent_slot[layer];
            let recurrent = span.state.recurrent_mut().ok_or(missing_recurrent())?;
            let (matrix_buffer, _conv_buffer) = recurrent.layer_mut(slot).ok_or_else(|| {
                CudaDecodeError::InvalidPlan(format!("recurrent state lacks slot {slot}"))
            })?;
            let matrix = matrix_buffer.as_f32_mut().ok_or_else(|| {
                CudaDecodeError::InvalidPlan("recurrent matrix must be F32".to_owned())
            })?;
            if let Some(wide) = &self.wide_prefill {
                let range = |width| span.rows.start * width..span.rows.end * width;
                wide.recurrence.execute(
                    matrix,
                    &self.scratch.gdn_q.slice(range(GDN_K_OFFSET)),
                    &self.scratch.gdn_k.slice(range(GDN_K_OFFSET)),
                    &self.scratch.conv_out.slice(range(GDN_QKV_DIM)),
                    &self.scratch.decay.slice(range(GDN_V_HEADS)),
                    &self.scratch.beta.slice(range(GDN_V_HEADS)),
                    &mut self.scratch.state_out.slice_mut(range(GDN_INNER)),
                )?;
            } else if self.gdn_chunk_scan {
                // One launch for the whole chunk. Its rows share this
                // sequence's matrix, so the intra-chunk triangular solve
                // replaces the per-token chain; the summation order differs
                // from the per-token path, which is why this is opt-in and
                // numerically, not bit-for-bit, qualified.
                self.ops.gdn_chunk_scan(
                    matrix,
                    &self.scratch.gdn_q,
                    &self.scratch.gdn_k,
                    &self.scratch.conv_out,
                    &self.scratch.decay,
                    &self.scratch.beta,
                    &mut self.scratch.state_out,
                    m,
                    GDN_V_HEADS,
                    GDN_K_HEADS,
                    GDN_HEAD_DIM,
                    GDN_V_OFFSET,
                )?;
            } else {
                for member in span.rows.clone() {
                    let q =
                        member_row(&self.scratch.gdn_q, member, GDN_K_OFFSET).ok_or_else(|| {
                            CudaDecodeError::Driver("gdn_q row out of range".to_owned())
                        })?;
                    let k =
                        member_row(&self.scratch.gdn_k, member, GDN_K_OFFSET).ok_or_else(|| {
                            CudaDecodeError::Driver("gdn_k row out of range".to_owned())
                        })?;
                    let conv = member_row(&self.scratch.conv_out, member, GDN_QKV_DIM).ok_or_else(
                        || CudaDecodeError::Driver("conv row out of range".to_owned()),
                    )?;
                    let decay =
                        member_row(&self.scratch.decay, member, GDN_V_HEADS).ok_or_else(|| {
                            CudaDecodeError::Driver("decay row out of range".to_owned())
                        })?;
                    let beta =
                        member_row(&self.scratch.beta, member, GDN_V_HEADS).ok_or_else(|| {
                            CudaDecodeError::Driver("beta row out of range".to_owned())
                        })?;
                    let mut output = member_row_mut(&mut self.scratch.state_out, member, GDN_INNER)
                        .ok_or_else(|| {
                            CudaDecodeError::Driver("state output row out of range".to_owned())
                        })?;
                    self.ops.gdn_state_update_views(
                        matrix,
                        &q,
                        &k,
                        &conv,
                        &decay,
                        &beta,
                        &mut output,
                        GDN_V_HEADS,
                        GDN_K_HEADS,
                        GDN_HEAD_DIM,
                        GDN_V_OFFSET,
                    )?;
                }
            }
        }

        self.ops.gdn_gated_norm_batch(
            &self.scratch.state_out,
            &self.scratch.z_gate,
            ssm_norm,
            &mut self.scratch.gated,
            GDN_V_HEADS,
            GDN_HEAD_DIM,
            self.epsilon,
        )?;
        prefill_gemv_batch(
            self.wide_prefill.as_ref(),
            &self.weights,
            &names.ssm_out,
            &self.scratch.gated,
            &mut self.scratch.attn_incr,
            m,
            GDN_INNER,
            self.gemv_mode,
            self.int_dot.as_mut(),
        )?;
        self.ops
            .residual_add(&mut self.scratch.hidden, &self.scratch.attn_incr)?;
        Ok(())
    }

    /// Same-sequence full-attention layer for a prompt chunk. Q/K/V and `RoPE`
    /// run batch-major, then rows append and attend in order so each query sees
    /// the prefix plus earlier rows from this chunk and never later rows.
    #[allow(
        clippy::too_many_lines,
        reason = "one causal attention chunk sequence over batched projection scratch"
    )]
    fn full_attention_layer_prefill(
        &mut self,
        spans: &mut [PrefillSpan<'_>],
        layer: usize,
        names: &FullAttentionLayerTensorNames,
        positions: &[u32],
    ) -> Result<(), CudaDecodeError> {
        let m = self.members;
        prefill_gemv_batch(
            self.wide_prefill.as_ref(),
            &self.weights,
            &names.q,
            &self.scratch.normed,
            &mut self.scratch.q_raw,
            m,
            N_EMBD,
            self.gemv_mode,
            self.int_dot.as_mut(),
        )?;
        let q_norm = f32_slice(&self.weights, &names.q_norm)?;
        self.ops.q_gate_norm_batch(
            &self.scratch.q_raw,
            q_norm,
            &mut self.scratch.q_packed,
            ATTN_Q_HEADS,
            ATTN_HEAD_DIM,
            self.epsilon,
        )?;
        prefill_gemv_batch(
            self.wide_prefill.as_ref(),
            &self.weights,
            &names.k,
            &self.scratch.normed,
            &mut self.scratch.k_raw,
            m,
            N_EMBD,
            self.gemv_mode,
            self.int_dot.as_mut(),
        )?;
        let k_norm = f32_slice(&self.weights, &names.k_norm)?;
        self.ops.strided_rms_norm_batch(
            &self.scratch.k_raw,
            k_norm,
            &mut self.scratch.k_normed,
            ATTN_KV_HEADS,
            ATTN_HEAD_DIM,
            self.epsilon,
        )?;
        prefill_gemv_batch(
            self.wide_prefill.as_ref(),
            &self.weights,
            &names.v,
            &self.scratch.normed,
            &mut self.scratch.v_raw,
            m,
            N_EMBD,
            self.gemv_mode,
            self.int_dot.as_mut(),
        )?;
        self.ops.rope_neox_batch(
            &mut self.scratch.q_packed,
            &self.scratch.positions,
            ATTN_Q_HEADS,
            ATTN_HEAD_DIM,
            ATTN_ROT_DIMS / 2,
            ATTN_ROPE_BASE,
        )?;
        self.ops.rope_neox_batch(
            &mut self.scratch.k_normed,
            &self.scratch.positions,
            ATTN_KV_HEADS,
            ATTN_HEAD_DIM,
            ATTN_ROT_DIMS / 2,
            ATTN_ROPE_BASE,
        )?;

        for span in spans {
            self.attend_prefill_span(
                span.state,
                self.kv_slot[layer],
                span.rows.clone(),
                &positions[span.rows.clone()],
            )?;
        }

        prefill_gemv_batch(
            self.wide_prefill.as_ref(),
            &self.weights,
            &names.output,
            &self.scratch.attn_out,
            &mut self.scratch.attn_incr,
            m,
            ATTN_Q_HEADS * ATTN_HEAD_DIM,
            self.gemv_mode,
            self.int_dot.as_mut(),
        )?;
        self.ops
            .residual_add(&mut self.scratch.hidden, &self.scratch.attn_incr)?;
        Ok(())
    }

    fn attend_prefill_span(
        &mut self,
        state: &mut CudaHybridState,
        slot: u32,
        rows: Range<usize>,
        positions: &[u32],
    ) -> Result<(), CudaDecodeError> {
        let capacity = state.kv().ok_or(missing_kv())?.spec().capacity_tokens() as usize;
        let stride = capacity;
        // Resolve every row's page first: the page table is read-only here and
        // the erase below needs the buffers mutably.
        let (page_tokens, physical) = {
            let kv = state.kv().ok_or(missing_kv())?;
            let page_tokens = usize::try_from(kv.spec().page_tokens()).map_err(|_| {
                CudaDecodeError::InvalidPlan("KV page size overflows usize".to_owned())
            })?;
            let physical = positions
                .iter()
                .map(|&position| {
                    kv.physical_token(position).ok_or_else(|| {
                        CudaDecodeError::InvalidPlan("KV page table lacks a row's page".to_owned())
                    })
                })
                .collect::<Result<Vec<_>, CudaDecodeError>>()?;
            (page_tokens, physical)
        };
        let kv = state.kv_mut().ok_or(missing_kv())?;
        let (table, keys_buffer, values_buffer) = kv
            .layer_paged_mut(slot)
            .ok_or_else(|| CudaDecodeError::InvalidPlan(format!("KV state lacks slot {slot}")))?;
        // Append every row's K/V first. The rows are consecutive positions of
        // this one sequence, so the cache prefix they read is shared and one
        // multi-row attention launch below reads it once instead of once per
        // row; causality is unaffected because row `r` only reads keys at or
        // before its own position.
        for (member, physical) in rows.clone().zip(physical) {
            let cache_keys = keys_buffer
                .as_f16_mut()
                .ok_or_else(|| CudaDecodeError::InvalidPlan("KV cache must be F16".to_owned()))?;
            let cache_values = values_buffer
                .as_f16_mut()
                .ok_or_else(|| CudaDecodeError::InvalidPlan("KV cache must be F16".to_owned()))?;
            let k_member = member_row(
                &self.scratch.k_normed,
                member,
                ATTN_KV_HEADS * ATTN_HEAD_DIM,
            )
            .ok_or_else(|| CudaDecodeError::Driver("k_normed row out of range".to_owned()))?;
            let v_member =
                member_row(&self.scratch.v_raw, member, ATTN_KV_HEADS * ATTN_HEAD_DIM)
                    .ok_or_else(|| CudaDecodeError::Driver("v_raw row out of range".to_owned()))?;
            self.ops.kv_append_f16_views(
                &k_member,
                &v_member,
                cache_keys,
                cache_values,
                physical,
                ATTN_KV_HEADS,
                ATTN_HEAD_DIM,
            )?;
        }

        // The last row's position defines the extent every row reads from.
        let tokens = positions
            .last()
            .and_then(|&position| usize::try_from(position).ok())
            .and_then(|position| position.checked_add(1))
            .ok_or_else(|| {
                CudaDecodeError::Driver("attention token count overflowed".to_owned())
            })?;
        let cache_keys = keys_buffer
            .as_f16()
            .ok_or_else(|| CudaDecodeError::InvalidPlan("KV cache must be F16".to_owned()))?;
        let cache_values = values_buffer
            .as_f16()
            .ok_or_else(|| CudaDecodeError::InvalidPlan("KV cache must be F16".to_owned()))?;
        let scores = self
            .scratch
            .scores
            .as_mut()
            .ok_or_else(|| CudaDecodeError::InvalidPlan("score scratch is unset".to_owned()))?;
        let q_width = ATTN_Q_HEADS * ATTN_HEAD_DIM;
        let elements = |width| rows.start * width..rows.end * width;
        self.ops.attn_score_gqa_paged_views(
            &self.scratch.q_packed.slice(elements(q_width)),
            cache_keys,
            cache_values,
            table,
            page_tokens,
            &self.scratch.q_raw.slice(elements(2 * q_width)),
            &mut scores.as_view_mut(),
            &mut self.scratch.attn_out.slice_mut(elements(q_width)),
            tokens,
            rows.len(),
            stride,
            ATTN_Q_HEADS,
            ATTN_KV_HEADS,
            ATTN_HEAD_DIM,
        )?;
        Ok(())
    }

    /// Batched recurrent (GDN) layer: projections and gates over all members,
    /// then per-member convolution/state kernels on view-sliced rows.
    #[allow(
        clippy::too_many_lines,
        reason = "one batched sequence per llama.cpp-verified host step; splitting it hides the step"
    )]
    fn recurrent_layer_batch(
        &mut self,
        states: &mut BatchStates<'_, '_>,
        layer: usize,
        names: &RecurrentLayerTensorNames,
    ) -> Result<(), CudaDecodeError> {
        let m = self.members;
        gemv_batch(
            &self.weights,
            &names.attn_qkv,
            &self.scratch.normed,
            &mut self.scratch.qkv_mixed,
            m,
            N_EMBD,
            self.gemv_mode,
            self.int_dot.as_mut(),
        )?;
        gemv_batch(
            &self.weights,
            &names.attn_gate,
            &self.scratch.normed,
            &mut self.scratch.z_gate,
            m,
            N_EMBD,
            self.gemv_mode,
            self.int_dot.as_mut(),
        )?;
        gemv_batch(
            &self.weights,
            &names.ssm_beta,
            &self.scratch.normed,
            &mut self.scratch.beta_raw,
            m,
            N_EMBD,
            self.gemv_mode,
            self.int_dot.as_mut(),
        )?;
        gemv_batch(
            &self.weights,
            &names.ssm_alpha,
            &self.scratch.normed,
            &mut self.scratch.alpha_raw,
            m,
            N_EMBD,
            self.gemv_mode,
            self.int_dot.as_mut(),
        )?;
        let dt_bias = f32_slice(&self.weights, &names.ssm_dt_bias)?;
        let ssm_a = f32_slice(&self.weights, &names.ssm_a)?;
        let conv_weight = f32_slice(&self.weights, &names.ssm_conv1d)?;
        let ssm_norm = f32_slice(&self.weights, &names.ssm_norm)?;

        self.ops.gdn_scalar_gate_batch(
            &self.scratch.alpha_raw,
            &self.scratch.beta_raw,
            dt_bias,
            ssm_a,
            &mut self.scratch.decay,
            &mut self.scratch.beta,
            GDN_V_HEADS,
        )?;

        let slot = self.recurrent_slot[layer];
        states.convolve(&self.ops, &mut self.scratch, slot, conv_weight)?;

        // Q/k normalization, mirroring the batch-1 flow exactly: copy each
        // member's conv_out q section [0, K_OFFSET) into gdn_q and k
        // section [K_OFFSET, V_OFFSET) into gdn_k, then l2-normalize those
        // buffers. conv_out itself stays untouched because the state update
        // consumes its full row (silu-activated v channels included).
        states.gather_qk(&self.stream, &mut self.scratch, slot)?;
        // One launch per normalized buffer rather than two per member: these
        // loads were the single largest source of per-step host launches.
        self.ops.l2_norm_heads_batch(
            &mut self.scratch.gdn_q,
            GDN_K_HEADS,
            GDN_HEAD_DIM,
            self.epsilon,
        )?;
        self.ops.l2_norm_heads_batch(
            &mut self.scratch.gdn_k,
            GDN_K_HEADS,
            GDN_HEAD_DIM,
            self.epsilon,
        )?;

        // One batched state-update launch for every member: each member's
        // matrix is a distinct per-request allocation, gathered into a
        // mutable slice of borrows. Unused pointer slots are filled by the
        // kernel wrapper from the scratch pad.
        states.update_recurrent(&self.ops, &mut self.scratch, slot)?;

        self.ops.gdn_gated_norm_batch(
            &self.scratch.state_out,
            &self.scratch.z_gate,
            ssm_norm,
            &mut self.scratch.gated,
            GDN_V_HEADS,
            GDN_HEAD_DIM,
            self.epsilon,
        )?;
        gemv_batch(
            &self.weights,
            &names.ssm_out,
            &self.scratch.gated,
            &mut self.scratch.attn_incr,
            m,
            GDN_INNER,
            self.gemv_mode,
            self.int_dot.as_mut(),
        )?;
        self.ops
            .residual_add(&mut self.scratch.hidden, &self.scratch.attn_incr)?;
        Ok(())
    }

    /// Batched full-attention layer: projections/norms/rope over all members,
    /// then per-member KV append and attention against each member's cache.
    #[allow(
        clippy::too_many_lines,
        reason = "one batched sequence per llama.cpp-verified host step; splitting it hides the step"
    )]
    fn full_attention_layer_batch(
        &mut self,
        states: &mut BatchStates<'_, '_>,
        layer: usize,
        names: &FullAttentionLayerTensorNames,
        positions: &[u32],
    ) -> Result<(), CudaDecodeError> {
        let m = self.members;
        gemv_batch(
            &self.weights,
            &names.q,
            &self.scratch.normed,
            &mut self.scratch.q_raw,
            m,
            N_EMBD,
            self.gemv_mode,
            self.int_dot.as_mut(),
        )?;
        let q_norm = f32_slice(&self.weights, &names.q_norm)?;
        self.ops.q_gate_norm_batch(
            &self.scratch.q_raw,
            q_norm,
            &mut self.scratch.q_packed,
            ATTN_Q_HEADS,
            ATTN_HEAD_DIM,
            self.epsilon,
        )?;
        gemv_batch(
            &self.weights,
            &names.k,
            &self.scratch.normed,
            &mut self.scratch.k_raw,
            m,
            N_EMBD,
            self.gemv_mode,
            self.int_dot.as_mut(),
        )?;
        let k_norm = f32_slice(&self.weights, &names.k_norm)?;
        self.ops.strided_rms_norm_batch(
            &self.scratch.k_raw,
            k_norm,
            &mut self.scratch.k_normed,
            ATTN_KV_HEADS,
            ATTN_HEAD_DIM,
            self.epsilon,
        )?;
        gemv_batch(
            &self.weights,
            &names.v,
            &self.scratch.normed,
            &mut self.scratch.v_raw,
            m,
            N_EMBD,
            self.gemv_mode,
            self.int_dot.as_mut(),
        )?;
        // `rope_neox_batch` takes rotation *pairs*: half the rotating dim
        // count, like the batch-1 host seam computing pairs from rot_dims.
        self.ops.rope_neox_batch(
            &mut self.scratch.q_packed,
            &self.scratch.positions,
            ATTN_Q_HEADS,
            ATTN_HEAD_DIM,
            ATTN_ROT_DIMS / 2,
            ATTN_ROPE_BASE,
        )?;
        self.ops.rope_neox_batch(
            &mut self.scratch.k_normed,
            &self.scratch.positions,
            ATTN_KV_HEADS,
            ATTN_HEAD_DIM,
            ATTN_ROT_DIMS / 2,
            ATTN_ROPE_BASE,
        )?;

        states.attend(&self.ops, &mut self.scratch, self.kv_slot[layer], positions)?;

        gemv_batch(
            &self.weights,
            &names.output,
            &self.scratch.attn_out,
            &mut self.scratch.attn_incr,
            m,
            ATTN_Q_HEADS * ATTN_HEAD_DIM,
            self.gemv_mode,
            self.int_dot.as_mut(),
        )?;
        self.ops
            .residual_add(&mut self.scratch.hidden, &self.scratch.attn_incr)?;
        Ok(())
    }
}

/// Borrow one member's `[row_length]` row of a batch-major slice as a view.
fn member_row(
    slice: &CudaSlice<f32>,
    member: usize,
    row_length: usize,
) -> Option<CudaView<'_, f32>> {
    let start = member.checked_mul(row_length)?;
    let end = start.checked_add(row_length)?;
    slice.try_slice(start..end)
}

/// Mutably borrow one member's `[row_length]` row of a batch-major slice.
fn member_row_mut(
    slice: &mut CudaSlice<f32>,
    member: usize,
    row_length: usize,
) -> Option<CudaViewMut<'_, f32>> {
    let start = member.checked_mul(row_length)?;
    let end = start.checked_add(row_length)?;
    slice.try_slice_mut(start..end)
}

fn validate_wide_prefill_mode(mode: GemvMode, chunk_scan: bool) -> Result<(), CudaDecodeError> {
    if mode != GemvMode::Warp || chunk_scan {
        return Err(CudaDecodeError::InvalidPlan(
            "width-16 prefill requires Warp projections and ordered recurrence".to_owned(),
        ));
    }
    Ok(())
}

fn validate_batch_members(members: usize) -> Result<(), CudaDecodeError> {
    if !(1..=MAX_BATCH_MEMBERS).contains(&members) {
        return Err(CudaDecodeError::InvalidPlan(format!(
            "batched execution requires 1..={MAX_BATCH_MEMBERS} members, got {members}"
        )));
    }
    Ok(())
}

fn validate_token(token: u32, vocab: usize) -> Result<(), CudaDecodeError> {
    if token as usize >= vocab {
        return Err(CudaDecodeError::InvalidPlan(format!(
            "token {token} is outside vocabulary {vocab}"
        )));
    }
    Ok(())
}

fn attention_scratch_elements(
    query_rows: usize,
    capacity: usize,
) -> Result<usize, CudaDecodeError> {
    if capacity == 0 {
        return Err(CudaDecodeError::InvalidPlan(
            "attention requires positive KV capacity".to_owned(),
        ));
    }
    query_rows
        .checked_mul(ATTN_Q_HEADS)
        .and_then(|heads| heads.checked_mul(capacity))
        .ok_or_else(|| CudaDecodeError::InvalidPlan("attention scratch size overflow".to_owned()))
}

#[cfg(test)]
mod preparation_tests {
    use super::*;

    #[test]
    fn accepts_only_kernel_supported_member_counts() {
        for members in [1, 2, 8] {
            assert!(validate_batch_members(members).is_ok());
        }
        for members in [0, 9, usize::MAX] {
            assert!(validate_batch_members(members).is_err());
        }
    }

    #[test]
    fn bounds_attention_scratch_rows_and_stride() {
        assert_eq!(attention_scratch_elements(1, 4).unwrap(), 4 * ATTN_Q_HEADS);
        assert_eq!(
            attention_scratch_elements(1, 4096).unwrap(),
            4096 * ATTN_Q_HEADS
        );
        assert_eq!(
            attention_scratch_elements(8, 4096).unwrap(),
            8 * 4096 * ATTN_Q_HEADS
        );
        assert!(attention_scratch_elements(1, 0).is_err());
        assert!(attention_scratch_elements(8, usize::MAX).is_err());
    }

    #[test]
    fn rejects_malformed_output_rank_before_indexing_dimensions() {
        for shape in [
            vec![],
            vec![N_EMBD as u64],
            vec![N_EMBD as u64, 8, 1],
            vec![N_EMBD as u64, 0],
            vec![N_EMBD as u64, u64::MAX],
            vec![1, 8],
        ] {
            assert!(validate_output_dimensions(&shape).is_err());
        }
        assert_eq!(validate_output_dimensions(&[N_EMBD as u64, 8]).unwrap(), 8);
    }

    #[test]
    fn rejects_malformed_bindings_and_tokens() {
        assert!(
            validate_dimensions("projection", &[N_EMBD as u64, N_FF as u64], &[N_EMBD, N_FF])
                .is_ok()
        );
        assert!(validate_dimensions("projection", &[N_EMBD as u64], &[N_EMBD, N_FF]).is_err());
        assert!(
            validate_dimensions("projection", &[N_FF as u64, N_EMBD as u64], &[N_EMBD, N_FF])
                .is_err()
        );
        assert!(validate_token(7, 8).is_ok());
        assert!(validate_token(8, 8).is_err());
    }
}
