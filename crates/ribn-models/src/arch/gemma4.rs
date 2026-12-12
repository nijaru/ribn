//! Gemma 4 dense causal text architecture: hybrid sliding-window/global attention with `V = K`
//! global KV, KV-sharing tail layers, proportional `RoPE` on global attention, and optional
//! routed `MoE` blocks.

use std::sync::{Arc, OnceLock};

use ribn_core::{
    AttnMeta, BufferRef, DType, DeviceSlice, DeviceTensor, GpuOps, PageId, RankStepPlan, Result,
    RibnError, ScratchSlice, StateLayout, StateSlotId, StateSlotSpec, TensorProvider, TensorView,
    WeightStore,
};

use crate::layers::attention::PagedAttention;
use crate::layers::ffn::{ACTIVATION_DTYPE, GatedActivation, GeGluFfn, SwiGluFfn};
use crate::layers::moe::{MoeBlock, PACKED_DOWN_SUFFIX, PACKED_GATE_UP_SUFFIX};
use crate::layers::norm::RmsNorm;
use crate::layers::rope::{RopeLayer, RopeMode};
use crate::layers::{LayerCtx, WeightBindings, view, view_mut};
use crate::registry::{ModelArchitecture, ModelInstance, ModelPlan, WeightResolver};

/// Checkpoint name prefix for the Gemma 4 text stack.
pub const TEXT_PREFIX: &str = "model.language_model.";
/// Fallback context length when `max_position_embeddings` is absent.
pub const DEFAULT_MAX_POSITION_EMBEDDINGS: u32 = 8192;
/// Default KV block granularity: one 16-token logical block per KV group.
pub const DEFAULT_KV_BLOCK_TOKENS: u32 = 16;

/// Decoder attention flavour selected per layer.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum AttentionKind {
    /// Sliding-window attention over `sliding_window` tokens.
    #[default]
    Sliding,
    /// Full-context attention (Gemma 4 global layers, optional `V = K`).
    Full,
}

impl AttentionKind {
    /// Hugging Face `layer_types` spelling.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Sliding => "sliding_attention",
            Self::Full => "full_attention",
        }
    }

    fn parse(value: &str) -> Result<Self> {
        match value {
            "sliding_attention" => Ok(Self::Sliding),
            "full_attention" => Ok(Self::Full),
            other => Err(RibnError::InvalidConfig(format!(
                "unsupported Gemma 4 layer_type: {other}"
            ))),
        }
    }
}

/// Decoder MLP activation, selected by the checkpoint's `hidden_activation`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum HiddenActivation {
    /// `gelu_pytorch_tanh(gate) * up` (Gemma 4 default).
    #[default]
    GeGlu,
    /// `silu(gate) * up` (`SwiGLU`).
    SwiGl,
}

impl HiddenActivation {
    /// Hugging Face `hidden_activation` spelling.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::GeGlu => "gelu_pytorch_tanh",
            Self::SwiGl => "silu",
        }
    }

    /// Portable gated activation for [`crate::layers`].
    #[must_use]
    pub const fn gated(self) -> GatedActivation {
        match self {
            Self::GeGlu => GatedActivation::GeGlu,
            Self::SwiGl => GatedActivation::SwiGl,
        }
    }

    fn parse(value: &str) -> Result<Self> {
        match value {
            "gelu_pytorch_tanh" | "gelu" => Ok(Self::GeGlu),
            "silu" | "swiGLU" | "swiglu" => Ok(Self::SwiGl),
            other => Err(RibnError::InvalidConfig(format!(
                "unsupported Gemma 4 hidden_activation: {other}"
            ))),
        }
    }
}

/// Per-flavour rotary configuration.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RopeParams {
    /// Frequency base theta.
    pub theta: f32,
    /// Proportional `RoPE` compresses frequencies over the full head width.
    pub proportional: bool,
    /// Fraction of the head that rotates.
    pub partial_rotary_factor: f32,
}

impl Default for RopeParams {
    fn default() -> Self {
        Self {
            theta: 10_000.0,
            proportional: false,
            partial_rotary_factor: 1.0,
        }
    }
}

impl RopeParams {
    /// Rotating channel count for `head_dim`.
    ///
    /// # Errors
    /// Rejects non-positive or over-full partial factors and odd rotary widths.
    pub fn rotary_dim(self, head_dim: u32) -> Result<u32> {
        let factor = f64::from(self.partial_rotary_factor);
        if factor <= 0.0 || factor > 1.0 {
            return Err(RibnError::InvalidConfig(format!(
                "partial_rotary_factor must be in (0, 1], got {}",
                self.partial_rotary_factor
            )));
        }
        let rotary = (f64::from(head_dim) * factor).round();
        if rotary < 2.0 || rotary > f64::from(head_dim) {
            return Err(RibnError::InvalidConfig(format!(
                "partial_rotary_factor {factor} yields invalid rotary_dim {rotary} for head_dim {head_dim}"
            )));
        }
        let rotary = rotary as u32;
        if !rotary.is_multiple_of(2) {
            return Err(RibnError::InvalidConfig(format!(
                "rotary_dim {rotary} must be even for head_dim {head_dim}"
            )));
        }
        Ok(rotary)
    }

    /// Portable rotary layer for `head_dim`.
    ///
    /// # Errors
    /// Propagates [`Self::rotary_dim`] validation failures.
    pub fn rope_layer(self, head_dim: u32) -> Result<RopeLayer> {
        Ok(RopeLayer::new(
            head_dim,
            self.rotary_dim(head_dim)?,
            self.theta,
            if self.proportional {
                RopeMode::Proportional
            } else {
                RopeMode::Standard
            },
            false,
        ))
    }
}

/// Geometry derived for one decoder layer.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Gemma4LayerSpec {
    /// Decoder layer index.
    pub index: usize,
    /// Attention flavour.
    pub kind: AttentionKind,
    /// Per-head channel width for this flavour.
    pub head_dim: u32,
    /// Key/value heads for this flavour.
    pub num_kv_heads: u32,
    /// Rotary configuration for this flavour.
    pub rope: RopeParams,
    /// True when value tensors alias key tensors in the KV slot.
    pub unified_k_as_v: bool,
    /// Layer that owns this layer's KV state.
    pub kv_owner: usize,
    /// True when this layer allocates and writes its own KV state.
    pub is_kv_owner: bool,
    /// Declared state slot, or `None` for KV-sharing tail layers (they reuse the owner's slot).
    pub kv_slot: Option<StateSlotId>,
    /// True when this layer uses a routed `MoE` block instead of a dense gated MLP.
    pub moe: bool,
}

/// Validated Gemma 4 text configuration parsed from a Hugging Face `config.json`.
#[derive(Clone, Debug, PartialEq)]
pub struct Gemma4Config {
    /// Vocabulary size.
    pub vocab_size: usize,
    /// Hidden state width.
    pub hidden_size: usize,
    /// Dense MLP intermediate width.
    pub intermediate_size: usize,
    /// Decoder layer count.
    pub num_hidden_layers: usize,
    /// Query head count.
    pub num_attention_heads: usize,
    /// Key/value heads for sliding attention.
    pub num_key_value_heads: usize,
    /// Key/value heads for global attention when advertised separately.
    pub num_global_key_value_heads: Option<usize>,
    /// Sliding attention head width.
    pub head_dim: u32,
    /// Global attention head width.
    pub global_head_dim: u32,
    /// Sliding-window width for `sliding_attention` layers.
    pub sliding_window: Option<u32>,
    /// RMS normalization epsilon.
    pub rms_norm_eps: f32,
    /// Final logit softcap, when the checkpoint applies one.
    pub final_logit_softcapping: Option<f32>,
    /// Global attention stores `V = K`.
    pub attention_k_eq_v: bool,
    /// Output head aliases the token embedding.
    pub tie_word_embeddings: bool,
    /// Decoder layers use routed `MoE` blocks.
    pub enable_moe_block: bool,
    /// Routed expert count.
    pub num_experts: usize,
    /// Experts selected per token.
    pub top_k_experts: usize,
    /// Per-expert intermediate width.
    pub expert_intermediate_size: usize,
    /// Maximum context length.
    pub max_position_embeddings: u32,
    /// Rotary configuration for sliding attention.
    pub rope_sliding: RopeParams,
    /// Rotary configuration for global attention.
    pub rope_full: RopeParams,
    /// MLP activation.
    pub hidden_activation: HiddenActivation,
    /// Per-layer attention flavours.
    pub layer_types: Vec<AttentionKind>,
    /// Trailing layers that reuse an earlier layer's KV state.
    pub num_kv_shared_layers: usize,
    /// Per-layer-embedding width (`hidden_size_per_layer_input`); zero disables PLE.
    pub hidden_size_per_layer_input: usize,
}

impl Gemma4Config {
    /// Parse a Gemma 4 `config.json`, accepting both flat text configs and the nested
    /// `text_config` object emitted by `Gemma4ForConditionalGeneration`.
    ///
    /// # Errors
    /// Rejects missing or inconsistent geometry, unknown layer types, and impossible KV sharing.
    pub fn from_value(root: &serde_json::Value) -> Result<Self> {
        let src = merge_text_config(root);
        let num_hidden_layers = req_usize(&src, "num_hidden_layers")?;
        if num_hidden_layers == 0 {
            return Err(RibnError::InvalidConfig(
                "num_hidden_layers must be positive".into(),
            ));
        }
        let hidden_size = req_usize(&src, "hidden_size")?;
        let vocab_size = req_usize(&src, "vocab_size")?;
        let intermediate_size = req_usize(&src, "intermediate_size")?;
        let num_attention_heads = req_usize(&src, "num_attention_heads")?;
        let num_key_value_heads =
            opt_usize(&src, "num_key_value_heads")?.unwrap_or(num_attention_heads);
        let num_global_key_value_heads = opt_usize(&src, "num_global_key_value_heads")?;
        if num_attention_heads == 0 || num_key_value_heads == 0 {
            return Err(RibnError::InvalidConfig(
                "attention head counts must be positive".into(),
            ));
        }
        if !num_attention_heads.is_multiple_of(num_key_value_heads) {
            return Err(RibnError::InvalidConfig(format!(
                "num_attention_heads {num_attention_heads} must be divisible by num_key_value_heads {num_key_value_heads}"
            )));
        }
        if let Some(global_kv) = num_global_key_value_heads
            && (!num_attention_heads.is_multiple_of(global_kv) || global_kv == 0)
        {
            return Err(RibnError::InvalidConfig(format!(
                "num_attention_heads {num_attention_heads} must be divisible by num_global_key_value_heads {global_kv}"
            )));
        }

        let head_dim = req_u32(&src, "head_dim")?;
        let global_head_dim = opt_u32(&src, "global_head_dim")?.unwrap_or(head_dim);
        if head_dim == 0
            || global_head_dim == 0
            || !head_dim.is_multiple_of(2)
            || !global_head_dim.is_multiple_of(2)
        {
            return Err(RibnError::InvalidConfig(format!(
                "head_dim {head_dim} and global_head_dim {global_head_dim} must be even and positive"
            )));
        }

        let sliding_window = opt_u32(&src, "sliding_window")?;
        let layer_types = parse_layer_types(&src, num_hidden_layers)?;
        if layer_types.contains(&AttentionKind::Sliding) && sliding_window.is_none() {
            return Err(RibnError::InvalidConfig(
                "sliding_attention layers require sliding_window".into(),
            ));
        }

        let num_kv_shared_layers = opt_usize(&src, "num_kv_shared_layers")?.unwrap_or(0);
        if num_kv_shared_layers >= num_hidden_layers {
            return Err(RibnError::InvalidConfig(format!(
                "num_kv_shared_layers {num_kv_shared_layers} must be below num_hidden_layers {num_hidden_layers}"
            )));
        }

        let (enable_moe_block, num_experts, top_k_experts, expert_intermediate_size) =
            parse_moe(&src, intermediate_size)?;

        let config = Self {
            vocab_size,
            hidden_size,
            intermediate_size,
            num_hidden_layers,
            num_attention_heads,
            num_key_value_heads,
            num_global_key_value_heads,
            head_dim,
            global_head_dim,
            sliding_window,
            rms_norm_eps: opt_f32(&src, "rms_norm_eps")?.unwrap_or(1e-6),
            final_logit_softcapping: opt_f32(&src, "final_logit_softcapping")?,
            attention_k_eq_v: opt_bool(&src, "attention_k_eq_v")?.unwrap_or(false),
            tie_word_embeddings: opt_bool(&src, "tie_word_embeddings")?.unwrap_or(true),
            enable_moe_block,
            num_experts,
            top_k_experts,
            expert_intermediate_size,
            max_position_embeddings: opt_u32(&src, "max_position_embeddings")?
                .unwrap_or(DEFAULT_MAX_POSITION_EMBEDDINGS),
            hidden_activation: lookup(&src, "hidden_activation")
                .and_then(serde_json::Value::as_str)
                .map(HiddenActivation::parse)
                .transpose()?
                .unwrap_or_default(),
            rope_sliding: parse_rope(&src, "sliding_attention")?,
            rope_full: parse_rope(&src, "full_attention")?,
            layer_types,
            num_kv_shared_layers,
            hidden_size_per_layer_input: opt_usize(&src, "hidden_size_per_layer_input")?
                .unwrap_or(0),
        };
        config.layer_specs()?;
        Ok(config)
    }

    /// Per-layer geometry with KV ownership and slot assignment resolved.
    ///
    /// # Errors
    /// Rejects tail layers whose attention flavour has no owner in the KV-owning prefix.
    pub fn layer_specs(&self) -> Result<Vec<Gemma4LayerSpec>> {
        Ok(self.layer_geometry(DType::Bf16)?.0)
    }

    /// Declared [`StateLayout`] plus per-layer geometry.
    ///
    /// Exactly one `StateSlotSpec::KvCache` is declared per KV-*owner* layer; KV-sharing tail
    /// layers reuse their donor's [`StateSlotId`] and contribute zero KV slots.
    ///
    /// # Errors
    /// Propagates geometry and [`StateLayout`] validation failures.
    pub fn state_layout(
        &self,
        kv_block_tokens: u32,
        kv_dtype: DType,
    ) -> Result<(StateLayout, Vec<Gemma4LayerSpec>)> {
        let (specs, slots) = self.layer_geometry(kv_dtype)?;
        Ok((StateLayout::new(slots, kv_block_tokens)?, specs))
    }

    fn layer_geometry(
        &self,
        kv_dtype: DType,
    ) -> Result<(Vec<Gemma4LayerSpec>, Vec<StateSlotSpec>)> {
        let owners = self.num_hidden_layers - self.num_kv_shared_layers;
        let mut specs = Vec::with_capacity(self.num_hidden_layers);
        let mut slots = Vec::new();
        for (index, &kind) in self.layer_types.iter().enumerate() {
            let is_owner = index < owners;
            let kv_owner = if is_owner {
                index
            } else {
                self.layer_types[..owners]
                    .iter()
                    .rposition(|k| *k == kind)
                    .ok_or_else(|| {
                        RibnError::InvalidConfig(format!(
                            "KV-shared layer {index} has no {} owner in the first {owners} layers",
                            kind.as_str()
                        ))
                    })?
            };
            let (head_dim, rope) = match kind {
                AttentionKind::Sliding => (self.head_dim, self.rope_sliding),
                AttentionKind::Full => (self.global_head_dim, self.rope_full),
            };
            rope.rotary_dim(head_dim)?;
            let num_kv_heads = match kind {
                AttentionKind::Sliding => self.num_key_value_heads as u32,
                AttentionKind::Full => {
                    self.num_global_key_value_heads
                        .unwrap_or(self.num_key_value_heads) as u32
                }
            };
            // Gemma 4 unifies `V = K` on global layers only; sliding layers keep separate K and V.
            let unified_k_as_v = self.attention_k_eq_v && kind == AttentionKind::Full;
            let window = match kind {
                AttentionKind::Sliding => self.sliding_window,
                AttentionKind::Full => None,
            };
            // KV owners declare a fresh slot; KV-sharing tails read through their donor's slot so
            // the tail contributes zero additional state.
            let kv_slot = if is_owner {
                let slot = StateSlotId(slots.len() as u16);
                slots.push(StateSlotSpec::KvCache {
                    num_kv_heads,
                    head_dim,
                    dtype: kv_dtype,
                    unified_k_as_v,
                    window,
                    prefix_cacheable: true,
                });
                Some(slot)
            } else {
                specs
                    .get(kv_owner)
                    .and_then(|owner: &Gemma4LayerSpec| owner.kv_slot)
                    .ok_or_else(|| {
                        RibnError::InvalidConfig(format!(
                            "KV-shared layer {index} has no resolvable donor slot"
                        ))
                    })?
                    .into()
            };
            specs.push(Gemma4LayerSpec {
                index,
                kind,
                head_dim,
                num_kv_heads,
                rope,
                unified_k_as_v,
                kv_owner,
                is_kv_owner: is_owner,
                kv_slot,
                moe: self.enable_moe_block,
            });
        }
        Ok((specs, slots))
    }
}

/// Parse the routed-expert block geometry and validate it against the dense MLP width.
///
/// # Errors
/// Rejects an expert block that is enabled without a usable expert count or width.
fn parse_moe(
    src: &serde_json::Value,
    intermediate_size: usize,
) -> Result<(bool, usize, usize, usize)> {
    let enable = opt_bool(src, "enable_moe_block")?.unwrap_or(false);
    let num_experts = opt_usize(src, "num_experts")?.unwrap_or(0);
    let top_k = opt_usize(src, "top_k_experts")?.unwrap_or(0);
    let expert_intermediate =
        opt_usize(src, "expert_intermediate_size")?.unwrap_or(intermediate_size);
    if !enable {
        return Ok((false, 0, 0, expert_intermediate));
    }
    if num_experts == 0 {
        return Err(RibnError::InvalidConfig(
            "enable_moe_block requires num_experts".into(),
        ));
    }
    if top_k == 0 || top_k > num_experts {
        return Err(RibnError::InvalidConfig(format!(
            "top_k_experts {top_k} must be in 1..={num_experts}"
        )));
    }
    if expert_intermediate == 0 {
        return Err(RibnError::InvalidConfig(
            "enable_moe_block requires expert_intermediate_size".into(),
        ));
    }
    Ok((true, num_experts, top_k, expert_intermediate))
}

fn merge_text_config(root: &serde_json::Value) -> serde_json::Value {
    let mut merged = root.as_object().cloned().unwrap_or_default();
    if let Some(text) = root
        .get("text_config")
        .and_then(serde_json::Value::as_object)
    {
        for (key, value) in text {
            merged.insert(key.clone(), value.clone());
        }
    }
    serde_json::Value::Object(merged)
}

fn lookup<'a>(src: &'a serde_json::Value, key: &str) -> Option<&'a serde_json::Value> {
    src.get(key).filter(|v| !v.is_null())
}

fn req_usize(src: &serde_json::Value, key: &str) -> Result<usize> {
    opt_usize(src, key)?
        .ok_or_else(|| RibnError::InvalidConfig(format!("missing required Gemma 4 field: {key}")))
}

fn opt_usize(src: &serde_json::Value, key: &str) -> Result<Option<usize>> {
    match lookup(src, key) {
        None => Ok(None),
        Some(value) => match value.as_u64() {
            Some(v) => usize::try_from(v)
                .map(Some)
                .map_err(|_| RibnError::InvalidConfig(format!("field {key} out of range"))),
            None => Err(RibnError::InvalidConfig(format!(
                "field {key} must be a non-negative integer"
            ))),
        },
    }
}

fn req_u32(src: &serde_json::Value, key: &str) -> Result<u32> {
    opt_u32(src, key)?
        .ok_or_else(|| RibnError::InvalidConfig(format!("missing required Gemma 4 field: {key}")))
}

fn opt_u32(src: &serde_json::Value, key: &str) -> Result<Option<u32>> {
    match lookup(src, key) {
        None => Ok(None),
        Some(value) => match value.as_u64() {
            Some(v) if u32::try_from(v).is_ok() => Ok(Some(v as u32)),
            _ => Err(RibnError::InvalidConfig(format!(
                "field {key} must be a u32 integer"
            ))),
        },
    }
}

fn opt_bool(src: &serde_json::Value, key: &str) -> Result<Option<bool>> {
    match lookup(src, key) {
        None => Ok(None),
        Some(value) => value
            .as_bool()
            .map(Some)
            .ok_or_else(|| RibnError::InvalidConfig(format!("field {key} must be a boolean"))),
    }
}

fn opt_f32(src: &serde_json::Value, key: &str) -> Result<Option<f32>> {
    match lookup(src, key) {
        None => Ok(None),
        Some(value) => {
            let v = value
                .as_f64()
                .ok_or_else(|| RibnError::InvalidConfig(format!("field {key} must be a number")))?;
            let v = v as f32;
            if !v.is_finite() {
                return Err(RibnError::InvalidConfig(format!(
                    "field {key} must be finite"
                )));
            }
            Ok(Some(v))
        }
    }
}

fn parse_layer_types(
    src: &serde_json::Value,
    num_hidden_layers: usize,
) -> Result<Vec<AttentionKind>> {
    let Some(types) = lookup(src, "layer_types").and_then(serde_json::Value::as_array) else {
        return Ok(vec![AttentionKind::Full; num_hidden_layers]);
    };
    if types.len() != num_hidden_layers {
        return Err(RibnError::InvalidConfig(format!(
            "layer_types has {} entries but num_hidden_layers is {num_hidden_layers}",
            types.len()
        )));
    }
    types
        .iter()
        .map(|v| {
            v.as_str()
                .ok_or_else(|| {
                    RibnError::InvalidConfig("layer_types entries must be strings".into())
                })
                .and_then(AttentionKind::parse)
        })
        .collect()
}

fn parse_rope(src: &serde_json::Value, kind: &str) -> Result<RopeParams> {
    let Some(rope) = lookup(src, "rope_parameters") else {
        return Ok(RopeParams::default());
    };
    let scoped = rope.get(kind);
    let params = scoped.filter(|v| v.is_object()).unwrap_or(rope);
    let theta = params
        .get("rope_theta")
        .and_then(serde_json::Value::as_f64)
        .map_or(10_000.0, |v| v as f32);
    if !theta.is_finite() || theta <= 0.0 {
        return Err(RibnError::InvalidConfig(format!(
            "rope_theta for {kind} must be finite and positive"
        )));
    }
    let rope_type = params
        .get("rope_type")
        .and_then(serde_json::Value::as_str)
        .unwrap_or("default");
    let proportional = match rope_type {
        "default" => false,
        "proportional" => true,
        other => {
            return Err(RibnError::InvalidConfig(format!(
                "unsupported rope_type for {kind}: {other}"
            )));
        }
    };
    let partial_rotary_factor = params
        .get("partial_rotary_factor")
        .and_then(serde_json::Value::as_f64)
        .map_or(1.0, |v| v as f32);
    Ok(RopeParams {
        theta,
        proportional,
        partial_rotary_factor,
    })
}
/// Expected checkpoint tensors for a validated configuration, as `(name, shape)` pairs.
///
/// This is the *checkpoint* inventory: routed experts appear unpacked, exactly as safetensors
/// stores them. [`Gemma4Instance::weight_names`] is the *bound* inventory and uses the stacked
/// expert tensors `layers::moe::pack_experts` produces at load time.
#[must_use]
pub fn expected_tensors(
    config: &Gemma4Config,
    specs: &[Gemma4LayerSpec],
) -> Vec<(String, Vec<usize>)> {
    let hidden = config.hidden_size;
    let heads = config.num_attention_heads;
    let mut out = vec![
        (
            format!("{TEXT_PREFIX}embed_tokens.weight"),
            vec![config.vocab_size, hidden],
        ),
        (format!("{TEXT_PREFIX}norm.weight"), vec![hidden]),
    ];
    if !config.tie_word_embeddings {
        out.push((
            format!("{TEXT_PREFIX}lm_head.weight"),
            vec![config.vocab_size, hidden],
        ));
    }
    let ple = config.hidden_size_per_layer_input;
    out.extend(ple_global_tensors(config, hidden));
    for spec in specs {
        let prefix = format!("{TEXT_PREFIX}layers.{index}.", index = spec.index);
        let head_dim = spec.head_dim as usize;
        let q_dim = heads * head_dim;
        let kv_dim = spec.num_kv_heads as usize * head_dim;
        out.push((format!("{prefix}input_layernorm.weight"), vec![hidden]));
        out.push((format!("{prefix}self_attn.q_norm.weight"), vec![head_dim]));
        out.push((
            format!("{prefix}post_attention_layernorm.weight"),
            vec![hidden],
        ));
        out.push((
            format!("{prefix}pre_feedforward_layernorm.weight"),
            vec![hidden],
        ));
        out.push((
            format!("{prefix}post_feedforward_layernorm.weight"),
            vec![hidden],
        ));
        if ple > 0 {
            push_ple_layer_tensors(&mut out, &prefix, ple, hidden);
        }
        out.push((format!("{prefix}layer_scalar"), vec![1]));
        out.push((
            format!("{prefix}self_attn.q_proj.weight"),
            vec![q_dim, hidden],
        ));
        out.push((
            format!("{prefix}self_attn.o_proj.weight"),
            vec![hidden, q_dim],
        ));
        if spec.is_kv_owner {
            out.push((format!("{prefix}self_attn.k_norm.weight"), vec![head_dim]));
            out.push((
                format!("{prefix}self_attn.k_proj.weight"),
                vec![kv_dim, hidden],
            ));
            if !spec.unified_k_as_v {
                out.push((
                    format!("{prefix}self_attn.v_proj.weight"),
                    vec![kv_dim, hidden],
                ));
            }
        }
        if spec.moe {
            // Checkpoints store experts unpacked; `layers::moe::pack_experts` stacks them into the
            // tensors `Gemma4Instance` binds.
            out.push((
                format!("{prefix}mlp.router.weight"),
                vec![config.num_experts, hidden],
            ));
            for expert in 0..config.num_experts {
                let base = format!("{prefix}mlp.experts.{expert}");
                out.push((
                    format!("{base}.gate_proj.weight"),
                    vec![config.expert_intermediate_size, hidden],
                ));
                out.push((
                    format!("{base}.up_proj.weight"),
                    vec![config.expert_intermediate_size, hidden],
                ));
                out.push((
                    format!("{base}.down_proj.weight"),
                    vec![hidden, config.expert_intermediate_size],
                ));
            }
        } else {
            out.push((
                format!("{prefix}mlp.gate_proj.weight"),
                vec![config.intermediate_size, hidden],
            ));
            out.push((
                format!("{prefix}mlp.up_proj.weight"),
                vec![config.intermediate_size, hidden],
            ));
            out.push((
                format!("{prefix}mlp.down_proj.weight"),
                vec![hidden, config.intermediate_size],
            ));
        }
    }
    out
}

/// Global per-layer-embedding tensors (empty when PLE is disabled).
fn ple_global_tensors(config: &Gemma4Config, hidden: usize) -> Vec<(String, Vec<usize>)> {
    let ple = config.hidden_size_per_layer_input;
    if ple == 0 {
        return Vec::new();
    }
    let packed = ple * config.num_hidden_layers;
    vec![
        (
            format!("{TEXT_PREFIX}embed_tokens_per_layer.weight"),
            vec![config.vocab_size, packed],
        ),
        (
            format!("{TEXT_PREFIX}per_layer_model_projection.weight"),
            vec![packed, hidden],
        ),
        (
            format!("{TEXT_PREFIX}per_layer_projection_norm.weight"),
            vec![ple],
        ),
    ]
}

/// Per-layer PLE tensors for one decoder layer.
fn push_ple_layer_tensors(
    out: &mut Vec<(String, Vec<usize>)>,
    prefix: &str,
    ple: usize,
    hidden: usize,
) {
    out.push((
        format!("{prefix}per_layer_input_gate.weight"),
        vec![ple, hidden],
    ));
    out.push((
        format!("{prefix}per_layer_projection.weight"),
        vec![hidden, ple],
    ));
    out.push((
        format!("{prefix}post_per_layer_input_norm.weight"),
        vec![hidden],
    ));
}

/// Per-layer runtime descriptors with checkpoint tensor names pre-resolved so `forward_step`
/// performs no string formatting.
struct LayerRuntime {
    spec: Gemma4LayerSpec,
    rope: RopeLayer,
    attention: PagedAttention,
    input_norm: RmsNorm,
    q_norm: RmsNorm,
    k_norm: Option<RmsNorm>,
    post_attn_norm: RmsNorm,
    pre_ffn_norm: RmsNorm,
    post_ffn_norm: RmsNorm,
    q_proj: String,
    k_proj: Option<String>,
    v_proj: Option<String>,
    o_proj: String,
    ffn: FfnRuntime,
    ple: Option<PleBlock>,
    scalar_name: String,
}

/// Per-layer-embedding block: gate/projection weights, post-norm, layer scalar.
#[derive(Clone, Debug, PartialEq)]
struct PleBlock {
    gate: String,
    projection: String,
    post_norm: RmsNorm,
}

/// Feed-forward choice for one layer.
enum FfnRuntime {
    DenseGeGlu(GeGluFfn),
    DenseSwiGlu(SwiGluFfn),
    Moe(MoeBlock),
}

/// Instantiated Gemma 4 decoder over any zero-alloc [`ribn_core::GpuOps`] backend.
pub struct Gemma4Instance {
    config: Gemma4Config,
    specs: Vec<Gemma4LayerSpec>,
    layers: Vec<LayerRuntime>,
    state_layout: StateLayout,
    /// Number of KV groups; the scheduler flattens one page per group per logical block.
    num_kv_groups: usize,
    /// Physical pages per logical block for each KV group (a group whose block
    /// footprint exceeds one page spans several pages per block).
    kv_group_pages: Vec<usize>,
    /// KV group index of every declared state slot.
    group_of_slot: Vec<usize>,
    embed_name: String,
    ple_embed_name: String,
    ple_model_projection_name: String,
    ple_projection_norm_name: String,
    /// Host-decoded per-layer scalars (1.0 until `build` fills them from the store).
    layer_scalars: Vec<f32>,
    final_norm: RmsNorm,
    lm_head_name: String,
    max_q_width: usize,
    max_kv_width: usize,
    bound: OnceLock<WeightBindings>,
}

/// Decode the single host scalar of a stored `[1]` tensor (bf16 or f32).
fn stored_scalar(stored: &ribn_core::StoredWeight) -> Result<f32> {
    let truncated =
        || RibnError::InvalidArgument(format!("scalar tensor {} is truncated", stored.name));
    match stored.format {
        ribn_core::WeightFormat::Dense(ribn_core::DType::Fp32) => stored
            .data
            .get(..4)
            .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
            .ok_or_else(truncated),
        ribn_core::WeightFormat::Dense(ribn_core::DType::Bf16) => stored
            .data
            .get(..2)
            .map(|b| f32::from_bits(u32::from(u16::from_le_bytes([b[0], b[1]])) << 16))
            .ok_or_else(truncated),
        format => Err(RibnError::InvalidArgument(format!(
            "layer scalar {} has unsupported format {format:?}",
            stored.name
        ))),
    }
}

impl Gemma4Instance {
    /// Instantiate one decoder layer's composable blocks from its spec.
    ///
    /// # Errors
    /// Propagates attention geometry and `RoPE` validation failures.
    fn build_layer(spec: &Gemma4LayerSpec, config: &Gemma4Config) -> Result<LayerRuntime> {
        let prefix = format!("{TEXT_PREFIX}layers.{index}.", index = spec.index);
        let eps = config.rms_norm_eps;
        let ffn = if spec.moe {
            FfnRuntime::Moe(MoeBlock::new(
                format!("{prefix}mlp.router.weight"),
                format!("{prefix}{PACKED_GATE_UP_SUFFIX}"),
                format!("{prefix}{PACKED_DOWN_SUFFIX}"),
                config.num_experts as u32,
                config.top_k_experts as u32,
                config.hidden_activation.gated(),
            )?)
        } else if config.hidden_activation == HiddenActivation::SwiGl {
            FfnRuntime::DenseSwiGlu(SwiGluFfn::new(
                format!("{prefix}mlp.gate_proj.weight"),
                format!("{prefix}mlp.up_proj.weight"),
                format!("{prefix}mlp.down_proj.weight"),
            ))
        } else {
            FfnRuntime::DenseGeGlu(GeGluFfn::new(
                format!("{prefix}mlp.gate_proj.weight"),
                format!("{prefix}mlp.up_proj.weight"),
                format!("{prefix}mlp.down_proj.weight"),
            ))
        };
        let window = (spec.kind == AttentionKind::Sliding)
            .then_some(config.sliding_window)
            .flatten();
        let attention = PagedAttention::new(
            config.num_attention_heads as u32,
            spec.num_kv_heads,
            spec.head_dim,
            1.0, // Gemma 4 pinned path: unscaled scores (per-head q/k RMS norms bound them).
            window,
            spec.unified_k_as_v,
            spec.kv_slot.ok_or_else(|| {
                RibnError::InvalidConfig(format!("layer {} declares no KV slot", spec.index))
            })?,
        )?;
        Ok(LayerRuntime {
            spec: *spec,
            rope: spec.rope.rope_layer(spec.head_dim)?,
            attention,
            input_norm: RmsNorm::new(format!("{prefix}input_layernorm.weight"), eps),
            q_norm: RmsNorm::new(format!("{prefix}self_attn.q_norm.weight"), eps),
            k_norm: spec
                .is_kv_owner
                .then(|| RmsNorm::new(format!("{prefix}self_attn.k_norm.weight"), eps)),
            post_attn_norm: RmsNorm::new(format!("{prefix}post_attention_layernorm.weight"), eps),
            pre_ffn_norm: RmsNorm::new(format!("{prefix}pre_feedforward_layernorm.weight"), eps),
            post_ffn_norm: RmsNorm::new(format!("{prefix}post_feedforward_layernorm.weight"), eps),
            q_proj: format!("{prefix}self_attn.q_proj.weight"),
            k_proj: spec
                .is_kv_owner
                .then(|| format!("{prefix}self_attn.k_proj.weight")),
            v_proj: match (spec.is_kv_owner, spec.unified_k_as_v) {
                (true, false) => Some(format!("{prefix}self_attn.v_proj.weight")),
                _ => None,
            },
            o_proj: format!("{prefix}self_attn.o_proj.weight"),
            ple: (config.hidden_size_per_layer_input > 0).then(|| PleBlock {
                gate: format!("{prefix}per_layer_input_gate.weight"),
                projection: format!("{prefix}per_layer_projection.weight"),
                post_norm: RmsNorm::new(format!("{prefix}post_per_layer_input_norm.weight"), eps),
            }),
            scalar_name: format!("{prefix}layer_scalar"),
            ffn,
        })
    }

    /// Build a decoder from validated configuration and its declared state layout.
    ///
    /// # Errors
    /// Rejects layouts whose slot count disagrees with the KV-owner layer count, and impossible
    /// `MoE` blocks.
    pub fn new(config: Gemma4Config, state_layout: StateLayout) -> Result<Self> {
        let specs = config.layer_specs()?;
        let owners = specs.iter().filter(|s| s.is_kv_owner).count();
        if owners != state_layout.slots.len() {
            return Err(RibnError::InvalidConfig(format!(
                "state layout declares {} KV slots but {owners} layers own KV state",
                state_layout.slots.len()
            )));
        }
        let groups = state_layout.kv_groups(ribn_core::PAGE_SIZE_64K);
        let mut group_of_slot = vec![0usize; state_layout.slots.len()];
        for (group_idx, group) in groups.iter().enumerate() {
            for &slot in &group.slots {
                group_of_slot[usize::from(slot.0)] = group_idx;
            }
        }

        let mut max_q_width = 0usize;
        let mut max_kv_width = 0usize;
        let mut layers = Vec::with_capacity(specs.len());
        for spec in &specs {
            let head_dim = spec.head_dim as usize;
            max_q_width = max_q_width.max(config.num_attention_heads * head_dim);
            max_kv_width = max_kv_width.max(spec.num_kv_heads as usize * head_dim);
            layers.push(Self::build_layer(spec, &config)?);
        }

        let final_norm = RmsNorm::new(format!("{TEXT_PREFIX}norm.weight"), config.rms_norm_eps);
        let embed_name = format!("{TEXT_PREFIX}embed_tokens.weight");
        let lm_head_name = if config.tie_word_embeddings {
            embed_name.clone()
        } else {
            format!("{TEXT_PREFIX}lm_head.weight")
        };
        let num_layers = specs.len();
        Ok(Self {
            config,
            specs,
            layers,
            state_layout,
            num_kv_groups: groups.len(),
            kv_group_pages: groups.iter().map(|g| g.pages_per_block).collect(),
            group_of_slot,
            embed_name,
            ple_embed_name: format!("{TEXT_PREFIX}embed_tokens_per_layer.weight"),
            ple_model_projection_name: format!("{TEXT_PREFIX}per_layer_model_projection.weight"),
            ple_projection_norm_name: format!("{TEXT_PREFIX}per_layer_projection_norm.weight"),
            layer_scalars: vec![1.0; num_layers],
            final_norm,
            lm_head_name,
            max_q_width,
            max_kv_width,
            bound: OnceLock::new(),
        })
    }

    /// Parsed configuration.
    #[must_use]
    pub const fn config(&self) -> &Gemma4Config {
        &self.config
    }

    /// Per-layer geometry with KV ownership resolved.
    #[must_use]
    pub fn layer_specs(&self) -> &[Gemma4LayerSpec] {
        &self.specs
    }

    /// Every checkpoint tensor this instance executes, sorted and deduplicated.
    #[must_use]
    pub fn weight_names(&self) -> Vec<String> {
        let mut names = vec![
            self.embed_name.clone(),
            self.final_norm.weight_name().to_owned(),
            self.lm_head_name.clone(),
        ];
        if self.config.hidden_size_per_layer_input > 0 {
            names.push(self.ple_embed_name.clone());
            names.push(self.ple_model_projection_name.clone());
            names.push(self.ple_projection_norm_name.clone());
        }
        for layer in &self.layers {
            names.push(layer.input_norm.weight_name().to_owned());
            names.push(layer.q_norm.weight_name().to_owned());
            names.push(layer.post_attn_norm.weight_name().to_owned());
            names.push(layer.pre_ffn_norm.weight_name().to_owned());
            names.push(layer.post_ffn_norm.weight_name().to_owned());
            names.push(layer.q_proj.clone());
            names.push(layer.o_proj.clone());
            if let Some(k) = &layer.k_norm {
                names.push(k.weight_name().to_owned());
            }
            if let Some(k) = &layer.k_proj {
                names.push(k.clone());
            }
            if let Some(v) = &layer.v_proj {
                names.push(v.clone());
            }
            if let Some(ple) = &layer.ple {
                names.push(ple.gate.clone());
                names.push(ple.projection.clone());
                names.push(ple.post_norm.weight_name().to_owned());
                names.push(layer.scalar_name.clone());
            }
            match &layer.ffn {
                FfnRuntime::DenseGeGlu(f) => {
                    names.extend(f.weight_names().into_iter().map(str::to_owned));
                }
                FfnRuntime::DenseSwiGlu(f) => {
                    names.extend(f.weight_names().into_iter().map(str::to_owned));
                }
                FfnRuntime::Moe(f) => {
                    names.extend(f.weight_names().into_iter().map(str::to_owned));
                }
            }
        }
        names.sort_unstable();
        names.dedup();
        names
    }

    /// Attention geometry for one layer, reading through its KV donor's slot.
    ///
    /// # Errors
    /// Rejects unknown layers and layers without a resolvable KV slot.
    pub fn attention_for(&self, index: usize) -> Result<PagedAttention> {
        let spec = *self
            .specs
            .get(index)
            .ok_or_else(|| RibnError::InvalidArgument(format!("layer {index} out of range")))?;
        let slot = spec.kv_slot.ok_or_else(|| {
            RibnError::InvalidConfig(format!("layer {index} declares no KV slot"))
        })?;
        let window = (spec.kind == AttentionKind::Sliding)
            .then_some(self.config.sliding_window)
            .flatten();
        PagedAttention::new(
            self.config.num_attention_heads as u32,
            spec.num_kv_heads,
            spec.head_dim,
            1.0,
            window,
            spec.unified_k_as_v,
            slot,
        )
    }
}
/// Validate a checkpoint inventory against the architecture's expected tensors.
fn check_inventory(
    expected: &[(String, Vec<usize>)],
    found: impl Fn(&str) -> Option<Vec<usize>>,
) -> Result<()> {
    for (name, shape) in expected {
        match found(name) {
            None => return Err(RibnError::NotFound(format!("missing tensor: {name}"))),
            Some(actual) if actual != *shape => {
                return Err(RibnError::TensorFormat(format!(
                    "tensor {name} has shape {actual:?}, expected {shape:?}"
                )));
            }
            Some(_) => {}
        }
    }
    Ok(())
}

/// Built-in Gemma 4 architecture factory.
///
/// Registers both the conditional-generation and causal-LM `architectures` spellings; the text
/// stack is identical, media processing stays outside the autoregressive loop.
#[derive(Clone, Debug)]
pub struct Gemma4Architecture {
    kv_block_tokens: u32,
    kv_dtype: DType,
}

impl Default for Gemma4Architecture {
    fn default() -> Self {
        Self {
            kv_block_tokens: DEFAULT_KV_BLOCK_TOKENS,
            kv_dtype: DType::Bf16,
        }
    }
}

impl Gemma4Architecture {
    /// Build an architecture declaring `kv_block_tokens`-token logical KV blocks.
    ///
    /// # Errors
    /// Rejects a zero block granularity.
    pub fn new(kv_block_tokens: u32) -> Result<Self> {
        if kv_block_tokens == 0 {
            return Err(RibnError::InvalidConfig(
                "kv_block_tokens must be positive".into(),
            ));
        }
        Ok(Self {
            kv_block_tokens,
            ..Self::default()
        })
    }

    /// Override the KV cache element type.
    #[must_use]
    pub const fn with_kv_dtype(mut self, kv_dtype: DType) -> Self {
        self.kv_dtype = kv_dtype;
        self
    }

    /// Logical KV block granularity.
    #[must_use]
    pub const fn kv_block_tokens(&self) -> u32 {
        self.kv_block_tokens
    }

    /// KV cache element type.
    #[must_use]
    pub const fn kv_dtype(&self) -> DType {
        self.kv_dtype
    }
}

mod preparation;
pub use preparation::{GpuBackend, PreparedModel};

struct Inspection {
    plan: ModelPlan,
    config: Gemma4Config,
    expected: Vec<(String, Vec<usize>)>,
}

impl Gemma4Architecture {
    fn inspect_checkpoint(
        &self,
        cfg: &serde_json::Value,
        provider: &dyn TensorProvider,
    ) -> Result<Inspection> {
        let config = Gemma4Config::from_value(cfg)?;
        let (state_layout, specs) = config.state_layout(self.kv_block_tokens, self.kv_dtype)?;
        let expected = expected_tensors(&config, &specs);
        let metas = provider.list_tensors();
        check_inventory(&expected, |name| {
            metas
                .iter()
                .find(|meta| meta.name == name)
                .map(|meta| meta.shape.clone())
        })?;
        let plan = ModelPlan {
            arch_name: "Gemma4ForConditionalGeneration".to_owned(),
            vocab_size: config.vocab_size,
            hidden_size: config.hidden_size,
            max_position_embeddings: config.max_position_embeddings,
            state_layout,
            config: cfg.clone(),
        };
        Ok(Inspection {
            plan,
            config,
            expected,
        })
    }
}

impl ModelArchitecture for Gemma4Architecture {
    fn arch_names(&self) -> &'static [&'static str] {
        &["Gemma4ForConditionalGeneration", "Gemma4ForCausalLM"]
    }

    fn inspect(&self, cfg: &serde_json::Value, provider: &dyn TensorProvider) -> Result<ModelPlan> {
        Ok(self.inspect_checkpoint(cfg, provider)?.plan)
    }

    fn build(&self, plan: &ModelPlan, store: Arc<WeightStore>) -> Result<Box<dyn ModelInstance>> {
        let config = Gemma4Config::from_value(&plan.config)?;
        let specs = config.layer_specs()?;
        let expected = expected_tensors(&config, &specs);
        check_inventory(&expected, |name| store.get(name).map(|w| w.shape.clone()))?;
        let mut instance = Gemma4Instance::new(config, plan.state_layout.clone())?;
        for (index, layer) in instance.layers.iter().enumerate() {
            let stored = store.get(&layer.scalar_name).ok_or_else(|| {
                RibnError::NotFound(format!("missing layer scalar: {}", layer.scalar_name))
            })?;
            instance.layer_scalars[index] = stored_scalar(stored)?;
        }
        Ok(Box::new(instance))
    }
}

/// Per-sequence page tables, de-interleaved into one table per KV group.
type GroupedPages = Vec<Vec<PageId>>;

/// Host-side descriptors for one step: which tokens run, where they sit, and which pages they read.
///
/// These describe device page ownership; they are never activation memory and stay out of the
/// scratch arena.
struct StepDescriptors {
    rows: usize,
    tokens: Vec<u32>,
    positions: Vec<u32>,
    seq_indices: Vec<u32>,
    /// `[sequence index][KV group index]`.
    tables: Vec<GroupedPages>,
}

/// Scratch activation buffers reused by every layer of one step.
struct StepBuffers {
    ids: ScratchSlice,
    positions: ScratchSlice,
    hidden: ScratchSlice,
    tmp: ScratchSlice,
    ffn: ScratchSlice,
    /// Reusable dense FFN gate/up buffers `[rows, intermediate]` (reused across all layers).
    ffn_gate: Option<ScratchSlice>,
    ffn_up: Option<ScratchSlice>,
    q: ScratchSlice,
    attn: ScratchSlice,
    k: ScratchSlice,
    v: ScratchSlice,
    logits: ScratchSlice,
    /// Compact gather target for the `lm_head`: `[emitting_rows, hidden]`.
    emit_hidden: ScratchSlice,
    /// Packed per-layer identity embeddings `[rows, layers*ple]` (PLE only).
    ple_identity: Option<ScratchSlice>,
    /// Packed per-layer model projection `[rows, layers*ple]` (PLE only).
    ple_projection: Option<ScratchSlice>,
    /// Per-layer combine/gate workspace `[rows, ple]` (PLE only).
    ple_a: Option<ScratchSlice>,
    ple_b: Option<ScratchSlice>,
    /// Host-filled ones `[max_head_dim]` for scale-free V normalization.
    ones: ScratchSlice,
}

impl Gemma4Instance {
    /// Flatten the ragged step into token, position, and page-table descriptors.
    ///
    /// # Errors
    /// Rejects page tables that are not a whole number of KV groups, or that do not cover the
    /// positions a sequence reaches.
    fn build_descriptors(&self, plan: &RankStepPlan) -> Result<StepDescriptors> {
        let rows = plan.total_tokens();
        let groups = self.num_kv_groups.max(1);
        let block_tokens = self.state_layout.kv_block_tokens;
        let mut tokens = Vec::with_capacity(rows);
        let mut positions = Vec::with_capacity(rows);
        let mut seq_indices = Vec::with_capacity(rows);
        let mut tables = Vec::with_capacity(plan.seqs.len());
        for (seq_idx, seq) in plan.seqs.iter().enumerate() {
            let flat = seq.kv_page_tables.as_slice();
            // The scheduler flattens pages per logical block as
            // [group0 pages, group1 pages, ...]; groups whose block footprint
            // exceeds one page contribute several pages per block.
            let total_ppb: usize = self.kv_group_pages.iter().sum();
            let (blocks, per_seq) = if total_ppb == 0 {
                (0, vec![Vec::new(); groups])
            } else {
                if !flat.len().is_multiple_of(total_ppb) {
                    return Err(RibnError::InvalidArgument(format!(
                        "sequence {} page table holds {} pages, not a multiple of {total_ppb} pages per logical block",
                        seq.req_id,
                        flat.len()
                    )));
                }
                let blocks = flat.len() / total_ppb;
                let mut offsets = Vec::with_capacity(groups);
                let mut acc = 0usize;
                for &ppb in &self.kv_group_pages {
                    offsets.push(acc);
                    acc += ppb;
                }
                // One table entry per logical block: the group's first page for
                // that block. Remaining pages of a multi-page group block are
                // reached by byte-offset overflow within the contiguous run.
                let per_seq = (0..groups)
                    .map(|g| {
                        (0..blocks)
                            .map(|b| flat[b * total_ppb + offsets[g]])
                            .collect()
                    })
                    .collect();
                (blocks, per_seq)
            };
            let last_pos = seq
                .position_offset
                .saturating_add(seq.token_ids.len().saturating_sub(1) as u32);
            if blocks > 0 && last_pos / block_tokens >= u32::try_from(blocks).unwrap_or(u32::MAX) {
                return Err(RibnError::InvalidArgument(format!(
                    "sequence {} reaches position {last_pos} but only {blocks} KV blocks are mapped",
                    seq.req_id
                )));
            }
            tables.push(per_seq);
            for (offset, &token) in seq.token_ids.iter().enumerate() {
                tokens.push(token);
                positions.push(seq.position_offset + offset as u32);
                seq_indices.push(seq_idx as u32);
            }
        }
        Ok(StepDescriptors {
            rows,
            tokens,
            positions,
            seq_indices,
            tables,
        })
    }

    // Run the same allocation sequence against the real arena or a counting cursor.
    fn alloc_buffers(
        &self,
        rows: usize,
        emit: usize,
        mut alloc: impl FnMut(usize) -> Result<ScratchSlice>,
    ) -> Result<StepBuffers> {
        let bytes = |n: usize, width: usize| {
            n.checked_mul(width)
                .and_then(|v| v.checked_mul(ACTIVATION_DTYPE.byte_size()))
                .ok_or_else(|| RibnError::OutOfMemory("Gemma step scratch overflow".into()))
        };
        let hidden = self.config.hidden_size;
        let has_dense_ffn = self.layers.iter().any(|l| {
            matches!(
                l.ffn,
                FfnRuntime::DenseGeGlu(_) | FfnRuntime::DenseSwiGlu(_)
            )
        });
        let inter = self.config.intermediate_size;
        let ple = self.config.hidden_size_per_layer_input;
        let packed = ple
            .checked_mul(self.layers.len())
            .ok_or_else(|| RibnError::OutOfMemory("PLE width overflow".into()))?;
        let max_head_dim = self
            .specs
            .iter()
            .map(|spec| spec.head_dim as usize)
            .max()
            .unwrap_or(0);
        let inputs = rows
            .checked_mul(size_of::<u32>())
            .ok_or_else(|| RibnError::OutOfMemory("step inputs overflow".into()))?;
        Ok(StepBuffers {
            hidden: alloc(bytes(rows, hidden)?)?,
            tmp: alloc(bytes(rows, hidden)?)?,
            ffn: alloc(bytes(rows, hidden)?)?,
            ffn_gate: has_dense_ffn
                .then(|| alloc(bytes(rows, inter)?))
                .transpose()?,
            ffn_up: has_dense_ffn
                .then(|| alloc(bytes(rows, inter)?))
                .transpose()?,
            q: alloc(bytes(rows, self.max_q_width)?)?,
            attn: alloc(bytes(rows, self.max_q_width)?)?,
            k: alloc(bytes(rows, self.max_kv_width)?)?,
            v: alloc(bytes(rows, self.max_kv_width)?)?,
            logits: alloc(bytes(emit, self.config.vocab_size)?)?,
            emit_hidden: alloc(bytes(emit, hidden)?)?,
            ple_identity: (ple > 0).then(|| alloc(bytes(rows, packed)?)).transpose()?,
            ple_projection: (ple > 0).then(|| alloc(bytes(rows, packed)?)).transpose()?,
            ple_a: (ple > 0).then(|| alloc(bytes(rows, ple)?)).transpose()?,
            ple_b: (ple > 0).then(|| alloc(bytes(rows, ple)?)).transpose()?,
            ones: alloc(bytes(1, max_head_dim)?)?,
            ids: alloc(inputs)?,
            positions: alloc(inputs)?,
        })
    }

    /// Stage token ids and absolute positions into scratch as device `u32` slices.
    ///
    /// # Errors
    /// Propagates scratch exhaustion.
    fn write_inputs(
        ops: &mut dyn GpuOps,
        desc: &StepDescriptors,
        buffers: &StepBuffers,
    ) -> Result<(DeviceSlice<u32>, DeviceSlice<u32>)> {
        let ids = buffers.ids;
        let positions = buffers.positions;
        {
            let scratch = ops.scratch();
            let dst = scratch.bytes_mut(ids)?;
            for (i, &token) in desc.tokens.iter().enumerate() {
                dst[i * 4..][..4].copy_from_slice(&token.to_le_bytes());
            }
            let dst = scratch.bytes_mut(positions)?;
            for (i, &position) in desc.positions.iter().enumerate() {
                dst[i * 4..][..4].copy_from_slice(&position.to_le_bytes());
            }
        }
        Ok((
            DeviceSlice::new(BufferRef::Scratch(ids), desc.rows),
            DeviceSlice::new(BufferRef::Scratch(positions), desc.rows),
        ))
    }

    /// One attention metadata record per KV slot; KV-sharing tail layers reuse their donor's.
    ///
    /// # Errors
    /// Propagates attention geometry validation failures.
    fn slot_metas(&self, desc: &StepDescriptors) -> Result<Vec<Option<AttnMeta>>> {
        let block_tokens = self.state_layout.kv_block_tokens;
        let mut metas: Vec<Option<AttnMeta>> = vec![None; self.state_layout.slots.len()];
        for (index, spec) in self.specs.iter().enumerate() {
            let Some(slot) = spec.kv_slot else { continue };
            let slot_idx = usize::from(slot.0);
            if metas[slot_idx].is_some() {
                continue;
            }
            let attn = self.attention_for(index)?;
            let group = self.group_of_slot[slot_idx];
            let seq_tables: Vec<Vec<PageId>> = desc
                .tables
                .iter()
                .map(|per_seq| per_seq[group].clone())
                .collect();
            metas[slot_idx] = Some(attn.meta(
                desc.seq_indices.clone(),
                desc.positions.clone(),
                seq_tables,
                block_tokens,
            ));
        }
        Ok(metas)
    }

    /// Diagnostic readback: when `RIBN_DUMP_HIDDEN_PREFIX` is set, dump the
    /// last row of `view` as little-endian f32 to `{prefix}-{stage}.bin`.
    fn dump_row(ctx: &mut LayerCtx<'_>, view: &TensorView, stage: &str) -> Result<()> {
        let Some(prefix) = std::env::var_os("RIBN_DUMP_HIDDEN_PREFIX") else {
            return Ok(());
        };
        let cols = *view.shape.last().unwrap_or(&0);
        if cols == 0 {
            return Ok(());
        }
        let all = ctx.ops().read_tensor_f32(view)?;
        let start = all.len().saturating_sub(cols);
        let bytes: Vec<u8> = all[start..].iter().flat_map(|x| x.to_le_bytes()).collect();
        let path = format!("{}-{stage}.bin", prefix.to_string_lossy());
        std::fs::write(path, bytes)
            .map_err(|e| RibnError::Execution(format!("hidden dump write failed: {e}")))
    }

    /// Run one decoder layer over the residual stream in `buffers.hidden`.
    ///
    /// # Errors
    /// Propagates unbound weights, missing KV pages, and backend execution failures.
    fn run_layer(
        &self,
        ctx: &mut LayerCtx<'_>,
        buffers: &StepBuffers,
        positions: DeviceSlice<u32>,
        meta: &AttnMeta,
        index: usize,
    ) -> Result<()> {
        let bindings = ctx.weights();
        let layer = &self.layers[index];
        let spec = layer.spec;
        let dtype = ACTIVATION_DTYPE;
        let rows = meta.token_positions.len();
        let hidden = self.config.hidden_size;
        let q_width = self.config.num_attention_heads * spec.head_dim as usize;
        let hidden_view = view(buffers.hidden, dtype, vec![rows, hidden]);
        let tmp_view = view(buffers.tmp, dtype, vec![rows, hidden]);
        let ffn_view = view(buffers.ffn, dtype, vec![rows, hidden]);
        let q_view = view(buffers.q, dtype, vec![rows, q_width]);
        let q_mut = view_mut(buffers.q, dtype, vec![rows, q_width]);

        if layer.ple.is_some() {
            self.ple_combine(ctx, buffers, index, rows)?;
        }
        layer.input_norm.apply(
            ctx,
            &hidden_view,
            &view_mut(buffers.tmp, dtype, vec![rows, hidden]),
        )?;
        Self::dump_row(ctx, &tmp_view, &format!("L{index}-inputnorm"))?;
        ctx.ops()
            .linear(&tmp_view, bindings.get(&layer.q_proj)?, &q_mut)?;
        layer.q_norm.apply(ctx, &q_view, &q_mut)?;
        Self::dump_row(ctx, &q_view, &format!("L{index}-qnorm"))?;
        layer.rope.apply(ctx, &q_mut, positions)?;
        Self::dump_row(ctx, &q_view, &format!("L{index}-q"))?;

        if spec.is_kv_owner {
            self.write_kv(ctx, index, buffers, positions, meta)?;
            let kv_w = spec.num_kv_heads as usize * spec.head_dim as usize;
            Self::dump_row(
                ctx,
                &view(buffers.k, dtype, vec![rows, kv_w]),
                &format!("L{index}-k"),
            )?;
            Self::dump_row(
                ctx,
                &view(buffers.v, dtype, vec![rows, kv_w]),
                &format!("L{index}-v"),
            )?;
        }

        let attn_out = view_mut(buffers.attn, dtype, vec![rows, q_width]);
        layer.attention.attend(ctx, &q_view, meta, &attn_out)?;
        Self::dump_row(
            ctx,
            &view(buffers.attn, dtype, vec![rows, q_width]),
            &format!("L{index}-attncat"),
        )?;
        ctx.ops().linear(
            &view(buffers.attn, dtype, vec![rows, q_width]),
            bindings.get(&layer.o_proj)?,
            &view_mut(buffers.tmp, dtype, vec![rows, hidden]),
        )?;
        Self::dump_row(ctx, &tmp_view, &format!("L{index}-attnout"))?;
        layer.post_attn_norm.apply(
            ctx,
            &tmp_view,
            &view_mut(buffers.ffn, dtype, vec![rows, hidden]),
        )?;
        ctx.ops().residual_add(
            &view_mut(buffers.hidden, dtype, vec![rows, hidden]),
            &ffn_view,
            1.0,
        )?;

        layer.pre_ffn_norm.apply(
            ctx,
            &hidden_view,
            &view_mut(buffers.tmp, dtype, vec![rows, hidden]),
        )?;
        let ffn_out = view_mut(buffers.ffn, dtype, vec![rows, hidden]);
        match &layer.ffn {
            FfnRuntime::DenseGeGlu(block) => {
                let (g, u) = buffers
                    .ffn_gate
                    .zip(buffers.ffn_up)
                    .ok_or_else(|| RibnError::Execution("FFN scratch not allocated".into()))?;
                block.forward_with_scratch(ctx, &tmp_view, g, u, &ffn_out)?;
            }
            FfnRuntime::DenseSwiGlu(block) => {
                let (g, u) = buffers
                    .ffn_gate
                    .zip(buffers.ffn_up)
                    .ok_or_else(|| RibnError::Execution("FFN scratch not allocated".into()))?;
                block.forward_with_scratch(ctx, &tmp_view, g, u, &ffn_out)?;
            }
            FfnRuntime::Moe(block) => block.forward(ctx, &tmp_view, &ffn_out)?,
        }
        Self::dump_row(ctx, &ffn_view, &format!("L{index}-ffn"))?;
        layer.post_ffn_norm.apply(ctx, &ffn_view, &ffn_out)?;
        ctx.ops().residual_add(
            &view_mut(buffers.hidden, dtype, vec![rows, hidden]),
            &ffn_view,
            1.0,
        )?;
        if let Some(ple) = &layer.ple {
            self.ple_tail(ctx, buffers, ple, index, rows)?;
        }
        self.apply_layer_scalar(ctx, buffers, index, rows)?;
        Self::dump_row(ctx, &hidden_view, &format!("L{index}-hidden"))
    }

    /// Multiply the residual stream by this layer's checkpoint scalar.
    ///
    /// HF applies it at the end of every decoder layer, PLE or not; the
    /// checkpoint scalars are far from 1.0 and shape how later layers mix
    /// the stream (a per-row `RMSNorm` cannot absorb it once residuals sum).
    fn apply_layer_scalar(
        &self,
        ctx: &mut LayerCtx<'_>,
        buffers: &StepBuffers,
        index: usize,
        rows: usize,
    ) -> Result<()> {
        let dtype = ACTIVATION_DTYPE;
        let hidden = self.config.hidden_size;
        let scalar = self.layer_scalars[index];
        ctx.ops().narrow_copy(
            &view(buffers.hidden, dtype, vec![rows, hidden]),
            0,
            scalar,
            &view_mut(buffers.ffn, dtype, vec![rows, hidden]),
        )?;
        ctx.ops().narrow_copy(
            &view(buffers.ffn, dtype, vec![rows, hidden]),
            0,
            1.0,
            &view_mut(buffers.hidden, dtype, vec![rows, hidden]),
        )
    }

    /// Materialize one layer's per-layer embedding input into `ple_a`: the
    /// sqrt(ple)-scaled identity slice plus the RMS-normalized projection
    /// slice (scaled by 1/sqrt(hidden)), combined by `1/sqrt(2)`.
    ///
    /// # Errors
    /// Propagates unbound weights and backend execution failures.
    fn ple_combine(
        &self,
        ctx: &mut LayerCtx<'_>,
        buffers: &StepBuffers,
        index: usize,
        rows: usize,
    ) -> Result<()> {
        let dtype = ACTIVATION_DTYPE;
        let hidden = self.config.hidden_size;
        let ple = self.config.hidden_size_per_layer_input;
        let packed = ple * self.layers.len();
        let offset = index * ple;
        let missing = || RibnError::Execution("PLE scratch buffer was not allocated".into());
        let identity = buffers.ple_identity.ok_or_else(missing)?;
        let projection = buffers.ple_projection.ok_or_else(missing)?;
        let a = buffers.ple_a.ok_or_else(missing)?;
        let b = buffers.ple_b.ok_or_else(missing)?;
        let bindings = ctx.weights();
        ctx.ops().narrow_copy(
            &view(identity, dtype, vec![rows, packed]),
            offset,
            (ple as f32).sqrt(),
            &view_mut(a, dtype, vec![rows, ple]),
        )?;
        ctx.ops().narrow_copy(
            &view(projection, dtype, vec![rows, packed]),
            offset,
            1.0 / (hidden as f32).sqrt(),
            &view_mut(b, dtype, vec![rows, ple]),
        )?;
        let norm_weight = bindings.tensor(&self.ple_projection_norm_name)?;
        ctx.ops().rms_norm(
            &view(b, dtype, vec![rows, ple]),
            norm_weight,
            self.config.rms_norm_eps,
            &view_mut(b, dtype, vec![rows, ple]),
        )?;
        ctx.ops().residual_add(
            &view_mut(a, dtype, vec![rows, ple]),
            &view(b, dtype, vec![rows, ple]),
            std::f32::consts::FRAC_1_SQRT_2,
        )
    }

    /// Apply one layer's PLE tail after the feed-forward residual: a
    /// GeGLU-gated per-layer projection added back into the residual stream,
    /// then the layer scalar multiplier.
    ///
    /// # Errors
    /// Propagates unbound weights and backend execution failures.
    fn ple_tail(
        &self,
        ctx: &mut LayerCtx<'_>,
        buffers: &StepBuffers,
        ple: &PleBlock,
        _index: usize,
        rows: usize,
    ) -> Result<()> {
        let dtype = ACTIVATION_DTYPE;
        let hidden = self.config.hidden_size;
        let width = self.config.hidden_size_per_layer_input;
        let missing = || RibnError::Execution("PLE scratch buffer was not allocated".into());
        let a = buffers.ple_a.ok_or_else(missing)?;
        let b = buffers.ple_b.ok_or_else(missing)?;
        let bindings = ctx.weights();
        let hidden_view = view(buffers.hidden, dtype, vec![rows, hidden]);
        let ffn_view = view(buffers.ffn, dtype, vec![rows, hidden]);
        let ffn_mut = view_mut(buffers.ffn, dtype, vec![rows, hidden]);
        ctx.ops().linear(
            &hidden_view,
            bindings.get(&ple.gate)?,
            &view_mut(b, dtype, vec![rows, width]),
        )?;
        ctx.ops().geglu(
            &view(b, dtype, vec![rows, width]),
            Some(&view(a, dtype, vec![rows, width])),
            &view_mut(b, dtype, vec![rows, width]),
        )?;
        ctx.ops().linear(
            &view(b, dtype, vec![rows, width]),
            bindings.get(&ple.projection)?,
            &ffn_mut,
        )?;
        ple.post_norm.apply(
            ctx,
            &ffn_view,
            &view_mut(buffers.tmp, dtype, vec![rows, hidden]),
        )?;
        ctx.ops().residual_add(
            &view_mut(buffers.hidden, dtype, vec![rows, hidden]),
            &view(buffers.tmp, dtype, vec![rows, hidden]),
            1.0,
        )?;
        Ok(())
    }

    /// Project keys/values for a KV-owner layer and scatter them into its slot pages.
    ///
    /// # Errors
    /// Propagates unbound weights and backend execution failures.
    fn write_kv(
        &self,
        ctx: &mut LayerCtx<'_>,
        index: usize,
        buffers: &StepBuffers,
        positions: DeviceSlice<u32>,
        meta: &AttnMeta,
    ) -> Result<()> {
        let bindings = ctx.weights();
        let layer = &self.layers[index];
        let spec = layer.spec;
        let dtype = ACTIVATION_DTYPE;
        let rows = meta.token_positions.len();
        let hidden = self.config.hidden_size;
        let kv_width = spec.num_kv_heads as usize * spec.head_dim as usize;
        let hidden_view = view(buffers.tmp, dtype, vec![rows, hidden]);
        let k_view = view(buffers.k, dtype, vec![rows, kv_width]);
        let k_mut = view_mut(buffers.k, dtype, vec![rows, kv_width]);
        ctx.ops().linear(
            &hidden_view,
            bindings.get(layer.k_proj.as_deref().ok_or_else(|| {
                RibnError::Execution(format!("layer {} lacks a key projection", spec.index))
            })?)?,
            &k_mut,
        )?;
        if let Some(k_norm) = &layer.k_norm {
            k_norm.apply(ctx, &k_view, &k_mut)?;
        }
        layer.rope.apply(ctx, &k_mut, positions)?;

        let mut v_view: Option<TensorView> = None;
        if !layer.attention.unified_k_as_v() {
            let v_mut = view_mut(buffers.v, dtype, vec![rows, kv_width]);
            ctx.ops().linear(
                &hidden_view,
                bindings.get(layer.v_proj.as_deref().ok_or_else(|| {
                    RibnError::Execution(format!("layer {} lacks a value projection", spec.index))
                })?)?,
                &v_mut,
            )?;
            // Gemma 4 RMS-normalizes V per head with unit gains before caching.
            let ones = TensorView {
                buffer: BufferRef::Scratch(buffers.ones),
                dtype,
                shape: vec![spec.head_dim as usize],
            };
            ctx.ops().rms_norm(
                &view(buffers.v, dtype, vec![rows, kv_width]),
                &ones,
                self.config.rms_norm_eps,
                &v_mut,
            )?;
            v_view = Some(view(buffers.v, dtype, vec![rows, kv_width]));
        }
        layer
            .attention
            .write_kv(ctx, &k_view, v_view.as_ref(), meta)
    }
}

impl ModelInstance for Gemma4Instance {
    fn state_layout(&self) -> &StateLayout {
        &self.state_layout
    }

    fn bind_weights(&self, resolve: WeightResolver<'_>) -> Result<()> {
        let mut bindings = WeightBindings::new();
        for name in self.weight_names() {
            let view = resolve(name.as_str())?;
            bindings.insert(name, view);
        }
        self.bound
            .set(bindings)
            .map_err(|_| RibnError::InvalidConfig("Gemma 4 weights are already bound".into()))
    }

    fn logit_softcap(&self) -> Option<f32> {
        self.config.final_logit_softcapping
    }

    fn forward_step(&self, plan: &RankStepPlan, ops: &mut dyn GpuOps) -> Result<DeviceTensor> {
        let bindings = self.bound.get().ok_or_else(|| {
            RibnError::Execution("Gemma 4 forward_step called before bind_weights".into())
        })?;
        let desc = self.build_descriptors(plan)?;
        if desc.rows == 0 {
            return Err(RibnError::InvalidArgument(
                "RankStepPlan carries no tokens".into(),
            ));
        }
        let mut emit_rows: Vec<u32> = Vec::new();
        {
            let mut start = 0u32;
            for seq in &plan.seqs {
                let end = start + seq.token_ids.len() as u32;
                if seq.emit_token && !seq.token_ids.is_empty() {
                    emit_rows.push(end - 1);
                }
                start = end;
            }
        }
        let buffers = self.alloc_buffers(desc.rows, emit_rows.len(), |bytes| {
            ops.scratch().alloc_range(bytes)
        })?;
        let (ids, positions) = Self::write_inputs(ops, &desc, &buffers)?;
        {
            let dst = ops.scratch().bytes_mut(buffers.ones)?;
            for chunk in dst.as_chunks_mut::<4>().0 {
                *chunk = 1.0f32.to_le_bytes();
            }
        }
        let metas = self.slot_metas(&desc)?;
        let dtype = ACTIVATION_DTYPE;
        let hidden = self.config.hidden_size;

        let mut ctx = LayerCtx::new(bindings, ops);
        let hidden_view = view(buffers.hidden, dtype, vec![desc.rows, hidden]);
        ctx.ops().embed(
            bindings.get(&self.embed_name)?,
            ids,
            &view_mut(buffers.hidden, dtype, vec![desc.rows, hidden]),
        )?;
        // Gemma scales token embeddings by sqrt(hidden_size).
        ctx.ops().narrow_copy(
            &hidden_view,
            0,
            (hidden as f32).sqrt(),
            &view_mut(buffers.tmp, dtype, vec![desc.rows, hidden]),
        )?;
        ctx.ops().narrow_copy(
            &view(buffers.tmp, dtype, vec![desc.rows, hidden]),
            0,
            1.0,
            &view_mut(buffers.hidden, dtype, vec![desc.rows, hidden]),
        )?;
        if self.config.hidden_size_per_layer_input > 0 {
            let ple = self.config.hidden_size_per_layer_input;
            let packed = ple * self.layers.len();
            let identity = buffers.ple_identity.ok_or_else(|| {
                RibnError::Execution("PLE identity buffer was not allocated".into())
            })?;
            let projection = buffers.ple_projection.ok_or_else(|| {
                RibnError::Execution("PLE projection buffer was not allocated".into())
            })?;
            ctx.ops().embed(
                bindings.get(&self.ple_embed_name)?,
                ids,
                &view_mut(identity, dtype, vec![desc.rows, packed]),
            )?;
            ctx.ops().linear(
                &hidden_view,
                bindings.get(&self.ple_model_projection_name)?,
                &view_mut(projection, dtype, vec![desc.rows, packed]),
            )?;
        }

        for index in 0..self.layers.len() {
            let slot = usize::from(self.layers[index].attention.slot().0);
            let meta = metas[slot].as_ref().ok_or_else(|| {
                RibnError::Execution(format!("layer {index} has no attention metadata"))
            })?;
            self.run_layer(&mut ctx, &buffers, positions, meta, index)?;
        }

        self.final_norm.apply(
            &mut ctx,
            &hidden_view,
            &view_mut(buffers.tmp, dtype, vec![desc.rows, hidden]),
        )?;
        self.apply_lm_head(&mut ctx, &buffers, &emit_rows, desc.rows)
    }
}

impl Gemma4Instance {
    /// Project the normed hidden states (`buffers.tmp`) to logits for emitting
    /// rows only: only the last row of each emitting segment is ever sampled,
    /// so a `[rows, vocab]` projection over a prefill chunk mostly computes
    /// logits nobody reads. Returns `[emit_count, vocab]` f32 logits.
    ///
    /// # Errors
    /// Propagates op failures (gather, projection).
    fn apply_lm_head(
        &self,
        ctx: &mut LayerCtx<'_>,
        buffers: &StepBuffers,
        emit_rows: &[u32],
        rows: usize,
    ) -> Result<DeviceTensor> {
        let dtype = ACTIVATION_DTYPE;
        let hidden = self.config.hidden_size;
        let vocab = self.config.vocab_size;
        let emit_count = emit_rows.len();
        let lm_head = ctx.weights().get(&self.lm_head_name)?;
        if emit_count == rows {
            // Identity gather (pure decode): norm output is already compact.
            ctx.ops().linear(
                &view(buffers.tmp, dtype, vec![rows, hidden]),
                lm_head,
                &view_mut(buffers.logits, dtype, vec![rows, vocab]),
            )?;
        } else if emit_count > 0 {
            let row_bytes = hidden * ACTIVATION_DTYPE.byte_size();
            for (i, &r) in emit_rows.iter().enumerate() {
                let src = view(
                    ScratchSlice {
                        offset: buffers.tmp.offset + r as usize * row_bytes,
                        len: row_bytes,
                    },
                    dtype,
                    vec![1, hidden],
                );
                let dst = view_mut(
                    ScratchSlice {
                        offset: buffers.emit_hidden.offset + i * row_bytes,
                        len: row_bytes,
                    },
                    dtype,
                    vec![1, hidden],
                );
                ctx.ops().narrow_copy(&src, 0, 1.0, &dst)?;
            }
            ctx.ops().linear(
                &view(buffers.emit_hidden, dtype, vec![emit_count, hidden]),
                lm_head,
                &view_mut(buffers.logits, dtype, vec![emit_count, vocab]),
            )?;
        }
        Ok(DeviceTensor {
            view: view(buffers.logits, dtype, vec![emit_count, vocab]),
        })
    }
}
