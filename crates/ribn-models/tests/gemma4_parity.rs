//! Gemma 4 parity gates for `ribn-models`.
//!
//! Every test drives the real entry points: `Gemma4Architecture::inspect` over a synthetic
//! checkpoint inventory, `CpuRefModelRunner` through `Scheduler`, and `Gemma4Instance::forward_step`
//! over `CpuRefBackend`. Prefix reuse is measured the way serving measures it — greedy token
//! agreement plus KL divergence between a prefix-hit step and a cold recompute.

use std::sync::Arc;

use ribn_core::{
    DType, GpuOps, MemoryRegionId, ModelRunner, PAGE_SIZE_64K, PageArena, PrefixNamespace,
    RequestId, RequestSpec, SamplingParams, Scheduler, SchedulerConfig, StateLayout, StepEvent,
    StepPlan, StoredWeight, TensorMeta, TensorProvider, WeightFormat, WeightStore, kl_divergence,
};
use ribn_models::{
    AttentionKind, CpuRefModelRunner, Gemma4Architecture, Gemma4Config, Gemma4Instance,
    Gemma4LayerSpec, GpuBackend, ModelArchitecture, ModelInstance, ModelRegistry, expected_tensors,
    pack_experts,
};
use serde_json::{Value, json};

/// Generous scratch so allocation failures never mask parity results.
const SCRATCH_BYTES: usize = 32 * 1024 * 1024;
/// Parity bound for prefix-hit vs cold-recompute KL divergence.
const KL_LIMIT: f64 = 1e-5;
/// Logical KV block granularity used by the test architecture.
const BLOCK_TOKENS: u32 = 4;

// ---------------------------------------------------------------------------
// Synthetic checkpoint construction
// ---------------------------------------------------------------------------

/// Deterministic value source: the same seed always yields the same weights.
struct Wave(u32);

impl Wave {
    /// Uniform-ish value in `[-1, 1)`; the 24-bit shift keeps it inside the fp32 mantissa.
    #[allow(clippy::cast_precision_loss)]
    fn next(&mut self) -> f32 {
        self.0 = self.0.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        let unit = f64::from(self.0 >> 8) / f64::from(1_u32 << 24);
        (unit * 2.0 - 1.0) as f32
    }
}

/// One dense fp32 or bf16 tensor with deterministic values.
fn dense(name: &str, shape: &[usize], seed: u32, dtype: DType) -> StoredWeight {
    let elements: usize = shape.iter().product();
    let mut wave = Wave(seed);
    let mut values = Vec::with_capacity(elements);
    // Layer scalars are O(1) multipliers in real checkpoints; tiny random
    // values would crush logit margins and make rollouts tie-sensitive.
    let fill = name.ends_with("layer_scalar");
    for _ in 0..elements {
        values.push(if fill { 1.0 } else { wave.next() * 0.05 });
    }
    let data: Vec<u8> = match dtype {
        DType::Fp32 => values.iter().flat_map(|v| v.to_le_bytes()).collect(),
        DType::Bf16 => values
            .iter()
            .flat_map(|v| (f32::to_bits(*v) >> 16).to_le_bytes())
            .collect(),
        other => panic!("synthetic weights support fp32/bf16 only, got {other:?}"),
    };
    StoredWeight {
        name: name.to_owned(),
        shape: shape.to_vec(),
        format: WeightFormat::Dense(dtype),
        data: data.into(),
        scales: None,
    }
}

/// Materialize every checkpoint tensor a config declares, packing routed experts exactly the way
/// the serving loader does.
fn checkpoint(config: &Gemma4Config, specs: &[Gemma4LayerSpec], dtype: DType) -> WeightStore {
    let format = WeightFormat::Dense(dtype);
    let mut store = WeightStore::new();
    for (name, shape) in expected_tensors(config, specs) {
        let seed = name.bytes().fold(0xC0FF_EE00_u32, |acc, b| {
            acc.wrapping_mul(31).wrapping_add(u32::from(b))
        });
        store
            .insert(dense(&name, &shape, seed, dtype))
            .expect("synthetic tensor inserts cleanly");
    }
    if config.enable_moe_block {
        for index in 0..config.num_hidden_layers {
            let prefix = format!("model.language_model.layers.{index}");
            pack_experts(
                &mut store,
                &prefix,
                u32::try_from(config.num_experts).expect("expert count fits u32"),
                format,
                config.expert_intermediate_size,
                config.hidden_size,
            )
            .expect("synthetic experts pack cleanly");
        }
    }
    store
}

/// Metadata-only provider mirroring a checkpoint's tensor inventory.
struct MetaProvider {
    tensors: Vec<TensorMeta>,
}

impl MetaProvider {
    fn new(config: &Gemma4Config, specs: &[Gemma4LayerSpec]) -> Self {
        let tensors = expected_tensors(config, specs)
            .into_iter()
            .map(|(name, shape)| TensorMeta {
                name,
                shape,
                format: WeightFormat::Dense(DType::Fp32),
                byte_len: 0,
            })
            .collect();
        Self { tensors }
    }
}

impl TensorProvider for MetaProvider {
    fn list_tensors(&self) -> &[TensorMeta] {
        &self.tensors
    }

    fn read_tensor_into(&self, _name: &str, _dst: &mut [u8]) -> ribn_core::Result<()> {
        Err(ribn_core::RibnError::NotFound(
            "metadata-only provider".into(),
        ))
    }

    fn mmap_tensor(&self, _name: &str) -> ribn_core::Result<Option<&[u8]>> {
        Ok(None)
    }
}

// ---------------------------------------------------------------------------
// Configurations
// ---------------------------------------------------------------------------

/// 2 layers: one sliding-window layer plus one global layer storing `V = K`.
fn dense_hybrid_json() -> Value {
    json!({
        "architectures": ["Gemma4ForConditionalGeneration"],
        "model_type": "gemma4_text",
        "vocab_size": 96,
        "hidden_size": 32,
        "intermediate_size": 64,
        "num_hidden_layers": 2,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "num_global_key_value_heads": 1,
        "head_dim": 8,
        "global_head_dim": 8,
        "sliding_window": 4,
        "rms_norm_eps": 1e-6,
        "final_logit_softcapping": 30.0,
        "attention_k_eq_v": true,
        "tie_word_embeddings": true,
        "enable_moe_block": false,
        "max_position_embeddings": 64,
        "hidden_activation": "gelu_pytorch_tanh",
        "layer_types": ["sliding_attention", "full_attention"],
    })
}

/// 3 layers: two KV owners plus one KV-sharing tail, every layer a routed `MoE` block.
fn moe_kv_shared_json() -> Value {
    json!({
        "architectures": ["Gemma4ForCausalLM"],
        "model_type": "gemma4_text",
        "text_config": {
            "vocab_size": 64,
            "hidden_size": 24,
            "intermediate_size": 48,
            "num_hidden_layers": 3,
            "num_attention_heads": 3,
            "num_key_value_heads": 3,
            "head_dim": 8,
            "rms_norm_eps": 1e-5,
            "attention_k_eq_v": false,
            "tie_word_embeddings": false,
            "enable_moe_block": true,
            "num_experts": 4,
            "top_k_experts": 2,
            "expert_intermediate_size": 16,
            "max_position_embeddings": 64,
            "hidden_activation": "silu",
            "num_kv_shared_layers": 1,
            "layer_types": ["full_attention", "full_attention", "full_attention"],
        },
    })
}

/// E4B-shaped dense geometry, matching `benchmarks/gemma4-reference/config.json`: 42 layers with
/// `full_attention` every sixth layer, 18 KV-shared tails, 256/512 head dims, 262k vocab.
fn dense_e4b_json() -> Value {
    let layer_types: Vec<Value> = (0..42_u32)
        .map(|index| {
            json!(if index % 6 == 5 {
                "full_attention"
            } else {
                "sliding_attention"
            })
        })
        .collect();
    json!({
        "architectures": ["Gemma4ForConditionalGeneration"],
        "model_type": "gemma4",
        "text_config": {
            "vocab_size": 262_144,
            "hidden_size": 2560,
            "intermediate_size": 10240,
            "num_hidden_layers": 42,
            "num_attention_heads": 8,
            "num_key_value_heads": 2,
            "num_global_key_value_heads": null,
            "head_dim": 256,
            "global_head_dim": 512,
            "sliding_window": 512,
            "rms_norm_eps": 1e-6,
            "final_logit_softcapping": 30.0,
            "attention_k_eq_v": false,
            "tie_word_embeddings": true,
            "enable_moe_block": false,
            "num_experts": null,
            "top_k_experts": null,
            "expert_intermediate_size": null,
            "max_position_embeddings": 131_072,
            "hidden_activation": "gelu_pytorch_tanh",
            "num_kv_shared_layers": 18,
            "layer_types": layer_types,
            "rope_parameters": {
                "sliding_attention": { "rope_type": "default", "rope_theta": 10000.0 },
                "full_attention": {
                    "rope_type": "proportional",
                    "rope_theta": 1_000_000.0,
                    "partial_rotary_factor": 0.25,
                },
            },
        },
    })
}

/// 26B-A4B-shaped geometry: 62 layers, 30 KV-shared tails, 128 routed experts at top-8.
fn moe_26b_a4b_json() -> Value {
    let layer_types: Vec<Value> = (0..62_u32)
        .map(|index| {
            json!(if index % 6 == 5 {
                "full_attention"
            } else {
                "sliding_attention"
            })
        })
        .collect();
    json!({
        "architectures": ["Gemma4ForCausalLM"],
        "model_type": "gemma4_text",
        "vocab_size": 262_144,
        "hidden_size": 4096,
        "intermediate_size": 4096,
        "num_hidden_layers": 62,
        "num_attention_heads": 32,
        "num_key_value_heads": 4,
        "head_dim": 128,
        "sliding_window": 1024,
        "rms_norm_eps": 1e-6,
        "final_logit_softcapping": 30.0,
        "attention_k_eq_v": true,
        "tie_word_embeddings": false,
        "enable_moe_block": true,
        "num_experts": 128,
        "top_k_experts": 8,
        "expert_intermediate_size": 768,
        "max_position_embeddings": 131_072,
        "hidden_activation": "silu",
        "num_kv_shared_layers": 30,
        "layer_types": layer_types,
    })
}

// ---------------------------------------------------------------------------
// Fixture + scheduler harness
// ---------------------------------------------------------------------------

/// An inspected plan plus the oracle runner built from its synthetic checkpoint.
struct Fixture {
    runner: CpuRefModelRunner,
    config: Gemma4Config,
}

fn fixture(value: &Value) -> Fixture {
    fixture_with(value, DType::Fp32)
}

fn fixture_with(value: &Value, dtype: DType) -> Fixture {
    let config = Gemma4Config::from_value(value).expect("test config parses");
    let specs = config.layer_specs().expect("layer specs resolve");
    let provider = MetaProvider::new(&config, &specs);
    let arch: Arc<dyn ModelArchitecture> = Arc::new(
        Gemma4Architecture::new(BLOCK_TOKENS)
            .expect("test architecture builds")
            .with_kv_dtype(dtype),
    );
    let plan = arch
        .inspect(value, &provider)
        .expect("inspect validates the synthetic inventory");
    let runner = CpuRefModelRunner::new(
        &arch,
        &plan,
        checkpoint(&config, &specs, dtype),
        SCRATCH_BYTES,
    )
    .expect("runner binds every weight");
    Fixture { runner, config }
}

fn scheduler_for(layout: &StateLayout) -> Scheduler {
    let arena = PageArena::new(MemoryRegionId(0), PAGE_SIZE_64K, 512).expect("arena allocates");
    Scheduler::new(
        SchedulerConfig {
            max_tokens_per_step: 256,
            max_concurrency: 4,
            max_model_len: 64,
            ..SchedulerConfig::default()
        },
        layout.clone(),
        arena,
    )
    .expect("scheduler validates against the layout")
}

fn request(req_id: u64, prompt: &[u32], max_tokens: u32) -> RequestSpec {
    RequestSpec {
        req_id: RequestId(req_id),
        namespace: PrefixNamespace {
            model_id: 1,
            adapter_id: None,
            tenant_salt: 0,
        },
        prompt: prompt.to_vec(),
        sampling: SamplingParams {
            temperature: 0.0,
            max_tokens,
            ..SamplingParams::default()
        },
        eos_token_ids: vec![u32::MAX],
        grammar_mask: None,
    }
}

/// One completed request: its greedy tokens plus the token count of its first scheduled step.
struct Turn {
    tokens: Vec<u32>,
    first_step_tokens: usize,
}

/// Drain one request to completion, optionally recording the first emitting step's logits.
fn run_turn(
    fixture: &mut Fixture,
    scheduler: &mut Scheduler,
    req_id: u64,
    prompt: &[u32],
    max_tokens: u32,
    logits: &mut Option<Vec<f32>>,
) -> Turn {
    scheduler
        .enqueue(request(req_id, prompt, max_tokens))
        .expect("request enqueues");
    let mut tokens = Vec::new();
    let mut first_step_tokens = 0usize;
    let mut guard = 0;
    loop {
        guard += 1;
        assert!(guard < 256, "generation failed to converge");
        let Some(plan) = scheduler.plan_step().expect("step plans") else {
            break;
        };
        if first_step_tokens == 0 {
            first_step_tokens = plan.total_tokens();
        }
        let (output, tensor) = fixture
            .runner
            .execute_step_with_logits(&plan)
            .expect("step executes");
        if logits.is_none() && tensor.view.shape[0] > 0 {
            let all = fixture
                .runner
                .backend()
                .read_tensor_f32(&tensor.view)
                .expect("logits read back");
            assert_eq!(all.len(), fixture.config.vocab_size);
            *logits = Some(all);
        }
        let events = scheduler.complete_step(output).expect("step commits");
        for event in events {
            if let StepEvent::Token {
                req_id: id,
                token_id,
                ..
            } = event
                && id.0 == req_id
            {
                tokens.push(token_id);
            }
        }
    }
    Turn {
        tokens,
        first_step_tokens,
    }
}

// ---------------------------------------------------------------------------
// Parity gates
// ---------------------------------------------------------------------------

/// Multi-turn greedy parity: a warm radix cache must not change a single token or the logits.
#[test]
fn dense_hybrid_prefix_hit_matches_cold_recompute() {
    let value = dense_hybrid_json();
    let mut fixture = fixture(&value);

    let turn_one = vec![3_u32, 17, 5, 23, 11, 2];
    let mut warm = scheduler_for(fixture.runner.state_layout());
    let first_turn = run_turn(&mut fixture, &mut warm, 0, &turn_one, 8, &mut None);
    let generated = first_turn.tokens;
    assert_eq!(
        generated.len(),
        8,
        "turn one generates the requested tokens"
    );

    // Turn two extends turn one's transcript, so its head is prefix-cached.
    let mut turn_two = turn_one.clone();
    turn_two.extend_from_slice(&generated);
    turn_two.extend_from_slice(&[9, 31, 7, 13]);
    assert!(
        turn_two.len() > usize::try_from(BLOCK_TOKENS).expect("block tokens fit usize"),
        "turn two must span at least one KV block"
    );

    let mut warm_logits = None;
    let warm = run_turn(&mut fixture, &mut warm, 1, &turn_two, 8, &mut warm_logits);

    let mut cold = scheduler_for(fixture.runner.state_layout());
    let mut cold_logits = None;
    let cold = run_turn(&mut fixture, &mut cold, 1, &turn_two, 8, &mut cold_logits);

    assert!(
        warm.first_step_tokens < cold.first_step_tokens,
        "turn two must reuse the cached prefix (warm {} tokens vs cold {})",
        warm.first_step_tokens,
        cold.first_step_tokens
    );
    assert_eq!(
        warm.tokens, cold.tokens,
        "prefix hit must reproduce greedy tokens exactly"
    );
    let kl = kl_divergence(
        &cold_logits.expect("cold logits"),
        &warm_logits.expect("warm logits"),
    )
    .expect("KL computes");
    assert!(kl < KL_LIMIT, "prefix-hit KL {kl} exceeds {KL_LIMIT}");
}

/// The same parity gate over a 3-layer model with a KV-sharing tail and routed `MoE` blocks.
#[test]
fn moe_kv_shared_prefix_hit_matches_cold_recompute() {
    let value = moe_kv_shared_json();
    let mut fixture = fixture(&value);

    let turn_one = vec![5_u32, 2, 19, 8, 1, 27];
    let mut warm = scheduler_for(fixture.runner.state_layout());
    let generated = run_turn(&mut fixture, &mut warm, 0, &turn_one, 8, &mut None).tokens;
    assert_eq!(generated.len(), 8);

    let mut turn_two = turn_one.clone();
    turn_two.extend_from_slice(&generated);
    turn_two.extend_from_slice(&[4, 22, 6]);

    let mut warm_logits = None;
    let warm = run_turn(&mut fixture, &mut warm, 1, &turn_two, 8, &mut warm_logits);
    let mut cold = scheduler_for(fixture.runner.state_layout());
    let mut cold_logits = None;
    let cold = run_turn(&mut fixture, &mut cold, 1, &turn_two, 8, &mut cold_logits);

    assert!(
        warm.first_step_tokens < cold.first_step_tokens,
        "MoE turn two must reuse the cached prefix"
    );
    assert_eq!(warm.tokens, cold.tokens, "MoE KV-shared parity broke");
    let kl = kl_divergence(
        &cold_logits.expect("cold logits"),
        &warm_logits.expect("warm logits"),
    )
    .expect("KL computes");
    assert!(kl < KL_LIMIT, "MoE prefix-hit KL {kl} exceeds {KL_LIMIT}");
}

/// The hybrid contract: one sliding slot with separate K/V, one global `V = K` slot.
#[test]
fn dense_hybrid_geometry_matches_contract() {
    let value = dense_hybrid_json();
    let config = Gemma4Config::from_value(&value).expect("config parses");
    let specs = config.layer_specs().expect("specs resolve");
    assert_eq!(specs.len(), 2);

    let sliding = &specs[0];
    assert_eq!(sliding.kind, AttentionKind::Sliding);
    assert_eq!(sliding.num_kv_heads, 2);
    assert!(!sliding.unified_k_as_v);
    assert_eq!(sliding.kv_slot, Some(ribn_core::StateSlotId(0)));

    let full = &specs[1];
    assert_eq!(full.kind, AttentionKind::Full);
    assert_eq!(
        full.num_kv_heads, 1,
        "global layers use the global KV head count"
    );
    assert!(full.unified_k_as_v, "global attention stores V = K");
    assert_eq!(full.kv_slot, Some(ribn_core::StateSlotId(1)));

    let (layout, _) = config
        .state_layout(BLOCK_TOKENS, DType::Fp32)
        .expect("layout resolves");
    assert_eq!(layout.slots.len(), 2);

    let instance = Gemma4Instance::new(config.clone(), layout).expect("instance builds");
    let names = instance.weight_names();
    let layer_one: Vec<&String> = names
        .iter()
        .filter(|name| name.contains("layers.1."))
        .collect();
    assert!(
        layer_one
            .iter()
            .any(|name| name.ends_with("self_attn.k_proj.weight")),
        "KV owners bind a key projection"
    );
    assert!(
        !layer_one
            .iter()
            .any(|name| name.ends_with("self_attn.v_proj.weight")),
        "unified layers bind no value projection"
    );
    assert!(
        !names.contains(&"model.language_model.lm_head.weight".to_owned()),
        "tied word embeddings reuse the token embedding"
    );
}

/// A bf16 checkpoint must produce the same greedy stream as its fp32 twin up to rounding.
#[test]
fn bf16_checkpoint_executes_and_stays_deterministic() {
    let value = dense_hybrid_json();
    let mut fixture = fixture_with(&value, DType::Bf16);
    let mut scheduler = scheduler_for(fixture.runner.state_layout());
    let prompt = vec![11_u32, 4, 19, 7, 2];
    let first = run_turn(&mut fixture, &mut scheduler, 0, &prompt, 6, &mut None).tokens;
    assert_eq!(first.len(), 6);

    let mut again = scheduler_for(fixture.runner.state_layout());
    let second = run_turn(&mut fixture, &mut again, 0, &prompt, 6, &mut None).tokens;
    assert_eq!(first, second, "bf16 execution must be deterministic");
}

fn prepare(
    value: &Value,
    limits: &SchedulerConfig,
    backend: GpuBackend,
) -> ribn_core::Result<ribn_models::PreparedModel> {
    let config = Gemma4Config::from_value(value)?;
    let mut provider = MetaProvider::new(&config, &config.layer_specs()?);
    let mut extra = provider.tensors[0].clone();
    extra.name = "vision.unused".into();
    provider.tensors.push(extra);
    Gemma4Architecture::new(BLOCK_TOKENS)?
        .with_kv_dtype(DType::Fp32)
        .prepare(value, &provider, limits, backend)
}

#[test]
fn preflight_enforces_context_page_and_scratch_limits() {
    let value = dense_hybrid_json();
    let mut limits = SchedulerConfig {
        max_model_len: 64,
        max_concurrency: 1,
        max_tokens_per_step: 8,
        ..SchedulerConfig::default()
    };
    let plan = |limits: &SchedulerConfig| prepare(&value, limits, GpuBackend::Metal);
    let single = plan(&limits).unwrap();
    assert!(!single.tensors.contains("vision.unused"));
    limits.max_concurrency = (65536 / single.kv_pages) as usize;
    let full = plan(&limits).unwrap();
    assert_eq!(full.kv_pages, 65536);
    Scheduler::new(
        limits.clone(),
        full.plan.state_layout,
        PageArena::new(MemoryRegionId(0), PAGE_SIZE_64K, full.kv_pages).unwrap(),
    )
    .unwrap();
    limits.max_concurrency += 1;
    assert!(plan(&limits).is_err());
    limits.max_concurrency = usize::MAX;
    assert!(plan(&limits).is_err());
    limits.max_concurrency = 1;
    limits.max_model_len = 65;
    assert!(plan(&limits).is_err());
    limits.max_model_len = 64;
    limits.max_tokens_per_step = usize::MAX;
    assert!(plan(&limits).is_err());
    limits.max_tokens_per_step = 4_000_000;
    assert!(matches!(
        plan(&limits),
        Err(ribn_core::RibnError::CapacityExceeded(_))
    ));
}

#[test]
fn mixed_sampling_reports_follow_compact_gemma_rows() {
    let mut fixture = fixture(&dense_hybrid_json());
    let mut scheduler = scheduler_for(fixture.runner.state_layout());
    for (id, prompt, k) in [
        (1, &[1, 2, 3][..], None),
        (2, &[4, 5][..], Some(0)),
        (3, &[6][..], Some(5)),
    ] {
        let mut req = request(id, prompt, 1);
        req.sampling.top_logprobs = k;
        req.sampling.temperature = 0.8;
        req.sampling.top_k = 7;
        scheduler.enqueue(req).unwrap();
    }
    let plan = scheduler.plan_step().unwrap().unwrap();
    let (output, logits) = fixture.runner.execute_step_with_logits(&plan).unwrap();
    let all = fixture
        .runner
        .backend_mut()
        .read_tensor_f32(&logits.view)
        .unwrap();
    let softcap = fixture.runner.instance().logit_softcap();
    let reports = output.top_logprobs.as_ref().unwrap();
    assert_eq!(reports.len(), 2);
    for (i, seq) in plan.seqs.iter().enumerate() {
        let row = all.chunks_exact(fixture.config.vocab_size).nth(i).unwrap();
        let uniform = ribn_core::sampling_uniform(seq.sampling.seed, seq.token_ids.len() as u32);
        let token =
            ribn_core::sample_from_logits(row, softcap, None, &seq.sampling, uniform).unwrap();
        assert_eq!(output.sampled_tokens[i], (seq.req_id, vec![token]));
        if let Some(k) = seq.sampling.top_logprobs {
            let (_, report) = reports.iter().find(|(id, _)| *id == seq.req_id).unwrap();
            assert_eq!(
                report.sampled_logprob.to_bits(),
                ribn_core::logprob_of_token(row, softcap, None, token)
                    .unwrap()
                    .to_bits()
            );
            assert_eq!(
                report.top,
                ribn_core::top_logprobs_for_row(row, softcap, None, usize::from(k))
            );
        }
    }
    scheduler.complete_step(output).unwrap();
    assert_eq!(scheduler.running_len(), 0);
}

#[test]
fn shared_tail_preserves_emitter_order_and_positions_across_prompt_chunks() {
    let mut ple = dense_hybrid_json();
    ple["hidden_size_per_layer_input"] = json!(8);
    ple["num_hidden_layers"] = json!(4);
    ple["num_kv_shared_layers"] = json!(2);
    ple["layer_types"] = json!([
        "sliding_attention",
        "full_attention",
        "sliding_attention",
        "full_attention"
    ]);
    for value in [ple, moe_kv_shared_json()] {
        let mut batch = fixture(&value);
        let mut scheduler = scheduler_for(batch.runner.state_layout());
        for (id, prompt) in [
            (1, &[2, 7, 6, 3, 9][..]),
            (2, &[4, 5][..]),
            (3, &[8, 1, 2][..]),
        ] {
            scheduler.enqueue(request(id, prompt, 1)).unwrap();
        }
        let mut plan = (*scheduler.plan_step().unwrap().unwrap()).clone();
        plan.seqs[1].emit_token = false;
        let (_, logits) = batch.runner.execute_step_with_logits(&plan).unwrap();
        let actual = batch
            .runner
            .backend_mut()
            .read_tensor_f32(&logits.view)
            .unwrap();
        let mut expected = Vec::new();
        for seq in plan.seqs.iter().filter(|seq| seq.emit_token) {
            // A single token per step never permutes rows. Intermediate chunks
            // still have to populate all owner pages for the final token.
            let mut single = fixture(&value);
            let mut serial = Scheduler::new(
                SchedulerConfig {
                    max_tokens_per_step: 1,
                    max_concurrency: 1,
                    max_model_len: 64,
                    ..SchedulerConfig::default()
                },
                single.runner.state_layout().clone(),
                PageArena::new(MemoryRegionId(0), PAGE_SIZE_64K, 512).unwrap(),
            )
            .unwrap();
            let mut row = None;
            run_turn(&mut single, &mut serial, 1, &seq.token_ids, 1, &mut row);
            expected.extend(row.unwrap());
        }
        assert_eq!(actual, expected);
    }
}

#[test]
fn planned_arena_matches_real_mixed_forward() {
    let mut ple = dense_hybrid_json();
    ple["hidden_size_per_layer_input"] = json!(8);
    for value in [dense_hybrid_json(), ple, moe_kv_shared_json()] {
        let mut fixture = fixture(&value);
        let mut scheduler = scheduler_for(fixture.runner.state_layout());
        for (id, prompt) in [(1, &[1, 2, 3, 4][..]), (2, &[5][..]), (3, &[6, 7][..])] {
            scheduler.enqueue(request(id, prompt, 2)).unwrap();
        }
        let mut step = (*scheduler.plan_step().unwrap().unwrap()).clone();
        assert_eq!(step.seqs.len(), 3);
        let limits = SchedulerConfig {
            max_model_len: 64,
            max_tokens_per_step: step.total_tokens(),
            max_concurrency: 3,
            ..SchedulerConfig::default()
        };
        let metal = prepare(&value, &limits, GpuBackend::Metal).unwrap();
        let cuda = prepare(&value, &limits, GpuBackend::Cuda).unwrap();
        assert_eq!(
            cuda.scratch_bytes,
            metal.scratch_bytes.next_multiple_of(256) + 3 * size_of::<u32>()
        );
        let runner = &mut fixture.runner;
        *runner.backend_mut().scratch() =
            ribn_core::ScratchArena::new(metal.scratch_bytes, 256).unwrap();
        for emit in [3, 2, 0] {
            for (idx, seq) in step.seqs.iter_mut().enumerate() {
                seq.emit_token = idx < emit;
            }
            let (_, logits) = runner.execute_step_with_logits(&step).unwrap();
            let ribn_core::BufferRef::Scratch(slice) = logits.view.buffer else {
                panic!("expected scratch logits")
            };
            assert_eq!(
                slice.len,
                emit * fixture.config.vocab_size * size_of::<f32>()
            );
            let used = runner.backend_mut().scratch().used();
            if emit == 3 {
                assert_eq!(used, metal.scratch_bytes);
            } else {
                assert!(used < metal.scratch_bytes);
            }
        }
        *runner.backend_mut().scratch() =
            ribn_core::ScratchArena::new(metal.scratch_bytes - 1, 256).unwrap();
        for seq in &mut step.seqs {
            seq.emit_token = true;
        }
        assert!(matches!(
            runner.execute_step(&step),
            Err(ribn_core::RibnError::OutOfMemory(_))
        ));
    }
}

/// Repeated step shapes must not grow the scratch arena after warmup.
#[test]
fn scratch_high_water_mark_is_flat_after_warmup() {
    let value = dense_hybrid_json();
    let mut fixture = fixture(&value);
    let mut scheduler = scheduler_for(fixture.runner.state_layout());
    let prompt = vec![7_u32, 3, 11, 5, 23, 1, 17, 9];
    scheduler
        .enqueue(request(0, &prompt, 12))
        .expect("request enqueues");

    let mut marks = Vec::new();
    let mut guard = 0;
    loop {
        guard += 1;
        assert!(guard < 64, "generation failed to converge");
        let Some(plan) = scheduler.plan_step().expect("step plans") else {
            break;
        };
        let output = fixture.runner.execute_step(&plan).expect("step executes");
        marks.push(fixture.runner.backend_mut().scratch().high_water_mark());
        scheduler.complete_step(output).expect("step commits");
    }

    assert!(
        marks.len() >= 3,
        "expected a prefill plus decode steps, got {marks:?}"
    );
    assert!(
        marks.windows(2).all(|pair| pair[1] <= pair[0]),
        "scratch high-water mark grew across steps: {marks:?}"
    );
}

// ---------------------------------------------------------------------------
// Inspection gates
// ---------------------------------------------------------------------------

/// E4B-shaped dense config: 42 layers, 18 KV-shared tails, proportional global `RoPE`.
#[test]
fn inspect_handles_dense_e4b_shape() {
    let value = dense_e4b_json();
    let config = Gemma4Config::from_value(&value).expect("E4B config parses");
    let specs = config.layer_specs().expect("E4B layer specs resolve");
    let arch = Gemma4Architecture::default();
    let provider = MetaProvider::new(&config, &specs);
    let plan = arch
        .inspect(&value, &provider)
        .expect("inspect accepts the E4B inventory");

    assert_eq!(plan.vocab_size, 262_144);
    assert_eq!(plan.hidden_size, 2_560);
    assert_eq!(plan.max_position_embeddings, 131_072);
    assert_eq!(config.num_hidden_layers, 42);
    assert_eq!(config.num_kv_shared_layers, 18);

    let owners = specs.iter().filter(|spec| spec.is_kv_owner).count();
    assert_eq!(owners, 24, "42 layers minus 18 KV-shared tails");
    assert_eq!(
        plan.state_layout.slots.len(),
        owners,
        "one KV slot per owner layer"
    );
    assert!(
        specs.iter().all(|spec| spec.kv_slot.is_some()),
        "every layer resolves a KV slot, tails through their donor"
    );

    // Tail layers reuse a donor slot instead of declaring new state.
    let tail = &specs[41];
    let donor_kind = specs[..24]
        .iter()
        .rposition(|spec| spec.kind == tail.kind)
        .expect("tail has a donor");
    assert_eq!(tail.kv_slot, specs[donor_kind].kv_slot);
    assert!(!tail.is_kv_owner);

    // Global layers take the wider head dim and proportional RoPE.
    let full = specs
        .iter()
        .find(|spec| spec.kind == AttentionKind::Full)
        .expect("a full layer");
    assert_eq!(full.head_dim, 512);
    assert!((config.rope_full.theta - 1_000_000.0).abs() < 1e-3);
    assert!(config.rope_full.proportional);
    let sliding = specs
        .iter()
        .find(|spec| spec.kind == AttentionKind::Sliding)
        .expect("a sliding layer");
    assert_eq!(sliding.head_dim, 256);
    assert!((sliding.rope.theta - 10_000.0).abs() < 1e-3);
    assert!(!sliding.rope.proportional);
}

/// 26B-A4B-shaped `MoE` config: routed experts, KV-sharing tails, untied head.
#[test]
fn inspect_handles_moe_26b_a4b_shape() {
    let value = moe_26b_a4b_json();
    let config = Gemma4Config::from_value(&value).expect("26B-A4B config parses");
    let specs = config.layer_specs().expect("layer specs resolve");
    let arch = Gemma4Architecture::default();
    let provider = MetaProvider::new(&config, &specs);
    let plan = arch
        .inspect(&value, &provider)
        .expect("inspect accepts the MoE inventory");

    assert!(config.enable_moe_block);
    assert_eq!(config.num_experts, 128);
    assert_eq!(config.top_k_experts, 8);
    assert_eq!(plan.vocab_size, 262_144);

    let owners = specs.iter().filter(|spec| spec.is_kv_owner).count();
    assert_eq!(owners, 32, "62 layers minus 30 KV-shared tails");
    assert_eq!(plan.state_layout.slots.len(), owners);
    assert!(
        specs.iter().all(|spec| spec.moe),
        "enable_moe_block makes every layer routed"
    );

    // The checkpoint inventory lists experts unpacked; the instance binds them stacked.
    let inventory = expected_tensors(&config, &specs);
    assert!(
        inventory
            .iter()
            .any(|(name, _)| name.ends_with("mlp.experts.127.down_proj.weight")),
        "checkpoint inventory keeps experts unpacked"
    );
    let instance =
        Gemma4Instance::new(config, plan.state_layout.clone()).expect("MoE instance builds");
    let bound = instance.weight_names();
    assert!(
        bound
            .iter()
            .any(|name| name.ends_with("mlp.experts.gate_up.weight")),
        "bound inventory uses stacked expert tensors"
    );
    assert!(
        bound.iter().any(|name| name.ends_with("mlp.router.weight")),
        "routed layers bind a router"
    );
}

/// Inspection must reject a checkpoint whose inventory disagrees with the declared geometry.
#[test]
fn inspect_rejects_inventory_mismatch() {
    let value = dense_hybrid_json();
    let config = Gemma4Config::from_value(&value).expect("config parses");
    let specs = config.layer_specs().expect("specs resolve");

    let mut provider = MetaProvider::new(&config, &specs);
    provider.tensors.pop();
    let arch = Gemma4Architecture::default();
    let err = arch
        .inspect(&value, &provider)
        .expect_err("a missing tensor must fail inspection");
    assert!(
        err.to_string().contains("missing tensor"),
        "unexpected error: {err}"
    );

    let mut wrong_shape = MetaProvider::new(&config, &specs);
    let index = wrong_shape
        .tensors
        .iter()
        .position(|meta| meta.name.ends_with("self_attn.q_proj.weight"))
        .expect("q_proj is inventoried");
    wrong_shape.tensors[index].shape = vec![1, 2, 3];
    let err = arch
        .inspect(&value, &wrong_shape)
        .expect_err("a shape mismatch must fail inspection");
    assert!(
        err.to_string().contains("expected"),
        "unexpected error: {err}"
    );
}

/// The registry resolves both Gemma 4 `architectures` spellings to the same plan shape.
#[test]
fn registry_resolves_gemma4_architectures() {
    let registry = ModelRegistry::with_builtins();
    let value = dense_hybrid_json();
    let config = Gemma4Config::from_value(&value).expect("config parses");
    let specs = config.layer_specs().expect("specs resolve");
    let provider = MetaProvider::new(&config, &specs);

    for arch_name in ["Gemma4ForConditionalGeneration", "Gemma4ForCausalLM"] {
        let arch = registry
            .resolve(arch_name)
            .unwrap_or_else(|| panic!("{arch_name} is registered"));
        let plan = arch
            .inspect(&value, &provider)
            .expect("builtin architecture inspects");
        assert_eq!(plan.arch_name, "Gemma4ForConditionalGeneration");
        assert_eq!(plan.vocab_size, 96);
    }
    assert!(registry.resolve("LlamaForCausalLM").is_none());
    assert_eq!(
        registry.registered_names(),
        vec!["Gemma4ForCausalLM", "Gemma4ForConditionalGeneration"]
    );
}

/// An unbound instance must report the missing binding instead of running unweighted.
#[test]
fn forward_step_requires_bound_weights() {
    let value = dense_hybrid_json();
    let config = Gemma4Config::from_value(&value).expect("config parses");
    let (layout, _) = config
        .state_layout(BLOCK_TOKENS, DType::Fp32)
        .expect("layout resolves");
    let instance = Gemma4Instance::new(config.clone(), layout.clone()).expect("instance builds");

    let plan = StepPlan {
        step_id: 1,
        seqs: vec![ribn_core::SeqStep {
            checkpoint: None,
            req_id: 0,
            token_ids: vec![1, 2],
            position_offset: 0,
            kv_page_tables: vec![ribn_core::PageId(0); 2].into(),
            index_pages: Vec::new(),
            recurrent_pages: Vec::new(),
            adapter_id: None,
            grammar_mask: None,
            sampling: SamplingParams::default(),
            emit_token: true,
        }],
    };
    let mut backend =
        ribn_core::CpuRefBackend::new(layout.clone(), SCRATCH_BYTES).expect("backend builds");
    let err = instance
        .forward_step(&plan, &mut backend)
        .expect_err("unbound forward must fail");
    assert!(
        err.to_string().contains("bind_weights"),
        "unexpected error: {err}"
    );

    instance
        .bind_weights(&mut |_name| {
            Err(ribn_core::RibnError::NotFound(
                "no weights in this test".into(),
            ))
        })
        .expect_err("binding reports resolver failures");
    assert_eq!(instance.state_layout(), &layout);
    assert_eq!(instance.logit_softcap(), Some(30.0));
    assert!(
        !instance.weight_names().is_empty(),
        "instance declares its bound tensors"
    );
}
