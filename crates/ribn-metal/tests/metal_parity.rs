//! Metal-vs-CPU parity gates for Milestone 1 on Apple Silicon.
//!
//! Every test drives the real entry points: `Gemma4Architecture::inspect` over a synthetic
//! checkpoint inventory, a `MetalModelRunner` and a `CpuRefModelRunner` built from the *same*
//! weights and plan, and one shared `Scheduler` feeding identical greedy plans to both.
//! Prefix reuse is measured the way serving measures it — greedy token agreement plus KL
//! divergence between a prefix-hit step and a cold recompute.

#![cfg(target_os = "macos")]

use std::sync::Arc;

use ribn_core::{
    DType, GpuOps, InputSpan, MemoryRegionId, ModelRunner, PAGE_SIZE_64K, PageArena,
    PrefixNamespace, RankStepPlan, RequestId, RequestSpec, ResidencyClass, SamplingParams,
    Scheduler, SchedulerConfig, StateLayout, StepEvent, StoredWeight, TensorMeta, TensorProvider,
    WeightFormat, WeightStore, kl_divergence, max_top_k_logprob_diff,
};
use ribn_metal::MetalModelRunner;
use ribn_models::{
    CpuRefModelRunner, Gemma4Architecture, Gemma4Config, Gemma4LayerSpec, ModelArchitecture,
    expected_tensors, pack_experts,
};
use serde_json::{Value, json};

/// Generous scratch so allocation failures never mask parity results.
const SCRATCH_BYTES: usize = 32 * 1024 * 1024;
/// Parity bound for Metal-vs-CPU KL divergence on the first emitting step.
const KL_LIMIT: f32 = 1e-4;
/// Parity bound for the top-k logprob max-abs-delta gate.
const LOGPROB_LIMIT: f32 = 1e-2;
/// Top-k width for the logprob parity gate.
const TOP_K: usize = 10;
/// Logical KV block granularity used by the test architecture.
const BLOCK_TOKENS: u32 = 4;
/// Physical pages backing the test `PageArena`; the Metal KV buffer covers all of them.
const KV_PAGES: u32 = 512;

// ---------------------------------------------------------------------------
// Synthetic checkpoint construction (mirrors `ribn-models/tests/gemma4_parity.rs`)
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
    for _ in 0..elements {
        values.push(wave.next() * 0.05);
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
        residency: ResidencyClass::PinnedDevice,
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
// Configurations (mirrors `ribn-models/tests/gemma4_parity.rs`)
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

// ---------------------------------------------------------------------------
// Fixture + scheduler harness
// ---------------------------------------------------------------------------

/// A CPU oracle plus a Metal runner built from the same synthetic checkpoint and plan.
struct Pair {
    cpu: CpuRefModelRunner,
    metal: MetalModelRunner,
    vocab: usize,
}

fn pair(value: &Value) -> Pair {
    let config = Gemma4Config::from_value(value).expect("test config parses");
    let specs = config.layer_specs().expect("layer specs resolve");
    let provider = MetaProvider::new(&config, &specs);
    let arch: Arc<dyn ModelArchitecture> = Arc::new(
        Gemma4Architecture::new(BLOCK_TOKENS)
            .expect("test architecture builds")
            .with_kv_dtype(DType::Fp32),
    );
    let plan = arch
        .inspect(value, &provider)
        .expect("inspect validates the synthetic inventory");
    let cpu = CpuRefModelRunner::new(
        &arch,
        &plan,
        checkpoint(&config, &specs, DType::Fp32),
        SCRATCH_BYTES,
    )
    .expect("cpu runner binds every weight");
    let metal = MetalModelRunner::new(
        &arch,
        &plan,
        checkpoint(&config, &specs, DType::Fp32),
        SCRATCH_BYTES,
        KV_PAGES,
    )
    .expect("metal runner binds every weight");
    Pair {
        cpu,
        metal,
        vocab: config.vocab_size,
    }
}

fn scheduler_for(layout: &StateLayout) -> Scheduler {
    let arena =
        PageArena::new(MemoryRegionId(0), PAGE_SIZE_64K, KV_PAGES).expect("arena allocates");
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
        inputs: vec![InputSpan::Tokens(prompt.to_vec())],
        sampling: SamplingParams {
            temperature: 0.0,
            max_tokens,
            ..SamplingParams::default()
        },
        eos_token_ids: vec![u32::MAX],
        grammar_mask: None,
    }
}

/// Index of the logit row that emits a token for a single-sequence plan.
fn emitting_row_index(plan: &RankStepPlan) -> usize {
    // Logits come back compacted to emitting rows (last row of each emitting
    // segment, in plan order), so for these single-sequence plans the
    // emitting row is row 0 whatever its absolute position was.
    for seq in &plan.seqs {
        if seq.emit_token && !seq.token_ids.is_empty() {
            return 0;
        }
    }
    panic!("plan has no emitting sequence");
}

/// One completed request: its greedy tokens plus the token count of its first scheduled step.
struct Turn {
    tokens: Vec<u32>,
    first_step_tokens: usize,
}

/// Drain one request on both runners, asserting step-wise greedy agreement and recording the
/// first emitting step's logits as `(cpu, metal)` when requested.
fn run_turn(
    pair: &mut Pair,
    scheduler: &mut Scheduler,
    req_id: u64,
    prompt: &[u32],
    max_tokens: u32,
    logits: &mut Option<(Vec<f32>, Vec<f32>)>,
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
        let record = logits.is_none();
        let (cpu_output, cpu_tensor) = pair
            .cpu
            .execute_step_with_logits(std::slice::from_ref(&plan))
            .expect("cpu step executes");
        let (metal_output, metal_tensor) = pair
            .metal
            .execute_step_with_logits(std::slice::from_ref(&plan))
            .expect("metal step executes");
        assert_eq!(
            cpu_output.sampled_tokens, metal_output.sampled_tokens,
            "greedy tokens diverged at step {}",
            cpu_output.step_id
        );
        if record {
            let cpu_all = pair
                .cpu
                .backend()
                .read_tensor_f32(&cpu_tensor.view)
                .expect("cpu logits read back");
            let metal_all = pair
                .metal
                .backend()
                .read_f32(&metal_tensor.view)
                .expect("metal logits read back");
            let row = emitting_row_index(&plan);
            let vocab = pair.vocab;
            *logits = Some((
                cpu_all[row * vocab..(row + 1) * vocab].to_vec(),
                metal_all[row * vocab..(row + 1) * vocab].to_vec(),
            ));
        }
        let events = scheduler.complete_step(metal_output).expect("step commits");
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

/// Assert the recorded first-step logit parity gates.
fn assert_logits_parity(logits: &(Vec<f32>, Vec<f32>), context: &str) {
    let kl = kl_divergence(&logits.0, &logits.1).expect("KL computes");
    assert!(
        kl < KL_LIMIT,
        "{context}: Metal-vs-CPU KL {kl} exceeds {KL_LIMIT}"
    );
    let diff = max_top_k_logprob_diff(&logits.0, &logits.1, TOP_K).expect("logprob diff computes");
    assert!(
        diff < LOGPROB_LIMIT,
        "{context}: top-{TOP_K} logprob delta {diff} exceeds {LOGPROB_LIMIT}"
    );
}

// ---------------------------------------------------------------------------
// Parity gates
// ---------------------------------------------------------------------------

/// Dense hybrid (sliding + global `V = K`): Metal must reproduce the CPU oracle's greedy stream.
#[test]
fn dense_hybrid_metal_matches_cpu_greedy() {
    let value = dense_hybrid_json();
    let mut pair = pair(&value);
    let mut scheduler = scheduler_for(pair.cpu.state_layout());
    let mut logits = None;
    let turn = run_turn(
        &mut pair,
        &mut scheduler,
        0,
        &[3, 17, 5, 23, 11, 2],
        8,
        &mut logits,
    );
    assert_eq!(
        turn.tokens.len(),
        8,
        "turn one generates the requested tokens"
    );
    assert_logits_parity(&logits.expect("first-step logits recorded"), "dense hybrid");
}

/// The same gate over the 3-layer KV-shared routed-`MoE` configuration.
#[test]
fn moe_kv_shared_metal_matches_cpu_greedy() {
    let value = moe_kv_shared_json();
    let mut pair = pair(&value);
    let mut scheduler = scheduler_for(pair.cpu.state_layout());
    let mut logits = None;
    let turn = run_turn(
        &mut pair,
        &mut scheduler,
        0,
        &[5, 2, 19, 8, 1, 27],
        8,
        &mut logits,
    );
    assert_eq!(turn.tokens.len(), 8);
    assert_logits_parity(
        &logits.expect("first-step logits recorded"),
        "moe kv-shared",
    );
}

/// Prefix-hit vs cold-recompute parity on the Metal runner: a warm radix cache must not change
/// a single token or the emitting-step distribution.
#[test]
fn dense_hybrid_prefix_hit_matches_cold_recompute() {
    let value = dense_hybrid_json();
    let mut pair = pair(&value);

    let turn_one = vec![3_u32, 17, 5, 23, 11, 2];
    let mut warm = scheduler_for(pair.metal.state_layout());
    let first_turn = run_turn(&mut pair, &mut warm, 0, &turn_one, 8, &mut None);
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
    let warm = run_turn(&mut pair, &mut warm, 1, &turn_two, 8, &mut warm_logits);

    let mut cold = scheduler_for(pair.metal.state_layout());
    let mut cold_logits = None;
    let cold = run_turn(&mut pair, &mut cold, 1, &turn_two, 8, &mut cold_logits);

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
    let cold_pair = cold_logits.expect("cold logits");
    let warm_pair = warm_logits.expect("warm logits");
    let kl = kl_divergence(&cold_pair.1, &warm_pair.1).expect("KL computes");
    assert!(kl < KL_LIMIT, "prefix-hit KL {kl} exceeds {KL_LIMIT}");
    let diff =
        max_top_k_logprob_diff(&cold_pair.1, &warm_pair.1, TOP_K).expect("logprob diff computes");
    assert!(
        diff < LOGPROB_LIMIT,
        "prefix-hit top-{TOP_K} logprob delta {diff} exceeds {LOGPROB_LIMIT}"
    );
}

/// Repeated step shapes must not grow the Metal scratch arena after warmup.
#[test]
fn metal_scratch_high_water_mark_is_flat_after_warmup() {
    let value = dense_hybrid_json();
    let mut pair = pair(&value);
    let mut scheduler = scheduler_for(pair.metal.state_layout());
    scheduler
        .enqueue(request(0, &[7, 3, 11, 5, 23, 1, 17, 9], 12))
        .expect("request enqueues");

    let mut marks = Vec::new();
    let mut guard = 0;
    loop {
        guard += 1;
        assert!(guard < 64, "generation failed to converge");
        let Some(plan) = scheduler.plan_step().expect("step plans") else {
            break;
        };
        let output = pair.metal.execute_step(&[plan]).expect("step executes");
        marks.push(pair.metal.backend_mut().scratch().high_water_mark());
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
