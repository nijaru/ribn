//! Cold-start and clean-cache repeatability gate.
//!
//! The first forward step after construction used to corrupt when the arena
//! was primed with a full high-water-mark copy through the legacy default
//! stream (`cuMemcpyHtoD_v2`) while kernels ran on the backend's
//! non-blocking stream: the first request on a fresh server emitted
//! `<unused…>` tokens in direct-launch mode (`RIBN_NO_CUDA_GRAPHS=1`), and
//! later requests were correct. Smaller scratch/KV sizes and the CPU-step
//! delay in `real_model_parity` masked it; serve-sized allocations with an
//! immediate first step reproduce it reliably.
//!
//! This gate mimics serve construction (`new_streaming`, serve-sized
//! scratch/KV, serve scheduler config) and executes immediately, with no
//! prior step. Run it in a fresh process per mode:
//!
//! ```sh
//! RIBN_NO_CUDA_GRAPHS=1 cargo test --release -p ribn-cuda --features cuda \
//!   --test cold_start_parity -- --ignored --nocapture
//! cargo test --release -p ribn-cuda --features cuda \
//!   --test cold_start_parity -- --ignored --nocapture
//! ```

#![cfg(all(feature = "cuda", target_os = "linux"))]

use std::collections::HashSet;
use std::sync::Arc;

mod e4b;
use e4b::{EXPECTED_FIRST_TOKENS, PROMPT, snapshot_dir};

use ribn_core::{
    DType, MemoryRegionId, PAGE_SIZE_64K, PageArena, PrefixNamespace, RequestId, RequestSpec,
    SafeTensorsProvider, SamplingParams, Scheduler, SchedulerConfig, StateLayout,
};
use ribn_cuda::CudaModelRunner;
use ribn_models::{Gemma4Architecture, ModelArchitecture};

const BLOCK_TOKENS: u32 = 16;
const KV_PAGES: u32 = 28672;
const SCRATCH_BYTES: usize = 512 * 1024 * 1024;

#[test]
#[ignore = "requires local Gemma 4 E4B snapshot and a CUDA device"]
fn cold_first_step_matches_oracle() {
    let dir = snapshot_dir();
    let cfg_text = std::fs::read_to_string(dir.join("config.json")).expect("config.json");
    let cfg: serde_json::Value = serde_json::from_str(&cfg_text).expect("config json");
    let provider =
        SafeTensorsProvider::open_files(&[dir.join("model.safetensors")]).expect("provider");
    let arch: Arc<dyn ModelArchitecture> = Arc::new(
        Gemma4Architecture::new(BLOCK_TOKENS)
            .expect("arch")
            .with_kv_dtype(DType::Bf16),
    );
    let plan = arch.inspect(&cfg, &provider).expect("inspect");
    let keep: HashSet<String> = {
        let config = ribn_models::Gemma4Config::from_value(&cfg).expect("gemma config");
        let specs = config.layer_specs().expect("layer specs");
        ribn_models::expected_tensors(&config, &specs)
            .into_iter()
            .map(|(name, _shape)| name)
            .collect()
    };
    // Serve construction path and sizes; execute immediately after it.
    let mut cuda = CudaModelRunner::new_streaming(
        &arch,
        &plan,
        &provider,
        &keep,
        SCRATCH_BYTES,
        KV_PAGES,
        false,
    )
    .expect("cuda runner");

    let tokens = run_prompt(&mut cuda, &plan.state_layout, PROMPT.to_vec(), None);
    println!("cold first tokens: {tokens:?}");
    assert_eq!(
        tokens, EXPECTED_FIRST_TOKENS,
        "cold first step diverged from the CPU oracle"
    );

    // Cross the 128-position attention chunk boundary with the real E4B head
    // widths. A fresh scheduler forces full prefill instead of a prefix hit.
    // Check every logit: unstable attention can leave the greedy winner intact.
    let mut reference = Vec::new();
    for _ in 0..3 {
        run_prompt(
            &mut cuda,
            &plan.state_layout,
            PROMPT.repeat(12),
            Some(&mut reference),
        );
    }
}

fn run_prompt(
    cuda: &mut CudaModelRunner,
    layout: &StateLayout,
    prompt: Vec<u32>,
    mut reference: Option<&mut Vec<Vec<f32>>>,
) -> Vec<u32> {
    let arena = PageArena::new(MemoryRegionId(0), PAGE_SIZE_64K, KV_PAGES).expect("arena");
    let mut scheduler = Scheduler::new(
        SchedulerConfig {
            max_tokens_per_step: 256,
            max_concurrency: 4,
            ..SchedulerConfig::default()
        },
        layout.clone(),
        arena,
    )
    .expect("scheduler");
    scheduler
        .enqueue(RequestSpec {
            req_id: RequestId(0),
            namespace: PrefixNamespace {
                model_id: 9001,
                adapter_id: None,
                tenant_salt: 0,
            },
            prompt,
            sampling: SamplingParams {
                temperature: 0.0,
                max_tokens: 3,
                ..SamplingParams::default()
            },
            eos_token_ids: vec![u32::MAX],
            grammar_mask: None,
        })
        .expect("enqueue");

    let mut tokens = Vec::new();
    while let Some(step_plan) = scheduler.plan_step().expect("plan step") {
        let (out, tensor) = cuda
            .execute_step_with_logits(&step_plan)
            .expect("cuda step");
        if let Some(rows) = reference.as_deref_mut() {
            let logits = cuda.backend().read_f32(&tensor.view).expect("read logits");
            let step = tokens.len();
            if let Some(expected) = rows.get(step) {
                assert_eq!(logits.len(), expected.len());
                if let Some(i) = logits
                    .iter()
                    .zip(expected)
                    .position(|(a, b)| a.to_bits() != b.to_bits())
                {
                    panic!(
                        "step {step} logit {i} changed: {} vs {}",
                        expected[i], logits[i]
                    );
                }
            } else {
                assert!(!logits.is_empty() && logits.iter().all(|x| x.is_finite()));
                rows.push(logits);
            }
        }
        for (_req, ids) in &out.sampled_tokens {
            tokens.extend(ids.iter().copied());
        }
        scheduler.complete_step(out).expect("complete step");
    }
    assert_eq!(tokens.len(), EXPECTED_FIRST_TOKENS.len());
    tokens
}
