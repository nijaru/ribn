//! Cold-start direct-launch regression gate.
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
use std::path::PathBuf;
use std::sync::Arc;

use ribn_core::{
    DType, InputSpan, MemoryRegionId, PAGE_SIZE_64K, PageArena, PrefixNamespace, RequestId,
    RequestSpec, SafeTensorsProvider, SamplingParams, Scheduler, SchedulerConfig,
};
use ribn_cuda::CudaModelRunner;
use ribn_models::{Gemma4Architecture, ModelArchitecture};

const BLOCK_TOKENS: u32 = 16;
const KV_PAGES: u32 = 28672;
const SCRATCH_BYTES: usize = 512 * 1024 * 1024;
/// Greedy continuation of the fixed prompt below, verified against the CPU
/// oracle by `real_model_parity` (same prompt ids).
const EXPECTED_FIRST_TOKENS: [u32; 3] = [9001, 31_337, 262];

fn snapshot_dir() -> PathBuf {
    if let Ok(path) = std::env::var("RIBN_GEMMA4_E4B") {
        return PathBuf::from(path);
    }
    let home = std::env::var("HOME").unwrap_or_else(|_| "/Users/nick".to_owned());
    let base =
        PathBuf::from(home).join(".cache/huggingface/hub/models--google--gemma-4-E4B-it/snapshots");
    let mut entries: Vec<PathBuf> = std::fs::read_dir(&base)
        .unwrap_or_else(|e| panic!("cannot read {}: {e}", base.display()))
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.is_dir())
        .collect();
    entries.sort();
    entries
        .into_iter()
        .next()
        .unwrap_or_else(|| panic!("no snapshot under {}", base.display()))
}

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

    let arena = PageArena::new(MemoryRegionId(0), PAGE_SIZE_64K, KV_PAGES).expect("arena");
    let mut scheduler = Scheduler::new(
        SchedulerConfig {
            max_tokens_per_step: 256,
            max_concurrency: 4,
            ..SchedulerConfig::default()
        },
        plan.state_layout.clone(),
        arena,
    )
    .expect("scheduler");
    let prompt: Vec<u32> = vec![
        2, 106, 1645, 1088, 776, 1234, 2345, 1187, 392, 512, 777, 42, 9001, 31_337, 262, 7,
    ];
    scheduler
        .enqueue(RequestSpec {
            req_id: RequestId(0),
            namespace: PrefixNamespace {
                model_id: 9001,
                adapter_id: None,
                tenant_salt: 0,
            },
            inputs: vec![InputSpan::Tokens(prompt)],
            sampling: SamplingParams {
                temperature: 0.0,
                max_tokens: 8,
                ..SamplingParams::default()
            },
            eos_token_ids: vec![u32::MAX],
            grammar_mask: None,
        })
        .expect("enqueue");

    let mut tokens = Vec::new();
    while let Some(step_plan) = scheduler.plan_step().expect("plan step") {
        let (out, _tensor) = cuda
            .execute_step_with_logits(std::slice::from_ref(&step_plan))
            .expect("cuda step");
        for (_req, ids) in &out.sampled_tokens {
            tokens.extend(ids.iter().copied());
        }
        scheduler.complete_step(out).expect("complete step");
        if tokens.len() >= EXPECTED_FIRST_TOKENS.len() {
            break;
        }
    }
    println!("cold first tokens: {tokens:?}");
    assert_eq!(
        &tokens[..EXPECTED_FIRST_TOKENS.len()],
        &EXPECTED_FIRST_TOKENS,
        "cold first step diverged from the CPU oracle"
    );
}
