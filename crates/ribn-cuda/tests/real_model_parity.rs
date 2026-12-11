//! Real-checkpoint parity gate: Gemma 4 E4B on CUDA (RTX 4090) vs the CPU oracle.
//!
//! Ignored by default: needs the local Hugging Face snapshot (weights are
//! several GiB). Run with:
//! `RIBN_GEMMA4_E4B=~/.cache/huggingface/hub/models--google--gemma-4-E4B-it/snapshots/<rev> cargo test --release -p ribn-cuda --features cuda --test real_model_parity -- --ignored --nocapture`

#![cfg(all(feature = "cuda", target_os = "linux"))]

use std::path::PathBuf;
use std::sync::Arc;

use ribn_core::{
    DType, InputSpan, MemoryRegionId, PAGE_SIZE_64K, PageArena, PrefixNamespace, RequestId,
    RequestSpec, ResidencyClass, SafeTensorsProvider, SamplingParams, Scheduler, SchedulerConfig,
    WeightStore,
};
use ribn_cuda::CudaModelRunner;
use ribn_models::{CpuRefModelRunner, Gemma4Architecture, ModelArchitecture};

const BLOCK_TOKENS: u32 = 16;
const KV_PAGES: u32 = 512;
const SCRATCH_BYTES: usize = 256 * 1024 * 1024;
const KL_LIMIT: f32 = 1e-3;
const MAX_TOKENS: u32 = 8;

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

fn kl_divergence(p: &[f32], q: &[f32]) -> f32 {
    let cpu_max = p.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let cuda_max = q.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let cpu_exp_sum: f32 = p.iter().map(|x| (x - cpu_max).exp()).sum();
    let cuda_exp_sum: f32 = q.iter().map(|x| (x - cuda_max).exp()).sum();
    let mut kl = 0.0f32;
    for (&x, &y) in p.iter().zip(q) {
        let px = (x - cpu_max).exp() / cpu_exp_sum;
        // log px - log qy == (x - cpu_max - log cpu_sum) - (y - cuda_max - log cuda_sum)
        kl += px * ((x - cpu_max - cpu_exp_sum.ln()) - (y - cuda_max - cuda_exp_sum.ln()));
    }
    kl
}

fn emitting_row_index(plan: &ribn_core::RankStepPlan) -> usize {
    // Logits come back compacted to emitting rows (last row of each emitting
    // segment, in plan order), so the emitting row is row 0 here.
    for seq in &plan.seqs {
        if seq.emit_token && !seq.token_ids.is_empty() {
            return 0;
        }
    }
    panic!("plan has no emitting sequence");
}

fn maybe_truncate(cfg: &mut serde_json::Value) {
    if let Ok(n) = std::env::var("RIBN_TRUNCATE_LAYERS") {
        let n: usize = n.parse().expect("RIBN_TRUNCATE_LAYERS");
        let text = cfg.get_mut("text_config").expect("text_config");
        text["num_hidden_layers"] = serde_json::json!(n);
        let types = text["layer_types"].as_array().expect("layer_types").clone();
        text["layer_types"] = serde_json::json!(&types[..n]);
        text["num_kv_shared_layers"] = serde_json::json!(0);
        eprintln!("truncated to {n} layers");
    }
}

#[test]
#[ignore = "requires local Gemma 4 E4B snapshot"]
fn e4b_cuda_matches_cpu_greedy() {
    let dir = snapshot_dir();
    let cfg_text = std::fs::read_to_string(dir.join("config.json")).expect("config.json");
    let mut cfg: serde_json::Value = serde_json::from_str(&cfg_text).expect("config json");
    maybe_truncate(&mut cfg);
    let provider =
        SafeTensorsProvider::open_files(&[dir.join("model.safetensors")]).expect("provider");
    let arch: Arc<dyn ModelArchitecture> = Arc::new(
        Gemma4Architecture::new(BLOCK_TOKENS)
            .expect("arch")
            .with_kv_dtype(DType::Bf16),
    );
    let plan = arch.inspect(&cfg, &provider).expect("inspect");
    let store = WeightStore::load_from_provider(&provider, |_| ResidencyClass::PinnedDevice)
        .expect("weight store");
    let vocab = plan.vocab_size;
    println!(
        "plan: vocab={vocab} hidden={} max_pos={}",
        plan.hidden_size, plan.max_position_embeddings
    );

    let mut cpu =
        CpuRefModelRunner::new(&arch, &plan, store.clone(), SCRATCH_BYTES).expect("cpu runner");
    let mut cuda = CudaModelRunner::new(&arch, &plan, store, SCRATCH_BYTES, KV_PAGES, false)
        .expect("cuda runner");

    let arena = PageArena::new(MemoryRegionId(0), PAGE_SIZE_64K, KV_PAGES).expect("arena");
    let mut scheduler = Scheduler::new(
        SchedulerConfig {
            max_tokens_per_step: 256,
            max_concurrency: 4,
            max_model_len: 64,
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
                model_id: 1,
                adapter_id: None,
                tenant_salt: 0,
            },
            inputs: vec![InputSpan::Tokens(prompt)],
            sampling: SamplingParams {
                temperature: 0.0,
                max_tokens: MAX_TOKENS,
                ..SamplingParams::default()
            },
            eos_token_ids: vec![u32::MAX],
            grammar_mask: None,
        })
        .expect("enqueue");

    let mut step = 0usize;
    while let Some(step_plan) = scheduler.plan_step().expect("plan step") {
        step += 1;
        let row = emitting_row_index(&step_plan);
        let (cpu_out, cpu_tensor) = cpu
            .execute_step_with_logits(std::slice::from_ref(&step_plan))
            .expect("cpu step");
        let (cuda_out, cuda_tensor) = cuda
            .execute_step_with_logits(std::slice::from_ref(&step_plan))
            .expect("cuda step");
        let cpu_all = cpu
            .backend()
            .read_tensor_f32(&cpu_tensor.view)
            .expect("cpu logits");
        let cuda_all = cuda
            .backend()
            .read_f32(&cuda_tensor.view)
            .expect("cuda logits");
        let cpu_row = &cpu_all[row * vocab..(row + 1) * vocab];
        let cuda_row = &cuda_all[row * vocab..(row + 1) * vocab];
        let kl = kl_divergence(cpu_row, cuda_row);
        let max_diff = cpu_row
            .iter()
            .zip(cuda_row)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        println!(
            "step {step}: tokens cpu={:?} cuda={:?} rows={} max|dlogit|={max_diff} kl={kl}",
            cpu_out.sampled_tokens,
            cuda_out.sampled_tokens,
            step_plan.total_tokens()
        );
        assert_eq!(
            cpu_out.sampled_tokens, cuda_out.sampled_tokens,
            "greedy tokens diverged at step {step} (kl={kl}, max|dlogit|={max_diff})"
        );
        assert!(kl < KL_LIMIT, "KL {kl} exceeds {KL_LIMIT} at step {step}");
        scheduler.complete_step(cuda_out).expect("complete step");
    }
    assert!(step > 1, "expected multiple steps, got {step}");
    println!("e4b parity: {step} steps matched");
}
