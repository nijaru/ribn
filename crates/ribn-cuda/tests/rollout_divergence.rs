//! Free-running rollout divergence diagnostic: Ribn-CUDA vs Ribn-CPU greedy
//! over full 64-token generations on real `SQuAD` prompts (ids saved by the
//! Gate 0 harness), plus first-step and first-divergence logit margins.
//! Diagnostic only: prints a report, asserts completion, not equality.
//!
//! Ignored by default. Run on desktop with:
//! `RIBN_GEMMA4_E4B=<snapshot> RIBN_ROLLOUT_IDS=/tmp/losing-prompts.json cargo test --release -p ribn-cuda --features cuda --test rollout_divergence -- --ignored --nocapture`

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
const KV_PAGES: u32 = 1024;
const SCRATCH_BYTES: usize = 512 * 1024 * 1024;
const MAX_TOKENS: u32 = 64;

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

fn emitting_row_index(plan: &ribn_core::RankStepPlan) -> Option<usize> {
    for seq in &plan.seqs {
        if seq.emit_token && !seq.token_ids.is_empty() {
            return Some(0);
        }
    }
    None
}

fn top5(logits: &[f32]) -> Vec<(u32, f32)> {
    let mut idx: Vec<u32> = (0..logits.len() as u32).collect();
    idx.sort_by(|&a, &b| {
        logits[b as usize]
            .partial_cmp(&logits[a as usize])
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    idx[..5].iter().map(|&i| (i, logits[i as usize])).collect()
}

fn kl_divergence(p: &[f32], q: &[f32]) -> f32 {
    let cpu_max = p.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let cuda_max = q.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let cpu_exp_sum: f32 = p.iter().map(|x| (x - cpu_max).exp()).sum();
    let cuda_exp_sum: f32 = q.iter().map(|x| (x - cuda_max).exp()).sum();
    let mut kl = 0.0f32;
    for (&x, &y) in p.iter().zip(q) {
        let px = (x - cpu_max).exp() / cpu_exp_sum;
        kl += px * ((x - cpu_max - cpu_exp_sum.ln()) - (y - cuda_max - cuda_exp_sum.ln()));
    }
    kl
}

fn maybe_truncate(cfg: &mut serde_json::Value) {
    if let Ok(n) = std::env::var("RIBN_TRUNCATE_LAYERS") {
        let n: usize = n.parse().expect("RIBN_TRUNCATE_LAYERS");
        let text = cfg.get_mut("text_config").expect("text_config");
        text["num_hidden_layers"] = serde_json::json!(n);
        let types = text["layer_types"].as_array().expect("layer_types").clone();
        text["layer_types"] = serde_json::json!(&types[..n]);
        text["num_kv_shared_layers"] = serde_json::json!(0);
        text["hidden_size_per_layer_input"] = serde_json::json!(0);
        eprintln!("[diag] truncated to {n} layers");
    }
}

#[test]
#[ignore = "diagnostic: needs snapshot + saved prompt ids + CUDA"]
#[allow(clippy::too_many_lines)]
fn e4b_rollout_divergence() {
    let dir = snapshot_dir();
    let ids_path = std::env::var("RIBN_ROLLOUT_IDS").expect("RIBN_ROLLOUT_IDS");
    let mut cases: Vec<serde_json::Value> =
        serde_json::from_str(&std::fs::read_to_string(&ids_path).expect("ids file"))
            .expect("ids json");
    if let Ok(n) = std::env::var("RIBN_ROLLOUT_CASES") {
        cases.truncate(n.parse().expect("RIBN_ROLLOUT_CASES"));
    }
    let mode = std::env::var("RIBN_ROLLOUT_MODE").unwrap_or_else(|_| "full".to_owned());
    eprintln!("[diag] mode={mode} cases={}", cases.len());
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
    let mut cpu = if mode == "cuda_only" {
        None
    } else {
        Some(
            CpuRefModelRunner::new(&arch, &plan, store.clone(), SCRATCH_BYTES).expect("cpu runner"),
        )
    };
    let mut cuda = CudaModelRunner::new(&arch, &plan, store, SCRATCH_BYTES, KV_PAGES, false)
        .expect("cuda runner");

    for case in &cases {
        let cid = case["id"].as_str().unwrap_or("?");
        let prompt: Vec<u32> = case["ids"]
            .as_array()
            .expect("ids array")
            .iter()
            .map(|v| v.as_u64().expect("id") as u32)
            .collect();
        eprintln!("[diag] case {cid} prompt_tokens={}", prompt.len());

        // Free-run CUDA.
        let mut cuda_tokens: Vec<u32> = Vec::new();
        let mut cuda_step0: Vec<f32> = Vec::new();
        let mut cuda_logits_at: Vec<Vec<f32>> = Vec::new();
        {
            let arena = PageArena::new(MemoryRegionId(0), PAGE_SIZE_64K, KV_PAGES).expect("arena");
            let mut sched = Scheduler::new(
                SchedulerConfig {
                    max_tokens_per_step: 256,
                    max_concurrency: 1,
                    max_model_len: 640,
                    ..SchedulerConfig::default()
                },
                plan.state_layout.clone(),
                arena,
            )
            .expect("scheduler");
            sched
                .enqueue(RequestSpec {
                    req_id: RequestId(0),
                    namespace: PrefixNamespace {
                        model_id: 1,
                        adapter_id: None,
                        tenant_salt: 0,
                    },
                    inputs: vec![InputSpan::Tokens(prompt.clone())],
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
            while let Some(step_plan) = sched.plan_step().expect("plan step") {
                let row = emitting_row_index(&step_plan);
                let (out, tensor) = cuda
                    .execute_step_with_logits(std::slice::from_ref(&step_plan))
                    .expect("cuda step");
                let row_logits = match row {
                    Some(row) => {
                        let all = cuda.backend().read_f32(&tensor.view).expect("cuda logits");
                        all[row * vocab..(row + 1) * vocab].to_vec()
                    }
                    None => Vec::new(),
                };
                if step == 0 || (cuda_step0.is_empty() && !row_logits.is_empty()) {
                    cuda_step0 = row_logits.clone();
                }
                cuda_logits_at.push(row_logits);
                for (_, toks) in &out.sampled_tokens {
                    cuda_tokens.extend_from_slice(toks);
                }
                sched.complete_step(out).expect("complete cuda");
                step += 1;
            }
        }

        eprintln!("[diag] cuda free-run done: {} tokens", cuda_tokens.len());
        if let Ok(dump) = std::env::var("RIBN_ROLLOUT_DUMP") {
            let write = |suffix: &str, v: &[f32]| {
                let bytes: Vec<u8> = v.iter().flat_map(|x| x.to_le_bytes()).collect();
                std::fs::write(format!("{dump}-{cid}-{suffix}.bin"), bytes).expect("dump");
            };
            write("cuda-step0", &cuda_step0);
        }
        eprintln!("[diag] cuda tokens: {cuda_tokens:?}");
        if mode == "cuda_only" {
            continue;
        }
        // Free-run CPU.
        let cpu = cpu.as_mut().expect("cpu runner in non-cuda_only mode");
        let mut cpu_tokens: Vec<u32> = Vec::new();
        let mut cpu_step0: Vec<f32> = Vec::new();
        let mut cpu_logits_at: Vec<Vec<f32>> = Vec::new();
        {
            let arena = PageArena::new(MemoryRegionId(0), PAGE_SIZE_64K, KV_PAGES).expect("arena");
            let mut sched = Scheduler::new(
                SchedulerConfig {
                    max_tokens_per_step: 256,
                    max_concurrency: 1,
                    max_model_len: 640,
                    ..SchedulerConfig::default()
                },
                plan.state_layout.clone(),
                arena,
            )
            .expect("scheduler");
            sched
                .enqueue(RequestSpec {
                    req_id: RequestId(0),
                    namespace: PrefixNamespace {
                        model_id: 1,
                        adapter_id: None,
                        tenant_salt: 0,
                    },
                    inputs: vec![InputSpan::Tokens(prompt.clone())],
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
            while let Some(step_plan) = sched.plan_step().expect("plan step") {
                let row = emitting_row_index(&step_plan);
                let (out, tensor) = cpu
                    .execute_step_with_logits(std::slice::from_ref(&step_plan))
                    .expect("cpu step");
                let row_logits = match row {
                    Some(row) => {
                        let all = cpu
                            .backend()
                            .read_tensor_f32(&tensor.view)
                            .expect("cpu logits");
                        all[row * vocab..(row + 1) * vocab].to_vec()
                    }
                    None => Vec::new(),
                };
                if step == 0 || (cpu_step0.is_empty() && !row_logits.is_empty()) {
                    cpu_step0 = row_logits.clone();
                }
                cpu_logits_at.push(row_logits);
                for (_, toks) in &out.sampled_tokens {
                    cpu_tokens.extend_from_slice(toks);
                }
                if mode == "step0" {
                    eprintln!("[diag] cpu step0 done");
                    if let Ok(dump) = std::env::var("RIBN_ROLLOUT_DUMP") {
                        let bytes: Vec<u8> =
                            cpu_step0.iter().flat_map(|x| x.to_le_bytes()).collect();
                        std::fs::write(format!("{dump}-{cid}-cpu-step0.bin"), bytes)
                            .expect("cpu dump");
                    }
                    break;
                }
                sched.complete_step(out).expect("complete cpu");
                step += 1;
            }
        }

        println!(
            "cuda tokens: {:?}",
            &cuda_tokens[..cuda_tokens.len().min(16)]
        );
        println!("cpu  tokens: {:?}", &cpu_tokens[..cpu_tokens.len().min(16)]);
        println!("step0 cuda top5: {:?}", top5(&cuda_step0));
        println!("step0 cpu  top5: {:?}", top5(&cpu_step0));
        println!(
            "step0 kl={} argmax_match={}",
            kl_divergence(&cpu_step0, &cuda_step0),
            top5(&cpu_step0)[0].0 == top5(&cuda_step0)[0].0
        );
        let common = cuda_tokens
            .iter()
            .zip(&cpu_tokens)
            .take_while(|(a, b)| a == b)
            .count();
        println!(
            "common prefix: {common} (cuda len {}, cpu len {})",
            cuda_tokens.len(),
            cpu_tokens.len()
        );
        if common < cuda_tokens.len().min(cpu_tokens.len())
            && cuda_logits_at.get(common).is_some_and(|v| !v.is_empty())
            && cpu_logits_at.get(common).is_some_and(|v| !v.is_empty())
        {
            let (c_row, u_row) = (&cuda_logits_at[common], &cpu_logits_at[common]);
            println!("first divergence at generated index {common}");
            println!("  cuda top5: {:?}", top5(c_row));
            println!("  cpu  top5: {:?}", top5(u_row));
            let margin = top5(u_row)[0].1 - top5(u_row)[1].1;
            println!("  cpu top1-top2 margin: {margin}");
            println!("  kl at divergence: {}", kl_divergence(u_row, c_row));
        }
        // Per-step KL over the shared prefix (free-run logits comparable
        // only while prefixes agree).
        let mut max_kl = 0.0f32;
        for i in 0..common {
            if cpu_logits_at[i].is_empty() || cuda_logits_at[i].is_empty() {
                continue;
            }
            let kl = kl_divergence(&cpu_logits_at[i], &cuda_logits_at[i]);
            if kl > max_kl {
                max_kl = kl;
            }
        }
        println!("max KL over shared prefix: {max_kl}");
    }
    println!("rollout divergence diagnostic complete");
}
