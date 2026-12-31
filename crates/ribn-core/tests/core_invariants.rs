//! Comprehensive unit & invariant tests for `ribn-core` (Milestone 1 foundation).

use std::collections::BTreeMap;
use std::sync::Arc;

use llguidance::toktrie::{TokRxInfo, TokTrie, TokenId, TokenizerEnv};
use ribn_core::dtype::{
    bf16_to_f32, f32_to_bf16, f32_to_fp16, fp8_e4m3_to_f32, fp8_e5m2_to_f32, fp16_to_f32,
};
use ribn_core::{
    AttnMeta, BufferRef, CpuRefBackend, DType, DeviceSlice, FenceId, FinishReason, GpuOps,
    GrammarFactory, GrammarMaskHandle, InsertOutcome, KvBlockPool, MemoryRegionId, MoeRoutingBuf,
    PAGE_SIZE_64K, PAGE_SIZE_128K, PageArena, PageId, PrefixNamespace, RadixCache, RecurrentMeta,
    RecurrentPool, RequestId, RequestSpec, ResidencyClass, RibnError, RopeSpec,
    SafeTensorsProvider, SamplingParams, Scheduler, SchedulerConfig, StateLayout, StateSlotId,
    StateSlotSpec, StepEvent, StepOutput, StopMatcher, TensorView, TensorViewMut,
    Utf8StreamDecoder, WeightFormat, WeightStore, WeightView, apply_mask_to_logits, kl_divergence,
    masked_greedy_argmax, max_top_k_logprob_diff, sample_from_logits, sampling_uniform,
    top_logprobs_for_row,
};

fn ns(tenant_salt: u64) -> PrefixNamespace {
    PrefixNamespace {
        model_id: 1,
        adapter_id: None,
        tenant_salt,
    }
}

fn simple_kv_layout(block_tokens: u32, kv_heads: u32, head_dim: u32) -> StateLayout {
    StateLayout::new(
        vec![StateSlotSpec::KvCache {
            num_kv_heads: kv_heads,
            head_dim,
            dtype: DType::Bf16,
            unified_k_as_v: false,
            window: None,
            prefix_cacheable: true,
        }],
        block_tokens,
    )
    .unwrap()
}

#[test]
fn e4m3fn_matches_the_format_for_every_byte() {
    for bits in 0..=u8::MAX {
        let sign = if bits & 0x80 == 0 { 1. } else { -1. };
        let exp = i32::from((bits >> 3) & 15);
        let fraction = f32::from(bits & 7) / 8.;
        let expected = match (exp, bits & 7) {
            (15, 7) => f32::NAN,
            (0, _) => sign * fraction * 2f32.powi(-6),
            _ => sign * (1. + fraction) * 2f32.powi(exp - 7),
        };
        assert_eq!(
            fp8_e4m3_to_f32(bits).to_bits(),
            expected.to_bits(),
            "{bits:#x}"
        );
    }
}

#[test]
fn dtype_conversions_and_quant_formats() {
    for &v in &[0.0_f32, -0.0, 1.0, -3.5, 128.25, 65504.0, 1e-4] {
        let bf = bf16_to_f32(f32_to_bf16(v));
        assert!(
            (bf - v).abs() <= v.abs() * 0.01 + 1e-4,
            "bf16 mismatch for {v}: {bf}"
        );
        let fp16 = fp16_to_f32(f32_to_fp16(v));
        assert!(
            (fp16 - v).abs() <= v.abs() * 0.002 + 1e-4,
            "fp16 mismatch for {v}: {fp16}"
        );
    }
    assert!(bf16_to_f32(f32_to_bf16(f32::NAN)).is_nan());
    assert!(fp16_to_f32(f32_to_fp16(f32::INFINITY)).is_infinite());
    // Halfway to the first FP16 subnormal ties to zero, not the whole bin.
    let midpoint = 2f32.powi(-25);
    assert_eq!(f32_to_fp16(midpoint), 0);
    assert_eq!(f32_to_fp16(midpoint.next_up()), 1);
    assert_eq!(f32_to_fp16(-midpoint.next_up()), 0x8001);
    assert!((fp8_e5m2_to_f32(0x3c) - 1.0).abs() < 1e-6); // exp=15, mant=0

    assert_eq!(
        WeightFormat::Dense(DType::Bf16)
            .payload_bytes(1024)
            .unwrap(),
        2048
    );
    assert_eq!(
        WeightFormat::Mxfp8 { block_size: 32 }
            .payload_bytes(1024)
            .unwrap(),
        1024
    );
    assert_eq!(
        WeightFormat::Mxfp8 { block_size: 32 }
            .scale_count(1024)
            .unwrap(),
        32
    );
    assert_eq!(
        WeightFormat::Nvfp4 { block_size: 16 }
            .payload_bytes(1024)
            .unwrap(),
        512
    );
    assert_eq!(
        WeightFormat::Nvfp4 { block_size: 16 }
            .scale_count(1024)
            .unwrap(),
        64
    );
    assert!(
        WeightFormat::Nvfp4 { block_size: 16 }
            .payload_bytes(15)
            .is_err()
    );
}

#[test]
fn page_arena_fence_gated_reclamation_and_conservation() {
    // Reject invalid page sizes
    assert!(PageArena::new(MemoryRegionId(0), 4096, 16).is_err());
    assert!(PageArena::new(MemoryRegionId(0), PAGE_SIZE_64K, 0).is_err());

    let mut arena = PageArena::new(MemoryRegionId(7), PAGE_SIZE_64K, 8).unwrap();
    assert_eq!(arena.free_pages(), 8);
    assert_eq!(arena.total_bytes(), 8 * PAGE_SIZE_64K);

    let p1 = arena.alloc_pages(5).unwrap();
    let p2 = arena.alloc_pages(3).unwrap();
    assert_eq!(arena.free_pages(), 0);
    assert_eq!(arena.in_use_pages(), 8);
    assert!(arena.alloc_pages(1).is_err());

    // Defer free at fence 10: pages must NOT be allocatable before fence 10 retires!
    arena.free_deferred(FenceId(10), p1.clone()).unwrap();
    assert_eq!(arena.free_pages(), 0);
    assert_eq!(arena.pending_free_pages(), 5);
    assert_eq!(arena.in_use_pages(), 3);
    assert!(arena.alloc_pages(1).is_err());

    // Double-free of pending page must be rejected.
    assert!(arena.free_deferred(FenceId(11), vec![p1[0]]).is_err());

    // Retiring fence 9 does NOT reclaim fence 10 pages.
    assert_eq!(arena.retire_fence(FenceId(9)), 0);
    assert_eq!(arena.free_pages(), 0);

    // Retiring fence 10 reclaims all 5 pages immediately.
    assert_eq!(arena.retire_fence(FenceId(10)), 5);
    assert_eq!(arena.free_pages(), 5);
    assert_eq!(arena.pending_free_pages(), 0);

    // Freeing at already-retired fence 10 returns immediately to free_list.
    arena.free_deferred(FenceId(10), p2).unwrap();
    assert_eq!(arena.free_pages(), 8);
    assert_eq!(arena.in_use_pages(), 0);
    assert_eq!(arena.pending_free_pages(), 0);

    // A nonempty free list must not allow the contiguous-run allocator to
    // select a lower-numbered page that is still pending retirement.
    let pending = arena.alloc_pages(2).unwrap();
    arena.free_deferred(FenceId(20), pending.clone()).unwrap();
    let live = arena.alloc_pages(2).unwrap();
    assert!(live.iter().all(|page| !pending.contains(page)));
    assert_eq!(arena.free_pages(), 4);
    assert_eq!(arena.pending_free_pages(), 2);

    // A rejected duplicate-containing batch must leave every page live.
    assert!(arena.free_immediate(vec![live[0], live[0]]).is_err());
    assert_eq!(arena.in_use_pages(), 2);
    arena.free_immediate(live).unwrap();
    assert_eq!(arena.retire_fence(FenceId(20)), 2);
    assert_eq!(arena.free_pages(), 8);
    assert!(PageArena::from_bytes(MemoryRegionId(0), 0, PAGE_SIZE_64K).is_err());
}

#[test]
fn state_layout_supports_hybrid_2026_models_and_exact_page_packing() {
    // Gemma 4 style: 5 SWA slots + 1 Global slot with V = K, exact 64 KiB page packing!
    // Each SWA slot: 2 kv_heads * 256 head_dim * 2 bytes (BF16) * 2 (K+V) = 2048 B/tok
    // 5 SWA slots * 2048 B/tok * 16 tok/block = 163,840 B? Use 8 SWA slots -> 262,144 B = 4 * 64 KiB!
    // Global slot (V=K): 2 kv_heads * 512 head_dim * 2 bytes * 1 (K only) = 2048 B/tok
    // 2 global slots * 2048 B/tok * 16 tok/block = 65,536 B = 1 * 64 KiB!
    let mut slots = Vec::new();
    for _ in 0..8 {
        slots.push(StateSlotSpec::KvCache {
            num_kv_heads: 2,
            head_dim: 256,
            dtype: DType::Bf16,
            unified_k_as_v: false,
            window: Some(1024),
            prefix_cacheable: true,
        });
    }
    for _ in 0..2 {
        slots.push(StateSlotSpec::KvCache {
            num_kv_heads: 2,
            head_dim: 512,
            dtype: DType::Bf16,
            unified_k_as_v: true,
            window: None,
            prefix_cacheable: true,
        });
    }
    let gemma_layout = StateLayout::new(slots, 16).unwrap();
    gemma_layout
        .verify_exact_kv_page_packing(PAGE_SIZE_64K)
        .unwrap();
    let groups = gemma_layout.kv_groups(PAGE_SIZE_64K);
    assert_eq!(groups.len(), 2);
    assert_eq!(groups[0].pages_per_block, 4); // SWA group = 256 KiB = 4 * 64 KiB
    assert_eq!(groups[1].pages_per_block, 1); // Global V=K group = 64 KiB = 1 * 64 KiB

    // Qwen4-35B-A3B style hybrid: GDN recurrent + QSA KV + SparseIndexer
    let qwen4_layout = StateLayout::new(
        vec![
            StateSlotSpec::Recurrent {
                bytes_per_request: 131_072,
                supports_rollback: false,
            },
            StateSlotSpec::KvCache {
                num_kv_heads: 4,
                head_dim: 128,
                dtype: DType::Bf16,
                unified_k_as_v: false,
                window: None,
                prefix_cacheable: true,
            },
            StateSlotSpec::SparseIndexer {
                tokens_per_entry: 4,
                bytes_per_entry: 1280,
            },
        ],
        32,
    )
    .unwrap();

    let mut arena = PageArena::new(MemoryRegionId(0), PAGE_SIZE_128K, 16).unwrap();
    let kv_pool = KvBlockPool::new(&qwen4_layout, PAGE_SIZE_128K);
    assert_eq!(qwen4_layout.pages_for_sequence(32, PAGE_SIZE_128K), 3);
    let rec_pool = RecurrentPool::new(&qwen4_layout, PAGE_SIZE_128K);

    let kv_blk = kv_pool
        .alloc_block(&mut arena, kv_pool.groups()[0].group_id)
        .unwrap();
    let rec_pages = rec_pool.alloc_request(&mut arena).unwrap();
    assert!(arena.in_use_pages() > 0);

    kv_pool.free_block(&mut arena, FenceId(1), kv_blk).unwrap();
    rec_pool
        .free_request(&mut arena, FenceId(1), rec_pages)
        .unwrap();
    arena.retire_fence(FenceId(1));
    assert_eq!(arena.free_pages(), 16);
}

#[test]
fn salted_radix_cache_enforces_tenant_isolation_and_lru_leaf_eviction() {
    let mut cache = RadixCache::new(4).unwrap();
    let tenant_a = ns(100);
    let tenant_b = ns(200);
    let adapter_a = PrefixNamespace {
        model_id: 1,
        adapter_id: Some(7),
        tenant_salt: 100,
    };

    // Insert [1,2,3,4] -> [5,6,7,8] under tenant A
    let n1 = match cache
        .insert_block(tenant_a, None, vec![1, 2, 3, 4], vec![PageId(0)])
        .unwrap()
    {
        InsertOutcome::Inserted { node_id } => node_id,
        InsertOutcome::Deduplicated { .. } => panic!("expected fresh insert"),
    };
    let n2 = match cache
        .insert_block(tenant_a, Some(n1), vec![5, 6, 7, 8], vec![PageId(1)])
        .unwrap()
    {
        InsertOutcome::Inserted { node_id } => node_id,
        InsertOutcome::Deduplicated { .. } => panic!("expected fresh insert"),
    };

    // Deduplication returns duplicate pages for deferred free
    match cache
        .insert_block(tenant_a, None, vec![1, 2, 3, 4], vec![PageId(99)])
        .unwrap()
    {
        InsertOutcome::Deduplicated {
            node_id,
            duplicate_pages,
        } => {
            assert_eq!(node_id, n1);
            assert_eq!(duplicate_pages, vec![PageId(99)]);
        }
        InsertOutcome::Inserted { .. } => panic!("expected deduplication"),
    }
    cache.unpin_nodes(&[n1]).unwrap(); // release duplicate pin

    // Tenant A matches 8 tokens (when leave_at_least_one_token=true, prompt len 9 matches 8)
    let hit_a = cache.match_prefix(tenant_a, &[1, 2, 3, 4, 5, 6, 7, 8, 9], true);
    assert_eq!(hit_a.matched_tokens, 8);
    assert_eq!(hit_a.pages, vec![PageId(0), PageId(1)]);

    // Tenant B and adapter_id=Some(7) MUST get zero prefix match (zero cross-tenant sharing!)
    assert_eq!(
        cache
            .match_prefix(tenant_b, &[1, 2, 3, 4, 5, 6, 7, 8, 9], true)
            .matched_tokens,
        0
    );
    assert_eq!(
        cache
            .match_prefix(adapter_a, &[1, 2, 3, 4, 5, 6, 7, 8, 9], true)
            .matched_tokens,
        0
    );

    // Pinned nodes cannot be evicted
    assert_eq!(
        cache.evict_lru_pages(2).len(),
        0,
        "pinned nodes must not be evicted"
    );

    // Unpin n2 then n1: leaf n2 evicts first, exposing n1 as a leaf which then evicts too.
    cache.unpin_nodes(&[n2, n1]).unwrap();
    let evicted = cache.evict_lru_pages(2);
    assert_eq!(evicted, vec![PageId(1), PageId(0)]);
    assert_eq!(cache.node_count(), 0);
    assert_eq!(cache.cached_pages(), 0);
}

#[test]
fn scheduler_fail_fast_capacity_validation() {
    let layout = simple_kv_layout(16, 4, 128); // 4*128*2*2 = 2048 B/tok * 16 = 32 KiB -> 1 page/block
    let arena = PageArena::new(MemoryRegionId(0), PAGE_SIZE_64K, 4).unwrap(); // max 4 blocks = 64 tokens
    let cfg = SchedulerConfig {
        max_tokens_per_step: 64,
        max_concurrency: 2,
        max_model_len: 64, // needs 4 pages * 2 concurrency = 8 pages > 4!
        max_wait_steps: 4,
        prefill_cap_when_decoding: 0,
        fixed_prefill_chunk: None,
    };
    let Err(err) = Scheduler::new(cfg, layout, arena) else {
        panic!("expected CapacityExceeded");
    };
    let msg = err.to_string();
    assert!(
        msg.contains("max_feasible_concurrency=1"),
        "unexpected error: {msg}"
    );
    assert!(
        msg.contains("max_feasible_model_len=64"),
        "unexpected error: {msg}"
    );
}

#[test]
fn scheduler_chunked_prefill_lpm_aging_and_grammar() {
    let layout = simple_kv_layout(4, 2, 64);
    let arena = PageArena::new(MemoryRegionId(0), PAGE_SIZE_64K, 64).unwrap();
    let cfg = SchedulerConfig {
        max_tokens_per_step: 6,
        max_concurrency: 4,
        max_model_len: 32,
        max_wait_steps: 3,
        prefill_cap_when_decoding: 0,
        fixed_prefill_chunk: None,
    };
    let mut sched = Scheduler::new(cfg, layout, arena).unwrap();

    // Seed prefix [10,11,12,13] into RadixCache via request 1
    sched
        .enqueue(RequestSpec {
            req_id: RequestId(1),
            namespace: ns(1),
            prompt: vec![10, 11, 12, 13, 14, 15, 16, 17],
            sampling: SamplingParams {
                max_tokens: 2,
                ..SamplingParams::default()
            },
            eos_token_ids: vec![999],
            grammar_mask: None,
        })
        .unwrap();

    // Step 1: strict budget caps prefill chunk to 6 tokens (out of 8) -> emit_token = false
    let p1 = sched.plan_step().unwrap().unwrap();
    assert_eq!(p1.total_tokens(), 6);
    assert!(!p1.seqs[0].emit_token);
    sched
        .complete_step(StepOutput {
            step_id: p1.step_id,
            fence_id: FenceId(1),
            sampled_tokens: vec![],
            top_logprobs: None,
        })
        .unwrap();

    // Step 2: remaining 2 prefill tokens -> emit_token = true, produces token 50
    let p2 = sched.plan_step().unwrap().unwrap();
    assert_eq!(p2.seqs[0].token_ids, vec![16, 17]);
    assert!(p2.seqs[0].emit_token);
    sched
        .complete_step(StepOutput {
            step_id: p2.step_id,
            fence_id: FenceId(2),
            sampled_tokens: vec![(1, vec![50])],
            top_logprobs: None,
        })
        .unwrap();

    sched
        .enqueue(RequestSpec {
            req_id: RequestId(2),
            namespace: ns(1),
            prompt: vec![10, 11, 12, 13, 88],
            sampling: SamplingParams {
                max_tokens: 1,
                ..SamplingParams::default()
            },
            eos_token_ids: vec![999],
            grammar_mask: Some(GrammarMaskHandle(42)),
        })
        .unwrap();

    let p3 = sched.plan_step().unwrap().unwrap();
    assert_eq!(p3.seqs[1].grammar_mask, Some(GrammarMaskHandle(42)));
    // Request 1 gets decode priority (1 token) + Request 2 gets prefix hit of 4 tokens, so only 1 token computed!
    assert_eq!(p3.seqs.len(), 2);
    assert_eq!(p3.seqs[0].req_id, 1);
    assert_eq!(p3.seqs[0].token_ids, vec![50]);
    assert_eq!(p3.seqs[1].req_id, 2);
    assert_eq!(p3.seqs[1].position_offset, 4);
    assert_eq!(p3.seqs[1].token_ids, vec![88]);

    let events = sched
        .complete_step(StepOutput {
            step_id: p3.step_id,
            fence_id: FenceId(3),
            sampled_tokens: vec![(1, vec![51]), (2, vec![52])],
            top_logprobs: None,
        })
        .unwrap();
    assert!(events.iter().any(|e| matches!(
        e,
        StepEvent::Finished {
            req_id: RequestId(1),
            reason: FinishReason::Length,
            ..
        }
    )));
    assert!(events.iter().any(|e| matches!(
        e,
        StepEvent::Finished {
            req_id: RequestId(2),
            reason: FinishReason::Length,
            ..
        }
    )));
}

#[test]
fn scheduler_stress_1000_requests_with_prefix_eviction_and_cancellations_leaks_zero_pages() {
    let layout = simple_kv_layout(4, 2, 64);
    let total_pages = 16u32;
    let arena = PageArena::new(MemoryRegionId(0), PAGE_SIZE_64K, total_pages).unwrap();
    let cfg = SchedulerConfig {
        max_tokens_per_step: 16,
        max_concurrency: 4,
        max_model_len: 16,
        max_wait_steps: 4,
        prefill_cap_when_decoding: 0,
        fixed_prefill_chunk: None,
    };
    let mut sched = Scheduler::new(cfg, layout, arena).unwrap();

    let mut next_id = 1u64;
    let mut fence = 1u64;
    let mut rng_state = 0x1234_5678_9abc_def0_u64;
    let mut next_rand = || {
        rng_state ^= rng_state << 13;
        rng_state ^= rng_state >> 7;
        rng_state ^= rng_state << 17;
        rng_state
    };

    for batch in 0..250 {
        for _ in 0..4 {
            let tenant = (next_rand() % 3) + 1;
            let prompt_len = 4 + ((next_rand() % 5) as usize);
            let mut prompt = vec![100, 101, 102, 103];
            for j in 4..prompt_len {
                prompt.push(((next_rand() % 20) as u32) + (j as u32));
            }
            sched
                .enqueue(RequestSpec {
                    req_id: RequestId(next_id),
                    namespace: ns(tenant),
                    prompt,
                    sampling: SamplingParams {
                        max_tokens: 4,
                        ..SamplingParams::default()
                    },
                    eos_token_ids: vec![999],
                    grammar_mask: if next_id.is_multiple_of(5) {
                        Some(GrammarMaskHandle(next_id))
                    } else {
                        None
                    },
                })
                .unwrap();
            next_id += 1;
        }

        // Run a few steps and randomly cancel a mid-stream request
        for step_round in 0..3 {
            if let Some(plan) = sched.plan_step().unwrap() {
                assert!(plan.total_tokens() <= 16);
                let sampled: Vec<(u64, Vec<u32>)> = plan
                    .seqs
                    .iter()
                    .filter(|s| s.emit_token)
                    .map(|s| (s.req_id, vec![(batch as u32 % 50) + 1]))
                    .collect();
                sched
                    .complete_step(StepOutput {
                        step_id: plan.step_id,
                        fence_id: FenceId(fence),
                        sampled_tokens: sampled,
                        top_logprobs: None,
                    })
                    .unwrap();
                fence += 1;
                if step_round == 1 && !plan.seqs.is_empty() {
                    let victim = RequestId(plan.seqs[0].req_id);
                    let _ = sched.cancel_request(victim).unwrap();
                }
            }
        }
    }

    // Drain all remaining waiting/running requests
    while let Some(plan) = sched.plan_step().unwrap() {
        let sampled: Vec<(u64, Vec<u32>)> = plan
            .seqs
            .iter()
            .filter(|s| s.emit_token)
            .map(|s| (s.req_id, vec![999])) // EOS
            .collect();
        sched
            .complete_step(StepOutput {
                step_id: plan.step_id,
                fence_id: FenceId(fence),
                sampled_tokens: sampled,
                top_logprobs: None,
            })
            .unwrap();
        fence += 1;
    }

    assert_eq!(sched.running_len(), 0);
    assert_eq!(sched.waiting_len(), 0);
    sched.flush_unpinned_prefix_cache().unwrap();
    sched.retire_fence(FenceId(fence + 1));
    assert_eq!(sched.arena().free_pages(), total_pages as usize);
    assert_eq!(sched.arena().in_use_pages(), 0);
    assert_eq!(sched.arena().pending_free_pages(), 0);
}

struct ByteTokEnv {
    trie: TokTrie,
}

impl TokenizerEnv for ByteTokEnv {
    fn tok_trie(&self) -> &TokTrie {
        &self.trie
    }

    fn tokenize_bytes(&self, s: &[u8]) -> Vec<TokenId> {
        s.iter().map(|&b| TokenId::from(b)).collect()
    }
}

#[test]
fn llguidance_cancellable_json_schema_and_cancellation() {
    // Byte-level vocab: tokens 0..=255 are raw bytes, token 256 is EOS.
    let mut words: Vec<Vec<u8>> = (0u8..=255).map(|b| vec![b]).collect();
    words.push(Vec::new()); // 256 = EOS
    let info = TokRxInfo::new(257, 256);
    let trie = TokTrie::from(&info, &words);
    let tok_env: llguidance::toktrie::TokEnv = Arc::new(ByteTokEnv { trie });

    let factory = GrammarFactory::new(&tok_env).unwrap();
    let schema = serde_json::json!({
        "type": "object",
        "properties": { "ok": { "type": "boolean" } },
        "required": ["ok"],
        "additionalProperties": false
    });
    let mut grammar = factory.compile_json_schema(schema).unwrap();

    // Step through valid JSON `{"ok":true}` byte-by-byte verifying mask allows each byte
    for &b in br#"{"ok":true}"# {
        let mask = grammar.compute_mask_or_eos().unwrap();
        assert!(
            mask.is_allowed(u32::from(b)),
            "byte {:?} should be allowed",
            b as char
        );
        let mut logits = vec![1.25_f32; 257];
        apply_mask_to_logits(&mask, &mut logits);
        assert!((logits[usize::from(b)] - 1.25_f32).abs() < 1e-6);
        assert!(logits[256].is_infinite() && logits[256].is_sign_negative());
        grammar.consume_token(u32::from(b)).unwrap();
    }
    assert!(grammar.is_accepting().unwrap());
    let final_mask = grammar.compute_mask_or_eos().unwrap();
    assert!(final_mask.is_allowed(256)); // EOS allowed!

    // Verify cancellation handle aborts cleanly on mid-stream disconnect
    let mut g2 = factory
        .compile_json_schema(serde_json::json!({"type": "string"}))
        .unwrap();
    let handle = g2.cancel_handle();
    handle.cancel();
    assert!(g2.is_cancelled());
    assert!(matches!(
        g2.compute_mask_or_eos(),
        Err(RibnError::Cancelled)
    ));
}

fn byte_factory_for_mask_tests() -> GrammarFactory {
    let mut words: Vec<Vec<u8>> = (0u8..=255).map(|b| vec![b]).collect();
    words.push(Vec::new()); // 256 = EOS
    let info = TokRxInfo::new(257, 256);
    let trie = TokTrie::from(&info, &words);
    let tok_env: llguidance::toktrie::TokEnv = Arc::new(ByteTokEnv { trie });
    GrammarFactory::new(&tok_env).unwrap()
}

#[test]
fn masked_greedy_argmax_respects_mask_softcap_and_fails_closed() {
    let factory = byte_factory_for_mask_tests();
    let mut grammar = factory
        .compile_json_schema(serde_json::json!({"type": "string"}))
        .unwrap();
    let mask = grammar.compute_mask_or_eos().unwrap();
    // Disallowed token has the top logit; the opening quote is allowed.
    let mut logits = vec![0.0_f32; 257];
    logits[u32::from(b'x') as usize] = 10.0;
    logits[u32::from(b'"') as usize] = 5.0;
    assert!(!mask.is_allowed(u32::from(b'x')));
    assert_eq!(
        masked_greedy_argmax(&logits, None, &mask),
        Some(u32::from(b'"'))
    );
    // Softcap is monotonic: same pick under capping.
    assert_eq!(
        masked_greedy_argmax(&logits, Some(30.0), &mask),
        Some(u32::from(b'"'))
    );
    // Drive the grammar to completion (`""`): only EOS remains allowed, and
    // with its logit at -inf the masked argmax must fail closed (None).
    for &b in br#""""# {
        grammar.consume_token(u32::from(b)).unwrap();
    }
    let final_mask = grammar.compute_mask_or_eos().unwrap();
    let dead = vec![f32::NEG_INFINITY; 257];
    assert_eq!(masked_greedy_argmax(&dead, None, &final_mask), None);
}

/// Minimal byte-level [`TokenizerBridge`] for `GrammarFactory::from_bridge`.
struct ByteBridge;

impl ribn_core::TokenizerBridge for ByteBridge {
    fn encode(&self, text: &str, _add_special_tokens: bool) -> ribn_core::Result<Vec<u32>> {
        Ok(text.bytes().map(u32::from).collect())
    }

    fn token_bytes(&self, token_id: u32) -> ribn_core::Result<Vec<u8>> {
        if token_id < 256 {
            Ok(vec![u8::try_from(token_id).expect("byte-range id")])
        } else {
            Ok(Vec::new()) // EOS and beyond decode to no text bytes
        }
    }

    fn eos_token_ids(&self) -> &[u32] {
        static EOS: &[u32] = &[256];
        EOS
    }

    fn vocab_size(&self) -> usize {
        257
    }
}

#[test]
fn grammar_factory_from_bridge_compiles_and_masks() {
    let factory = GrammarFactory::from_bridge(Arc::new(ByteBridge)).unwrap();
    let mut grammar = factory
        .compile_json_schema(serde_json::json!({
            "type": "object",
            "properties": { "ok": { "type": "boolean" } },
            "required": ["ok"],
            "additionalProperties": false
        }))
        .unwrap();
    let mask = grammar.compute_mask_or_eos().unwrap();
    assert!(mask.is_allowed(u32::from(b'{')));
    assert!(!mask.is_allowed(u32::from(b'x')));
    grammar.consume_token(u32::from(b'{')).unwrap();
}

#[test]
fn sampling_uniform_is_deterministic_and_position_sensitive() {
    for position in [0, 1, 63, 10_000] {
        let u = sampling_uniform(42, position);
        assert_eq!(u.to_bits(), sampling_uniform(42, position).to_bits());
        assert!((0.0..1.0).contains(&u), "uniform {u} out of [0,1)");
    }
    assert_ne!(
        sampling_uniform(42, 7).to_bits(),
        sampling_uniform(42, 8).to_bits()
    );
    assert_ne!(
        sampling_uniform(42, 7).to_bits(),
        sampling_uniform(43, 7).to_bits()
    );
}

#[test]
fn sample_from_logits_greedy_softcap_and_temperature() {
    let greedy = SamplingParams::default();
    // Ties resolve to the lowest id; non-finite logits are excluded.
    assert_eq!(
        sample_from_logits(
            &[1.0, 5.0, 5.0, f32::NEG_INFINITY],
            None,
            None,
            &greedy,
            0.0
        ),
        Some(1)
    );
    assert_eq!(
        sample_from_logits(&[f32::NAN, -1.0, -2.0], None, None, &greedy, 0.0),
        Some(1)
    );
    assert_eq!(
        sample_from_logits(&[f32::NEG_INFINITY, f32::NAN], None, None, &greedy, 0.0),
        None
    );
    // Softcap is monotonic: the capped argmax matches the raw argmax.
    assert_eq!(
        sample_from_logits(&[100.0, 99.0], Some(30.0), None, &greedy, 0.0),
        Some(0)
    );

    // Temperature flattens the distribution: same draw, different pick.
    let warm = SamplingParams {
        temperature: 1.0,
        ..SamplingParams::default()
    };
    let hot = SamplingParams {
        temperature: 10.0,
        ..SamplingParams::default()
    };
    assert_eq!(
        sample_from_logits(&[2.0, 0.0], None, None, &warm, 0.7),
        Some(0)
    );
    assert_eq!(
        sample_from_logits(&[2.0, 0.0], None, None, &hot, 0.7),
        Some(1)
    );
    // Top-k = 1 at any temperature is exactly the argmax.
    let top1 = SamplingParams {
        temperature: 2.0,
        top_k: 1,
        ..SamplingParams::default()
    };
    assert_eq!(
        sample_from_logits(&[0.0, 3.0], None, None, &top1, 0.99),
        Some(1)
    );
}

#[test]
fn sample_from_logits_top_p_and_top_k_truncation() {
    // Probabilities 0.6 / 0.3 / 0.1 at temperature 1.
    let logits = [0.6f32.ln(), 0.3f32.ln(), 0.1f32.ln()];
    let nucleus = SamplingParams {
        temperature: 1.0,
        top_p: 0.5,
        ..SamplingParams::default()
    };
    // Nucleus is {token 0} alone: every draw lands there.
    assert_eq!(
        sample_from_logits(&logits, None, None, &nucleus, 0.99),
        Some(0)
    );
    let wide = SamplingParams {
        temperature: 1.0,
        top_p: 0.95,
        ..SamplingParams::default()
    };
    assert_eq!(
        sample_from_logits(&logits, None, None, &wide, 0.99),
        Some(2)
    );
    // Top-k = 2 excludes token 2 even for extreme draws.
    let top2 = SamplingParams {
        temperature: 1.0,
        top_k: 2,
        ..SamplingParams::default()
    };
    assert_eq!(
        sample_from_logits(&logits, None, None, &top2, 0.999),
        Some(1)
    );
    assert_eq!(sample_from_logits(&logits, None, None, &top2, 0.0), Some(0));
}

#[test]
fn sample_from_logits_mask_restricts_stochastic_pick() {
    let factory = byte_factory_for_mask_tests();
    let mut grammar = factory
        .compile_json_schema(serde_json::json!({"type": "string"}))
        .unwrap();
    let mask = grammar.compute_mask_or_eos().unwrap();
    // The disallowed byte dominates the raw logits; sampling must never
    // pick it, at any temperature.
    let mut logits = vec![0.0_f32; 257];
    logits[u32::from(b'x') as usize] = 10.0;
    logits[u32::from(b'"') as usize] = 1.0;
    let params = SamplingParams {
        temperature: 1.0,
        ..SamplingParams::default()
    };
    for step in 0..32 {
        let u = sampling_uniform(7, step);
        let pick = sample_from_logits(&logits, None, Some(&mask), &params, u).unwrap();
        assert_ne!(pick, u32::from(b'x'));
    }
}

#[test]
fn parity_metrics_reject_invalid_logits_in_either_row() {
    for bad in [
        &[][..],
        &[0.0, 1.0],
        &[f32::NAN],
        &[f32::INFINITY],
        &[f32::NEG_INFINITY],
    ] {
        for (a, b) in [(bad, &[0.0][..]), (&[0.0][..], bad)] {
            assert!(kl_divergence(a, b).is_err());
            assert!(max_top_k_logprob_diff(a, b, 1).is_err());
        }
    }
    assert!(kl_divergence(&[], &[]).is_err());
}

#[test]
fn kl_preserves_small_tail_mass_across_a_full_vocabulary() {
    // Each individual tail term rounds away when added to 1 in f32, but
    // together they put the candidate beyond the real-model KL limit.
    let mut reference = vec![-1000.0; 262_144];
    let mut candidate = vec![-19.0; reference.len()];
    reference[0] = 0.0;
    candidate[0] = 0.0;
    let expected = (262_143.0 * (-19.0_f64).exp()).ln_1p();
    let kl = kl_divergence(&reference, &candidate).unwrap();
    assert!(kl > 0.001 && (kl - expected).abs() < 1e-10, "KL {kl}");
    assert!(kl_divergence(&candidate, &reference).unwrap() > 1.0);
}

#[test]
fn log_normalization_keeps_the_shift_out_of_the_sum() {
    let uniform = [f32::MAX; 2];
    assert_eq!(
        ribn_core::log_softmax(&uniform),
        ribn_core::log_softmax(&[0.0; 2])
    );
    assert!(kl_divergence(&uniform, &[0.0; 2]).unwrap().abs() < f64::EPSILON);
    let diff = max_top_k_logprob_diff(&[0.0, 0.0], &[0.0, 1e-8], 2).unwrap();
    assert!((diff - 5e-9).abs() < 1e-14);
}

#[test]
fn top_logprobs_for_row_matches_reference_log_softmax() {
    let logits = [1.0_f32, 2.0, -0.5, 0.25];
    let reference = ribn_core::log_softmax(&logits);
    let top = top_logprobs_for_row(&logits, None, None, 4);
    assert_eq!(top.len(), 4);
    // Descending order, lowest id on ties.
    assert_eq!(
        top.iter().map(|(id, _)| *id).collect::<Vec<_>>(),
        vec![1, 0, 3, 2]
    );
    for (id, lp) in &top {
        assert!(
            (lp - reference[*id as usize]).abs() < 1e-6,
            "token {id}: {lp} vs reference {}",
            reference[*id as usize]
        );
    }
    assert_eq!(top_logprobs_for_row(&logits, None, None, 0).len(), 0);
    // Softcapped logprobs stay normalised (probabilities sum to 1).
    let capped = top_logprobs_for_row(&logits, Some(30.0), None, 4);
    let total: f32 = capped.iter().map(|(_, lp)| lp.exp()).sum();
    assert!((total - 1.0).abs() < 1e-5, "probability mass {total}");
}

#[test]
fn logprob_of_token_matches_reference_log_softmax() {
    let logits = [1.0_f32, 2.0, -0.5, 0.25];
    let reference = ribn_core::log_softmax(&logits);
    for id in 0..4u32 {
        let lp = ribn_core::logprob_of_token(&logits, None, None, id).expect("finite candidate");
        assert!(
            (lp - reference[id as usize]).abs() < 1e-6,
            "token {id}: {lp} vs reference {}",
            reference[id as usize]
        );
    }
    // Out-of-range token has no logprob.
    assert!(ribn_core::logprob_of_token(&logits, None, None, 99).is_none());
    // Masked-out token has no logprob (grammar mask from a string schema).
    let factory = byte_factory_for_mask_tests();
    let mut grammar = factory
        .compile_json_schema(serde_json::json!({"type": "string"}))
        .unwrap();
    let mask = grammar.compute_mask_or_eos().unwrap();
    let wide = vec![0.0_f32; 257];
    assert!(ribn_core::logprob_of_token(&wide, None, Some(&mask), u32::from(b'x')).is_none());
    assert!(ribn_core::logprob_of_token(&wide, None, Some(&mask), u32::from(b'"')).is_some());
}

#[test]
fn host_sampling_keeps_masked_model_distribution_and_bounded_reports() {
    let mut grammar = byte_factory_for_mask_tests()
        .compile_json_schema(serde_json::json!({"type":"string"}))
        .unwrap();
    let masks = ribn_core::GrammarMaskRegistry::default();
    let handle = GrammarMaskHandle(7);
    let mut seq = ribn_core::SeqStep {
        checkpoint: None,
        req_id: 7,
        token_ids: vec![1, 2],
        position_offset: 3,
        kv_page_tables: Arc::default(),
        index_pages: vec![],
        recurrent_pages: vec![],
        adapter_id: None,
        grammar_mask: Some(handle),
        emit_token: true,
        sampling: SamplingParams {
            temperature: 0.7,
            top_k: 1,
            top_logprobs: Some(2),
            ..Default::default()
        },
    };
    let mut logits = vec![0.0; 257];
    logits[b'x' as usize] = 10.0;
    logits[b'"' as usize] = 1.0;
    assert!(seq.sample_host(&logits, None, None).is_err());
    assert!(seq.sample_host(&logits, None, Some(&masks)).is_err());
    masks.set(handle, grammar.compute_mask_or_eos().unwrap());
    let (token, report) = seq.sample_host(&logits, None, Some(&masks)).unwrap();
    assert_eq!(token, u32::from(b'"'));
    let report = report.unwrap();
    assert_eq!(report.top[0], (token, report.sampled_logprob));
    assert!(report.top.iter().all(|(id, _)| *id != u32::from(b'x')));
    assert!(report.top.capacity() <= 2);
    seq.grammar_mask = None;
    logits.fill(0.0);
    let (token, report) = seq.sample_host(&logits, None, None).unwrap();
    let report = report.unwrap();
    assert_eq!(token, 0);
    assert_eq!(report.top, vec![(0, -257_f32.ln()), (1, -257_f32.ln())]);
    seq.sampling.top_logprobs = Some(0);
    let (_, report) = seq.sample_host(&logits, None, None).unwrap();
    let report = report.unwrap();
    assert_eq!(report.sampled_logprob.to_bits(), (-257_f32.ln()).to_bits());
    assert_eq!(report.top.capacity(), 0);
}

#[test]
fn scheduler_preserves_stochastic_sampling() {
    let layout = simple_kv_layout(4, 2, 64);
    let arena = PageArena::new(MemoryRegionId(0), PAGE_SIZE_64K, 64).unwrap();
    let cfg = SchedulerConfig {
        max_tokens_per_step: 64,
        max_concurrency: 4,
        max_model_len: 32,
        max_wait_steps: 3,
        prefill_cap_when_decoding: 0,
        fixed_prefill_chunk: None,
    };
    let mut sched = Scheduler::new(cfg, layout, arena).unwrap();
    sched
        .enqueue(RequestSpec {
            req_id: RequestId(1),
            namespace: ns(1),
            prompt: vec![10, 11],
            sampling: SamplingParams {
                temperature: 0.7,
                max_tokens: 1,
                ..SamplingParams::default()
            },
            eos_token_ids: vec![999],
            grammar_mask: None,
        })
        .unwrap();
    let plan = sched.plan_step().unwrap().unwrap();
    assert!(plan.seqs[0].emit_token);
    assert!(plan.seqs[0].sampling.needs_host_sampling());
}

#[test]
fn incremental_utf8_and_stop_matcher_and_safetensors_provider() {
    // 4-byte UTF-8 emoji '🦀' = [0xF0, 0x9F, 0xA6, 0x80] split across 4 tokens
    let mut dec = Utf8StreamDecoder::new();
    assert_eq!(dec.push_bytes(&[0xF0]), "");
    assert_eq!(dec.push_bytes(&[0x9F]), "");
    assert_eq!(dec.push_bytes(&[0xA6]), "");
    assert_eq!(dec.push_bytes(&[0x80]), "🦀");
    assert!(!dec.has_pending());

    // Incomplete trailing byte flushes to U+FFFD on finish
    assert_eq!(dec.push_bytes(&[0xE2, 0x82]), "");
    assert_eq!(dec.finish(), "\u{FFFD}");

    // StopMatcher withholds ambiguous prefix and truncates cleanly
    let mut sm = StopMatcher::new(vec!["<end>".into(), "<e>".into()])
        .unwrap()
        .unwrap();
    assert_eq!(sm.push("hello <e"), "hello ");
    assert!(!sm.is_hit());
    assert_eq!(sm.push("nd> trailing"), "");
    assert!(sm.is_hit());
    assert_eq!(sm.matched_stop(), Some("<end>"));
    assert_eq!(sm.finish(), "");

    // SafeTensorsProvider validates real serialized safetensors bytes
    let raw_f32: [f32; 4] = [1.0, -2.0, 3.5, 4.25];
    let mut bytes_vec = Vec::new();
    for v in raw_f32 {
        bytes_vec.extend_from_slice(&v.to_le_bytes());
    }
    let tv = safetensors::tensor::TensorView::new(safetensors::Dtype::F32, vec![2, 2], &bytes_vec)
        .unwrap();
    let serialized = safetensors::serialize(BTreeMap::from([("w", tv)]), None).unwrap();
    let provider = SafeTensorsProvider::from_bytes(serialized).unwrap();
    let store =
        WeightStore::load_from_provider(provider, |_| ResidencyClass::PinnedDevice).unwrap();
    assert_eq!(store.len(), 1);
    assert_eq!(store.get("w").unwrap().shape, vec![2, 2]);
    assert_eq!(store.bytes_for_residency(ResidencyClass::PinnedDevice), 16);
}

#[test]
#[allow(clippy::too_many_lines)]
fn cpu_ref_backend_prefix_hit_vs_cold_recompute_parity_and_zero_alloc_scratch() {
    let layout = StateLayout::new(
        vec![StateSlotSpec::KvCache {
            num_kv_heads: 2,
            head_dim: 4,
            dtype: DType::Fp32,
            unified_k_as_v: true, // test V = K unified path
            window: None,
            prefix_cacheable: true,
        }],
        4,
    )
    .unwrap();

    let hidden = 8usize;
    let vocab = 16usize;
    let mut embed_w = vec![0.0_f32; vocab * hidden];
    for t in 0..vocab {
        for d in 0..hidden {
            embed_w[t * hidden + d] = ((t * 7 + d * 3) as f32 * 0.05).sin();
        }
    }
    let norm_w = vec![1.0_f32; hidden];
    let mut q_w = vec![0.0_f32; hidden * hidden];
    let mut k_w = vec![0.0_f32; hidden * hidden];
    let mut lm_w = vec![0.0_f32; vocab * hidden];
    for i in 0..q_w.len() {
        q_w[i] = ((i as f32) * 0.13).cos() * 0.25;
        k_w[i] = ((i as f32) * 0.17).sin() * 0.25;
    }
    for (i, v) in lm_w.iter_mut().enumerate() {
        *v = ((i as f32) * 0.09).cos() * 0.3;
    }

    let run_forward = |backend: &mut CpuRefBackend,
                       tokens: &[u32],
                       pos_offset: u32,
                       pages: Vec<PageId>|
     -> Vec<f32> {
        backend.scratch().reset();
        let n = tokens.len();
        let emb_buf = backend.register_f32(&embed_w);
        let norm_buf = backend.register_f32(&norm_w);
        let qw_buf = backend.register_f32(&q_w);
        let kw_buf = backend.register_f32(&k_w);
        let lmw_buf = backend.register_f32(&lm_w);
        let ids_buf = backend.register_u32(tokens);
        let positions: Vec<u32> = (0..n as u32).map(|i| pos_offset + i).collect();
        let pos_buf = backend.register_u32(&positions);

        let h_slice = backend.scratch().alloc_range(n * hidden * 4).unwrap();
        let n_slice = backend.scratch().alloc_range(n * hidden * 4).unwrap();
        let q_slice = backend.scratch().alloc_range(n * hidden * 4).unwrap();
        let k_slice = backend.scratch().alloc_range(n * hidden * 4).unwrap();
        let a_slice = backend.scratch().alloc_range(n * hidden * 4).unwrap();
        let logit_slice = backend.scratch().alloc_range(n * vocab * 4).unwrap();

        let h_mut = TensorViewMut {
            buffer: BufferRef::Scratch(h_slice),
            dtype: DType::Fp32,
            shape: vec![n, hidden],
        };
        let h_view = TensorView {
            buffer: BufferRef::Scratch(h_slice),
            dtype: DType::Fp32,
            shape: vec![n, hidden],
        };
        let n_mut = TensorViewMut {
            buffer: BufferRef::Scratch(n_slice),
            dtype: DType::Fp32,
            shape: vec![n, hidden],
        };
        let n_view = TensorView {
            buffer: BufferRef::Scratch(n_slice),
            dtype: DType::Fp32,
            shape: vec![n, hidden],
        };
        let q_mut = TensorViewMut {
            buffer: BufferRef::Scratch(q_slice),
            dtype: DType::Fp32,
            shape: vec![n, hidden],
        };
        let q_view = TensorView {
            buffer: BufferRef::Scratch(q_slice),
            dtype: DType::Fp32,
            shape: vec![n, hidden],
        };
        let k_mut = TensorViewMut {
            buffer: BufferRef::Scratch(k_slice),
            dtype: DType::Fp32,
            shape: vec![n, hidden],
        };
        let k_view = TensorView {
            buffer: BufferRef::Scratch(k_slice),
            dtype: DType::Fp32,
            shape: vec![n, hidden],
        };
        let a_mut = TensorViewMut {
            buffer: BufferRef::Scratch(a_slice),
            dtype: DType::Fp32,
            shape: vec![n, hidden],
        };
        let a_view = TensorView {
            buffer: BufferRef::Scratch(a_slice),
            dtype: DType::Fp32,
            shape: vec![n, hidden],
        };
        let l_mut = TensorViewMut {
            buffer: BufferRef::Scratch(logit_slice),
            dtype: DType::Fp32,
            shape: vec![n, vocab],
        };
        let l_view = TensorView {
            buffer: BufferRef::Scratch(logit_slice),
            dtype: DType::Fp32,
            shape: vec![n, vocab],
        };

        let emb_w_view = WeightView {
            buffer: emb_buf,
            scales: None,
            format: WeightFormat::Dense(DType::Fp32),
            shape: vec![vocab, hidden],
        };
        let norm_view = TensorView {
            buffer: norm_buf,
            dtype: DType::Fp32,
            shape: vec![hidden],
        };
        let query_weight = WeightView {
            buffer: qw_buf,
            scales: None,
            format: WeightFormat::Dense(DType::Fp32),
            shape: vec![hidden, hidden],
        };
        let key_weight = WeightView {
            buffer: kw_buf,
            scales: None,
            format: WeightFormat::Dense(DType::Fp32),
            shape: vec![hidden, hidden],
        };
        let lmw_view = WeightView {
            buffer: lmw_buf,
            scales: None,
            format: WeightFormat::Dense(DType::Fp32),
            shape: vec![vocab, hidden],
        };

        backend
            .embed(&emb_w_view, DeviceSlice::new(ids_buf, n), &h_mut)
            .unwrap();
        backend.rms_norm(&h_view, &norm_view, 1e-6, &n_mut).unwrap();
        backend.linear(&n_view, &query_weight, &q_mut).unwrap();
        backend.linear(&n_view, &key_weight, &k_mut).unwrap();

        let rope = RopeSpec {
            head_dim: 4,
            rotary_dim: 4,
            theta: 10_000.0,
            proportional: false,
            interleaved: false,
        };
        backend
            .rope(&q_mut, DeviceSlice::new(pos_buf, n), rope)
            .unwrap();
        backend
            .rope(&k_mut, DeviceSlice::new(pos_buf, n), rope)
            .unwrap();

        let meta = AttnMeta {
            num_q_heads: 2,
            num_kv_heads: 2,
            head_dim: 4,
            scale: 0.5,
            window: None,
            unified_k_as_v: true,
            token_seq_indices: &vec![0; n],
            token_positions: &positions,
            seq_page_tables: &[pages],
            block_tokens: 4,
        };
        backend
            .kv_scatter(&k_view, None, StateSlotId(0), &meta)
            .unwrap();
        backend
            .sdpa_paged(&q_view, StateSlotId(0), &meta, &a_mut)
            .unwrap();
        backend.residual_add(&h_mut, &a_view, 1.0).unwrap();
        backend.linear(&h_view, &lmw_view, &l_mut).unwrap();

        let all_logits = backend.read_tensor_f32(&l_view).unwrap();
        all_logits[(n - 1) * vocab..n * vocab].to_vec()
    };

    let full_prompt = [1u32, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12];
    let pages = vec![PageId(0), PageId(1), PageId(2)];

    // Cold recompute of all 12 tokens in one shot
    let mut cold = CpuRefBackend::new(layout.clone(), 1 << 20).unwrap();
    let cold_last_logits = run_forward(&mut cold, &full_prompt, 0, pages.clone());

    // Prefix-hit path: compute first 8 tokens, then resume from pos=8 for final 4 tokens
    let mut cached = CpuRefBackend::new(layout, 1 << 20).unwrap();
    let _ = run_forward(&mut cached, &full_prompt[..8], 0, pages.clone());
    let hwm_after_first = cached.scratch().high_water_mark();
    let cached_last_logits = run_forward(&mut cached, &full_prompt[8..], 8, pages);
    assert_eq!(cached.scratch().high_water_mark(), hwm_after_first);

    let kl = kl_divergence(&cold_last_logits, &cached_last_logits).unwrap();
    let max_lp = max_top_k_logprob_diff(&cold_last_logits, &cached_last_logits, 10).unwrap();
    assert!(kl < 1e-6, "prefix-hit vs cold-recompute KL too high: {kl}");
    assert!(max_lp < 1e-5, "top-10 logprob diff too high: {max_lp}");

    // Also exercise MoE routing + grouped GEMM + GDN + ShortConv + GeGLU + SiLU
    let rec_layout = StateLayout::new(
        vec![StateSlotSpec::Recurrent {
            bytes_per_request: 1024,
            supports_rollback: true,
        }],
        4,
    )
    .unwrap();
    let mut ops_ref = CpuRefBackend::new(rec_layout, 1 << 20).unwrap();
    let x_buf = ops_ref.register_f32(&[1.0, 2.0, -1.0, 0.5]);
    let r_logits = ops_ref.register_f32(&[0.2, 1.5, -0.3]);
    let exp_w = ops_ref.register_f32(&[
        1.0, 0.0, 0.0, 1.0, // expert 0: 2x2
        0.5, 0.5, -0.5, 0.5, // expert 1: 2x2
        2.0, 0.0, 0.0, 2.0, // expert 2: 2x2
    ]);
    let ids_s = ops_ref.scratch().alloc_range(4 * 4).unwrap();
    let w_s = ops_ref.scratch().alloc_range(4 * 4).unwrap();
    let cnt_s = ops_ref.scratch().alloc_range(3 * 4).unwrap();
    let out_s = ops_ref.scratch().alloc_range(2 * 4).unwrap();
    let mut routing = MoeRoutingBuf {
        expert_ids: BufferRef::Scratch(ids_s),
        expert_weights: BufferRef::Scratch(w_s),
        token_counts: BufferRef::Scratch(cnt_s),
        num_tokens: 1,
        top_k: 2,
        num_experts: 3,
    };
    ops_ref
        .top_k_route(
            &TensorView {
                buffer: r_logits,
                dtype: DType::Fp32,
                shape: vec![1, 3],
            },
            2,
            &mut routing,
        )
        .unwrap();
    ops_ref
        .moe_grouped_gemm(
            &TensorView {
                buffer: x_buf,
                dtype: DType::Fp32,
                shape: vec![2, 2],
            },
            &WeightView {
                buffer: exp_w,
                scales: None,
                format: WeightFormat::Dense(DType::Fp32),
                shape: vec![3, 2, 2],
            },
            &routing,
            ribn_core::MoeProjection::Reduce,
            &TensorViewMut {
                buffer: BufferRef::Scratch(out_s),
                dtype: DType::Fp32,
                shape: vec![1, 2],
            },
        )
        .unwrap();
    let moe_out = ops_ref
        .read_tensor_f32(&TensorView {
            buffer: BufferRef::Scratch(out_s),
            dtype: DType::Fp32,
            shape: vec![1, 2],
        })
        .unwrap();
    assert_eq!(moe_out.len(), 2);
    assert!(moe_out.iter().all(|v| v.is_finite()));

    // Recurrent GDN step
    let gdn_out_s = ops_ref.scratch().alloc_range(4 * 4).unwrap();
    ops_ref
        .gdn_step(
            &TensorView {
                buffer: x_buf,
                dtype: DType::Fp32,
                shape: vec![1, 4],
            },
            StateSlotId(0),
            &RecurrentMeta {
                num_heads: 2,
                head_dim: 2,
                token_seq_indices: vec![0],
                seq_recurrent_pages: vec![vec![PageId(0)]],
            },
            &TensorViewMut {
                buffer: BufferRef::Scratch(gdn_out_s),
                dtype: DType::Fp32,
                shape: vec![1, 4],
            },
        )
        .unwrap();
}

#[test]
fn admission_and_logprob_contracts_hold_before_commit() {
    let mut scheduler = Scheduler::new(
        SchedulerConfig {
            max_concurrency: 1,
            max_model_len: 8,
            ..SchedulerConfig::default()
        },
        simple_kv_layout(4, 2, 64),
        PageArena::new(MemoryRegionId(0), PAGE_SIZE_64K, 2).unwrap(),
    )
    .unwrap();
    let mut spec = RequestSpec {
        req_id: RequestId(1),
        namespace: ns(1),
        prompt: vec![10; 6],
        sampling: SamplingParams {
            max_tokens: 0,
            top_logprobs: Some(0),
            ..SamplingParams::default()
        },
        eos_token_ids: vec![999],
        grammar_mask: None,
    };
    assert!(scheduler.enqueue(spec.clone()).is_err());
    spec.sampling.max_tokens = 3;
    assert!(scheduler.enqueue(spec.clone()).is_err());
    spec.sampling.max_tokens = 2;
    scheduler.enqueue(spec.clone()).unwrap();
    assert!(scheduler.enqueue(spec).is_err());
    let plan = scheduler.plan_step().unwrap().unwrap();
    let receipt = StepOutput {
        step_id: plan.step_id,
        fence_id: FenceId(1),
        sampled_tokens: vec![(1, vec![99])],
        top_logprobs: None,
    };
    assert!(scheduler.complete_step(receipt.clone()).is_err());
    assert_eq!(scheduler.arena().retired_fence(), FenceId(0));
    scheduler
        .complete_step(StepOutput {
            top_logprobs: Some(vec![(
                1,
                ribn_core::TokenLogprobs {
                    sampled_logprob: -1.0,
                    top: vec![],
                },
            )]),
            ..receipt
        })
        .unwrap();
}

#[test]
#[ignore = "release-only scheduler timing; no runner or device"]
fn host_dispatch() {
    for (n, prompt) in [
        (1, 16),
        (1, 2048),
        (16, 16),
        (16, 2048),
        (128, 16),
        (128, 2048),
    ] {
        let mut samples = Vec::new();
        for _ in 0..9 {
            let cfg = SchedulerConfig {
                max_tokens_per_step: n * prompt,
                max_concurrency: n,
                max_model_len: 4096,
                ..Default::default()
            };
            let mut s = Scheduler::new(
                cfg,
                simple_kv_layout(16, 2, 64),
                PageArena::new(
                    MemoryRegionId(0),
                    PAGE_SIZE_64K,
                    u32::try_from(n * 512).unwrap(),
                )
                .unwrap(),
            )
            .unwrap();
            for id in 0..n as u64 {
                s.enqueue(RequestSpec {
                    req_id: RequestId(id),
                    namespace: ns(id),
                    prompt: vec![1; prompt],
                    sampling: SamplingParams {
                        max_tokens: 400,
                        ..Default::default()
                    },
                    eos_token_ids: vec![],
                    grammar_mask: None,
                })
                .unwrap();
            }
            let mut step = || {
                let plan = s.plan_step().unwrap().unwrap();
                assert_eq!(plan.seqs.len(), n);
                let events = s
                    .complete_step(StepOutput {
                        step_id: plan.step_id,
                        fence_id: FenceId(plan.step_id),
                        sampled_tokens: plan.seqs.iter().map(|r| (r.req_id, vec![2])).collect(),
                        top_logprobs: None,
                    })
                    .unwrap();
                assert_eq!(events.len(), n);
                std::hint::black_box(events);
            };
            step();
            let start = std::time::Instant::now();
            for _ in 0..256 {
                step();
            }
            samples.push(start.elapsed().as_nanos() / 256);
        }
        samples.sort_unstable();
        println!("batch={n} prompt={prompt} ns/step={}", samples[4]);
    }
}

#[test]
fn reordered_receipts_survive_cancellation_and_kv_deduplication() {
    let mut sched = Scheduler::new(
        SchedulerConfig {
            max_concurrency: 3,
            max_model_len: 16,
            ..SchedulerConfig::default()
        },
        simple_kv_layout(4, 2, 64),
        PageArena::new(MemoryRegionId(0), PAGE_SIZE_64K, 12).unwrap(),
    )
    .unwrap();
    for id in 1..=3 {
        sched
            .enqueue(RequestSpec {
                req_id: RequestId(id),
                namespace: ns(1),
                prompt: vec![10; 5],
                sampling: SamplingParams {
                    max_tokens: 6,
                    top_logprobs: Some(1),
                    ..SamplingParams::default()
                },
                eos_token_ids: vec![],
                grammar_mask: None,
            })
            .unwrap();
    }
    let first = sched.plan_step().unwrap().unwrap();
    let ids: Vec<_> = first.seqs.iter().map(|s| s.req_id).collect();
    let report = |id: u64| {
        (
            id,
            ribn_core::TokenLogprobs {
                sampled_logprob: -1.0,
                top: vec![(id as u32, -1.0)],
            },
        )
    };
    let mut receipt = StepOutput {
        step_id: first.step_id,
        fence_id: FenceId(1),
        sampled_tokens: ids.iter().rev().map(|&id| (id, vec![id as u32])).collect(),
        top_logprobs: Some(vec![report(ids[1]), report(ids[2]), report(ids[2])]),
    };
    assert!(sched.complete_step(receipt.clone()).is_err());
    assert_eq!(sched.arena().retired_fence(), FenceId(0));
    assert_eq!(sched.settled_inputs(), ribn_core::SettledInputs::default());
    // Shift both surviving positions after a failed join. Leave the cancelled
    // sample in the receipt, but omit its logprob report.
    sched.cancel_request(RequestId(ids[0])).unwrap().unwrap();
    receipt.top_logprobs.as_mut().unwrap().pop();
    let events = sched.complete_step(receipt).unwrap();
    assert_eq!(sched.settled_inputs().prefill, 10);
    assert_eq!(events.len(), 2);
    for (event, &id) in events.iter().zip(&ids[1..]) {
        let StepEvent::Token {
            req_id,
            token_id,
            logprobs: Some(lp),
        } = event
        else {
            panic!("missing token report")
        };
        assert_eq!(
            (*req_id, *token_id, lp),
            (RequestId(id), id as u32, &report(id).1)
        );
    }
    let next = sched.plan_step().unwrap().unwrap();
    let canonical = &first.seqs[1].kv_page_tables;
    let duplicate = &first.seqs[2].kv_page_tables;
    assert_ne!(canonical[0], duplicate[0]);
    assert!(Arc::ptr_eq(canonical, &next.seqs[0].kv_page_tables));
    assert_eq!(next.seqs[1].kv_page_tables[0], canonical[0]);
    assert_eq!(next.seqs[1].kv_page_tables[1], duplicate[1]);
    for (seq, &id) in next.seqs.iter().zip(&ids[1..]) {
        assert_eq!(
            (seq.req_id, seq.position_offset, seq.token_ids.as_slice()),
            (id, 5, &[id as u32][..])
        );
    }
}

#[test]
fn complete_step_rejects_malformed_receipts_without_mutating() {
    let layout = simple_kv_layout(4, 2, 64);
    let arena = PageArena::new(MemoryRegionId(0), PAGE_SIZE_64K, 64).unwrap();
    let cfg = SchedulerConfig {
        max_tokens_per_step: 6,
        max_concurrency: 4,
        max_model_len: 32,
        max_wait_steps: 3,
        prefill_cap_when_decoding: 0,
        fixed_prefill_chunk: None,
    };
    let mut sched = Scheduler::new(cfg, layout, arena).unwrap();
    sched
        .enqueue(RequestSpec {
            req_id: RequestId(1),
            namespace: ns(1),
            prompt: vec![10, 11, 12, 13, 14, 15, 16, 17],
            sampling: SamplingParams {
                max_tokens: 2,
                ..SamplingParams::default()
            },
            eos_token_ids: vec![999],
            grammar_mask: None,
        })
        .unwrap();

    // Non-emitting chunk: a sampled row must be rejected, state untouched.
    let p1 = sched.plan_step().unwrap().unwrap();
    assert!(!p1.seqs[0].emit_token);
    let err = sched
        .complete_step(StepOutput {
            step_id: p1.step_id,
            fence_id: FenceId(9),
            sampled_tokens: vec![(1, vec![50])],
            top_logprobs: None,
        })
        .unwrap_err();
    assert!(err.to_string().contains("non-emitting"), "{err}");
    sched
        .complete_step(StepOutput {
            step_id: p1.step_id,
            fence_id: FenceId(1),
            sampled_tokens: vec![],
            top_logprobs: None,
        })
        .unwrap();

    // Emitting chunk: wrong step, missing, duplicate, unexpected and empty
    // rows are all rejected before mutation; the correct receipt then commits.
    let p2 = sched.plan_step().unwrap().unwrap();
    assert!(p2.seqs[0].emit_token);
    for (step_id, sampled, needle) in [
        (p2.step_id + 99, vec![(1, vec![50])], "step_id mismatch"),
        (p2.step_id, vec![], "missing completion row"),
        (p2.step_id, vec![(1, vec![50]), (1, vec![51])], "duplicate"),
        (p2.step_id, vec![(1, vec![50]), (77, vec![1])], "unexpected"),
        (p2.step_id, vec![(1, vec![])], "empty token list"),
        (p2.step_id, vec![(1, vec![50, 51])], "one sampled token"),
    ] {
        let err = sched
            .complete_step(StepOutput {
                step_id,
                fence_id: FenceId(2),
                sampled_tokens: sampled,
                top_logprobs: None,
            })
            .unwrap_err();
        assert!(err.to_string().contains(needle), "{err}");
    }
    let events = sched
        .complete_step(StepOutput {
            step_id: p2.step_id,
            fence_id: FenceId(2),
            sampled_tokens: vec![(1, vec![50])],
            top_logprobs: None,
        })
        .unwrap();
    assert!(
        events
            .iter()
            .any(|e| matches!(e, StepEvent::Token { token_id: 50, .. }))
    );

    // Rejected receipts did not advance computed progress twice: the next
    // planned decode still feeds back exactly the committed token.
    let p3 = sched.plan_step().unwrap().unwrap();
    assert_eq!(p3.seqs[0].token_ids, vec![50]);
}

#[test]
fn abandon_in_flight_step_settles_all_cancelled_plan() {
    let layout = simple_kv_layout(4, 2, 64);
    let arena = PageArena::new(MemoryRegionId(0), PAGE_SIZE_64K, 64).unwrap();
    let cfg = SchedulerConfig {
        max_tokens_per_step: 64,
        max_concurrency: 4,
        max_model_len: 32,
        max_wait_steps: 3,
        prefill_cap_when_decoding: 0,
        fixed_prefill_chunk: None,
    };
    let mut sched = Scheduler::new(cfg, layout, arena).unwrap();
    sched
        .enqueue(RequestSpec {
            req_id: RequestId(1),
            namespace: ns(1),
            prompt: vec![10, 11, 12, 13],
            sampling: SamplingParams {
                max_tokens: 4,
                ..SamplingParams::default()
            },
            eos_token_ids: vec![999],
            grammar_mask: None,
        })
        .unwrap();
    let plan = sched.plan_step().unwrap().unwrap();

    // A live step cannot be abandoned.
    assert!(sched.abandon_in_flight_step().is_err());
    // Planning another step while this one is in flight stays an error.
    assert!(sched.plan_step().is_err());

    // Cancel post-plan (the grammar-abort shape), then abandon settles it.
    let event = sched.cancel_request(RequestId(1)).unwrap().unwrap();
    assert!(matches!(
        event,
        StepEvent::Finished {
            reason: FinishReason::Cancelled,
            ..
        }
    ));
    sched.abandon_in_flight_step().unwrap();
    assert_eq!(sched.settled_inputs(), ribn_core::SettledInputs::default());
    // The scheduler plans again instead of wedging on the settled step.
    assert!(sched.plan_step().unwrap().is_none());
    // And the abandoned step can no longer be completed.
    assert!(
        sched
            .complete_step(StepOutput {
                step_id: plan.step_id,
                fence_id: FenceId(1),
                sampled_tokens: vec![(1, vec![42])],
                top_logprobs: None,
            })
            .is_err()
    );
}

#[test]
fn admission_alloc_failure_rolls_back_without_losing_request() {
    // 2 pages per KV block (8 heads * 256 dim * 2 (K+V) * 2 B * 16 tok = 128 KiB)
    // plus a 1-page recurrent slot.
    let layout = StateLayout::new(
        vec![
            StateSlotSpec::KvCache {
                num_kv_heads: 8,
                head_dim: 256,
                dtype: DType::Bf16,
                unified_k_as_v: false,
                window: None,
                prefix_cacheable: true,
            },
            StateSlotSpec::Recurrent {
                bytes_per_request: 1024,
                supports_rollback: true,
            },
        ],
        16,
    )
    .unwrap();
    let mut arena = PageArena::new(MemoryRegionId(0), PAGE_SIZE_64K, 6).unwrap();
    // Fragment the arena: free pages {0, 2, 4} — enough in total for the
    // admission (recurrent 1 + block 2) but with no contiguous run of 2.
    let singles: Vec<PageId> = (0..6).map(|_| arena.alloc_pages(1).unwrap()[0]).collect();
    arena
        .free_immediate(vec![singles[0], singles[2], singles[4]])
        .unwrap();
    assert_eq!(arena.free_pages(), 3);

    let cfg = SchedulerConfig {
        max_tokens_per_step: 64,
        max_concurrency: 1,
        max_model_len: 16,
        max_wait_steps: 3,
        prefill_cap_when_decoding: 0,
        fixed_prefill_chunk: None,
    };
    let mut sched = Scheduler::new(cfg, layout, arena).unwrap();
    sched
        .enqueue(RequestSpec {
            req_id: RequestId(1),
            namespace: ns(1),
            prompt: vec![10, 11, 12, 13],
            sampling: SamplingParams {
                max_tokens: 1,
                ..SamplingParams::default()
            },
            eos_token_ids: vec![999],
            grammar_mask: None,
        })
        .unwrap();

    // Admission fails on the fragmented block allocation and must roll back
    // the recurrent page it already took, leaving the request queued.
    let err = sched.plan_step().unwrap_err();
    assert!(err.to_string().contains("contiguous"), "{err}");
    assert_eq!(sched.arena().free_pages(), 3);
    assert_eq!(sched.running_len(), 0);
    assert_eq!(sched.waiting_len(), 1);
}

#[test]
fn sliding_window_capacity_counts_full_history_allocation() {
    // SWA group: 8 heads * 256 dim * 2 (K+V) * 2 B = 8192 B/token; a 16-token
    // block is 128 KiB = 2 pages. 64 tokens are 4 blocks = 8 pages. A
    // window-capped envelope (window 16 -> 2 blocks) would claim 4 pages, but
    // the scheduler allocates absolute-addressed full-history blocks, so the
    // envelope must count 8 or validation accepts infeasible configs.
    let layout = StateLayout::new(
        vec![StateSlotSpec::KvCache {
            num_kv_heads: 8,
            head_dim: 256,
            dtype: DType::Bf16,
            unified_k_as_v: false,
            window: Some(16),
            prefix_cacheable: true,
        }],
        16,
    )
    .unwrap();
    assert_eq!(layout.pages_for_sequence(64, PAGE_SIZE_64K), 8);

    let cfg = SchedulerConfig {
        max_tokens_per_step: 64,
        max_concurrency: 1,
        max_model_len: 64,
        max_wait_steps: 3,
        prefill_cap_when_decoding: 0,
        fixed_prefill_chunk: None,
    };
    let capped_arena = PageArena::new(MemoryRegionId(0), PAGE_SIZE_64K, 4).unwrap();
    assert!(Scheduler::new(cfg.clone(), layout.clone(), capped_arena).is_err());
    let full_arena = PageArena::new(MemoryRegionId(0), PAGE_SIZE_64K, 8).unwrap();
    assert!(Scheduler::new(cfg, layout, full_arena).is_ok());
}

#[test]
fn index_growth_uses_compressed_history_not_kv_block_rounding() {
    let slot = |tokens_per_entry, bytes_per_entry| StateSlotSpec::SparseIndexer {
        tokens_per_entry,
        bytes_per_entry,
    };
    for slots in [
        vec![slot(0, 128)],
        vec![slot(4, 0)],
        vec![slot(4, 128), slot(1, 128)],
        vec![slot(4, u32::MAX), slot(4, 1)],
    ] {
        assert!(StateLayout::new(slots, 16).is_err());
    }
    let layout = StateLayout::new(vec![slot(4, 128); 10], 16).unwrap();
    // 51 entries fit in a page; the 52nd straddles pages.
    assert_eq!(layout.pages_for_sequence(204, PAGE_SIZE_64K), 1);
    assert_eq!(layout.pages_for_sequence(205, PAGE_SIZE_64K), 2);
    assert_eq!(layout.pages_for_sequence(262_144, PAGE_SIZE_64K), 1280);
    let mut arena = PageArena::new(MemoryRegionId(0), PAGE_SIZE_64K, 10).unwrap();
    arena.alloc_pages(1).unwrap();
    let config = SchedulerConfig {
        max_model_len: 205,
        max_concurrency: 1,
        ..Default::default()
    };
    assert!(Scheduler::new(config, layout, arena).is_err());
}

#[test]
fn compressed_index_and_recurrent_state_follow_request_lifetimes() {
    let index = StateSlotSpec::SparseIndexer {
        tokens_per_entry: 4,
        bytes_per_entry: 8192,
    };
    let layout = StateLayout::new(
        vec![
            StateSlotSpec::KvCache {
                num_kv_heads: 8,
                head_dim: 256,
                dtype: DType::Bf16,
                unified_k_as_v: false,
                window: None,
                prefix_cacheable: true,
            },
            index.clone(),
            index,
            StateSlotSpec::Recurrent {
                bytes_per_request: 64,
                supports_rollback: false,
            },
        ],
        16,
    )
    .unwrap();
    assert_eq!(layout.pages_for_sequence(16, PAGE_SIZE_64K), 4);
    assert_eq!(layout.pages_for_sequence(17, PAGE_SIZE_64K), 7);
    let cfg = SchedulerConfig {
        max_model_len: 32,
        max_concurrency: 2,
        max_tokens_per_step: 32,
        ..Default::default()
    };
    let arena = |n| PageArena::new(MemoryRegionId(0), PAGE_SIZE_64K, n).unwrap();
    assert!(Scheduler::new(cfg.clone(), layout.clone(), arena(13)).is_err());
    let mut sched = Scheduler::new(cfg, layout, arena(14)).unwrap();
    let req = |id| RequestSpec {
        req_id: RequestId(id),
        namespace: ns(1),
        prompt: vec![5; 16],
        sampling: SamplingParams {
            max_tokens: 3,
            ..Default::default()
        },
        eos_token_ids: vec![],
        grammar_mask: None,
    };
    let output = |step_id, ids: &[u64]| StepOutput {
        step_id,
        fence_id: FenceId(step_id),
        sampled_tokens: ids.iter().map(|&id| (id, vec![4])).collect(),
        top_logprobs: None,
    };
    for id in [1, 2] {
        sched.enqueue(req(id)).unwrap();
    }
    let plan = sched.plan_step().unwrap().unwrap();
    assert_eq!(sched.arena().in_use_pages(), 8);
    for row in &plan.seqs {
        assert_eq!(row.index_pages.len(), 1);
        assert_eq!(row.recurrent_pages.len(), 1);
        assert_eq!(row.kv_page_tables.len(), 2);
    }
    sched.complete_step(output(plan.step_id, &[1, 2])).unwrap();
    assert_eq!(sched.radix().node_count(), 0);
    let next = sched.plan_step().unwrap().unwrap();
    assert_eq!(sched.arena().free_pages(), 0);
    let mut seen = std::collections::BTreeSet::new();
    for (row, prior) in next.seqs.iter().zip(&plan.seqs) {
        assert_eq!(row.recurrent_pages, prior.recurrent_pages);
        assert!(row.index_pages.starts_with(&prior.index_pages));
        assert_eq!(row.index_pages.len(), 2);
        assert!(row.kv_page_tables.starts_with(&prior.kv_page_tables));
        for p in row
            .kv_page_tables
            .iter()
            .chain(&row.index_pages)
            .chain(&row.recurrent_pages)
        {
            assert!(seen.insert(*p));
        }
    }
    assert_eq!(seen.len(), 14);
    sched.cancel_request(RequestId(1)).unwrap();
    sched.complete_step(output(next.step_id, &[2])).unwrap();
    sched.enqueue(req(3)).unwrap();
    let last = sched.plan_step().unwrap().unwrap();
    assert_eq!(last.seqs[1].position_offset, 0);
    assert_eq!(last.seqs[1].recurrent_pages, plan.seqs[0].recurrent_pages);
    sched.complete_step(output(last.step_id, &[2, 3])).unwrap();
    sched.cancel_request(RequestId(3)).unwrap();
    assert_eq!(sched.arena().free_pages(), 14);
}

fn checkpoint_scheduler() -> Scheduler {
    let layout = StateLayout::new(
        vec![StateSlotSpec::Recurrent {
            bytes_per_request: 256,
            supports_rollback: false,
        }],
        64,
    )
    .unwrap();
    let arena = PageArena::new(MemoryRegionId(0), PAGE_SIZE_64K, 1).unwrap();
    Scheduler::new(
        SchedulerConfig {
            max_concurrency: 1,
            max_model_len: 64,
            max_tokens_per_step: 8,
            fixed_prefill_chunk: std::num::NonZeroUsize::new(8),
            prefill_cap_when_decoding: 0,
            ..SchedulerConfig::default()
        },
        layout,
        arena,
    )
    .unwrap()
}

#[test]
fn complete_checkpoint_requires_exact_namespace_and_nonempty_tail() {
    use ribn_core::runner::{CheckpointOp, CheckpointView};
    let mut sched = checkpoint_scheduler();
    let request = |id| RequestSpec {
        req_id: RequestId(id),
        namespace: ns(1),
        prompt: (1..=20).collect(),
        sampling: SamplingParams {
            max_tokens: 1,
            ..SamplingParams::default()
        },
        eos_token_ids: vec![],
        grammar_mask: None,
    };
    sched.enqueue(request(1)).unwrap();
    let empty = Some(CheckpointView {
        width: 16,
        device_bytes: 0,
        ready: None,
    });
    let first = sched.plan_with_checkpoint(empty).unwrap().unwrap();
    assert!(first.seqs[0].checkpoint.is_none());
    sched
        .complete_step(StepOutput {
            step_id: first.step_id,
            fence_id: FenceId(1),
            sampled_tokens: vec![],
            top_logprobs: None,
        })
        .unwrap();
    let save = sched.plan_with_checkpoint(empty).unwrap().unwrap();
    let Some(CheckpointOp::Save(key)) = &save.seqs[0].checkpoint else {
        panic!()
    };
    assert_eq!(key.width(), 16);
    sched
        .complete_step(StepOutput {
            step_id: save.step_id,
            fence_id: FenceId(2),
            sampled_tokens: vec![],
            top_logprobs: None,
        })
        .unwrap();
    sched.cancel_request(RequestId(1)).unwrap();
    let ready = Some(CheckpointView {
        width: 16,
        device_bytes: 0,
        ready: Some(key),
    });
    for id in 2..=8 {
        let mut spec = request(id);
        match id {
            2 => spec.namespace.tenant_salt += 1,
            3 => spec.namespace.model_id += 1,
            4 => spec.namespace.adapter_id = Some(42),
            5 => spec.prompt[15] += 1,
            6 => spec.prompt.truncate(16),
            7 => spec.prompt[16] += 1,
            _ => {}
        }
        sched.enqueue(spec).unwrap();
        let plan = sched.plan_with_checkpoint(ready).unwrap().unwrap();
        let seq = &plan.seqs[0];
        assert_eq!(
            matches!(seq.checkpoint, Some(CheckpointOp::Restore(_))),
            id >= 7
        );
        assert_eq!(seq.position_offset, if id >= 7 { 16 } else { 0 });
        assert_eq!(seq.recurrent_pages.len(), 1);
        if id == 8 {
            sched
                .complete_step(StepOutput {
                    step_id: plan.step_id,
                    fence_id: FenceId(3),
                    sampled_tokens: vec![(id, vec![42])],
                    top_logprobs: None,
                })
                .unwrap();
        } else {
            sched.cancel_request(RequestId(id)).unwrap();
            sched.abandon_in_flight_step().unwrap();
            assert_eq!(sched.settled_inputs().reused, 0);
        }
        assert_eq!(sched.arena().free_pages(), 1);
    }
    // The cancelled checkpoint producer settled 16 inputs. Only the
    // final restore settled, consuming four fresh suffix tokens.
    assert_eq!(
        sched.settled_inputs(),
        ribn_core::SettledInputs {
            prefill: 20,
            decode: 0,
            reused: 16,
        }
    );
}

#[test]
fn recurrent_layout_disables_prefix_reuse_but_plain_layout_reuses() {
    fn second_admission(layout: StateLayout, cacheable: bool) -> (usize, u32) {
        let arena = PageArena::new(MemoryRegionId(0), PAGE_SIZE_64K, 64).unwrap();
        let cfg = SchedulerConfig {
            max_tokens_per_step: 64,
            max_concurrency: 2,
            max_model_len: 64,
            max_wait_steps: 3,
            prefill_cap_when_decoding: 0,
            fixed_prefill_chunk: None,
        };
        let mut sched = Scheduler::new(cfg, layout, arena).unwrap();
        let prompt: Vec<u32> = (1..=20).collect();
        let spec = |req_id: u64| RequestSpec {
            req_id: RequestId(req_id),
            namespace: ns(1),
            prompt: prompt.clone(),
            sampling: SamplingParams {
                max_tokens: 8,
                ..SamplingParams::default()
            },
            eos_token_ids: vec![999],
            grammar_mask: None,
        };
        // First request computes the full prompt and inserts block [0..16]
        // into the radix cache on completion.
        sched.enqueue(spec(1)).unwrap();
        let plan = sched.plan_step().unwrap().unwrap();
        sched
            .complete_step(StepOutput {
                step_id: plan.step_id,
                fence_id: FenceId(1),
                sampled_tokens: vec![(1, vec![999])],
                top_logprobs: None,
            })
            .unwrap();
        assert_eq!(sched.arena().in_use_pages() > 0, cacheable);
        // Second request with the identical prompt: observe what admission
        // actually forwards.
        sched.enqueue(spec(2)).unwrap();
        let plan2 = sched.plan_step().unwrap().unwrap();
        let seq = &plan2.seqs[0];
        (seq.token_ids.len(), seq.position_offset)
    }

    let kv_slot = || StateSlotSpec::KvCache {
        num_kv_heads: 8,
        head_dim: 256,
        dtype: DType::Bf16,
        unified_k_as_v: false,
        window: None,
        prefix_cacheable: true,
    };

    // Plain KV layout: the 16-token prefix block is reused.
    let plain = StateLayout::new(vec![kv_slot()], 16).unwrap();
    assert_eq!(second_admission(plain, true), (4, 16));

    // Recurrent layout: recurrent state cannot be restored from a prefix hit
    // (fresh pages, suffix-only forward), so admission must recompute all 20
    // tokens from position 0 instead of silently reusing the KV prefix.
    let recurrent = StateLayout::new(
        vec![
            kv_slot(),
            StateSlotSpec::Recurrent {
                bytes_per_request: 1024,
                supports_rollback: true,
            },
        ],
        16,
    )
    .unwrap();
    assert_eq!(second_admission(recurrent, false), (20, 0));
    let mut private = kv_slot();
    if let StateSlotSpec::KvCache {
        prefix_cacheable, ..
    } = &mut private
    {
        *prefix_cacheable = false;
    }
    let mixed = StateLayout::new(vec![kv_slot(), private], 16).unwrap();
    assert_eq!(second_admission(mixed, false), (20, 0));
}

#[test]
fn retired_runs_coalesce_across_both_neighbors_only_after_completion() {
    let mut arena = PageArena::new(MemoryRegionId(0), PAGE_SIZE_64K, 9).unwrap();
    let all = arena.alloc_pages(9).unwrap();
    arena.free_deferred(FenceId(5), all[3..6].to_vec()).unwrap();
    arena
        .free_deferred(
            FenceId(2),
            vec![all[8], all[0], all[7], all[1], all[2], all[6]],
        )
        .unwrap();
    assert_eq!(arena.retire_fence(FenceId(2)), 6);
    assert!(arena.alloc_pages(4).is_err());
    assert_eq!(
        (
            arena.free_pages(),
            arena.pending_free_pages(),
            arena.in_use_pages()
        ),
        (6, 3, 0)
    );
    assert_eq!(arena.retire_fence(FenceId(5)), 3);
    assert_eq!(arena.alloc_pages(9).unwrap(), all);
}

#[test]
fn prefill_cap_when_decoding_limits_prefill_but_not_decode_free_steps() {
    let layout = simple_kv_layout(4, 2, 64);
    let arena = PageArena::new(MemoryRegionId(0), PAGE_SIZE_64K, 64).unwrap();
    let cfg = SchedulerConfig {
        max_tokens_per_step: 64,
        max_concurrency: 4,
        max_model_len: 64,
        max_wait_steps: 3,
        prefill_cap_when_decoding: 8,
        fixed_prefill_chunk: None,
    };
    let mut sched = Scheduler::new(cfg, layout, arena).unwrap();

    sched
        .enqueue(RequestSpec {
            req_id: RequestId(1),
            namespace: ns(1),
            prompt: vec![1, 2, 3, 4],
            sampling: SamplingParams {
                max_tokens: 4,
                ..SamplingParams::default()
            },
            eos_token_ids: vec![999],
            grammar_mask: None,
        })
        .unwrap();

    // No decodes in flight: full budget applies, whole prompt is one chunk.
    let p1 = sched.plan_step().unwrap().unwrap();
    assert_eq!(p1.seqs[0].token_ids.len(), 4);
    sched
        .complete_step(StepOutput {
            step_id: p1.step_id,
            fence_id: FenceId(1),
            sampled_tokens: vec![(1, vec![50])],
            top_logprobs: None,
        })
        .unwrap();

    // Request 1 is now decoding. Request 2's prefill must be capped at 8
    // tokens this step even though the budget has 63 left after the decode.
    sched
        .enqueue(RequestSpec {
            req_id: RequestId(2),
            namespace: ns(1),
            prompt: (100..132).collect(),
            sampling: SamplingParams {
                max_tokens: 2,
                ..SamplingParams::default()
            },
            eos_token_ids: vec![999],
            grammar_mask: None,
        })
        .unwrap();
    let p2 = sched.plan_step().unwrap().unwrap();
    assert_eq!(p2.seqs[0].req_id, 1);
    assert_eq!(p2.seqs[0].token_ids, vec![50]);
    let b = p2.seqs.iter().find(|s| s.req_id == 2).expect("B admitted");
    assert_eq!(b.token_ids.len(), 8);
    assert_eq!(p2.total_tokens(), 9);
}
