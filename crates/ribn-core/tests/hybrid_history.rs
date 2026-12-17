//! Synthetic numerical probe of the scheduler/CPU boundary, not Qwen4 math.
use ribn_core::{
    BufferRef, CpuRefBackend, DType, FenceId, GpuOps, MemoryRegionId, PAGE_SIZE_64K, PageArena,
    PrefixNamespace, RecurrentMeta, RequestId, RequestSpec, SamplingParams, Scheduler,
    SchedulerConfig, SeqStep, StateLayout, StateSlotId, StateSlotSpec, StepOutput, TensorView,
    TensorViewMut,
};

fn layout() -> StateLayout {
    let mut slots = vec![
        StateSlotSpec::Recurrent {
            bytes_per_request: 4,
            supports_rollback: false,
        },
        StateSlotSpec::KvCache {
            num_kv_heads: 4,
            head_dim: 256,
            dtype: DType::Bf16,
            unified_k_as_v: false,
            window: None,
            prefix_cacheable: false,
        },
    ];
    slots.extend(vec![
        StateSlotSpec::SparseIndexer {
            tokens_per_entry: 4,
            bytes_per_entry: 128
        };
        10
    ]);
    StateLayout::new(slots, 16).unwrap()
}

fn scheduler(chunk: usize) -> Scheduler {
    let layout = layout();
    let pages = layout.pages_for_sequence(2064, PAGE_SIZE_64K) * 2;
    Scheduler::new(
        SchedulerConfig {
            max_model_len: 2064,
            max_concurrency: 2,
            max_tokens_per_step: chunk,
            ..Default::default()
        },
        layout,
        PageArena::new(MemoryRegionId(0), PAGE_SIZE_64K, pages.try_into().unwrap()).unwrap(),
    )
    .unwrap()
}

fn request(id: u64, n: usize) -> RequestSpec {
    RequestSpec {
        req_id: RequestId(id),
        namespace: PrefixNamespace {
            model_id: 1,
            adapter_id: None,
            tenant_salt: 0,
        },
        prompt: (0..n)
            .map(|i| ((i * 17 + id as usize * 5) % 97 + 1) as u32)
            .collect(),
        sampling: SamplingParams {
            max_tokens: 2,
            ..Default::default()
        },
        eos_token_ids: vec![],
        grammar_mask: None,
    }
}

fn carry(cpu: &mut CpuRefBackend, row: &SeqStep) -> Vec<f32> {
    let xs: Vec<_> = row.token_ids.iter().map(|&x| x as f32).collect();
    let n = xs.len();
    let input = TensorView {
        buffer: cpu.register_f32(&xs),
        dtype: DType::Fp32,
        shape: vec![n, 1],
    };
    let out = TensorViewMut {
        buffer: BufferRef::Scratch(cpu.scratch().alloc_range(n * 4).unwrap()),
        dtype: DType::Fp32,
        shape: vec![n, 1],
    };
    cpu.gdn_step(
        &input,
        StateSlotId(0),
        &RecurrentMeta {
            num_heads: 1,
            head_dim: 1,
            token_seq_indices: vec![0; n],
            seq_recurrent_pages: vec![row.recurrent_pages.clone()],
        },
        &out,
    )
    .unwrap();
    cpu.read_tensor_f32(&TensorView {
        buffer: out.buffer,
        dtype: out.dtype,
        shape: out.shape,
    })
    .unwrap()
}

// Read the physical stream independently of the writer's span resolver.
fn check_pool(row: &SeqStep, memory: &[u8], history: &[f32]) {
    let mut words = row.index_pages.iter().flat_map(|page| {
        let start = page.0 as usize * PAGE_SIZE_64K;
        memory[start..start + PAGE_SIZE_64K].as_chunks::<4>().0
    });
    let mut expected = Vec::new();
    let mut scores = Vec::new();
    for block in history.chunks(4) {
        let sum: f32 = block.iter().sum();
        expected.push(sum);
        for col in 0..320 {
            let word = *words.next().unwrap();
            if col == 0 {
                scores.push(f32::from_le_bytes(word));
            }
            assert_eq!(word, (sum + col as f32).to_le_bytes());
        }
    }
    // Cap reads, not retained history. Compare against a full sort.
    if history.len() > 2048 {
        scores.select_nth_unstable_by(512, |a, b| b.total_cmp(a));
        scores.truncate(512);
    }
    scores.sort_by(f32::total_cmp);
    expected.sort_by(f32::total_cmp);
    assert_eq!(scores, expected[expected.len().saturating_sub(512)..]);
}

// Pooled scores are synthetic. Use every byte of each 10 x 128 entry so
// swapping spans or overwriting an adjacent entry cannot pass unnoticed.
fn exercise(chunk: usize) {
    let layout = layout();
    let mut sched = scheduler(chunk);
    let mut cpu = CpuRefBackend::new(layout.clone(), 16384).unwrap();
    let mut memory = vec![0xff; sched.arena().free_pages() * PAGE_SIZE_64K];
    let req = request(1, 2051);
    let mut history = req.prompt.clone();
    history.push(53);
    let mut state = 0f32;
    let reference: Vec<_> = history
        .iter()
        .map(|&x| {
            state = state * 0.9 + x as f32;
            state
        })
        .collect();
    sched.enqueue(req).unwrap();
    let mut seen = 0;
    while let Some(plan) = sched.plan_step().unwrap() {
        let row = &plan.seqs[0];
        cpu.begin_step(&plan);
        assert_eq!(row.position_offset as usize, seen);
        let end = seen + row.token_ids.len();
        assert_eq!(row.kv_page_tables.len(), end.div_ceil(16));
        let ranges = |entry| {
            layout
                .index_entry_spans(row, entry, PAGE_SIZE_64K)
                .unwrap()
                .map(|(p, r)| {
                    let base = p.0 as usize * PAGE_SIZE_64K;
                    base + r.start..base + r.end
                })
        };
        assert!(
            layout
                .index_entry_spans(row, end.div_ceil(4), PAGE_SIZE_64K)
                .is_err()
        );
        for value in carry(&mut cpu, row) {
            assert_eq!(value.to_bits(), reference[seen].to_bits());
            let entry = seen / 4;
            let mut pooled = if seen % 4 == 0 {
                0.
            } else {
                let start = ranges(entry).next().unwrap().start;
                f32::from_le_bytes(memory[start..start + 4].try_into().unwrap())
            };
            pooled += value;
            let mut column = 0;
            for range in ranges(entry) {
                for word in memory[range].as_chunks_mut::<4>().0 {
                    *word = (pooled + column as f32).to_le_bytes();
                    column += 1;
                }
            }
            assert_eq!(column, 320);
            seen += 1;
            if seen != end && !matches!(seen, 16 | 17 | 204 | 205 | 2048 | 2049) {
                continue;
            }
            check_pool(row, &memory, &reference[..seen]);
        }
        sched
            .complete_step(StepOutput {
                step_id: plan.step_id,
                fence_id: FenceId(plan.step_id),
                sampled_tokens: if row.emit_token {
                    vec![(1, vec![53])]
                } else {
                    vec![]
                },
                top_logprobs: None,
            })
            .unwrap();
    }
    assert_eq!(seen, history.len());
    assert_eq!(sched.arena().in_use_pages(), 0);
}

#[test]
fn paged_history_matches_monolithic_carry_and_pooling() {
    for chunk in [2051, 2048, 204, 17] {
        exercise(chunk);
    }
}

/// Whole-history grants, unlike the indexed layout above, come from the
/// ordinary free-run allocator. A plan row is not a stable lane identifier.
#[test]
fn fixed_history_grants_survive_reordering_and_recycle_after_retirement() {
    use ribn_core::PageId;
    let layout = StateLayout::new(
        vec![StateSlotSpec::Recurrent {
            bytes_per_request: PAGE_SIZE_64K * 3 - 1,
            supports_rollback: false,
        }],
        256,
    )
    .unwrap();
    let mut sched = Scheduler::new(
        SchedulerConfig {
            max_model_len: 256,
            max_concurrency: 2,
            max_tokens_per_step: 32,
            ..Default::default()
        },
        layout,
        PageArena::new(MemoryRegionId(0), PAGE_SIZE_64K, 6).unwrap(),
    )
    .unwrap();
    for (id, len) in [(1, 5), (2, 9), (3, 40)] {
        sched.enqueue(request(id, len)).unwrap();
    }
    let first = sched.plan_step().unwrap().unwrap();
    let [a, b] = first.seqs.as_slice() else {
        panic!("expected both lanes")
    };
    assert_eq!((a.req_id, b.req_id), (1, 2));
    assert_eq!(a.recurrent_pages, [PageId(0), PageId(1), PageId(2)]);
    assert_eq!(b.recurrent_pages, [PageId(3), PageId(4), PageId(5)]);
    sched
        .complete_step(StepOutput {
            step_id: first.step_id,
            fence_id: FenceId(first.step_id),
            sampled_tokens: vec![(1, vec![7]), (2, vec![8])],
            top_logprobs: None,
        })
        .unwrap();
    sched.cancel_request(RequestId(1)).unwrap();
    // complete_step already retired the synchronous receipt. Cancellation
    // must not strand a grant waiting for an unrelated future submission.
    assert_eq!(sched.arena().free_pages(), 3);
    assert_eq!(sched.arena().pending_free_pages(), 0);
    let next = sched.plan_step().unwrap().unwrap();
    let [peer, replacement] = next.seqs.as_slice() else {
        panic!("expected decode and prefill")
    };
    assert_eq!((peer.req_id, peer.position_offset), (2, 9));
    assert_eq!(peer.recurrent_pages, b.recurrent_pages);
    assert_eq!((replacement.req_id, replacement.position_offset), (3, 0));
    assert_eq!(replacement.recurrent_pages, a.recurrent_pages);
    assert!(peer.emit_token && !replacement.emit_token);
}

#[test]
fn full_chunks_and_live_decode_both_advance() {
    let config = SchedulerConfig {
        max_model_len: 2064,
        max_concurrency: 2,
        max_tokens_per_step: 33,
        fixed_prefill_chunk: std::num::NonZeroUsize::new(32),
        ..Default::default()
    };
    let build = |cfg| {
        let layout = layout();
        let pages = layout.pages_for_sequence(2064, PAGE_SIZE_64K) * 2;
        Scheduler::new(
            cfg,
            layout,
            PageArena::new(MemoryRegionId(0), PAGE_SIZE_64K, pages.try_into().unwrap()).unwrap(),
        )
    };
    assert!(
        build(SchedulerConfig {
            max_tokens_per_step: 31,
            ..config.clone()
        })
        .is_err()
    );
    assert!(
        build(SchedulerConfig {
            prefill_cap_when_decoding: 31,
            ..config.clone()
        })
        .is_err()
    );
    let mut sched = build(config).unwrap();
    let mut first = request(1, 5);
    first.sampling.max_tokens = 8;
    sched.enqueue(first).unwrap();
    sched.enqueue(request(2, 99)).unwrap();
    let mut grants = None;
    for (i, n) in [0, 32, 32, 32, 3, 1, 0, 0].into_iter().enumerate() {
        let step = sched.plan_step().unwrap().unwrap();
        let a = &step.seqs[0];
        assert_eq!(
            (a.req_id, a.position_offset as usize, a.token_ids.len()),
            if i == 0 { (1, 0, 5) } else { (1, i + 4, 1) }
        );
        assert_eq!(step.total_tokens(), a.token_ids.len() + n);
        if n != 0 {
            let b = &step.seqs[1];
            assert_eq!(
                (b.req_id, b.position_offset as usize),
                (2, ((i - 1) * 32).min(99))
            );
            assert_eq!(b.emit_token, i >= 4);
            assert_ne!(a.recurrent_pages, b.recurrent_pages);
            let (first, second) = grants
                .get_or_insert_with(|| (a.recurrent_pages.clone(), b.recurrent_pages.clone()));
            assert_eq!(*first, a.recurrent_pages);
            assert_eq!(*second, b.recurrent_pages);
        }
        sched
            .complete_step(StepOutput {
                step_id: step.step_id,
                fence_id: FenceId(step.step_id),
                sampled_tokens: step
                    .seqs
                    .iter()
                    .filter(|s| s.emit_token)
                    .map(|s| (s.req_id, vec![7]))
                    .collect(),
                top_logprobs: None,
            })
            .unwrap();
    }
    assert!(sched.plan_step().unwrap().is_none());
    assert_eq!(
        sched.arena().free_pages(),
        sched.arena().total_pages as usize
    );
    // With no decode peer the extra token is still not a 33rd prefill row.
    sched.enqueue(request(3, 33)).unwrap();
    let isolated = sched.plan_step().unwrap().unwrap();
    assert_eq!(isolated.total_tokens(), 32);
    assert!(!isolated.seqs[0].emit_token);
}

#[test]
fn preserve_chunks_defers_before_reserving_and_keeps_the_tail_shareable() {
    let layout = StateLayout::new(
        vec![StateSlotSpec::Recurrent {
            bytes_per_request: PAGE_SIZE_64K,
            supports_rollback: false,
        }],
        256,
    )
    .unwrap();
    let mut sched = Scheduler::new(
        SchedulerConfig {
            max_model_len: 256,
            max_concurrency: 2,
            max_tokens_per_step: 32,
            fixed_prefill_chunk: std::num::NonZeroUsize::new(32),
            ..Default::default()
        },
        layout,
        PageArena::new(MemoryRegionId(0), PAGE_SIZE_64K, 2).unwrap(),
    )
    .unwrap();
    for (id, len) in [(1, 5), (2, 64), (3, 7)] {
        sched.enqueue(request(id, len)).unwrap();
    }
    // Neither the first prompt's 27 spare tokens nor the next decode's
    // 31 can split request 2. Request 3 must not bypass it.
    for (step, expected) in [
        vec![(1, 5, true)],
        vec![(1, 1, true)],
        vec![(2, 32, false)],
        vec![(2, 32, true)],
        vec![(2, 1, true), (3, 7, true)],
        vec![(3, 1, true)],
    ]
    .into_iter()
    .enumerate()
    {
        let plan = sched.plan_step().unwrap().unwrap();
        assert_eq!(
            plan.seqs
                .iter()
                .map(|s| (s.req_id, s.token_ids.len(), s.emit_token))
                .collect::<Vec<_>>(),
            expected
        );
        if step < 2 {
            assert_eq!(sched.waiting_len(), 2);
            assert_eq!(sched.arena().free_pages(), 1);
        }
        sched
            .complete_step(StepOutput {
                step_id: plan.step_id,
                fence_id: FenceId(plan.step_id),
                sampled_tokens: plan
                    .seqs
                    .iter()
                    .filter(|s| s.emit_token)
                    .map(|s| (s.req_id, vec![7]))
                    .collect(),
                top_logprobs: None,
            })
            .unwrap();
    }
    assert_eq!(sched.arena().free_pages(), 2);
}

#[test]
fn cancelling_a_lane_resets_only_its_carry() {
    let mut sched = scheduler(32);
    let mut cpu = CpuRefBackend::new(layout(), 1024).unwrap();
    for id in [1, 2] {
        sched.enqueue(request(id, 16)).unwrap();
    }
    let first = sched.plan_step().unwrap().unwrap();
    cpu.begin_step(&first);
    carry(&mut cpu, &first.seqs[0]);
    let peer = carry(&mut cpu, &first.seqs[1])[15];
    sched.cancel_request(RequestId(1)).unwrap();
    sched
        .complete_step(StepOutput {
            step_id: first.step_id,
            fence_id: FenceId(first.step_id),
            sampled_tokens: vec![(2, vec![9])],
            top_logprobs: None,
        })
        .unwrap();
    sched.enqueue(request(3, 16)).unwrap();
    let next = sched.plan_step().unwrap().unwrap();
    cpu.begin_step(&next);
    assert_eq!(next.seqs[1].recurrent_pages, first.seqs[0].recurrent_pages);
    assert_eq!(
        carry(&mut cpu, &next.seqs[0])[0].to_bits(),
        (peer * 0.9 + 9.).to_bits()
    );
    assert_eq!(carry(&mut cpu, &next.seqs[1])[0].to_bits(), 16f32.to_bits());
}
