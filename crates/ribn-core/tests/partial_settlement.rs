//! Host-only verification round over the ordinary one-token scheduler contract.
//! Draft work is private: only a later planned input can promote a verified row.

use std::collections::VecDeque;

use ribn_core::{
    DType, FenceId, FinishReason, MemoryRegionId, ModelRunner, PAGE_SIZE_64K, PageArena,
    PrefixNamespace, RequestId, RequestSpec, SamplingParams, Scheduler, SchedulerConfig, SeqStep,
    StateLayout, StateSlotSpec, StepEvent, StepOutput, StepPlan,
};

const BLOCK: usize = 4;
const PAGES: usize = 12;
const WIDTH: usize = 6;
const PROMPT: [u32; 3] = [7, 8, 9];
const PEER: [u32; 3] = [17, 18, 19];

// Both components affect every greedy decision. Use a separate physical page for
// the hybrid accumulator; paged-only histories recover solely from the KV table.
#[derive(Clone, Copy, Default)]
struct State {
    kv: u32,
    recurrent: u32,
}

impl State {
    fn next(self) -> u32 {
        (self.kv ^ self.recurrent) % 251
    }

    fn consume(self, token: u32, hybrid: bool) -> Self {
        Self {
            kv: self.kv.rotate_left(5) ^ (token + 1),
            recurrent: if hybrid {
                self.recurrent.wrapping_mul(31).wrapping_add(token + 3)
            } else {
                0
            },
        }
    }
}

fn cold(prompt: &[u32], count: usize, hybrid: bool) -> Vec<u32> {
    let mut state = prompt
        .iter()
        .fold(State::default(), |s, &t| s.consume(t, hybrid));
    (0..count)
        .map(|_| {
            let next = state.next();
            state = state.consume(next, hybrid);
            next
        })
        .collect()
}

struct Target {
    layout: StateLayout,
    pages: [[u32; BLOCK]; PAGES],
    draft: [u32; WIDTH],
    staged: VecDeque<State>,
    promoted: usize,
    evaluated: usize,
}

impl Target {
    // Evaluate *all* draft inputs, even after divergence. Later matches cannot
    // repair an earlier mismatch: their state depends on a rejected input.
    fn verify(&mut self, mut state: State, hybrid: bool) {
        assert!(self.staged.is_empty());
        let mut accepted = WIDTH;
        for (i, token) in self.draft.into_iter().enumerate() {
            if token != state.next() {
                accepted = accepted.min(i);
            }
            state = state.consume(token, hybrid);
            self.staged.push_back(state);
            self.evaluated += 1;
        }
        self.staged.truncate(accepted);
    }

    fn run(&mut self, seq: &SeqStep) -> u32 {
        let page = |pos: usize| seq.kv_page_tables[pos / BLOCK].0 as usize;
        let recurrent = seq.recurrent_pages.first().map(|p| p.0 as usize);
        let hybrid = recurrent.is_some();
        let start = seq.position_offset as usize;
        let mut state = if start == 0 {
            State::default()
        } else {
            State {
                kv: self.pages[page(start - 1)][(start - 1) % BLOCK],
                recurrent: recurrent.map_or(0, |p| self.pages[p][0]),
            }
        };
        for (i, &token) in seq.token_ids.iter().enumerate() {
            let pos = start + i;
            state = if seq.req_id == 1 && !self.staged.is_empty() {
                assert_eq!(pos, PROMPT.len() + self.promoted);
                assert_eq!(token, self.draft[self.promoted]);
                self.promoted += 1;
                self.staged.pop_front().unwrap()
            } else {
                self.evaluated += 1;
                state.consume(token, hybrid)
            };
            self.pages[page(pos)][pos % BLOCK] = state.kv;
            if let Some(p) = recurrent {
                self.pages[p][0] = state.recurrent;
            }
        }
        if seq.req_id == 1 && start == 0 {
            self.verify(state, hybrid);
        }
        state.next()
    }
}

impl ModelRunner for Target {
    fn state_layout(&self) -> &StateLayout {
        &self.layout
    }

    fn retire_request(&mut self, req_id: u64) {
        if req_id == 1 {
            self.staged.clear();
        }
    }

    fn execute_step(&mut self, plan: &StepPlan) -> ribn_core::Result<StepOutput> {
        let sampled_tokens = plan
            .seqs
            .iter()
            .rev()
            .map(|seq| {
                assert!(seq.emit_token);
                (seq.req_id, vec![self.run(seq)])
            })
            .collect();
        Ok(StepOutput {
            step_id: plan.step_id,
            fence_id: FenceId(plan.step_id),
            sampled_tokens,
            top_logprobs: None,
        })
    }
}

fn request(id: u64, prompt: &[u32], count: usize) -> RequestSpec {
    RequestSpec {
        req_id: RequestId(id),
        namespace: PrefixNamespace {
            model_id: 1,
            adapter_id: None,
            tenant_salt: 0,
        },
        prompt: prompt.to_vec(),
        sampling: SamplingParams {
            max_tokens: count as u32,
            ..SamplingParams::default()
        },
        eos_token_ids: vec![],
        grammar_mask: None,
    }
}

fn layout(hybrid: bool) -> StateLayout {
    let mut slots = vec![StateSlotSpec::KvCache {
        num_kv_heads: 1,
        head_dim: 16,
        dtype: DType::Bf16,
        unified_k_as_v: false,
        window: None,
        prefix_cacheable: true,
    }];
    if hybrid {
        slots.push(StateSlotSpec::Recurrent {
            bytes_per_request: 4,
            supports_rollback: false,
        });
    }
    StateLayout::new(slots, BLOCK as u32).unwrap()
}

fn exercise(hybrid: bool, accepted: usize, cancel_after: Option<usize>) {
    let layout = layout(hybrid);
    let mut scheduler = Scheduler::new(
        SchedulerConfig {
            max_concurrency: 2,
            max_model_len: 16,
            ..SchedulerConfig::default()
        },
        layout.clone(),
        PageArena::new(MemoryRegionId(0), PAGE_SIZE_64K, PAGES as u32).unwrap(),
    )
    .unwrap();
    let expected = cold(&PROMPT, WIDTH + 3, hybrid);
    let mut draft: [u32; WIDTH] = expected[..WIDTH].try_into().unwrap();
    if accepted < WIDTH {
        draft[accepted] ^= 1;
    }
    let mut target = Target {
        layout,
        pages: [[u32::MAX; BLOCK]; PAGES],
        draft,
        staged: VecDeque::with_capacity(WIDTH),
        promoted: 0,
        evaluated: 0,
    };
    scheduler
        .enqueue(request(1, &PROMPT, expected.len()))
        .unwrap();
    scheduler
        .enqueue(request(2, &PEER, expected.len()))
        .unwrap();
    let mut outputs = [Vec::new(), Vec::new(), Vec::new()];
    // Query the rejected branch, not just the corrected branch. A trailing
    // sentinel lets the scheduler reuse every eligible full block.
    let mut probe = PROMPT.to_vec();
    probe.extend(draft);
    probe.push(42);
    let delivered = cancel_after.unwrap_or(expected.len());
    // The last sampled token is not yet an evaluated input.
    let reusable = if hybrid {
        0
    } else {
        (PROMPT.len() + accepted.min(delivered - 1)) / BLOCK * BLOCK
    };
    // Replace a cancelled lane immediately while the other request continues.
    let probe_round = delivered + 1;
    for round in 1..=expected.len().max(delivered + 3) {
        if round == probe_round {
            assert!(target.staged.is_empty());
            scheduler.enqueue(request(3, &probe, 3)).unwrap();
        }
        let plan = scheduler.plan_step().unwrap().unwrap();
        if round == probe_round {
            let probe_seq = plan.seqs.iter().find(|s| s.req_id == 3).unwrap();
            assert_eq!(probe_seq.position_offset as usize, reusable);
        }
        let receipt = target.execute_step(&plan).unwrap();
        for event in scheduler.complete_step(receipt).unwrap() {
            match event {
                StepEvent::Token {
                    req_id, token_id, ..
                } => {
                    outputs[req_id.0 as usize - 1].push(token_id);
                }
                StepEvent::Finished { req_id, .. } => target.retire_request(req_id.0),
            }
        }
        if round == 1 {
            assert_eq!(target.staged.len(), accepted);
            assert_eq!(target.evaluated, WIDTH + PROMPT.len() + PEER.len());
            assert_eq!(scheduler.radix().cached_pages(), 0);
        }
        if Some(round) == cancel_after {
            let event = scheduler.cancel_request(RequestId(1)).unwrap();
            assert!(matches!(
                event,
                Some(StepEvent::Finished {
                    reason: FinishReason::Cancelled,
                    generated_tokens,
                    ..
                }) if generated_tokens == round
            ));
            assert_eq!(target.staged.len(), accepted.saturating_sub(round - 1));
            target.retire_request(1);
        }
    }
    assert_eq!(outputs[0], expected[..delivered]);
    assert_eq!(outputs[1], cold(&PEER, expected.len(), hybrid));
    assert_eq!(outputs[2], cold(&probe, 3, hybrid));
    assert_eq!(target.promoted, accepted.min(delivered - 1));
    let inputs = scheduler.settled_inputs();
    assert_eq!(inputs.reused as usize, reusable);
    assert_eq!(
        inputs.decode as usize,
        delivered - 1 + expected.len() - 1 + 2
    );
    assert_eq!(
        target.evaluated,
        (inputs.prefill + inputs.decode) as usize + WIDTH - target.promoted
    );
    assert!(scheduler.plan_step().unwrap().is_none());
    scheduler.flush_unpinned_prefix_cache().unwrap();
    assert_eq!(scheduler.arena().free_pages(), PAGES);
}

#[test]
fn rejected_suffix_is_private_across_block_boundaries() {
    for hybrid in [false, true] {
        for accepted in 0..=WIDTH {
            exercise(hybrid, accepted, None);
        }
    }
}

#[test]
fn cancellation_retires_unpromoted_rows_without_disturbing_peer() {
    for hybrid in [false, true] {
        for delivered in 1..=WIDTH + 1 {
            exercise(hybrid, 5, Some(delivered));
        }
    }
}
