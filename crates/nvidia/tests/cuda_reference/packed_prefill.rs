//! Exercise the packed lane through actual submission, not just its selector.
use std::sync::Arc;
use std::time::{Duration, Instant};

use cudarc::driver::CudaContext;
use engine_core::{
    BackendError, ComputeBackend, DeviceId, ExecutionBatch, ExecutionPhase, ExecutionSegment,
    ExecutionTokenInput, InferenceState, InferenceStateSet, LogicalStateManager, RequestId,
    SamplingParams, StateRelease, StateRequirement, WeightBinding,
};
use engine_nvidia::{CudaQwen35Decode, CudaQwen35ServingDispatcher, NvidiaBackend, QwenLayerKind};
use engine_qwen::{QwenGguf, QwenLayerKind as ModelLayerKind};
use ribn_foundation::BytePool;

type Backend = NvidiaBackend<CudaQwen35ServingDispatcher>;
const A: [u32; 8] = [760, 6511, 314, 9338, 369, 12_675, 1017, 283];
const B: [u32; 4] = [15496, 11, 1938, 389];
const C: [u32; 11] = [9311, 29892, 3300, 264, 2361, 29892, 1660, 470, 389, 304, 13];

fn row(
    state: &InferenceStateSet,
    id: u64,
    phase: ExecutionPhase,
    input: ExecutionTokenInput,
    sample: SamplingParams,
) -> ExecutionSegment {
    ExecutionSegment::new(
        RequestId::new(id).unwrap(),
        phase,
        1,
        input.token_count(),
        state.token_position().unwrap(),
        state.requirements(),
    )
    .unwrap()
    .with_token_input(input)
    .unwrap()
    .with_sampling(sample)
}

fn prompt(tokens: &[u32]) -> ExecutionTokenInput {
    ExecutionTokenInput::prompt(Arc::from(tokens), 0, u32::try_from(tokens.len()).unwrap()).unwrap()
}

fn submit(
    backend: &mut Backend,
    manager: &mut LogicalStateManager,
    states: &mut [InferenceStateSet],
    segments: Vec<ExecutionSegment>,
    retire: Option<usize>,
) -> Vec<u32> {
    let batch = ExecutionBatch::new(segments).unwrap();
    let id = backend.submit(&batch, states).unwrap();
    if let Some(index) = retire {
        assert_eq!(
            backend.release_inference_state(&states[index]).unwrap(),
            StateRelease::Deferred
        );
        assert_eq!(backend.dispatcher().state_registry().len(), states.len());
    }
    let start = Instant::now();
    let event = loop {
        if let Some(event) = backend.poll(id).unwrap() {
            break event;
        }
        assert!(start.elapsed() < Duration::from_secs(120));
        std::thread::sleep(Duration::from_millis(1));
    };
    assert_eq!(event.events().len(), batch.len());
    let picks = event
        .events()
        .iter()
        .zip(batch.segments())
        .map(|(result, segment)| {
            assert_eq!(result.request(), segment.request());
            assert_eq!(result.phase(), segment.phase());
            assert_eq!(result.token_count(), segment.token_count());
            result.output_token().unwrap()
        })
        .collect();
    let ends = batch
        .segments()
        .iter()
        .map(|row| row.state_position() + row.token_count())
        .collect::<Vec<_>>();
    manager.commit_batch(states, &ends).unwrap();
    if let Some(index) = retire {
        assert_eq!(
            backend.release_inference_state(&states[index]).unwrap(),
            StateRelease::Released
        );
        manager.release_set(&states[index]).unwrap();
        assert_eq!(
            backend.dispatcher().state_registry().len(),
            states.len() - 1
        );
    }
    picks
}

#[test]
#[ignore = "requires an idle CUDA GPU and the pinned ENGINE_QWEN_GGUF"]
#[expect(
    clippy::too_many_lines,
    reason = "share one artifact upload across both physical arms and the failed enqueue"
)]
fn packed_prefill_preserves_ragged_results_peers_and_retirement() {
    let provider =
        QwenGguf::open_with_kv_block_tokens(std::env::var("ENGINE_QWEN_GGUF").unwrap(), 16)
            .unwrap();
    assert_eq!(
        provider.artifact_id(),
        "gguf:sha256:322e194ff79741c7baa497c240f677f54b201b0efab44ca8e50f122b39123482"
    );
    let device = DeviceId::new(0);
    let context = CudaContext::new(0).unwrap();
    let stream = context.new_stream().unwrap();
    let weights = super::stage_full_text_path(&provider, &context, &stream);
    let kinds = (0..64)
        .map(|i| match provider.layer_kind(i).unwrap() {
            ModelLayerKind::Recurrent => QwenLayerKind::Recurrent,
            ModelLayerKind::FullAttention => QwenLayerKind::FullAttention,
        })
        .collect::<Vec<_>>();
    let greedy = SamplingParams::greedy(None);
    let prefill = ExecutionPhase::Prefill;
    let decode = ExecutionPhase::Decode;
    let mut outputs = Vec::new();
    for packed in [false, true] {
        let executor = CudaQwen35Decode::new(
            &context,
            Arc::clone(&stream),
            Arc::clone(&weights),
            kinds.clone(),
            provider.config().rms_norm_epsilon,
        )
        .unwrap();
        let dispatcher =
            CudaQwen35ServingDispatcher::new(&context, executor, Arc::clone(&stream), 3)
                .unwrap()
                .with_prefill_chunk(8)
                .unwrap()
                .with_sampled_prefill_final(true);
        let mut dispatcher = if packed {
            dispatcher.with_packed_prefill(64).unwrap()
        } else {
            dispatcher
        };
        let diagnostics = dispatcher.observe_dispatch();
        let mut backend = NvidiaBackend::new(device, WeightBinding::empty(device), dispatcher);
        let mut manager = LogicalStateManager::new(device, BytePool::new(1 << 30).shared());
        let mut allocate = |capacity| {
            let states = provider
                .state_requirements()
                .iter()
                .map(|r| match r.for_tokens(capacity).unwrap() {
                    StateRequirement::FullAttentionKv(spec) => {
                        manager.allocate_kv(spec).map(InferenceState::from)
                    }
                    StateRequirement::Recurrent(spec) => {
                        manager.allocate_recurrent(spec).map(InferenceState::from)
                    }
                })
                .collect::<Result<Vec<_>, _>>()
                .unwrap();
            InferenceStateSet::new(states).unwrap()
        };
        let mut states = [allocate(32), allocate(48), allocate(64)];
        let setup = vec![
            row(&states[0], 1, prefill, prompt(&A[..3]), greedy),
            row(&states[1], 2, prefill, prompt(&B), greedy),
        ];
        let earlier = submit(&mut backend, &mut manager, &mut states[..2], setup, None);
        // Slots 0 and 2 share weights, but have distinct prefixes and KV capacities.
        // Slot 1 must keep its original result slot even though it runs separately.
        let mixed = vec![
            row(&states[0], 1, prefill, prompt(&A[3..]), greedy),
            row(
                &states[1],
                2,
                decode,
                ExecutionTokenInput::decode(earlier[1]),
                greedy,
            ),
            row(&states[2], 3, prefill, prompt(&C), greedy),
        ];
        let picks = submit(&mut backend, &mut manager, &mut states, mixed, Some(2));
        let mixed_work = backend.dispatcher().last_settled_work();
        assert_eq!(mixed_work.prefill_tokens, 16);
        assert_eq!(
            mixed_work.packed_prefill_tokens,
            if packed { 16 } else { 0 }
        );
        assert_eq!(mixed_work.decode_lane_calls[1], 1);
        let peer = (0..2)
            .map(|i| {
                row(
                    &states[i],
                    u64::try_from(i).unwrap() + 1,
                    decode,
                    ExecutionTokenInput::decode(picks[i]),
                    greedy,
                )
            })
            .collect();
        let follow = submit(&mut backend, &mut manager, &mut states[..2], peer, None);
        let settled = backend.dispatcher().last_settled_work();
        assert_eq!(settled.prefill_tokens, 0);
        assert_eq!(settled.decode_lane_calls[2], 1);
        outputs.push((earlier, picks, follow));
        let work = diagnostics.snapshot().work;
        assert_eq!(
            (
                work.packed_prefill_tiles,
                work.packed_prefill_rows,
                work.packed_prefill_tokens
            ),
            if packed { (1, 2, 16) } else { (0, 0, 0) }
        );
        if packed {
            // Fail after the first two rows have enqueued a packed tile, before
            // the whole offer can record completion. Prior target state stays
            // owned until drain; nothing advances the logical continuation.
            let requirements = states[1].requirements();
            let replacement = requirements
                .iter()
                .map(|r| match *r {
                    StateRequirement::FullAttentionKv(spec) => {
                        manager.allocate_kv(spec).map(InferenceState::from)
                    }
                    StateRequirement::Recurrent(spec) => {
                        manager.allocate_recurrent(spec).map(InferenceState::from)
                    }
                })
                .collect::<Result<Vec<_>, _>>()
                .unwrap();
            states[2] = InferenceStateSet::new(replacement).unwrap();
            let invalid = SamplingParams::new(None, 1.0, 1.0, 0).unwrap();
            let batch = ExecutionBatch::new(vec![
                row(&states[0], 1, prefill, prompt(&A[..5]), greedy),
                row(&states[1], 2, prefill, prompt(&C), greedy),
                row(&states[2], 4, prefill, prompt(&B[..1]), invalid),
            ])
            .unwrap();
            assert!(matches!(
                backend.submit(&batch, &mut states),
                Err(BackendError::Unsupported(_))
            ));
            assert_eq!(backend.dispatcher().pending_submissions(), 0);
            assert_eq!(backend.dispatcher().state_registry().len(), 2);
            assert_eq!(diagnostics.snapshot().enqueue_failures, 1);
            assert_eq!(backend.dispatcher().last_settled_work(), settled);
        }
        for state in &states[..if packed { 3 } else { 2 }] {
            assert_eq!(
                backend.release_inference_state(state).unwrap(),
                StateRelease::Released
            );
            manager.release_set(state).unwrap();
        }
        assert_eq!(manager.used_bytes(), 0);
        assert!(backend.dispatcher().state_registry().is_empty());
    }
    assert_eq!(outputs[0], outputs[1]);
}
