use std::sync::{Arc, Mutex};

use engine_core::{
    BackendError, ComputeBackend, DataType, DeviceId, ExecutionBatch, ExecutionBatchEvent,
    ExecutionEvent, ExecutionPhase, InferenceStateSet, KvStateSpec, StateRequirement,
};
use ribn::{
    Engine, EngineConfig, Event, FinishReason, GenerationExecutor, GenerationLimits,
    GenerationOptions, RequestId, SchedulePolicy,
};

use super::*;

#[derive(Clone, Copy)]
enum BackendFault {
    Submit,
    Output,
    Release,
}

#[derive(Default)]
struct Control {
    pending_polls: usize,
    fault: Option<BackendFault>,
    defer_release: bool,
    probe_preparation: bool,
    releases: usize,
    admissions: Vec<SequenceId>,
    batches: Vec<Vec<(ExecutionPhase, u32, u32)>>,
    /// Concrete KV token capacity of each row's state, as the backend received it.
    kv_capacities: Vec<u32>,
}

struct Backend {
    device: DeviceId,
    pending: Option<ExecutionBatchEvent>,
    control: Arc<Mutex<Control>>,
    id: u64,
}

impl ComputeBackend for Backend {
    fn device(&self) -> DeviceId {
        self.device
    }
    fn submit(
        &mut self,
        batch: &ExecutionBatch,
        states: &mut [InferenceStateSet],
    ) -> Result<BackendSubmissionId, BackendError> {
        self.validate_execution(batch, states)?;
        let mut control = self.control.lock().unwrap();
        control.kv_capacities.extend(
            states
                .iter()
                .filter_map(|state| state.kv().map(|kv| kv.spec().capacity_tokens())),
        );
        control.batches.push(
            batch
                .segments()
                .iter()
                .map(|row| (row.phase(), row.state_position(), row.token_count()))
                .collect(),
        );
        if matches!(control.fault, Some(BackendFault::Submit)) {
            return Err(BackendError::ExecutionFailed(
                "injected submission failure".into(),
            ));
        }
        assert!(self.pending.is_none());
        self.id += 1;
        let events = batch
            .segments()
            .iter()
            .map(|row| {
                let result =
                    ExecutionEvent::new(row.request(), row.phase(), row.token_count()).unwrap();
                if row.requests_sampling() {
                    result.with_output_token(
                        if matches!(control.fault, Some(BackendFault::Output)) {
                            100
                        } else {
                            7
                        },
                    )
                } else {
                    result
                }
            })
            .collect();
        self.pending = Some(ExecutionBatchEvent::new(events).unwrap());
        Ok(BackendSubmissionId::new(self.id).unwrap())
    }
    fn poll(
        &mut self,
        _: BackendSubmissionId,
    ) -> Result<Option<ExecutionBatchEvent>, BackendError> {
        let mut control = self.control.lock().unwrap();
        if control.pending_polls > 0 {
            control.pending_polls -= 1;
            return Ok(None);
        }
        Ok(self.pending.take())
    }
    fn release_inference_state(
        &mut self,
        _: &InferenceStateSet,
    ) -> Result<StateRelease, BackendError> {
        assert!(self.pending.is_none(), "release precedes barrier");
        let mut control = self.control.lock().unwrap();
        if matches!(control.fault, Some(BackendFault::Release)) {
            return Err(BackendError::ExecutionFailed(
                "injected release failure".into(),
            ));
        }
        if control.defer_release {
            return Ok(StateRelease::Deferred);
        }
        control.releases += 1;
        Ok(StateRelease::Released)
    }
}

struct Model(QwenExecution<Backend>);
impl GenerationExecutor for Model {
    fn info(&self) -> &ExecutorInfo {
        self.0.info()
    }
    fn admit(
        &mut self,
        _request_id: RequestId,
        id: SequenceId,
        request: &TokenRequest,
    ) -> Result<Admission, ExecutionError> {
        self.0.backend.control.lock().unwrap().admissions.push(id);
        self.0.admit(id, request)
    }
    fn prepare(&mut self, batch: &[BatchItem]) -> Result<ribn::BatchPreparation, ExecutionError> {
        let prepared = self.0.prepare(batch)?;
        let probe = std::mem::take(&mut self.0.backend.control.lock().unwrap().probe_preparation);
        if probe {
            let reserved = self.0.manager.used_bytes();
            assert!(self.0.release(batch[0].sequence).is_err());
            let mut changed = batch.to_vec();
            changed[0].token_budget += 1;
            assert!(self.0.submit(&changed).is_err());
            self.0.abandon_preparation();
            self.0.abandon_preparation();
            assert_eq!(self.0.manager.used_bytes(), reserved);
            return self.0.prepare(batch);
        }
        Ok(prepared)
    }
    fn abandon_preparation(&mut self) -> Result<(), ExecutionError> {
        self.0.abandon_preparation();
        Ok(())
    }
    fn submit(&mut self, batch: &[BatchItem]) -> Result<SubmissionId, ExecutionError> {
        self.0.submit(batch)
    }
    fn poll(&mut self, id: SubmissionId) -> Result<Option<Vec<StepCompletion>>, ExecutionError> {
        self.0.poll(id)
    }
    fn release(&mut self, id: SequenceId) -> Result<(), ExecutionError> {
        self.0.release(id)
    }
    fn synchronize(&mut self) -> Result<(), ExecutionError> {
        self.0.backend.control.lock().unwrap().pending_polls = 0;
        self.0.drain_after_barrier()
    }
}

/// The fixture declares four-token KV pages and a 64-token bound: sixteen pages,
/// 32 bytes each, so 512 bytes of declared capacity. A request reaching six tokens
/// holds two pages (eight tokens, 64 bytes).
const FIXTURE_CONTEXT_TOKENS: u32 = 64;
const FIXTURE_PAGE_TOKENS: u32 = 4;

fn fixture_requirements() -> Vec<StateRequirement> {
    vec![StateRequirement::FullAttentionKv(
        KvStateSpec::with_pages(
            1,
            1,
            2,
            FIXTURE_PAGE_TOKENS,
            FIXTURE_CONTEXT_TOKENS / FIXTURE_PAGE_TOKENS,
            DataType::F16,
        )
        .unwrap(),
    )]
}

fn model_with_capacity(control: Arc<Mutex<Control>>, capacity: u64) -> Model {
    model_with_requirements(
        control,
        ribn_foundation::BytePool::new(capacity).shared(),
        fixture_requirements(),
    )
}

fn model_with_requirements(
    control: Arc<Mutex<Control>>,
    pool: Arc<ribn_foundation::BytePool>,
    requirements: Vec<StateRequirement>,
) -> Model {
    let device = DeviceId::new(0);
    let requirements: Arc<[StateRequirement]> = requirements.into();
    let info = ExecutorInfo {
        name: "Qwen adapter fixture".into(),
        limits: GenerationLimits {
            context_tokens: 64,
            max_sequences: 2,
            max_batch_tokens: 8,
            max_decode_tokens: 1,
        },
    };
    Model(QwenExecution::new(
        Backend {
            device,
            pending: None,
            control,
            id: 0,
        },
        info,
        Arc::clone(&requirements),
        engine_core::LogicalStateManager::new(device, pool),
        100,
    ))
}

fn engine(control: Arc<Mutex<Control>>) -> Engine {
    engine_with_capacity(
        control,
        state::capacity(&fixture_requirements(), 2).unwrap(),
    )
}

fn engine_with_capacity(control: Arc<Mutex<Control>>, capacity: u64) -> Engine {
    engine_with_model(model_with_capacity(control, capacity))
}

fn engine_with_model(model: Model) -> Engine {
    Engine::new(
        model,
        EngineConfig {
            max_active_requests: 2,
            max_queued_requests: 2,
            max_queued_input_tokens: 128,
            max_buffered_events: 32,
            max_events_per_request: 64,
        },
        SchedulePolicy {
            max_batch_tokens: 8,
            prefill_chunk_tokens: 2,
            ..SchedulePolicy::default()
        },
    )
    .unwrap()
}

fn request(tokens: Vec<u32>) -> TokenRequest {
    TokenRequest::new(
        tokens,
        GenerationOptions {
            max_output_tokens: 3,
            ..GenerationOptions::default()
        },
    )
}

#[test]
fn prepared_qwen_protects_continuation_and_consumes_only_its_exact_batch() {
    let control = Arc::new(Mutex::new(Control {
        probe_preparation: true,
        ..Control::default()
    }));
    let mut engine = engine(control.clone());
    engine.enqueue(request(vec![1, 2, 3])).unwrap();
    let mut events = Vec::new();
    for _ in 0..16 {
        engine.step().unwrap();
        events.extend(std::iter::from_fn(|| engine.pop_event()));
        if engine.status().requests == 0 {
            break;
        }
    }
    assert!(
        matches!(events.last(), Some(Event::Finished { reason: FinishReason::Length, usage, .. }) if usage.completion_tokens == 3)
    );
    assert_eq!(control.lock().unwrap().releases, 1);
    engine.shutdown().unwrap();
}

#[test]
fn qwen_bridge_preserves_chunk_boundaries_completion_and_cancellation() {
    let control = Arc::new(Mutex::new(Control {
        pending_polls: 1,
        ..Control::default()
    }));
    let mut engine = engine(control.clone());
    let first = engine.enqueue(request(vec![1, 2, 3])).unwrap();
    let peer = engine.enqueue(request(vec![4, 5, 6])).unwrap();
    engine.step().unwrap();
    assert_eq!(engine.committed_prefix(peer), Some(0));
    engine.cancel(first).unwrap();
    engine.step().unwrap();
    assert!(engine.pop_event().is_none());
    let mut events = Vec::new();
    for _ in 0..16 {
        engine.step().unwrap();
        while let Some(event) = engine.pop_event() {
            events.push(event);
        }
        if engine.status().requests == 0 {
            break;
        }
    }
    assert_eq!(
        events
            .iter()
            .filter(|event| matches!(event, Event::Token { request, .. } if *request == first))
            .count(),
        0
    );
    assert_eq!(
        events
            .iter()
            .filter(|event| matches!(event, Event::Token { request, token: 7 } if *request == peer))
            .count(),
        3
    );
    assert_eq!(
        events
            .iter()
            .filter(|event| matches!(event, Event::Finished { .. }))
            .count(),
        2
    );
    let control = control.lock().unwrap();
    assert_eq!(control.releases, 2);
    assert!(
        control
            .batches
            .iter()
            .flatten()
            .any(|row| *row == (ExecutionPhase::Prefill, 2, 1))
    );
    assert!(
        control
            .batches
            .iter()
            .flatten()
            .any(|row| *row == (ExecutionPhase::Decode, 3, 1))
    );
}

#[test]
fn adapter_rejects_unsupported_semantics_before_allocating() {
    let control = Arc::new(Mutex::new(Control::default()));
    let mut engine = engine(control.clone());
    let mut input = request(vec![1]);
    input.options.sampling.temperature = 1.0;
    engine.enqueue(input).unwrap();
    engine.enqueue(request(vec![100])).unwrap();
    engine.step().unwrap();
    assert_eq!(engine.status().requests, 0);
    assert_eq!(control.lock().unwrap().releases, 0);
    for _ in 0..2 {
        assert!(matches!(
            engine.pop_event(),
            Some(Event::Finished {
                reason: ribn::FinishReason::InvalidRequest(_),
                ..
            })
        ));
    }
}

#[test]
fn adapter_returns_leases_on_submission_and_completion_failure() {
    for submit in [false, true] {
        let control = Arc::new(Mutex::new(Control {
            fault: Some(if submit {
                BackendFault::Submit
            } else {
                BackendFault::Output
            }),
            ..Control::default()
        }));
        let mut engine = engine(control.clone());
        let id = engine.enqueue(request(vec![1])).unwrap();
        let first = engine.step();
        assert!(if submit {
            first.is_err()
        } else {
            first.is_ok() && engine.step().is_err()
        });
        assert_eq!(engine.committed_prefix(id), Some(0));
        assert_eq!(control.lock().unwrap().releases, 0);
        engine.shutdown().unwrap();
        assert_eq!(control.lock().unwrap().releases, 1);
    }
}

#[test]
fn adapter_release_failure_is_retryable_after_output_completion() {
    let control = Arc::new(Mutex::new(Control {
        fault: Some(BackendFault::Release),
        ..Control::default()
    }));
    let mut engine = engine(control.clone());
    let mut input = request(vec![1]);
    input.options.max_output_tokens = 1;
    engine.enqueue(input).unwrap();
    engine.step().unwrap();
    assert!(engine.step().is_err());
    assert_eq!(engine.status().active_sequences, 1);
    control.lock().unwrap().fault = None;
    engine.step().unwrap();
    assert_eq!(engine.status().requests, 0);
    assert_eq!(control.lock().unwrap().releases, 1);
}

#[test]
fn deferred_physical_release_keeps_the_sequence_and_its_full_charge_until_retry() {
    const SEQUENCE_BYTES: u64 = 32;
    let control = Arc::new(Mutex::new(Control {
        defer_release: true,
        ..Control::default()
    }));
    let pool = ribn_foundation::BytePool::new(SEQUENCE_BYTES).shared();
    let model = model_with_requirements(control.clone(), Arc::clone(&pool), fixture_requirements());
    let mut engine = engine_with_model(model);
    let mut input = request(vec![1]);
    input.options.max_output_tokens = 1;
    engine.enqueue(input).unwrap();
    engine.step().unwrap();
    assert_eq!(pool.granted(), SEQUENCE_BYTES);
    let wait = pool.capacity_wait();

    let error = engine.step().unwrap_err();
    assert!(
        error
            .to_string()
            .contains("Qwen physical state release is deferred")
    );
    assert_eq!(engine.status().active_sequences, 1);
    assert_eq!(pool.granted(), SEQUENCE_BYTES);
    assert!(!wait.changed());
    assert_eq!(control.lock().unwrap().releases, 0);

    control.lock().unwrap().defer_release = false;
    engine.step().unwrap();
    assert_eq!(engine.status().active_sequences, 0);
    assert_eq!(pool.granted(), 0);
    assert!(wait.changed());
    assert_eq!(control.lock().unwrap().releases, 1);
}

#[test]
fn adapter_shutdown_drains_a_pending_batch_before_release() {
    let control = Arc::new(Mutex::new(Control {
        pending_polls: 10,
        ..Control::default()
    }));
    let mut engine = engine(control.clone());
    engine.enqueue(request(vec![1])).unwrap();
    engine.step().unwrap();
    engine.shutdown().unwrap();
    assert_eq!(engine.status().requests, 0);
    assert_eq!(control.lock().unwrap().releases, 1);
}

/// Drive the engine until every request has settled, collecting its events.
fn drive(engine: &mut Engine) -> Vec<Event> {
    let mut events = Vec::new();
    for _ in 0..32 {
        engine.step().unwrap();
        while let Some(event) = engine.pop_event() {
            events.push(event);
        }
        if engine.status().requests == 0 {
            break;
        }
    }
    events
}

#[test]
fn continuation_state_capacity_follows_the_request_not_the_declared_bound() {
    let control = Arc::new(Mutex::new(Control::default()));
    let mut engine = engine(control.clone());
    engine.enqueue(request(vec![1, 2, 3])).unwrap();
    let events = drive(&mut engine);
    assert_eq!(
        events
            .iter()
            .filter(|event| matches!(event, Event::Finished { .. }))
            .count(),
        1
    );
    // The fixture declares a 64-token bound; a 3-token prompt with a 3-token budget
    // can only reach 6, which is two four-token pages rather than the whole bound.
    let capacities = control.lock().unwrap().kv_capacities.clone();
    assert!(!capacities.is_empty() && capacities.iter().all(|&tokens| tokens == 8));
}

#[test]
fn insufficient_continuation_capacity_waits_for_a_release_instead_of_failing() {
    let control = Arc::new(Mutex::new(Control::default()));
    // Two four-token pages are 64 bytes: exactly one sequence fits, so the peer
    // waits for its release rather than being refused.
    let mut engine = engine_with_capacity(control.clone(), 64);
    engine.enqueue(request(vec![1, 2, 3])).unwrap();
    engine.enqueue(request(vec![4, 5, 6])).unwrap();
    engine.step().unwrap();
    assert_eq!(engine.status().active_sequences, 1);
    assert_eq!(control.lock().unwrap().kv_capacities, vec![8]);
    // Releasing the first sequence's continuation admits the peer, which then
    // completes normally: backpressure, not request-local rejection.
    let events = drive(&mut engine);
    assert_eq!(
        events
            .iter()
            .filter(|event| matches!(event, Event::Finished { .. }))
            .count(),
        2
    );
    let control = control.lock().unwrap();
    assert!(!control.kv_capacities.is_empty());
    assert!(control.kv_capacities.iter().all(|&tokens| tokens == 8));
    // One admission for the first request, one failed capacity attempt for the
    // peer, and one retry after release. Decode progress is not capacity readiness.
    let attempts = control.admissions.len();
    drop(control);
    assert_eq!(attempts, 3);
}

#[test]
fn closed_continuation_authority_rejects_a_waiter_without_losing_its_live_peer() {
    let control = Arc::new(Mutex::new(Control::default()));
    let pool = ribn_foundation::BytePool::new(64).shared();
    let model = model_with_requirements(control.clone(), Arc::clone(&pool), fixture_requirements());
    let mut engine = engine_with_model(model);
    let live = engine.enqueue(request(vec![1, 2, 3])).unwrap();
    let waiter = engine.enqueue(request(vec![4, 5, 6])).unwrap();
    engine.step().unwrap();
    assert_eq!(pool.granted(), 64);
    assert_eq!(control.lock().unwrap().admissions.len(), 2);
    pool.close();
    let events = drive(&mut engine);
    assert!(events.iter().any(|event| matches!(event,
        Event::Finished { request, reason: FinishReason::Failed(diagnostic), .. }
        if *request == waiter && diagnostic.to_string().contains("pool is closed")
    )));
    assert!(events.iter().any(|event| matches!(event,
        Event::Finished { request, reason: FinishReason::Length, .. } if *request == live
    )));
    assert_eq!(control.lock().unwrap().admissions.len(), 3);
    assert_eq!(pool.granted(), 0);
    engine.shutdown().unwrap();
}

#[test]
fn failed_hybrid_reservation_does_not_publish_its_own_readiness() {
    use engine_core::{ConvolutionStateShape, RecurrentMatrixShape, RecurrentStateSpec};
    let control = Arc::new(Mutex::new(Control::default()));
    let mut requirements = fixture_requirements();
    // 64 recurrent bytes plus two 32-byte KV pages per request. A 192-byte pool
    // leaves 64 bytes after the manual allocation: not enough for a peer bundle.
    requirements.push(StateRequirement::Recurrent(
        RecurrentStateSpec::new(
            1,
            RecurrentMatrixShape::new(1, 3, 4).unwrap(),
            ConvolutionStateShape::new(2, 2).unwrap(),
            DataType::F32,
            DataType::F32,
        )
        .unwrap(),
    ));
    let pool = ribn_foundation::BytePool::new(192).shared();
    let occupied = pool.reserve(128).unwrap();
    let model = model_with_requirements(control, Arc::clone(&pool), requirements);
    let mut engine = engine_with_model(model);
    engine.enqueue(request(vec![1, 2, 3])).unwrap();
    let wait = pool.capacity_wait();
    engine.step().unwrap();
    assert_eq!(engine.status().active_sequences, 0);
    assert!(
        !wait.changed(),
        "failed bundle must not manufacture a release"
    );
    assert_eq!(pool.granted(), 128);
    drop(occupied);
    assert!(wait.changed());
    let events = drive(&mut engine);
    assert!(events.iter().any(|event| matches!(
        event,
        Event::Finished {
            reason: FinishReason::Length,
            ..
        }
    )));
    assert_eq!(pool.granted(), 0);
    engine.shutdown().unwrap();
}

#[test]
fn continuation_demand_above_the_authority_is_rejected_without_waiting() {
    let control = Arc::new(Mutex::new(Control::default()));
    // Less than one two-page sequence can ever fit, so no release admits it.
    let mut engine = engine_with_capacity(control.clone(), 63);
    engine.enqueue(request(vec![1, 2, 3])).unwrap();
    engine.step().unwrap();
    let events = drive(&mut engine);
    assert!(events.iter().any(|event| matches!(
        event,
        Event::Finished {
            reason: FinishReason::InvalidRequest(diagnostic),
            ..
        } if diagnostic.to_string().contains("continuation bytes")
    )));
    assert!(control.lock().unwrap().kv_capacities.is_empty());
}

#[test]
fn qwen_client_input_and_unsupported_sampling_are_invalid_requests() {
    let control = Arc::new(Mutex::new(Control::default()));
    let mut engine = engine(control.clone());
    engine.enqueue(request(vec![1, 2, 3])).unwrap();
    engine.step().unwrap();
    let sequence = control.lock().unwrap().admissions[0];

    let mut model = model_with_capacity(control, 64);
    let mut bad_stop = request(vec![1, 2, 3]);
    bad_stop.options.stop_tokens = vec![100];
    let mut bad_top_p = request(vec![1, 2, 3]);
    bad_top_p.options.sampling.top_p = 0.9;
    let mut bad_top_k = request(vec![1, 2, 3]);
    bad_top_k.options.sampling.top_k = 1;
    let mut bad_temp = request(vec![1, 2, 3]);
    bad_temp.options.sampling.temperature = 0.5;
    let mut bad_sampling = request(vec![1, 2, 3]);
    bad_sampling.options.sampling.top_p = f32::NAN;
    let mut no_output = request(vec![1]);
    no_output.options.max_output_tokens = 0;
    for invalid in [
        request(vec![]),
        request(vec![1; 64]),
        request(vec![100]),
        no_output,
        bad_stop,
        bad_top_p,
        bad_top_k,
        bad_temp,
        bad_sampling,
    ] {
        assert!(
            matches!(
                model.0.admit(sequence, &invalid).unwrap(),
                Admission::InvalidRequest(_)
            ),
            "invalid input was not classified as a client error: {invalid:?}"
        );
    }
}
