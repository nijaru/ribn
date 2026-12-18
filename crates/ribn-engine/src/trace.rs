//! Benchmark-only, bounded host timings. Never retain prompt or sampled IDs.
use super::{Instant, RequestId, ServingEngine, Worker};
use serde::Serialize;

const LIMIT: usize = 4096;

/// One sequence in a synchronous runner invocation. All timings are host
/// wall time; runner time includes enqueue, synchronization and sampling.
#[derive(Debug, Serialize)]
pub struct StepTiming {
    step: u64,
    request: u64,
    rows: usize,
    emit: bool,
    /// Submission to runner entry, including preparation and any earlier steps.
    age_us: u128,
    /// Previous token dispatch to runner entry, absent before first emission.
    since_token_us: Option<u128>,
    /// Shared across all sequences in this invocation; do not sum across them.
    runner_us: u128,
}

/// Up to 4,096 sequence timings per engine. A truncated trace is not a complete replay.
#[derive(Debug, Default, Serialize)]
pub struct StepTrace {
    truncated: bool,
    entries: Vec<StepTiming>,
}

impl StepTrace {
    pub(super) fn new() -> Self {
        Self {
            truncated: false,
            entries: Vec::with_capacity(LIMIT),
        }
    }
}

impl Worker<'_> {
    pub(super) fn record_step(&mut self, plan: &ribn_core::StepPlan, start: Instant, end: Instant) {
        for seq in &plan.seqs {
            if self.trace.entries.len() == LIMIT {
                self.trace.truncated = true;
                break;
            }
            let request = &self.active[&RequestId(seq.req_id)];
            self.trace.entries.push(StepTiming {
                step: plan.step_id,
                request: seq.req_id,
                rows: seq.token_ids.len(),
                emit: seq.emit_token,
                age_us: start.duration_since(request.enqueued).as_micros(),
                since_token_us: request
                    .last_token
                    .map(|last| start.duration_since(last).as_micros()),
                runner_us: end.duration_since(start).as_micros(),
            });
        }
    }
}

impl ServingEngine {
    /// The bounded benchmark trace is available only after successful drain.
    #[must_use]
    pub fn step_trace(&self) -> Option<&StepTrace> {
        self.trace.get()
    }
}
