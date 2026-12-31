//! Benchmark-only, bounded host timings. Never retain prompt or sampled IDs.
use super::{Instant, RequestId, ServingEngine, Worker};
use serde::Serialize;

// Sustained QA records over 32k sequence steps including warmup.
const LIMIT: usize = 65_536;
const CALL_LIMIT: usize = 16_384;

/// One sequence in a synchronous runner invocation. All timings are host
/// wall time; runner time includes enqueue, synchronization and sampling.
#[derive(Debug, Serialize)]
pub struct StepTiming {
    step: u64,
    request: u64,
    position_offset: u32,
    rows: usize,
    emit: bool,
    /// Submission to runner entry, including preparation and any earlier steps.
    age_us: u128,
    /// Submission through preparation, before taking the publication lock.
    prepare_us: u128,
    /// Previous token dispatch to runner entry, absent before first emission.
    since_token_us: Option<u128>,
    /// Shared across all sequences in this invocation; do not sum across them.
    runner_us: u128,
}

/// One successful invocation. Phase counts use dispatch history, not row shape.
#[derive(Debug, Serialize)]
struct CallTiming {
    step: u64,
    runner_us: u128,
    /// Previous successful runner return to entry, including idle time.
    gap_us: Option<u128>,
    rows: usize,
    first_token_pending: usize,
    already_emitting: usize,
    /// One output row per `emit_token` sequence, including first emissions.
    emitting_rows: usize,
}

/// Independently bounded histories: 65,536 sequence entries and 16,384 calls.
/// Check each truncation flag before treating its history as complete.
#[derive(Debug, Default, Serialize)]
pub struct StepTrace {
    truncated: bool,
    entries: Vec<StepTiming>,
    calls_truncated: bool,
    calls: Vec<CallTiming>,
    #[serde(skip)]
    previous_end: Option<Instant>,
}

impl StepTrace {
    pub(super) fn new() -> Self {
        Self {
            entries: Vec::with_capacity(LIMIT),
            calls: Vec::with_capacity(CALL_LIMIT),
            ..Self::default()
        }
    }

    fn record(
        &mut self,
        plan: &ribn_core::StepPlan,
        start: Instant,
        end: Instant,
        timing: impl Fn(u64) -> (Instant, Instant, Option<Instant>),
    ) {
        if self.truncated && self.calls_truncated {
            return;
        }
        let runner_us = end.duration_since(start).as_micros();
        let mut call = CallTiming {
            step: plan.step_id,
            runner_us,
            gap_us: self
                .previous_end
                .map(|last| start.duration_since(last).as_micros()),
            rows: 0,
            first_token_pending: 0,
            already_emitting: 0,
            emitting_rows: 0,
        };
        for seq in &plan.seqs {
            let (enqueued, prepared, last_token) = timing(seq.req_id);
            call.rows += seq.token_ids.len();
            call.first_token_pending += usize::from(last_token.is_none());
            call.already_emitting += usize::from(last_token.is_some());
            call.emitting_rows += usize::from(seq.emit_token);
            if self.entries.len() == LIMIT {
                self.truncated = true;
                continue;
            }
            self.entries.push(StepTiming {
                step: plan.step_id,
                request: seq.req_id,
                position_offset: seq.position_offset,
                rows: seq.token_ids.len(),
                emit: seq.emit_token,
                age_us: start.duration_since(enqueued).as_micros(),
                prepare_us: prepared.duration_since(enqueued).as_micros(),
                since_token_us: last_token.map(|last| start.duration_since(last).as_micros()),
                runner_us,
            });
        }
        if self.calls.len() == CALL_LIMIT {
            self.calls_truncated = true;
        } else {
            self.calls.push(call);
            self.previous_end = Some(end);
        }
    }
}

impl Worker<'_> {
    pub(super) fn record_step(&mut self, plan: &ribn_core::StepPlan, start: Instant, end: Instant) {
        self.trace.record(plan, start, end, |id| {
            let request = &self.active[&RequestId(id)];
            (request.enqueued, request.prepared, request.last_token)
        });
    }
}

impl ServingEngine {
    /// The bounded benchmark trace is available only after successful drain.
    #[must_use]
    pub fn step_trace(&self) -> Option<&StepTrace> {
        self.trace.get()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ribn_core::{SeqStep, StepPlan};
    use std::time::Duration;

    fn seq(req_id: u64, rows: usize, emit_token: bool) -> SeqStep {
        SeqStep {
            req_id,
            token_ids: vec![0; rows],
            emit_token,
            checkpoint: None,
            position_offset: 0,
            kv_page_tables: std::sync::Arc::default(),
            index_pages: vec![],
            recurrent_pages: vec![],
            adapter_id: None,
            grammar_mask: None,
            sampling: ribn_core::SamplingParams::default(),
        }
    }

    #[test]
    fn calls_cover_mixed_batches_after_sequence_limit() {
        let mut trace = StepTrace::new();
        let enqueued = Instant::now();
        let prepared = enqueued + Duration::from_micros(3);
        let start = enqueued + Duration::from_micros(5);
        let end = start + Duration::from_micros(7);
        let mut plan = StepPlan {
            step_id: 0,
            seqs: (1..=8).map(|id| seq(id, 1, true)).collect(),
        };
        plan.seqs[1].position_offset = 144;
        let calls = LIMIT / plan.seqs.len();
        for _ in 0..calls {
            trace.record(&plan, start, end, |_| (enqueued, prepared, None));
        }
        assert!(!trace.truncated);
        assert_eq!(trace.calls[0].gap_us, None);
        assert_eq!(trace.entries[0].runner_us, 7);
        assert_eq!(trace.entries[0].age_us, 5);
        assert_eq!(trace.entries[0].prepare_us, 3);

        plan.step_id = 9000;
        plan.seqs = vec![seq(1, 1, true), seq(2, 8, false), seq(3, 4, true)];
        let next = end + Duration::from_micros(23);
        trace.record(&plan, next, next + Duration::from_micros(11), |id| {
            (start, start, (id == 1).then_some(end))
        });
        assert!(trace.truncated);
        assert_eq!(trace.entries.len(), LIMIT);
        assert_eq!(trace.calls.len(), calls + 1);
        assert_eq!(trace.entries[1].position_offset, 144);
        assert_eq!(
            serde_json::to_value(&trace.calls[calls]).unwrap(),
            serde_json::json!({
                "step": 9000, "runner_us": 11, "gap_us": 23, "rows": 13,
                "first_token_pending": 2, "already_emitting": 1, "emitting_rows": 2
            })
        );
    }

    #[test]
    fn call_truncation_starts_at_first_omitted_invocation() {
        let mut trace = StepTrace::new();
        let now = Instant::now();
        let plan = StepPlan {
            step_id: 1,
            seqs: vec![seq(1, 1, true)],
        };
        for _ in 0..CALL_LIMIT {
            trace.record(&plan, now, now, |_| (now, now, None));
        }
        assert!(!trace.truncated);
        assert!(!trace.calls_truncated);
        trace.record(&plan, now, now, |_| (now, now, None));
        assert!(trace.calls_truncated);
        assert_eq!(trace.entries.len(), CALL_LIMIT + 1);
        assert_eq!(trace.calls.len(), CALL_LIMIT);
    }
}
