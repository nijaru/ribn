use std::sync::{Arc, OnceLock};
use std::time::Instant;

/// Read-only, fixed-size observation of one runtime request. Retaining it does
/// not retain request capacity, output credit, or the executor.
pub struct RequestTiming(pub(crate) Arc<TimingMarks>);

/// First transitions only, measured on the execution owner's monotonic clock.
pub struct FirstOutputTiming {
    pub enqueued: Instant,
    pub admitted: Instant,
    /// Entry to the first successful executor submit containing a prefill row.
    pub first_prefill_submit: Instant,
    /// First committed token, including a token suppressed by a stop rule.
    pub first_token: Instant,
}

impl RequestTiming {
    /// Absent until a first token commits; cancellation before it is not a sample.
    #[must_use]
    pub fn first_output(&self) -> Option<FirstOutputTiming> {
        let first_token = *self.0.first_token.get()?;
        Some(FirstOutputTiming {
            enqueued: *self.0.enqueued.get()?,
            admitted: *self.0.admitted.get()?,
            first_prefill_submit: *self.0.first_prefill_submit.get()?,
            first_token,
        })
    }
}

#[derive(Default)]
pub(crate) struct TimingMarks {
    pub(crate) enqueued: OnceLock<Instant>,
    pub(crate) admitted: OnceLock<Instant>,
    pub(crate) first_prefill_submit: OnceLock<Instant>,
    pub(crate) first_token: OnceLock<Instant>,
}

impl TimingMarks {
    pub(crate) fn mark(mark: &OnceLock<Instant>) {
        mark.get_or_init(Instant::now);
    }
}
