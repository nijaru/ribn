//! Read admission occupancy directly from the shared pool, including permits
//! still held by blocking preparation and unread responses after worker exit.
use ribn_core::RibnError;
use serde::Serialize;
use std::sync::{
    Arc,
    atomic::{AtomicU64, Ordering},
};
use tokio::sync::Semaphore;

/// One engine's admission pool and counters, sampled without worker commands.
#[derive(Debug)]
pub struct ServerMetrics {
    admission: Arc<Semaphore>,
    admission_limit: usize,
    pub(super) slots_exhausted: AtomicU64,
    pub(super) queue_full: AtomicU64,
    pub(super) unavailable: AtomicU64,
    pub(super) requests_total: AtomicU64,
    pub(super) completed_total: AtomicU64,
    pub(super) failed_total: AtomicU64,
    pub(super) cancelled_total: AtomicU64,
    pub active_requests: AtomicU64,
    pub waiting_requests: AtomicU64,
    pub arena_free_pages: AtomicU64,
    pub arena_total_pages: AtomicU64,
    pub arena_pending_free_pages: AtomicU64,
    pub prefix_cache_pages: AtomicU64,
    pub prefill_tokens_total: AtomicU64,
    pub decode_tokens_total: AtomicU64,
    pub reused_prompt_tokens_total: AtomicU64,
    pub ttft_ms_sum: AtomicU64,
    pub ttft_count: AtomicU64,
    pub itl_ms_sum: AtomicU64,
    pub itl_count: AtomicU64,
}

/// Point-in-time [`ServerMetrics`] snapshot.
#[derive(Clone, Copy, Debug, PartialEq, Serialize)]
pub struct MetricsSnapshot {
    pub admission_limit: usize,
    pub admission_in_use: usize,
    pub slots_exhausted: u64,
    pub queue_full: u64,
    pub unavailable: u64,
    pub requests_total: u64,
    pub completed_total: u64,
    pub failed_total: u64,
    pub cancelled_total: u64,
    pub active_requests: u64,
    pub waiting_requests: u64,
    pub arena_free_pages: u64,
    pub arena_total_pages: u64,
    pub arena_pending_free_pages: u64,
    pub prefix_cache_pages: u64,
    pub prefill_tokens_total: u64,
    pub decode_tokens_total: u64,
    pub reused_prompt_tokens_total: u64,
    pub avg_ttft_ms: Option<f64>,
    pub avg_itl_ms: Option<f64>,
}

impl ServerMetrics {
    pub(super) fn new(admission: &Arc<Semaphore>, limit: usize) -> Self {
        Self {
            admission: Arc::clone(admission),
            admission_limit: limit,
            slots_exhausted: AtomicU64::new(0),
            queue_full: AtomicU64::new(0),
            unavailable: AtomicU64::new(0),
            requests_total: AtomicU64::new(0),
            completed_total: AtomicU64::new(0),
            failed_total: AtomicU64::new(0),
            cancelled_total: AtomicU64::new(0),
            active_requests: AtomicU64::new(0),
            waiting_requests: AtomicU64::new(0),
            arena_free_pages: AtomicU64::new(0),
            arena_total_pages: AtomicU64::new(0),
            arena_pending_free_pages: AtomicU64::new(0),
            prefix_cache_pages: AtomicU64::new(0),
            prefill_tokens_total: AtomicU64::new(0),
            decode_tokens_total: AtomicU64::new(0),
            reused_prompt_tokens_total: AtomicU64::new(0),
            ttft_ms_sum: AtomicU64::new(0),
            ttft_count: AtomicU64::new(0),
            itl_ms_sum: AtomicU64::new(0),
            itl_count: AtomicU64::new(0),
        }
    }

    pub(super) fn reject(counter: &AtomicU64, message: &str) -> RibnError {
        counter.fetch_add(1, Ordering::Relaxed);
        RibnError::CapacityExceeded(message.into())
    }

    pub(super) fn publish_inputs(&self, inputs: ribn_core::SettledInputs) {
        self.prefill_tokens_total
            .store(inputs.prefill, Ordering::Relaxed);
        self.decode_tokens_total
            .store(inputs.decode, Ordering::Relaxed);
        self.reused_prompt_tokens_total
            .store(inputs.reused, Ordering::Relaxed);
    }

    /// Take a point-in-time snapshot of all counters.
    #[must_use]
    pub fn snapshot(&self) -> MetricsSnapshot {
        let ttft_count = self.ttft_count.load(Ordering::Relaxed);
        let itl_count = self.itl_count.load(Ordering::Relaxed);
        MetricsSnapshot {
            admission_limit: self.admission_limit,
            admission_in_use: self.admission_limit - self.admission.available_permits(),
            slots_exhausted: self.slots_exhausted.load(Ordering::Relaxed),
            queue_full: self.queue_full.load(Ordering::Relaxed),
            unavailable: self.unavailable.load(Ordering::Relaxed),
            requests_total: self.requests_total.load(Ordering::Relaxed),
            completed_total: self.completed_total.load(Ordering::Relaxed),
            failed_total: self.failed_total.load(Ordering::Relaxed),
            cancelled_total: self.cancelled_total.load(Ordering::Relaxed),
            active_requests: self.active_requests.load(Ordering::Relaxed),
            waiting_requests: self.waiting_requests.load(Ordering::Relaxed),
            arena_free_pages: self.arena_free_pages.load(Ordering::Relaxed),
            arena_total_pages: self.arena_total_pages.load(Ordering::Relaxed),
            arena_pending_free_pages: self.arena_pending_free_pages.load(Ordering::Relaxed),
            prefix_cache_pages: self.prefix_cache_pages.load(Ordering::Relaxed),
            prefill_tokens_total: self.prefill_tokens_total.load(Ordering::Relaxed),
            decode_tokens_total: self.decode_tokens_total.load(Ordering::Relaxed),
            reused_prompt_tokens_total: self.reused_prompt_tokens_total.load(Ordering::Relaxed),
            avg_ttft_ms: (ttft_count > 0)
                .then(|| self.ttft_ms_sum.load(Ordering::Relaxed) as f64 / ttft_count as f64),
            avg_itl_ms: (itl_count > 0)
                .then(|| self.itl_ms_sum.load(Ordering::Relaxed) as f64 / itl_count as f64),
        }
    }

    /// Render a Prometheus text exposition (version 0.0.4).
    #[must_use]
    pub fn render_prometheus(&self) -> String {
        let snap = self.snapshot();
        let mut out = String::new();
        let mut metric = |name: &str, help: &str, kind: &str, value: f64| {
            use std::fmt::Write;
            let _ = writeln!(out, "# HELP ribn_{name} {help}");
            let _ = writeln!(out, "# TYPE ribn_{name} {kind}");
            let _ = writeln!(out, "ribn_{name} {value}");
        };
        snap.render_admission(&mut metric);
        metric(
            "requests_total",
            "Requests published to the execution worker.",
            "counter",
            snap.requests_total as f64,
        );
        metric(
            "completed_total",
            "Published requests completed by the execution worker.",
            "counter",
            snap.completed_total as f64,
        );
        metric(
            "failed_total",
            "Published requests failed or lost with the execution worker.",
            "counter",
            snap.failed_total as f64,
        );
        metric(
            "cancelled_total",
            "Published requests cancelled by the execution worker.",
            "counter",
            snap.cancelled_total as f64,
        );
        metric(
            "active_requests",
            "Requests currently executing.",
            "gauge",
            snap.active_requests as f64,
        );
        metric(
            "waiting_requests",
            "Requests waiting in the scheduler queue.",
            "gauge",
            snap.waiting_requests as f64,
        );
        metric(
            "arena_free_pages",
            "Free physical pages in the KV arena.",
            "gauge",
            snap.arena_free_pages as f64,
        );
        metric(
            "arena_total_pages",
            "Total physical pages in the KV arena.",
            "gauge",
            snap.arena_total_pages as f64,
        );
        metric(
            "arena_pending_free_pages",
            "Pages awaiting fence retirement.",
            "gauge",
            snap.arena_pending_free_pages as f64,
        );
        metric(
            "prefix_cache_pages",
            "Pages held by the prefix (radix) cache.",
            "gauge",
            snap.prefix_cache_pages as f64,
        );
        metric(
            "prefill_tokens_total",
            "Prompt input tokens in settled runner calls.",
            "counter",
            snap.prefill_tokens_total as f64,
        );
        metric(
            "decode_tokens_total",
            "Continuation input tokens in settled runner calls.",
            "counter",
            snap.decode_tokens_total as f64,
        );
        metric(
            "reused_prompt_tokens_total",
            "Prompt tokens skipped by prefix reuse at first settlement.",
            "counter",
            snap.reused_prompt_tokens_total as f64,
        );
        metric(
            "ttft_ms",
            "Average time to first token.",
            "gauge",
            snap.avg_ttft_ms.unwrap_or(0.0),
        );
        metric(
            "itl_ms",
            "Average inter-token latency.",
            "gauge",
            snap.avg_itl_ms.unwrap_or(0.0),
        );
        out
    }
}

impl MetricsSnapshot {
    fn render_admission(&self, mut metric: impl FnMut(&str, &str, &str, f64)) {
        metric(
            "admission_limit",
            "Configured request permits.",
            "gauge",
            self.admission_limit as f64,
        );
        metric(
            "admission_in_use",
            "Permits held across preparation, execution and retained responses.",
            "gauge",
            self.admission_in_use as f64,
        );
        metric(
            "admission_slots_exhausted_total",
            "Requests rejected because all permits were held.",
            "counter",
            self.slots_exhausted as f64,
        );
        metric(
            "admission_queue_full_total",
            "Prepared requests rejected by the full worker queue.",
            "counter",
            self.queue_full as f64,
        );
        metric(
            "admission_unavailable_total",
            "Requests rejected during drain or after worker closure.",
            "counter",
            self.unavailable as f64,
        );
    }
}
