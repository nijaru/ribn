//! Read admission occupancy directly from the shared pool, including permits
//! still held by blocking preparation and unread responses after worker exit.
use ribn_core::RibnError;
use serde::Serialize;
use std::sync::{
    Arc, Mutex, OnceLock,
    atomic::{AtomicU64, Ordering},
};
use std::time::Instant;
use tokio::sync::Semaphore;

const BOUNDS_US: [u64; 20] = [
    50, 100, 200, 500, 1_000, 2_000, 5_000, 10_000, 20_000, 50_000, 100_000, 150_000, 200_000,
    300_000, 500_000, 1_000_000, 2_000_000, 5_000_000, 10_000_000, 30_000_000,
];

/// Cumulative counts through each inclusive upper bound. Count includes overflow.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize)]
pub struct LatencyHistogram {
    pub cumulative: [u64; BOUNDS_US.len()],
    pub count: u64,
    pub sum_us: u64,
}

impl LatencyHistogram {
    pub const UPPER_US: [u64; BOUNDS_US.len()] = BOUNDS_US;

    fn observe(&mut self, micros: u128) {
        let us = u64::try_from(micros).unwrap_or(u64::MAX);
        self.count = self.count.saturating_add(1);
        self.sum_us = self.sum_us.saturating_add(us);
        let first = BOUNDS_US.partition_point(|&limit| limit < us);
        for bucket in &mut self.cumulative[first..] {
            *bucket = bucket.saturating_add(1);
        }
    }

    fn render(&self, out: &mut String, name: &str, help: &str) {
        use std::fmt::Write;
        let _ = writeln!(out, "# HELP ribn_{name} {help}");
        let _ = writeln!(out, "# TYPE ribn_{name} histogram");
        for (us, count) in BOUNDS_US.into_iter().zip(self.cumulative) {
            let bound = us as f64 / 1e6;
            let _ = writeln!(out, "ribn_{name}_bucket{{le=\"{bound}\"}} {count}");
        }
        let _ = writeln!(out, "ribn_{name}_bucket{{le=\"+Inf\"}} {}", self.count);
        let _ = writeln!(out, "ribn_{name}_sum {}", self.sum_us as f64 / 1e6);
        let _ = writeln!(out, "ribn_{name}_count {}", self.count);
    }
}

#[derive(Clone, Copy, Debug, Default)]
struct EntryTiming {
    preparation: LatencyHistogram,
    wait: LatencyHistogram,
}

#[derive(Clone, Copy, Debug)]
struct Capacity {
    pages: u64,
    page_bytes: u64,
    checkpoint_bytes: u64,
}

/// One engine's admission pool and counters, sampled without worker commands.
#[derive(Debug)]
pub struct ServerMetrics {
    admission: Arc<Semaphore>,
    entry: Mutex<EntryTiming>,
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
    capacity: OnceLock<Capacity>,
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
    pub arena_page_bytes: u64,
    pub checkpoint_capacity_bytes: u64,
    pub arena_pending_free_pages: u64,
    pub prefix_cache_pages: u64,
    pub prefill_tokens_total: u64,
    pub decode_tokens_total: u64,
    pub reused_prompt_tokens_total: u64,
    pub preparation: LatencyHistogram,
    pub first_runner_wait: LatencyHistogram,
    pub avg_ttft_ms: Option<f64>,
    pub avg_itl_ms: Option<f64>,
}

impl ServerMetrics {
    pub(super) fn new(admission: &Arc<Semaphore>, limit: usize) -> Self {
        Self {
            admission: Arc::clone(admission),
            entry: Mutex::default(),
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
            capacity: OnceLock::new(),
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

    pub(super) fn bind_capacity(
        &self,
        arena: &ribn_core::PageArena,
        checkpoint: Option<ribn_core::runner::CheckpointView<'_>>,
    ) {
        self.capacity
            .set(Capacity {
                pages: u64::from(arena.total_pages),
                page_bytes: arena.page_size_bytes as u64,
                checkpoint_bytes: checkpoint.map_or(0, |view| view.device_bytes as u64),
            })
            .expect("one binding per worker");
    }

    pub(super) fn observe_entry(&self, submitted: Instant, prepared: Instant, start: Instant) {
        // Use the same independently truncated marks as the optional step trace.
        let prepare_us = prepared.duration_since(submitted).as_micros();
        let wait_us = start
            .duration_since(submitted)
            .as_micros()
            .saturating_sub(prepare_us);
        let mut entry = self
            .entry
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        entry.preparation.observe(prepare_us);
        entry.wait.observe(wait_us);
    }

    /// Take a point-in-time snapshot of all counters.
    #[must_use]
    pub fn snapshot(&self) -> MetricsSnapshot {
        // Never hold the timing lock across rendering or a runner call.
        let entry = *self
            .entry
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let capacity = self
            .capacity
            .get()
            .expect("capacity bound before readiness");
        let ttft_count = self.ttft_count.load(Ordering::Relaxed);
        let itl_count = self.itl_count.load(Ordering::Relaxed);
        MetricsSnapshot {
            preparation: entry.preparation,
            first_runner_wait: entry.wait,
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
            arena_total_pages: capacity.pages,
            arena_page_bytes: capacity.page_bytes,
            checkpoint_capacity_bytes: capacity.checkpoint_bytes,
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
        snap.render_scalars(&mut metric);
        snap.preparation.render(
            &mut out,
            "preparation_seconds",
            "Submission through preparation for requests entering the runner.",
        );
        snap.first_runner_wait.render(
            &mut out,
            "first_runner_wait_seconds",
            "Preparation end to first runner entry, including publication and planning.",
        );
        out
    }
}

impl MetricsSnapshot {
    fn render_scalars(&self, mut metric: impl FnMut(&str, &str, &str, f64)) {
        self.render_admission(&mut metric);
        metric(
            "requests_total",
            "Requests published to the execution worker.",
            "counter",
            self.requests_total as f64,
        );
        metric(
            "completed_total",
            "Published requests completed by the execution worker.",
            "counter",
            self.completed_total as f64,
        );
        metric(
            "failed_total",
            "Published requests failed or lost with the execution worker.",
            "counter",
            self.failed_total as f64,
        );
        metric(
            "cancelled_total",
            "Published requests cancelled by the execution worker.",
            "counter",
            self.cancelled_total as f64,
        );
        metric(
            "active_requests",
            "Requests currently executing.",
            "gauge",
            self.active_requests as f64,
        );
        metric(
            "waiting_requests",
            "Requests waiting in the scheduler queue.",
            "gauge",
            self.waiting_requests as f64,
        );
        self.render_capacity(&mut metric);
        metric(
            "prefill_tokens_total",
            "Prompt input tokens in settled runner calls.",
            "counter",
            self.prefill_tokens_total as f64,
        );
        metric(
            "decode_tokens_total",
            "Continuation input tokens in settled runner calls.",
            "counter",
            self.decode_tokens_total as f64,
        );
        metric(
            "reused_prompt_tokens_total",
            "Prompt tokens skipped by prefix reuse at first settlement.",
            "counter",
            self.reused_prompt_tokens_total as f64,
        );
        metric(
            "ttft_ms",
            "Average time to first token.",
            "gauge",
            self.avg_ttft_ms.unwrap_or(0.0),
        );
        metric(
            "itl_ms",
            "Average inter-token latency.",
            "gauge",
            self.avg_itl_ms.unwrap_or(0.0),
        );
    }

    fn render_capacity(&self, mut metric: impl FnMut(&str, &str, &str, f64)) {
        metric(
            "arena_free_pages",
            "Free physical pages in the KV arena.",
            "gauge",
            self.arena_free_pages as f64,
        );
        metric(
            "arena_total_pages",
            "Total physical pages in the KV arena.",
            "gauge",
            self.arena_total_pages as f64,
        );
        metric(
            "arena_pending_free_pages",
            "Pages awaiting fence retirement.",
            "gauge",
            self.arena_pending_free_pages as f64,
        );
        metric(
            "prefix_cache_pages",
            "Pages held by the prefix (radix) cache.",
            "gauge",
            self.prefix_cache_pages as f64,
        );
        metric(
            "arena_page_bytes",
            "Bytes per physical arena page.",
            "gauge",
            self.arena_page_bytes as f64,
        );
        metric(
            "checkpoint_capacity_bytes",
            "Configured device prefix checkpoint payload outside the arena.",
            "gauge",
            self.checkpoint_capacity_bytes as f64,
        );
    }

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

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Duration;

    #[test]
    fn empty_checkpoint_is_charged_separately_from_the_arena() {
        use ribn_core::{MemoryRegionId, PAGE_SIZE_128K, PageArena, runner::CheckpointView};

        let metrics = ServerMetrics::new(&Arc::new(Semaphore::new(1)), 1);
        let arena = PageArena::new(MemoryRegionId(0), PAGE_SIZE_128K, 8).unwrap();
        metrics.bind_capacity(
            &arena,
            Some(CheckpointView {
                width: 16,
                device_bytes: 12345,
                ready: None,
            }),
        );
        let snap = metrics.snapshot();
        assert_eq!(snap.arena_total_pages, 8);
        assert_eq!(snap.arena_page_bytes, 131_072);
        assert_eq!(snap.prefix_cache_pages, 0);
        assert_eq!(snap.checkpoint_capacity_bytes, 12345);
        assert!(
            metrics
                .render_prometheus()
                .contains("ribn_checkpoint_capacity_bytes 12345\n")
        );
    }

    #[test]
    fn entry_histograms_include_bounds_and_overflow() {
        let metrics = ServerMetrics::new(&Arc::new(Semaphore::new(1)), 1);
        let arena =
            ribn_core::PageArena::new(ribn_core::MemoryRegionId(0), ribn_core::PAGE_SIZE_64K, 8)
                .unwrap();
        metrics.bind_capacity(&arena, None);
        let start = Instant::now();
        for (prepare, wait) in [(0, 50), (50, 51), (51, 30_000_001)] {
            let prepared = start + Duration::from_micros(prepare);
            metrics.observe_entry(start, prepared, prepared + Duration::from_micros(wait));
        }
        let snap = metrics.snapshot();
        assert_eq!(snap.preparation.count, 3);
        assert_eq!(snap.preparation.sum_us, 101);
        assert_eq!(&snap.preparation.cumulative[..2], &[2, 3]);
        assert_eq!(snap.first_runner_wait.count, 3);
        assert_eq!(snap.first_runner_wait.cumulative[0], 1);
        assert_eq!(snap.first_runner_wait.cumulative.last(), Some(&2));
        let text = metrics.render_prometheus();
        for line in [
            "# TYPE ribn_first_runner_wait_seconds histogram",
            r#"ribn_first_runner_wait_seconds_bucket{le="0.00005"} 1"#,
            r#"ribn_first_runner_wait_seconds_bucket{le="+Inf"} 3"#,
            "ribn_first_runner_wait_seconds_count 3",
            "ribn_preparation_seconds_sum 0.000101",
        ] {
            assert!(text.lines().any(|sample| sample == line), "{line}");
        }
    }
}
