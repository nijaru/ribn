//! CUDA `ModelRunner` implementation.
//!
//! Milestone 1 establishes the runner contract without faking GPU execution:
//! - decode-only CUDA Graph batch-size bucket selection (`[1, 2, 4, 8, 16, 32, 64]`),
//! - double-buffered 1-step-ahead step metadata slots at static device addresses,
//! - automatic sync-barrier enforcement for `plan.sync_barrier`, forced `--sync-step`, and
//!   recurrent slots lacking ping-pong rollback buffers,
//! - fail-fast construction with an explicit [`RibnError::Execution`] when no CUDA device is
//!   available (zero-SDK hosts, missing `cuda` feature, or pre-Milestone-2 runtime binding).

use ribn_core::{
    FenceId, ModelRunner, ParallelConfig, RankStepPlan, Result, RibnError, StateLayout, StepOutput,
};

/// Decode-only CUDA Graph batch-size buckets. A decode step with `B` tokens runs the smallest
/// bucket `>= B`; batches above the largest bucket or empty batches never enter a graph.
pub const DECODE_GRAPH_BATCH_BUCKETS: [usize; 7] = [1, 2, 4, 8, 16, 32, 64];

/// Default device scratch capacity for activations and double-buffered step metadata.
pub const DEFAULT_CUDA_SCRATCH_BYTES: usize = 64 * 1024 * 1024;

/// Static byte size of one step-metadata buffer (double-buffered at static VRAM addresses).
pub const STEP_METADATA_SLOT_BYTES: usize = 8 * 1024;

/// Runtime configuration for [`CudaModelRunner`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CudaRunnerConfig {
    /// Enable decode-only CUDA Graphs bucketed by batch size (Milestone 2 verifies zero-alloc
    /// capture; selection logic is live from Milestone 1).
    pub decode_graphs_enabled: bool,
    /// Use double-buffered 1-step-ahead step metadata (Invariant 7 overlap prerequisite).
    pub double_buffered_metadata: bool,
    /// Force a synchronous barrier on every step (`--sync-step` parity/verification mode).
    pub sync_barrier_forced: bool,
    /// Device scratch capacity in bytes (must be `> 0`).
    pub scratch_bytes: usize,
}

impl Default for CudaRunnerConfig {
    fn default() -> Self {
        Self {
            decode_graphs_enabled: true,
            double_buffered_metadata: true,
            sync_barrier_forced: false,
            scratch_bytes: DEFAULT_CUDA_SCRATCH_BYTES,
        }
    }
}

impl CudaRunnerConfig {
    /// Validate the configuration before device initialization.
    ///
    /// # Errors
    /// Returns `InvalidConfig` when `scratch_bytes` is zero.
    pub fn validate(&self) -> Result<()> {
        if self.scratch_bytes == 0 {
            return Err(RibnError::InvalidConfig(
                "CudaRunnerConfig scratch_bytes must be > 0".into(),
            ));
        }
        Ok(())
    }

    /// Select the decode CUDA Graph bucket for a `B`-token decode step.
    ///
    /// Returns `None` when graphs are disabled or the batch does not fit any bucket
    /// (`B == 0` or `B > 64`), meaning the step must run eagerly.
    #[must_use]
    pub fn select_graph_bucket(&self, batch_tokens: usize) -> Option<usize> {
        if !self.decode_graphs_enabled || batch_tokens == 0 {
            return None;
        }
        DECODE_GRAPH_BATCH_BUCKETS
            .iter()
            .copied()
            .find(|&bucket| bucket >= batch_tokens)
    }

    /// Resolve whether a step must run behind a synchronous barrier.
    ///
    /// The barrier is automatic when any of these hold: the config forces it (`--sync-step`),
    /// the plan requests it (`llguidance`-constrained or non-ping-pong recurrent steps), or the
    /// state layout contains recurrent slots without rollback buffers.
    #[must_use]
    pub fn resolve_sync_barrier(&self, plan: &RankStepPlan, layout: &StateLayout) -> bool {
        self.sync_barrier_forced || plan.sync_barrier || layout.requires_recurrent_sync_barrier()
    }
}

/// Double-buffered 1-step-ahead step metadata descriptor.
///
/// Both slots live at static VRAM addresses (`region_base + slot * slot_bytes`); step `N`
/// writes slot `N % 2` while step `N - 1` may still read its slot, which is the overlap
/// prerequisite for Milestone 2 async execution (Invariant 5/7).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StepMetadataDescriptor {
    slot_bytes: usize,
    region_base: u64,
    next_slot: usize,
}

impl StepMetadataDescriptor {
    /// Create a descriptor over two static slots of `slot_bytes` each.
    ///
    /// # Errors
    /// Returns `InvalidConfig` when `slot_bytes` is zero.
    pub fn new(slot_bytes: usize, region_base: u64) -> Result<Self> {
        if slot_bytes == 0 {
            return Err(RibnError::InvalidConfig(
                "StepMetadataDescriptor slot_bytes must be > 0".into(),
            ));
        }
        Ok(Self {
            slot_bytes,
            region_base,
            next_slot: 0,
        })
    }

    /// Slot index the next step writes into.
    #[must_use]
    pub const fn active_slot(&self) -> usize {
        self.next_slot
    }

    /// Static device address of the active slot.
    #[must_use]
    pub const fn active_device_offset(&self) -> u64 {
        self.region_base + (self.next_slot as u64) * (self.slot_bytes as u64)
    }

    /// Toggle the ping-pong buffers and return the new active slot index.
    pub fn advance(&mut self) -> usize {
        self.next_slot = (self.next_slot + 1) % 2;
        self.next_slot
    }
}

/// Whether this host can execute CUDA work at all.
///
/// Requires the `cuda` feature, a Linux `x86_64` target, and a live driver probe
/// against an `sm_80`+ device with CUDA 13.3+ (see [`cuda_driver_probe_ok`]). Device execution
/// is feature-gated and never faked on SDK-less hosts.
#[must_use]
pub fn cuda_device_available() -> bool {
    if !cfg!(all(
        feature = "cuda",
        target_os = "linux",
        target_arch = "x86_64"
    )) {
        return false;
    }
    cuda_driver_probe_ok()
}

/// Driver/device probe backing [`cuda_device_available`].
///
/// Under `all(feature = "cuda", target_os = "linux")` this initializes a `cudarc` context on
/// device 0 and requires compute capability `>= (8, 0)` (`sm_80` floor); the result is cached
/// in a `OnceLock`. On every other configuration it returns `false`: the `cuda` feature alone
/// is not sufficient to claim a working device.
#[must_use]
pub fn cuda_driver_probe_ok() -> bool {
    #[cfg(all(feature = "cuda", target_os = "linux"))]
    {
        use std::sync::OnceLock;
        static PROBE: OnceLock<bool> = OnceLock::new();
        *PROBE.get_or_init(|| {
            // `CudaContext::new` panics (inside cudarc's dynamic loader) when libcuda is
            // absent, so guard with `is_culib_present()` first: a GPU-less Linux host must
            // probe as `false`, not crash.
            // SAFETY: `is_culib_present` only probes the loader for libcuda; it takes no
            // pointers and has no other preconditions.
            if !unsafe { cudarc::driver::sys::is_culib_present() } {
                return false;
            }
            let Ok(ctx) = cudarc::driver::CudaContext::new(0) else {
                return false;
            };
            matches!(ctx.compute_capability(), Ok(cap) if cap >= (8, 0))
        })
    }
    #[cfg(not(all(feature = "cuda", target_os = "linux")))]
    {
        false
    }
}

/// CUDA whole-step `ModelRunner` (Tier 1 production: Linux, `sm_80`+, CUDA 13.3+).
///
/// Construction fails fast with [`RibnError::Execution`] on any host without a usable CUDA
/// device, so a runner instance always implies executable hardware.
#[derive(Debug)]
pub struct CudaModelRunner {
    config: CudaRunnerConfig,
    layout: StateLayout,
    metadata: StepMetadataDescriptor,
}

impl CudaModelRunner {
    /// Validate the config, require a CUDA device, and initialize the runner.
    ///
    /// # Errors
    /// - `InvalidConfig` for malformed configuration or state layout.
    /// - `Execution` when no CUDA device/feature is available (explicit, never a silent
    ///   fallback to CPU or a fake GPU execution path).
    pub fn new(config: CudaRunnerConfig, layout: StateLayout) -> Result<Self> {
        config.validate()?;
        if !cuda_device_available() {
            return Err(RibnError::Execution(format!(
                "CudaModelRunner: no CUDA device available; ribn-cuda requires Linux sm_80+ with CUDA 13.3+ and the `cuda` feature (host OS: {}, cuda feature: {})",
                std::env::consts::OS,
                cfg!(feature = "cuda")
            )));
        }
        let metadata = StepMetadataDescriptor::new(STEP_METADATA_SLOT_BYTES, 0)?;
        Ok(Self {
            config,
            layout,
            metadata,
        })
    }

    /// Borrow the runner configuration.
    #[must_use]
    pub const fn config(&self) -> &CudaRunnerConfig {
        &self.config
    }

    /// Borrow the double-buffered step metadata descriptor.
    #[must_use]
    pub const fn metadata(&self) -> &StepMetadataDescriptor {
        &self.metadata
    }
}

impl ModelRunner for CudaModelRunner {
    fn state_layout(&self) -> &StateLayout {
        &self.layout
    }

    fn parallel_config(&self) -> ParallelConfig {
        ParallelConfig::single_device()
    }

    fn execute_step(&mut self, plans: &[RankStepPlan]) -> Result<StepOutput> {
        // Unreachable on a successfully constructed runner without the Milestone 2 execution
        // binding; kept explicit so no code path can fake device execution.
        let _ = plans;
        Err(RibnError::Execution(
            "CudaModelRunner::execute_step: device execution binding lands in Milestone 2 (cutile cubin launch + CUDA Graph capture)".into(),
        ))
    }

    fn wait_fence(&self, fence_id: FenceId) -> Result<()> {
        let _ = fence_id;
        Err(RibnError::Execution(
            "CudaModelRunner::wait_fence: no in-flight device work; fence retirement lands with the Milestone 2 execution binding".into(),
        ))
    }
}
