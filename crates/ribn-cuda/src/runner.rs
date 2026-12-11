//! CUDA `ModelRunner` implementation (Linux, `sm_80`+, CUDA 13.3+).
//!
//! [`CudaGpuOps`](crate::ops::CudaGpuOps) never launches kernels inside
//! `ModelInstance::forward_step`: ops encode deferred launches, the runner syncs scratch once
//! per step, drains every pending launch (synchronizing the stream), and samples greedily
//! on the device (`sample_greedy`), reading back one token id per logit row.
//!
//! This module also establishes the runner contract types:
//! - decode-only CUDA Graph batch-size bucket selection (`[1, 2, 4, 8, 16, 32, 64]`),
//! - double-buffered 1-step-ahead step metadata slots at static device addresses,
//! - automatic sync-barrier enforcement for `plan.sync_barrier`, forced `--sync-step`, and
//!   recurrent slots lacking ping-pong rollback buffers.
//!
//! On hosts without a usable CUDA device (zero-SDK hosts or a missing `cuda` feature),
//! construction delegates to [`CudaGpuOps::new`](crate::ops::CudaGpuOps::new), which fails fast
//! with an explicit [`RibnError::Execution`] rather than faking GPU execution.

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use ribn_core::{
    BufferRef, DeviceSlice, DeviceTensor, FenceId, GpuOps, GrammarMaskRegistry, ModelRunner,
    ParallelConfig, RankStepPlan, ResidencyClass, Result, RibnError, StateLayout, StepOutput,
    StoredWeight, TensorMeta, TensorProvider, TokenLogprobs, WeightStore, WeightView,
    logprob_of_token, sample_from_logits, sampling_uniform, top_logprobs_for_row,
};
use ribn_models::{ModelArchitecture, ModelInstance, ModelPlan};

use crate::ops::CudaGpuOps;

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

/// Synchronous single-device [`ModelRunner`] over [`CudaGpuOps`].
///
/// Mirrors `CpuRefModelRunner` and `MetalModelRunner`: one [`ModelInstance`], one backend,
/// weights registered once at construction, and device-side greedy sampling
/// (`sample_greedy`) after the stream synchronizes. Construction fails fast with [`RibnError::Execution`] on any host without a
/// usable CUDA device (via [`CudaGpuOps::new`]), so a runner instance always implies
/// executable hardware.
pub struct CudaModelRunner {
    instance: Box<dyn ModelInstance>,
    backend: CudaGpuOps,
    layout: StateLayout,
    next_fence: u64,
    grammar_masks: Option<Arc<GrammarMaskRegistry>>,
}

impl CudaModelRunner {
    /// Build an instance, register its weights as device buffers, and bind resolved views.
    ///
    /// # Errors
    /// Propagates CUDA setup failures, architecture build failures, and missing weights.
    pub fn new(
        arch: &Arc<dyn ModelArchitecture>,
        plan: &ModelPlan,
        mut store: WeightStore,
        scratch_bytes: usize,
        kv_pages: u32,
        fp8_quantize: bool,
    ) -> Result<Self> {
        let layout = plan.state_layout.clone();
        let mut backend = CudaGpuOps::new(layout.clone(), scratch_bytes, kv_pages)?;
        backend.set_fp8_quantize(fp8_quantize);
        let instance = arch.build(plan, Arc::new(store.clone()))?;

        let mut cache: HashMap<String, WeightView> = HashMap::new();
        instance.bind_weights(&mut |name| {
            if let Some(view) = cache.get(name) {
                return Ok(view.clone());
            }
            let stored = store.take(name).ok_or_else(|| {
                RibnError::NotFound(format!("weight store is missing tensor: {name}"))
            })?;
            let id = backend.register_weight(&stored.data)?;
            let scales = stored
                .scales
                .as_ref()
                .map(|s| backend.register_weight(s).map(BufferRef::External))
                .transpose()?;
            let view = WeightView {
                buffer: BufferRef::External(id),
                scales,
                format: stored.format,
                shape: stored.shape.clone(),
            };
            cache.insert(name.to_owned(), view.clone());
            Ok(view)
        })?;

        Ok(Self {
            instance,
            backend,
            layout,
            next_fence: 1,
            grammar_masks: None,
        })
    }

    /// Streaming-bind variant of [`Self::new`]: large tensors are read from
    /// `provider` by parallel reader threads and uploaded as they arrive,
    /// so shard reads overlap H2D copies instead of serializing behind a
    /// full host materialization. Tensors up to 1 MiB are fetched
    /// synchronously first because `arch.build` may read their data (e.g.
    /// PLE scalars); larger tensors enter the build store as
    /// metadata-only entries and stream in during `bind_weights`.
    ///
    /// # Errors
    /// Propagates provider read failures, CUDA setup failures, and missing weights.
    pub fn new_streaming(
        arch: &Arc<dyn ModelArchitecture>,
        plan: &ModelPlan,
        provider: &dyn TensorProvider,
        keep: &HashSet<String>,
        scratch_bytes: usize,
        kv_pages: u32,
        fp8_quantize: bool,
    ) -> Result<Self> {
        const SMALL_SYNC_BYTES: usize = 1 << 20;
        let layout = plan.state_layout.clone();
        let mut backend = CudaGpuOps::new(layout.clone(), scratch_bytes, kv_pages)?;
        backend.set_fp8_quantize(fp8_quantize);
        let metas: Vec<&TensorMeta> = provider
            .list_tensors()
            .iter()
            .filter(|meta| keep.contains(&meta.name))
            .collect();
        let mut store = WeightStore::new();
        let mut small_names: HashSet<String> = HashSet::new();
        let mut large: Vec<&TensorMeta> = Vec::new();
        for meta in &metas {
            if meta.byte_len <= SMALL_SYNC_BYTES {
                small_names.insert(meta.name.clone());
                store.insert(Self::fetch_stored_weight(provider, meta)?)?;
            } else {
                large.push(meta);
                store.insert(StoredWeight {
                    name: meta.name.clone(),
                    shape: meta.shape.clone(),
                    format: meta.format,
                    residency: ResidencyClass::PinnedDevice,
                    data: Arc::from(&[][..]),
                    scales: None,
                })?;
            }
        }
        let instance = arch.build(plan, Arc::new(store.clone()))?;
        let mut cache: HashMap<String, WeightView> = HashMap::new();
        let mut uploaded: HashMap<String, WeightView> = HashMap::new();
        std::thread::scope(|scope| -> Result<()> {
            let (tx, rx) = std::sync::mpsc::sync_channel::<Result<StoredWeight>>(8);
            if !large.is_empty() {
                for &(lo, hi) in &Self::streaming_ranges(&large) {
                    let part = &large[lo..hi];
                    let tx = tx.clone();
                    scope.spawn(move || {
                        for meta in part {
                            match Self::fetch_stored_weight(provider, meta) {
                                Ok(weight) => {
                                    if tx.send(Ok(weight)).is_err() {
                                        return;
                                    }
                                }
                                Err(err) => {
                                    let _ = tx.send(Err(err));
                                    return;
                                }
                            }
                        }
                    });
                }
            }
            drop(tx);
            instance.bind_weights(&mut |name| {
                if let Some(view) = cache.get(name) {
                    return Ok(view.clone());
                }
                if small_names.contains(name) {
                    let stored = store.take(name).ok_or_else(|| {
                        RibnError::NotFound(format!("weight store is missing tensor: {name}"))
                    })?;
                    let view = Self::register_stored(&mut backend, &stored)?;
                    cache.insert(name.to_owned(), view.clone());
                    return Ok(view);
                }
                while !uploaded.contains_key(name) {
                    match rx.recv() {
                        Ok(Ok(stored)) => {
                            let view = Self::register_stored(&mut backend, &stored)?;
                            uploaded.insert(stored.name.clone(), view);
                        }
                        Ok(Err(err)) => return Err(err),
                        Err(_) => {
                            return Err(RibnError::NotFound(format!(
                                "weight store is missing tensor: {name}"
                            )));
                        }
                    }
                }
                let Some(view) = uploaded.get(name).cloned() else {
                    return Err(RibnError::NotFound(format!(
                        "weight store is missing tensor: {name}"
                    )));
                };
                cache.insert(name.to_owned(), view.clone());
                Ok(view)
            })
        })?;
        Ok(Self {
            instance,
            backend,
            layout,
            next_fence: 1,
            grammar_masks: None,
        })
    }

    fn register_stored(backend: &mut CudaGpuOps, stored: &StoredWeight) -> Result<WeightView> {
        let id = backend.register_weight(&stored.data)?;
        let scales = stored
            .scales
            .as_ref()
            .map(|s| backend.register_weight(s).map(BufferRef::External))
            .transpose()?;
        Ok(WeightView {
            buffer: BufferRef::External(id),
            scales,
            format: stored.format,
            shape: stored.shape.clone(),
        })
    }

    /// Byte-balanced contiguous ranges over `large` for reader threads.
    fn streaming_ranges(large: &[&TensorMeta]) -> Vec<(usize, usize)> {
        let workers = std::thread::available_parallelism()
            .map_or(1, std::num::NonZero::get)
            .min(16)
            .min(large.len());
        let total: usize = large.iter().map(|meta| meta.byte_len).sum();
        let target = total.div_ceil(workers.max(1));
        let mut ranges: Vec<(usize, usize)> = Vec::new();
        let (mut start, mut acc) = (0usize, 0usize);
        for (idx, meta) in large.iter().enumerate() {
            acc += meta.byte_len;
            if acc >= target && idx + 1 < large.len() && ranges.len() + 1 < workers {
                ranges.push((start, idx + 1));
                start = idx + 1;
                acc = 0;
            }
        }
        ranges.push((start, large.len()));
        ranges
    }

    fn fetch_stored_weight(
        provider: &dyn TensorProvider,
        meta: &TensorMeta,
    ) -> Result<StoredWeight> {
        let data: Arc<[u8]> = if let Some(slice) = provider.mmap_tensor(&meta.name)? {
            Arc::from(slice)
        } else {
            let mut buf = vec![0u8; meta.byte_len];
            provider.read_tensor_into(&meta.name, &mut buf)?;
            Arc::from(buf)
        };
        Ok(StoredWeight {
            name: meta.name.clone(),
            shape: meta.shape.clone(),
            format: meta.format,
            residency: ResidencyClass::PinnedDevice,
            data,
            scales: None,
        })
    }

    /// Borrow the CUDA backend (tests read activations through it).
    #[must_use]
    pub const fn backend(&self) -> &CudaGpuOps {
        &self.backend
    }

    /// Mutably borrow the CUDA backend.
    pub fn backend_mut(&mut self) -> &mut CudaGpuOps {
        &mut self.backend
    }

    /// Borrow the wrapped model instance.
    #[must_use]
    pub fn instance(&self) -> &dyn ModelInstance {
        self.instance.as_ref()
    }

    /// Execute one step, keeping the pre-sampling logits.
    ///
    /// Mirrors `CpuRefModelRunner::execute_step_with_logits` and
    /// `MetalModelRunner::execute_step_with_logits`: the returned tensor lives in the scratch
    /// arena and is only valid until the next step.
    ///
    /// # Errors
    /// Propagates forward execution, submission, and sampling failures.
    pub fn execute_step_with_logits(
        &mut self,
        plans: &[RankStepPlan],
    ) -> Result<(StepOutput, DeviceTensor)> {
        let [plan] = plans else {
            return Err(RibnError::InvalidConfig(format!(
                "CudaModelRunner executes a single rank per step, got {} plans",
                plans.len()
            )));
        };
        self.backend.begin_step();
        let logits = self.instance.forward_step(plan, &mut self.backend)?;

        // Device-side greedy argmax over every logit row: `sample_greedy` applies the
        // instance softcap with lowest-id tie-breaking, matching the former host scan.
        // Only one u32 per row comes back instead of the full [rows, vocab] logits
        // (1 MiB per decode row at vocab 262144, far more across a prefill chunk).
        let mut dims = logits.view.shape.iter().rev();
        let vocab = *dims
            .next()
            .ok_or_else(|| RibnError::Execution("logits tensor is missing a vocab dim".into()))?;
        let rows: usize = dims.product();
        if vocab == 0 {
            return Err(RibnError::Execution(
                "logits tensor has an empty vocab dim".into(),
            ));
        }
        // rows == 0 is a pure-prefill step (no emitting seqs): nothing to
        // sample, but the forward launches must still drain — otherwise the
        // whole chunk (KV writes included) is silently dropped.
        let mut tokens = if rows == 0 {
            self.backend.sync_scratch()?;
            self.backend.drain_pending()?;
            Vec::new()
        } else {
            let softcap = self.instance.logit_softcap();
            let out_tokens = DeviceSlice::<u32>::new(
                BufferRef::Scratch(
                    self.backend
                        .scratch()
                        .alloc_range(rows.saturating_mul(size_of::<u32>()))?,
                ),
                rows,
            );
            let token_buffer = out_tokens.buffer;
            self.backend
                .sample_greedy(&logits.view, softcap, out_tokens)?;
            self.backend.sync_scratch()?;
            self.backend.drain_pending()?;
            let tokens = self.backend.read_u32s(&token_buffer, rows)?;
            if tokens.len() != rows {
                return Err(RibnError::Execution(format!(
                    "device argmax returned {} tokens, expected {rows}",
                    tokens.len()
                )));
            }
            tokens
        };
        // Rows that need host-side picking (grammar masks, stochastic
        // sampling) are re-sampled from a full logits readback (these
        // steps always carry a sync barrier). Fail closed on a grammar
        // row with no published mask rather than letting the device
        // argmax sample unconstrained.
        let has_host_rows = plan.seqs.iter().any(|s| {
            s.emit_token && (s.grammar_mask.is_some() || s.sampling.needs_host_sampling())
        });
        let mut top_logprobs = None;
        if has_host_rows {
            let reports = self.apply_host_sampling(plan, &logits.view, &mut tokens, rows, vocab)?;
            if !reports.is_empty() {
                top_logprobs = Some(reports);
            }
        }
        // The instance returns logits compacted to emitting rows only (last
        // row of each emitting segment, in plan order); consume them in order.
        let mut sampled_tokens = Vec::new();
        let mut emit_row = 0usize;
        for seq in &plan.seqs {
            if seq.emit_token && !seq.token_ids.is_empty() {
                if emit_row >= rows {
                    return Err(RibnError::Execution(
                        "model emitted fewer logit rows than the step planned".into(),
                    ));
                }
                let token = tokens[emit_row];
                if token == u32::MAX {
                    return Err(RibnError::Execution(
                        "device argmax found no finite logit in row".into(),
                    ));
                }
                sampled_tokens.push((seq.req_id, vec![token]));
                emit_row += 1;
            }
        }
        if emit_row != rows {
            return Err(RibnError::Execution(format!(
                "model emitted {rows} logit rows for {emit_row} emitting seqs"
            )));
        }

        let fence = FenceId(self.next_fence);
        self.next_fence = self.next_fence.saturating_add(1);
        Ok((
            StepOutput {
                step_id: plan.step_id,
                fence_id: fence,
                sampled_tokens,
                top_logprobs,
            },
            logits,
        ))
    }
    /// Re-sample host-processed emitting rows (grammar-masked or
    /// stochastic): read the full logits tensor back, then pick each such
    /// row with `sample_from_logits` (engine-published mask when the
    /// sequence is grammar-constrained, seeded uniform at the sequence's
    /// absolute emission position). Fails closed when a grammar row has
    /// no published mask rather than sampling unconstrained.
    fn apply_host_sampling(
        &mut self,
        plan: &RankStepPlan,
        logits_view: &ribn_core::TensorView,
        tokens: &mut [u32],
        rows: usize,
        vocab: usize,
    ) -> Result<Vec<ribn_core::RequestTopLogprobs>> {
        let all_logits = self.backend.read_tensor_f32(logits_view)?;
        if all_logits.len() != rows * vocab {
            return Err(RibnError::Execution(format!(
                "logits tensor holds {} values, expected {rows}x{vocab}",
                all_logits.len()
            )));
        }
        let softcap = self.instance.logit_softcap();
        let mut reports: Vec<ribn_core::RequestTopLogprobs> = Vec::new();
        let mut emit_row = 0usize;
        for seq in &plan.seqs {
            if seq.emit_token && !seq.token_ids.is_empty() {
                let needs_host = seq.grammar_mask.is_some() || seq.sampling.needs_host_sampling();
                if needs_host {
                    let mask = match seq.grammar_mask {
                        Some(handle) => {
                            let registry = self.grammar_masks.as_ref().ok_or_else(|| {
                                RibnError::Execution(
                                    "grammar-constrained sequences require an installed GrammarMaskRegistry"
                                        .into(),
                                )
                            })?;
                            Some(registry.get(handle).ok_or_else(|| {
                                RibnError::Execution(format!(
                                    "no grammar mask published for handle {}",
                                    handle.0
                                ))
                            })?)
                        }
                        None => None,
                    };
                    let row = &all_logits[emit_row * vocab..emit_row * vocab + vocab];
                    let position = seq.position_offset + seq.token_ids.len() as u32;
                    let uniform = sampling_uniform(seq.sampling.seed, position);
                    tokens[emit_row] =
                        sample_from_logits(row, softcap, mask.as_deref(), &seq.sampling, uniform)
                            .ok_or_else(|| {
                            RibnError::Execution("no finite logit available to sample".into())
                        })?;
                    if let Some(k) = seq.sampling.top_logprobs {
                        let sampled_logprob =
                            logprob_of_token(row, softcap, mask.as_deref(), tokens[emit_row])
                                .ok_or_else(|| {
                                    RibnError::Execution("sampled token has no logprob".into())
                                })?;
                        reports.push((
                            seq.req_id,
                            TokenLogprobs {
                                sampled_logprob,
                                top: top_logprobs_for_row(
                                    row,
                                    softcap,
                                    mask.as_deref(),
                                    usize::from(k),
                                ),
                            },
                        ));
                    }
                }
                emit_row += 1;
            }
        }
        Ok(reports)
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
        self.execute_step_with_logits(plans)
            .map(|(output, _logits)| output)
    }

    fn wait_fence(&self, _fence_id: FenceId) -> Result<()> {
        // `drain_pending` synchronizes the stream before `execute_step` returns.
        Ok(())
    }

    fn set_grammar_masks(&mut self, masks: Arc<GrammarMaskRegistry>) {
        self.grammar_masks = Some(masks);
    }
}
