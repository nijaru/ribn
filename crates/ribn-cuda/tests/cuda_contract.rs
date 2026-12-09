//! Contract tests for the `ribn-cuda` Milestone 1 foundation.
//!
//! These run on any host with ZERO CUDA SDKs: they exercise the cubin cache, graph-bucket and
//! sync-barrier policy, communicator validation, vendor fast-path policy, and the runner's
//! fail-fast behavior on a device-less host.

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use ribn_cuda::{
    CUTILE_KERNEL_SPECS, Comm, CubinCache, CubinKey, CudaComm, CudaRunnerConfig,
    DECODE_GRAPH_BATCH_BUCKETS, GpuOpId, ParallelConfig, RankStepPlan, RibnError, SamplingParams,
    SeqStep, StateLayout, StateSlotSpec, StepMetadataDescriptor, VendorFastPathKind,
    VendorFastPathPolicy,
};
// Only the fail-fast test below (cfg'd out on Linux + `cuda`) constructs a runner.
#[cfg(not(all(feature = "cuda", target_os = "linux")))]
use ribn_cuda::CudaModelRunner;

static TEMP_DIR_SEQ: AtomicU64 = AtomicU64::new(0);

/// Disposable cache directory removed on drop.
struct TempDir(PathBuf);

impl TempDir {
    fn new(tag: &str) -> Self {
        let seq = TEMP_DIR_SEQ.fetch_add(1, Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!(
            "ribn-cuda-contract-{tag}-{}-{seq}",
            std::process::id()
        ));
        std::fs::create_dir_all(&path).expect("temp dir creates");
        Self(path)
    }

    fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn sample_key() -> CubinKey {
    CubinKey::new("ribn_rms_norm", 80, "13.3", "bf16", 0xfeed_face_dead_beef)
}

fn empty_layout() -> StateLayout {
    StateLayout::new(Vec::new(), 16).expect("empty layout is valid")
}

fn decode_plan(sync_barrier: bool, batch_tokens: usize) -> RankStepPlan {
    let seqs = (0..batch_tokens)
        .map(|idx| SeqStep {
            req_id: u64::try_from(idx).expect("idx fits u64"),
            token_ids: vec![1],
            position_offset: 0,
            kv_page_tables: Vec::new(),
            recurrent_pages: Vec::new(),
            adapter_id: None,
            grammar_mask: None,
            sampling: SamplingParams::default(),
            emit_token: true,
        })
        .collect();
    RankStepPlan {
        step_id: 1,
        rank: 0,
        seqs,
        sync_barrier,
    }
}

// ---------------------------------------------------------------------------
// CubinCache: persistence, key isolation, corruption, metrics
// ---------------------------------------------------------------------------

#[test]
fn cubin_cache_round_trip_persists_across_instances() {
    let dir = TempDir::new("roundtrip");
    let key = sample_key();
    let cubin = b"fake-cubin-payload\x00\x01\x02".to_vec();

    {
        let cache = CubinCache::new(dir.path(), 8).expect("cache opens");
        cache.put(&key, &cubin).expect("put succeeds");
        assert_eq!(cache.get(&key).expect("get succeeds"), Some(cubin.clone()));
    }
    // A fresh cache instance over the same directory must find the persisted entry.
    let reopened = CubinCache::new(dir.path(), 8).expect("cache reopens");
    assert_eq!(reopened.get(&key).expect("get succeeds"), Some(cubin));
    assert_eq!(reopened.entry_count().expect("entry count"), 1);
    assert_eq!(reopened.metrics().hits, 1);
}

#[test]
fn cubin_cache_isolates_keys_across_arch_version_and_source() {
    let dir = TempDir::new("isolation");
    let cache = CubinCache::new(dir.path(), 16).expect("cache opens");
    let payload = b"cubin-bytes".to_vec();

    let base = CubinKey::new("ribn_sdpa_paged", 80, "13.3", "bf16", 1);
    let other_arch = CubinKey::new("ribn_sdpa_paged", 86, "13.3", "bf16", 1);
    let other_cuda = CubinKey::new("ribn_sdpa_paged", 80, "12.9", "bf16", 1);
    let other_source = CubinKey::new("ribn_sdpa_paged", 80, "13.3", "bf16", 2);
    let other_dtype = CubinKey::new("ribn_sdpa_paged", 80, "13.3", "fp16", 1);

    for key in [&base, &other_arch, &other_cuda, &other_source, &other_dtype] {
        cache.put(key, &payload).expect("put succeeds");
    }
    assert_eq!(cache.entry_count().expect("entry count"), 5);

    // Every variant reads back its own payload; no cross-variant hits.
    for key in [&base, &other_arch, &other_cuda, &other_source, &other_dtype] {
        assert_eq!(cache.get(key).expect("get succeeds"), Some(payload.clone()));
    }
    // An unseen key on the same kernel misses instead of colliding.
    let unseen = CubinKey::new("ribn_sdpa_paged", 90, "13.3", "bf16", 1);
    assert_eq!(cache.get(&unseen).expect("get succeeds"), None);
}

#[test]
fn cubin_cache_rejects_corrupt_entries() {
    let dir = TempDir::new("corrupt");
    let cache = CubinCache::new(dir.path(), 8).expect("cache opens");
    let key = sample_key();
    cache.put(&key, b"good-cubin").expect("put succeeds");

    // Flip a payload byte: checksum validation must reject the entry.
    let path = dir.path().join(format!("{}.cubin", key.filename_stem()));
    let mut raw = std::fs::read(&path).expect("entry file exists");
    let last = raw.len() - 1;
    raw[last] ^= 0xff;
    std::fs::write(&path, raw).expect("entry rewritten");

    let err = cache.get(&key).expect_err("corrupt entry rejected");
    assert!(
        matches!(&err, RibnError::Execution(msg) if msg.contains("corrupt cubin cache entry")),
        "unexpected error: {err:?}"
    );
    assert_eq!(cache.metrics().corrupt_rejections, 1);
    assert_eq!(cache.metrics().hits, 0);

    // Truncated / wrong-magic entries are rejected the same way.
    std::fs::write(&path, b"RIBNCUBX").expect("truncate");
    assert!(cache.get(&key).is_err());

    // A missing entry is a miss, not corruption.
    let missing = CubinKey::new("ribn_geglu", 80, "13.3", "bf16", 9);
    assert_eq!(cache.get(&missing).expect("get succeeds"), None);
    assert_eq!(cache.metrics().corrupt_rejections, 2);
}

#[test]
fn cubin_cache_tracks_hit_miss_store_evict_metrics() {
    let dir = TempDir::new("metrics");
    let cache = CubinCache::new(dir.path(), 2).expect("cache opens");
    let key_a = CubinKey::new("ribn_rope", 80, "13.3", "bf16", 1);
    let key_b = CubinKey::new("ribn_rope", 80, "13.3", "fp16", 1);
    let key_c = CubinKey::new("ribn_rope", 86, "13.3", "bf16", 1);

    cache.put(&key_a, b"a").expect("put a");
    cache.put(&key_b, b"b").expect("put b");
    assert!(cache.get(&key_a).expect("get a").is_some()); // hit
    assert!(cache.get(&key_c).expect("get c").is_none()); // miss

    // Third store exceeds max_entries = 2 and evicts the oldest entry.
    cache.put(&key_c, b"c").expect("put c");
    let metrics = cache.metrics();
    assert_eq!(metrics.stores, 3);
    assert_eq!(metrics.hits, 1);
    assert_eq!(metrics.misses, 1);
    assert_eq!(metrics.evictions, 1);
    assert_eq!(cache.entry_count().expect("entry count"), 2);
}

// ---------------------------------------------------------------------------
// Kernel specs
// ---------------------------------------------------------------------------

#[test]
fn cutile_kernel_specs_cover_all_gpu_ops() {
    assert_eq!(CUTILE_KERNEL_SPECS.len(), 19, "one spec per GpuOps kernel");
    let mut names: Vec<&str> = CUTILE_KERNEL_SPECS.iter().map(|s| s.kernel_name).collect();
    names.sort_unstable();
    let unique_len = {
        let mut dedup = names.clone();
        dedup.dedup();
        dedup.len()
    };
    assert_eq!(unique_len, names.len(), "kernel names are unique");
    assert!(CUTILE_KERNEL_SPECS.iter().all(|s| s.min_sm_arch == 80));
    assert!(CUTILE_KERNEL_SPECS
        .iter()
        .all(|s| !s.dtypes.is_empty()));

    // Cache keys derive deterministically from spec + target components.
    let spec = CUTILE_KERNEL_SPECS
        .iter()
        .find(|s| s.op == GpuOpId::SdpaPaged)
        .expect("sdpa_paged spec exists");
    let key = spec.cubin_key(80, "13.3", "bf16", 42);
    assert_eq!(key.sm_arch, 80);
    assert!(key.kernel_name.contains("sdpa_paged"));
    // Requesting an arch below the spec minimum clamps up, never down.
    assert_eq!(spec.cubin_key(70, "13.3", "bf16", 42).sm_arch, 80);
}

// ---------------------------------------------------------------------------
// CUDA Graph buckets and sync-barrier policy
// ---------------------------------------------------------------------------

#[test]
fn graph_bucket_selection_rounds_up_and_respects_bounds() {
    let config = CudaRunnerConfig::default();
    assert_eq!(config.select_graph_bucket(1), Some(1));
    assert_eq!(config.select_graph_bucket(3), Some(4));
    assert_eq!(config.select_graph_bucket(5), Some(8));
    assert_eq!(config.select_graph_bucket(64), Some(64));
    assert_eq!(config.select_graph_bucket(65), None);
    assert_eq!(config.select_graph_bucket(0), None);
    assert_eq!(DECODE_GRAPH_BATCH_BUCKETS, [1, 2, 4, 8, 16, 32, 64]);

    let disabled = CudaRunnerConfig {
        decode_graphs_enabled: false,
        ..CudaRunnerConfig::default()
    };
    assert_eq!(disabled.select_graph_bucket(1), None);
}

#[test]
fn sync_barrier_is_enforced_from_config_plan_and_layout() {
    let layout = empty_layout();
    let plan_plain = decode_plan(false, 4);

    let normal = CudaRunnerConfig::default();
    assert!(!normal.resolve_sync_barrier(&plan_plain, &layout));
    assert!(normal.resolve_sync_barrier(&decode_plan(true, 4), &layout));

    let forced = CudaRunnerConfig {
        sync_barrier_forced: true,
        ..CudaRunnerConfig::default()
    };
    assert!(forced.resolve_sync_barrier(&plan_plain, &layout));

    // A recurrent slot without rollback/ping-pong buffers forces the barrier automatically.
    let recurrent_layout = StateLayout::new(
        vec![StateSlotSpec::Recurrent {
            bytes_per_request: 4096,
            supports_rollback: false,
        }],
        16,
    )
    .expect("recurrent layout valid");
    assert!(normal.resolve_sync_barrier(&plan_plain, &recurrent_layout));
}

#[test]
fn double_buffered_metadata_alternates_slots() {
    let mut metadata = StepMetadataDescriptor::new(8192, 0x1000_0000).expect("descriptor valid");
    assert_eq!(metadata.active_slot(), 0);
    assert_eq!(metadata.active_device_offset(), 0x1000_0000);
    assert_eq!(metadata.advance(), 1);
    assert_eq!(metadata.active_device_offset(), 0x1000_0000 + 8192);
    assert_eq!(metadata.advance(), 0);
    assert_eq!(metadata.active_device_offset(), 0x1000_0000);
}

// ---------------------------------------------------------------------------
// CudaComm
// ---------------------------------------------------------------------------

#[test]
fn cuda_comm_single_rank_is_noop() {
    let comm = CudaComm::new(0, ParallelConfig::default()).expect("single rank constructs");
    assert_eq!(comm.rank(), 0);
    assert_eq!(comm.world_size(), 1);

    let mut buf = [1.0f32, 2.0, 3.0];
    comm.all_reduce_sum_f32(&mut buf).expect("no-op all-reduce");
    // The no-op collective must leave the buffer bit-identical.
    assert_eq!(
        buf.iter().copied().map(f32::to_bits).collect::<Vec<_>>(),
        [1.0f32, 2.0, 3.0].iter().copied().map(f32::to_bits).collect::<Vec<_>>()
    );

    // The core trait view matches.
    assert_eq!(Comm::world_size(&comm), 1);
}

#[test]
fn cuda_comm_validates_topology_and_rejects_multi_rank() {
    // Malformed topologies fail with InvalidConfig before anything else.
    let bad_tp = ParallelConfig {
        tp_size: 3,
        dp_attn_size: 1,
        ep_size: 1,
    };
    assert!(matches!(
        CudaComm::new(0, bad_tp),
        Err(RibnError::InvalidConfig(_))
    ));

    let oversized_tp = ParallelConfig {
        tp_size: 16,
        dp_attn_size: 1,
        ep_size: 1,
    };
    assert!(matches!(
        CudaComm::new(0, oversized_tp),
        Err(RibnError::InvalidConfig(_))
    ));

    let ep_without_dp = ParallelConfig {
        tp_size: 1,
        dp_attn_size: 1,
        ep_size: 4,
    };
    assert!(matches!(
        CudaComm::new(0, ep_without_dp),
        Err(RibnError::InvalidConfig(_))
    ));

    let rank_out_of_range = ParallelConfig {
        tp_size: 1,
        dp_attn_size: 1,
        ep_size: 1,
    };
    assert!(matches!(
        CudaComm::new(1, rank_out_of_range),
        Err(RibnError::InvalidConfig(_))
    ));

    // Valid multi-GPU topologies (TP = 2..8, DP-Attn + EP) fail with an explicit
    // unimplemented/unavailable error until the Milestone 2 NCCL binding.
    for parallel in [
        ParallelConfig {
            tp_size: 2,
            dp_attn_size: 1,
            ep_size: 1,
        },
        ParallelConfig {
            tp_size: 8,
            dp_attn_size: 1,
            ep_size: 1,
        },
        ParallelConfig {
            tp_size: 4,
            dp_attn_size: 2,
            ep_size: 2,
        },
    ] {
        let err = CudaComm::new(0, parallel).expect_err("multi-rank unavailable");
        assert!(
            matches!(&err, RibnError::Execution(msg) if msg.contains("Milestone 2")),
            "unexpected error: {err:?}"
        );
    }
}

// ---------------------------------------------------------------------------
// Vendor fast-path policy
// ---------------------------------------------------------------------------

#[test]
fn vendor_fast_path_policy_is_disabled_by_default_and_gap_gated() {
    let policy = VendorFastPathPolicy::new_disabled();
    for kind in [
        VendorFastPathKind::CuBlasLt,
        VendorFastPathKind::CuDnnFa4,
        VendorFastPathKind::CutlassMoe,
    ] {
        assert!(!policy.is_enabled(kind));
        // Even when "available", a disabled path refuses to resolve.
        assert!(matches!(
            policy.resolve(kind, true),
            Err(RibnError::Execution(_))
        ));
    }

    let mut policy = VendorFastPathPolicy::new_disabled();
    // Gaps at or below the 10% threshold cannot enable a fast path.
    assert!(policy
        .enable_if_profiled_gap(VendorFastPathKind::CuBlasLt, 10.0)
        .is_err());
    assert!(policy
        .enable_if_profiled_gap(VendorFastPathKind::CuDnnFa4, 5.5)
        .is_err());
    assert!(!policy.is_enabled(VendorFastPathKind::CuDnnFa4));

    // A profiled gap above the threshold enables it; resolution still needs CUDA.
    policy
        .enable_if_profiled_gap(VendorFastPathKind::CuBlasLt, 12.5)
        .expect("gap above threshold enables");
    assert!(policy.is_enabled(VendorFastPathKind::CuBlasLt));
    assert!(matches!(
        policy.resolve(VendorFastPathKind::CuBlasLt, false),
        Err(RibnError::Execution(_))
    ));
    let descriptor = policy
        .resolve(VendorFastPathKind::CuBlasLt, true)
        .expect("enabled + available resolves");
    assert_eq!(descriptor.library, "libcublasLt.so.13");
}

// ---------------------------------------------------------------------------
// CudaModelRunner fail-fast
// ---------------------------------------------------------------------------

#[cfg(not(all(feature = "cuda", target_os = "linux")))]
#[test]
fn cuda_model_runner_fails_fast_without_cuda_device() {
    let layout = empty_layout();
    let config = CudaRunnerConfig::default();

    // Invalid config is rejected first.
    let bad_config = CudaRunnerConfig {
        scratch_bytes: 0,
        ..CudaRunnerConfig::default()
    };
    assert!(matches!(
        CudaModelRunner::new(bad_config, layout.clone()),
        Err(RibnError::InvalidConfig(_))
    ));

    // On this zero-SDK test host, construction must fail with an explicit Execution error
    // rather than fabricating a GPU runner.
    let err = CudaModelRunner::new(config, layout).expect_err("no CUDA device on this host");
    assert!(
        matches!(&err, RibnError::Execution(msg) if msg.contains("no CUDA device")),
        "unexpected error: {err:?}"
    );
}

// ---------------------------------------------------------------------------
// Real-device probe + cubin (Linux + `cuda` feature only)
// ---------------------------------------------------------------------------

#[cfg(all(feature = "cuda", target_os = "linux"))]
#[test]
fn cuda_device_probe_and_cubin_on_linux() {
    // On a GPU-less Linux host the probe is expected to be false; only a real device
    // (e.g. the RTX 4090 desktop) takes the assertion path below.
    if !ribn_cuda::runner::cuda_driver_probe_ok() {
        eprintln!(
            "cuda_driver_probe_ok() is false; no usable CUDA device on this host, skipping device assertions"
        );
        return;
    }
    assert!(ribn_cuda::runner::cuda_driver_probe_ok());
    assert!(ribn_cuda::cuda_device_available());

    let cubin_path = env!("RIBN_CUDA_CUBIN");
    assert!(
        !cubin_path.is_empty(),
        "RIBN_CUDA_CUBIN is empty; build.rs found no nvcc"
    );
    let metadata = std::fs::metadata(cubin_path).expect("RIBN_CUDA_CUBIN file exists");
    assert!(metadata.is_file(), "RIBN_CUDA_CUBIN is a file: {cubin_path}");
    assert!(
        metadata.len() > 0,
        "RIBN_CUDA_CUBIN is non-empty: {cubin_path}"
    );
}
