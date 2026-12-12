//! Communicator validation and CUDA availability checks.

use ribn_cuda::{Comm, CudaComm, ParallelConfig, RibnError};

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
        [1.0f32, 2.0, 3.0]
            .iter()
            .copied()
            .map(f32::to_bits)
            .collect::<Vec<_>>()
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

#[cfg(not(all(feature = "cuda", target_os = "linux")))]
#[test]
fn cuda_is_unavailable_without_linux_feature() {
    // Without Linux + the `cuda` feature there is no device to execute on, so no runner can
    // be constructed (backend setup fails fast) rather than fabricating GPU execution.
    assert!(
        !ribn_cuda::cuda_device_available(),
        "CUDA device must report unavailable without all(feature = \"cuda\", target_os = \"linux\")"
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
    assert!(
        metadata.is_file(),
        "RIBN_CUDA_CUBIN is a file: {cubin_path}"
    );
    assert!(
        metadata.len() > 0,
        "RIBN_CUDA_CUBIN is non-empty: {cubin_path}"
    );
}
