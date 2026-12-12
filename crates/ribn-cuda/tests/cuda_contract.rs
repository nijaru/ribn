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
