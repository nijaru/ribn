//! Compiles `kernels/kernels.cu` into `$OUT_DIR/ribn_kernels.cubin` with `nvcc` when the `cuda`
//! feature is enabled.
//!
//! On hosts without the `cuda` feature, or without a CUDA toolkit, the script is a no-op (other
//! than emitting an empty `RIBN_CUDA_CUBIN` when the feature is on) so zero-SDK macOS/CI
//! checkouts still build the crate.

use std::{
    env,
    path::{Path, PathBuf},
    process::Command,
};

fn main() {
    println!("cargo::rerun-if-changed=kernels/kernels.cu");
    println!("cargo::rerun-if-changed=kernels/qwen4.cuh");
    println!("cargo::rerun-if-changed=kernels/qwen4_moe.cuh");
    println!("cargo::rerun-if-changed=kernels/qwen4_block.cuh");
    println!("cargo::rerun-if-changed=kernels/qwen4_scan.cuh");
    println!("cargo::rerun-if-changed=kernels/qwen4_ple.cuh");
    println!("cargo::rerun-if-changed=kernels/qwen4_attention.cuh");
    println!("cargo::rerun-if-changed=kernels/qwen4_sparse.cuh");

    if env::var_os("CARGO_FEATURE_CUDA").is_none() {
        return;
    }

    let manifest_dir =
        PathBuf::from(env::var("CARGO_MANIFEST_DIR").expect("CARGO_MANIFEST_DIR is set by cargo"));
    let out_dir = PathBuf::from(env::var("OUT_DIR").expect("OUT_DIR is set by cargo"));
    let source = manifest_dir.join("kernels").join("kernels.cu");
    let cubin = out_dir.join("ribn_kernels.cubin");

    let Some(nvcc) = find_nvcc() else {
        println!(
            "cargo::warning=ribn-cuda: `cuda` feature is enabled but no nvcc was found \
             (looked in $CUDA_HOME/bin, /usr/local/cuda-13.3/bin, /usr/local/cuda/bin, and PATH); \
             RIBN_CUDA_CUBIN is empty"
        );
        println!("cargo::rustc-env=RIBN_CUDA_CUBIN=");
        return;
    };

    compile(&nvcc, &source, &cubin);

    println!("cargo::rustc-env=RIBN_CUDA_CUBIN={}", cubin.display());
}

fn compile(nvcc: &Path, source: &Path, cubin: &Path) {
    let mut command = Command::new(nvcc);
    command.args(["-O3", "-std=c++17", "-arch=sm_89", "-cubin"]);
    // nvcc 13.3 rejects host gcc > 15 (Fedora's default gcc 16); prefer gcc-15
    // as the host compiler when present, else override nvcc's version check.
    if Path::new("/usr/bin/gcc-15").is_file() {
        command.args(["-ccbin", "gcc-15"]);
    } else {
        command.arg("-allow-unsupported-compiler");
    }
    let status = command
        .arg(source)
        .arg("-o")
        .arg(cubin)
        .status()
        .expect("failed to run nvcc; is the CUDA toolkit installed?");
    assert!(
        status.success(),
        "nvcc failed to compile {} to {}",
        source.display(),
        cubin.display()
    );
}

/// Find `nvcc` via `$CUDA_HOME/bin/nvcc`, then `/usr/local/cuda-13.3/bin/nvcc`,
/// `/usr/local/cuda/bin/nvcc`, then `nvcc` on `PATH`.
fn find_nvcc() -> Option<PathBuf> {
    let mut candidates: Vec<PathBuf> = Vec::new();
    if let Some(cuda_home) = env::var_os("CUDA_HOME")
        && !cuda_home.is_empty()
    {
        candidates.push(PathBuf::from(cuda_home).join("bin").join("nvcc"));
    }
    candidates.push(PathBuf::from("/usr/local/cuda-13.3/bin/nvcc"));
    candidates.push(PathBuf::from("/usr/local/cuda/bin/nvcc"));
    if let Some(nvcc) = candidates.into_iter().find(|candidate| candidate.is_file()) {
        return Some(nvcc);
    }

    let path_var = env::var_os("PATH")?;
    env::split_paths(&path_var)
        .map(|dir| dir.join("nvcc"))
        .find(|candidate| candidate.is_file())
}
