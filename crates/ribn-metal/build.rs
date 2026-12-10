//! Compiles `shaders/ops.metal` into `$OUT_DIR/ribn_metal.metallib` on macOS via `xcrun`.
//!
//! On non-macOS hosts the script is a no-op so zero-SDK Linux/CI checkouts still build the crate
//! (the macOS-only runtime code is `#[cfg]`-gated in `src/`).

use std::{
    env,
    path::{Path, PathBuf},
    process::Command,
};

fn main() {
    println!("cargo::rerun-if-changed=shaders/ops.metal");

    if env::var("CARGO_CFG_TARGET_OS").as_deref() != Ok("macos") {
        return;
    }

    let manifest_dir =
        PathBuf::from(env::var("CARGO_MANIFEST_DIR").expect("CARGO_MANIFEST_DIR is set by cargo"));
    let out_dir = PathBuf::from(env::var("OUT_DIR").expect("OUT_DIR is set by cargo"));
    let source = manifest_dir.join("shaders").join("ops.metal");
    let air = out_dir.join("ribn_metal_ops.air");
    let metallib = out_dir.join("ribn_metal.metallib");

    compile(&source, &air, &metallib);

    println!(
        "cargo::rustc-env=RIBN_METAL_METALLIB={}",
        metallib.display()
    );
}

fn compile(source: &Path, air: &Path, metallib: &Path) {
    let metal_status = Command::new("xcrun")
        .args(["-sdk", "macosx", "metal", "-O2", "-c"])
        .arg(source)
        .arg("-o")
        .arg(air)
        .status()
        .expect("failed to run `xcrun metal`; is the Xcode Metal toolchain installed?");
    assert!(
        metal_status.success(),
        "`xcrun metal` failed to compile {}",
        source.display()
    );

    let metallib_status = Command::new("xcrun")
        .args(["-sdk", "macosx", "metallib"])
        .arg(air)
        .arg("-o")
        .arg(metallib)
        .status()
        .expect("failed to run `xcrun metallib`");
    assert!(
        metallib_status.success(),
        "`xcrun metallib` failed to link {}",
        air.display()
    );
}
