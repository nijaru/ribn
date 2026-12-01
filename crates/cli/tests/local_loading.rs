//! The real CLI selects an artifact form and rejects incompatible load settings
//! before transport or device preparation.
#![cfg(any(feature = "cuda", all(feature = "metal", target_os = "macos")))]

use std::net::TcpListener;
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

const PACKAGE: &str = env!("CARGO_MANIFEST_DIR");
const FILE: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/Cargo.toml");

fn rejected(args: &[&str], diagnostic: &str) {
    let output = Command::new(env!("CARGO_BIN_EXE_ribn"))
        .args(args)
        .output()
        .unwrap();
    assert_eq!(output.status.code(), Some(1));
    let stderr = String::from_utf8(output.stderr).unwrap();
    assert!(stderr.contains(diagnostic), "{stderr}");
    assert!(!stderr.contains("listening on"), "{stderr}");
}

#[test]
fn serve_exits_on_invalid_package_with_one_load_error() {
    let mut child = Command::new(env!("CARGO_BIN_EXE_ribn"))
        .args([
            "serve",
            PACKAGE,
            "--bind=127.0.0.1:0",
            "--model-name",
            "local-chat",
        ])
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    let deadline = Instant::now() + Duration::from_secs(10);
    while child.try_wait().unwrap().is_none() {
        if Instant::now() >= deadline {
            // Shut down the disposable process even when testing a regression.
            let _ = child.kill();
            child.wait().unwrap();
            panic!("serve did not exit on startup failure");
        }
        std::thread::sleep(Duration::from_millis(10));
    }
    let output = child.wait_with_output().unwrap();
    assert_eq!(output.status.code(), Some(1));
    let stderr = String::from_utf8(output.stderr).unwrap();
    let backend = if cfg!(all(feature = "metal", target_os = "macos")) {
        "Gemma 4 Metal"
    } else {
        "Gemma 4 CUDA"
    };
    assert!(
        stderr.contains(&format!("loading {backend} as model \"local-chat\"")),
        "{stderr}"
    );
    assert!(
        !stderr
            .lines()
            .any(|line| line.starts_with("loaded:") || line.starts_with("ready:")),
        "{stderr}"
    );
    assert_eq!(stderr.matches("config.json").count(), 1, "{stderr}");
    assert!(stderr.contains("could not load model"), "{stderr}");
    assert!(!stderr.contains("retry"), "{stderr}");
}

#[test]
fn both_commands_reject_qwen_controls_for_packages() {
    // Ignoring a flag will fail to bind rather than run an HTTP server. The
    // diagnostic must instead identify the incompatible setting.
    let occupied = TcpListener::bind("127.0.0.1:0").unwrap();
    let address = occupied.local_addr().unwrap().to_string();
    for (name, value) in [("--device", "0"), ("--context-length", "4096")] {
        let message = format!("{name} is not supported for Gemma packages");
        rejected(
            &["serve", PACKAGE, "--bind", &address, name, value],
            &message,
        );
        rejected(&["run", PACKAGE, "--prompt", "hi", name, value], &message);
    }
}

#[test]
fn gemma_sequence_limits_are_validated_before_loading() {
    #[cfg(all(feature = "metal", target_os = "macos"))]
    let (value, reason) = ("17", "--max-sequences must be in 1..=16 for Gemma Metal");
    #[cfg(all(feature = "cuda", not(all(feature = "metal", target_os = "macos"))))]
    let (value, reason) = (
        "4",
        "--max-sequences is not supported for Gemma CUDA packages",
    );
    rejected(&["serve", PACKAGE, "--max-sequences", value], reason);
    rejected(
        &["run", PACKAGE, "--prompt", "hi", "--max-sequences", value],
        reason,
    );
    #[cfg(all(feature = "metal", target_os = "macos"))]
    rejected(&["inspect", PACKAGE, "--max-sequences", value], reason);
}

#[test]
fn both_commands_reject_wide_prefill_for_gemma() {
    let message = "--experimental-wide-prefill is not supported for Gemma packages";
    rejected(&["serve", PACKAGE, "--experimental-wide-prefill"], message);
    rejected(
        &[
            "run",
            PACKAGE,
            "--prompt",
            "hi",
            "--experimental-wide-prefill",
        ],
        message,
    );
}

#[test]
fn a_regular_file_is_dispatched_without_requiring_a_gguf_suffix() {
    let occupied = TcpListener::bind("127.0.0.1:0").unwrap();
    let address = occupied.local_addr().unwrap().to_string();
    let message = "--quantize is not supported for GGUF files";
    rejected(
        &["serve", FILE, "--bind", &address, "--quantize", "bf16"],
        message,
    );
    rejected(
        &["run", FILE, "--prompt", "hi", "--quantize", "q4"],
        message,
    );
}

#[test]
fn native_metal_capacity_controls_are_not_ignored_by_other_loaders() {
    let occupied = TcpListener::bind("127.0.0.1:0").unwrap();
    let address = occupied.local_addr().unwrap().to_string();
    #[cfg(all(feature = "cuda", not(all(feature = "metal", target_os = "macos"))))]
    let artifacts = [FILE, PACKAGE];
    #[cfg(all(feature = "metal", target_os = "macos"))]
    let artifacts = [FILE];
    for artifact in artifacts {
        for flag in ["--max-resident-bytes", "--kv-blocks"] {
            let reason = format!("{flag} is supported only for native Gemma Metal packages");
            rejected(&["run", artifact, "--prompt", "hi", flag, "1"], &reason);
            rejected(&["serve", artifact, "--bind", &address, flag, "1"], &reason);
        }
    }
}

#[test]
fn unsupported_builds_reject_before_preparation() {
    #[cfg(all(feature = "metal", target_os = "macos", not(feature = "cuda")))]
    rejected(
        &["serve", FILE],
        "Qwen GGUF loading requires --features cuda",
    );
    #[cfg(all(feature = "cuda", not(all(feature = "metal", target_os = "macos"))))]
    rejected(
        &["serve", PACKAGE, "--quantize", "q4"],
        "--quantize q8/q4 is currently supported only on Metal",
    );
}
