//! The real CLI selects an artifact form and rejects incompatible load settings
//! before transport or device preparation.
#![cfg(any(feature = "cuda", all(feature = "metal", target_os = "macos")))]

use std::net::TcpListener;
use std::process::Command;

const PACKAGE: &str = env!("CARGO_MANIFEST_DIR");
const FILE: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/Cargo.toml");

fn rejected(args: &[&str], diagnostic: &str) {
    let output = Command::new(env!("CARGO_BIN_EXE_ribn"))
        .args(args)
        .output()
        .unwrap();
    assert_eq!(output.status.code(), Some(2));
    let stderr = String::from_utf8(output.stderr).unwrap();
    assert!(stderr.contains(diagnostic), "{stderr}");
    assert!(!stderr.contains("listening on"), "{stderr}");
}

#[test]
fn both_commands_reject_qwen_controls_for_packages() {
    // Ignoring a flag will fail to bind rather than run an HTTP server. The
    // diagnostic must instead identify the incompatible setting.
    let occupied = TcpListener::bind("127.0.0.1:0").unwrap();
    let address = occupied.local_addr().unwrap().to_string();
    for (name, value) in [
        ("--device", "0"),
        ("--context-length", "4096"),
        ("--max-sequences", "4"),
    ] {
        let message = format!("{name} is not supported for Gemma packages");
        rejected(
            &["serve", PACKAGE, "--bind", &address, name, value],
            &message,
        );
        rejected(&["run", PACKAGE, "--prompt", "hi", name, value], &message);
    }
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
fn resident_limit_is_not_ignored_by_other_loaders() {
    let occupied = TcpListener::bind("127.0.0.1:0").unwrap();
    let address = occupied.local_addr().unwrap().to_string();
    let reasons = "--max-resident-bytes is supported only for native Gemma Metal packages";
    #[cfg(all(feature = "cuda", not(all(feature = "metal", target_os = "macos"))))]
    let artifacts = [FILE, PACKAGE];
    #[cfg(all(feature = "metal", target_os = "macos"))]
    let artifacts = [FILE];
    for artifact in artifacts {
        rejected(
            &[
                "run",
                artifact,
                "--prompt",
                "hi",
                "--max-resident-bytes",
                "1",
            ],
            reasons,
        );
        rejected(
            &[
                "serve",
                artifact,
                "--bind",
                &address,
                "--max-resident-bytes",
                "1",
            ],
            reasons,
        );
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
