use std::process::Command;

#[test]
fn serve_help_distinguishes_admission_from_running_capacity() {
    let output = Command::new(env!("CARGO_BIN_EXE_ribn"))
        .args(["serve", "--help"])
        .output()
        .unwrap();
    assert!(output.status.success());
    let help = String::from_utf8(output.stdout).unwrap();
    for flag in ["--max-requests", "--max-concurrency", "--max-connections"] {
        assert!(help.contains(flag));
    }
}

#[test]
fn single_file_rejects_unsupported_serving_controls_before_loading() {
    // An existing regular file selects the single-GGUF loader, not a model directory.
    for flags in [
        &["--max-concurrency", "2"][..],
        &["--max-model-len", "2112"],
        &["--quantize-fp8"],
        &["--max-tokens-per-step", "128"],
        &["--prefill-cap-when-decoding", "128"],
    ] {
        let output = Command::new(env!("CARGO_BIN_EXE_ribn"))
            .args(["serve", env!("CARGO_BIN_EXE_ribn")])
            .args(flags)
            .output()
            .unwrap();
        assert_eq!(output.status.code(), Some(2), "{flags:?}");
        assert!(
            String::from_utf8_lossy(&output.stderr).contains("Glimmer"),
            "{flags:?}"
        );
    }
}

#[test]
fn verify_runs_fixed_host_checks() {
    let output = Command::new(env!("CARGO_BIN_EXE_ribn"))
        .arg("verify")
        .output()
        .unwrap();
    assert!(output.status.success(), "{output:?}");
    let receipt: serde_json::Value = serde_json::from_slice(&output.stdout).unwrap();
    assert_eq!(receipt["scope"], "synthetic_host");
    assert_eq!(receipt["pass"], true);
    assert_eq!(receipt["checks"]["cpu_linear"]["pass"], true);
    let prefix = &receipt["checks"]["scheduler_prefix_lookup"];
    assert_eq!(prefix["pass"], true);
    assert_eq!(prefix["matched_tokens"], 64);
}

#[test]
fn retired_commands_and_unsupported_controls_are_usage_errors() {
    for args in [
        &["bench"][..],
        &["verify", "--layers", "4"],
        &["verify", "--prompts", "8"],
        &["doctor", "--nope"],
    ] {
        let output = Command::new(env!("CARGO_BIN_EXE_ribn"))
            .args(args)
            .output()
            .unwrap();
        assert_eq!(output.status.code(), Some(2), "{args:?}");
        assert_eq!(output.stdout.len(), 0);
        assert_ne!(output.stderr.len(), 0);
    }
}
