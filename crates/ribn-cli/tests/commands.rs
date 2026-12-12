use std::process::Command;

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
        assert!(output.stdout.is_empty());
        assert!(!output.stderr.is_empty());
    }
}
