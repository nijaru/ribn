use std::process::{Command, Output};

fn run(args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_ribn"))
        .args(args)
        .output()
        .unwrap()
}

#[test]
fn help_works_before_and_after_the_model_path() {
    for command in ["inspect", "run", "serve"] {
        let before = run(&[command, "--help"]);
        let after = run(&[command, "missing model", "--help"]);
        assert!(before.status.success() && after.status.success());
        assert!(before.stderr.is_empty() && after.stderr.is_empty());
        assert_eq!(before.stdout, after.stdout);
        let help = String::from_utf8(before.stdout).unwrap();
        assert!(
            help.contains(&format!("ribn {command} [OPTIONS] <MODEL>")),
            "{help}"
        );
    }
}

#[test]
fn syntax_errors_identify_the_wrong_flag_or_conflict() {
    for (args, expected) in [
        (&["inspect", "--bogus"][..], "unexpected argument '--bogus'"),
        (
            &["run", "model", "--promtp"][..],
            "unexpected argument '--promtp'",
        ),
        (
            &["run", "model", "--prompt", "hi", "--file", "prompt.txt"][..],
            "cannot be used with",
        ),
    ] {
        let result = run(args);
        assert_eq!(result.status.code(), Some(2));
        assert!(result.stdout.is_empty());
        let error = String::from_utf8(result.stderr).unwrap();
        assert!(error.contains(expected), "{error}");
    }
}

#[test]
fn equals_syntax_allows_a_prompt_that_looks_like_a_flag() {
    let result = run(&["run", "missing model", "--prompt=--help"]);
    // The prompt parsed, and execution failed due to the missing model or backend.
    assert_eq!(result.status.code(), Some(1));
    assert!(result.stdout.is_empty());
    let error = String::from_utf8(result.stderr).unwrap();
    assert!(
        error.contains("missing model") || error.contains("this build cannot run"),
        "{error}"
    );
}

#[test]
fn inspect_reports_a_missing_artifact_even_with_layout_flags() {
    let result = run(&["inspect", "missing model", "--kv-blocks=8"]);
    assert_eq!(result.status.code(), Some(1));
    let error = String::from_utf8(result.stderr).unwrap();
    assert!(
        error.contains("could not open model \"missing model\""),
        "{error}"
    );
}
