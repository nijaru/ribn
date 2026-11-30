//! Artifact inspection and host-only resident layout calculation.
use std::path::Path;

use engine_gguf::{GgufFile, MetadataValue};

const USAGE: &str = "ribn inspect <model.gguf|package-dir> [--quantize bf16|q8|q4] [--kv-blocks <n>] [--max-resident-bytes <n>]";

pub(crate) fn run(arguments: &[String]) -> Result<(), String> {
    match arguments {
        [help] if matches!(help.as_str(), "-h" | "--help") => {
            println!(
                "{USAGE}\nRead metadata without loading weights or initializing a GPU.\nThe layout options require a native Gemma package and a macOS Metal build."
            );
            Ok(())
        }
        [path, options @ ..] => {
            let path = Path::new(path);
            if path.is_dir() {
                return describe_package(path, options);
            }
            if !options.is_empty() {
                return Err(format!(
                    "layout options require a Gemma package directory; usage: {USAGE}"
                ));
            }
            print!("{}", describe(path)?);
            Ok(())
        }
        [] => Err(format!("expected an artifact path; usage: {USAGE}")),
    }
}

#[cfg(all(feature = "metal", target_os = "macos"))]
fn describe_package(path: &Path, arguments: &[String]) -> Result<(), String> {
    let mut options = ribn_text::LocalModelOptions::default();
    let mut seen = std::collections::HashSet::new();
    for pair in arguments.chunks(2) {
        let [flag, value] = pair else {
            return Err(format!("expected an option and value; usage: {USAGE}"));
        };
        if !matches!(
            flag.as_str(),
            "--quantize" | "--kv-blocks" | "--max-resident-bytes"
        ) {
            return Err(format!(
                "unknown inspection option {flag:?}; usage: {USAGE}"
            ));
        }
        if !seen.insert(flag) {
            return Err(format!("duplicate option {flag}"));
        }
        crate::cli::parse_load(&mut options, flag, value)?;
    }
    let plan = ribn_text::LocalModelLoad::resolve(path, options)
        .and_then(|load| load.plan_metal())
        .map_err(|error| error.to_string())?;
    println!(
        "architecture: Gemma 4\nlayout: native model-wide Metal ({:?})\nweight bytes: {}\nKV blocks: {} (16 tokens each)\nKV bytes: {}\nresident buffer bytes: {}\nexecution: not assessed; requested lengths only, not free or peak memory",
        plan.limits.quant,
        plan.weights_bytes,
        plan.limits.num_kv_blocks,
        plan.kv_bytes,
        plan.resident_bytes,
    );
    Ok(())
}

#[cfg(not(all(feature = "metal", target_os = "macos")))]
fn describe_package(_path: &Path, _arguments: &[String]) -> Result<(), String> {
    Err("Gemma package inspection requires a macOS build with --features metal".into())
}

#[allow(
    clippy::unnecessary_debug_formatting,
    reason = "escape untrusted path characters in terminal output"
)]
fn describe(path: &Path) -> Result<String, String> {
    let file = GgufFile::open(path).map_err(|error| error.to_string())?;
    let architecture = file
        .metadata("general.architecture")
        .and_then(MetadataValue::as_str)
        .unwrap_or("unspecified");
    Ok(format!(
        "artifact: {path:?}\nformat: GGUF v{}\narchitecture: {architecture:?}\ntensors: {}\nexecution: not assessed by metadata inspection\n",
        file.version(),
        file.tensor_count(),
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn inspection_accepts_unknown_model_architecture_without_a_gpu() {
        let path = std::env::temp_dir().join(format!("ribn-inspect-{}.gguf", std::process::id()));
        let mut bytes = b"GGUF".to_vec();
        bytes.extend(3_u32.to_le_bytes());
        bytes.extend(0_u64.to_le_bytes());
        bytes.extend(1_u64.to_le_bytes());
        let key = "general.architecture";
        bytes.extend((key.len() as u64).to_le_bytes());
        bytes.extend(key.as_bytes());
        bytes.extend(8_u32.to_le_bytes());
        let value = "new_model";
        bytes.extend((value.len() as u64).to_le_bytes());
        bytes.extend(value.as_bytes());
        bytes.resize(bytes.len().next_multiple_of(32), 0);
        std::fs::write(&path, bytes).unwrap();
        let report = describe(&path).unwrap();
        assert!(report.contains("architecture: \"new_model\""));
        assert!(report.contains("execution: not assessed"));
        std::fs::remove_file(path).unwrap();
    }

    #[test]
    fn inspection_requires_one_path() {
        assert!(run(&[]).is_err());
        assert!(run(&["a".into(), "b".into()]).is_err());
    }
}
