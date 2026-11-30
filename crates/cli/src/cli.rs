use std::collections::HashSet;
use std::path::PathBuf;

use ribn_text::{LocalModelOptions, WeightPrecision};

#[derive(Debug)]
pub(crate) struct RunOptions {
    pub(crate) model: PathBuf,
    pub(crate) prompt: Option<String>,
    pub(crate) file: Option<PathBuf>,
    pub(crate) raw: bool,
    pub(crate) max_tokens: u32,
    pub(crate) load: LocalModelOptions,
}

pub(crate) fn parse(arguments: &[String], usage: &str) -> Result<RunOptions, String> {
    let mut model = None;
    let mut prompt = None;
    let mut file = None;
    let mut raw = false;
    let mut max_tokens = 32;
    let mut load = LocalModelOptions::default();
    let mut seen = HashSet::new();
    let mut args = arguments.iter();
    while let Some(name) = args.next() {
        if !name.starts_with('-') {
            if model.replace(PathBuf::from(name)).is_some() {
                return Err("model may be specified only once".to_owned());
            }
            continue;
        }
        if !seen.insert(name) {
            return Err(format!("duplicate option {name}"));
        }
        if name == "--raw" {
            raw = true;
            continue;
        }
        let value = args
            .next()
            .ok_or_else(|| format!("missing value for {name}; usage: {usage}"))?;
        match name.as_str() {
            "--model" => {
                if model.replace(PathBuf::from(value)).is_some() {
                    return Err("model may be specified only once".to_owned());
                }
            }
            "--prompt" => prompt = Some(value.clone()),
            "--file" => file = Some(PathBuf::from(value)),
            "--max-tokens" => max_tokens = positive_u32(value, name)?,
            other => {
                if !parse_load(&mut load, name, value)? {
                    return Err(format!("unknown run option {other:?}; usage: {usage}"));
                }
            }
        }
    }
    if prompt.is_some() && file.is_some() {
        return Err("--prompt and --file are mutually exclusive".to_owned());
    }
    Ok(RunOptions {
        model: model.ok_or_else(|| format!("model is required; usage: {usage}"))?,
        prompt,
        file,
        raw,
        max_tokens,
        load,
    })
}

/// Shared option syntax; the artifact loader decides which knobs apply.
pub(crate) fn parse_load(
    load: &mut LocalModelOptions,
    name: &str,
    value: &str,
) -> Result<bool, String> {
    match name {
        "--context-length" => load.context_tokens = Some(positive_u32(value, name)?),
        "--max-sequences" => load.max_sequences = Some(positive_u32(value, name)? as usize),
        "--device" => {
            load.device = Some(
                value
                    .parse::<u16>()
                    .map_err(|_| "--device expects a non-negative device ordinal".to_owned())?,
            );
        }
        "--kv-blocks" => {
            load.metal_kv_blocks = Some(
                value
                    .parse()
                    .map_err(|_| format!("{name} expects a positive block count fitting u32"))?,
            );
        }
        "--max-resident-bytes" => {
            load.max_resident_bytes = Some(
                value
                    .parse()
                    .map_err(|_| format!("{name} expects a positive byte count fitting u64"))?,
            );
        }
        "--quantize" => {
            load.quantize = Some(match value {
                "bf16" => WeightPrecision::Bf16,
                "q8" => WeightPrecision::Q8,
                "q4" => WeightPrecision::Q4,
                other => {
                    return Err(format!(
                        "--quantize expects bf16, q8, or q4 (got {other:?})"
                    ));
                }
            });
        }
        _ => return Ok(false),
    }
    Ok(true)
}

pub(crate) fn positive_u32(value: &str, option: &str) -> Result<u32, String> {
    let value = value
        .parse::<u32>()
        .map_err(|_| format!("{option} expects a positive integer"))?;
    if value == 0 {
        return Err(format!("{option} must be greater than zero"));
    }
    Ok(value)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn args(values: &[&str]) -> Vec<String> {
        values.iter().map(|value| (*value).to_owned()).collect()
    }

    #[test]
    fn parses_positional_model_and_explicit_raw_prompt() {
        let options = parse(
            &args(&["test.gguf", "--prompt", "--help", "--raw", "--device", "2"]),
            "usage",
        )
        .unwrap();
        assert_eq!(options.prompt.as_deref(), Some("--help"));
        assert_eq!(options.model, PathBuf::from("test.gguf"));
        assert!(options.raw);
        assert_eq!(options.max_tokens, 32);
        assert_eq!(options.load.context_tokens, None);
        assert_eq!(options.load.device, Some(2));
    }

    #[test]
    fn accepts_model_flag_and_leaves_artifact_options_explicit() {
        let options = parse(
            &args(&[
                "--model",
                "package",
                "--file",
                "prompt.txt",
                "--quantize",
                "q4",
                "--context-length",
                "8192",
                "--max-resident-bytes",
                "21474836480",
                "--kv-blocks",
                "128",
            ]),
            "usage",
        )
        .unwrap();
        assert_eq!(options.file, Some(PathBuf::from("prompt.txt")));
        // Compatibility is validated by the selected loader, not the parser.
        assert_eq!(options.load.context_tokens, Some(8192));
        assert_eq!(options.load.quantize, Some(WeightPrecision::Q4));
        assert_eq!(
            options.load.metal_kv_blocks.map(std::num::NonZeroU32::get),
            Some(128)
        );
        assert_eq!(
            options
                .load
                .max_resident_bytes
                .map(std::num::NonZeroU64::get),
            Some(20 << 30)
        );
    }

    #[test]
    fn rejects_conflicts_and_invalid_values() {
        for items in [
            vec![],
            vec!["--model"],
            vec!["a", "b"],
            vec!["a", "--model", "b"],
            vec!["m", "--prompt", "hi", "--file", "prompt.txt"],
            vec!["m", "--context-length", "8", "--context-length", "9"],
            vec!["m", "--max-tokens", "0"],
            vec!["m", "--context-length", "0"],
            vec!["m", "--device", "-1"],
            vec!["m", "--quantize", "q3"],
            vec!["m", "--max-resident-bytes"],
            vec!["m", "--max-resident-bytes", "0"],
            vec!["m", "--max-resident-bytes", "18446744073709551616"],
            vec!["m", "--kv-blocks", "0"],
            vec!["m", "--kv-blocks", "4294967296"],
            vec!["m", "--unknown", "1"],
        ] {
            assert!(parse(&args(&items), "usage").is_err(), "{items:?}");
        }
    }
}
