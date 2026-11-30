use std::collections::HashSet;
use std::net::SocketAddr;
use std::path::PathBuf;

use ribn_text::LocalModelOptions;

use crate::cli::{parse_load, positive_u32};

#[derive(Debug)]
pub(crate) struct ServeOptions {
    pub model: PathBuf,
    pub load: LocalModelOptions,
    pub bind: SocketAddr,
    pub model_name: String,
    pub max_connections: Option<usize>,
    pub max_requests: Option<usize>,
    pub max_body_bytes: Option<usize>,
    pub max_response_bytes: Option<usize>,
    pub max_output_tokens: Option<u32>,
    pub deadline_secs: Option<u32>,
}

pub(crate) fn parse(arguments: &[String]) -> Result<ServeOptions, String> {
    let mut options = ServeOptions {
        model: PathBuf::new(),
        load: LocalModelOptions::default(),
        bind: "127.0.0.1:8000".parse().expect("constant loopback address"),
        model_name: "ribn".to_owned(),
        max_connections: None,
        max_requests: None,
        max_body_bytes: None,
        max_response_bytes: None,
        max_output_tokens: None,
        deadline_secs: None,
    };
    let mut model = None;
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
        let value = args
            .next()
            .ok_or_else(|| format!("missing value for {name}; see ribn serve --help"))?;
        match name.as_str() {
            "--bind" => {
                options.bind = value
                    .parse()
                    .map_err(|_| "--bind expects an IP address and port".to_owned())?;
                if !options.bind.ip().is_loopback() {
                    return Err("only loopback binding is supported".to_owned());
                }
            }
            "--model-name" => options.model_name.clone_from(value),
            "--max-connections" => {
                options.max_connections = Some(positive_u32(value, name)? as usize);
            }
            "--max-requests" => options.max_requests = Some(positive_u32(value, name)? as usize),
            "--max-body-bytes" => {
                let limit = positive_u32(value, name)? as usize;
                options.max_body_bytes = Some(limit);
            }
            "--max-response-bytes" => {
                options.max_response_bytes = Some(positive_u32(value, name)? as usize);
            }
            "--max-output-tokens" => options.max_output_tokens = Some(positive_u32(value, name)?),
            "--connection-deadline-secs" => {
                let seconds = positive_u32(value, name)?;
                options.deadline_secs = Some(seconds);
            }
            _ => {
                if !parse_load(&mut options.load, name, value)? {
                    return Err(format!(
                        "unknown serving option {name:?}; see ribn serve --help"
                    ));
                }
            }
        }
    }
    options.model = model.ok_or_else(|| "model is required; see ribn serve --help".to_owned())?;
    if options.model_name.is_empty() || options.model_name.len() > 256 {
        return Err("model name must contain 1..=256 bytes".to_owned());
    }
    Ok(options)
}

#[cfg(test)]
mod tests {
    use super::*;
    use ribn_text::WeightPrecision;

    fn args(values: &[&str]) -> Vec<String> {
        values.iter().map(|s| (*s).to_owned()).collect()
    }

    #[test]
    fn parses_serving_and_load_settings_separately() {
        let options = parse(&args(&[
            "model",
            "--bind",
            "[::1]:9000",
            "--max-requests",
            "8",
            "--model-name",
            "named",
            "--max-sequences",
            "2",
            "--device",
            "1",
            "--context-length",
            "512",
        ]))
        .unwrap();
        assert_eq!(options.model, PathBuf::from("model"));
        assert_eq!(options.bind.port(), 9000);
        assert_eq!(options.max_requests, Some(8));
        assert_eq!(options.model_name, "named");
        assert_eq!(
            options.load,
            LocalModelOptions {
                device: Some(1),
                context_tokens: Some(512),
                max_sequences: Some(2),
                ..LocalModelOptions::default()
            }
        );
        assert_eq!(
            parse(&args(&["pkg"])).unwrap().load,
            LocalModelOptions::default()
        );
        let capped = parse(&args(&[
            "pkg",
            "--max-resident-bytes",
            "4294967296",
            "--kv-blocks",
            "128",
        ]))
        .unwrap();
        assert_eq!(
            capped.load.metal_kv_blocks.map(std::num::NonZeroU32::get),
            Some(128)
        );
        assert_eq!(
            capped
                .load
                .max_resident_bytes
                .map(std::num::NonZeroU64::get),
            Some(4 << 30)
        );
        for (flag, expected) in [
            ("bf16", WeightPrecision::Bf16),
            ("q8", WeightPrecision::Q8),
            ("q4", WeightPrecision::Q4),
        ] {
            let options = parse(&args(&["pkg", "--quantize", flag])).unwrap();
            assert_eq!(options.load.quantize, Some(expected));
        }
    }

    #[test]
    fn rejects_unresolved_exposure_and_invalid_flags() {
        for values in [
            vec![],
            vec!["m", "--bind", "0.0.0.0:8000"],
            vec!["m", "--max-requests", "0"],
            vec!["m", "--device", "-1"],
            vec!["m", "--raw"],
            vec!["m", "other"],
            vec!["m", "--model-name", "a", "--model-name", "b"],
            vec!["pkg", "--quantize", "q3"],
            vec!["pkg", "--max-resident-bytes", "0"],
            vec!["pkg", "--kv-blocks", "0"],
            vec!["pkg", "--kv-blocks", "128", "--kv-blocks", "256"],
        ] {
            assert!(parse(&args(&values)).is_err(), "{values:?}");
        }
    }
}
