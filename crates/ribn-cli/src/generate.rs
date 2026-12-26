//! One literal, greedy completion. No listener or HTTP client.
use super::{CliError, next_value, parse_u32};

#[derive(Debug, Clone, PartialEq)]
pub(super) struct Args {
    model: String,
    ple: Option<String>,
    prompt: String,
    max_tokens: u32,
    json: bool,
}

pub(super) fn parse(args: &[String]) -> Result<Args, CliError> {
    let Some(model) = args
        .first()
        .filter(|s| !s.is_empty() && !s.starts_with('-'))
    else {
        return Err(CliError(
            "generate requires a Gemma directory, Glimmer GGUF or first Qwen4 shard".into(),
        ));
    };
    let (mut ple, mut prompt, mut max_tokens, mut json) = (None, None, None, false);
    let mut i = 1;
    while i < args.len() {
        let flag = args[i].as_str();
        match flag {
            "--json" if !json => {
                json = true;
                i += 1;
                continue;
            }
            "--ple-shard" if ple.is_none() => ple = Some(next_value(args, i, flag)?),
            "--prompt" if prompt.is_none() => prompt = Some(next_value(args, i, flag)?),
            "--max-tokens" if max_tokens.is_none() => {
                max_tokens = Some(parse_u32(flag, next_value(args, i, flag)?)?);
            }
            _ => {
                return Err(CliError(format!(
                    "unknown or repeated generate option '{flag}'"
                )));
            }
        }
        i += 2;
    }
    let max_tokens = max_tokens.unwrap_or(64);
    if ple == Some("") {
        return Err(CliError("empty --ple-shard".into()));
    }
    if max_tokens == 0 {
        return Err(CliError("--max-tokens must be positive".into()));
    }
    if (ple.is_some() || std::path::Path::new(model).is_file()) && max_tokens >= 2048 {
        return Err(CliError(
            "--max-tokens must be 1..=2047 (2048 including prompt)".into(),
        ));
    }
    Ok(Args {
        model: model.clone(),
        ple: ple.map(String::from),
        prompt: prompt
            .filter(|s| !s.is_empty())
            .ok_or_else(|| CliError("generate requires nonempty --prompt TEXT".into()))?
            .into(),
        max_tokens,
        json,
    })
}

#[cfg(not(any(target_os = "macos", all(target_os = "linux", feature = "cuda"))))]
pub(super) fn run(_: Args) -> Result<(), CliError> {
    Err(CliError(
        "generate requires macOS or Linux built with --features cuda".into(),
    ))
}

#[cfg(any(target_os = "macos", all(target_os = "linux", feature = "cuda")))]
pub(super) fn run(args: Args) -> Result<(), CliError> {
    let rt = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .map_err(|e| CliError(e.to_string()))?;
    let engine = if let Some(ple) = &args.ple {
        #[cfg(target_os = "macos")]
        return Err(CliError(format!(
            "packed Qwen4 (--ple-shard {ple}) requires Linux CUDA"
        )));
        #[cfg(target_os = "linux")]
        ribn_engine::Qwen4Options::default().load(&args.model, ple)?
    } else if std::path::Path::new(&args.model).is_file() {
        #[cfg(target_os = "macos")]
        return Err(CliError("packed Glimmer requires Linux CUDA".into()));
        #[cfg(target_os = "linux")]
        ribn_engine::GlimmerOptions::default().load(&args.model)?
    } else {
        ribn_engine::Gemma4Options::default().load(&args.model)?
    };
    rt.block_on(async {
        // Either exit drops the receiver before waiting for device teardown.
        let result = tokio::select! {
            result = complete(&engine, args, std::io::stdout().lock()) => result,
            signal = tokio::signal::ctrl_c() => Err(CliError(signal.map_or_else(|e|e.to_string(), |()|"interrupted".into()))),
        };
        engine.drain().await?;
        result
    })
}

#[cfg(any(target_os = "macos", all(target_os = "linux", feature = "cuda")))]
async fn complete(
    engine: &ribn_engine::ServingEngine,
    args: Args,
    mut out: impl std::io::Write,
) -> Result<(), CliError> {
    use ribn_engine::{FinishReason, StreamEvent};
    let mut stream = engine.generate(args.prompt, args.max_tokens).await?;
    let mut token_ids = Vec::new();
    let mut text = String::new();
    let io = |e: std::io::Error| CliError(format!("stdout: {e}"));
    while let Some(event) = stream.recv().await {
        match event {
            StreamEvent::Token {
                token_id,
                text: delta,
                ..
            } if args.json => {
                token_ids.extend(token_id);
                text.push_str(&delta);
            }
            StreamEvent::Token { text: delta, .. } => {
                out.write_all(delta.as_bytes()).map_err(io)?;
                out.flush().map_err(io)?;
            }
            StreamEvent::Finished {
                reason: FinishReason::Cancelled,
                ..
            } => return Err(CliError("generation cancelled".into())),
            StreamEvent::Finished {
                reason,
                prompt_tokens,
                completion_tokens,
                ..
            } => {
                if args.json {
                    let record = serde_json::json!({"text": text, "token_ids": token_ids,
                        "finish_reason": reason, "prompt_tokens": prompt_tokens,
                        "completion_tokens": completion_tokens});
                    writeln!(out, "{record}").map_err(io)?;
                }
                return Ok(());
            }
            StreamEvent::Failed { message } => return Err(CliError(message)),
        }
    }
    Err(CliError("generation ended without a finish reason".into()))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn directory_generation() {
        let args = ["dir", "--prompt", "hello", "--max-tokens", "2048"].map(str::to_owned);
        assert!(parse(&args).unwrap().ple.is_none());
    }
    #[test]
    fn literal_prompt_and_limits() {
        let args = [
            "first",
            "--ple-shard",
            "second",
            "--prompt",
            " <think> ",
            "--json",
        ]
        .map(str::to_owned);
        let parsed = parse(&args).unwrap();
        assert_eq!(parsed.prompt, " <think> ");
        assert_eq!(parsed.max_tokens, 64);
        assert!(parsed.json);
        assert!(parse(&args[..3]).is_err());
        for extra in ["--json", "--bind", "--max-tokens", "--prompt"] {
            let mut invalid = args.to_vec();
            invalid.push(extra.into());
            assert!(parse(&invalid).is_err());
        }
        for n in ["0", "2048", "-1", "abc"] {
            let mut invalid = args.to_vec();
            invalid.extend(["--max-tokens".into(), n.into()]);
            assert!(parse(&invalid).is_err());
        }
    }
}
