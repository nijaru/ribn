#[cfg(any(feature = "cuda", all(feature = "metal", target_os = "macos"), test))]
mod cli;
#[cfg(any(feature = "cuda", all(feature = "metal", target_os = "macos"), test))]
mod input;
mod inspect;
#[cfg(any(feature = "cuda", all(feature = "metal", target_os = "macos")))]
mod output;
#[cfg(any(feature = "cuda", all(feature = "metal", target_os = "macos")))]
mod run;
#[cfg(any(feature = "cuda", all(feature = "metal", target_os = "macos")))]
mod serve;
#[cfg(any(feature = "cuda", all(feature = "metal", target_os = "macos"), test))]
mod serve_cli;

const USAGE: &str = "ribn <command>\n\ncommands:\n  inspect  inspect a GGUF artifact or plan a Gemma Metal layout without a GPU\n  run      stream one local text generation request\n  serve    serve a local model over bounded loopback completion/chat HTTP";
const RUN_USAGE: &str = "ribn run <model.gguf|package-dir> [--prompt <text> | --file <path>] [--raw] [--max-tokens <n>] [model options]";
const SERVE_USAGE: &str = "ribn serve <model.gguf|package-dir> [model options] [--bind <loopback-ip:port>] [--model-name <name>] [--max-connections <n>] [--max-requests <n>] [--max-body-bytes <n>] [--max-response-bytes <n>] [--max-output-tokens <n>] [--connection-deadline-secs <n>]";
const MODEL_OPTIONS: &str = "Model options:\n  Qwen GGUF (CUDA): --device <ordinal>, --context-length <n>, --max-sequences <n>\n  Gemma 4 package (Metal or CUDA): --quantize bf16|q8|q4 (q8/q4 require Metal)\n  Native Gemma Metal only: --kv-blocks <n> (16-token pages), --max-resident-bytes <n> (requested lengths, not peak memory)\nOmit --quantize to use the package's native precision.";

fn main() {
    let mut arguments = std::env::args().skip(1);
    let command = arguments.next();
    let rest = arguments.collect::<Vec<_>>();
    let help = matches!(rest.as_slice(), [help] if matches!(help.as_str(), "-h" | "--help"));
    let result = match command.as_deref() {
        None | Some("-h" | "--help") => {
            println!("{USAGE}");
            Ok(())
        }
        Some("inspect") => inspect::run(&rest),
        Some("run") if help => {
            println!(
                "{RUN_USAGE}\n\n{MODEL_OPTIONS}\n\nInput uses one user chat message unless --raw is set. If neither --prompt nor --file is given, piped stdin is used."
            );
            Ok(())
        }
        Some("serve") if help => {
            println!(
                "{SERVE_USAGE}\n\n{MODEL_OPTIONS}\n\nExperimental loopback HTTP server. Sampling support depends on the executor; see docs/serving.md."
            );
            Ok(())
        }
        Some("run") => run_prepared(&rest),
        Some("serve") => serve_prepared(&rest),
        Some(other) => Err(format!("unknown command {other:?}\n\n{USAGE}")),
    };
    if let Err(error) = result {
        eprintln!("ribn: {error}");
        std::process::exit(2);
    }
}

#[cfg(any(feature = "cuda", all(feature = "metal", target_os = "macos")))]
fn run_prepared(arguments: &[String]) -> Result<(), String> {
    run::run(arguments, RUN_USAGE)
}

#[cfg(any(feature = "cuda", all(feature = "metal", target_os = "macos")))]
fn serve_prepared(arguments: &[String]) -> Result<(), String> {
    serve::run(arguments)
}

#[cfg(not(any(feature = "cuda", all(feature = "metal", target_os = "macos"))))]
fn serve_prepared(_arguments: &[String]) -> Result<(), String> {
    Err("text serving requires --features metal on macOS or --features cuda".to_owned())
}

#[cfg(not(any(feature = "cuda", all(feature = "metal", target_os = "macos"))))]
fn run_prepared(_arguments: &[String]) -> Result<(), String> {
    Err("text inference requires --features metal on macOS or --features cuda".to_owned())
}
