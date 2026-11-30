use std::process::ExitCode;

use clap::Parser;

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

fn main() -> ExitCode {
    let result = match cli::Cli::parse().command {
        cli::Command::Inspect(args) => inspect::run(args),
        cli::Command::Run(args) => run_prepared(args),
        cli::Command::Serve(args) => serve_prepared(args),
    };
    if let Err(error) = result {
        eprintln!("ribn: {error}");
        return ExitCode::FAILURE;
    }
    ExitCode::SUCCESS
}

#[cfg(any(feature = "cuda", all(feature = "metal", target_os = "macos")))]
use {run::run as run_prepared, serve::run as serve_prepared};

#[cfg(not(any(feature = "cuda", all(feature = "metal", target_os = "macos"))))]
fn serve_prepared(_args: cli::ServeArgs) -> Result<(), String> {
    Err(
        "this build cannot serve models; rebuild with --features metal or --features cuda"
            .to_owned(),
    )
}

#[cfg(not(any(feature = "cuda", all(feature = "metal", target_os = "macos"))))]
fn run_prepared(_args: cli::RunArgs) -> Result<(), String> {
    Err("this build cannot run models; rebuild with --features metal or --features cuda".to_owned())
}
