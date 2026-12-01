use std::net::SocketAddr;
use std::num::{NonZeroU32, NonZeroU64, NonZeroUsize};
use std::path::PathBuf;

use clap::{Args, Parser, Subcommand, ValueEnum};

#[derive(Parser)]
#[command(
    about = "Run and serve local language models",
    arg_required_else_help = true
)]
pub(crate) struct Cli {
    #[command(subcommand)]
    pub(crate) command: Command,
}

#[derive(Subcommand)]
pub(crate) enum Command {
    /// Read GGUF metadata or estimate Gemma Metal memory without using a GPU.
    Inspect(InspectArgs),
    /// Run one prompt and stream the generated text.
    Run(RunArgs),
    /// Serve a model over local HTTP (loopback only).
    Serve(ServeArgs),
}

#[derive(Args)]
#[command(after_help = "Gemma package inspection requires a macOS build with --features metal.")]
pub(crate) struct InspectArgs {
    /// GGUF file or Gemma 4 package directory.
    #[arg(value_name = "MODEL")]
    pub(crate) model: PathBuf,
    #[command(flatten)]
    pub(crate) sequences: SequenceArgs,
    #[command(flatten)]
    pub(crate) layout: GemmaArgs,
}

#[derive(Args)]
#[command(after_help = "If neither --prompt nor --file is set, read the prompt from piped stdin.")]
pub(crate) struct RunArgs {
    /// Qwen GGUF file or Gemma 4 package directory.
    #[arg(value_name = "MODEL")]
    pub(crate) model: PathBuf,
    /// Prompt text.
    #[arg(long, value_name = "TEXT", conflicts_with = "file")]
    pub(crate) prompt: Option<String>,
    /// Read the prompt from a UTF-8 file.
    #[arg(long, value_name = "PATH")]
    pub(crate) file: Option<PathBuf>,
    /// Use plain completion instead of the model's chat template.
    #[arg(long)]
    pub(crate) raw: bool,
    /// Maximum number of tokens to generate.
    #[arg(long, value_name = "N", default_value = "32")]
    pub(crate) max_tokens: NonZeroU32,
    #[command(flatten)]
    pub(crate) load: LoadArgs,
}

#[derive(Args)]
pub(crate) struct ServeArgs {
    /// Qwen GGUF file or Gemma 4 package directory.
    #[arg(value_name = "MODEL")]
    pub(crate) model: PathBuf,
    /// Loopback address and port (default: 127.0.0.1:8000).
    #[arg(long, value_name = "IP:PORT")]
    pub(crate) bind: Option<SocketAddr>,
    /// Model name accepted in HTTP requests (default: ribn).
    #[arg(long, value_name = "NAME")]
    pub(crate) model_name: Option<String>,
    #[command(flatten)]
    pub(crate) load: LoadArgs,
    /// Maximum concurrent HTTP connections.
    #[arg(long, value_name = "N", help_heading = "HTTP limits")]
    pub(crate) max_connections: Option<NonZeroUsize>,
    /// Maximum concurrent generation requests, including body reads and response writes.
    #[arg(long, value_name = "N", help_heading = "HTTP limits")]
    pub(crate) max_requests: Option<NonZeroUsize>,
    /// Maximum bytes in a request body.
    #[arg(long, value_name = "BYTES", help_heading = "HTTP limits")]
    pub(crate) max_body_bytes: Option<NonZeroUsize>,
    /// Maximum bytes in a non-streaming response (at least 1024).
    #[arg(long, value_name = "BYTES", help_heading = "HTTP limits")]
    pub(crate) max_response_bytes: Option<NonZeroUsize>,
    /// Maximum output tokens per request.
    #[arg(long, value_name = "N", help_heading = "HTTP limits")]
    pub(crate) max_output_tokens: Option<NonZeroU32>,
    /// Total time allowed for each connection, including generation.
    #[arg(long, value_name = "SECONDS", help_heading = "HTTP limits")]
    pub(crate) connection_deadline_secs: Option<NonZeroU32>,
}

#[derive(Args)]
pub(crate) struct LoadArgs {
    /// CUDA device ordinal.
    #[arg(long, value_name = "N", help_heading = "Qwen GGUF options")]
    device: Option<u16>,
    /// Context capacity in tokens.
    #[arg(long, value_name = "TOKENS", help_heading = "Qwen GGUF options")]
    context_length: Option<NonZeroU32>,
    /// Opt into experimental 16-token CUDA prefill for Qwen GGUF.
    #[arg(long, help_heading = "Qwen GGUF options")]
    experimental_wide_prefill: bool,
    #[command(flatten)]
    sequences: SequenceArgs,
    #[command(flatten)]
    gemma: GemmaArgs,
}

#[derive(Args)]
pub(crate) struct SequenceArgs {
    /// Maximum active sequences (Qwen CUDA or native Gemma Metal; Metal: 1–16).
    #[arg(long, value_name = "N", help_heading = "Model limits")]
    pub(crate) max_sequences: Option<NonZeroUsize>,
}

#[derive(Args)]
pub(crate) struct GemmaArgs {
    /// Override package precision (q8/q4: Metal only).
    #[arg(long, value_name = "PRECISION", help_heading = "Gemma package options")]
    pub(crate) quantize: Option<Precision>,
    /// Size of the shared KV cache in 16-token blocks (Metal only).
    #[arg(long, value_name = "N", help_heading = "Gemma package options")]
    pub(crate) kv_blocks: Option<NonZeroU32>,
    /// Cap on requested GPU buffers, not peak memory (Metal only).
    #[arg(long, value_name = "BYTES", help_heading = "Gemma package options")]
    pub(crate) max_resident_bytes: Option<NonZeroU64>,
}

#[derive(Clone, Copy, ValueEnum)]
pub(crate) enum Precision {
    Bf16,
    Q8,
    Q4,
}

#[cfg(any(feature = "cuda", all(feature = "metal", target_os = "macos")))]
impl From<Precision> for ribn_text::WeightPrecision {
    fn from(precision: Precision) -> Self {
        match precision {
            Precision::Bf16 => Self::Bf16,
            Precision::Q8 => Self::Q8,
            Precision::Q4 => Self::Q4,
        }
    }
}

#[cfg(any(feature = "cuda", all(feature = "metal", target_os = "macos")))]
impl From<LoadArgs> for ribn_text::LocalModelOptions {
    fn from(args: LoadArgs) -> Self {
        Self {
            device: args.device,
            context_tokens: args.context_length.map(NonZeroU32::get),
            max_sequences: args.sequences.max_sequences.map(NonZeroUsize::get),
            experimental_wide_prefill: args.experimental_wide_prefill,
            quantize: args.gemma.quantize.map(Into::into),
            metal_kv_blocks: args.gemma.kv_blocks,
            max_resident_bytes: args.gemma.max_resident_bytes,
        }
    }
}
