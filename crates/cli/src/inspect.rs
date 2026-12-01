//! Artifact inspection and host-only resident layout calculation.
use std::path::Path;

use engine_gguf::{GgufFile, MetadataValue};

use crate::cli::{GemmaArgs, InspectArgs};

#[allow(
    clippy::unnecessary_debug_formatting,
    reason = "escape untrusted path characters in terminal output"
)]
pub(crate) fn run(args: InspectArgs) -> Result<(), String> {
    let path = args.model;
    let kind = path
        .metadata()
        .map_err(|error| format!("could not open model {path:?}: {error}"))?;
    if kind.is_dir() {
        return describe_package(&path, &args.layout, args.sequences.max_sequences);
    }
    if !kind.is_file() {
        return Err("model must be a GGUF file or a Gemma package directory".into());
    }
    if args.sequences.max_sequences.is_some() {
        return Err("GGUF inspection does not plan sequence capacity".into());
    }
    if args.layout.quantize.is_some()
        || args.layout.kv_blocks.is_some()
        || args.layout.max_resident_bytes.is_some()
    {
        return Err("Gemma package options do not apply to GGUF files".into());
    }
    print!("{}", describe(&path)?);
    Ok(())
}

#[cfg(all(feature = "metal", target_os = "macos"))]
#[allow(
    clippy::unnecessary_debug_formatting,
    reason = "escape untrusted path characters in terminal output"
)]
fn describe_package(
    path: &Path,
    args: &GemmaArgs,
    max_sequences: Option<std::num::NonZeroUsize>,
) -> Result<(), String> {
    use crate::output::byte_size;

    // Plan without a cap so we can show the same layout even when it doesn't fit.
    let options = ribn_text::LocalModelOptions {
        max_sequences: max_sequences.map(std::num::NonZeroUsize::get),
        quantize: args.quantize.map(Into::into),
        metal_kv_blocks: args.kv_blocks,
        ..Default::default()
    };
    let plan = ribn_text::LocalModelLoad::resolve(path, options)
        .and_then(|load| load.plan_metal())
        .map_err(|error| error.to_string())?;
    let precision = format!("{:?}", plan.limits.quant).to_ascii_lowercase();
    println!(
        "artifact: {path:?}\nmodel: Gemma 4 (Metal, {precision})\nweights: {}\nKV cache: {} across {} blocks of 16 tokens\nactive sequences max: {}\nrequested GPU buffers: {}\nDoes not check free memory, peak usage, or whether the model runs.",
        byte_size(plan.weights_bytes),
        byte_size(plan.kv_bytes),
        plan.limits.num_kv_blocks,
        plan.limits.max_sequences,
        byte_size(plan.resident_bytes),
    );
    if let Some(cap) = args.max_resident_bytes {
        let cap = cap.get();
        let Some(headroom) = cap.checked_sub(plan.resident_bytes) else {
            return Err(format!(
                "layout exceeds the --max-resident-bytes cap of {} by {}",
                byte_size(cap),
                byte_size(plan.resident_bytes - cap),
            ));
        };
        println!(
            "cap: fits; {} remaining under {}",
            byte_size(headroom),
            byte_size(cap),
        );
    }
    Ok(())
}

#[cfg(not(all(feature = "metal", target_os = "macos")))]
fn describe_package(
    _path: &Path,
    _args: &GemmaArgs,
    _max_sequences: Option<std::num::NonZeroUsize>,
) -> Result<(), String> {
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
        "artifact: {path:?}\nformat: GGUF v{}\narchitecture: {architecture:?}\ntensors: {}\nModel compatibility not checked.\n",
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
        assert!(report.contains("Model compatibility not checked"));
        std::fs::remove_file(path).unwrap();
    }
}
