use std::io::Write;

use ribn_text::{
    FinishReason, GenerationOptions, LocalModelReport, TextEvent, TextInput, TextModel,
};

pub(crate) fn loaded(model: &TextModel, report: LocalModelReport) {
    let capacity = model.request_capacity();
    match report {
        LocalModelReport::Qwen {
            max_sequences,
            reserved_sequence_bytes,
            free_after_preparation_bytes,
        } => eprintln!(
            "loaded: {max_sequences} active sequences max; request capacity {capacity}; {} reserved for sequence state; {} GPU memory free",
            byte_size(reserved_sequence_bytes),
            byte_size(free_after_preparation_bytes),
        ),
        LocalModelReport::Gemma(report) => {
            if let Some(resident) = report.metal_residency {
                eprintln!(
                    "loaded: weights {}; requested GPU buffers {}; KV cache {} across {} blocks; {} active sequences max; request capacity {capacity}",
                    byte_size(report.model_bytes),
                    byte_size(resident.buffer_bytes),
                    byte_size(resident.kv_bytes),
                    resident.kv_blocks,
                    resident.max_sequences,
                );
            } else {
                eprintln!(
                    "loaded: weights {}; request capacity {capacity}",
                    byte_size(report.model_bytes),
                );
            }
        }
    }
}

pub(crate) fn byte_size(bytes: u64) -> String {
    let (unit, label) = if bytes >= 1 << 30 {
        (1 << 30, "GiB")
    } else if bytes >= 1 << 20 {
        (1 << 20, "MiB")
    } else if bytes == 1 {
        return "1 byte".to_owned();
    } else {
        return format!("{bytes} bytes");
    };
    let hundredths = (bytes / unit) * 100 + ((bytes % unit) * 100 + unit / 2) / unit;
    format!(
        "{}.{:02} {label} ({bytes} bytes)",
        hundredths / 100,
        hundredths % 100
    )
}

pub(crate) fn stream(
    model: &TextModel,
    input: TextInput,
    options: GenerationOptions,
    output: &mut impl Write,
) -> Result<(), String> {
    let events = model.stream_blocking(input, options).map_err(display)?;
    for event in events {
        match event.map_err(display)? {
            TextEvent::Delta { text, .. } => {
                output.write_all(text.as_bytes()).map_err(display)?;
                output.flush().map_err(display)?;
            }
            TextEvent::Finished { reason, .. } => {
                return match reason {
                    FinishReason::Length | FinishReason::Stop => Ok(()),
                    FinishReason::Cancelled => Err("generation was cancelled".to_owned()),
                    FinishReason::Failed(error) | FinishReason::InvalidRequest(error) => {
                        Err(display(error))
                    }
                };
            }
        }
    }
    Err("generation ended without a terminal event".to_owned())
}

pub(crate) fn display(error: impl std::fmt::Display) -> String {
    error.to_string()
}
