use std::io::Write;

use ribn_text::{
    FinishReason, GenerationOptions, LocalModelReport, TextEvent, TextInput, TextModel,
};

pub(crate) fn ready(model: &TextModel, report: LocalModelReport) {
    let capacity = model.request_capacity();
    match report {
        LocalModelReport::Qwen {
            max_sequences,
            reserved_sequence_bytes,
            free_after_preparation_bytes,
        } => eprintln!(
            "ready: active sequence limit={max_sequences}; application request capacity={capacity}; sequence state reservation={reserved_sequence_bytes} bytes; device free after preparation={free_after_preparation_bytes} bytes"
        ),
        LocalModelReport::Gemma(report) => {
            if let Some(resident) = report.metal_residency {
                eprintln!(
                    "ready: application request capacity={capacity}; materialized weight bytes={}; resident buffer bytes={} (requested lengths, not peak memory); KV blocks={} (16 tokens each); KV bytes={}",
                    report.model_bytes,
                    resident.buffer_bytes,
                    resident.kv_blocks,
                    resident.kv_bytes
                );
            } else {
                eprintln!(
                    "ready: application request capacity={capacity}; materialized weight bytes={} (not resident or peak bytes)",
                    report.model_bytes
                );
            }
        }
    }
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
