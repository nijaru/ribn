use crate::{EngineOptions, ServingEngine};
use ribn_core::Result;
use ribn_cuda::glimmer::Runner;
use ribn_models::arch::glimmer::Checkpoint;
use std::{path::Path, sync::Arc};

/// Single-lane UD-Q4_K_XL generation. Preload weights with 18 GiB free; otherwise stream.
pub struct GlimmerOptions {
    pub model_name: String,
    pub max_requests: usize,
    pub max_output_tokens: Option<u32>,
}

impl Default for GlimmerOptions {
    fn default() -> Self {
        Self {
            model_name: "muse-glimmer-1.5-30b".into(),
            max_requests: 256,
            max_output_tokens: None,
        }
    }
}

impl GlimmerOptions {
    /// Verify the pinned file before publishing readiness. Call on a blocking thread.
    pub fn load(self, path: impl AsRef<Path>) -> Result<ServingEngine> {
        crate::validate_limits(self.max_requests, self.max_output_tokens)?;
        let (source, vocab) = Checkpoint::verified(path)?;
        let options = EngineOptions {
            max_requests: self.max_requests,
            max_output_tokens: self.max_output_tokens,
            scheduler_config: Runner::scheduler_config(),
            arena: Runner::arena()?,
            tokenizer: Arc::new(vocab),
            grammar_factory: None,
            grammar_masks: None,
            model_name: self.model_name,
            model_fingerprint: 0x638b_ff03_d01a_73b9,
        };
        ServingEngine::with_local_runner(options, Arc::default(), (), move |()| {
            Ok(Box::new(Runner::new(source)?))
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{FinishReason, StreamEvent};
    #[test]
    #[ignore = "requires an idle CUDA GPU and RIBN_GLIMMER_GGUF"]
    fn literal_generation() {
        let engine = GlimmerOptions::default()
            .load(std::env::var_os("RIBN_GLIMMER_GGUF").unwrap())
            .unwrap();
        tokio::runtime::Builder::new_current_thread()
            .build()
            .unwrap()
            .block_on(async {
                assert!(engine.generate("too long", 2048).await.is_err());
                assert!(
                    engine
                        .submit_chat(
                            vec![("assistant".into(), "hello".into())],
                            None,
                            crate::SamplingParams::default()
                        )
                        .await
                        .is_err()
                );
                let mut abandoned = engine.generate("Unrelated input", 8).await.unwrap();
                assert!(matches!(
                    abandoned.recv().await,
                    Some(StreamEvent::Token { .. })
                ));
                drop(abandoned);
                let mut response = engine
                    .generate("The capital of France is", 3)
                    .await
                    .unwrap();
                let mut ids = Vec::new();
                let mut text = String::new();
                loop {
                    match response.recv().await.unwrap() {
                        StreamEvent::Token {
                            token_id,
                            text: delta,
                            ..
                        } => {
                            ids.extend(token_id);
                            text.push_str(&delta);
                        }
                        StreamEvent::Finished {
                            reason: FinishReason::Length,
                            prompt_tokens: 6,
                            completion_tokens: 3,
                            ..
                        } => break,
                        event => panic!("unexpected Glimmer event: {event:?}"),
                    }
                }
                assert_eq!(ids, [13796, 26, 589]);
                assert_eq!(text, " Paris. The");
                let report = engine.drain().await.unwrap();
                assert_eq!(report.arena.free_pages, report.arena.total_pages);
                assert_eq!(report.cancelled_requests, 1);
                assert_eq!(report.completed_requests, 1);
            });
    }
}
