use std::path::Path;
use std::sync::Arc;

use ribn_core::{Result, RibnError};
use ribn_cuda::qwen4::{ServingLanes, ServingWeights};
use ribn_models::arch::qwen4::shard::Checkpoint;

use crate::{EngineOptions, ServingEngine};

/// Packed Qwen4 on one CUDA device. History layout is fixed before loading.
pub struct Qwen4Options {
    pub model_name: String,
    pub max_requests: usize,
    pub max_output_tokens: Option<u32>,
    pub max_concurrency: usize,
    pub max_model_len: u32,
    /// Opt into prefix sharing within this trusted server only.
    pub prefix_checkpoint: Option<usize>,
}

impl Default for Qwen4Options {
    fn default() -> Self {
        Self {
            model_name: "qwen4-35b-a3b".into(),
            max_requests: 256,
            max_output_tokens: None,
            max_concurrency: 1,
            max_model_len: 2048,
            prefix_checkpoint: None,
        }
    }
}

impl Qwen4Options {
    /// Verify the ordered GGUF pair and synchronously start one execution owner.
    /// Call outside the async executor or on a blocking thread.
    pub fn load(self, model: impl AsRef<Path>, ple: impl AsRef<Path>) -> Result<ServingEngine> {
        let lanes = match self.max_concurrency {
            1 => ServingLanes::One,
            2 => ServingLanes::Two,
            _ => {
                return Err(RibnError::InvalidConfig(
                    "Qwen4 supports one or two lanes".into(),
                ));
            }
        };
        let plan = match self.max_model_len {
            2048 => lanes.dense(),
            2112 => lanes.indexed(),
            _ => {
                return Err(RibnError::InvalidConfig(
                    "Qwen4 context must be 2048 or 2112".into(),
                ));
            }
        };
        let plan = match self.prefix_checkpoint {
            Some(width) => plan.with_checkpoint(width)?,
            None => plan,
        };
        crate::validate_limits(self.max_requests, self.max_output_tokens)?;
        let (checkpoint, vocab) = Checkpoint::open(model.as_ref(), ple.as_ref())?;
        let options = EngineOptions {
            max_requests: self.max_requests,
            max_output_tokens: self.max_output_tokens,
            scheduler_config: plan.scheduler_config(),
            arena: plan.arena()?,
            tokenizer: Arc::new(vocab),
            grammar_factory: None,
            grammar_masks: None,
            model_name: self.model_name,
            // Checkpoint::open verifies the pinned pair.
            model_fingerprint: 0x9ac1_d6d2_0765_6af4,
        };
        let weights = plan.load(checkpoint, plan.device_bytes()?, plan.pinned_bytes()?)?;
        ServingEngine::with_local_runner(options, Arc::default(), weights, ServingWeights::bind)
    }
}
