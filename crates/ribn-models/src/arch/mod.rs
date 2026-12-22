//! Built-in model architectures.
//!
//! Each architecture owns its configuration parsing, declared [`ribn_core::StateLayout`], and
//! composition of [`crate::layers`] primitives; nothing model-family specific leaks into
//! `ribn-core`, the scheduler, or the serving adapter.

pub mod gemma4;
mod gguf;
pub mod glimmer;
pub mod qwen4;

pub use gemma4::{
    AttentionKind, DEFAULT_KV_BLOCK_TOKENS, DEFAULT_MAX_POSITION_EMBEDDINGS, Gemma4Architecture,
    Gemma4Config, Gemma4Instance, Gemma4LayerSpec, HiddenActivation, TEXT_PREFIX, expected_tensors,
};
