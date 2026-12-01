//! Model-neutral autoregressive token-generation runtime.
//!
//! An [`Engine`] schedules persistent sequences through one [`GenerationExecutor`].
//! Model implementations own their state layouts, resources, kernels, and
//! artifact adapters. None of those choices appears in the scheduling API.
//!
//! This crate is the current AR runtime, not Ribn's universal model-execution
//! contract. Encoder/pooling, iterative media, realtime/session, and future
//! execution regimes may use different runtimes above the shared foundation.
//! This remains a migration target, not a claim of GPU performance qualification.

mod config;
pub mod driver;
mod engine;
mod error;
mod executor;
mod output;
mod request;
mod sampling;
mod timing;

pub use config::{EngineConfig, PrefillScheduling, SchedulePolicy};
pub use engine::{Engine, EngineStatus, StepStatus};
pub use error::EngineError;
pub use executor::{
    Admission, BatchItem, BatchPreparation, ExecutionError, ExecutorInfo, GenerationExecutor,
    GenerationLimits, PreparedRow, SequenceId, SettledModelWork, StepCompletion, StepKind,
    SubmissionId,
};
pub use request::{
    Event, FinishReason, GenerationOptions, RequestId, Sampling, TokenRequest, Usage,
};
pub use ribn_foundation::{PrefixCacheStats, Readiness, ReadinessWait};
pub use sampling::{advance_rng_state, init_rng_state, sample_bf16_logits, sample_f32_logits};
pub use timing::{FirstOutputTiming, RequestTiming};
