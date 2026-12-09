#![forbid(unsafe_code)]

//! Bounded HTTP serving adapter (OpenAI/Anthropic APIs, Prometheus metrics, graceful drain).
//!
//! The crate is intentionally thin: a single-worker [`engine::ServingEngine`] owns the
//! `ribn-core` [`Scheduler`] and [`ModelRunner`], while [`api`] and [`router`] translate the
//! wire protocols onto engine requests and stream engine events back to clients.

pub mod api;
pub mod engine;
pub mod router;

pub use api::AppState;
pub use engine::{
    ArenaStats, DrainReport, EngineOptions, EngineRequest, MetricsSnapshot, RequestGuard,
    RequestStream, ServerMetrics, ServingEngine, StreamEvent,
};
pub use router::{build_router, serve_tcp};
