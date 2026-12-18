#![forbid(unsafe_code)]

//! HTTP adapters for [`ribn_engine::ServingEngine`]: wire protocols, connection
//! lifetimes, metrics and graceful drain. The engine does not depend on HTTP.

use ribn_engine as engine;

pub mod api;
pub mod router;

pub use api::AppState;
pub use router::{build_router, serve_tcp};
