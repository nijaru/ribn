//! Execution primitives that are intentionally independent of inference policy.
//!
//! Shared byte-pool accounting, readiness notifications, parameter versions and
//! scalar/weight metadata and bounded F32 tensor streams. Physical storage and execution
//! policy remain with their owners.

mod kv_pool;
mod parameter;
mod pool;
mod readiness;
mod weights;

pub use kv_pool::{BlockPoolError, PagedBlockPool, PrefixCacheStats};
pub use parameter::{ParameterVersion, ScalarType};
pub use pool::{AllocationId, BytePool, PoolLease, ReserveError};
pub use readiness::{Readiness, ReadinessWait};
pub use weights::{F32BlockStream, WeightSpecError, WeightTensorSpec};
