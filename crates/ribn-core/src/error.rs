//! Error types for `ribn-core`.

use thiserror::Error;

/// Canonical result alias for `ribn-core`.
pub type Result<T> = std::result::Result<T, RibnError>;

/// Core runtime error variants.
#[derive(Debug, Error)]
pub enum RibnError {
    #[error("invalid configuration: {0}")]
    InvalidConfig(String),

    #[error("invalid argument: {0}")]
    InvalidArgument(String),

    #[error("out of memory: {0}")]
    OutOfMemory(String),

    #[error("capacity exceeded: {0}")]
    CapacityExceeded(String),

    #[error("resource not found: {0}")]
    NotFound(String),

    #[error("tensor format error: {0}")]
    TensorFormat(String),

    #[error("grammar error: {0}")]
    Grammar(String),

    #[error("text decoding error: {0}")]
    TextDecode(String),

    #[error("execution error: {0}")]
    Execution(String),

    #[error("request cancelled")]
    Cancelled,

    #[error("i/o error: {0}")]
    Io(#[from] std::io::Error),
}
