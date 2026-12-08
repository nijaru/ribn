//! Single-process multi-threaded multi-GPU communicator (NCCL / `NVLink` P2P).
//!
//! Milestone 1 ships the `world_size == 1` no-op path: `CudaComm` behaves exactly like
//! [`ribn_core::LocalComm`] with zero collective traffic. Multi-GPU topologies (`TP = 2..8` and
//! `DP-Attn + EP`) are validated explicitly at construction but return a clear unimplemented
//! error until the Milestone 2 NCCL / `NVLink` P2P binding lands; the runner never silently
//! degrades a multi-rank plan to single-rank execution.

use ribn_core::{Comm, ParallelConfig, Result, RibnError};

/// Largest supported tensor-parallel degree for single-node multi-GPU (`TP = 2..8`).
pub const MAX_TP_SIZE: u32 = 8;

/// CUDA communicator over one OS thread per GPU rank.
///
/// `world_size == 1` is fully functional (all collectives are no-ops). `world_size > 1` fails
/// fast at construction with an explicit unimplemented error.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CudaComm {
    rank: u32,
    parallel: ParallelConfig,
}

impl CudaComm {
    /// Build the communicator for `rank` under `parallel`, validating the topology.
    ///
    /// # Errors
    /// - `InvalidConfig` for malformed topologies: non-power-of-two or `> MAX_TP_SIZE` tensor
    ///   parallelism, zero `dp_attn_size`/`ep_size`, expert parallelism without data-parallel
    ///   attention, or `rank >= world_size`.
    /// - `Execution` (unavailable) for any `world_size > 1` topology until the Milestone 2
    ///   NCCL / `NVLink` P2P binding lands.
    pub fn new(rank: u32, parallel: ParallelConfig) -> Result<Self> {
        validate_topology(rank, parallel)?;
        if parallel.world_size() > 1 {
            return Err(RibnError::Execution(format!(
                "CudaComm: multi-GPU topology (TP={}, DP-Attn={}, EP={}) is unavailable until the Milestone 2 NCCL / NVLink P2P communicator binding; Milestone 1 supports world_size == 1 only",
                parallel.tp_size, parallel.dp_attn_size, parallel.ep_size
            )));
        }
        Ok(Self { rank, parallel })
    }

    /// This rank's index within the topology.
    #[must_use]
    pub const fn rank(&self) -> u32 {
        self.rank
    }

    /// Total ranks in the topology.
    #[must_use]
    pub const fn world_size(&self) -> u32 {
        self.parallel.world_size()
    }
}

impl Comm for CudaComm {
    fn rank(&self) -> u32 {
        self.rank
    }

    fn world_size(&self) -> u32 {
        self.parallel.world_size()
    }

    fn all_reduce_sum_f32(&self, _buf: &mut [f32]) -> Result<()> {
        if self.parallel.world_size() == 1 {
            // Single-rank all-reduce is the identity; zero collective traffic.
            return Ok(());
        }
        Err(RibnError::Execution(
            "CudaComm::all_reduce_sum_f32: multi-GPU collectives are unavailable until the Milestone 2 NCCL binding".into(),
        ))
    }
}

/// Validate rank and parallel topology before any collective can be issued.
fn validate_topology(rank: u32, parallel: ParallelConfig) -> Result<()> {
    if parallel.tp_size == 0
        || !parallel.tp_size.is_power_of_two()
        || parallel.tp_size > MAX_TP_SIZE
    {
        return Err(RibnError::InvalidConfig(format!(
            "CudaComm: tp_size must be a power of two in 1..={MAX_TP_SIZE}, got {}",
            parallel.tp_size
        )));
    }
    if parallel.dp_attn_size == 0 {
        return Err(RibnError::InvalidConfig(
            "CudaComm: dp_attn_size must be >= 1".into(),
        ));
    }
    if parallel.ep_size == 0 {
        return Err(RibnError::InvalidConfig(
            "CudaComm: ep_size must be >= 1".into(),
        ));
    }
    if parallel.ep_size > 1 && parallel.dp_attn_size < 2 {
        return Err(RibnError::InvalidConfig(format!(
            "CudaComm: expert parallelism (EP={}) requires data-parallel attention (DP-Attn >= 2), got DP-Attn={}",
            parallel.ep_size, parallel.dp_attn_size
        )));
    }
    if rank >= parallel.world_size() {
        return Err(RibnError::InvalidConfig(format!(
            "CudaComm: rank {rank} out of range for world_size {}",
            parallel.world_size()
        )));
    }
    Ok(())
}
