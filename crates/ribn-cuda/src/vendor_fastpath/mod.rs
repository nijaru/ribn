//! Optional zero-C++-build `dlopen` vendor fast paths (cuBLASLt / cuDNN-FA4 / CUTLASS `MoE`).
//!
//! Per Section 5 of the handoff spec, vendor fast paths are **disabled by default**. Each path
//! is opt-in and only justified when profiling shows a `> 10%` gap versus `vLLM`/`SGLang` on the
//! target hardware. This module carries the policy and the `dlopen` descriptors (library name +
//! entry points); the actual `dlopen` resolution happens behind the `cuda` feature in Milestone 2
//! so the default build stays zero-CUDA-SDK and `unsafe`-free.

use ribn_core::{Result, RibnError};

/// Profiled-gap threshold (percent) above which a vendor fast path may be enabled.
pub const PROFILED_GAP_THRESHOLD_PERCENT: f32 = 10.0;

/// One of the three vendor fast-path backends.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum VendorFastPathKind {
    /// `cuBLASLt` for compute-bound dense GEMMs and grouped `MoE` GEMMs.
    CuBlasLt,
    /// `cuDNN` FlashAttention-4 backend for paged prefill/decode attention.
    CuDnnFa4,
    /// CUTLASS grouped-GEMM kernels for `MoE` expert execution.
    CutlassMoe,
}

impl VendorFastPathKind {
    /// Stable identifier used in policy decisions and diagnostics.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::CuBlasLt => "cublaslt",
            Self::CuDnnFa4 => "cudnn_fa4",
            Self::CutlassMoe => "cutlass_moe",
        }
    }
}

/// `dlopen` descriptor for one vendor fast path.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VendorFastPathDescriptor {
    pub kind: VendorFastPathKind,
    /// Shared object passed to `dlopen` (resolved from the system loader path at runtime).
    pub library: &'static str,
    /// Symbol entry points this fast path binds through `dlsym`.
    pub entry_points: &'static [&'static str],
    /// Profiling justification requirement (Section 5).
    pub rationale: &'static str,
}

/// Descriptors for every supported vendor fast path.
pub const VENDOR_FAST_PATH_DESCRIPTORS: &[VendorFastPathDescriptor] = &[
    VendorFastPathDescriptor {
        kind: VendorFastPathKind::CuBlasLt,
        library: "libcublasLt.so.13",
        entry_points: &["cublasLtCreate", "cublasLtMatmul"],
        rationale: "dense and grouped GEMM gap > 10% vs vLLM/SGLang",
    },
    VendorFastPathDescriptor {
        kind: VendorFastPathKind::CuDnnFa4,
        library: "libcudnn.so.9",
        entry_points: &["cudnnFrontendCreate", "cudnnFrontendExecute"],
        rationale: "paged attention gap > 10% vs vLLM/SGLang",
    },
    VendorFastPathDescriptor {
        kind: VendorFastPathKind::CutlassMoe,
        library: "libribn_cutlass_moe.so",
        entry_points: &["ribn_cutlass_moe_grouped_gemm"],
        rationale: "MoE grouped GEMM gap > 10% vs vLLM/SGLang",
    },
];

/// Enablement policy for vendor fast paths: default disabled, explicit opt-in only, and each
/// enablement justified by a profiled gap strictly above [`PROFILED_GAP_THRESHOLD_PERCENT`].
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct VendorFastPathPolicy {
    enabled: Vec<VendorFastPathKind>,
}

impl VendorFastPathPolicy {
    /// Policy with every fast path disabled (the Section 5 default).
    #[must_use]
    pub fn new_disabled() -> Self {
        Self::default()
    }

    /// Opt-in builder: enable one fast path without a profiling check (explicit operator choice).
    #[must_use]
    pub fn with_enabled(mut self, kind: VendorFastPathKind) -> Self {
        if !self.enabled.contains(&kind) {
            self.enabled.push(kind);
        }
        self
    }

    /// Whether `kind` is enabled by this policy.
    #[must_use]
    pub fn is_enabled(&self, kind: VendorFastPathKind) -> bool {
        self.enabled.contains(&kind)
    }

    /// Enabled fast paths, in policy order.
    #[must_use]
    pub fn enabled(&self) -> &[VendorFastPathKind] {
        &self.enabled
    }

    /// Enable `kind` only when profiling measured a gap strictly above the threshold.
    ///
    /// # Errors
    /// Returns `InvalidConfig` when the measured gap does not exceed
    /// [`PROFILED_GAP_THRESHOLD_PERCENT`], so unjustified fast paths can never be enabled.
    pub fn enable_if_profiled_gap(
        &mut self,
        kind: VendorFastPathKind,
        gap_percent: f32,
    ) -> Result<()> {
        if gap_percent.is_nan() || gap_percent <= PROFILED_GAP_THRESHOLD_PERCENT {
            return Err(RibnError::InvalidConfig(format!(
                "vendor fast path '{}' requires a profiled gap > {PROFILED_GAP_THRESHOLD_PERCENT}% vs vLLM/SGLang, measured {gap_percent}%",
                kind.name()
            )));
        }
        if !self.enabled.contains(&kind) {
            self.enabled.push(kind);
        }
        Ok(())
    }

    /// Look up the `dlopen` descriptor for `kind`.
    ///
    /// # Errors
    /// Returns `NotFound` for unknown kinds (none today; reserved for future paths).
    pub fn descriptor(
        &self,
        kind: VendorFastPathKind,
    ) -> Result<&'static VendorFastPathDescriptor> {
        VENDOR_FAST_PATH_DESCRIPTORS
            .iter()
            .find(|desc| desc.kind == kind)
            .ok_or_else(|| {
                RibnError::NotFound(format!(
                    "no vendor fast-path descriptor for '{}'",
                    kind.name()
                ))
            })
    }

    /// Resolve the runtime binding target for `kind`, enforcing policy and CUDA availability.
    ///
    /// # Errors
    /// Returns `Execution` when the path is disabled by policy or when the `cuda` feature /
    /// CUDA runtime is unavailable on this host (the default zero-SDK build).
    pub fn resolve(
        &self,
        kind: VendorFastPathKind,
        cuda_available: bool,
    ) -> Result<&'static VendorFastPathDescriptor> {
        let descriptor = self.descriptor(kind)?;
        if !self.is_enabled(kind) {
            return Err(RibnError::Execution(format!(
                "vendor fast path '{}' is disabled by policy (default disabled; opt in only with a profiled gap > {PROFILED_GAP_THRESHOLD_PERCENT}%)",
                kind.name()
            )));
        }
        if !cuda_available {
            return Err(RibnError::Execution(format!(
                "vendor fast path '{}' requires the CUDA runtime (`cuda` feature, Linux `sm_80`+, CUDA 13.3+)",
                kind.name()
            )));
        }
        Ok(descriptor)
    }
}
