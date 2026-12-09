//! 100% Rust CUDA kernels via `cutile-rs` plus the persistent on-disk cubin cache.
//!
//! Every [`GpuOpId`](ribn_core::GpuOps) kernel maps to one [`CutileKernelSpec`] descriptor.
//! Specs are backend-agnostic metadata: the cache key components (kernel name, `sm_arch`, CUDA
//! toolkit version, dtype tag, source hash) fully determine the compiled cubin stored in
//! [`CubinCache`], so stale or cross-variant cubins can never be loaded by accident.

pub mod cache;

pub use cache::{CubinCache, CubinCacheMetrics, CubinKey};

use ribn_core::DType;

/// Minimum supported NVIDIA compute capability (`sm_80`, Ampere) for Tier 1 production.
pub const MIN_SM_ARCH: u32 = 80;

/// One of the ~19 portable `GpuOps` kernels backed by a `cutile-rs` cubin.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum GpuOpId {
    Embed,
    NarrowCopy,
    RmsNorm,
    AddRmsNorm,
    ResidualAdd,
    Linear,
    Rope,
    KvScatter,
    SdpaPaged,
    RelPosBias,
    GdnStep,
    ShortConvStep,
    SiluMul,
    GeGlu,
    TopKRoute,
    MoeGroupedGemm,
    HostLookupGather,
    AllReduceSum,
    SampleGreedy,
}

impl GpuOpId {
    /// Stable kernel-name prefix shared by every `cutile` kernel.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::Embed => "embed",
            Self::NarrowCopy => "narrow_copy",
            Self::RmsNorm => "rms_norm",
            Self::AddRmsNorm => "add_rms_norm",
            Self::ResidualAdd => "residual_add",
            Self::Linear => "linear",
            Self::Rope => "rope",
            Self::KvScatter => "kv_scatter",
            Self::SdpaPaged => "sdpa_paged",
            Self::RelPosBias => "rel_pos_bias",
            Self::GdnStep => "gdn_step",
            Self::ShortConvStep => "short_conv_step",
            Self::SiluMul => "silu_mul",
            Self::GeGlu => "geglu",
            Self::TopKRoute => "top_k_route",
            Self::MoeGroupedGemm => "moe_grouped_gemm",
            Self::HostLookupGather => "host_lookup_gather",
            Self::AllReduceSum => "all_reduce_sum",
            Self::SampleGreedy => "sample_greedy",
        }
    }
}

/// Compile descriptor for one `cutile-rs` kernel variant.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CutileKernelSpec {
    /// Fully-qualified kernel name, e.g. `ribn_rms_norm_bf16`.
    pub kernel_name: &'static str,
    /// Portable op this cubin implements.
    pub op: GpuOpId,
    /// Element dtypes this variant is compiled for.
    pub dtypes: &'static [DType],
    /// Minimum `sm_arch` the cubin targets.
    pub min_sm_arch: u32,
}

impl CutileKernelSpec {
    /// Build the deterministic cubin cache key for one target/toolchain/source combination.
    #[must_use]
    pub fn cubin_key(
        &self,
        sm_arch: u32,
        cuda_version: &str,
        dtype_tag: &str,
        source_hash: u64,
    ) -> CubinKey {
        CubinKey::new(
            self.kernel_name,
            sm_arch.max(self.min_sm_arch),
            cuda_version,
            dtype_tag,
            source_hash,
        )
    }
}

/// The ~19 `GpuOps` kernels shipped as `cutile-rs` cubins in Milestone 1.
pub const CUTILE_KERNEL_SPECS: &[CutileKernelSpec] = &[
    CutileKernelSpec {
        kernel_name: "ribn_embed",
        op: GpuOpId::Embed,
        dtypes: &[DType::Bf16, DType::Fp16, DType::Fp32],
        min_sm_arch: MIN_SM_ARCH,
    },
    CutileKernelSpec {
        kernel_name: "ribn_narrow_copy",
        op: GpuOpId::NarrowCopy,
        dtypes: &[DType::Bf16, DType::Fp32],
        min_sm_arch: MIN_SM_ARCH,
    },
    CutileKernelSpec {
        kernel_name: "ribn_rms_norm",
        op: GpuOpId::RmsNorm,
        dtypes: &[DType::Bf16, DType::Fp16, DType::Fp32],
        min_sm_arch: MIN_SM_ARCH,
    },
    CutileKernelSpec {
        kernel_name: "ribn_add_rms_norm",
        op: GpuOpId::AddRmsNorm,
        dtypes: &[DType::Bf16, DType::Fp16, DType::Fp32],
        min_sm_arch: MIN_SM_ARCH,
    },
    CutileKernelSpec {
        kernel_name: "ribn_residual_add",
        op: GpuOpId::ResidualAdd,
        dtypes: &[DType::Bf16, DType::Fp32],
        min_sm_arch: MIN_SM_ARCH,
    },
    CutileKernelSpec {
        kernel_name: "ribn_linear",
        op: GpuOpId::Linear,
        dtypes: &[DType::Bf16, DType::Fp16, DType::Fp32, DType::Fp8E4M3],
        min_sm_arch: MIN_SM_ARCH,
    },
    CutileKernelSpec {
        kernel_name: "ribn_rope",
        op: GpuOpId::Rope,
        dtypes: &[DType::Bf16, DType::Fp16, DType::Fp32],
        min_sm_arch: MIN_SM_ARCH,
    },
    CutileKernelSpec {
        kernel_name: "ribn_kv_scatter",
        op: GpuOpId::KvScatter,
        dtypes: &[DType::Bf16, DType::Fp16, DType::Fp8E4M3, DType::Fp8E5M2],
        min_sm_arch: MIN_SM_ARCH,
    },
    CutileKernelSpec {
        kernel_name: "ribn_sdpa_paged",
        op: GpuOpId::SdpaPaged,
        dtypes: &[DType::Bf16, DType::Fp16, DType::Fp8E4M3],
        min_sm_arch: MIN_SM_ARCH,
    },
    CutileKernelSpec {
        kernel_name: "ribn_rel_pos_bias",
        op: GpuOpId::RelPosBias,
        dtypes: &[DType::Fp32],
        min_sm_arch: MIN_SM_ARCH,
    },
    CutileKernelSpec {
        kernel_name: "ribn_gdn_step",
        op: GpuOpId::GdnStep,
        dtypes: &[DType::Bf16, DType::Fp32],
        min_sm_arch: MIN_SM_ARCH,
    },
    CutileKernelSpec {
        kernel_name: "ribn_short_conv_step",
        op: GpuOpId::ShortConvStep,
        dtypes: &[DType::Bf16, DType::Fp16],
        min_sm_arch: MIN_SM_ARCH,
    },
    CutileKernelSpec {
        kernel_name: "ribn_silu_mul",
        op: GpuOpId::SiluMul,
        dtypes: &[DType::Bf16, DType::Fp16, DType::Fp32],
        min_sm_arch: MIN_SM_ARCH,
    },
    CutileKernelSpec {
        kernel_name: "ribn_geglu",
        op: GpuOpId::GeGlu,
        dtypes: &[DType::Bf16, DType::Fp16, DType::Fp32],
        min_sm_arch: MIN_SM_ARCH,
    },
    CutileKernelSpec {
        kernel_name: "ribn_top_k_route",
        op: GpuOpId::TopKRoute,
        dtypes: &[DType::Fp32],
        min_sm_arch: MIN_SM_ARCH,
    },
    CutileKernelSpec {
        kernel_name: "ribn_moe_grouped_gemm",
        op: GpuOpId::MoeGroupedGemm,
        dtypes: &[DType::Bf16, DType::Fp16, DType::Fp32, DType::Fp8E4M3],
        min_sm_arch: MIN_SM_ARCH,
    },
    CutileKernelSpec {
        kernel_name: "ribn_host_lookup_gather",
        op: GpuOpId::HostLookupGather,
        dtypes: &[DType::Bf16, DType::Fp16],
        min_sm_arch: MIN_SM_ARCH,
    },
    CutileKernelSpec {
        kernel_name: "ribn_all_reduce_sum",
        op: GpuOpId::AllReduceSum,
        dtypes: &[DType::Bf16, DType::Fp32],
        min_sm_arch: MIN_SM_ARCH,
    },
    CutileKernelSpec {
        kernel_name: "ribn_sample_greedy",
        op: GpuOpId::SampleGreedy,
        dtypes: &[DType::Fp32],
        min_sm_arch: MIN_SM_ARCH,
    },
];
