//! Pure-Rust core runtime primitives for Ribn v2 (zero GPU SDKs).

pub mod cpu_ref;
pub mod dtype;
pub mod error;
pub mod grammar;
pub mod memory;
pub mod ops;
pub mod radix;
pub mod runner;
pub mod scheduler;
pub mod state;
pub mod text;
pub mod weights;

pub use cpu_ref::{CpuRefBackend, kl_divergence, log_softmax, max_top_k_logprob_diff};
pub use dtype::{DType, KvDtype, WeightFormat};
pub use error::{Result, RibnError};
pub use grammar::{
    CancellableGrammar, GrammarCancelHandle, GrammarFactory, GrammarMaskRegistry,
    apply_mask_to_logits, masked_greedy_argmax,
};
pub use memory::{
    BudgetGuard, DeviceBudget, FenceId, MemoryRegionId, PAGE_SIZE_64K, PAGE_SIZE_128K, PageArena,
    PageId,
};
pub use ops::{
    AttnMeta, BufferRef, DeviceSlice, DeviceTensor, GpuOps, MoeRoutingBuf, OpCapabilities,
    RecurrentMeta, RopeSpec, ScratchArena, ScratchSlice, TensorView, TensorViewMut, WeightView,
};
pub use radix::{InsertOutcome, PrefixMatch, PrefixNamespace, RadixCache, RadixNodeId};
pub use runner::{
    Comm, EmbeddingHandle, GrammarMaskHandle, InputSpan, LocalComm, ModelRunner, ParallelConfig,
    RankStepPlan, RequestTopLogprobs, SamplingParams, SeqStep, StepOutput, TokenLogprobs,
    logprob_of_token, sample_from_logits, sampling_uniform, top_logprobs_for_row,
};
pub use scheduler::{
    CapacityReport, FinishReason, RequestId, RequestSpec, Scheduler, SchedulerConfig, StepEvent,
};
pub use state::{
    IndexerPool, KvBlock, KvBlockPool, KvGroupId, KvGroupLayout, RecurrentPool, StateLayout,
    StateSlotId, StateSlotSpec,
};
pub use text::{
    MAX_STOP_BYTES, MAX_STOP_SEQUENCES, StopMatcher, TokenizerBridge, Utf8StreamDecoder,
};
pub use weights::{
    PackageConfinement, ResidencyClass, SafeTensorsProvider, StoredWeight, TensorMeta,
    TensorProvider, WeightStore,
};
