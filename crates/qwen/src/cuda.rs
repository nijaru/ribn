use std::path::PathBuf;

use ribn::{
    Admission, BatchItem, ExecutionError, ExecutorInfo, GenerationExecutor, RequestId, SequenceId,
    SettledModelWork, StepCompletion, SubmissionId, TokenRequest,
};

use crate::execution::{QwenExecution, model_error};
use crate::loading::{self, Backend, MemoryReport, QwenLoadOptions};

/// Experimental prepared Qwen GGUF/CUDA text implementation.
///
/// The existing CUDA kernels are reused, but integration with the new scheduler
/// still requires hardware qualification. This is not an automatically qualified
/// execution variant, a generic model loader, or a multimodal implementation.
pub struct QwenCuda {
    info: ExecutorInfo,
    memory: MemoryReport,
    execution: Option<QwenExecution<Backend>>,
    settled_work: SettledModelWork,
}

impl QwenCuda {
    /// Load one source's weights and tokenizer, prepare kernels, and reserve
    /// logical sequence capacity. The processor and executor are returned together
    /// so frontends do not reopen a pathname to assemble a different snapshot.
    ///
    /// # Errors
    /// Reports unsupported artifacts, invalid options, memory budget failure,
    /// or CUDA preparation errors before an engine can accept requests.
    pub fn load_gguf(
        path: impl Into<PathBuf>,
        options: QwenLoadOptions,
    ) -> Result<(Self, engine_gguf::GgufTokenizer), ExecutionError> {
        let (execution, memory, tokenizer) = loading::load(path.into(), options)?;
        Ok((
            Self {
                info: execution.info().clone(),
                execution: Some(execution),
                settled_work: SettledModelWork::default(),
                memory,
            },
            tokenizer,
        ))
    }

    #[must_use]
    pub const fn memory_report(&self) -> MemoryReport {
        self.memory
    }

    /// Observe future CUDA serving enqueue decisions without retaining the device
    /// owner. Opt-in; counters are not device timings or logical output usage.
    ///
    /// # Errors
    /// Returns an error if the device owner is unavailable.
    pub fn observe_dispatch(&mut self) -> Result<engine_nvidia::DispatchObserver, ExecutionError> {
        Ok(self
            .execution()?
            .backend
            .dispatcher_mut()
            .observe_dispatch())
    }

    fn execution(&mut self) -> Result<&mut QwenExecution<Backend>, ExecutionError> {
        self.execution
            .as_mut()
            .ok_or_else(|| ExecutionError::new("Qwen device owner is unavailable"))
    }
}

impl GenerationExecutor for QwenCuda {
    fn info(&self) -> &ExecutorInfo {
        &self.info
    }
    fn settled_model_work(&self) -> Option<SettledModelWork> {
        Some(self.settled_work)
    }
    fn admit(
        &mut self,
        _request_id: RequestId,
        id: SequenceId,
        request: &TokenRequest,
    ) -> Result<Admission, ExecutionError> {
        self.execution()?.admit(id, request)
    }
    fn prepare(&mut self, batch: &[BatchItem]) -> Result<ribn::BatchPreparation, ExecutionError> {
        self.execution()?.prepare(batch)
    }
    fn abandon_preparation(&mut self) -> Result<(), ExecutionError> {
        self.execution()?.abandon_preparation();
        Ok(())
    }
    fn submit(&mut self, batch: &[BatchItem]) -> Result<SubmissionId, ExecutionError> {
        self.execution()?.submit(batch)
    }
    fn poll(&mut self, id: SubmissionId) -> Result<Option<Vec<StepCompletion>>, ExecutionError> {
        let execution = self.execution()?;
        let result = execution.poll(id)?;
        if result.is_some() {
            let work = execution.backend.dispatcher().last_settled_work();
            self.settled_work.accumulate(summarize(work));
        }
        Ok(result)
    }
    fn release(&mut self, id: SequenceId) -> Result<(), ExecutionError> {
        self.execution()?.release(id)
    }
    fn synchronize(&mut self) -> Result<(), ExecutionError> {
        let execution = self.execution()?;
        // The dispatcher owns both the stream barrier and quarantine settlement.
        // Synchronizing its stream alone cannot authorize failed-drain release.
        execution
            .backend
            .dispatcher_mut()
            .synchronize()
            .map_err(model_error)?;
        execution.drain_after_barrier()
    }
}

/// The dispatcher records full same-sequence chunks and packed tiles
/// separately; each prompt token outside a chunk ran a one-row forward.
fn summarize(work: engine_nvidia::DispatchWork) -> SettledModelWork {
    let mut result = SettledModelWork {
        submissions: 1,
        forwards: work.prefill_chunk_calls + work.prefill_tokens - work.prefill_chunk_tokens,
        prefill_tokens: work.prefill_tokens,
        shared_prefill_tokens: work.packed_prefill_tokens,
        ..SettledModelWork::default()
    };
    for (width, calls) in (1..).zip(work.decode_lane_calls.into_iter().skip(1)) {
        let tokens = width * calls;
        result.forwards += calls;
        result.decode_tokens += tokens;
        if width > 1 {
            result.shared_decode_tokens += tokens;
        }
    }
    result
}

#[cfg(test)]
#[test]
fn work_receipt_counts_forwards_not_logical_rows() {
    let mut work = engine_nvidia::DispatchWork {
        prefill_rows: 3,
        prefill_tokens: 19,
        prefill_chunk_calls: 1,
        prefill_chunk_tokens: 16,
        packed_prefill_tokens: 16,
        ..engine_nvidia::DispatchWork::default()
    };
    work.decode_lane_calls[1] = 2;
    work.decode_lane_calls[3] = 1;
    let settled = summarize(work);
    assert_eq!(
        settled,
        SettledModelWork {
            submissions: 1,
            forwards: 7,
            prefill_tokens: 19,
            decode_tokens: 5,
            shared_prefill_tokens: 16,
            shared_decode_tokens: 3,
        }
    );
}

impl Drop for QwenCuda {
    fn drop(&mut self) {
        if self.execution.is_some()
            && self.synchronize().is_err()
            && let Some(execution) = self.execution.take()
        {
            // No barrier proof: retain the single owner instead of releasing
            // allocations, pinned output, or streams still visible to the GPU.
            std::mem::forget(execution);
        }
    }
}
