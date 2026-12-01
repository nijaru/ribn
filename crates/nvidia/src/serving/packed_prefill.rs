//! Exact-width prompt tiles. Scheduler rows keep their own state and result slots.
use super::{CudaQwen35ServingDispatcher, QueuedRows, ServingResources, validate_sampling};
use crate::decode::{CudaQwen35BatchDecode, PrefillInput};
use crate::dispatch_diagnostics::DispatchWork;
use crate::quantized::WIDE_PREFILL_MEMBERS;
use crate::state::CudaStateKey;
use engine_core::{
    BackendError, ExecutionPhase, ExecutionSegment, ExecutionTokenInput, InferenceStateSet,
};

pub(super) struct PackedPrefill {
    lane: CudaQwen35BatchDecode,
    capacity: u32,
}

/// Greedily fill one exact tile in offer order, beginning at the earliest
/// unassigned row. A miss assigns nothing; already scheduled rows never enter
/// the candidates. No row is split or padded to make it fit.
fn exact_tile(candidates: impl IntoIterator<Item = (usize, usize)>) -> Option<Vec<usize>> {
    let mut remaining = WIDE_PREFILL_MEMBERS;
    let mut indices = Vec::new();
    for (index, count) in candidates {
        if count == 0 || count >= WIDE_PREFILL_MEMBERS || count > remaining {
            continue;
        }
        indices.push(index);
        remaining -= count;
        if remaining == 0 {
            return Some(indices);
        }
    }
    None
}

impl PackedPrefill {
    pub(super) fn group(
        &self,
        segments: &[ExecutionSegment],
        states: &[InferenceStateSet],
        scheduled: &[bool],
        first: usize,
    ) -> Option<Vec<usize>> {
        let eligible = |index: usize| {
            let segment = &segments[index];
            let state = &states[index];
            let capacity = state.kv()?.spec().capacity_tokens();
            let count = usize::try_from(segment.token_count()).ok()?;
            let end = segment
                .state_position()
                .checked_add(segment.token_count())?;
            (segment.phase() == ExecutionPhase::Prefill
                && (1..WIDE_PREFILL_MEMBERS).contains(&count)
                && segment
                    .token_input()
                    .and_then(ExecutionTokenInput::prompt_slice)
                    .is_some()
                && capacity <= self.capacity
                && end <= capacity
                && state.token_position() == Some(segment.state_position()))
            .then_some((index, count))
        };
        let head = eligible(first)?;
        exact_tile(
            std::iter::once(head).chain(
                (first + 1..segments.len())
                    .filter(|&index| !scheduled[index])
                    .filter_map(eligible),
            ),
        )
    }
}

impl CudaQwen35ServingDispatcher {
    /// Prepare the experimental packed Warp lane up to the given physical KV
    /// capacity. It may share a model forward across independent prefill rows
    /// with exactly sixteen tokens total. Other lanes remain unchanged.
    ///
    /// # Errors
    /// Rejects zero capacity, unsupported model projection/recurrence modes,
    /// or a failed kernel/scratch preparation.
    pub fn with_packed_prefill(mut self, capacity: u32) -> Result<Self, BackendError> {
        if capacity == 0 {
            return Err(BackendError::Unsupported(
                "packed prefill requires positive KV capacity",
            ));
        }
        let resources = self.resources_mut();
        let mut lane =
            CudaQwen35BatchDecode::from_decode_prefill(&resources.executor, WIDE_PREFILL_MEMBERS)
                .map_err(execution_failed)?;
        lane.prepare_prefill_scores(capacity)
            .map_err(execution_failed)?;
        resources.packed_prefill = Some(PackedPrefill { lane, capacity });
        Ok(self)
    }

    pub(super) fn enqueue_packed_prefill(
        &mut self,
        indices: &[usize],
        segments: &[ExecutionSegment],
        states: &[InferenceStateSet],
        rows: &mut QueuedRows,
        work: Option<&mut DispatchWork>,
    ) -> Result<(), BackendError> {
        let mut keys = Vec::with_capacity(indices.len());
        for &index in indices {
            validate_sampling(&segments[index])?;
            let key = CudaStateKey::from_state_set(&states[index]);
            if keys.contains(&key) {
                return Err(BackendError::ExecutionFailed(
                    "packed prefill repeats a state".to_owned(),
                ));
            }
            keys.push(key);
        }
        for &index in indices {
            if segments[index].requests_sampling() {
                rows.outputs[index] = Some(self.lease_output()?);
            }
        }
        let ServingResources {
            executor,
            states: registry,
            packed_prefill,
            pinned_outputs,
            ..
        } = self.resources_mut();
        let lane = &mut packed_prefill
            .as_mut()
            .ok_or_else(|| {
                BackendError::ExecutionFailed("packed prefill lane was not prepared".to_owned())
            })?
            .lane;
        let mut members = Vec::with_capacity(indices.len());
        let result = (|| {
            for (&index, key) in indices.iter().zip(keys) {
                // Keep the key before materialization or enqueue can touch CUDA.
                rows.state_keys.push(key.clone());
                registry
                    .get_or_create(&states[index])
                    .map_err(execution_failed)?;
                let physical = registry.take(&key).ok_or_else(|| {
                    BackendError::ExecutionFailed(
                        "packed prefill state was not materialized".to_owned(),
                    )
                })?;
                members.push((key, physical));
            }
            let mut inputs = members
                .iter_mut()
                .zip(indices)
                .map(|((_, physical), &index)| {
                    let segment = &segments[index];
                    let tokens = segment
                        .token_input()
                        .and_then(ExecutionTokenInput::prompt_slice)
                        .ok_or_else(|| {
                            BackendError::ExecutionFailed(
                                "packed prefill lacks prompt input".to_owned(),
                            )
                        })?;
                    Ok(PrefillInput {
                        state: physical,
                        tokens,
                        position: segment.state_position(),
                    })
                })
                .collect::<Result<Vec<_>, BackendError>>()?;
            lane.prefill_packed(&mut inputs).map_err(execution_failed)?;
            let mut end_row = 0;
            for (input, &index) in inputs.into_iter().zip(indices) {
                end_row += input.tokens.len();
                if let Some(lease) = &rows.outputs[index] {
                    let pinned = pinned_outputs.get_mut(lease.index).ok_or_else(|| {
                        BackendError::ExecutionFailed(
                            "pinned Qwen output slot was out of range".to_owned(),
                        )
                    })?;
                    executor
                        .sample_prefill_chunk_row_into_pinned(lane, end_row - 1, pinned)
                        .map_err(execution_failed)?;
                }
                let end = input
                    .position
                    .checked_add(segments[index].token_count())
                    .ok_or_else(|| {
                        BackendError::ExecutionFailed("prefill position overflowed".to_owned())
                    })?;
                input.state.advance_to(end).map_err(execution_failed)?;
            }
            Ok(())
        })();
        // Preserve the physical owners even on partial launch; the outer fault
        // path owns all leases and waits for the same completion barrier.
        for (key, physical) in members {
            registry.reinsert(key, physical);
        }
        if result.is_ok()
            && let Some(work) = work
        {
            work.merge(DispatchWork::packed_prefill(indices.len(), lane.members()));
        }
        result
    }
}

fn execution_failed(error: impl std::fmt::Display) -> BackendError {
    BackendError::ExecutionFailed(error.to_string())
}

#[cfg(test)]
mod tests {
    use super::exact_tile;

    #[test]
    fn a_pack_is_exact_even_when_it_skips_an_incompatible_width() {
        assert_eq!(exact_tile([(0, 5), (1, 15), (3, 11)]), Some(vec![0, 3]));
        assert_eq!(exact_tile([(0, 2), (1, 5), (2, 9)]), Some(vec![0, 1, 2]));
        assert_eq!(exact_tile([(0, 16)]), None);
        assert_eq!(exact_tile([(0, 5), (1, 10)]), None);
    }
}
