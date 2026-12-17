//! Packed weights and native execution components for Qwen4 UD-IQ4_XS.
//! No serving registration or request admission.
use cudarc::driver::{CudaSlice, CudaStream, CudaView, DriverError};
use ribn_core::{Result, RibnError};
use ribn_models::arch::qwen4::shard::Shard;
use std::{collections::BTreeMap, ops::Range, sync::Arc};

mod block;
mod gemm;
pub use block::{Decoder, DecoderState, GdnPrefix, GroupState, HybridGroup, PrefixState};
const DENSE_CONTEXT: usize = 2048;
mod runner;
pub use runner::{ServingLanes, ServingPlan, ServingWeights};
mod routed;
pub use routed::{Moe, RoutedExperts, RoutedPhase};

const STAGING: usize = 8 * 1024 * 1024;

fn upload_error(err: DriverError) -> RibnError {
    let message = format!("Qwen4 CUDA: {err}");
    if err.0 == cudarc::driver::sys::CUresult::CUDA_ERROR_OUT_OF_MEMORY {
        RibnError::OutOfMemory(message)
    } else {
        RibnError::Execution(message)
    }
}

/// One allocation in GGUF byte order, with skipped tensors removed. Views
/// borrow the allocation; no second host copy or per-expert allocation.
pub struct PackedWeights {
    data: CudaSlice<u8>,
    tensors: BTreeMap<String, Range<usize>>,
}

impl PackedWeights {
    /// The caller supplies the weight-only allowance after accounting for
    /// non-weight allocations. Free device memory is not an admission grant.
    pub fn load(stream: &Arc<CudaStream>, shard: &mut Shard, allowance: usize) -> Result<Self> {
        let bytes = shard.base_weight_bytes();
        if bytes > allowance {
            return Err(RibnError::OutOfMemory(format!(
                "Qwen4 packed weights need {bytes} bytes, allowance {allowance}"
            )));
        }
        let mut data = stream.alloc_zeros::<u8>(bytes).map_err(upload_error)?;
        let mut tensors = BTreeMap::new();
        let mut staging = vec![0u8; STAGING];
        let mut cursor = 0;
        shard.visit_base_weights(|name, len, src| {
            let start = cursor;
            let end = start + len;
            while cursor < end {
                let n = (end - cursor).min(STAGING);
                let buf = &mut staging[..n];
                src.read_exact(buf)?;
                stream
                    .memcpy_htod(buf, &mut data.slice_mut(cursor..cursor + n))
                    .map_err(upload_error)?;
                // No staging reuse or publication before transfer completion.
                stream.synchronize().map_err(upload_error)?;
                cursor += n;
            }
            tensors.insert(name.to_owned(), start..end);
            Ok(())
        })?;
        debug_assert_eq!(cursor, bytes);
        Ok(Self { data, tensors })
    }

    /// Original encoded tensor, including its expert axis where present.
    pub fn tensor(&self, name: &str) -> Result<CudaView<'_, u8>> {
        let range = self
            .tensors
            .get(name)
            .ok_or_else(|| RibnError::NotFound(format!("no resident Qwen4 tensor: {name}")))?;
        Ok(self.data.slice(range.clone()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use cudarc::driver::CudaContext;
    use std::time::Instant;

    fn memory(ctx: &CudaContext, phase: &str) {
        let (free, total) = ctx.mem_get_info().unwrap();
        let status = std::fs::read_to_string("/proc/self/status").unwrap();
        let peak = status
            .lines()
            .find(|line| line.starts_with("VmHWM:"))
            .unwrap();
        eprintln!("{phase}: device free {free} of {total} bytes, host {peak}");
    }

    #[test]
    #[ignore = "requires verified UD-IQ4_XS first shard and a free CUDA device with >18.22 GiB"]
    fn resident_base() {
        const BYTES: usize = 17_448_304_640 + 2_113_450_496;
        let mut shard = Shard::open(std::env::var_os("RIBN_QWEN4_SHARD").unwrap()).unwrap();
        assert_eq!(shard.base_weight_bytes(), BYTES);
        let ctx = CudaContext::new(0).unwrap();
        let stream = ctx.new_stream().unwrap();
        memory(&ctx, "before");
        assert!(matches!(
            PackedWeights::load(&stream, &mut shard, BYTES - 1),
            Err(RibnError::OutOfMemory(_))
        ));
        let start = Instant::now();
        let weights = PackedWeights::load(&stream, &mut shard, BYTES).unwrap();
        eprintln!("uploaded {BYTES} bytes in {:?}", start.elapsed());
        memory(&ctx, "resident");
        assert_eq!(weights.tensors.len(), 880);
        assert!(weights.tensor("token_embd.weight").is_err());
        assert!(weights.tensor("blk.40.ffn_up_exps.weight").is_err());
        let mut expected = vec![0; STAGING];
        let mut got = vec![0; STAGING];
        let mut checked = 0;
        shard
            .visit_base_weights(|name, len, src| {
                let tensor = weights.tensor(name)?;
                assert_eq!(tensor.len(), len);
                for start in (0..len).step_by(STAGING) {
                    let n = STAGING.min(len - start);
                    src.read_exact(&mut expected[..n])?;
                    stream
                        .memcpy_dtoh(&tensor.slice(start..start + n), &mut got[..n])
                        .unwrap();
                    stream.synchronize().unwrap();
                    assert!(expected[..n] == got[..n], "{name} at {start}");
                    checked += n;
                }
                Ok(())
            })
            .unwrap();
        assert_eq!(checked, BYTES);

        // Independently address the extreme expert IDs through the CPU loader.
        for (layer, id) in [(0, 0), (39, 255)] {
            let expert = shard.expert(layer, Some(id)).unwrap();
            for (part, bytes) in [
                ("gate", expert.gate),
                ("up", expert.up),
                ("down", expert.down),
            ] {
                let bank = weights
                    .tensor(&format!("blk.{layer}.ffn_{part}_exps.weight"))
                    .unwrap();
                let offset = id * bytes.len();
                let slice = bank.slice(offset..offset + bytes.len());
                let actual = stream.clone_dtoh(&slice).unwrap();
                stream.synchronize().unwrap();
                assert!(actual == bytes, "layer {layer} expert {id} {part}");
            }
        }
        drop(weights);
        stream.synchronize().unwrap();
        memory(&ctx, "released");
    }
}
