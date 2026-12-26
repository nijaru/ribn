//! Packed weights and native execution components for Qwen4 UD-IQ4_XS.
//! No serving registration or request admission.
use cudarc::driver::{CudaSlice, CudaStream, CudaView, DriverError, LaunchConfig, PushKernelArg};
use ribn_core::{Result, RibnError};
use ribn_models::arch::qwen4::shard::Shard;
use std::{collections::BTreeMap, ops::Range, sync::Arc};

mod block;
mod gemm;
mod wide;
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

fn iq4_bank(name: &str) -> bool {
    name.ends_with(".ffn_gate_exps.weight") || name.ends_with(".ffn_up_exps.weight")
}

fn down_bank(name: &str) -> bool {
    name.ends_with(".ffn_down_exps.weight")
}

/// One allocation, with GDN inputs and routed experts in CUDA tile order. Views
/// borrow the allocation; no second host copy or per-expert allocation.
pub struct PackedWeights {
    data: CudaSlice<u8>,
    tensors: BTreeMap<String, Range<usize>>,
}

impl PackedWeights {
    const ENCODED: usize = 19_561_755_136;
    const GDN_SOURCE: usize = 12288 * 8 * 176;
    const GDN_BYTES: usize = 12288 * 8 * 192;
    const STRIPE: usize = Self::GDN_SOURCE / 12;
    pub const RESIDENT_BYTES: usize = Self::ENCODED + 30 * (Self::GDN_BYTES - Self::GDN_SOURCE);
    /// Peak upload payload, including one temporary 1,024-channel stripe.
    pub const LOAD_BYTES: usize = Self::RESIDENT_BYTES + Self::STRIPE;

    /// The caller supplies the weight-only allowance after accounting for
    /// non-weight allocations. Free device memory is not an admission grant.
    pub fn load(stream: &Arc<CudaStream>, shard: &mut Shard, allowance: usize) -> Result<Self> {
        if shard.base_weight_bytes() != Self::ENCODED {
            return Err(RibnError::TensorFormat("unexpected Qwen4 payload".into()));
        }
        let bytes = Self::LOAD_BYTES;
        if bytes > allowance {
            return Err(RibnError::OutOfMemory(format!(
                "Qwen4 packed weights need {bytes} bytes, allowance {allowance}"
            )));
        }
        let module = stream
            .context()
            .load_module(crate::kernels()?)
            .map_err(upload_error)?;
        let pack = module.load_function("q4_pack_gdn").map_err(upload_error)?;
        let pack_down = module.load_function("q4_pack_down").map_err(upload_error)?;
        let pack_iq = module.load_function("q4_pack_iq").map_err(upload_error)?;
        let mut stripe = stream
            .alloc_zeros::<u8>(Self::STRIPE)
            .map_err(upload_error)?;
        let mut data = stream
            .alloc_zeros::<u8>(Self::RESIDENT_BYTES)
            .map_err(upload_error)?;
        let mut tensors = BTreeMap::new();
        let mut staging = vec![0u8; STAGING];
        let mut cursor = 0;
        shard.visit_base_weights(|name, len, src| {
            let start = cursor;
            let gdn = name.ends_with(".attn_qkv_gate.weight");
            let end = start + if gdn { Self::GDN_BYTES } else { len };
            if end > data.len()
                || !start.is_multiple_of(4)
                || (iq4_bank(name) && len != 256 * 512 * 1088)
                || (down_bank(name) && len != 256 * 2048 * 288)
                || (gdn && (len != Self::GDN_SOURCE || start % 16 != 0))
            {
                return Err(RibnError::TensorFormat(format!(
                    "invalid packed range: {name}"
                )));
            }
            if gdn {
                let buf = &mut staging[..Self::STRIPE];
                for pos in (start..end).step_by(Self::GDN_BYTES / 12) {
                    let mut dst = data.slice_mut(pos..pos + Self::GDN_BYTES / 12);
                    src.read_exact(buf)?;
                    stream.memcpy_htod(buf, &mut stripe).map_err(upload_error)?;
                    // SAFETY: 64 threads per channel, 1,024 channels, aligned
                    // destination of 16 tiles per eight channels. Same stream.
                    unsafe {
                        stream
                            .launch_builder(&pack)
                            .arg(&stripe)
                            .arg(&mut dst)
                            .launch(LaunchConfig::for_num_elems(1024 * 64))
                            .map_err(upload_error)?;
                    }
                    stream.synchronize().map_err(upload_error)?;
                }
                cursor = end;
            }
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
            if iq4_bank(name) || down_bank(name) {
                let (kernel, channels) = if down_bank(name) {
                    (&pack_down, 2048)
                } else {
                    (&pack_iq, 512)
                };
                let mut bank = data.slice_mut(start..end);
                // SAFETY: validated 256 experts × the selected channel count. Each block
                // owns eight whole word-aligned rows in this exclusive view.
                unsafe {
                    stream
                        .launch_builder(kernel)
                        .arg(&mut bank)
                        .launch(LaunchConfig {
                            grid_dim: (256 * channels / 8, 1, 1),
                            block_dim: (256, 1, 1),
                            shared_mem_bytes: 0,
                        })
                        .map_err(upload_error)?;
                }
                stream.synchronize().map_err(upload_error)?;
            }
            tensors.insert(name.to_owned(), start..end);
            Ok(())
        })?;
        if cursor != data.len() {
            return Err(RibnError::TensorFormat("incomplete Qwen4 layout".into()));
        }
        Ok(Self { data, tensors })
    }

    /// Resident bytes in device layout, including prepared expert and GDN tiles.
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

    fn check_down(src: &[u8], packed: &[u8]) {
        assert_eq!(src.len(), packed.len());
        assert!(src.len().is_multiple_of(2304));
        for (raw, tile) in src
            .as_chunks::<2304>()
            .0
            .iter()
            .zip(packed.as_chunks::<2304>().0)
        {
            for (i, block) in raw.as_chunks::<144>().0.iter().enumerate() {
                let channel = i / 2;
                let header = (i % 2 * 8 + channel) * 16;
                assert_eq!(&block[..16], &tile[header..header + 16]);
                for (pair, codes) in block[16..].as_chunks::<32>().0.iter().enumerate() {
                    let start = 256 + ((i % 2 * 4 + pair) * 8 + channel) * 32;
                    assert_eq!(codes, &tile[start..start + 32]);
                }
            }
        }
    }

    // Walk file-order blocks, checking every header and pair of code groups.
    fn check_iq4(src: &[u8], packed: &[u8]) {
        assert_eq!(src.len(), packed.len());
        assert!(src.len().is_multiple_of(8704));
        for (rows, tile) in src
            .as_chunks::<8704>()
            .0
            .iter()
            .zip(packed.as_chunks::<8704>().0)
        {
            for (i, block) in rows.as_chunks::<136>().0.iter().enumerate() {
                assert_eq!(&block[..8], &tile[i * 8..][..8]);
                for (j, pair) in block[8..].as_chunks::<32>().0.iter().enumerate() {
                    let stripe = (i % 8) * 4 + j;
                    let offset = 512 + stripe * 256 + i / 8 * 32;
                    assert_eq!(pair, &tile[offset..][..32]);
                }
            }
        }
    }

    // Decode the resident bit planes independently of the device packer.
    fn check_stripe(src: &[u8], tiles: &[u8]) {
        use ribn_core::dtype::{f32_to_fp16, fp16_to_f32};
        for (i, block) in src.as_chunks::<176>().0.iter().enumerate() {
            let half = |j| fp16_to_f32(u16::from_le_bytes([block[j], block[j + 1]]));
            for g in 0..8 {
                let tile = &tiles[(i / 64 * 16 + i % 8 * 2 + g / 4) * 768..];
                let lane = i / 8 % 8 * 4 + g % 4;
                let high = &tile[512 + lane * 4..];
                let coeff = &tile[640 + lane * 4..];
                let (scale, min) = if g < 4 {
                    (block[4 + g] & 63, block[8 + g] & 63)
                } else {
                    (
                        (block[8 + g] & 15) | ((block[g] >> 6) << 4),
                        (block[8 + g] >> 4) | ((block[4 + g] >> 6) << 4),
                    )
                };
                assert_eq!(
                    coeff[..2],
                    f32_to_fp16(-half(2) * f32::from(min)).to_le_bytes()
                );
                assert_eq!(
                    coeff[2..4],
                    f32_to_fp16(half(0) * f32::from(scale)).to_le_bytes()
                );
                for j in 0..32 {
                    let low = (tile[lane * 16 + j % 16] >> (4 * (j / 16))) & 15;
                    assert_eq!(low, (block[48 + g / 2 * 32 + j] >> (4 * (g % 2))) & 15);
                    assert_eq!((high[j / 8] >> (j % 8)) & 1, (block[16 + j] >> g) & 1);
                }
            }
        }
    }

    #[test]
    #[ignore = "requires verified UD-IQ4_XS first shard and a free CUDA device with >18.27 GiB"]
    fn resident_base() {
        const BYTES: usize = 17_448_304_640 + 2_113_450_496;
        let mut shard = Shard::open(std::env::var_os("RIBN_QWEN4_SHARD").unwrap()).unwrap();
        assert_eq!(shard.base_weight_bytes(), BYTES);
        let ctx = CudaContext::new(0).unwrap();
        let stream = ctx.new_stream().unwrap();
        memory(&ctx, "before");
        assert!(matches!(
            PackedWeights::load(&stream, &mut shard, PackedWeights::LOAD_BYTES - 1),
            Err(RibnError::OutOfMemory(_))
        ));
        let start = Instant::now();
        let weights = PackedWeights::load(&stream, &mut shard, PackedWeights::LOAD_BYTES).unwrap();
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
                if name.ends_with(".attn_qkv_gate.weight") {
                    assert_eq!(tensor.len(), PackedWeights::GDN_BYTES);
                    let n = PackedWeights::GDN_BYTES / 12;
                    for pos in (0..tensor.len()).step_by(n) {
                        let raw = &mut expected[..PackedWeights::STRIPE];
                        src.read_exact(raw)?;
                        stream
                            .memcpy_dtoh(&tensor.slice(pos..pos + n), &mut got[..n])
                            .unwrap();
                        stream.synchronize().unwrap();
                        check_stripe(raw, &got[..n]);
                    }
                    checked += len;
                    return Ok(());
                }
                assert_eq!(tensor.len(), len);
                let chunk = if iq4_bank(name) {
                    STAGING / 8704 * 8704
                } else if down_bank(name) {
                    STAGING / 2304 * 2304
                } else {
                    STAGING
                };
                for start in (0..len).step_by(chunk) {
                    let n = chunk.min(len - start);
                    src.read_exact(&mut expected[..n])?;
                    stream
                        .memcpy_dtoh(&tensor.slice(start..start + n), &mut got[..n])
                        .unwrap();
                    stream.synchronize().unwrap();
                    if iq4_bank(name) {
                        check_iq4(&expected[..n], &got[..n]);
                    } else if down_bank(name) {
                        check_down(&expected[..n], &got[..n]);
                    } else {
                        assert!(expected[..n] == got[..n], "{name} at {start}");
                    }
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
                if part == "down" {
                    check_down(&bytes, &actual);
                } else {
                    check_iq4(&bytes, &actual);
                }
            }
        }
        drop(weights);
        stream.synchronize().unwrap();
        memory(&ctx, "released");
    }
}
