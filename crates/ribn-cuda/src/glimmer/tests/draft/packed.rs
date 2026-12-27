//! A decoder and assistant prepared together, without a second copy of
//! their matrices. All `Q4_K` weights on this device use the same layout.
use super::*;

pub(super) fn pair(target: Checkpoint) -> (Decoder, Context) {
    let mut decoder = Decoder::new(target, Placement::Resident).unwrap();
    let mut draft = Context::load(&decoder.gpu);
    let gpu = &mut decoder.gpu;
    assert!(gpu.blas.is_some());
    assert_eq!(decoder.retained.tensors.len(), 730);
    let mut scratch = gpu.stream.alloc_zeros(VOCAB * (H / 256) * 144).unwrap();
    let kernel = gpu.module.load_function("glimmer_pack4").unwrap();
    let mut converted = 0;
    let mut prepare = |name: &str, weight: &mut CudaSlice<u8>| {
        let Some(part) = name.strip_suffix(".weight") else {
            return;
        };
        let width = match part.rsplit('.').next().unwrap() {
            "fc" => FC_WIDTH,
            "ffn_down" => 19968,
            "attn_output" => 4096,
            "output" | "attn_q" | "attn_k" | "attn_v" | "attn_gate" | "ffn_gate" | "ffn_up" => H,
            "selector_hidden" | "attn_conv_proj" | "ffn_conv_proj" => return,
            part if part.ends_with("_norm") => return,
            _ => panic!("unknown resident tensor {name}"),
        };
        converted += 1;
        let blocks = width / 256;
        let count = weight.len() / 144;
        assert_eq!(count * 144, weight.len());
        assert!(count.is_multiple_of(4 * blocks));
        let mut dest = scratch.slice_mut(..weight.len());
        // SAFETY: one thread per 144-byte block. Quartets partition the
        // entire destination, with disjoint scale, factor and payload stores.
        unsafe {
            gpu.stream
                .launch_builder(&kernel)
                .arg(&*weight)
                .arg(&mut dest)
                .arg(&(blocks as u32))
                .arg(&(count as u32))
                .launch(grid(count.div_ceil(256), 1, 256))
                .unwrap();
        }
        gpu.stream.memcpy_dtod(&dest, weight).unwrap();
    };
    for (name, weight) in &mut decoder.retained.tensors {
        prepare(name, Arc::get_mut(weight).unwrap());
    }
    for (name, weight) in &mut draft.weights {
        prepare(name, weight);
    }
    assert_eq!(converted, 52 * 8 + 1 + 5 * 7 + 1);
    gpu.stream.synchronize().unwrap();
    gpu.planes = true;
    (decoder, draft)
}

#[test]
#[ignore = "requires resident CUDA, pinned target, DFlash and --full --long oracle"]
fn packed_long() {
    let (target, ids) = input(Case::Long);
    let (mut decoder, mut draft) = pair(target);
    draft.reset(&decoder.gpu);
    check_expansion(&mut decoder);
    check_decoder(decoder, ids, Case::Long, true);
}

#[test]
#[ignore = "requires resident CUDA, pinned pair and baseline RIBN_GLIMMER_PREFILL_REPLAY"]
fn packed_prefill_replay() {
    replay("RIBN_GLIMMER_PREFILL_REPLAY", |next| {
        prefill_with(next, |weights| pair(weights).0);
    });
}

// Check both cuBLAS inputs directly, not just the final projection.
fn check_expansion(decoder: &mut Decoder) {
    let name = "blk.0.attn_k.weight";
    let native = Device::new().unwrap();
    let bytes = decoder.source.read_weight(name).unwrap();
    let original = native.stream.clone_htod(&bytes).unwrap();
    let expand = |gpu: &Device, packed: &CudaSlice<u8>| {
        let mut tile = gpu.stream.alloc_zeros::<f32>(H * 128).unwrap();
        gpu.expansion(packed, H / 256).unwrap()(&mut tile, 128, 128).unwrap();
        let mut planes = gpu.stream.alloc_zeros::<u16>(2 * H * 256).unwrap();
        gpu.expansion(packed, H / 256).unwrap()(&mut planes, 0, 256).unwrap();
        (
            gpu.stream.clone_dtoh(&tile).unwrap(),
            gpu.stream.clone_dtoh(&planes).unwrap(),
        )
    };
    let (a, b) = expand(&native, &original);
    let (c, d) = expand(&decoder.gpu, &decoder.retained.tensors[name]);
    assert!(
        a.iter()
            .zip(c)
            .all(|(x, y)| x.is_finite() && x.to_bits() == y.to_bits())
    );
    assert!(b.iter().eq(&d), "split halves differ");
}

impl Device {
    pub(in crate::glimmer) fn project_planes(
        &self,
        packed: &CudaSlice<u8>,
        x: &Tensor,
        out: &mut Tensor,
        width: usize,
    ) -> Result<()> {
        let rows = x.len() / width;
        let cols = out.len() / rows;
        let blocks = width / 256;
        assert!(cols.is_multiple_of(4));
        assert_eq!(packed.len(), blocks * cols * 144);
        let kernel = self
            .module
            .load_function("glimmer_verify4")
            .map_err(cuda_error)?;
        // Pad only a partial tile. The full four-row hot path writes
        // directly to the caller's result.
        for start in (0..rows).step_by(ROWS) {
            let n = ROWS.min(rows - start);
            let src = x.slice(start * width..(start + n) * width);
            let mut dst = out.slice_mut(start * cols..(start + n) * cols);
            // SAFETY: each CTA consumes four packed columns and four rows
            // and writes four disjoint columns in each of the output rows.
            unsafe {
                let mut launch = self.stream.launch_builder(&kernel);
                launch.arg(packed);
                if n == ROWS {
                    launch
                        .arg(&src)
                        .arg(&mut dst)
                        .arg(&(blocks as u32))
                        .launch(grid(cols / 4, 1, 256))
                        .map_err(cuda_error)?;
                } else {
                    let mut padded = self
                        .stream
                        .alloc_zeros::<f32>(ROWS * width)
                        .map_err(cuda_error)?;
                    let mut tile = self.stream.alloc::<f32>(ROWS * cols).map_err(cuda_error)?;
                    self.stream
                        .memcpy_dtod(&src, &mut padded.slice_mut(..n * width))
                        .map_err(cuda_error)?;
                    launch
                        .arg(&padded)
                        .arg(&mut tile)
                        .arg(&(blocks as u32))
                        .launch(grid(cols / 4, 1, 256))
                        .map_err(cuda_error)?;
                    self.stream
                        .memcpy_dtod(&tile.slice(..n * cols), &mut dst)
                        .map_err(cuda_error)?;
                }
            }
        }
        Ok(())
    }

    pub(in crate::glimmer) fn expand_planes<T: cudarc::driver::DeviceRepr>(
        &self,
        kernel: &cudarc::driver::CudaFunction,
        packed: &CudaSlice<u8>,
        out: &mut CudaSlice<T>,
        blocks: usize,
        first: usize,
        count: usize,
    ) -> Result<()> {
        let cols = packed.len() / (144 * blocks);
        assert_eq!(packed.len(), cols * blocks * 144);
        assert!(first.is_multiple_of(4) && count.is_multiple_of(4) && first + count <= cols);
        assert!((count * blocks).is_multiple_of(32));
        assert!(matches!(size_of::<T>(), 2 | 4));
        let split = u32::from(size_of::<T>() == 2);
        assert!(out.len() * size_of::<T>() >= count * blocks * 256 * 4);
        // SAFETY: eight quartets per CTA. Both F32 and the two contiguous
        // half planes occupy four bytes per element, within this tile.
        unsafe {
            self.stream
                .launch_builder(kernel)
                .arg(packed)
                .arg(out)
                .arg(&(blocks as u32))
                .arg(&(cols as u32))
                .arg(&(first as u32))
                .arg(&split)
                .launch(grid(blocks * count / 32, 1, 256))
                .map_err(cuda_error)?;
        }
        Ok(())
    }
}
