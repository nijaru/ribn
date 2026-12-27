//! `DFlash` context injection gate. Only target-committed rows enter this cache.
use super::*;
use reference::DRAFT_TAPS;

const FC_WIDTH: usize = H * DRAFT_TAPS.len();
const KV: usize = 8 * 128;

pub(in crate::glimmer) fn capture_tap(
    gpu: &Device,
    layer: usize,
    x: &Tensor,
    taps: &mut Tensor,
) -> Result<()> {
    let Some(tap) = DRAFT_TAPS.iter().position(|&id| id == layer) else {
        return Ok(());
    };
    let rows = x.len() / H;
    assert_eq!(taps.len(), rows * FC_WIDTH);
    for row in 0..rows {
        let start = row * FC_WIDTH + tap * H;
        gpu.stream
            .memcpy_dtod(
                &x.slice(row * H..(row + 1) * H),
                &mut taps.slice_mut(start..start + H),
            )
            .map_err(cuda_error)?;
    }
    Ok(())
}

struct Context {
    weights: BTreeMap<String, CudaSlice<u8>>,
    layers: Vec<(Tensor, Tensor)>,
}

impl Context {
    fn load(gpu: &Device) -> Self {
        let path = PathBuf::from(std::env::var_os("RIBN_GLIMMER_DRAFT").unwrap());
        let weights = reference::draft_context(&path)
            .unwrap()
            .into_iter()
            .map(|(name, data)| (name, gpu.stream.clone_htod(&data).unwrap()))
            .collect();
        Self {
            weights,
            layers: Vec::new(),
        }
    }

    fn reset(&mut self, gpu: &Device) {
        let cache = || gpu.stream.alloc_zeros(WINDOW * KV).unwrap();
        self.layers = (0..5).map(|_| (cache(), cache())).collect();
    }

    fn inject(&mut self, gpu: &Device, taps: &Tensor, base: usize) -> (Tensor, Tensor) {
        let rows = taps.len() / FC_WIDTH;
        assert!((1..=4).contains(&rows) && rows * FC_WIDTH == taps.len());
        assert!(base + rows <= WINDOW);
        let x = gpu
            .project(&self.weights["fc.weight"], taps, FC_WIDTH)
            .unwrap();
        let context = gpu
            .norm(&x, &self.weights["enc.output_norm.weight"], 1e-5)
            .unwrap();
        let positions: Vec<_> = (base..base + rows).map(|p| p as u32).collect();
        let pos = gpu.stream.clone_htod(&positions).unwrap();
        // RopeMeta: all 128 dimensions, standard frequency, split halves.
        let meta = gpu
            .stream
            .clone_htod(&[rows as u32, 8, 128, 128, 500_000_f32.to_bits(), 0, 0])
            .unwrap();
        let rope = gpu.module.load_function("rope").unwrap();
        for (i, (keys, values)) in self.layers.iter_mut().enumerate() {
            let weight = |part: &str| &self.weights[&format!("blk.{i}.attn_{part}.weight")];
            let k = gpu.project(weight("k"), &context, H).unwrap();
            let mut k = gpu.norm(&k, weight("k_norm"), 1e-5).unwrap();
            let v = gpu.project(weight("v"), &context, H).unwrap();
            assert_eq!(k.len(), rows * KV);
            assert_eq!(v.len(), rows * KV);
            // SAFETY: 512 disjoint pairs per row, one position per row.
            // Seven 32-bit fields match the CUDA RopeMeta layout.
            unsafe {
                gpu.stream
                    .launch_builder(&rope)
                    .arg(&mut k)
                    .arg(&pos)
                    .arg(&meta)
                    .launch(grid(rows * 2, 1, 256))
                    .unwrap();
            }
            let range = base * KV..(base + rows) * KV;
            gpu.stream
                .memcpy_dtod(&k, &mut keys.slice_mut(range.clone()))
                .unwrap();
            gpu.stream
                .memcpy_dtod(&v, &mut values.slice_mut(range))
                .unwrap();
        }
        (x, context)
    }

    fn check_suffix(&self, gpu: &Device, committed: usize) {
        for (k, v) in &self.layers {
            for cache in [k, v] {
                let suffix = gpu
                    .stream
                    .clone_dtoh(&cache.slice(committed * KV..))
                    .unwrap();
                assert!(suffix.iter().all(|v| v.to_bits() == 0));
            }
        }
    }
}

// The target decides how many inputs to commit. Simulate a rejection
// after two rows, then recompute those final positions with different IDs.
fn committed_taps(decoder: &mut Decoder, ids: &[usize], reject: bool) -> Tensor {
    let base = decoder.position.unwrap();
    let input = if reject { &[1, 42, 3, 4][..] } else { ids };
    assert!(input.starts_with(ids));
    decoder.draft_taps = Some(
        decoder
            .gpu
            .stream
            .alloc_zeros(input.len() * FC_WIDTH)
            .unwrap(),
    );
    decoder.test_rows(Step::checked(base, input.len()).unwrap(), input, false);
    let taps = decoder.draft_taps.take().unwrap();
    if reject {
        decoder.position = Some(base + ids.len());
        decoder
            .gpu
            .stream
            .clone_dtod(&taps.slice(..ids.len() * FC_WIDTH))
            .unwrap()
    } else {
        taps
    }
}

#[test]
#[ignore = "requires resident CUDA, pinned target, DFlash and --full --draft oracle"]
fn context_injection() {
    let dir = PathBuf::from(std::env::var_os("RIBN_GLIMMER_REFERENCE").unwrap());
    let (target, _) = Checkpoint::verified(std::env::var_os("RIBN_GLIMMER_GGUF").unwrap()).unwrap();
    let mut decoder = Decoder::new(target, Placement::Resident).unwrap();
    let mut draft = Context::load(&decoder.gpu);
    for chunk in [4, 2, 1] {
        decoder.reset().unwrap();
        draft.reset(&decoder.gpu);
        let mut captured = Vec::new();
        let mut contexts = Vec::new();
        let mut projections = Vec::new();
        for ids in reference::IDS.chunks_exact(chunk) {
            let base = decoder.position.unwrap();
            let taps = committed_taps(&mut decoder, ids, chunk == 2 && base == 0);
            let gpu = &decoder.gpu;
            let (fc, g) = draft.inject(gpu, &taps, base);
            draft.check_suffix(gpu, base + chunk);
            projections.extend(gpu.read(&fc, H).unwrap());
            captured.extend(gpu.read(&taps, FC_WIDTH).unwrap());
            contexts.extend(gpu.read(&g, H).unwrap());
        }
        reference::compare(&dir.join("taps.f32"), &captured, FC_WIDTH, 1e-3);
        reference::compare(&dir.join("fc.f32"), &projections, H, 1e-3);
        reference::compare(&dir.join("context.f32"), &contexts, H, 1e-3);
        for (i, (k, v)) in draft.layers.iter().enumerate() {
            let read = |t: &Tensor| decoder.gpu.stream.clone_dtoh(&t.slice(..4 * KV)).unwrap();
            let mut rows = Vec::new();
            for (key, value) in read(k)
                .as_chunks::<KV>()
                .0
                .iter()
                .zip(read(v).as_chunks::<KV>().0)
            {
                rows.push([key.as_slice(), value.as_slice()].concat());
            }
            reference::compare(&dir.join(format!("draft{i}.f32")), &rows, 2 * KV, 1e-3);
        }
        let gpu = &decoder.gpu;
        let taps = gpu.stream.clone_htod(&captured[..chunk].concat()).unwrap();
        gpu.stream.synchronize().unwrap();
        let mut times = Vec::new();
        for _ in 0..21 {
            let start = std::time::Instant::now();
            draft.inject(gpu, &taps, 0);
            gpu.stream.synchronize().unwrap();
            times.push(start.elapsed());
        }
        times.sort_unstable();
        eprintln!("{chunk} context rows: median {:?}", times[10]);
    }
}
