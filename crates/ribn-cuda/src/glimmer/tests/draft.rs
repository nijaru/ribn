//! `DFlash` injection and noncausal proposal gates.
mod ops;
mod packed;
mod proposal;
mod rounds;
use super::*;
use ops::{Conv, Positions};
use reference::DRAFT_TAPS;

const ROWS: usize = 4;
const RANK: usize = 256;
const TOP: usize = 16;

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
    layers: Vec<Tensor>,
    predecessor: Vec<u8>,
    successor: Vec<u8>,
}

impl Context {
    fn load(gpu: &Device) -> Self {
        let path = PathBuf::from(std::env::var_os("RIBN_GLIMMER_DRAFT").unwrap());
        let mut data = reference::draft_weights(&path).unwrap();
        // Sparse lookups only: 17 rows per proposal, not two dense projections.
        let predecessor = data.remove("selector_predecessor.weight").unwrap();
        let successor = data.remove("selector_successor.weight").unwrap();
        let weights = data
            .into_iter()
            .map(|(name, data)| (name, gpu.stream.clone_htod(&data).unwrap()))
            .collect();
        Self {
            weights,
            predecessor,
            successor,
            layers: Vec::new(),
        }
    }

    fn reset(&mut self, gpu: &Device) {
        self.layers = (0..5)
            .map(|_| gpu.stream.alloc_zeros(WINDOW * 2 * KV).unwrap())
            .collect();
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
        let positions = Positions::new(gpu, base, rows);
        for (i, cache) in self.layers.iter_mut().enumerate() {
            let weight = |part: &str| &self.weights[&format!("blk.{i}.attn_{part}.weight")];
            let k = gpu.project(weight("k"), &context, H).unwrap();
            let k = gpu.norm(&k, weight("k_norm"), 1e-5).unwrap();
            let v = gpu.project(weight("v"), &context, H).unwrap();
            positions.store(gpu, cache, k, &v);
        }
        (x, context)
    }

    fn check_suffix(&self, gpu: &Device, committed: usize) {
        for cache in &self.layers {
            let suffix = gpu
                .stream
                .clone_dtoh(&cache.slice(committed * 2 * KV..))
                .unwrap();
            assert!(suffix.iter().all(|v| v.to_bits() == 0));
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
        for (i, cache) in draft.layers.iter().enumerate() {
            let data = decoder
                .gpu
                .stream
                .clone_dtoh(&cache.slice(..4 * 2 * KV))
                .unwrap();
            let rows: Vec<_> = data
                .as_chunks::<{ 2 * KV }>()
                .0
                .iter()
                .map(|r| r.to_vec())
                .collect();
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
