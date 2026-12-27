//! Four-row assistant operations on the target decoder's stream.
use super::*;

pub(super) fn bf16(gpu: &Device, x: &Tensor, w: &CudaSlice<u8>, cols: usize) -> Tensor {
    assert_eq!(x.len(), ROWS * H);
    assert_eq!(w.len(), cols * H * 2);
    let meta = gpu
        .stream
        .clone_htod(&[ROWS as u32, cols as u32, H as u32, 1])
        .unwrap();
    let kernel = gpu.module.load_function("linear_gemv_b4").unwrap();
    let mut out = gpu.stream.alloc_zeros(ROWS * cols).unwrap();
    // SAFETY: one warp per column, four F32 input rows, LinearMeta selects BF16 weights.
    unsafe {
        gpu.stream
            .launch_builder(&kernel)
            .arg(x)
            .arg(w)
            .arg(&mut out)
            .arg(&meta)
            .launch(grid(cols, 1, 32))
            .unwrap();
    }
    out
}

pub(super) struct Conv<'a> {
    base: &'a CudaSlice<u8>,
    dynamic: Tensor,
}

impl<'a> Conv<'a> {
    pub(super) fn new(
        gpu: &Device,
        weights: &'a BTreeMap<String, CudaSlice<u8>>,
        branch: &str,
        x: &Tensor,
    ) -> (Self, Tensor) {
        let w = |part: &str| &weights[&format!("{branch}_{part}")];
        let norm = gpu.norm(x, w("norm.weight"), 1e-5).unwrap();
        let conv = Self {
            base: w("conv_base"),
            dynamic: bf16(gpu, &norm, w("conv_proj.weight"), H / 4),
        };
        let input = conv.apply(gpu, &norm, 0);
        (conv, input)
    }

    pub(super) fn residual(self, gpu: &Device, x: &mut Tensor, branch: &Tensor) {
        gpu.add(x, &self.apply(gpu, branch, 1)).unwrap();
    }

    fn apply(&self, gpu: &Device, x: &Tensor, side: u32) -> Tensor {
        assert_eq!(x.len(), ROWS * H);
        assert!(side < 2);
        assert_eq!(self.base.len(), 4 * H * size_of::<f32>());
        assert_eq!(self.dynamic.len(), ROWS * 4 * (H / 16));
        let kernel = gpu.module.load_function("glimmer_draft_conv").unwrap();
        let mut out = gpu.stream.alloc_zeros(x.len()).unwrap();
        // SAFETY: H is exactly 26 blocks of 256 channels; two taps on each
        // side, one dynamic coefficient per 16 channels per tap and row.
        unsafe {
            gpu.stream
                .launch_builder(&kernel)
                .arg(x)
                .arg(self.base)
                .arg(&self.dynamic)
                .arg(&mut out)
                .arg(&side)
                .launch(grid(H / 256, ROWS, 256))
                .unwrap();
        }
        out
    }
}

// One contiguous F32 page. The first 'base' slots are committed target
// context. Noisy KV is scratch at the frontier and never advances it.
const STRIDE: u32 = (2 * KV * size_of::<f32>()) as u32;
const PAGE: u32 = WINDOW as u32 * STRIDE;

pub(super) struct Positions {
    pos: CudaSlice<u32>,
    seq: CudaSlice<u32>,
    scatter: CudaSlice<u32>,
    end: u32,
}

impl Positions {
    pub(super) fn new(gpu: &Device, base: usize, rows: usize) -> Self {
        assert!((1..=ROWS).contains(&rows) && base <= WINDOW - rows);
        let end = (base + rows) as u32;
        let pos = gpu
            .stream
            .clone_htod(&(base as u32..end).collect::<Vec<_>>())
            .unwrap();
        let seq = gpu.stream.alloc_zeros(rows).unwrap();
        // KvScatterMeta followed by the single page id.
        let scatter = gpu
            .stream
            .clone_htod(&[
                rows as u32,
                KV as u32,
                8,
                128,
                WINDOW as u32,
                1,
                1,
                STRIDE,
                0,
                0,
                PAGE,
                0,
                0,
            ])
            .unwrap();
        Self {
            pos,
            seq,
            scatter,
            end,
        }
    }

    fn rotate(&self, gpu: &Device, x: &mut Tensor, heads: usize) {
        assert_eq!(x.len(), self.pos.len() * heads * 128);
        let meta = gpu
            .stream
            .clone_htod(&[
                self.pos.len() as u32,
                heads as u32,
                128,
                128,
                500_000_f32.to_bits(),
                0,
                0,
            ])
            .unwrap();
        let rope = gpu.module.load_function("rope").unwrap();
        // SAFETY: RopeMeta selects 64 disjoint split-half pairs per head;
        // both supported head counts (8 and 32) fill complete blocks.
        unsafe {
            gpu.stream
                .launch_builder(&rope)
                .arg(&mut *x)
                .arg(&self.pos)
                .arg(&meta)
                .launch(grid(self.pos.len() * heads / 4, 1, 256))
                .unwrap();
        }
    }

    pub(super) fn store(&self, gpu: &Device, cache: &mut Tensor, mut k: Tensor, v: &Tensor) {
        self.rotate(gpu, &mut k, 8);
        assert_eq!(v.len(), k.len());
        assert_eq!(cache.len(), WINDOW * 2 * KV);
        let scatter = gpu.module.load_function("kv_scatter").unwrap();
        // SAFETY: unique in-page positions and one thread for each K/V pair.
        unsafe {
            gpu.stream
                .launch_builder(&scatter)
                .arg(&k)
                .arg(v)
                .arg(&self.seq)
                .arg(&self.pos)
                .arg(cache)
                .arg(&self.scatter)
                .launch(grid(k.len() / 256, 1, 256))
                .unwrap();
        }
    }

    pub(super) fn attend(&self, gpu: &Device, cache: &Tensor, mut q: Tensor) -> Tensor {
        self.rotate(gpu, &mut q, 32);
        assert_eq!(self.pos.len(), ROWS);
        assert_eq!(cache.len(), WINDOW * 2 * KV);
        // SDPA uses inclusive limits, not rotary positions. All four queries
        // see the same prefix and the whole noisy block, including later masks.
        let limits = gpu.stream.clone_htod(&[self.end - 1; ROWS]).unwrap();
        // SdpaMeta, then page zero at byte offset 64. No wrap in this gate.
        let meta = gpu
            .stream
            .clone_htod(&[
                ROWS as u32,
                32,
                8,
                128,
                128_f32.sqrt().recip().to_bits(),
                0,
                0,
                0,
                WINDOW as u32,
                1,
                1,
                STRIDE,
                PAGE,
                64,
                0,
                1,
                0,
            ])
            .unwrap();
        let kernel = gpu.module.load_function("sdpa_paged").unwrap();
        let mut out = gpu.stream.alloc_zeros(q.len()).unwrap();
        let null = 0_u64;
        // SAFETY: each 128-thread CTA writes one 128-channel query head;
        // all limits are in page zero and splits=1 never uses partial buffers.
        unsafe {
            gpu.stream
                .launch_builder(&kernel)
                .arg(&q)
                .arg(&self.seq)
                .arg(&limits)
                .arg(cache)
                .arg(&mut out)
                .arg(&null)
                .arg(&null)
                .arg(&meta)
                .launch(grid(ROWS, 32, 128))
                .unwrap();
        }
        out
    }
}
