//! Resident long prefill. All scratch is consumed on the decoder stream.
use super::{
    CUBLAS_OP_N, CUBLAS_OP_T, CudaBlas, CudaSlice, Device, Gemm, GemmConfig, H, PREFILL_ROWS,
    PushKernelArg, Result, RibnError, Tensor, VOCAB, WINDOW, cuda_error, grid,
};

// Dimensions are bounded by the validated Glimmer shapes and context.
fn dim(value: usize) -> i32 {
    i32::try_from(value).expect("Glimmer dimension fits the CUDA ABI")
}

// u64 supplies the alignment for both uint2 digit packs and float2 factors.
// One activation can feed all four attention projections or both FFN inputs.
pub(super) struct Activation {
    width: usize,
    rows: usize,
    high: CudaSlice<u64>,
    lower: CudaSlice<u64>,
    factors: CudaSlice<u64>,
}

impl Device {
    fn prefill_kernel(&self, name: &str) -> Result<cudarc::driver::CudaFunction> {
        self.module.load_function(name).map_err(cuda_error)
    }

    pub(super) fn long_prefill(&self, rows: usize) -> bool {
        self.blas.is_some() && rows >= PREFILL_ROWS
    }

    pub(super) fn quantize(
        &self,
        x: &Tensor,
        width: usize,
        up: Option<&Tensor>,
    ) -> Result<Activation> {
        assert!(matches!(width, 4096 | H | 19968));
        let len = x.len();
        let rows = len / width;
        assert!(len == rows * width && (PREFILL_ROWS..=WINDOW).contains(&rows));
        let fuse = i32::from(up.is_some());
        let up = up.unwrap_or(x);
        assert_eq!(up.len(), len);
        let kernel = self.prefill_kernel("g255_quant")?;
        // SAFETY: widths are multiples of 256. Each warp writes one complete
        // 32-value group in all three byte planes and one scale/sum pair.
        unsafe {
            let mut high = self.stream.alloc::<u64>(len / 8).map_err(cuda_error)?;
            let mut lower = self.stream.alloc::<u64>(len / 4).map_err(cuda_error)?;
            let mut factors = self.stream.alloc::<u64>(len / 32).map_err(cuda_error)?;
            self.stream
                .launch_builder(&kernel)
                .arg(x)
                .arg(up)
                .arg(&fuse)
                .arg(&mut high)
                .arg(&mut lower)
                .arg(&mut factors)
                .arg(&dim(width))
                .arg(&dim(rows))
                .launch(grid(len / 256, 1, 256))
                .map_err(cuda_error)?;
            Ok(Activation {
                width,
                rows,
                high,
                lower,
                factors,
            })
        }
    }

    pub(super) fn unpack_groups(
        &self,
        packed: &CudaSlice<u8>,
        width: usize,
        cols: usize,
    ) -> Result<(CudaSlice<u64>, CudaSlice<u64>)> {
        assert!(matches!(width, 4096 | H | 19968));
        assert!(cols > 0 && cols <= VOCAB && cols.is_multiple_of(256));
        let len = width * cols;
        assert!(len <= H * 19968 && packed.len() == len / 256 * 144);
        let name = "g255_unpack";
        #[cfg(test)]
        let name = if self.planes { "g255_unpack4" } else { name };
        let kernel = self.prefill_kernel(name)?;
        // SAFETY: eight complete Q4_K blocks per CTA. One byte per weight
        // and one scale/minimum pair per 32 weights, in group-major order.
        unsafe {
            let mut bytes = self.stream.alloc::<u64>(len / 8).map_err(cuda_error)?;
            let mut factors = self.stream.alloc::<u64>(len / 32).map_err(cuda_error)?;
            self.stream
                .launch_builder(&kernel)
                .arg(packed)
                .arg(&mut bytes)
                .arg(&mut factors)
                .arg(&dim(width))
                .arg(&dim(cols))
                .launch(grid(len / 2048, 1, 256))
                .map_err(cuda_error)?;
            Ok((bytes, factors))
        }
    }

    pub(super) fn grouped_product(
        &self,
        input: &Activation,
        packed: &CudaSlice<u8>,
    ) -> Result<Tensor> {
        let (rows, width) = (input.rows, input.width);
        let cols = packed.len() / (width / 256 * 144);
        let (weights, factors) = self.unpack_groups(packed, width, cols)?;
        let kernel = self.prefill_kernel("g255_product")?;
        // Schedule horizontal bands of four CTAs (two for K/V).
        let band = if cols.is_multiple_of(512) { 512 } else { 256 };
        let mut launch = grid(band / 128, rows.div_ceil(32), 128);
        launch.grid_dim.2 = (cols / band) as u32;
        // SAFETY: four warps write disjoint 32x32 tiles. Bands cover all
        // columns exactly; the kernel guards stores on the final row tile.
        unsafe {
            let mut y = self.stream.alloc::<f32>(rows * cols).map_err(cuda_error)?;
            self.stream
                .launch_builder(&kernel)
                .arg(&input.high)
                .arg(&input.lower)
                .arg(&input.factors)
                .arg(&weights)
                .arg(&factors)
                .arg(&mut y)
                .arg(&dim(width))
                .arg(&dim(rows))
                .arg(&dim(cols))
                .launch(launch)
                .map_err(cuda_error)?;
            Ok(y)
        }
    }

    pub(super) fn post_norm_add(
        &self,
        x: &mut Tensor,
        projected: &Tensor,
        weights: &CudaSlice<u8>,
    ) -> Result<()> {
        let rows = x.len() / H;
        if !self.long_prefill(rows) {
            return self.add(x, &self.norm(projected, weights, 1e-8)?);
        }
        assert!(rows <= WINDOW && x.len() == rows * H);
        assert_eq!(projected.len(), x.len());
        assert_eq!(weights.len(), H * size_of::<f32>());
        let kernel = self.prefill_kernel("post_norm_add")?;
        // SAFETY: one CTA per row, with H/4 aligned float4s per operand.
        unsafe {
            self.stream
                .launch_builder(&kernel)
                .arg(projected)
                .arg(weights)
                .arg(x)
                .launch(grid(rows, 1, 256))
                .map_err(cuda_error)?;
        }
        Ok(())
    }

    // Initial prompt only: the just-appended cache is contiguous from slot
    // zero. Each KV head serves 16 adjacent queries per token. Reuse out for
    // rotated queries, then overwrite it with the gated, row-major context.
    pub(super) fn prefill_attention(
        &self,
        blas: &CudaBlas,
        cache: &Tensor,
        q: &Tensor,
        gate: &Tensor,
        mut out: Tensor,
    ) -> Result<Tensor> {
        const TILE: usize = 128;
        const GROUP: usize = 16 * 128;
        let rows = q.len() / 4096;
        assert!((PREFILL_ROWS..=WINDOW).contains(&rows) && cache.len() >= rows * 512);
        assert_eq!(q.len(), rows * 4096);
        assert_eq!(gate.len(), q.len());
        assert_eq!(out.len(), q.len());
        let phases = self.prefill_kernel("phases")?;
        let rotate = self.prefill_kernel("rotate_queries")?;
        let softmax = self.prefill_kernel("causal")?;
        let restore = self.prefill_kernel("reassemble")?;
        // SAFETY: each row has 64 phase pairs and 2048 query pairs. The two
        // groups partition context and out. Each GEMM initializes its complete
        // destination (beta=0); softmax only touches the current score tile.
        unsafe {
            let mut phase = self.stream.alloc::<u64>(rows * 64).map_err(cuda_error)?;
            let mut context = self.stream.alloc::<f32>(q.len()).map_err(cuda_error)?;
            let mut scores = self
                .stream
                .alloc::<f32>(TILE * 16 * rows)
                .map_err(cuda_error)?;
            self.stream
                .launch_builder(&phases)
                .arg(&mut phase)
                .launch(grid(rows, 1, 64))
                .map_err(cuda_error)?;
            self.stream
                .launch_builder(&rotate)
                .arg(q)
                .arg(&mut out)
                .arg(&dim(rows))
                .arg(&phase)
                .launch(grid(rows * 8, 1, 256))
                .map_err(cuda_error)?;
            for group in 0..2 {
                // Physical slot: K0, K1, V0, V1, each 128 floats. Both
                // products stride by the whole slot and stop at the tile end.
                let k = cache.slice(group * 128..);
                let v = cache.slice(group * 128 + 256..);
                for first in (0..rows).step_by(TILE) {
                    let count = TILE.min(rows - first);
                    let keys = dim(first + count);
                    let n = dim(count * 16);
                    let start = (group * rows + first) * GROUP;
                    let query = out.slice(start..start + count * GROUP);
                    let mut target = context.slice_mut(start..start + count * GROUP);
                    blas.gemm(
                        GemmConfig {
                            transa: CUBLAS_OP_T,
                            transb: CUBLAS_OP_N,
                            m: keys,
                            n,
                            k: 128,
                            alpha: 1.0 / 128f32.sqrt(),
                            lda: 512,
                            ldb: 128,
                            beta: 0.,
                            ldc: keys,
                        },
                        &k,
                        &query,
                        &mut scores,
                    )
                    .map_err(|e| RibnError::Execution(format!("Glimmer QK: {e:?}")))?;
                    self.stream
                        .launch_builder(&softmax)
                        .arg(&mut scores)
                        .arg(&dim(first))
                        .arg(&keys)
                        .launch(grid(count * 16, 1, 256))
                        .map_err(cuda_error)?;
                    blas.gemm(
                        GemmConfig {
                            transa: CUBLAS_OP_N,
                            transb: CUBLAS_OP_N,
                            m: 128,
                            n,
                            k: keys,
                            alpha: 1.,
                            lda: 512,
                            ldb: keys,
                            beta: 0.,
                            ldc: 128,
                        },
                        &v,
                        &scores,
                        &mut target,
                    )
                    .map_err(|e| RibnError::Execution(format!("Glimmer PV: {e:?}")))?;
                }
            }
            self.stream
                .launch_builder(&restore)
                .arg(&context)
                .arg(gate)
                .arg(&mut out)
                .arg(&dim(rows))
                .launch(grid(rows * 16, 1, 256))
                .map_err(cuda_error)?;
        }
        Ok(out)
    }
}
