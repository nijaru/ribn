//! Synchronous, single-sequence packed Glimmer decoder for Linux CUDA.
use cudarc::cublas::{
    CudaBlas, Gemm, GemmConfig,
    result::gemm_ex,
    sys::cublasOperation_t::{CUBLAS_OP_N, CUBLAS_OP_T},
    sys::{
        cublasComputeType_t::CUBLAS_COMPUTE_32F,
        cublasGemmAlgo_t,
        cudaDataType_t::{CUDA_R_16F, CUDA_R_32F},
    },
};
use cudarc::driver::{
    CudaContext, CudaModule, CudaSlice, CudaStream, DevicePtr, DevicePtrMut, DriverError,
    LaunchConfig, PushKernelArg,
};
use ribn_core::{Result, RibnError};
use ribn_models::arch::glimmer::{Checkpoint, OutputRow};
use std::{collections::BTreeMap, sync::Arc};

fn cuda_error(err: DriverError) -> RibnError {
    let message = format!("Glimmer CUDA: {err}");
    if err.0 == cudarc::driver::sys::CUresult::CUDA_ERROR_OUT_OF_MEMORY {
        RibnError::OutOfMemory(message)
    } else {
        RibnError::Execution(message)
    }
}

type Tensor = CudaSlice<f32>;
const H: usize = 6656;
const VOCAB: usize = 202_048;
const SGEMM_ROWS: usize = 32;
// Measured crossover between tiled F32 and split FP16 on RTX 4090.
const SPLIT_ROWS: usize = 193;
const SGEMM_TILE_BYTES: usize = 52 << 20;
const SPLIT_KEYS: usize = 128;

fn grid(x: usize, y: usize, threads: u32) -> LaunchConfig {
    LaunchConfig {
        grid_dim: (x as u32, y as u32, 1),
        block_dim: (threads, 1, 1),
        shared_mem_bytes: 0,
    }
}

struct Device {
    #[cfg(test)]
    planes: bool,
    blas: Option<CudaBlas>,
    stream: Arc<CudaStream>,
    module: Arc<CudaModule>,
}
impl Device {
    fn new() -> Result<Self> {
        let ctx = CudaContext::new(0).map_err(cuda_error)?;
        Ok(Self {
            #[cfg(test)]
            planes: false,
            blas: None,
            stream: ctx.default_stream(),
            module: ctx.load_module(crate::kernels()?).map_err(cuda_error)?,
        })
    }
    fn read(&self, x: &Tensor, width: usize) -> Result<Vec<Vec<f32>>> {
        assert!(x.len().is_multiple_of(width));
        let values = self.stream.clone_dtoh(x).map_err(cuda_error)?;
        self.stream.synchronize().map_err(cuda_error)?;
        if values.len() == width {
            return Ok(vec![values]);
        }
        Ok(values.chunks_exact(width).map(<[f32]>::to_vec).collect())
    }
    fn project(&self, packed: &CudaSlice<u8>, x: &Tensor, width: usize) -> Result<Tensor> {
        self.projections(x, width)(packed)
    }
    // Bind the scratch lifetime to one activation, not to the decoder. The
    // vocabulary head and small or streamed projections never need a split.
    fn projections<'a>(
        &'a self,
        x: &'a Tensor,
        width: usize,
    ) -> impl FnMut(&CudaSlice<u8>) -> Result<Tensor> + 'a {
        // Assistant FC spans five target states, only in packed small blocks.
        assert!(matches!(width, 4096 | H | 19968) || (width == 5 * H && x.len() <= 16 * width));
        let rows = x.len() / width;
        assert!((1..=2048).contains(&rows) && x.len() == rows * width);
        let blocks = width / 256;
        let stride = blocks * 144;
        let mut split = None;
        move |packed| {
            assert!(packed.len().is_multiple_of(stride));
            let cols = packed.len() / stride;
            assert!((1..=VOCAB).contains(&cols));

            // SAFETY: packed dots write every element. Both GEMM paths start
            // with beta=0, so they initialize the full output without reading it.
            let mut y = unsafe { self.stream.alloc::<f32>(rows * cols) }.map_err(cuda_error)?;
            // Amortize expansion across prompt rows, never across requests. Exclude
            // the vocabulary head so expanded weights use at most 19968 * H floats.
            if let Some(blas) = &self.blas
                && rows >= SGEMM_ROWS
                && width * cols <= H * 19968
                && (blocks * cols).is_multiple_of(8)
            {
                if rows >= SPLIT_ROWS {
                    let input = match &split {
                        Some(input) => input,
                        None => split.insert(self.split_input(x, width)?),
                    };
                    self.split_gemm(blas, packed, input, &mut y, width)?;
                    return Ok(y);
                }
                let expand = self.expansion::<f32>(packed, blocks)?;
                let [outputs, tokens, inputs] =
                    [cols, rows, width].map(|d| i32::try_from(d).unwrap());
                // Bound the expanded weights without partitioning the reduction.
                // Round down to 128 output columns (at least 640 at width 19968).
                let tile = (SGEMM_TILE_BYTES / size_of::<f32>() / width / 128 * 128).min(cols);
                // SAFETY: eight complete Q4_K blocks per expansion CTA. Full
                // tiles preserve that alignment, so the final remainder does too.
                // Each SGEMM writes count contiguous columns at first in every
                // row (ldc = cols); beta=0 never reads uninitialized output.
                // The same stream consumes each tile before overwriting scratch.
                unsafe {
                    let mut w = self.stream.alloc::<f32>(width * tile).map_err(cuda_error)?;
                    for first in (0..cols).step_by(tile) {
                        let count = tile.min(cols - first);
                        let mut dest = y.slice_mut(first..);
                        expand(&mut w, first, count)?;
                        blas.gemm(
                            GemmConfig {
                                transa: CUBLAS_OP_T,
                                transb: CUBLAS_OP_N,
                                m: i32::try_from(count).unwrap(),
                                n: tokens,
                                k: inputs,
                                alpha: 1.,
                                lda: inputs,
                                ldb: inputs,
                                beta: 0.,
                                ldc: outputs,
                            },
                            &w,
                            x,
                            &mut dest,
                        )
                        .map_err(|e| RibnError::Execution(format!("Glimmer SGEMM: {e:?}")))?;
                    }
                }
                return Ok(y);
            }
            #[cfg(test)]
            if self.planes {
                self.project_planes(packed, x, &mut y, width)?;
                return Ok(y);
            }
            let (name, tile, columns) = match rows {
                2 if cols.is_multiple_of(2) => ("glimmer_q4k_pair", 2, 2),
                3.. if cols.is_multiple_of(2) => ("glimmer_q4k_quad", 4, 2),
                _ => ("glimmer_q4k", 1, 1),
            };
            let kernel = self.module.load_function(name).map_err(cuda_error)?;
            let tokens = rows as u32;
            let blocks = blocks as u32;
            // SAFETY: eight warps cover complete Q4_K blocks. The 144-byte
            // stride and 32-float input groups preserve 16-byte alignment.
            // Tiled launches cover pairs of columns exactly and guard the
            // last row tile. Only the tiled kernels take a token count.
            unsafe {
                let mut launch = self.stream.launch_builder(&kernel);
                launch.arg(packed).arg(x).arg(&mut y).arg(&blocks);
                if tile > 1 {
                    launch.arg(&tokens);
                }
                launch
                    .launch(grid(cols / columns, rows.div_ceil(tile), 256))
                    .map_err(cuda_error)?;
            }
            Ok(y)
        }
    }

    // The two dense workspaces each need four bytes per element: F32
    // tiles, or the full high and residual FP16 planes.
    fn expansion<'a, T: cudarc::driver::DeviceRepr>(
        &'a self,
        packed: &'a CudaSlice<u8>,
        blocks: usize,
    ) -> Result<impl Fn(&mut CudaSlice<T>, usize, usize) -> Result<()> + 'a> {
        let stride = blocks * 144;
        assert!(matches!(size_of::<T>(), 2 | 4));
        let split = size_of::<T>() == 2;
        let name = if split {
            "glimmer_q4k_split"
        } else {
            "glimmer_q4k_expand"
        };
        #[cfg(test)]
        let name = if self.planes { "glimmer_expand4" } else { name };
        let kernel = self.module.load_function(name).map_err(cuda_error)?;
        Ok(move |out: &mut CudaSlice<T>, first: usize, count: usize| {
            assert!(!split || (first == 0 && count * stride == packed.len()));
            assert!((count * blocks).is_multiple_of(8));
            assert!(out.len() * size_of::<T>() >= count * blocks * 256 * 4);
            #[cfg(test)]
            if self.planes {
                return self.expand_planes(&kernel, packed, out, blocks, first, count);
            }
            let part = packed.slice(first * stride..(first + count) * stride);
            let width = (blocks * 256) as u32;
            // SAFETY: eight full blocks per CTA, all output stores fit the
            // checked workspace. Only the split kernel takes the row width.
            unsafe {
                let mut launch = self.stream.launch_builder(&kernel);
                launch.arg(&part).arg(out);
                if split {
                    launch.arg(&width);
                }
                launch
                    .launch(grid(blocks * count / 8, 1, 256))
                    .map_err(cuda_error)?;
            }
            Ok(())
        })
    }

    fn split_input(&self, x: &Tensor, width: usize) -> Result<CudaSlice<u16>> {
        assert!(matches!(width, 4096 | H | 19968));
        assert!(x.len().is_multiple_of(width) && x.len() <= 2048 * width);
        let split = self
            .module
            .load_function("glimmer_split_input")
            .map_err(cuda_error)?;
        // SAFETY: validated projection widths are multiples of 256. One
        // thread per element writes both halves within that element's row.
        unsafe {
            let mut input = self.stream.alloc::<u16>(2 * x.len()).map_err(cuda_error)?;
            self.stream
                .launch_builder(&split)
                .arg(x)
                .arg(&mut input)
                .arg(&(width as u32))
                .launch(grid(x.len() / 256, 1, 256))
                .map_err(cuda_error)?;
            Ok(input)
        }
    }
    fn split_gemm(
        &self,
        blas: &CudaBlas,
        packed: &CudaSlice<u8>,
        input: &CudaSlice<u16>,
        y: &mut Tensor,
        width: usize,
    ) -> Result<()> {
        assert!(matches!(width, 4096 | H | 19968));
        let rows = input.len() / (2 * width);
        let blocks = width / 256;
        let cols = packed.len() / (blocks * 144);
        assert!((SPLIT_ROWS..=2048).contains(&rows) && input.len() == 2 * rows * width);
        assert!(width * cols <= H * 19968 && (blocks * cols).is_multiple_of(8));
        assert_eq!(y.len(), rows * cols);
        let [outputs, tokens, inputs] = [cols, rows, width].map(|d| i32::try_from(d).unwrap());
        let stride = 2 * inputs;
        // SAFETY: eight complete Q4_K blocks per expansion CTA, two halves
        // per weight. The split input contains two halves per activation.
        // The stream orders both initializations, both GEMMs and the frees.
        unsafe {
            let mut weights = self
                .stream
                .alloc::<u16>(2 * width * cols)
                .map_err(cuda_error)?;
            self.expansion::<u16>(packed, blocks)?(&mut weights, 0, cols)?;
            let (wp, _weights) = weights.device_ptr(&self.stream);
            let (xp, _input) = input.device_ptr(&self.stream);
            let (yp, _output) = y.device_ptr_mut(&self.stream);
            // Column-major W^T X writes row-major [rows,cols]. First
            // [Wh,Wl] dot [Xl,Xh], then add Wh dot Xh from the second
            // half of each input row. X is scaled by 1/32, residuals by
            // 2048. Restore both scales in F32; omit only Wl dot Xl.
            for (depth, offset, alpha, beta) in [
                (stride, 0, 1.0_f32 / 64., 0.0_f32),
                (inputs, 2 * width as u64, 32., 1.),
            ] {
                gemm_ex(
                    *blas.handle(),
                    CUBLAS_OP_T,
                    CUBLAS_OP_N,
                    outputs,
                    tokens,
                    depth,
                    (&raw const alpha).cast(),
                    wp as *const _,
                    CUDA_R_16F,
                    stride,
                    (xp + offset) as *const _,
                    CUDA_R_16F,
                    stride,
                    (&raw const beta).cast(),
                    yp as *mut _,
                    CUDA_R_32F,
                    outputs,
                    CUBLAS_COMPUTE_32F,
                    cublasGemmAlgo_t::CUBLAS_GEMM_DEFAULT,
                )
                .map_err(|e| RibnError::Execution(format!("Glimmer split GEMM: {e:?}")))?;
            }
        }
        Ok(())
    }
    fn norm(&self, x: &Tensor, weights: &CudaSlice<u8>, eps: f32) -> Result<Tensor> {
        let width = weights.len() / 4;
        assert!(matches!(width, H | 128) && weights.len() == width * 4);
        assert!(x.len().is_multiple_of(width));
        let rows = x.len() / width;

        // SAFETY: the norm launch below writes all rows before any read.
        let mut out = unsafe { self.stream.alloc::<f32>(x.len()) }.map_err(cuda_error)?;
        let kernel = self
            .module
            .load_function("glimmer_rms_norm")
            .map_err(cuda_error)?;
        // SAFETY: one 256-thread block per complete row, F32 weights span width.
        unsafe {
            self.stream
                .launch_builder(&kernel)
                .arg(x)
                .arg(weights)
                .arg(&mut out)
                .arg(&(width as u32))
                .arg(&eps)
                .launch(grid(rows, 1, 256))
                .map_err(cuda_error)?;
        }
        Ok(out)
    }
    fn add(&self, x: &mut Tensor, res: &Tensor) -> Result<()> {
        assert_eq!(x.len(), res.len());
        let n = x.len() as u32;
        let kernel = self
            .module
            .load_function("glimmer_residual_add")
            .map_err(cuda_error)?;
        // SAFETY: n covers both equal, non-aliasing F32 allocations.
        unsafe {
            self.stream
                .launch_builder(&kernel)
                .arg(x)
                .arg(res)
                .arg(&n)
                .launch(LaunchConfig::for_num_elems(n))
                .map_err(cuda_error)?;
        }
        Ok(())
    }
    fn silu(&self, gate: &Tensor, up: &Tensor) -> Result<Tensor> {
        assert_eq!(gate.len(), up.len());
        let n = gate.len() as u32;
        // SAFETY: the activation launch writes all n output elements.
        let mut out = unsafe { self.stream.alloc::<f32>(up.len()) }.map_err(cuda_error)?;
        let kernel = self
            .module
            .load_function("glimmer_silu_mul")
            .map_err(cuda_error)?;
        // SAFETY: both inputs and the independent output span n floats.
        unsafe {
            self.stream
                .launch_builder(&kernel)
                .arg(gate)
                .arg(up)
                .arg(&mut out)
                .arg(&n)
                .launch(LaunchConfig::for_num_elems(n))
                .map_err(cuda_error)?;
        }
        Ok(out)
    }
    fn attention(
        &self,
        step: Step,
        cache: &mut Tensor,
        q: &Tensor,
        k: &Tensor,
        v: &Tensor,
        gate: &Tensor,
    ) -> Result<Tensor> {
        let Step { base, extra, rows } = step;
        let cap = cache.len() / 512;
        assert!(matches!(cap, 2048 | 2050) && cache.len() == cap * 512);
        assert!(rows > 0 && base + extra + rows <= 2050);
        // Do not overwrite any key still needed by an earlier query in this launch.
        assert!(base + extra + rows <= 2048 || rows == 1);
        assert!(extra == 0 || base == 0);
        assert_eq!(q.len(), rows * 4096);
        assert_eq!(gate.len(), q.len());
        assert_eq!(k.len(), rows * 256);
        assert_eq!(v.len(), k.len());
        let append = self
            .module
            .load_function("glimmer_append")
            .map_err(cuda_error)?;
        // SAFETY: attention writes every head of each query before returning.
        let mut out = unsafe { self.stream.alloc::<f32>(q.len()) }.map_err(cuda_error)?;
        // SAFETY: checked steps never wrap within a multi-row append. Each slot holds
        // two 256-float vectors. Both attention variants read at most 2050
        // initialized slots, covering 32 heads of 128 values per query. All KV
        // offsets are multiples of 128 floats in a CUDA allocation, aligned for float4.
        unsafe {
            self.stream
                .launch_builder(&append)
                .arg(k)
                .arg(v)
                .arg(&mut *cache)
                .arg(&(base as u32))
                .arg(&(extra as u32))
                .arg(&(cap as u32))
                .launch(grid(rows + extra, 1, 128))
                .map_err(cuda_error)?;
            // Cached verification must reduce each query like one-token
            // decode. Limit the split workspace to one Glimmer draft block.
            if rows <= 16 && base + 1 >= SPLIT_KEYS {
                // SAFETY: each head has at least 128 keys, so none of its eight
                // partitions is empty. Each writes 128 values and two scalars
                // before the same-stream merge reads them and gates 128 outputs.
                let split = self
                    .module
                    .load_function("glimmer_attention_parts")
                    .map_err(cuda_error)?;
                let merge = self
                    .module
                    .load_function("glimmer_attention_merge")
                    .map_err(cuda_error)?;
                let mut parts = self
                    .stream
                    .alloc::<f32>(rows * 32 * 8 * 130)
                    .map_err(cuda_error)?;
                let mut config = grid(32, rows, 256);
                config.grid_dim.2 = 8;
                self.stream
                    .launch_builder(&split)
                    .arg(q)
                    .arg(&*cache)
                    .arg(&mut parts)
                    .arg(&(base as u32))
                    .arg(&(cap as u32))
                    .launch(config)
                    .map_err(cuda_error)?;
                self.stream
                    .launch_builder(&merge)
                    .arg(&parts)
                    .arg(gate)
                    .arg(&mut out)
                    .launch(grid(rows * 32, 1, 128))
                    .map_err(cuda_error)?;
                return Ok(out);
            }
            let attend = self
                .module
                .load_function("glimmer_attention")
                .map_err(cuda_error)?;
            self.stream
                .launch_builder(&attend)
                .arg(q)
                .arg(&*cache)
                .arg(gate)
                .arg(&mut out)
                .arg(&(base as u32))
                .arg(&(extra as u32))
                .arg(&(cap as u32))
                .launch(grid(8, rows, 256))
                .map_err(cuda_error)?;
        }
        Ok(out)
    }
}

#[derive(Clone, Copy)]
struct Step {
    base: usize,
    extra: usize,
    rows: usize,
}

struct Weights {
    tensors: BTreeMap<String, Arc<CudaSlice<u8>>>,
}
impl Weights {
    fn load(gpu: &Device, source: &mut Checkpoint, placement: Placement) -> Result<Self> {
        let mut tensors = BTreeMap::new();
        for name in source.decoder_weights() {
            if placement == Placement::Streamed && !name.starts_with("blk.0.") {
                continue;
            }
            let bytes = source.read_weight(&name)?;
            let tensor = gpu.stream.clone_htod(&bytes).map_err(cuda_error)?;
            tensors.insert(name, Arc::new(tensor));
        }
        gpu.stream.synchronize().map_err(cuda_error)?;
        Ok(Self { tensors })
    }

    fn get(&self, gpu: &Device, source: &mut Checkpoint, name: &str) -> Result<Arc<CudaSlice<u8>>> {
        if let Some(tensor) = self.tensors.get(name) {
            return Ok(Arc::clone(tensor));
        }
        #[cfg(test)]
        assert!(!gpu.planes, "cannot stream GGUF into a converted decoder");
        let bytes = source.read_weight(name)?;
        Ok(Arc::new(gpu.stream.clone_htod(&bytes).map_err(cuda_error)?))
    }
}

fn block(
    gpu: &Device,
    step: Step,
    cache: &mut Tensor,
    x: &mut Tensor,
    mut weight: impl FnMut(&str) -> Result<Arc<CudaSlice<u8>>>,
) -> Result<()> {
    let normalized = gpu.norm(x, &*weight("attn_norm")?, 1e-5)?;
    let (q, k, values, gate) = {
        let mut project = gpu.projections(&normalized, H);
        (
            project(&*weight("attn_q")?)?,
            project(&*weight("attn_k")?)?,
            project(&*weight("attn_v")?)?,
            project(&*weight("attn_gate")?)?,
        )
    };
    let query = gpu.norm(&q, &*weight("attn_q_norm")?, 1e-5)?;
    let key = gpu.norm(&k, &*weight("attn_k_norm")?, 1e-5)?;
    let attn = gpu.attention(step, cache, &query, &key, &values, &gate)?;
    let out = gpu.project(&*weight("attn_output")?, &attn, 4096)?;
    gpu.add(x, &gpu.norm(&out, &*weight("post_attention_norm")?, 1e-8)?)?;
    let normalized = gpu.norm(x, &*weight("ffn_norm")?, 1e-5)?;
    let (gate, up) = {
        let mut project = gpu.projections(&normalized, H);
        (
            project(&*weight("ffn_gate")?)?,
            project(&*weight("ffn_up")?)?,
        )
    };
    let down = gpu.project(&*weight("ffn_down")?, &gpu.silu(&gate, &up)?, 19968)?;
    gpu.add(x, &gpu.norm(&down, &*weight("post_ffw_norm")?, 1e-8)?)?;
    Ok(())
}

pub const WINDOW: usize = 2048;
pub const CONTEXT: usize = 2050;

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Placement {
    /// Retain layer zero and stage subsequent matrices individually.
    Streamed,
    /// Upload all decoder and output weights before the first step.
    Resident,
}

/// A single KV lane tied to its own weights and stream. A partially submitted
/// failed append invalidates the decoder, including for subsequent requests.
pub struct Decoder {
    gpu: Device,
    source: Checkpoint,
    retained: Weights,
    history: Vec<Tensor>,
    position: Option<usize>,
    #[cfg(test)]
    first_block: Option<Vec<Vec<f32>>>,
    #[cfg(test)]
    draft_taps: Option<Tensor>,
}

impl Decoder {
    pub fn new(source: Checkpoint, placement: Placement) -> Result<Self> {
        Self::load(source, Some(placement))
    }

    fn load(mut source: Checkpoint, requested: Option<Placement>) -> Result<Self> {
        let mut gpu = Device::new()?;
        // A previous decoder's CudaSlice drops enqueue frees on this stream.
        // Let the pool release them before selecting placement on reload.
        gpu.stream.synchronize().map_err(cuda_error)?;
        let fits = gpu.stream.context().mem_get_info().map_err(cuda_error)?.0 >= 18 << 30;
        let placement = requested.unwrap_or(if fits {
            Placement::Resident
        } else {
            Placement::Streamed
        });
        if placement == Placement::Resident && !fits {
            return Err(RibnError::OutOfMemory(
                "resident Glimmer requires 18 GiB free".into(),
            ));
        }
        // Keep the streamed path independent of the dense workspace and cuBLAS.
        // SAFETY: the probe only checks whether the dynamic library can be loaded.
        if placement == Placement::Resident && unsafe { cudarc::cublas::sys::is_culib_present() } {
            gpu.blas = Some(
                CudaBlas::new(gpu.stream.clone())
                    .map_err(|e| RibnError::Execution(format!("Glimmer cuBLAS: {e:?}")))?,
            );
        }
        let history = (0..52)
            .map(|i| {
                gpu.stream
                    .alloc_zeros(512 * if i % 4 == 3 { CONTEXT } else { WINDOW })
                    .map_err(cuda_error)
            })
            .collect::<Result<_>>()?;
        let retained = Weights::load(&gpu, &mut source, placement)?;
        Ok(Self {
            gpu,
            source,
            retained,
            history,
            position: Some(0),
            #[cfg(test)]
            first_block: None,
            #[cfg(test)]
            draft_taps: None,
        })
    }

    /// Begin a new sequence. Causal attention can only see slots written since reset.
    pub fn reset(&mut self) -> Result<()> {
        *self.position.as_mut().ok_or_else(failed)? = 0;
        Ok(())
    }

    /// Return last-token logits. Once the local window is full, append one
    /// token per call so a later query never evicts an earlier query's keys.
    pub fn append(&mut self, ids: &[u32]) -> Result<Vec<f32>> {
        self.append_raw(ids).map(OutputRow::into_logits)
    }

    fn append_raw(&mut self, ids: &[u32]) -> Result<OutputRow> {
        let base = self.position.ok_or_else(failed)?;
        let step = Step::checked(base, ids.len())?;
        let ids: Vec<_> = ids.iter().map(|&id| id as usize).collect();
        let mut rows = self.forward_raw(step, &ids, false)?;
        rows.pop().ok_or_else(failed)
    }

    fn forward_raw(&mut self, step: Step, ids: &[usize], all: bool) -> Result<Vec<OutputRow>> {
        let input = self.source.embeddings(ids)?;
        self.position = None;
        let gpu = &self.gpu;
        let mut x = gpu.stream.clone_htod(&input).map_err(cuda_error)?;
        for (layer, cache) in self.history.iter_mut().enumerate() {
            #[cfg(test)]
            if let Some(taps) = &mut self.draft_taps {
                tests::capture_tap(gpu, layer, &x, taps)?;
            }
            block(gpu, step, cache, &mut x, |name| {
                self.retained
                    .get(gpu, &mut self.source, &format!("blk.{layer}.{name}.weight"))
            })?;
            #[cfg(test)]
            if layer == 0 && self.first_block.is_some() {
                self.first_block = Some(gpu.read(&x, H)?);
            }
        }
        if !all && step.rows > 1 {
            x = gpu
                .stream
                .clone_dtod(&x.slice(x.len() - H..))
                .map_err(cuda_error)?;
        }
        let mut output = |name: &str| self.retained.get(gpu, &mut self.source, name);
        let normalized = gpu.norm(&x, &*output("output_norm.weight")?, 1e-5)?;
        let logits = gpu.project(&*output("output.weight")?, &normalized, H)?;
        // Validate before committing the append, even for scores that cannot win.
        let rows = gpu
            .read(&logits, VOCAB)?
            .into_iter()
            .map(OutputRow::checked)
            .collect::<Result<_>>()?;
        self.position = Some(step.base + step.extra + step.rows);
        Ok(rows)
    }
}

fn failed() -> RibnError {
    RibnError::Execution("Glimmer decoder invalid after failed submission".into())
}

impl Step {
    fn checked(base: usize, rows: usize) -> Result<Self> {
        if rows == 0 || rows > CONTEXT.saturating_sub(base) || (rows > 1 && base + rows > WINDOW) {
            return Err(RibnError::InvalidArgument(
                "invalid Glimmer append length".into(),
            ));
        }
        Ok(Self {
            base,
            rows,
            extra: 0,
        })
    }
}

mod runner;
pub use runner::Runner;

#[cfg(test)]
mod tests;
