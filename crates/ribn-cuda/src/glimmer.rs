//! Packed decoder numerical qualification, not timing or serving.
use cudarc::driver::{CudaContext, CudaModule, CudaSlice, CudaStream, LaunchConfig, PushKernelArg};
use ribn_models::arch::glimmer::{Checkpoint, reference};
use std::{collections::BTreeMap, path::PathBuf, sync::Arc};

type Tensor = CudaSlice<f32>;
const H: usize = 6656;
const VOCAB: usize = 202_048;

fn grid(x: usize, y: usize, threads: u32) -> LaunchConfig {
    LaunchConfig {
        grid_dim: (x as u32, y as u32, 1),
        block_dim: (threads, 1, 1),
        shared_mem_bytes: 0,
    }
}

struct Device {
    stream: Arc<CudaStream>,
    module: Arc<CudaModule>,
}
impl Device {
    fn new() -> Self {
        let ctx = CudaContext::new(0).unwrap();
        Self {
            stream: ctx.default_stream(),
            module: ctx.load_module(crate::kernels().unwrap()).unwrap(),
        }
    }
    fn read(&self, x: &Tensor, width: usize) -> Vec<Vec<f32>> {
        assert!(x.len().is_multiple_of(width));
        self.stream
            .clone_dtoh(x)
            .unwrap()
            .chunks_exact(width)
            .map(<[f32]>::to_vec)
            .collect()
    }
    fn project(&self, packed: &CudaSlice<u8>, x: &Tensor, width: usize) -> Tensor {
        assert!(matches!(width, 4096 | H | 19968));
        let rows = x.len() / width;
        assert!((1..=2048).contains(&rows) && x.len() == rows * width);
        let blocks = width / 256;
        let stride = blocks * 144;
        assert!(packed.len().is_multiple_of(stride));
        let cols = packed.len() / stride;
        assert!((1..=VOCAB).contains(&cols));

        let mut y = self.stream.alloc_zeros(rows * cols).unwrap();
        let kernel = self.module.load_function("glimmer_q4k").unwrap();
        // SAFETY: one warp per output dot over complete 256-element blocks.
        unsafe {
            self.stream
                .launch_builder(&kernel)
                .arg(packed)
                .arg(x)
                .arg(&mut y)
                .arg(&(blocks as u32))
                .launch(grid(cols, rows, 32))
                .unwrap();
        }
        y
    }
    fn projection(&self, packed: &[u8], rows: &[Vec<f32>]) -> Vec<Vec<f32>> {
        let width = rows[0].len();
        assert!(rows.iter().all(|r| r.len() == width));
        let x = self.stream.clone_htod(&rows.concat()).unwrap();
        let weights = self.stream.clone_htod(packed).unwrap();
        let y = self.project(&weights, &x, width);
        self.read(&y, y.len() / rows.len())
    }
    fn norm(&self, x: &Tensor, weights: &CudaSlice<u8>, eps: f32) -> Tensor {
        let width = weights.len() / 4;
        assert!(matches!(width, H | 128) && weights.len() == width * 4);
        assert!(x.len().is_multiple_of(width));
        let rows = x.len() / width;

        let meta = self
            .stream
            .clone_htod(&[rows as u32, width as u32, eps.to_bits(), 0])
            .unwrap();
        let mut out = self.stream.alloc_zeros(x.len()).unwrap();
        let kernel = self.module.load_function("rms_norm").unwrap();
        // SAFETY: RmsNormMeta selects F32 weights and one 256-thread block per complete row.
        unsafe {
            self.stream
                .launch_builder(&kernel)
                .arg(x)
                .arg(weights)
                .arg(&mut out)
                .arg(&meta)
                .launch(grid(rows, 1, 256))
                .unwrap();
        }
        out
    }
    fn add(&self, x: &mut Tensor, res: &Tensor) {
        assert_eq!(x.len(), res.len());
        let n = x.len() as u32;
        let meta = self.stream.clone_htod(&[n, 1_f32.to_bits()]).unwrap();
        let kernel = self.module.load_function("residual_add").unwrap();
        // SAFETY: ResidualAddMeta describes equal, non-aliasing F32 allocations.
        unsafe {
            self.stream
                .launch_builder(&kernel)
                .arg(x)
                .arg(res)
                .arg(&meta)
                .launch(LaunchConfig::for_num_elems(n))
                .unwrap();
        }
    }
    fn silu(&self, gate: &Tensor, up: &Tensor) -> Tensor {
        assert_eq!(gate.len(), up.len());
        let n = gate.len() as u32;
        let meta = self.stream.clone_htod(&[1, n, 1]).unwrap();
        let mut out = self.stream.alloc_zeros(up.len()).unwrap();
        let kernel = self.module.load_function("silu_mul").unwrap();
        // SAFETY: ActMeta uses split inputs with n elements each, independent output.
        unsafe {
            self.stream
                .launch_builder(&kernel)
                .arg(gate)
                .arg(up)
                .arg(&mut out)
                .arg(&meta)
                .launch(LaunchConfig::for_num_elems(n))
                .unwrap();
        }
        out
    }
    fn attention(
        &self,
        step: Step,
        cache: &mut Tensor,
        q: &Tensor,
        k: &Tensor,
        v: &Tensor,
        gate: &Tensor,
    ) -> Tensor {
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
        let append = self.module.load_function("glimmer_append").unwrap();
        let attend = self.module.load_function("glimmer_attention").unwrap();
        let mut out = self.stream.alloc_zeros(q.len()).unwrap();
        // SAFETY: checked steps never wrap within a multi-row append. Each slot holds
        // two 256-float vectors. The next launch on this stream reads at most 2050
        // initialized slots and writes 32 disjoint 128-wide heads per query.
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
                .unwrap();
            self.stream
                .launch_builder(&attend)
                .arg(q)
                .arg(&*cache)
                .arg(gate)
                .arg(&mut out)
                .arg(&(base as u32))
                .arg(&(extra as u32))
                .arg(&(cap as u32))
                .launch(grid(32, rows, 256))
                .unwrap();
        }
        out
    }
}

#[derive(Clone, Copy)]
struct Step {
    base: usize,
    extra: usize,
    rows: usize,
}

// The two greedy tokens differ from the repeated prefix. Require exactly one
// slot to change in each layer, independently of the logit tolerance.
fn check_append(before: &[f32], after: &[f32], slot: usize) {
    assert_eq!(before.len(), after.len());
    let changed: Vec<_> = before
        .as_chunks::<512>()
        .0
        .iter()
        .zip(after.as_chunks::<512>().0)
        .enumerate()
        .filter_map(|(i, (a, b))| {
            a.iter()
                .zip(b)
                .any(|(x, y)| x.to_bits() != y.to_bits())
                .then_some(i)
        })
        .collect();
    assert_eq!(changed, [slot]);
}

// Cache complete layers only. The shared-device gate retains one layer to
// exercise reuse without needing to unload another service's weights.
#[derive(Default)]
struct Weights {
    tensors: BTreeMap<String, Arc<CudaSlice<u8>>>,
}
impl Weights {
    fn get(
        &mut self,
        gpu: &Device,
        source: &mut Checkpoint,
        name: String,
        keep: bool,
    ) -> Arc<CudaSlice<u8>> {
        if let Some(tensor) = self.tensors.get(&name) {
            return Arc::clone(tensor);
        }
        let bytes = source.read_weight(&name).unwrap();
        let tensor = Arc::new(gpu.stream.clone_htod(&bytes).unwrap());
        if keep {
            self.tensors.insert(name, Arc::clone(&tensor));
        }
        tensor
    }
}

fn block(
    gpu: &Device,
    step: Step,
    layer: usize,
    cache: &mut Tensor,
    x: &mut Tensor,
    mut weight: impl FnMut(&str) -> Arc<CudaSlice<u8>>,
) {
    let normalized = gpu.norm(x, &weight("attn_norm"), 1e-5);
    let q = gpu.project(&weight("attn_q"), &normalized, H);
    let k = gpu.project(&weight("attn_k"), &normalized, H);
    let values = gpu.project(&weight("attn_v"), &normalized, H);
    let gate = gpu.project(&weight("attn_gate"), &normalized, H);
    let query = gpu.norm(&q, &weight("attn_q_norm"), 1e-5);
    let key = gpu.norm(&k, &weight("attn_k_norm"), 1e-5);
    let before = (step.base != 0).then(|| gpu.stream.clone_dtoh(cache).unwrap());
    let attn = gpu.attention(step, cache, &query, &key, &values, &gate);
    if let Some(before) = before {
        let after = gpu.stream.clone_dtoh(cache).unwrap();
        let slot = if layer % 4 == 3 {
            step.base
        } else {
            step.base - 2048
        };
        check_append(&before, &after, slot);
    }
    let out = gpu.project(&weight("attn_output"), &attn, 4096);
    gpu.add(x, &gpu.norm(&out, &weight("post_attention_norm"), 1e-8));
    let normalized = gpu.norm(x, &weight("ffn_norm"), 1e-5);
    let gate = gpu.project(&weight("ffn_gate"), &normalized, H);
    let up = gpu.project(&weight("ffn_up"), &normalized, H);
    let down = gpu.project(&weight("ffn_down"), &gpu.silu(&gate, &up), 19968);
    gpu.add(x, &gpu.norm(&down, &weight("post_ffw_norm"), 1e-8));
}

#[derive(Clone, Copy)]
enum Case {
    Text,
    Short,
    Repeated,
    Long,
}

fn input(case: Case) -> (Checkpoint, Vec<usize>) {
    use ribn_core::TokenizerBridge;
    let path = std::env::var_os("RIBN_GLIMMER_GGUF").unwrap();
    if matches!(case, Case::Text) {
        let (weights, vocab) = Checkpoint::open_with_vocabulary(path).unwrap();
        let ids = vocab.encode("The capital of France is", true).unwrap();
        return (weights, ids.into_iter().map(|id| id as usize).collect());
    }
    let ids = if matches!(case, Case::Long) {
        (0..2048).map(long_id).collect()
    } else {
        reference::IDS.to_vec()
    };
    (Checkpoint::open(path).unwrap(), ids)
}

fn decoder(case: Case, resident: bool) {
    let dir = PathBuf::from(std::env::var_os("RIBN_GLIMMER_REFERENCE").unwrap());
    let (mut weights, mut ids) = input(case);
    let gpu = Device::new();
    if resident {
        assert!(
            gpu.stream.context().mem_get_info().unwrap().0 >= 18 << 30,
            "resident gate requires 18 GiB free"
        );
    }
    let mut history: Vec<Tensor> = (0..52)
        .map(|i| {
            gpu.stream
                .alloc_zeros(512 * if i % 4 == 3 { 2050 } else { 2048 })
                .unwrap()
        })
        .collect();
    let mut retained = Weights::default();
    let window = matches!(case, Case::Repeated | Case::Long);
    let long = matches!(case, Case::Long);
    let mut base = 0;
    let mut teacher_forced = Vec::new();
    for turn in 0..=if window { 2 } else { 0 } {
        let extra = if matches!(case, Case::Repeated) && turn == 0 {
            2044
        } else {
            0
        };
        let step = Step {
            base,
            extra,
            rows: ids.len(),
        };
        let input = reference::embeddings(&mut weights, &ids).concat();
        let mut x = gpu.stream.clone_htod(&input).unwrap();
        for (layer, cache) in history.iter_mut().enumerate() {
            let weight = |name: &str| {
                retained.get(
                    &gpu,
                    &mut weights,
                    format!("blk.{layer}.{name}.weight"),
                    resident || layer == 0,
                )
            };
            block(&gpu, step, layer, cache, &mut x, weight);
            if layer == 0 && matches!(case, Case::Short) {
                reference::compare(&dir.join("block0.f32"), &gpu.read(&x, H), H, 1e-4);
            }
        }
        // Avoid materializing a full prompt by vocabulary tensor.
        let last;
        let output_input = if window {
            last = gpu.stream.clone_dtod(&x.slice(x.len() - H..)).unwrap();
            &last
        } else {
            &x
        };
        let mut output_weight =
            |name: &str| retained.get(&gpu, &mut weights, name.to_owned(), resident);
        let normalized = gpu.norm(output_input, &output_weight("output_norm.weight"), 1e-5);
        let logits = gpu.project(&output_weight("output.weight"), &normalized, H);
        assert_eq!(retained.tensors.len(), if resident { 730 } else { 14 });
        let mut rows = gpu.read(&logits, VOCAB);
        for val in rows.iter_mut().flatten() {
            *val = 20. * (*val * 0.196_116_13 / 20.).tanh();
        }
        if long {
            teacher_forced.push(rows.pop().unwrap());
            base += ids.len();
            ids = vec![long_id(base)];
        } else if window {
            let row = rows.last().unwrap();
            reference::compare(
                &dir.join(format!("window{turn}.f32")),
                std::slice::from_ref(row),
                VOCAB,
                1e-3,
            );
            base += extra + ids.len();
            ids = vec![reference::greedy(row)];
        } else {
            let file = if matches!(case, Case::Text) {
                "text.f32"
            } else {
                "logits.f32"
            };
            reference::compare(&dir.join(file), &rows, VOCAB, 1e-3);
        }
    }
    if long {
        reference::compare(&dir.join("long.f32"), &teacher_forced, VOCAB, 1e-3);
    }
}

#[test]
#[ignore = "requires idle CUDA GPU, pinned GGUF and glimmer_reference.py --full"]
fn short_prompt() {
    let gpu = Device::new();
    reference::check_short_prompt(&|w, x| gpu.projection(w, x));
}
#[test]
#[ignore = "requires idle CUDA GPU, pinned GGUF and glimmer_reference.py --full --window"]
fn cached_window() {
    let gpu = Device::new();
    reference::check_cached_window(&|w, x| gpu.projection(w, x));
}
#[test]
#[ignore = "requires idle CUDA GPU, pinned GGUF and glimmer_reference.py --full"]
fn device_blocks() {
    decoder(Case::Short, false);
}
#[test]
#[ignore = "requires idle CUDA GPU, pinned GGUF and glimmer_reference.py --full --window"]
fn device_window() {
    decoder(Case::Repeated, false);
}

#[test]
#[ignore = "requires idle CUDA GPU, pinned GGUF and glimmer_reference.py --full --text"]
fn device_text() {
    decoder(Case::Text, false);
}

fn long_id(pos: usize) -> usize {
    (pos * 7919 + 17) % 100_000
}

#[test]
#[ignore = "requires idle CUDA GPU, pinned GGUF and glimmer_reference.py --full --long"]
fn device_long() {
    decoder(Case::Long, false);
}

#[test]
#[ignore = "requires 18 GiB free on idle CUDA GPU and glimmer_reference.py --full --long"]
fn resident_long() {
    decoder(Case::Long, true);
}
