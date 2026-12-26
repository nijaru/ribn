//! CPU numerical gate, not a serving executor. F32 activations and weights,
//! widened dot products. Keep only one packed projection resident at a time.
use super::{Checkpoint, H, gguf};
#[cfg(test)]
use rayon::prelude::*;
use ribn_core::dtype::fp16_to_f32;
use std::path::Path;

pub const IDS: [usize; 4] = [1, 42, 12345, 42];
const D: usize = 128;
type Rows = Vec<Vec<f32>>;

pub fn embeddings(weights: &mut Checkpoint, ids: &[usize]) -> Rows {
    use std::io::{Read, Seek, SeekFrom};
    let start = weights.entries["token_embd.weight"].start;
    let mut buf = vec![0; H / 256 * 144];
    ids.iter()
        .map(|id| {
            assert!(*id < super::VOCAB);
            weights
                .file
                .seek(SeekFrom::Start(start + (id * buf.len()) as u64))
                .unwrap();
            weights.file.read_exact(&mut buf).unwrap();
            let mut x = vec![0.; H];
            unpack(&buf, &mut x);
            rms(&mut x, &vec![1.; H], 1e-5);
            x
        })
        .collect()
}

fn unpack(bytes: &[u8], dst: &mut [f32]) {
    assert_eq!(bytes.len() * 256, dst.len() * 144);
    for (b, out) in bytes
        .as_chunks::<144>()
        .0
        .iter()
        .zip(dst.as_chunks_mut::<256>().0)
    {
        let d = fp16_to_f32(u16::from_le_bytes([b[0], b[1]]));
        let min = fp16_to_f32(u16::from_le_bytes([b[2], b[3]]));
        for (g, group) in out.as_chunks_mut::<32>().0.iter_mut().enumerate() {
            let (s, m) = gguf::scale_min(b, g);
            let scale = d * f32::from(s);
            let offset = min * f32::from(m);
            for (i, x) in group.iter_mut().enumerate() {
                let q = b[16 + g / 2 * 32 + i] >> (4 * (g % 2));
                *x = scale * f32::from(q & 15) - offset;
            }
        }
    }
}

fn dot(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b)
        .map(|(&x, &y)| f64::from(x) * f64::from(y))
        .sum::<f64>() as f32
}

fn rms(x: &mut [f32], weights: &[f32], eps: f32) {
    assert_eq!(x.len(), weights.len());
    let scale = (dot(x, x) / x.len() as f32 + eps).sqrt().recip();
    for (v, w) in x.iter_mut().zip(weights) {
        *v *= scale * w;
    }
}

fn combine(a: &mut Rows, b: Rows, op: impl Fn(f32, f32) -> f32) {
    assert_eq!(a.len(), b.len());
    for (row, other) in a.iter_mut().zip(b) {
        assert_eq!(row.len(), other.len());
        for (v, w) in row.iter_mut().zip(other) {
            *v = op(*v, w);
        }
    }
}

#[derive(Default)]
struct History {
    keys: Rows,
    values: Rows,
}
type Projection<'a> = dyn Fn(&[u8], &[Vec<f32>]) -> Rows + 'a;

struct Reference<'a> {
    weights: Checkpoint,
    projection: &'a Projection<'a>,
}

impl<'a> Reference<'a> {
    fn open(projection: &'a Projection<'a>) -> Self {
        Self {
            weights: Checkpoint::open(std::env::var_os("RIBN_GLIMMER_GGUF").unwrap()).unwrap(),
            projection,
        }
    }
    fn project(&mut self, name: &str, input: &Rows) -> Rows {
        let bytes = self.weights.read_weight(&format!("{name}.weight")).unwrap();
        (self.projection)(&bytes, input)
    }

    fn normalize(&mut self, name: &str, x: &mut Rows, eps: f32) {
        let w: Vec<_> = self
            .weights
            .read_weight(&format!("{name}.weight"))
            .unwrap()
            .as_chunks::<4>()
            .0
            .iter()
            .map(|b| f32::from_le_bytes(*b))
            .collect();
        for row in x {
            for head in row.chunks_mut(w.len()) {
                rms(head, &w, eps);
            }
        }
    }

    fn block(&mut self, layer: usize, mut x: Rows, cache: &mut History, extra: usize) -> Rows {
        let weight = |name: &str| format!("blk.{layer}.{name}");
        let mut h = x.clone();
        self.normalize(&weight("attn_norm"), &mut h, 1e-5);
        let mut q = self.project(&weight("attn_q"), &h);
        let mut k = self.project(&weight("attn_k"), &h);
        let values = self.project(&weight("attn_v"), &h);
        self.normalize(&weight("attn_q_norm"), &mut q, 1e-5);
        self.normalize(&weight("attn_k_norm"), &mut k, 1e-5);
        // Identical prefix values imply identical hidden rows, but RoPE still
        // needs a distinct absolute position for each cached key.
        let base = cache.keys.len();
        assert!(extra == 0 || base == 0);
        cache.keys.extend(std::iter::repeat_n(k[0].clone(), extra));
        cache
            .values
            .extend(std::iter::repeat_n(values[0].clone(), extra));
        cache.keys.extend(k);
        cache.values.extend(values);
        for (pos, key) in cache.keys.iter_mut().enumerate().skip(base) {
            rotate(key, pos);
        }
        for (i, row) in q.iter_mut().enumerate() {
            let pos = base + if i == 0 { 0 } else { extra + i };
            rotate(row, pos);
            attend(layer, pos, row, &cache.keys, &cache.values);
        }
        combine(&mut q, self.project(&weight("attn_gate"), &h), |a, g| {
            a / (1. + (-g).exp())
        });
        let mut out = self.project(&weight("attn_output"), &q);
        self.normalize(&weight("post_attention_norm"), &mut out, 1e-8);
        combine(&mut x, out, std::ops::Add::add);
        h.clone_from(&x);
        self.normalize(&weight("ffn_norm"), &mut h, 1e-5);
        let mut up = self.project(&weight("ffn_up"), &h);
        combine(&mut up, self.project(&weight("ffn_gate"), &h), |a, g| {
            a * g / (1. + (-g).exp())
        });
        let mut down = self.project(&weight("ffn_down"), &up);
        self.normalize(&weight("post_ffw_norm"), &mut down, 1e-8);
        combine(&mut x, down, std::ops::Add::add);
        x
    }
}

#[cfg(test)]
fn cpu(bytes: &[u8], input: &[Vec<f32>]) -> Rows {
    let width = input[0].len();
    let stride = width / 256 * 144;
    let mut columns = vec![0.; bytes.len() / stride * input.len()];
    columns
        .par_chunks_mut(input.len())
        .zip_eq(bytes.par_chunks_exact(stride))
        .for_each_init(
            || vec![0.; width],
            |w, (col, row)| {
                unpack(row, w);
                for (out, x) in col.iter_mut().zip(input) {
                    *out = dot(w, x);
                }
            },
        );
    (0..input.len())
        .map(|i| columns[i..].iter().step_by(input.len()).copied().collect())
        .collect()
}

fn attend(layer: usize, pos: usize, row: &mut [f32], keys: &Rows, values: &Rows) {
    let first = if layer % 4 == 3 {
        0
    } else {
        pos.saturating_sub(2047)
    };
    for (head, query) in row.as_chunks_mut::<D>().0.iter_mut().enumerate() {
        let start = head / 16 * D;
        let kv = start..start + D;
        let mut scores: Vec<_> = keys[first..=pos]
            .iter()
            .map(|key| dot(query, &key[kv.clone()]) / (D as f32).sqrt())
            .collect();
        let max = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        for s in &mut scores {
            *s = (*s - max).exp();
        }
        let sum = scores.iter().sum::<f32>();
        query.fill(0.);
        for (s, value) in scores.iter().zip(&values[first..=pos]) {
            for (a, b) in query.iter_mut().zip(&value[kv.clone()]) {
                *a += s / sum * b;
            }
        }
    }
}

#[test]
fn window_includes_current_token_and_skips_every_fourth_layer() {
    let mut keys = vec![vec![0.; D]; 2049];
    let mut values = keys.clone();
    // Equal logits except for token zero. A stale key alone changes the denominator.
    keys[0][0] = 10.;
    values[0][0] = 4096.;
    values[2048][0] = 2048.;
    let at = |layer, pos| {
        let mut query = [1.; D];
        attend(layer, pos, &mut query, &keys, &values);
        query[0]
    };
    assert!(at(0, 2047) > 2.);
    for layer in 0..52 {
        let result = at(layer, 2048);
        if (layer + 1) % 4 == 0 {
            assert!(result > 3.);
        } else {
            assert!((result - 1.).abs() < 1e-6);
        }
    }
}

fn rotate(row: &mut [f32], pos: usize) {
    for head in row.as_chunks_mut::<D>().0 {
        for (j, pair) in head.as_chunks_mut::<2>().0.iter_mut().enumerate() {
            let angle = pos as f32 * 500_000_f32.powf(-(j as f32) / 64.);
            let (s, c) = angle.sin_cos();
            (pair[0], pair[1]) = (pair[0] * c - pair[1] * s, pair[0] * s + pair[1] * c);
        }
    }
}

pub fn compare(path: &Path, actual: &[Vec<f32>], width: usize, tolerance: f32) {
    let bytes = std::fs::read(path).unwrap();
    assert_ne!(actual.len(), 0);
    assert_eq!(bytes.len(), actual.len() * width * 4);
    for (i, (row, expected)) in actual.iter().zip(bytes.chunks_exact(width * 4)).enumerate() {
        assert_eq!(row.len(), width);
        let mut worst = 0_f32;
        let expected: Vec<_> = expected
            .as_chunks::<4>()
            .0
            .iter()
            .map(|b| f32::from_le_bytes(*b))
            .collect();
        for (&a, &b) in row.iter().zip(&expected) {
            assert!(a.is_finite() && b.is_finite());
            worst = worst.max((a - b).abs());
        }
        eprintln!("{} position {i}: max abs {worst:e}", path.display());
        assert!(worst <= tolerance);
        if width == super::VOCAB {
            assert_eq!(greedy(row), greedy(&expected));
        }
    }
}

#[test]
#[ignore = "requires RIBN_GLIMMER_GGUF and RIBN_GLIMMER_REFERENCE from glimmer_reference.py --full"]
fn short_prompt() {
    check_short_prompt(&cpu);
}

/// Check packed `Q4_K` projections at the first block and final logits.
pub fn check_short_prompt(projection: &Projection<'_>) {
    let dir = std::path::PathBuf::from(std::env::var_os("RIBN_GLIMMER_REFERENCE").unwrap());
    let mut model = Reference::open(projection);
    let mut history = std::array::from_fn(|_| History::default());
    let logits = forward(&mut model, &IDS, &mut history, 0, Some(&dir));
    compare(&dir.join("logits.f32"), &logits, super::VOCAB, 1e-3);
}

fn forward(
    model: &mut Reference<'_>,
    ids: &[usize],
    history: &mut [History; 52],
    extra: usize,
    reference: Option<&Path>,
) -> Rows {
    let mut x = embeddings(&mut model.weights, ids);
    for (layer, cache) in history.iter_mut().enumerate() {
        x = model.block(layer, x, cache, extra);
        if layer == 0
            && let Some(dir) = reference
        {
            compare(&dir.join("block0.f32"), &x, H, 1e-4);
        }
    }
    model.normalize("output_norm", &mut x, 1e-5);
    let mut logits = model.project("output", &x);
    for v in logits.iter_mut().flatten() {
        *v = 20. * (*v * 0.196_116_13 / 20.).tanh();
    }
    logits
}

#[must_use]
pub fn greedy(row: &[f32]) -> usize {
    row.iter()
        .enumerate()
        .reduce(|a, b| if b.1 > a.1 { b } else { a })
        .unwrap()
        .0
}

#[test]
#[ignore = "requires glimmer_reference.py --full --window"]
fn cached_window() {
    check_cached_window(&cpu);
}

/// Check packed `Q4_K` projections across two greedy continuation steps.
pub fn check_cached_window(projection: &Projection<'_>) {
    let dir = std::path::PathBuf::from(std::env::var_os("RIBN_GLIMMER_REFERENCE").unwrap());
    let mut model = Reference::open(projection);
    let mut history = std::array::from_fn(|_| History::default());
    let mut logits = forward(&mut model, &IDS, &mut history, 2044, None);
    for step in 0..3 {
        let path = dir.join(format!("window{step}.f32"));
        let row = logits.last().unwrap();
        compare(&path, std::slice::from_ref(row), super::VOCAB, 1e-3);
        let token = greedy(row);
        eprintln!("position {} greedy {token}", 2047 + step);
        if step < 2 {
            logits = forward(&mut model, &[token], &mut history, 0, None);
        }
    }
}
