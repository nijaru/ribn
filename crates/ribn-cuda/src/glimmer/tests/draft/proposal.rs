use super::*;
use std::path::Path;

fn lookup(table: &[u8], id: usize) -> [f32; RANK] {
    let bytes = &table[id * RANK * 2..(id + 1) * RANK * 2];
    std::array::from_fn(|i| {
        ribn_core::dtype::bf16_to_f32(u16::from_le_bytes([bytes[2 * i], bytes[2 * i + 1]]))
    })
}

#[test]
fn selector_chains_corrected_ids() {
    // Raw ties favor ID zero. Anchor 3 promotes ID 7; only 7 then promotes
    // ID 9. Consuming a rank or a raw winner instead would lose the chain.
    let mut table = vec![0; TOP * RANK * 2];
    let mut edge = |id: usize, rank: usize| {
        let start = (id * RANK + rank) * 2;
        table[start..start + 2].copy_from_slice(&0x3f80_u16.to_le_bytes());
    };
    edge(3, 0);
    edge(7, 1);
    let mut successor = vec![0; TOP * RANK * 2];
    for (id, rank) in [(7, 0), (9, 1)] {
        let start = (id * RANK + rank) * 2;
        successor[start..start + 2].copy_from_slice(&0x3f80_u16.to_le_bytes());
    }
    let draft = Context {
        weights: BTreeMap::new(),
        layers: vec![],
        predecessor: table,
        successor,
    };
    let logits = vec![candidates((0..TOP).map(|id| (id, 0.))); ROWS];
    let gates = vec![vec![1.; RANK]; ROWS];
    assert_eq!(draft.select(3, &logits, &gates, None), [3, 7, 9, 0]);
}

type Candidates = [(usize, f32); TOP];

fn candidates(values: impl Iterator<Item = (usize, f32)>) -> Candidates {
    let mut best = [(0, f32::NEG_INFINITY); TOP];
    for (id, value) in values {
        // Both input orders (full vocabulary and stable per-block sort)
        // encounter tied scores in increasing ID order.
        if value <= best[TOP - 1].1 {
            continue;
        }
        let i = best.partition_point(|&(_, s)| s >= value);
        best[i..].rotate_right(1);
        best[i] = (id, value);
    }
    best
}

fn shortlist(gpu: &Device, logits: &Tensor) -> Option<Vec<Candidates>> {
    const BLOCKS: usize = VOCAB.div_ceil(1024);
    const WIDTH: usize = 2 * TOP * BLOCKS;
    assert_eq!(logits.len(), ROWS * VOCAB);
    assert_eq!(TOP, 16);
    assert!(VOCAB.is_multiple_of(TOP) && VOCAB < (1 << 24));
    let kernel = gpu.module.load_function("glimmer_shortlist").unwrap();
    let mut out: Tensor = gpu.stream.alloc_zeros(ROWS * WIDTH).unwrap();
    // SAFETY: each block reads at most 1024 scores and writes TOP scores
    // and TOP exactly representable IDs. No padding can enter the final 16.
    unsafe {
        gpu.stream
            .launch_builder(&kernel)
            .arg(logits)
            .arg(&mut out)
            .arg(&(VOCAB as u32))
            .launch(grid(BLOCKS, ROWS, 256))
            .unwrap();
    }
    let data = gpu.stream.clone_dtoh(&out).unwrap();
    if !data.iter().all(|x| x.is_finite()) {
        return None;
    }
    Some(
        data.as_chunks::<WIDTH>()
            .0
            .iter()
            .map(|row| {
                candidates(
                    row.as_chunks::<{ 2 * TOP }>()
                        .0
                        .iter()
                        .flat_map(|block| (0..TOP).map(|i| (block[TOP + i] as usize, block[i]))),
                )
            })
            .collect(),
    )
}

#[test]
#[ignore = "requires CUDA"]
fn shortlist_preserves_ties_and_rejects_hidden_nonfinite_scores() {
    let gpu = Device::new().unwrap();
    let mut x = vec![-1.; ROWS * VOCAB];
    for id in (7..VOCAB).step_by(1021) {
        x[id] = 4.;
    }
    x[VOCAB..2 * VOCAB].fill(-0.);
    x[VOCAB + TOP] = 0.;
    x[ROWS * VOCAB - 1] = 1.;
    let run = |v: &[f32]| shortlist(&gpu, &gpu.stream.clone_htod(v).unwrap());
    let top = run(&x).unwrap();
    for (i, row) in x.as_chunks::<VOCAB>().0.iter().enumerate() {
        assert_eq!(top[i], candidates(row.iter().copied().enumerate()));
    }
    for bad in [f32::NAN, f32::NEG_INFINITY, f32::INFINITY] {
        x[ROWS * VOCAB - 2] = bad;
        assert!(run(&x).is_none());
    }
}

impl Context {
    fn select(
        &self,
        anchor: usize,
        logits: &[Candidates],
        gates: &[Vec<f32>],
        oracle: Option<&Path>,
    ) -> [usize; ROWS] {
        assert_eq!(logits.len(), ROWS);
        assert_eq!(gates.len(), ROWS);
        let mut tokens = [anchor; ROWS];
        let mut trace = Vec::new();
        for i in 1..ROWS {
            let ids = logits[i].map(|(id, _)| id);
            let mut pred = lookup(&self.predecessor, tokens[i - 1]);
            for (p, &gate) in pred.iter_mut().zip(&gates[i]) {
                *p *= gate;
            }
            let scores = logits[i].map(|(id, score)| {
                let successor = lookup(&self.successor, id);
                score + pred.iter().zip(successor).map(|(a, b)| a * b).sum::<f32>()
            });
            assert!(scores.iter().all(|x| x.is_finite()));
            tokens[i] = ids[reference::greedy(&scores)];
            if oracle.is_some() {
                let mut record = [ids.map(|id| id as f32), scores].concat();
                record.push(tokens[i] as f32);
                trace.push(record);
            }
        }
        if let Some(dir) = oracle {
            reference::compare(&dir.join("selector.f32"), &trace, 2 * TOP + 1, 1e-3);
        }
        tokens
    }

    pub(super) fn propose(
        &mut self,
        decoder: &mut Decoder,
        anchor: usize,
        oracle: Option<&Path>,
    ) -> [usize; ROWS] {
        let gpu = &decoder.gpu;
        let positions = Positions::new(gpu, decoder.position.unwrap(), ROWS);
        let input = reference::draft_input(&mut decoder.source, anchor).unwrap();
        let mut x = gpu.stream.clone_htod(&input).unwrap();
        assert_eq!(self.layers.len(), 5);
        for (i, cache) in self.layers.iter_mut().enumerate() {
            let weight = |part: &str| &self.weights[&format!("blk.{i}.{part}.weight")];
            let (conv, h) = Conv::new(gpu, &self.weights, &format!("blk.{i}.attn"), &x);
            let head = |part: &str| {
                let y = gpu.project(weight(part), &h, H).unwrap();
                gpu.norm(&y, weight(&format!("{part}_norm")), 1e-5).unwrap()
            };
            let query = head("attn_q");
            let k = head("attn_k");
            let v = gpu.project(weight("attn_v"), &h, H).unwrap();
            positions.store(gpu, cache, k, &v);
            let attn = positions.attend(gpu, cache, query);
            let out = gpu.project(weight("attn_output"), &attn, 4096).unwrap();
            conv.residual(gpu, &mut x, &out);

            let (conv, h) = Conv::new(gpu, &self.weights, &format!("blk.{i}.ffn"), &x);
            let gate = gpu.project(weight("ffn_gate"), &h, H).unwrap();
            let up = gpu.project(weight("ffn_up"), &h, H).unwrap();
            let mixed = gpu.silu(&gate, &up).unwrap();
            let down = gpu.project(weight("ffn_down"), &mixed, 19968).unwrap();
            conv.residual(gpu, &mut x, &down);
            if let Some(dir) = oracle {
                check_residual(
                    &dir.join(format!("residual{i}.f32")),
                    &gpu.read(&x, H).unwrap(),
                );
            }
        }
        let hidden = gpu
            .norm(&x, &self.weights["output_norm.weight"], 1e-5)
            .unwrap();
        let head = decoder
            .retained
            .get(gpu, &mut decoder.source, "output.weight")
            .unwrap();
        // The sidecar shares the target matrix but has no logit scale or softcap.
        let logits = gpu.project(&head, &hidden, H).unwrap();
        let gates = ops::bf16(gpu, &hidden, &self.weights["selector_hidden.weight"], RANK);
        let top = if gpu.planes {
            shortlist(gpu, &logits).expect("nonfinite assistant logits")
        } else {
            let full = gpu.read(&logits, VOCAB).unwrap();
            assert!(full.iter().flatten().all(|x| x.is_finite()));
            full.iter()
                .map(|row| candidates(row.iter().copied().enumerate()))
                .collect()
        };
        let gates = gpu.read(&gates, RANK).unwrap();
        assert!(gates.iter().flatten().all(|x| x.is_finite()));
        if let Some(dir) = oracle {
            let full = gpu.read(&logits, VOCAB).unwrap();
            reference::compare(&dir.join("assistant.f32"), &full, VOCAB, 1e-3);
            for (row, selected) in full.iter().zip(&top) {
                assert!(
                    candidates(row.iter().copied().enumerate()) == *selected,
                    "shortlist mismatch"
                );
            }
        }
        self.select(anchor, &top, &gates, oracle)
    }
}

// Large unnormalized residuals can exceed 19,000 (one F32 ULP > 1e-3).
// Report absolute errors and check a mixed bound here only, never on logits.
fn check_residual(path: &Path, rows: &[Vec<f32>]) {
    let bytes = std::fs::read(path).unwrap();
    assert_eq!(bytes.len(), ROWS * H * 4);
    assert_eq!(rows.len(), ROWS);
    let mut worst = 0_f32;
    let mut ratio = 0_f32;
    for (&a, b) in rows.iter().flatten().zip(bytes.as_chunks::<4>().0) {
        let b = f32::from_le_bytes(*b);
        assert!(a.is_finite() && b.is_finite());
        let err = (a - b).abs();
        worst = worst.max(err);
        ratio = ratio.max(err / (1e-3 + 1e-5 * b.abs()));
    }
    eprintln!(
        "{}: max abs {worst:e}, fraction of bound {ratio}",
        path.display()
    );
    assert!(ratio <= 1.);
}

#[test]
#[ignore = "requires resident CUDA, pinned target, DFlash and --full --draft oracle"]
fn noncausal_block() {
    let (target, _) = Checkpoint::verified(std::env::var_os("RIBN_GLIMMER_GGUF").unwrap()).unwrap();
    let decoder = Decoder::new(target, Placement::Resident).unwrap();
    let draft = Context::load(&decoder.gpu);
    check_block(decoder, draft);
}

#[test]
#[ignore = "requires resident CUDA, pinned target, DFlash and --full --draft oracle"]
fn packed_block() {
    let (target, _) = Checkpoint::verified(std::env::var_os("RIBN_GLIMMER_GGUF").unwrap()).unwrap();
    let (decoder, draft) = packed::pair(target);
    check_block(decoder, draft);
}

fn check_block(mut decoder: Decoder, mut draft: Context) {
    let dir = PathBuf::from(std::env::var_os("RIBN_GLIMMER_REFERENCE").unwrap());
    draft.reset(&decoder.gpu);
    decoder.draft_taps = Some(decoder.gpu.stream.alloc_zeros(ROWS * FC_WIDTH).unwrap());
    let rows = decoder.test_rows(Step::checked(0, ROWS).unwrap(), &reference::IDS, true);
    reference::compare(&dir.join("logits.f32"), &rows, VOCAB, 1e-3);
    let anchor = reference::greedy(rows.last().unwrap());
    let taps = decoder.draft_taps.take().unwrap();
    draft.inject(&decoder.gpu, &taps, 0);
    let prefix = |cache: &Tensor| {
        decoder
            .gpu
            .stream
            .clone_dtoh(&cache.slice(..ROWS * 2 * KV))
            .unwrap()
    };
    let before: Vec<_> = draft.layers.iter().map(prefix).collect();
    let expected = draft.propose(&mut decoder, anchor, Some(&dir));
    draft.check_suffix(&decoder.gpu, 2 * ROWS);
    for (cache, old) in draft.layers.iter().zip(before) {
        let now = decoder
            .gpu
            .stream
            .clone_dtoh(&cache.slice(..ROWS * 2 * KV))
            .unwrap();
        assert!(now.iter().zip(old).all(|(a, b)| a.to_bits() == b.to_bits()));
    }
    let mut times = Vec::new();
    for _ in 0..21 {
        let start = std::time::Instant::now();
        draft.inject(&decoder.gpu, &taps, 0);
        assert!(
            draft.propose(&mut decoder, anchor, None) == expected,
            "unstable proposals"
        );
        times.push(start.elapsed());
    }
    times.sort_unstable();
    eprintln!(
        "four-row injection + draft + selector: median {:?}",
        times[10]
    );
    assert_eq!(decoder.position, Some(ROWS));
    check_recovery(&mut decoder, &mut draft, anchor);
}

// Prescribe every possible commit length. A broken assistant cache can
// still yield perfect target logits via rejection, so compare it directly
// with a reconstruction that never saw the discarded inputs.
fn check_recovery(decoder: &mut Decoder, draft: &mut Context, anchor: usize) {
    for keep in 1..=ROWS {
        let append = |decoder: &mut Decoder, draft: &mut Context, ids: &[usize], count: usize| {
            let base = decoder.position.unwrap();
            decoder.draft_taps = Some(
                decoder
                    .gpu
                    .stream
                    .alloc_zeros(ids.len() * FC_WIDTH)
                    .unwrap(),
            );
            let rows = decoder
                .forward_raw(Step::checked(base, ids.len()).unwrap(), ids, true)
                .unwrap();
            decoder.position = Some(base + count);
            rounds::inject_prefix(draft, decoder, base);
            rows[count - 1].positive_greedy().unwrap() as usize
        };
        decoder.reset().unwrap();
        draft.reset(&decoder.gpu);
        append(decoder, draft, &reference::IDS, ROWS);
        let input = draft.propose(decoder, anchor, None);
        let next = append(decoder, draft, &input, keep);
        let actual = draft.propose(decoder, next, None);
        let length = (ROWS + keep) * 2 * KV;
        let snapshot = |decoder: &Decoder, draft: &Context| {
            draft
                .layers
                .iter()
                .map(|cache| {
                    decoder
                        .gpu
                        .stream
                        .clone_dtoh(&cache.slice(..length))
                        .unwrap()
                })
                .collect::<Vec<_>>()
        };
        let committed = snapshot(decoder, draft);
        decoder.reset().unwrap();
        draft.reset(&decoder.gpu);
        let mut last = 0;
        for id in reference::IDS.iter().chain(&input[..keep]) {
            last = append(decoder, draft, std::slice::from_ref(id), 1);
        }
        assert!(last == next, "anchor after {keep} inputs");
        for (a, b) in committed.iter().zip(snapshot(decoder, draft)) {
            assert!(
                a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits()),
                "cache after {keep} inputs"
            );
        }
        assert!(
            draft.propose(decoder, last, None) == actual,
            "proposals after {keep} inputs"
        );
    }
}
