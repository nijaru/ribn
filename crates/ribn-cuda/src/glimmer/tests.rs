use super::*;
use ribn_models::arch::glimmer::{Vocabulary, reference};
use std::path::PathBuf;

mod draft;
pub(super) use draft::capture_tap;

impl Decoder {
    fn test_rows(&mut self, step: Step, ids: &[usize], all: bool) -> Vec<Vec<f32>> {
        self.forward_raw(step, ids, all)
            .unwrap()
            .into_iter()
            .map(OutputRow::into_logits)
            .collect()
    }
}

impl Device {
    fn projection(&self, packed: &[u8], rows: &[Vec<f32>]) -> Vec<Vec<f32>> {
        let width = rows[0].len();
        assert!(rows.iter().all(|r| r.len() == width));
        let x = self.stream.clone_htod(&rows.concat()).unwrap();
        let weights = self.stream.clone_htod(packed).unwrap();
        let y = self.project(&weights, &x, width).unwrap();
        self.read(&y, y.len() / rows.len()).unwrap()
    }
}

// Require exactly one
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
    let (weights, ids) = input(case);
    let placement = if resident {
        Placement::Resident
    } else {
        Placement::Streamed
    };
    check_decoder(
        Decoder::new(weights, placement).unwrap(),
        ids,
        case,
        resident,
    );
}

fn check_decoder(mut decoder: Decoder, mut ids: Vec<usize>, case: Case, resident: bool) {
    let dir = PathBuf::from(std::env::var_os("RIBN_GLIMMER_REFERENCE").unwrap());
    assert_eq!(
        decoder.gpu.blas.is_some(),
        resident,
        "resident gate requires cuBLAS"
    );
    assert_eq!(
        decoder.retained.tensors.len(),
        if resident { 730 } else { 14 }
    );
    let mut teacher_forced = Vec::new();
    let turns = if matches!(case, Case::Short) { 1 } else { 3 };
    for turn in 0..turns {
        let base = decoder.position.unwrap();
        let before = (turn > 0).then(|| {
            decoder
                .history
                .iter()
                .map(|kv| decoder.gpu.stream.clone_dtoh(kv).unwrap())
                .collect::<Vec<_>>()
        });
        let mut rows = if turn == 0 && !matches!(case, Case::Long) {
            let mut step = Step::checked(0, ids.len()).unwrap();
            if matches!(case, Case::Repeated) {
                step.extra = 2044;
            }
            if matches!(case, Case::Short) {
                decoder.first_block = Some(Vec::new());
            }
            decoder.test_rows(step, &ids, !matches!(case, Case::Repeated))
        } else {
            vec![
                decoder
                    .append(&ids.iter().map(|&id| id as u32).collect::<Vec<_>>())
                    .unwrap(),
            ]
        };
        assert_eq!(
            decoder.retained.tensors.len(),
            if resident { 730 } else { 14 }
        );
        if let Some(before) = before {
            for (kv, prior) in decoder.history.iter().zip(before) {
                check_append(
                    &prior,
                    &decoder.gpu.stream.clone_dtoh(kv).unwrap(),
                    base % (kv.len() / 512),
                );
            }
        }
        if let Some(block) = decoder.first_block.take() {
            reference::compare(&dir.join("block0.f32"), &block, H, 1e-4);
        }
        let last = rows.last().unwrap();
        if matches!(case, Case::Long) {
            ids = vec![long_id(decoder.position.unwrap())];
            teacher_forced.push(rows.pop().unwrap());
            continue;
        }
        let (file, actual) = match case {
            Case::Short => ("logits.f32".to_owned(), rows.as_slice()),
            Case::Text if turn == 0 => ("text.f32".to_owned(), rows.as_slice()),
            Case::Text => (format!("text{turn}.f32"), std::slice::from_ref(last)),
            Case::Repeated => (format!("window{turn}.f32"), std::slice::from_ref(last)),
            Case::Long => unreachable!(),
        };
        reference::compare(&dir.join(file), actual, VOCAB, 1e-3);
        ids = vec![reference::greedy(last)];
    }
    if matches!(case, Case::Long) {
        reference::compare(&dir.join("long.f32"), &teacher_forced, VOCAB, 1e-3);
        if resident {
            check_tiled_outputs(&mut decoder);
            check_cached_prefill(&mut decoder);
            for boundary in [SGEMM_ROWS, SPLIT_KEYS, 160, PREFILL_ROWS, 512] {
                check_split_boundary(&mut decoder, boundary);
            }
        }
    }
    if matches!(case, Case::Text) {
        let pos = decoder.position;
        assert!(decoder.append(&[VOCAB as u32]).is_err());
        assert!(decoder.append(&[]).is_err());
        assert_eq!(decoder.position, pos);
        decoder.reset().unwrap();
        let row = decoder.append(&[200_000]).unwrap();
        let bytes = std::fs::read(dir.join("text.f32")).unwrap();
        assert_eq!(row.len(), VOCAB);
        for (&x, &b) in row.iter().zip(bytes[..4 * VOCAB].as_chunks::<4>().0) {
            assert!((x - f32::from_le_bytes(b)).abs() < 1e-3);
        }
    }
}

#[test]
#[ignore = "requires 18 GiB free on idle CUDA GPU and the pinned GGUF"]
fn resident_reload() {
    for _ in 0..2 {
        let (weights, _) = input(Case::Long);
        let decoder = Decoder::load(weights, None).unwrap();
        assert_eq!(decoder.retained.tensors.len(), 730);
    }
}

#[test]
#[ignore = "requires exclusive 24 GiB CUDA GPU, pinned GGUF and --full --long reference"]
fn resident_admission() {
    const FLOOR: usize = 18 << 30;
    let (weights, ids) = input(Case::Long);
    let gpu = Device::new().unwrap();
    let free = || {
        gpu.stream.synchronize().unwrap();
        gpu.stream.context().mem_get_info().unwrap().0
    };
    // Leave a small allowance for allocator granularity. Refuse to fill
    // arbitrary larger devices just to reproduce the 24 GiB admission gate.
    let reserve = free().checked_sub(FLOOR + (16 << 20)).unwrap();
    assert!((1..=6 << 30).contains(&reserve));
    let pressure = gpu.stream.alloc_zeros::<u8>(reserve).unwrap();
    let available = free();
    eprintln!("free before automatic load: {} MiB", available >> 20);
    assert!((FLOOR..=FLOOR + (32 << 20)).contains(&available));
    let mut decoder = Decoder::load(weights, None).unwrap();
    assert_eq!(decoder.retained.tensors.len(), 730);
    assert!(decoder.gpu.blas.is_some());
    let mut rows = Vec::new();
    rows.push(
        decoder
            .append(&ids.into_iter().map(|id| id as u32).collect::<Vec<_>>())
            .unwrap(),
    );
    for pos in WINDOW..CONTEXT {
        rows.push(decoder.append(&[long_id(pos) as u32]).unwrap());
    }
    let dir = PathBuf::from(std::env::var_os("RIBN_GLIMMER_REFERENCE").unwrap());
    reference::compare(&dir.join("long.f32"), &rows, VOCAB, 1e-3);
    drop(pressure);
}

// Check the full strided destination, including partial FFN tiles. The
// end-to-end gates normally read logits for only the final prompt row.
fn check_tiled_outputs(decoder: &mut Decoder) {
    let gpu = &mut decoder.gpu;
    for (name, width, cols) in [
        ("attn_output", 4096, H),
        ("ffn_up", H, 19968),
        ("ffn_down", 19968, H),
    ] {
        let weight = &decoder.retained.tensors[&format!("blk.0.{name}.weight")];
        let input: Vec<_> = (0..33 * width)
            .map(|i| (long_id(i) as f32 - 50000.) / 50000.)
            .collect();
        let x = gpu.stream.clone_htod(&input).unwrap();
        let project = |device: &Device| {
            let y = device.project(weight, &x, width).unwrap();
            assert_eq!(y.len(), 33 * cols);
            device.read(&y, cols).unwrap()
        };
        let tiled = project(gpu);
        let blas = gpu.blas.take().unwrap();
        let packed = project(gpu);
        // Each row must retain the single-row reduction order. Exercise
        // the pair, a full quad, and every partial quad width after one
        // complete tile. Compare all columns, not just the greedy choice.
        let solo: Vec<_> = input
            .chunks_exact(width)
            .take(7)
            .map(|row| {
                let x = gpu.stream.clone_htod(row).unwrap();
                let y = gpu.project(weight, &x, width).unwrap();
                gpu.stream.clone_dtoh(&y).unwrap()
            })
            .collect();
        for rows in 2..=7 {
            let x = gpu.stream.clone_htod(&input[..rows * width]).unwrap();
            let y = gpu.project(weight, &x, width).unwrap();
            let actual = gpu.read(&y, cols).unwrap();
            assert_eq!(actual.len(), rows);
            for (a, b) in actual.iter().zip(&solo) {
                assert_eq!(a.len(), cols);
                assert!(
                    a.iter()
                        .zip(b)
                        .all(|(x, y)| x.is_finite() && x.to_bits() == y.to_bits()),
                    "{name}: {rows} packed rows"
                );
            }
        }
        gpu.blas = Some(blas);
        for (a, b) in tiled.iter().flatten().zip(packed.iter().flatten()) {
            assert!((a - b).abs() < 1e-3, "{name}: {a} vs {b}");
        }
    }
}

// A cached chunk uses grouped projections with the offset-aware attention
// kernel, not the zero-based tiled path. Compare both it and the next query.
fn check_cached_prefill(decoder: &mut Decoder) {
    let ids: Vec<_> = (0..=2 * PREFILL_ROWS).map(|i| long_id(i) as u32).collect();
    let (prompt, last) = ids.split_at(ids.len() - 1);
    decoder.reset().unwrap();
    let full = decoder.append(prompt).unwrap();
    let next = decoder.append(last).unwrap();
    decoder.reset().unwrap();
    decoder.append(&prompt[..PREFILL_ROWS]).unwrap();
    let chunk = decoder.append(&prompt[PREFILL_ROWS..]).unwrap();
    let after = decoder.append(last).unwrap();
    for (a, b) in [(full, chunk), (next, after)] {
        assert_eq!(reference::greedy(&a), reference::greedy(&b));
        assert_eq!(a.len(), VOCAB);
        assert_eq!(b.len(), VOCAB);
        assert!(a.iter().zip(b).all(|(x, y)| (x - y).abs() < 1e-3));
    }
}

fn check_split_boundary(decoder: &mut Decoder, boundary: usize) {
    decoder.reset().unwrap();
    let ids: Vec<_> = (0..=boundary).map(|i| long_id(i) as u32).collect();
    // Compare one-shot prefill with single-token appends on both sides
    // of the attention and projection dispatch thresholds.
    decoder.append(&ids[..boundary - 2]).unwrap();
    let expected = [
        decoder.append(&ids[boundary - 2..boundary - 1]).unwrap(),
        decoder.append(&ids[boundary - 1..boundary]).unwrap(),
        decoder.append(&ids[boundary..=boundary]).unwrap(),
    ];
    for (extra, reference) in expected.iter().enumerate() {
        decoder.reset().unwrap();
        let rows = boundary - 1 + extra;
        let actual = decoder.append(&ids[..rows]).unwrap();
        assert_eq!(actual.len(), VOCAB);
        assert_eq!(reference.len(), VOCAB);
        assert!(
            actual
                .iter()
                .chain(reference)
                .all(|value| value.is_finite())
        );
        assert_eq!(reference::greedy(&actual), reference::greedy(reference));
        let worst = actual
            .iter()
            .zip(reference)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        eprintln!("{rows} rows: max abs {worst:e}");
        assert!(worst < 1e-3);
    }
}

// Capture and replay are separate ignored tests: a verification run must
// never silently create or overwrite its own reference.
#[test]
#[ignore = "requires a trusted CUDA build and a new RIBN_GLIMMER_REPLAY path"]
fn capture_decode() {
    capture("RIBN_GLIMMER_REPLAY", decode_history);
}

#[test]
#[ignore = "requires a trusted CUDA build and a new RIBN_GLIMMER_PREFILL_REPLAY path"]
fn capture_decode_prefill() {
    capture("RIBN_GLIMMER_PREFILL_REPLAY", prefill_histories);
}

type History = fn(&mut dyn FnMut(usize, &[f32]) -> usize);

fn capture(variable: &str, history: History) {
    use std::io::{BufWriter, Write};
    let file = std::fs::File::create_new(std::env::var_os(variable).unwrap()).unwrap();
    let mut writer = BufWriter::new(file);
    history(&mut |_, row| {
        for value in row {
            writer.write_all(&value.to_le_bytes()).unwrap();
        }
        reference::greedy(row)
    });
    writer.flush().unwrap();
}

#[test]
#[ignore = "requires resident CUDA and RIBN_GLIMMER_REPLAY captured by the baseline"]
fn replay_decode() {
    replay("RIBN_GLIMMER_REPLAY", decode_history);
}

#[test]
#[ignore = "requires resident CUDA and RIBN_GLIMMER_PREFILL_REPLAY captured by the baseline"]
fn replay_decode_prefill() {
    replay("RIBN_GLIMMER_PREFILL_REPLAY", prefill_histories);
}

fn replay(variable: &str, history: History) {
    use std::io::{BufReader, Read};
    let file = std::fs::File::open(std::env::var_os(variable).unwrap()).unwrap();
    let mut reader = BufReader::new(file);
    let mut bytes = vec![0; VOCAB * 4];
    let mut worst = 0.0_f32;
    let mut count = 0;
    let mut worst_step = 0;
    history(&mut |step, row| {
        assert_eq!(step, count);
        count += 1;
        reader.read_exact(&mut bytes).unwrap();
        let expected: Vec<_> = bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&b| f32::from_le_bytes(b))
            .collect();
        assert!(expected.iter().all(|v| v.is_finite()));
        for (a, b) in row.iter().zip(&expected) {
            let error = (a - b).abs();
            if error > worst {
                worst = error;
                worst_step = step;
            }
        }
        let next = reference::greedy(&expected);
        assert_eq!(reference::greedy(row), next, "step {step}");
        next
    });
    assert_eq!(reader.read(&mut [0]).unwrap(), 0);
    eprintln!("{count} rows: max abs {worst:e}");
    assert!(worst < 1e-3, "step {worst_step}: max abs {worst:e}");
}

fn decode_fixture() -> (Decoder, Vec<u32>) {
    use ribn_core::text::TokenChat;
    let path = std::env::var_os("RIBN_GLIMMER_GGUF").unwrap();
    let (weights, vocab) = Checkpoint::open_with_vocabulary(path).unwrap();
    // Same fixed-date, zero-padding case as the model's prompt digest test.
    let prompt = vocab
        .prepare(
            &[
                ("system", "Current date: 2026-12-25."),
                (
                    "user",
                    "Write every integer from 1 through 200 in order, separated by commas.",
                ),
            ],
            Some("low"),
        )
        .unwrap();
    assert_eq!(prompt.ids.len(), 168);
    let decoder = Decoder::new(weights, Placement::Resident).unwrap();
    assert!(decoder.gpu.blas.is_some());
    (decoder, prompt.ids)
}

// The short replay never reaches the dense long-prefill path. Compare the
// last prompt row and four cached continuations per independently reset chat.
fn prefill_histories(next: &mut dyn FnMut(usize, &[f32]) -> usize) {
    prefill_with(next, |weights| {
        Decoder::new(weights, Placement::Resident).unwrap()
    });
}

fn prefill_with(
    next: &mut dyn FnMut(usize, &[f32]) -> usize,
    prepare: impl FnOnce(Checkpoint) -> Decoder,
) {
    let (weights, vocab) = prefill_checkpoint();
    run_prefill(prepare(weights), prefill_prompts(&vocab), next);
}

fn run_prefill(
    mut decoder: Decoder,
    prompts: impl IntoIterator<Item = Vec<u32>>,
    next: &mut dyn FnMut(usize, &[f32]) -> usize,
) {
    assert!(decoder.gpu.blas.is_some());
    for (case, mut ids) in prompts.into_iter().enumerate() {
        decoder.reset().unwrap();
        for i in 0..5 {
            let row = decoder.append(&ids).unwrap();
            assert_eq!(row.len(), VOCAB);
            assert!(row.iter().all(|x| x.is_finite()));
            ids = vec![next(case * 5 + i, &row) as u32];
        }
    }
}

// Export only the fixed input prompts. The independent oracle obtains
// teacher-forced continuation inputs from a separate trusted capture.
#[test]
#[ignore = "requires pinned target and a new reference directory"]
fn capture_decode_prefill_prompts() {
    write_prompts(&prefill_prompts(&prefill_checkpoint().1));
}

fn write_prompts(prompts: &[Vec<u32>]) {
    let dir = PathBuf::from(std::env::var_os("RIBN_GLIMMER_REFERENCE").unwrap());
    let file = std::fs::File::create_new(dir.join("prefill-prompts.json")).unwrap();
    serde_json::to_writer(file, prompts).unwrap();
}

fn prefill_checkpoint() -> (Checkpoint, Vocabulary) {
    Checkpoint::open_with_vocabulary(std::env::var_os("RIBN_GLIMMER_GGUF").unwrap()).unwrap()
}

fn prefill_prompts(vocab: &Vocabulary) -> [Vec<u32>; 6] {
    use ribn_core::text::TokenChat;
    let count = "Write every integer from 1 through 200 in order, separated by commas.";
    [
        (384, 552, count),
        (896, 1064, count),
        (1632, 1800, count),
        (896, 1056, "Reply with just the number 7."),
        (480, 643, "Write a Rust iterator that flattens a tree."),
        (1400, 1557, "What causes an eclipse?"),
    ]
    .map(|(padding, length, task)| {
        let text = "context ".repeat(padding) + task;
        let prompt = vocab
            .prepare(
                &[("system", "Current date: 2026-12-26."), ("user", &text)],
                Some("low"),
            )
            .unwrap();
        assert_eq!(prompt.ids.len(), length);
        prompt.ids
    })
}

// A separate control with varying observations rather than single-token
// padding. Never append these rows to the historical six-chat replay.
fn observation_prompts(vocab: &Vocabulary) -> [Vec<u32>; 3] {
    use ribn_core::text::TokenChat;
    use std::fmt::Write;

    let cases = [
        (
            64,
            1010,
            "Which station reported the highest temperature? Return its name only.",
        ),
        (
            101,
            1494,
            "Write a short Python function that reads these observations and reports the lowest humidity.",
        ),
        (
            114,
            1662,
            "What is the difference between temperature and humidity? Explain in two sentences.",
        ),
    ];
    cases.map(|(count, length, task)| {
        let mut text = String::from(
            "Observation log: station, temperature in C, relative humidity in percent.\n",
        );
        for j in 0..count {
            let temperature = (17 * j + 11) % 47;
            let humidity = 25 + (j * 31 + 7) % 73;
            writeln!(text, "Station {}: {temperature} C, {humidity}% RH.", j + 1).unwrap();
        }
        text.push_str(task);
        let prompt = vocab
            .prepare(
                &[("system", "Current date: 2026-12-27."), ("user", &text)],
                Some("low"),
            )
            .unwrap();
        assert_eq!(prompt.ids.len(), length);
        prompt.ids
    })
}

#[test]
#[ignore = "requires pinned target and a new reference directory"]
fn capture_observation_prompts() {
    write_prompts(&observation_prompts(&prefill_checkpoint().1));
}

#[test]
#[ignore = "requires resident CUDA and a new RIBN_GLIMMER_OBSERVATIONS path"]
fn capture_observations() {
    capture("RIBN_GLIMMER_OBSERVATIONS", |next| {
        let (weights, vocab) = prefill_checkpoint();
        run_prefill(
            Decoder::new(weights, Placement::Resident).unwrap(),
            observation_prompts(&vocab),
            next,
        );
    });
}

// Both fixtures must come from one candidate, not the best run per suite.
#[test]
#[ignore = "requires resident CUDA and a new RIBN_GLIMMER_CANDIDATE path"]
fn capture_prefill_candidate() {
    capture("RIBN_GLIMMER_CANDIDATE", |next| {
        let path = std::env::var_os("RIBN_GLIMMER_GGUF").unwrap();
        let (weights, vocab) = Checkpoint::verified(path).unwrap();
        let prompts = prefill_prompts(&vocab)
            .into_iter()
            .chain(observation_prompts(&vocab));
        run_prefill(
            Decoder::new(weights, Placement::Resident).unwrap(),
            prompts,
            next,
        );
    });
}

fn decode_history(next: &mut dyn FnMut(usize, &[f32]) -> usize) {
    let (mut decoder, mut ids) = decode_fixture();
    for step in 0..=128 {
        let raw = decoder.append_raw(&ids).unwrap();
        let winner = raw.positive_greedy();
        let row = raw.into_logits();
        if let Some(id) = winner {
            assert_eq!(id as usize, reference::greedy(&row));
        }
        assert_eq!(row.len(), VOCAB);
        assert!(row.iter().all(|v| v.is_finite()));
        ids = vec![next(step, &row) as u32];
    }
}

// Target-only cost with perfect proposals. Compare every row, not just the
// bonus token. No proposal model, speculative scheduler or public rewind API.
#[test]
#[ignore = "requires resident CUDA and RIBN_GLIMMER_REPLAY captured by the baseline"]
fn replay_decode_blocks() {
    let bytes = std::fs::read(std::env::var_os("RIBN_GLIMMER_REPLAY").unwrap()).unwrap();
    assert_eq!(bytes.len(), 129 * VOCAB * 4);
    let expected: Vec<_> = bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&b| f32::from_le_bytes(b))
        .collect();
    assert!(expected.iter().all(|x| x.is_finite()));
    let rows = expected.as_chunks::<VOCAB>().0;
    let ids: Vec<_> = rows.iter().map(|row| reference::greedy(row)).collect();
    let (mut decoder, prompt) = decode_fixture();
    for width in [1, 2, 4, 8, 16] {
        decoder.reset().unwrap();
        let first = decoder.append(&prompt).unwrap();
        assert_eq!(reference::greedy(&first), ids[0]);
        let mut worst = first
            .iter()
            .zip(&rows[0])
            .map(|(a, b)| (a - b).abs())
            .fold(0_f32, f32::max);
        let mut times = Vec::new();
        for start in (0..128).step_by(width) {
            let base = prompt.len() + start;
            assert_eq!(decoder.position, Some(base));
            let step = Step::checked(base, width).unwrap();
            let input = &ids[start..start + width];
            let now = std::time::Instant::now();
            let outputs = decoder.forward_raw(step, input, true).unwrap();
            times.push(now.elapsed().as_secs_f64() * 1000.);
            assert_eq!(outputs.len(), width);
            for (i, output) in outputs.into_iter().enumerate() {
                let row = output.into_logits();
                let index = start + i + 1;
                assert_eq!(
                    reference::greedy(&row),
                    ids[index],
                    "width {width}, step {index}"
                );
                for (a, b) in row.iter().zip(&rows[index]) {
                    worst = worst.max((a - b).abs());
                }
            }
        }
        times.sort_by(f64::total_cmp);
        let middle = times.len() / 2;
        let median = f64::midpoint(times[middle - 1], times[middle]);
        eprintln!("width {width}: median {median:.3} ms, max abs {worst:e}");
        assert!(worst < 1e-3);
    }
}

// Test-only greedy verification. The correction or bonus is returned to the
// caller, not yet in KV. No wrap is allowed: stale suffix slots must be past
// every live key, and every later append overwrites its slot before reading.
fn verify(decoder: &mut Decoder, input: &[usize]) -> Vec<Vec<f32>> {
    let base = decoder.position.unwrap();
    assert!(base + 1 >= SPLIT_KEYS && (1..=16).contains(&input.len()));
    assert!(base + input.len() <= WINDOW);
    let step = Step::checked(base, input.len()).unwrap();
    let mut rows = Vec::new();
    for row in decoder.forward_raw(step, input, true).unwrap() {
        let logits = row.into_logits();
        let next = reference::greedy(&logits);
        rows.push(logits);
        if input.get(rows.len()) != Some(&next) {
            break;
        }
    }
    decoder.position = Some(base + rows.len());
    rows
}

#[test]
#[ignore = "requires resident CUDA and RIBN_GLIMMER_GGUF"]
fn verify_rejected_suffixes() {
    let (mut decoder, prompt) = decode_fixture();
    for width in [4, 8, 16] {
        // Commit 1, 2, ... width inputs. Reject the final proposal
        // of one more block, then overwrite it with a singleton. At
        // width 16 this recovers the final legal serving slot.
        let total = width * (width + 1) / 2 + width;
        let prefix = match width {
            4 => prompt[..SPLIT_KEYS - 1].to_vec(),
            8 => prompt.clone(),
            _ => (0..WINDOW - total).map(|i| long_id(i) as u32).collect(),
        };
        decoder.reset().unwrap();
        let mut ids = vec![reference::greedy(&decoder.append(&prefix).unwrap())];
        let mut expected = Vec::new();
        for i in 0..total {
            let row = decoder.append(&[ids[i] as u32]).unwrap();
            ids.push(reference::greedy(&row));
            expected.push(row);
        }
        decoder.reset().unwrap();
        assert_eq!(reference::greedy(&decoder.append(&prefix).unwrap()), ids[0]);
        let mut start = 0;
        for keep in (1..=width).chain([width - 1, 1]) {
            let end = (start + width).min(total);
            let mut input = ids[start..end].to_vec();
            for id in &mut input[keep..] {
                *id = (*id + 1) % VOCAB;
            }
            let rows = verify(&mut decoder, &input);
            assert_eq!(rows.len(), keep);
            for (i, logits) in rows.into_iter().enumerate() {
                let index = start + i;
                assert_eq!(reference::greedy(&logits), ids[index + 1]);
                assert!(
                    logits
                        .iter()
                        .zip(&expected[index])
                        .all(|(a, b)| a.to_bits() == b.to_bits()),
                    "width {width}, keep {keep}, row {index}"
                );
            }
            start += keep;
            assert_eq!(decoder.position, Some(prefix.len() + start));
        }
        assert_eq!(start, total);
    }
}

#[test]
fn append_limits() {
    assert!(Step::checked(0, 0).is_err());
    assert!(Step::checked(0, WINDOW).is_ok());
    assert!(Step::checked(1, WINDOW).is_err());
    assert!(Step::checked(WINDOW, 2).is_err());
    assert!(Step::checked(CONTEXT - 1, 1).is_ok());
    assert!(Step::checked(CONTEXT, 1).is_err());
    assert!(Step::checked(1, usize::MAX).is_err());
}

#[test]
#[ignore = "requires idle CUDA GPU, pinned GGUF and glimmer_reference.py --full"]
fn short_prompt() {
    let gpu = Device::new().unwrap();
    reference::check_short_prompt(&|w, x| gpu.projection(w, x));
}
#[test]
#[ignore = "requires idle CUDA GPU, pinned GGUF and glimmer_reference.py --full --window"]
fn cached_window() {
    let gpu = Device::new().unwrap();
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
#[ignore = "requires cuBLAS, 18 GiB free on idle CUDA GPU and glimmer_reference.py --full --long"]
fn resident_long() {
    decoder(Case::Long, true);
}
