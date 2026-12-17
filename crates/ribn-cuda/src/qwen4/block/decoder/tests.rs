use super::super::tests::check;
use super::*;
use cudarc::driver::CudaContext;
use std::path::{Path, PathBuf};

#[test]
fn decoder_budget() {
    assert_eq!(DecoderState::DEVICE_BYTES, 87_130_112);
    assert_eq!(Decoder::device_bytes(33).unwrap(), 145_757_306);
    assert_eq!(Decoder::pinned_bytes(33).unwrap(), 278_528);
    assert!(Decoder::device_bytes(64).is_err());
}

fn finite(x: u16) -> [u8; 2] {
    assert_ne!(x & 0x7f80, 0x7f80);
    x.to_le_bytes()
}

fn step(
    engine: &mut Decoder<'_>,
    prior: DecoderState,
    dir: &Path,
    n: usize,
    logits: &mut CudaSlice<f32>,
) -> DecoderState {
    let start = prior.position();
    let tokens: Vec<_> = (start..start + n)
        .map(|i| (100 + (i * 197 + i / 19) % 30000) as u32)
        .collect();
    let stream = logits.stream().clone();
    let mut branches = stream.alloc_zeros(n * 8192).unwrap();
    let next = engine
        .enqueue(prior, &tokens, &mut branches, logits)
        .unwrap();
    stream.synchronize().unwrap();
    assert_eq!(next.position(), start + n);
    if !dir.ends_with("32") {
        let tag = if n > 1 {
            "0-prefill".to_owned()
        } else {
            start.to_string()
        };
        check(
            &dir.join(format!("{tag}-39-after")),
            &branches,
            n * 8192,
            finite,
        );
    } else if start == 0 {
        // The split fixture observes the head only at the end of the prompt.
        let scores = stream.clone_dtoh(logits).unwrap();
        stream.synchronize().unwrap();
        assert!(scores.iter().all(|x| x.is_finite()));
        return next;
    }
    let tag = if n > 1 {
        format!("{}-prefill", start + n - 1)
    } else {
        start.to_string()
    };
    check(
        &dir.join(format!("{tag}-head-mixed")),
        &engine.first.blocks().mixed,
        2048,
        finite,
    );
    check(&dir.join(format!("{tag}-logits")), logits, VOCAB, |x| {
        assert!(x.is_finite());
        x.to_le_bytes()
    });
    eprintln!("{} {tag}: all {VOCAB} scores passed", dir.display());
    next
}

fn shard() -> Shard {
    Shard::open(std::env::var_os("RIBN_QWEN4_SHARD").unwrap()).unwrap()
}

fn prepare(weights: &PackedWeights, rows: usize) -> Decoder<'_> {
    let table = HostTable::open_iq4_nl_shard(
        std::env::var_os("RIBN_PLE_SHARD").unwrap().as_ref(),
        "per_layer_token_embd.weight",
        [160_003_584, 128],
        912,
    )
    .unwrap();
    Decoder::new(
        weights,
        shard(),
        table,
        rows,
        Decoder::device_bytes(rows).unwrap(),
        Decoder::pinned_bytes(rows).unwrap(),
    )
    .unwrap()
}

// Compare independent prompt schedules and then pair different history lengths.
// The final continuation reaches the last supported key.
#[test]
#[ignore = "requires pinned shards, dense head captures and idle CUDA device"]
fn dense_continuation() {
    use std::fmt::Write;
    let root = PathBuf::from(std::env::var_os("RIBN_QWEN4_CAPTURE").unwrap());
    let stream = CudaContext::new(0).unwrap().new_stream().unwrap();
    let weights = PackedWeights::load(&stream, &mut shard(), 19_561_755_136).unwrap();
    let mut engine = prepare(&weights, 32);
    let token = |i: usize| (100 + (i * 197 + i / 19) % 30000) as u32;
    let mut a = stream.alloc_zeros(VOCAB).unwrap();
    let mut b = stream.alloc_zeros(VOCAB).unwrap();
    let mut pair = stream.alloc_zeros(2 * 8192).unwrap();
    for lengths in [[256, 512], [255, 1021], [1024, 2016], [1536, 2045]] {
        let mut prefill = |len: usize, scores: &mut CudaSlice<f32>| {
            let dir = root.join(len.to_string());
            let mut state = engine.reset(DecoderState::DEVICE_BYTES).unwrap();
            let mut schedule = String::new();
            for start in (0..len).step_by(32) {
                let n = (len - start).min(32);
                writeln!(schedule, "{start}\t{n}").unwrap();
                let tokens = (start..start + n).map(token).collect::<Vec<_>>();
                let mut rows = stream.alloc_zeros(n * 8192).unwrap();
                state = engine.enqueue(state, &tokens, &mut rows, scores).unwrap();
            }
            assert_eq!(
                std::fs::read_to_string(dir.join("prefill.tsv")).unwrap(),
                schedule
            );
            check(
                &dir.join(format!("{}-prefill-logits", len - 1)),
                scores,
                VOCAB,
                f32::to_le_bytes,
            );
            eprintln!("prefill {len} matched");
            state
        };
        let mut states = [prefill(lengths[0], &mut a), prefill(lengths[1], &mut b)];
        for i in 0..3 {
            let positions = lengths.map(|len| len + i);
            states = engine
                .enqueue_pair(states, positions.map(token), &mut pair, [&mut a, &mut b])
                .unwrap();
            for (lane, scores) in [&a, &b].into_iter().enumerate() {
                let path = root
                    .join(lengths[lane].to_string())
                    .join(format!("{}-logits", positions[lane]));
                check(&path, scores, VOCAB, f32::to_le_bytes);
                assert_eq!(states[lane].position(), positions[lane] + 1);
                eprintln!("decode {} matched", positions[lane]);
            }
        }
        if states[1].position() == 2048 {
            // The full second lane must reject the entire batch before even
            // looking up the first lane's invalid token or writing branches.
            let before = stream.clone_dtoh(&pair).unwrap();
            stream.synchronize().unwrap();
            assert!(matches!(
                engine.enqueue_pair(states, [u32::MAX, 1], &mut pair, [&mut a, &mut b]),
                Err(RibnError::CapacityExceeded(_))
            ));
            let after = stream.clone_dtoh(&pair).unwrap();
            stream.synchronize().unwrap();
            assert_eq!(before, after);
        }
    }
}

// No capture paths, external arithmetic helpers or forced continuation.
#[test]
#[ignore = "requires verified GGUF pair and idle CUDA device"]
fn greedy() {
    use ribn_core::{SamplingParams, sample_from_logits};
    let stream = CudaContext::new(0).unwrap().new_stream().unwrap();
    let weights = PackedWeights::load(&stream, &mut shard(), 19_561_755_136).unwrap();
    let prompt = [760, 6511, 314, 9338, 369];
    let mut engine = prepare(&weights, prompt.len());
    let mut prompt_rows = stream.alloc_zeros(prompt.len() * 8192).unwrap();
    let mut row = stream.alloc_zeros(8192).unwrap();
    let mut logits = stream.alloc_zeros(VOCAB).unwrap();
    let mut state = engine.reset(DecoderState::DEVICE_BYTES).unwrap();
    state = engine
        .enqueue(state, &prompt, &mut prompt_rows, &mut logits)
        .unwrap();
    let mut ids = Vec::new();
    loop {
        let scores = stream.clone_dtoh(&logits).unwrap();
        stream.synchronize().unwrap();
        assert!(scores.iter().all(|v| v.is_finite()));
        let token =
            sample_from_logits(&scores, None, None, &SamplingParams::default(), 0.).unwrap();
        ids.push(token);
        if token == 248_046 || ids.len() == 10 {
            break;
        }
        state = engine
            .enqueue(state, &[token], &mut row, &mut logits)
            .unwrap();
    }
    eprintln!("greedy: {ids:?}");
    assert_eq!(ids, [11751, 13, 561, 6511, 314, 9564, 369, 19241, 13, 561]);
    assert_eq!(state.position(), prompt.len() + ids.len() - 1);
}

#[test]
#[ignore = "requires verified GGUF pair, model captures and idle CUDA device"]
fn full_decoder() {
    let root = PathBuf::from(std::env::var_os("RIBN_QWEN4_CAPTURE").unwrap());
    let ctx = CudaContext::new(0).unwrap();
    let stream = ctx.new_stream().unwrap();
    let weights = PackedWeights::load(&stream, &mut shard(), 19_561_755_136).unwrap();
    let mut logits = stream.alloc_zeros(VOCAB).unwrap();
    // One binding must select exact Lt layouts for shorter prompts and tails.
    let mut engine = prepare(&weights, 33);
    for rows in [4, 33, 32] {
        let bytes = DecoderState::DEVICE_BYTES;
        assert!(matches!(
            engine.reset(bytes - 1),
            Err(RibnError::OutOfMemory(_))
        ));
        let mut row = stream.alloc_zeros(8192).unwrap();
        let mut short = stream.alloc_zeros(VOCAB - 1).unwrap();
        assert!(matches!(
            engine.enqueue(engine.reset(bytes).unwrap(), &[100], &mut row, &mut short),
            Err(RibnError::InvalidArgument(_))
        ));
        let mut state = engine.reset(bytes).unwrap();
        let mut reset = engine.reset(bytes).unwrap();
        let dir = root.join(rows.to_string());
        if rows == 32 {
            assert_eq!(
                std::fs::read_to_string(dir.join("prefill.tsv")).unwrap(),
                "0\t32\n32\t32\n"
            );
        }
        state = step(&mut engine, state, &dir, rows, &mut logits);
        if rows == 32 {
            state = step(&mut engine, state, &dir, rows, &mut logits);
        }
        for i in 0..7 {
            if rows == 4 {
                reset = step(&mut engine, reset, &root.join("decode"), 1, &mut logits);
            }
            if i >= 4 {
                state = step(&mut engine, state, &dir, 1, &mut logits);
            }
        }
        if rows == 4 {
            let mut queued = engine.reset(bytes).unwrap();
            for i in 0..7 {
                queued = engine
                    .enqueue(queued, &[100 + i * 197], &mut row, &mut logits)
                    .unwrap();
            }
            stream.synchronize().unwrap();
            check(
                &root.join("decode/6-logits"),
                &logits,
                VOCAB,
                f32::to_le_bytes,
            );
            eprintln!("queued reset decode matched");
        }
        if rows == 4 {
            // Seed one lane with prefill and the other with empty state.
            // Both histories already have independent serial fixtures above.
            let a = engine.reset(bytes).unwrap();
            let b = engine.reset(bytes).unwrap();
            let mut pair = [step(&mut engine, a, &dir, 4, &mut logits), b];
            let mut branches = stream.alloc_zeros(2 * 8192).unwrap();
            let mut other = stream.alloc_zeros(VOCAB).unwrap();
            let mut dirs = [dir.clone(), root.join("decode")];
            for _ in 0..3 {
                let starts = pair.each_ref().map(DecoderState::position);
                let tokens = starts.map(|i| 100 + 197 * i as u32);
                pair = engine
                    .enqueue_pair(pair, tokens, &mut branches, [&mut logits, &mut other])
                    .unwrap();
                stream.synchronize().unwrap();
                for (i, out) in [&logits, &other].into_iter().enumerate() {
                    assert_eq!(pair[i].position(), starts[i] + 1);
                    check(
                        &dirs[i].join(format!("{}-logits", starts[i])),
                        out,
                        VOCAB,
                        f32::to_le_bytes,
                    );
                }
                eprintln!("paired decode {starts:?}: both vocabularies matched");
                pair.reverse();
                dirs.reverse();
            }
        }
        eprintln!(
            "{rows} rows: {} free after continuation",
            ctx.mem_get_info().unwrap().0
        );
    }
}
