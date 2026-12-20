use super::super::tests::check;
use super::*;
use cudarc::driver::CudaContext;
use std::path::{Path, PathBuf};

#[test]
fn decoder_budget() {
    assert_eq!(DecoderState::DEVICE_BYTES, 87_130_112);
    assert_eq!(DecoderState::SPARSE_DEVICE_BYTES, 88_466_432);
    assert_eq!(
        Decoder::sparse_device_bytes(32).unwrap() - Decoder::device_bytes(32).unwrap(),
        40_412_160
    );
    assert_eq!(Decoder::device_bytes(33).unwrap(), 145_757_310);
    assert_eq!(Decoder::pinned_bytes(33).unwrap(), 278_528);
    assert_eq!(Decoder::device_bytes(64).unwrap(), 177_688_452);
    assert_eq!(Decoder::pinned_bytes(64).unwrap(), 532_480);
    assert_eq!(Decoder::device_bytes(256).unwrap(), 218_447_364);
    assert_eq!(Decoder::pinned_bytes(256).unwrap(), 2_105_344);
    assert!(Decoder::device_bytes(257).is_err());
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

fn table() -> HostTable {
    HostTable::open_iq4_nl_shard(
        std::env::var_os("RIBN_PLE_SHARD").unwrap().as_ref(),
        "per_layer_token_embd.weight",
        [160_003_584, 128],
        912,
    )
    .unwrap()
}

fn prepare(weights: &PackedWeights, rows: usize) -> Decoder<'_> {
    Decoder::new(
        weights,
        shard(),
        table(),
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
    let weights = PackedWeights::load(&stream, &mut shard(), PackedWeights::LOAD_BYTES).unwrap();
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
                state = if start + n < len {
                    engine.enqueue_prefix(state, &tokens, &mut rows)
                } else {
                    engine.enqueue(state, &tokens, &mut rows, scores)
                }
                .unwrap();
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

#[test]
#[ignore = "requires pinned shards, sparse prefill captures and idle CUDA device"]
fn sparse_prefill() {
    let root = PathBuf::from(std::env::var_os("RIBN_QWEN4_CAPTURE").unwrap());
    let stream = CudaContext::new(0).unwrap().new_stream().unwrap();
    let weights = PackedWeights::load(&stream, &mut shard(), PackedWeights::LOAD_BYTES).unwrap();
    let mut engine = Decoder::new_sparse(
        &weights,
        shard(),
        table(),
        32,
        Decoder::sparse_device_bytes(32).unwrap(),
        Decoder::pinned_bytes(32).unwrap(),
    )
    .unwrap();
    let mut scores = stream.alloc_zeros(VOCAB).unwrap();
    for (width, prompt, name) in [
        (32usize, 2108usize, "32"),
        (31, 2077, "31"),
        (32, 2053, "short"),
    ] {
        let dir = root.join(name);
        let schedule = std::fs::read_to_string(dir.join("prefill.tsv")).unwrap();
        let mut state = engine.reset(DecoderState::SPARSE_DEVICE_BYTES).unwrap();
        let mut lines = schedule.lines();
        while state.position() < prompt + 4 {
            let start = state.position();
            let n = if start < prompt {
                let n = (prompt - start).min(width);
                assert_eq!(lines.next().unwrap(), format!("{start}\t{n}"));
                n
            } else {
                1
            };
            let ids = (start..start + n)
                .map(|i| (100 + (i * 197 + i / 19) % 30000) as u32)
                .collect::<Vec<_>>();
            let mut rows = stream.alloc_zeros(n * 8192).unwrap();
            state = if start + n < prompt {
                engine.enqueue_prefix(state, &ids, &mut rows)
            } else {
                engine.enqueue(state, &ids, &mut rows, &mut scores)
            }
            .unwrap();
            let end = start + n;
            assert_eq!(state.position(), end);
            if end > 2048 {
                let indexed = engine.first.blocks().sparse.as_ref().unwrap();
                let histories =
                    std::iter::once(&state.first.kv).chain(state.rest.iter().map(|h| &h.kv));
                let tag = if n == 1 { "" } else { "prefill-" };
                for (g, kv) in histories.enumerate() {
                    let file = |name: &str| dir.join(format!("{start}-{}-{tag}{name}", g * 4 + 3));
                    check(
                        &file("pool"),
                        &kv.index.as_ref().unwrap().pool,
                        end / 4 * 128,
                        u8::to_le_bytes,
                    );
                    check(
                        &file("blocks"),
                        &indexed.indices[g].selected,
                        (end - start.max(2048)) * 512,
                        i32::to_le_bytes,
                    );
                }
                eprintln!("{width}: {start}+{n} index matched");
            }
            if end >= prompt {
                let tag = if end == prompt { "prefill-" } else { "" };
                check(
                    &dir.join(format!("{}-{tag}logits", end - 1)),
                    &scores,
                    VOCAB,
                    f32::to_le_bytes,
                );
                eprintln!("{width}: {end} scores matched");
            }
        }
        assert!(lines.next().is_none());
        if state.position() == 2112 {
            let mut row = stream.alloc_zeros(8192).unwrap();
            assert!(matches!(
                engine.enqueue(state, &[u32::MAX], &mut row, &mut scores),
                Err(RibnError::CapacityExceeded(_))
            ));
            check(&dir.join("2111-logits"), &scores, VOCAB, f32::to_le_bytes);
        }
    }
}

fn check_index(
    root: &Path,
    engine: &Decoder<'_>,
    state: &DecoderState,
    pos: usize,
    tails: &mut [[f32; 128]; GROUPS],
) {
    let stream = &engine.first.blocks().stream;
    let indexed = engine.first.blocks().sparse.as_ref().unwrap();
    let histories = std::iter::once(&state.first.kv).chain(state.rest.iter().map(|h| &h.kv));
    for (group, kv) in histories.enumerate() {
        let path = |name: &str| root.join(format!("{pos}-{}-{name}", group * 4 + 3));
        let index = kv.index.as_ref().unwrap();
        let keys = std::fs::read(path("index-keys")).unwrap();
        assert_eq!(keys.len(), 256);
        for (sum, key) in tails[group].iter_mut().zip(keys.as_chunks::<2>().0) {
            *sum += ribn_core::dtype::bf16_to_f32(u16::from_le_bytes(*key));
        }
        if (pos + 1).is_multiple_of(4) {
            tails[group].fill(0.);
        }
        let tail = stream.clone_dtoh(&index.tail).unwrap();
        stream.synchronize().unwrap();
        assert_eq!(tail, tails[group]);
        let q = stream
            .clone_dtoh(&indexed.indices[group].query.output)
            .unwrap();
        stream.synchronize().unwrap();
        let start = usize::from(pos != 2048) * 512;
        assert_eq!(
            q[start..start + 512]
                .iter()
                .flat_map(|v| v.to_le_bytes())
                .collect::<Vec<_>>(),
            std::fs::read(path("index-query")).unwrap()
        );
        check(
            &path("pool"),
            &index.pool,
            (pos + 1) / 4 * 128,
            u8::to_le_bytes,
        );
        check(
            &path("blocks"),
            &indexed.indices[group].selected,
            512,
            i32::to_le_bytes,
        );
    }
}

#[test]
#[ignore = "requires pinned shards, sparse transition captures and idle CUDA device"]
fn sparse_transition() {
    let root = PathBuf::from(std::env::var_os("RIBN_QWEN4_CAPTURE").unwrap());
    let stream = CudaContext::new(0).unwrap().new_stream().unwrap();
    let weights = PackedWeights::load(&stream, &mut shard(), PackedWeights::LOAD_BYTES).unwrap();
    let mut engine = Decoder::new_sparse(
        &weights,
        shard(),
        table(),
        32,
        Decoder::sparse_device_bytes(32).unwrap(),
        Decoder::pinned_bytes(32).unwrap(),
    )
    .unwrap();
    assert!(engine.reset(DecoderState::SPARSE_DEVICE_BYTES - 1).is_err());
    let mut scores = stream.alloc_zeros(VOCAB).unwrap();
    let mut other = stream.alloc_zeros(VOCAB).unwrap();
    let token = |i: usize| (100 + (i * 197 + i / 19) % 30000) as u32;
    let mut rows = stream.alloc_zeros(32 * 8192).unwrap();
    let schedule = std::fs::read_to_string(root.join("prefill.tsv")).unwrap();
    assert_eq!(schedule.lines().count(), 64);
    let mut prefill = |scores: &mut CudaSlice<f32>| {
        let mut state = engine.reset(DecoderState::SPARSE_DEVICE_BYTES).unwrap();
        for (start, line) in (0..2048).step_by(32).zip(schedule.lines()) {
            assert_eq!(line, format!("{start}\t32"));
            let tokens = (start..start + 32).map(token).collect::<Vec<_>>();
            state = engine.enqueue(state, &tokens, &mut rows, scores).unwrap();
        }
        check(
            &root.join("2047-prefill-logits"),
            scores,
            VOCAB,
            f32::to_le_bytes,
        );
        state
    };
    let mut state = prefill(&mut scores);
    let mut peer = prefill(&mut other);
    let mut row = stream.alloc_zeros(8192).unwrap();
    let mut pair = stream.alloc_zeros(2 * 8192).unwrap();
    let mut tails = [[0f32; 128]; GROUPS];
    for pos in 2048usize..2052 {
        // Lead by one token. The last lane owns the current selection scratch,
        // but both lanes must match their respective isolated score rows.
        if pos == 2048 {
            state = engine
                .enqueue(state, &[token(pos)], &mut row, &mut scores)
                .unwrap();
        } else {
            [peer, state] = engine
                .enqueue_pair(
                    [peer, state],
                    [token(pos - 1), token(pos)],
                    &mut pair,
                    [&mut other, &mut scores],
                )
                .unwrap();
            check(
                &root.join(format!("{}-logits", pos - 1)),
                &other,
                VOCAB,
                f32::to_le_bytes,
            );
        }
        check_index(&root, &engine, &state, pos, &mut tails);
        check(
            &root.join(format!("{pos}-logits")),
            &scores,
            VOCAB,
            f32::to_le_bytes,
        );
        eprintln!("{} visible keys matched", pos + 1);
    }
    assert_eq!(state.position(), 2052);
    let last = engine
        .enqueue(peer, &[token(2051)], &mut row, &mut other)
        .unwrap();
    check(&root.join("2051-logits"), &other, VOCAB, f32::to_le_bytes);
    assert_eq!(last.position(), 2052);
}

// No capture paths, external arithmetic helpers or forced continuation.
#[test]
#[ignore = "requires verified GGUF pair and idle CUDA device"]
fn greedy() {
    use ribn_core::{SamplingParams, sample_from_logits};
    let stream = CudaContext::new(0).unwrap().new_stream().unwrap();
    let weights = PackedWeights::load(&stream, &mut shard(), PackedWeights::LOAD_BYTES).unwrap();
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
#[ignore = "requires verified GGUF pair and idle CUDA device"]
fn replay_matches_eager_at_attention_boundary() {
    let context = CudaContext::new(0).unwrap();
    let stream = context.new_stream().unwrap();
    // SAFETY: this test uses one private stream and synchronizes every step.
    unsafe { context.disable_event_tracking() };
    let weights = PackedWeights::load(&stream, &mut shard(), PackedWeights::LOAD_BYTES).unwrap();
    let mut engine = prepare(&weights, 256);
    let mut logits = stream.alloc_zeros(VOCAB).unwrap();
    let mut row = stream.alloc_zeros(8192).unwrap();
    let prompt: Vec<_> = (0..253).map(|i| 100 + i * 197).collect();
    let mut prefill = stream.alloc_zeros(prompt.len() * 8192).unwrap();
    let mut run = |capture: bool| {
        let mut state = engine.reset(DecoderState::DEVICE_BYTES).unwrap();
        state = engine
            .enqueue(state, &prompt, &mut prefill, &mut logits)
            .unwrap();
        stream.synchronize().unwrap();
        let mut graph = None;
        let mut result = Vec::new();
        for id in [760, 6511, 314, 9338, 369] {
            if capture && state.position() < 256 {
                // SAFETY: one history and fixed decoder, branch and score buffers.
                state =
                    unsafe { engine.enqueue_replay(state, id, &mut row, &mut logits, &mut graph) }
                        .unwrap();
                assert!(graph.is_some());
            } else {
                graph = None;
                state = engine.enqueue(state, &[id], &mut row, &mut logits).unwrap();
            }
            let scores = stream.clone_dtoh(&logits).unwrap();
            stream.synchronize().unwrap();
            assert!(scores.iter().all(|v| v.is_finite()));
            result.extend(scores.into_iter().map(f32::to_bits));
        }
        result
    };
    let eager = run(false);
    let replay = run(true);
    assert_eq!(eager.iter().zip(&replay).position(|(a, b)| a != b), None);
}

#[test]
#[ignore = "requires verified GGUF pair, 64-row captures and idle CUDA device"]
fn wide_decoder() {
    let root = PathBuf::from(std::env::var_os("RIBN_QWEN4_CAPTURE").unwrap());
    let stream = CudaContext::new(0).unwrap().new_stream().unwrap();
    let weights = PackedWeights::load(&stream, &mut shard(), PackedWeights::LOAD_BYTES).unwrap();
    let mut logits = stream.alloc_zeros(VOCAB).unwrap();
    for capacity in [64, 256] {
        let mut engine = prepare(&weights, capacity);
        let mut state = engine.reset(DecoderState::DEVICE_BYTES).unwrap();
        for n in [64, 1, 1, 1] {
            state = step(&mut engine, state, &root, n, &mut logits);
        }
    }
}

#[test]
#[ignore = "requires verified GGUF pair and idle CUDA device"]
fn wide_capacity_independence() {
    let stream = CudaContext::new(0).unwrap().new_stream().unwrap();
    let weights = PackedWeights::load(&stream, &mut shard(), PackedWeights::LOAD_BYTES).unwrap();
    let mut full = prepare(&weights, 256);
    let mut logits = stream.alloc_zeros(VOCAB).unwrap();
    // Exercise odd rate grids, scan tails and reuse after a longer request.
    for n in [256, 65, 225, 141, 63] {
        let mut branches = stream.alloc_zeros(n * 8192).unwrap();
        let ids: Vec<_> = (0..n).map(|i| 100 + (197 * i % 30000) as u32).collect();
        let mut run = |engine: &mut Decoder<'_>| {
            let state = engine.reset(DecoderState::DEVICE_BYTES).unwrap();
            let next = engine
                .enqueue(state, &ids, &mut branches, &mut logits)
                .unwrap();
            let scores = stream.clone_dtoh(&logits).unwrap();
            stream.synchronize().unwrap();
            assert_eq!(next.position(), n);
            assert!(scores.iter().all(|v| v.is_finite()));
            scores
        };
        let expected = run(&mut prepare(&weights, n));
        assert!(run(&mut full) == expected, "capacity changed logits at {n}");
    }
}

#[test]
#[ignore = "requires verified GGUF pair, model captures and idle CUDA device"]
fn full_decoder() {
    let root = PathBuf::from(std::env::var_os("RIBN_QWEN4_CAPTURE").unwrap());
    let ctx = CudaContext::new(0).unwrap();
    let stream = ctx.new_stream().unwrap();
    let weights = PackedWeights::load(&stream, &mut shard(), PackedWeights::LOAD_BYTES).unwrap();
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
