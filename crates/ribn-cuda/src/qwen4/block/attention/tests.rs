use super::super::tests::check;
use super::*;
use cudarc::driver::CudaContext;
use ribn_core::HostTable;
use ribn_models::arch::qwen4::shard::Shard;
use std::path::{Path, PathBuf};

#[test]
fn dense_context_budget() {
    assert_eq!(GroupState::DEVICE_BYTES, 8_978_432);
    assert_eq!(end_position(2015, 33, false).unwrap(), 2048);
    assert!(end_position(2016, 33, false).is_err());
    assert!(end_position(2048, 1, false).is_err());
    assert!(end_position(1, usize::MAX, false).is_err());
    assert_eq!(end_position(2051, 1, true).unwrap(), 2052);
    assert_eq!(end_position(2047, 2, true).unwrap(), 2049);
    assert_eq!(end_position(2080, 32, true).unwrap(), 2112);
    assert!(end_position(2081, 32, true).is_err());
    assert!(end_position(2112, 1, true).is_err());
}

fn finite(x: u16) -> [u8; 2] {
    assert_ne!(x & 0x7f80, 0x7f80);
    x.to_le_bytes()
}

fn step(engine: &mut HybridGroup<'_>, prior: GroupState, dir: &Path, n: usize) -> GroupState {
    let start = prior.position();
    let tokens: Vec<_> = (start..start + n)
        .map(|i| (100 + (i * 197 + i / 19) % 30000) as u32)
        .collect();
    let stream = engine.0.blocks.stream.clone();
    let mut branches = stream.alloc_zeros(n * 8192).unwrap();
    let next = engine.enqueue(prior, &tokens, &mut branches).unwrap();
    stream.synchronize().unwrap();
    assert_eq!(next.position(), start + n);
    let heads = &engine.0.blocks.heads;
    if dir.ends_with("decode") {
        for (name, buf) in [("kc", &next.kv.keys), ("vc", &next.kv.values)] {
            check(
                &dir.join(format!("{start}-{name}")),
                buf,
                (start + 1) * 512,
                |v| {
                    assert_ne!(v & 127, 127);
                    [v]
                },
            );
        }
        check(&dir.join(format!("{start}-attention")), heads, 4096, finite);
    } else if n > 1 {
        check(&dir.join("0-prefill-3-heads"), heads, n * 4096, finite);
    }
    let tag = if n == 1 {
        start.to_string()
    } else {
        "0-prefill".to_owned()
    };
    check(
        &dir.join(format!("{tag}-3-after")),
        &branches,
        n * 8192,
        finite,
    );
    next
}

// Exercise multiple prefill calls at nonzero offsets and the last legal
// dense decode. This checks capacity and isolation, not numerical parity.
fn fill_context(engine: &mut HybridGroup<'_>, mut state: GroupState, root: &Path, rows: usize) {
    let stream = engine.0.blocks.stream.clone();
    let mut batch = stream.alloc_zeros(rows * 8192).unwrap();
    let mut output = stream.alloc_zeros(8192).unwrap();
    while state.position() + rows < LIMIT {
        state = engine.enqueue(state, &vec![123; rows], &mut batch).unwrap();
    }
    while state.position() < LIMIT {
        state = engine.enqueue(state, &[123], &mut output).unwrap();
    }
    assert_eq!(state.position(), LIMIT);
    stream.synchronize().unwrap();
    check(
        &root.join("decode/6-kc"),
        &state.kv.keys,
        7 * 512,
        u8::to_le_bytes,
    );
    check(
        &root.join("decode/6-vc"),
        &state.kv.values,
        7 * 512,
        u8::to_le_bytes,
    );
    let before = stream.clone_dtoh(&output).unwrap();
    stream.synchronize().unwrap();
    assert!(before.iter().all(|x| x & 0x7f80 != 0x7f80));
    // Even an invalid token must be rejected for capacity before lookup.
    assert!(matches!(
        engine.enqueue(state, &[u32::MAX], &mut output),
        Err(RibnError::CapacityExceeded(_))
    ));
    let after = stream.clone_dtoh(&output).unwrap();
    stream.synchronize().unwrap();
    assert_eq!(before, after);
    eprintln!("{LIMIT} tokens filled, original KV intact, overflow rejected");
}

#[test]
#[ignore = "requires verified GGUF pair, block 3 captures and idle CUDA device"]
fn hybrid_group() {
    let root = PathBuf::from(std::env::var_os("RIBN_QWEN4_CAPTURE").unwrap());
    let shard = || Shard::open(std::env::var_os("RIBN_QWEN4_SHARD").unwrap()).unwrap();
    let ctx = CudaContext::new(0).unwrap();
    let stream = ctx.new_stream().unwrap();
    let weights = PackedWeights::load(&stream, &mut shard(), PackedWeights::LOAD_BYTES).unwrap();
    for rows in [4, 33] {
        let table = HostTable::open_iq4_nl_shard(
            std::env::var_os("RIBN_PLE_SHARD").unwrap().as_ref(),
            "per_layer_token_embd.weight",
            [160_003_584, 128],
            912,
        )
        .unwrap();
        let prefix = GdnPrefix::new(
            &weights,
            shard(),
            table,
            rows,
            GdnPrefix::device_bytes(rows).unwrap(),
            GdnPrefix::pinned_bytes(rows).unwrap(),
        )
        .unwrap();
        let mut engine = HybridGroup::new(prefix);
        let bytes = GroupState::DEVICE_BYTES;
        assert!(matches!(
            engine.reset(bytes - 1),
            Err(RibnError::OutOfMemory(_))
        ));
        let empty = || engine.reset(bytes).unwrap();
        let mut reset = empty();
        let mut history = empty();
        let mut queued = empty();
        let mut output = stream.alloc_zeros(8192).unwrap();
        assert!(matches!(
            engine.enqueue(empty(), &[1, 2], &mut output),
            Err(RibnError::InvalidArgument(_))
        ));
        let dir = root.join(rows.to_string());
        history = step(&mut engine, history, &dir, rows);
        eprintln!("{rows} prefill heads and branches passed");
        for i in 0..7 {
            reset = step(&mut engine, reset, &root.join("decode"), 1);
            if i >= 4 {
                history = step(&mut engine, history, &dir, 1);
            }
        }
        for i in 0..7 {
            queued = engine
                .enqueue(queued, &[100 + 197 * i], &mut output)
                .unwrap();
        }
        stream.synchronize().unwrap();
        check(&root.join("decode/6-3-after"), &output, 8192, finite);
        eprintln!("{rows} + three continued, seven reset and seven queued decode passed");
        fill_context(&mut engine, queued, &root, rows);
    }
}
