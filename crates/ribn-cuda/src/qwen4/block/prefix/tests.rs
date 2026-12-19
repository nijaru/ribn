use super::super::{MATRIX, tests::check};
use super::*;
use cudarc::driver::CudaContext;
use std::path::{Path, PathBuf};

#[test]
fn prefix_budget() {
    assert_eq!(PrefixState::DEVICE_BYTES, 6_881_280);
    assert_eq!(GdnPrefix::pinned_bytes(4).unwrap(), 40_960);
    assert_eq!(
        GdnPrefix::device_bytes(4).unwrap() - Blocks::device_bytes(4).unwrap(),
        10_240 * (2048 + 4) + 4 * 45056
    );
    assert_eq!(
        GdnPrefix::device_bytes(33).unwrap() - Blocks::device_bytes(33).unwrap(),
        10_240 * (6144 + 4) + 33 * 45056
    );
    assert!(GdnPrefix::device_bytes(257).is_err());
}

fn step(
    engine: &mut GdnPrefix<'_>,
    prior: PrefixState,
    dir: &Path,
    pos: usize,
    n: usize,
) -> PrefixState {
    let tokens: Vec<_> = (pos..pos + n)
        .map(|i| (100 + (i * 197 + i / 19) % 30000) as u32)
        .collect();
    let stream = engine.blocks.stream.clone();
    let mut output = stream.alloc_zeros(n * BRANCHES).unwrap();
    let next = engine.enqueue(prior, &tokens, &mut output).unwrap();
    stream.synchronize().unwrap();
    let reset = dir.ends_with("decode");
    if reset {
        check(
            &dir.join(format!("{pos}-ple-value")),
            &engine.ple.value.output,
            WIDTH,
            u16::to_le_bytes,
        );
        check(
            &dir.join(format!("{pos}-ple-gated")),
            &engine.ple.key.output,
            BRANCHES,
            u16::to_le_bytes,
        );
    }
    if n > 1 || reset {
        for (layer, carry) in next.gdn.iter().enumerate() {
            let tag = if layer == 0 {
                String::new()
            } else {
                format!("{layer}-")
            };
            let name = if reset {
                format!("{pos}-{tag}carry")
            } else {
                format!("{n}-{tag}state")
            };
            check(&dir.join(name), &carry.matrix, MATRIX, |x| {
                assert!(x.is_finite());
                x.to_le_bytes()
            });
        }
    }
    let name = if n > 1 {
        "0-prefill-2-after".to_string()
    } else {
        format!("{pos}-2-after")
    };
    check(&dir.join(name), &output, n * BRANCHES, |v| {
        assert_ne!(v & 0x7f80, 0x7f80);
        v.to_le_bytes()
    });
    next
}

// No per-step synchronization here. Reusing the one-row pinned buffer
// must not overwrite an input still needed by a previous transfer.
fn queued_decode(engine: &mut GdnPrefix<'_>, root: &Path) {
    let stream = engine.blocks.stream.clone();
    let mut output = stream.alloc_zeros(BRANCHES).unwrap();
    let mut state = engine.reset(PrefixState::DEVICE_BYTES).unwrap();
    for i in 0..7 {
        state = engine
            .enqueue(state, &[100 + i * 197], &mut output)
            .unwrap();
    }
    stream.synchronize().unwrap();
    check(
        &root.join("decode/6-2-after"),
        &output,
        BRANCHES,
        u16::to_le_bytes,
    );
    check(
        &root.join("decode/6-2-carry"),
        &state.gdn[2].matrix,
        MATRIX,
        f32::to_le_bytes,
    );
}

#[test]
#[ignore = "requires verified GGUF pair, GDN prefix captures and idle CUDA device"]
fn gdn_prefix() {
    let root = PathBuf::from(std::env::var_os("RIBN_QWEN4_CAPTURE").unwrap());
    let shard = || Shard::open(std::env::var_os("RIBN_QWEN4_SHARD").unwrap()).unwrap();
    let table = || {
        HostTable::open_iq4_nl_shard(
            std::env::var_os("RIBN_PLE_SHARD").unwrap().as_ref(),
            "per_layer_token_embd.weight",
            [160_003_584, 128],
            912,
        )
        .unwrap()
    };
    let ctx = CudaContext::new(0).unwrap();
    let stream = ctx.new_stream().unwrap();
    let weights = PackedWeights::load(&stream, &mut shard(), PackedWeights::LOAD_BYTES).unwrap();
    for rows in [4, 33] {
        let bytes = GdnPrefix::device_bytes(rows).unwrap();
        let pinned = GdnPrefix::pinned_bytes(rows).unwrap();
        for (d, h) in [(bytes - 1, pinned), (bytes, pinned - 1)] {
            assert!(matches!(
                GdnPrefix::new(&weights, shard(), table(), rows, d, h),
                Err(RibnError::OutOfMemory(_))
            ));
        }
        let mut engine = GdnPrefix::new(&weights, shard(), table(), rows, bytes, pinned).unwrap();
        assert!(matches!(
            engine.reset(PrefixState::DEVICE_BYTES - 1),
            Err(RibnError::OutOfMemory(_))
        ));
        queued_decode(&mut engine, &root);
        let empty = || engine.reset(PrefixState::DEVICE_BYTES).unwrap();
        let mut control = empty();
        let mut history = empty();
        let dir = root.join(rows.to_string());
        history = step(&mut engine, history, &dir, 0, rows);
        eprintln!(
            "{rows} prefill passed: {bytes} device, {pinned} pinned, {} free",
            ctx.mem_get_info().unwrap().0
        );
        for i in 0..7 {
            control = step(&mut engine, control, &root.join("decode"), i, 1);
            if i >= 4 {
                history = step(&mut engine, history, &dir, rows + i - 4, 1);
            }
        }
        eprintln!("{rows} + three continued decode and seven reset decode passed");
    }
}
