use super::super::tests::words;
use super::*;
use cudarc::driver::{CudaContext, DeviceRepr};
use ribn_models::arch::qwen4::shard::Shard;
use std::path::PathBuf;

#[test]
fn packed_shapes_and_budget() {
    assert_eq!(Moe::device_bytes(4).unwrap(), 75_880_616);
    assert!(Moe::device_bytes(33).is_ok());
    assert!(Moe::device_bytes(64).is_ok());
    for rows in [0, 1, 257, usize::MAX] {
        assert!(Moe::device_bytes(rows).is_err());
    }
}

fn readback<T: DeviceRepr>(src: &CudaSlice<T>, n: usize) -> Vec<T> {
    let stream = src.stream();
    let values = stream.clone_dtoh(&src.slice(..n)).unwrap();
    stream.synchronize().unwrap();
    values
}

fn compare<T: PartialEq + std::fmt::Debug>(label: &str, actual: &[T], expected: &[T]) {
    assert_eq!(actual.len(), expected.len(), "{label}");
    for (i, (a, b)) in actual.iter().zip(expected).enumerate() {
        assert_eq!(a, b, "{label} index {i}");
    }
}

fn capture(layer: usize, rows: usize, phase: RoutedPhase) -> impl Fn(&str) -> Vec<u8> {
    let root = PathBuf::from(std::env::var_os("RIBN_QWEN4_CAPTURE").unwrap());
    let prefill = phase == RoutedPhase::Prefill;
    move |name: &str| {
        if prefill {
            let dir = if rows == 4 {
                "capture-prefill"
            } else {
                "capture-33"
            };
            let moe = if matches!(name, "residual" | "inject" | "after") {
                ""
            } else {
                "moe-"
            };
            std::fs::read(root.join(format!("{dir}/0-prefill-{moe}{layer}-{name}"))).unwrap()
        } else {
            [0, 3, 6]
                .into_iter()
                .take(rows)
                .flat_map(|p| {
                    std::fs::read(root.join(format!("capture-decode/{p}-{layer}-{name}"))).unwrap()
                })
                .collect()
        }
    }
}

fn check(moe: &mut Moe<'_>, layer: usize, rows: usize, phase: RoutedPhase) {
    let prefill = phase == RoutedPhase::Prefill;
    let read = capture(layer, rows, phase);
    let bf = |key| words(&read(key), u16::from_le_bytes);
    let fp = |key| words(&read(key), f32::from_le_bytes);
    let stream = moe.matrices.stream().clone();
    let x = bf(if prefill { "x" } else { "mixed" });
    // The prefill capture saves the incoming branch state only for
    // layer zero. Other layers are checked through both expert outputs.
    let captured_state = !prefill || layer == 0;
    let (inj, residual) = if captured_state {
        (fp("inject"), bf("residual"))
    } else {
        (vec![1.; rows * 4], vec![0; rows * 4 * HIDDEN])
    };
    let input = stream.clone_htod(&x).unwrap();
    let injection = stream.clone_htod(&inj).unwrap();
    let mut state = stream.clone_htod(&residual).unwrap();
    stream.synchronize().unwrap();
    assert_eq!(input.len(), rows * HIDDEN);
    assert!(
        moe.enqueue(
            layer,
            phase,
            &input.slice(..),
            &injection.slice(..),
            &mut state.slice_mut(1..)
        )
        .is_err()
    );
    moe.enqueue(
        layer,
        phase,
        &input.slice(..),
        &injection.slice(..),
        &mut state.slice_mut(..),
    )
    .unwrap();
    stream.synchronize().unwrap();
    let verify = |key, values: &[u16]| {
        compare(
            &format!("{rows} rows layer {layer} {key}"),
            values,
            &bf(key),
        );
        assert!(values.iter().all(|&v| v & 0x7f80 != 0x7f80));
    };
    let floats = |key, values: Vec<f32>| {
        let bits = |v: Vec<f32>| v.into_iter().map(f32::to_bits).collect::<Vec<_>>();
        compare(
            &format!("{rows} rows layer {layer} {key}"),
            &bits(values),
            &bits(fp(key)),
        );
    };
    if prefill {
        floats("scores", readback(&moe.scores, rows * 256));
    } else {
        verify("shared-logit", &readback(&moe.logits, rows));
    }
    let ids = words(&read("ids"), |b| {
        u8::try_from(u32::from_le_bytes(b)).unwrap()
    });
    compare(
        &format!("{rows} rows layer {layer} ids"),
        &readback(&moe.ids, rows * TOP),
        &ids,
    );
    floats("weights", readback(&moe.weights, rows * TOP));
    let routed = readback(&moe.routed.output, rows * HIDDEN);
    if prefill {
        verify("out", &routed);
    } else {
        floats(
            "routed",
            routed
                .into_iter()
                .map(|v| f32::from_bits(u32::from(v) << 16))
                .collect(),
        );
    }
    verify("shared", &readback(&moe.shared, rows * HIDDEN));
    if captured_state {
        verify("after", &readback(&state, state.len()));
    }
}

#[test]
#[ignore = "requires pinned GGUF, 4/33-row and reset captures, idle CUDA device"]
fn resident_moe() {
    let mut shard = Shard::open(std::env::var_os("RIBN_QWEN4_SHARD").unwrap()).unwrap();
    let stream = CudaContext::new(0).unwrap().new_stream().unwrap();
    let packed = PackedWeights::load(&stream, &mut shard, PackedWeights::LOAD_BYTES).unwrap();
    for rows in [4, 33] {
        let bytes = Moe::device_bytes(rows).unwrap();
        assert!(matches!(
            Moe::new(&packed, rows, bytes - 1),
            Err(RibnError::OutOfMemory(_))
        ));
        let mut moe = Moe::new(&packed, rows, bytes).unwrap();
        eprintln!("{rows} rows: {bytes} additional device bytes");
        for layer in 0..40 {
            check(&mut moe, layer, rows, RoutedPhase::Prefill);
            if rows == 4 {
                check(&mut moe, layer, 1, RoutedPhase::Decode);
                check(&mut moe, layer, 3, RoutedPhase::Decode);
            }
        }
    }
}

#[test]
#[ignore = "requires pinned GGUF and idle CUDA device"]
fn joint_ranks() {
    let mut shard = Shard::open(std::env::var_os("RIBN_QWEN4_SHARD").unwrap()).unwrap();
    let stream = CudaContext::new(0).unwrap().new_stream().unwrap();
    let packed = PackedWeights::load(&stream, &mut shard, PackedWeights::LOAD_BYTES).unwrap();
    let mut moe = Moe::new(&packed, 2, Moe::device_bytes(2).unwrap()).unwrap();
    let injection = stream.clone_htod(&[1f32; 4]).unwrap();
    for layer in 0..40 {
        let x: Vec<_> = (0..HIDDEN)
            .map(|i| ((((i * 197 + layer * 47) % 305) as f32 - 152.).to_bits() >> 16) as u16)
            .collect();
        let input = stream.clone_htod(&x).unwrap();
        let mut state = stream.alloc_zeros::<u16>(4 * HIDDEN).unwrap();
        moe.enqueue(
            layer,
            RoutedPhase::Decode,
            &input.slice(..),
            &injection.slice(..),
            &mut state.slice_mut(..),
        )
        .unwrap();
        let slots = readback(&moe.routed.slots, TOP * HIDDEN);
        let joint_shared = readback(&moe.shared, HIDDEN);
        moe.routed
            .project(
                layer,
                RoutedPhase::Decode,
                &input.slice(..),
                &moe.ids.slice(..TOP),
                &moe.weights.slice(..TOP),
            )
            .unwrap();
        moe.project_shared(layer, RoutedPhase::Decode, &input.slice(..))
            .unwrap();
        compare("slots", &slots, &readback(&moe.routed.slots, TOP * HIDDEN));
        compare("shared", &joint_shared, &readback(&moe.shared, HIDDEN));
    }
}
