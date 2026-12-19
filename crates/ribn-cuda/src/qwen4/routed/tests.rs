use super::*;
use cudarc::driver::CudaContext;
use ribn_models::arch::qwen4::shard::Shard;
use std::path::PathBuf;

pub(super) fn words<T, const N: usize>(bytes: &[u8], decode: impl Fn([u8; N]) -> T) -> Vec<T> {
    let (chunks, tail) = bytes.as_chunks::<N>();
    assert_eq!(tail.len(), 0);
    chunks.iter().copied().map(decode).collect()
}

fn by_expert(ids: &[u8], act: &[u16], mut expected: Vec<u16>) -> (Vec<[u16; INNER]>, Vec<u16>) {
    // Seppia groups intermediate activations by ascending expert
    // ID. Within an ID, compare whole rows without assuming a
    // scatter order. Down and output must match in original order.
    let mut order: Vec<_> = (0..ids.len()).collect();
    order.sort_by_key(|&i| ids[i]);

    assert_eq!(expected.len(), act.len());
    let mut grouped: Vec<_> = order
        .iter()
        .map(|&i| act.as_chunks::<INNER>().0[i])
        .collect();
    let mut start = 0;
    for group in order.chunk_by(|&a, &b| ids[a] == ids[b]) {
        let end = start + group.len();
        grouped[start..end].sort_unstable();
        expected.as_chunks_mut::<INNER>().0[start..end].sort_unstable();
        start = end;
    }

    (grouped, expected)
}

#[test]
fn workspace_bound() {
    assert!(RoutedExperts::workspace_bytes(0).is_err());
    assert_eq!(RoutedExperts::workspace_bytes(256).unwrap(), 256 * 49_664);
    assert!(RoutedExperts::workspace_bytes(257).is_err());
}

#[test]
#[ignore = "requires pinned first shard and idle CUDA device"]
fn grouped_routes() {
    let mut shard = Shard::open(std::env::var_os("RIBN_QWEN4_SHARD").unwrap()).unwrap();
    let stream = CudaContext::new(0).unwrap().new_stream().unwrap();
    let packed = PackedWeights::load(&stream, &mut shard, PackedWeights::LOAD_BYTES).unwrap();
    let bytes = RoutedExperts::workspace_bytes(256).unwrap();
    let mut experts = RoutedExperts::new(&packed, 256, bytes).unwrap();
    let x: Vec<_> = (0..256 * HIDDEN)
        .map(|i| {
            let magnitude = 0x3d00 + u16::try_from(i * 197 % 640).unwrap();
            if i % 3 == 0 {
                magnitude | 0x8000
            } else {
                magnitude
            }
        })
        .collect();
    let input = stream.clone_htod(&x).unwrap();
    let weights = stream.clone_htod(&[0.125_f32; 256 * TOP]).unwrap();
    // Cover all singles, the maximum 85 tiles per half, mixed tails, and full tiles.
    for count in [256, 128, 86, 85, 32, 28, 9, 8] {
        let ids: Vec<_> = (0..256 * TOP)
            .map(|i| u8::try_from(i % count).unwrap())
            .collect();
        let ids = stream.clone_htod(&ids).unwrap();
        let mut run = |start: usize, rows: usize| {
            let output = experts
                .project(
                    0,
                    RoutedPhase::Prefill,
                    &input.slice(start * HIDDEN..(start + rows) * HIDDEN),
                    &ids.slice(start * TOP..(start + rows) * TOP),
                    &weights.slice(start * TOP..(start + rows) * TOP),
                )
                .unwrap();
            let y = stream.clone_dtoh(&output.slice(..rows * HIDDEN)).unwrap();
            let act = stream
                .clone_dtoh(&experts.act.slice(..rows * TOP * INNER))
                .unwrap();
            let down = stream
                .clone_dtoh(&experts.slots.slice(..rows * TOP * HIDDEN))
                .unwrap();
            stream.synchronize().unwrap();
            (act, down, y)
        };
        for rows in [32, 64, 65, 95, 128, 224, 255, 256] {
            let (act, down, y) = run(0, rows);
            // Direct windows never reach the first grouped width.
            for start in (0..rows).step_by(31) {
                let end = (start + 31).min(rows);
                let (a, d, out) = run(start, end - start);
                let context = || format!("{rows} rows, {count} experts, {start}..{end}");
                assert!(
                    act[start * TOP * INNER..end * TOP * INNER] == a,
                    "gate: {}",
                    context()
                );
                assert!(
                    down[start * TOP * HIDDEN..end * TOP * HIDDEN] == d,
                    "down: {}",
                    context()
                );
                assert!(
                    y[start * HIDDEN..end * HIDDEN] == out,
                    "output: {}",
                    context()
                );
            }
        }
    }
}

#[test]
#[ignore = "requires pinned first shard, Seppia MoE captures and idle CUDA device"]
fn resident_routes() {
    let root = PathBuf::from(std::env::var_os("RIBN_QWEN4_CAPTURE").unwrap());
    let mut shard = Shard::open(std::env::var_os("RIBN_QWEN4_SHARD").unwrap()).unwrap();
    let stream = CudaContext::new(0).unwrap().new_stream().unwrap();
    let packed = PackedWeights::load(&stream, &mut shard, PackedWeights::LOAD_BYTES).unwrap();
    let bytes = RoutedExperts::workspace_bytes(4).unwrap();
    assert!(matches!(
        RoutedExperts::new(&packed, 4, bytes - 1),
        Err(RibnError::OutOfMemory(_))
    ));
    let mut experts = RoutedExperts::new(&packed, 4, bytes).unwrap();
    for layer in 0..40 {
        for positions in [&[][..], &[0], &[3], &[6], &[0, 3, 6]] {
            let prefill = positions.is_empty();
            let phase = if prefill {
                RoutedPhase::Prefill
            } else {
                RoutedPhase::Decode
            };
            let read = |key: &str| {
                if prefill {
                    std::fs::read(root.join(format!("capture-prefill/0-prefill-moe-{layer}-{key}")))
                        .unwrap()
                } else {
                    positions
                        .iter()
                        .flat_map(|p| {
                            std::fs::read(root.join(format!("capture-decode/{p}-{layer}-{key}")))
                                .unwrap()
                        })
                        .collect()
                }
            };
            let bf = |key| words(&read(key), u16::from_le_bytes);
            let floats = |key| words(&read(key), f32::from_le_bytes);
            let ids = words(&read("ids"), |v| {
                u8::try_from(u32::from_le_bytes(v)).unwrap()
            });
            let x = bf(if prefill { "x" } else { "mixed" });
            let w = floats("weights");
            let input = stream.clone_htod(&x).unwrap();
            let indices = stream.clone_htod(&ids).unwrap();
            let weights = stream.clone_htod(&w).unwrap();
            stream.synchronize().unwrap();
            assert_eq!(
                input.len(),
                if prefill { 4 } else { positions.len() } * HIDDEN
            );
            let x = input.slice(..);
            let route = indices.slice(..);
            let w = weights.slice(..);
            assert!(experts.project(40, phase, &x, &route, &w).is_err());
            assert!(
                experts
                    .project(layer, phase, &x, &route.slice(1..), &w)
                    .is_err()
            );
            let output = experts.project(layer, phase, &x, &route, &w).unwrap();
            let got = stream.clone_dtoh(&output).unwrap();
            stream.synchronize().unwrap();
            let check = |stage, actual: &[u16], expected: &[u16]| {
                assert_eq!(actual.len(), expected.len());
                for (i, (&a, &b)) in actual.iter().zip(expected).enumerate() {
                    assert_eq!(a, b, "layer {layer} decode={positions:?} {stage} at {i}");
                    assert_ne!(a & 0x7f80, 0x7f80);
                }
            };
            if prefill {
                let act = stream.clone_dtoh(&experts.act).unwrap();
                let slots = stream.clone_dtoh(&experts.slots).unwrap();
                stream.synchronize().unwrap();
                let (grouped, expected) = by_expert(&ids, &act, bf("activation"));
                check("activation", grouped.as_flattened(), &expected);
                check("down", &slots, &bf("down"));
                check("out", &got, &bf("out"));
            } else {
                let expected = floats("routed")
                    .into_iter()
                    .map(|x| {
                        assert_eq!(x.to_bits() & 0xffff, 0);
                        (x.to_bits() >> 16) as u16
                    })
                    .collect::<Vec<_>>();
                check("routed", &got, &expected);
            }
        }
    }
}
