use super::*;
use cudarc::driver::{CudaContext, DeviceRepr};
use ribn_models::arch::qwen4::shard::Shard;
use std::path::{Path, PathBuf};

pub(super) fn check<T: DeviceRepr + Copy, const N: usize>(
    path: &Path,
    values: &CudaSlice<T>,
    n: usize,
    encode: impl Fn(T) -> [u8; N],
) {
    let stream = values.stream();
    let got = stream.clone_dtoh(&values.slice(..n)).unwrap();
    stream.synchronize().unwrap();
    let bytes = std::fs::read(path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    assert_eq!(bytes.len(), n * N, "{}", path.display());
    for (i, (&a, &b)) in got.iter().zip(bytes.as_chunks::<N>().0).enumerate() {
        assert_eq!(encode(a), b, "{} at {i}", path.display());
    }
}

fn step(
    block: &mut Blocks<'_>,
    shard: &mut Shard,
    mut carry: GdnCarry,
    root: &Path,
    start: usize,
    n: usize,
) -> GdnCarry {
    let mut branches = Vec::with_capacity(n * 8192);
    for pos in start..start + n {
        let token = (100 + (pos * 197 + pos / 19) % 30000) as u32;
        let embedding = shard.embedding(token).unwrap();
        for _ in 0..4 {
            branches.extend_from_slice(&embedding);
        }
    }
    let mut state = block.stream.clone_htod(&branches).unwrap();
    block.stream.synchronize().unwrap();
    block.enqueue(0, [&mut carry], &mut state).unwrap();
    block.stream.synchronize().unwrap();
    let bf = |name: &str, data: &CudaSlice<u16>, width| {
        check(&root.join(name), data, n * width, |value| {
            assert_ne!(value & 0x7f80, 0x7f80);
            value.to_le_bytes()
        });
    };
    let fp = |name: &str, data: &CudaSlice<f32>, count| {
        check(&root.join(name), data, count, |value| {
            assert!(value.is_finite());
            value.to_le_bytes()
        });
    };
    if n > 1 {
        bf("0-prefill-0-conv", &block.conv, 8192);
        fp("0-prefill-0-g", &block.g, n * 32);
        fp("0-prefill-0-beta", &block.beta, n * 32);
        bf("0-prefill-0-core", &block.core, 4096);
        bf("0-prefill-0-heads", &block.heads, 4096);
        fp(&format!("{n}-state"), &carry.matrix, MATRIX);
        bf("0-prefill-0-attn-out", &block.projection, 2048);
        bf("0-prefill-moe-0-x", &block.mixed, 2048);
        fp("0-prefill-0-inject", &block.inject, n * 4);
        bf("0-prefill-0-after", &state, 8192);
    } else {
        if root.ends_with("decode") {
            bf(&format!("{start}-conv"), &block.conv, 8192);
            bf(&format!("{start}-gated"), &block.heads, 4096);
            fp(&format!("{start}-carry"), &carry.matrix, MATRIX);
            bf(&format!("{start}-0-mixed"), &block.mixed, 2048);
        }
        bf(&format!("{start}-0-projection"), &block.projection, 2048);
        bf(&format!("{start}-0-after"), &state, 8192);
    }
    carry
}

#[test]
#[ignore = "requires pinned first shard, block captures and idle CUDA device"]
fn first_block() {
    let root = PathBuf::from(std::env::var_os("RIBN_QWEN4_CAPTURE").unwrap());
    let mut shard = Shard::open(std::env::var_os("RIBN_QWEN4_SHARD").unwrap()).unwrap();
    let ctx = CudaContext::new(0).unwrap();
    let stream = ctx.new_stream().unwrap();
    let weights = PackedWeights::load(&stream, &mut shard, PackedWeights::LOAD_BYTES).unwrap();
    for rows in [4, 33] {
        let bytes = Blocks::device_bytes(rows).unwrap();
        assert!(matches!(
            Blocks::new(&weights, rows, bytes - 1),
            Err(RibnError::OutOfMemory(_))
        ));
        let mut block = Blocks::new(&weights, rows, bytes).unwrap();
        assert!(matches!(
            block.reset(GdnCarry::BYTES - 1),
            Err(RibnError::OutOfMemory(_))
        ));
        let mut wrong = stream.alloc_zeros(8191).unwrap();
        assert!(
            block
                .enqueue(0, [&mut block.reset(GdnCarry::BYTES).unwrap()], &mut wrong)
                .is_err()
        );
        let dir = root.join(rows.to_string());
        let carry = block.reset(GdnCarry::BYTES).unwrap();
        let mut carry = step(&mut block, &mut shard, carry, &dir, 0, rows);
        eprintln!(
            "{rows} prefill rows: {bytes} bytes, {} free after call",
            ctx.mem_get_info().unwrap().0
        );
        if rows == 4 {
            // Same tokens, different arithmetic histories. Alternate the
            // two sequences to expose any carry hidden in shared scratch.
            let mut control = block.reset(GdnCarry::BYTES).unwrap();
            for pos in 0..7 {
                control = step(
                    &mut block,
                    &mut shard,
                    control,
                    &root.join("decode"),
                    pos,
                    1,
                );
                if pos >= rows {
                    carry = step(&mut block, &mut shard, carry, &dir, pos, 1);
                }
            }
            eprintln!("seven interleaved reset decode rows passed");
        } else {
            for pos in rows..rows + 3 {
                carry = step(&mut block, &mut shard, carry, &dir, pos, 1);
            }
        }
        eprintln!("{rows} + three decode rows passed");
    }
}
