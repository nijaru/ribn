//! Compare complete packed decode experts, not the distinct prefill arithmetic.
use super::{Hidden, Router, Shard, bits, probes::expert::Probe, with_probe};
use ribn_models::arch::qwen4::experts::DecodeExpert;
use std::path::PathBuf;
use std::time::Instant;

#[test]
#[ignore = "requires decode mixed rows, packed shard, CUDA pointwise and expert probes"]
fn packed_decode() {
    let root = PathBuf::from(std::env::var_os("RIBN_QWEN4_CAPTURE").unwrap());
    let mut shard = Shard::open(std::env::var_os("RIBN_QWEN4_SHARD").unwrap()).unwrap();
    let mut probe = Probe::configured().unwrap().expect("set RIBN_QWEN4_EXPERT");
    let mut timings = [const { Vec::new() }; 5];
    with_probe(|math| {
        for layer in 0..40 {
            let router = Router::load(&mut shard, layer).unwrap();
            for pos in [0, 3, 6] {
                let row = std::fs::read(root.join(format!("{pos}-{layer}-mixed"))).unwrap();
                assert_eq!(row.len(), 4096);
                let x: Hidden =
                    std::array::from_fn(|i| u16::from_le_bytes([row[2 * i], row[2 * i + 1]]));
                let route = router.dispatch(&x, math).unwrap();
                for &(id, _) in route.experts() {
                    let expert = shard.expert(layer, Some(id)).unwrap();
                    let start = Instant::now();
                    let expected = expert.routed_decode(&x, math).unwrap();
                    let cpu = start.elapsed();
                    let start = Instant::now();
                    let result = probe.project(&expert, &x).unwrap();
                    let elapsed = start.elapsed();
                    for (i, (got, value)) in result.into_iter().zip(expected).enumerate() {
                        assert_eq!(
                            got,
                            bits(value),
                            "pos {pos} layer {layer} expert {id} output {i}"
                        );
                    }
                    timings[0].push(cpu.as_secs_f64() * 1e6);
                    timings[1].push(elapsed.as_secs_f64() * 1e6);
                    for (times, ms) in timings[2..].iter_mut().zip(probe.ms) {
                        times.push(f64::from(ms) * 1e3);
                    }
                }
            }
        }
    });
    probe.finish().unwrap();
    for (name, times) in [
        "CPU + pointwise",
        "CUDA round trip",
        "H2D",
        "kernels",
        "D2H",
    ]
    .into_iter()
    .zip(&mut timings)
    {
        assert_eq!(times.len(), 960);
        let cold = times[0];
        let warm = &mut times[1..];
        warm.sort_unstable_by(f64::total_cmp);
        eprintln!(
            "{name} us: first {cold:.2}, warm p50 {:.2}, p95 {:.2}, sum {:.2}",
            warm[warm.len() / 2],
            warm[warm.len() * 95 / 100],
            warm.iter().sum::<f64>()
        );
    }
}
