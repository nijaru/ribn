use super::{Command, Read, Stdio, Write};
use ribn_models::arch::qwen4::projections::fp8::Gemm;

pub(crate) struct Probe(std::process::Child);

impl Probe {
    pub(crate) fn new() -> Self {
        Self(
            Command::new(std::env::var_os("RIBN_QWEN4_FP8").unwrap())
                .stdin(Stdio::piped())
                .stdout(Stdio::piped())
                .spawn()
                .unwrap(),
        )
    }
}

impl Gemm for Probe {
    fn multiply(&mut self, [m, n, k]: [usize; 3], weights: &[u8], inputs: &[u8]) -> Vec<u16> {
        assert_eq!(weights.len(), n * k);
        assert_eq!(inputs.len(), m * k);
        let writer = self.0.stdin.as_mut().unwrap();
        for dim in [m, n, k] {
            writer
                .write_all(&u32::try_from(dim).unwrap().to_le_bytes())
                .unwrap();
        }
        writer.write_all(weights).unwrap();
        writer.write_all(inputs).unwrap();
        let mut bytes = vec![0; 2 * m * n];
        self.0
            .stdout
            .as_mut()
            .unwrap()
            .read_exact(&mut bytes)
            .unwrap();
        bytes
            .as_chunks::<2>()
            .0
            .iter()
            .map(|&v| u16::from_le_bytes(v))
            .collect()
    }
}

impl Drop for Probe {
    fn drop(&mut self) {
        let status = self.0.wait();
        if !std::thread::panicking() {
            assert!(status.unwrap().success());
        }
    }
}
