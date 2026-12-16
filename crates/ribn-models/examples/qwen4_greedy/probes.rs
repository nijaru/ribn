//! CUDA arithmetic adapters shared by the standalone example and parity tests.
use ribn_core::HostTable;
use ribn_models::arch::qwen4::{
    Math, Pointwise,
    experts::{Hidden, Router},
    sequence::{Head, Sequence},
};
use std::io::{Read, Write};
use std::process::{Command, Stdio};

#[path = "expert.rs"]
pub(super) mod expert;
#[path = "fp8.rs"]
pub(super) mod fp8;

fn ple_gemm(weights: &[Hidden], inputs: &[Hidden]) -> Vec<u16> {
    let mut child = Command::new(std::env::var_os("RIBN_QWEN4_ROUTER_GEMM").unwrap())
        .arg(weights.len().to_string())
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()
        .unwrap();
    let mut writer = std::io::BufWriter::new(child.stdin.take().unwrap());
    writer
        .write_all(&u32::try_from(inputs.len()).unwrap().to_le_bytes())
        .unwrap();
    for value in weights.iter().chain(inputs).flatten() {
        writer.write_all(&value.to_le_bytes()).unwrap();
    }
    writer.flush().unwrap();
    drop(writer);
    let output = child.wait_with_output().unwrap();
    assert!(output.status.success());
    assert_eq!(output.stdout.len(), 2 * weights.len() * inputs.len());
    output
        .stdout
        .as_chunks::<2>()
        .0
        .iter()
        .map(|&x| u16::from_le_bytes(x))
        .collect()
}

pub(super) struct RouterGemm {
    child: std::process::Child,
    prompt: usize,
}

impl RouterGemm {
    pub(super) fn new(prompt: usize) -> Self {
        let mut child = Command::new(std::env::var_os("RIBN_QWEN4_ROUTER_GEMM").unwrap())
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .spawn()
            .unwrap();
        child
            .stdin
            .as_mut()
            .unwrap()
            .write_all(&u32::try_from(prompt).unwrap().to_le_bytes())
            .unwrap();
        Self { child, prompt }
    }

    pub(super) fn project(&mut self, router: &Router, inputs: &[Hidden]) -> Vec<[f32; 256]> {
        assert_eq!(inputs.len(), self.prompt);
        let mut bytes: Vec<_> = router
            .weights()
            .iter()
            .chain(inputs)
            .flatten()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        self.child
            .stdin
            .as_mut()
            .unwrap()
            .write_all(&bytes)
            .unwrap();
        bytes.truncate(self.prompt * 256 * 4);
        self.child
            .stdout
            .as_mut()
            .unwrap()
            .read_exact(&mut bytes)
            .unwrap();
        bytes
            .as_chunks::<1024>()
            .0
            .iter()
            .map(|row| std::array::from_fn(|i| f32::from_le_bytes(row.as_chunks::<4>().0[i])))
            .collect()
    }

    pub(super) fn finish(mut self) {
        assert!(self.child.wait().unwrap().success());
    }
}

pub(super) fn with_probe<T>(run: impl FnOnce(&mut Math<'_>) -> T) -> T {
    let mut child = Command::new(std::env::var_os("RIBN_QWEN4_POINTWISE").unwrap())
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()
        .unwrap();
    let mut input = child.stdin.take().unwrap();
    let mut output = child.stdout.take().unwrap();
    let mut bytes = Vec::new();
    let result = {
        let mut math = |op: Pointwise, row: &mut [f32]| {
            let tag = match op {
                Pointwise::Sigmoid => 0u32,
                Pointwise::Silu => 1,
                Pointwise::Rsqrt => 2,
                Pointwise::Exp2 => 3,
                Pointwise::Exp => 4,
                Pointwise::Softplus => 5,
                Pointwise::Sin => 6,
                Pointwise::Cos => 7,
                Pointwise::FastRecip => 8,
            };
            bytes.clear();
            bytes.extend(tag.to_le_bytes());
            bytes.extend(u32::try_from(row.len()).unwrap().to_le_bytes());
            bytes.extend(row.iter().flat_map(|x| x.to_le_bytes()));
            input.write_all(&bytes).unwrap();
            let data = &mut bytes[8..];
            output.read_exact(data).unwrap();
            for (dst, chunk) in row.iter_mut().zip(data.as_chunks::<4>().0) {
                *dst = f32::from_le_bytes(*chunk);
                assert!(dst.is_finite());
            }
        };
        run(&mut math)
    };
    drop(input);
    assert!(child.wait().unwrap().success());
    result
}

struct Kernels {
    router: RouterGemm,
    fp8: Option<fp8::Probe>,
}

impl ribn_models::arch::qwen4::sequence::PrefillKernels for Kernels {
    fn router(&mut self, router: &Router, inputs: &[Hidden]) -> Vec<[f32; 256]> {
        self.router.project(router, inputs)
    }
    fn ple(&mut self, weights: &[Hidden], inputs: &[Hidden]) -> Vec<u16> {
        ple_gemm(weights, inputs)
    }
    fn fp8(&mut self) -> &mut dyn ribn_models::arch::qwen4::projections::fp8::Gemm {
        self.fp8.get_or_insert_with(fp8::Probe::new)
    }
}

pub(super) fn prefill<'a>(
    model: Sequence<'a>,
    tokens: &[u32],
    math: &mut Math<'_>,
) -> ribn_core::Result<(Sequence<'a>, Head)> {
    let mut kernels = Kernels {
        router: RouterGemm::new(tokens.len()),
        fp8: None,
    };
    let result = model.prefill(tokens, &mut kernels, math);
    kernels.router.finish();
    result
}

pub(super) fn ple_table() -> ribn_core::Result<HostTable> {
    HostTable::open_iq4_nl_shard(
        std::env::var_os("RIBN_PLE_SHARD").unwrap().as_ref(),
        "per_layer_token_embd.weight",
        [160_003_584, 128],
        912,
    )
}
