//! Optional packed decode arithmetic for the standalone example and parity tests.
use ribn_core::{Result, RibnError, dtype::bf16_to_f32};
use ribn_models::arch::qwen4::experts::{DecodeExpert, Expert, Hidden};
use std::io::{Read, Write};
use std::process::{Child, Command, Stdio};

pub(crate) struct Probe {
    child: Child,
    pub(crate) ms: [f32; 3],
}

impl Probe {
    pub(crate) fn configured() -> Result<Option<Self>> {
        let Some(exe) = std::env::var_os("RIBN_QWEN4_EXPERT") else {
            return Ok(None);
        };
        let child = Command::new(exe)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .spawn()?;
        Ok(Some(Self { child, ms: [0.; 3] }))
    }

    pub(crate) fn finish(mut self) -> Result<()> {
        if !self.child.wait()?.success() {
            return Err(RibnError::Execution("CUDA expert probe failed".into()));
        }
        Ok(())
    }
}

impl Drop for Probe {
    fn drop(&mut self) {
        // On a partial request close both pipes before reaping the helper.
        self.child.stdin.take();
        self.child.stdout.take();
        let _ = self.child.wait();
    }
}

impl DecodeExpert for Probe {
    fn project(&mut self, expert: &Expert, x: &Hidden) -> Result<Hidden> {
        if [expert.gate.len(), expert.up.len(), expert.down.len()]
            != [512 * 1088, 512 * 1088, 2048 * 288]
        {
            return Err(RibnError::TensorFormat(
                "wrong packed decode expert size".into(),
            ));
        }
        let input = self.child.stdin.as_mut().unwrap();
        input.write_all(x.map(u16::to_le_bytes).as_flattened())?;
        for bytes in [&expert.gate, &expert.up, &expert.down] {
            input.write_all(bytes)?;
        }
        let mut reply = [0u8; 4096 + 12];
        self.child.stdout.as_mut().unwrap().read_exact(&mut reply)?;
        let row: Hidden =
            std::array::from_fn(|i| u16::from_le_bytes([reply[2 * i], reply[2 * i + 1]]));
        if row.iter().any(|&v| !bf16_to_f32(v).is_finite()) {
            return Err(RibnError::Execution("nonfinite CUDA expert output".into()));
        }
        for (ms, bytes) in self.ms.iter_mut().zip(reply[4096..].as_chunks::<4>().0) {
            *ms = f32::from_le_bytes(*bytes);
        }
        Ok(row)
    }
}
