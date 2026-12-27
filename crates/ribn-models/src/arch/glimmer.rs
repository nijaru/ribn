//! Muse Glimmer 1.5 30B text weights, Unsloth UD-Q4_K_XL revision
//! 2dd5a0f81302c37277e463196ef0f0fe71d331ee. No drafter or vision tower.
use super::gguf;
use ribn_core::dtype::fp16_to_f32;
use ribn_core::{Result, RibnError};
use std::{
    fs::File,
    io::{Read, Seek, SeekFrom},
    path::Path,
};

mod chat;
mod tokenizer;
pub use tokenizer::Vocabulary;

const SIZE: u64 = 15_686_273_120;
const HEADER: usize = 13_123_680;
const DIGEST: [u8; 32] = [
    0xe9, 0xd7, 0x0a, 0xe2, 0x32, 0x54, 0xf1, 0x11, 0x52, 0x29, 0x54, 0x90, 0x06, 0xd8, 0xc8, 0xa4,
    0x8a, 0xf7, 0x6d, 0xf9, 0x4a, 0x81, 0x1e, 0x3e, 0x5d, 0x29, 0x4c, 0xbb, 0x67, 0x6c, 0xe9, 0x63,
];
const H: usize = 6656;
const FF: usize = 19968;
const VOCAB: usize = 202_048;

fn softcap(raw: f32) -> f32 {
    20. * (raw * 0.196_116_13 / 20.).tanh()
}

/// A complete, finite vocabulary projection before scaling and softcapping.
pub struct OutputRow(Vec<f32>);

impl OutputRow {
    pub fn checked(raw: Vec<f32>) -> Result<Self> {
        if raw.len() != VOCAB || raw.iter().any(|x| !x.is_finite()) {
            return Err(RibnError::Execution("invalid Glimmer output row".into()));
        }
        Ok(Self(raw))
    }

    #[must_use]
    pub fn into_logits(mut self) -> Vec<f32> {
        for x in &mut self.0 {
            *x = softcap(*x);
        }
        self.0
    }

    /// Find a strictly positive greedy winner in a validated, unmasked raw row.
    /// Positive scaling and tanh cannot turn nonpositive inputs positive. Still
    /// compare the transformed scores: rounding and saturation can create ties.
    /// If every result is nonpositive (including underflow to zero), the caller
    /// must sample the full transformed row.
    #[must_use]
    pub fn positive_greedy(&self) -> Option<u32> {
        let mut winner = None;
        let mut best = 0.;
        for (id, &value) in self.0.iter().enumerate() {
            if value > 0. {
                let score = softcap(value);
                if score > best {
                    best = score;
                    winner = Some(id as u32);
                }
            }
        }
        winner
    }
}

pub struct Checkpoint {
    file: File,
    entries: std::collections::BTreeMap<String, gguf::Entry>,
}

impl Checkpoint {
    /// Validate the layout, not the contents of the tensor payload.
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        Self::load(path).map(|(checkpoint, _)| checkpoint)
    }

    /// Load the vocabulary from the same validated header as the text weights.
    pub fn open_with_vocabulary(path: impl AsRef<Path>) -> Result<(Self, Vocabulary)> {
        let (checkpoint, header) = Self::load(path)?;
        Ok((checkpoint, Vocabulary::from_header(&header)?))
    }

    /// Authenticate the complete pinned artifact on the execution handle.
    /// The file must remain immutable for the lifetime of the decoder.
    pub fn verified(path: impl AsRef<Path>) -> Result<(Self, Vocabulary)> {
        const SHA256: [u8; 32] = [
            0x63, 0x8b, 0xff, 0x03, 0xd0, 0x1a, 0x73, 0xb9, 0xa6, 0xef, 0xb8, 0x69, 0xf8, 0x04,
            0x4e, 0x62, 0x9f, 0x42, 0x66, 0x4e, 0x94, 0x7d, 0x1f, 0xc4, 0x19, 0x56, 0xcd, 0xc1,
            0x92, 0xd5, 0x84, 0xfa,
        ];
        let (mut model, vocab) = Self::open_with_vocabulary(path)?;
        verify_digest(&mut model.file, SHA256)?;
        Ok((model, vocab))
    }

    fn load(path: impl AsRef<Path>) -> Result<(Self, Vec<u8>)> {
        let mut file = File::open(path)?;
        if file.metadata()?.len() != SIZE {
            return Err(RibnError::TensorFormat(
                "unexpected Glimmer file length".into(),
            ));
        }
        let mut header = vec![0; HEADER];
        file.read_exact(&mut header)?;
        let entries = gguf::directory(&header, DIGEST, 13_080_029, SIZE)?;
        let check = |name: &str, shape: &[usize]| -> Result<()> {
            // GGML dimensions are innermost first. Norms are F32; matrices
            // contain 144-byte Q4_K blocks of 256 elements.
            let (kind, bytes) = match shape {
                [n] => (0, n * 4),
                [k, n] => (12, k / 256 * 144 * n),
                _ => unreachable!(),
            };
            if !entries
                .get(name)
                .is_some_and(|e| e.kind == kind && e.shape == shape && e.bytes == bytes)
            {
                return Err(RibnError::TensorFormat(format!(
                    "invalid Glimmer tensor {name}"
                )));
            }
            Ok(())
        };
        check("token_embd.weight", &[H, VOCAB])?;
        check("output.weight", &[H, VOCAB])?;
        check("output_norm.weight", &[H])?;
        for i in 0..52 {
            for (name, shape) in [
                ("attn_norm", &[H][..]),
                ("ffn_norm", &[H]),
                ("post_attention_norm", &[H]),
                ("post_ffw_norm", &[H]),
                ("attn_q_norm", &[128]),
                ("attn_k_norm", &[128]),
                ("attn_q", &[H, 4096]),
                ("attn_gate", &[H, 4096]),
                ("attn_k", &[H, 256]),
                ("attn_v", &[H, 256]),
                ("attn_output", &[4096, H]),
                ("ffn_up", &[H, FF]),
                ("ffn_gate", &[H, FF]),
                ("ffn_down", &[FF, H]),
            ] {
                check(&format!("blk.{i}.{name}.weight"), shape)?;
            }
        }
        Ok((Self { file, entries }, header))
    }

    fn raw_embeddings(&mut self, ids: &[usize]) -> Result<Vec<f32>> {
        if ids.iter().any(|&id| id >= VOCAB) {
            return Err(RibnError::InvalidArgument(
                "invalid Glimmer token ID".into(),
            ));
        }
        let start = self.entries["token_embd.weight"].start;
        let mut buf = vec![0; H / 256 * 144];
        let mut result = vec![0.; ids.len() * H];
        for (&id, row) in ids.iter().zip(result.as_chunks_mut::<H>().0) {
            self.file
                .seek(SeekFrom::Start(start + (id * buf.len()) as u64))?;
            self.file.read_exact(&mut buf)?;
            unpack(&buf, row);
        }
        Ok(result)
    }

    /// Row-major, unit-weight RMS-normalized input for the text decoder.
    pub fn embeddings(&mut self, ids: &[usize]) -> Result<Vec<f32>> {
        let mut result = self.raw_embeddings(ids)?;
        for row in result.as_chunks_mut::<H>().0 {
            let sum = row.iter().map(|&x| f64::from(x).powi(2)).sum::<f64>();
            let scale = (sum as f32 / H as f32 + 1e-5).sqrt().recip();
            for x in row {
                *x *= scale;
            }
        }
        Ok(result)
    }

    /// Decoder and output tensors in file order. Token embedding rows are
    /// read separately on the host.
    #[must_use]
    pub fn decoder_weights(&self) -> Vec<String> {
        let mut entries: Vec<_> = self
            .entries
            .iter()
            .filter(|(name, _)| name.as_str() != "token_embd.weight")
            .collect();
        entries.sort_unstable_by_key(|(_, entry)| entry.start);
        entries.into_iter().map(|(name, _)| name.clone()).collect()
    }

    /// Read one packed matrix or F32 norm without staging the full model.
    pub fn read_weight(&mut self, name: &str) -> Result<Vec<u8>> {
        let entry = self
            .entries
            .get(name)
            .ok_or_else(|| RibnError::TensorFormat(format!("unknown Glimmer tensor {name}")))?;
        self.file.seek(SeekFrom::Start(entry.start))?;
        let mut data = vec![0; entry.bytes];
        self.file.read_exact(&mut data)?;
        Ok(data)
    }
}

fn verify_digest(file: &mut File, expected: [u8; 32]) -> Result<()> {
    use sha2::{Digest, Sha256};
    file.rewind()?;
    let mut hash = Sha256::new();
    let mut buf = vec![0; 1 << 20];
    loop {
        let n = file.read(&mut buf)?;
        if n == 0 {
            break;
        }
        hash.update(&buf[..n]);
    }
    if hash.finalize().as_slice() != expected {
        return Err(RibnError::TensorFormat("wrong Glimmer GGUF SHA-256".into()));
    }
    Ok(())
}

fn unpack(bytes: &[u8], dst: &mut [f32]) {
    assert_eq!(bytes.len() * 256, dst.len() * 144);
    for (b, out) in bytes
        .as_chunks::<144>()
        .0
        .iter()
        .zip(dst.as_chunks_mut::<256>().0)
    {
        let d = fp16_to_f32(u16::from_le_bytes([b[0], b[1]]));
        let min = fp16_to_f32(u16::from_le_bytes([b[2], b[3]]));
        for (g, group) in out.as_chunks_mut::<32>().0.iter_mut().enumerate() {
            let (s, m) = gguf::scale_min(b, g);
            let scale = d * f32::from(s);
            let offset = min * f32::from(m);
            for (i, x) in group.iter_mut().enumerate() {
                let q = b[16 + g / 2 * 32 + i] >> (4 * (g % 2));
                *x = scale * f32::from(q & 15) - offset;
            }
        }
    }
}

#[cfg(any(test, feature = "reference-gates"))]
pub mod reference;

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn positive_winner_preserves_softcap_ties_and_fallback() {
        for (prefix, expected) in [
            ([0., -0., f32::from_bits(1)], None),
            ([-5., -1., -2.], None),
            ([1., 3., 3.], Some(1)),
            ([1., 10_000., f32::MAX], Some(1)),
        ] {
            let mut raw = vec![-10.; VOCAB];
            raw[..3].copy_from_slice(&prefix);
            let row = OutputRow::checked(raw).unwrap();
            let winner = row.positive_greedy();
            assert_eq!(winner, expected);
            let logits = row.into_logits();
            let full = ribn_core::sample_from_logits(
                &logits,
                None,
                None,
                &ribn_core::SamplingParams::default(),
                0.,
            );
            if let Some(id) = winner {
                assert_eq!(Some(id), full);
            } else {
                assert!(logits.iter().all(|&x| x <= 0.));
            }
        }
    }

    #[test]
    fn validation_includes_nonwinning_scores() {
        assert!(OutputRow::checked(vec![1.; VOCAB - 1]).is_err());
        for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            let mut row = vec![1.; VOCAB];
            row[VOCAB - 1] = bad;
            assert!(OutputRow::checked(row).is_err());
        }
    }

    #[test]
    fn rejects_unknown_header() {
        assert!(gguf::directory(&[0; 24], DIGEST, 13_080_029, SIZE).is_err());
    }
    #[test]
    #[ignore = "requires RIBN_GLIMMER_GGUF"]
    fn text_weights() {
        let mut model = Checkpoint::open(std::env::var_os("RIBN_GLIMMER_GGUF").unwrap()).unwrap();
        assert_eq!(model.entries.len(), 731);
        assert!(model.read_weight("blk.52.attn_norm.weight").is_err());
        for i in [0, 51] {
            let norm = model
                .read_weight(&format!("blk.{i}.attn_norm.weight"))
                .unwrap();
            assert!(
                norm.as_chunks::<4>()
                    .0
                    .iter()
                    .all(|v| f32::from_le_bytes(*v).is_finite())
            );
            assert_eq!(
                model
                    .read_weight(&format!("blk.{i}.attn_k.weight"))
                    .unwrap()
                    .len(),
                H * 144
            );
        }
    }
}
