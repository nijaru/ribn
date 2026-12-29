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

    #[cfg(any(test, feature = "reference-gates"))]
    fn raw_embeddings(&mut self, ids: &[usize]) -> Result<Vec<f32>> {
        self.load_embeddings(ids, false)
    }

    /// Row-major, unit-weight RMS-normalized input for the text decoder.
    pub fn embeddings(&mut self, ids: &[usize]) -> Result<Vec<f32>> {
        self.load_embeddings(ids, true)
    }

    fn load_embeddings(&mut self, ids: &[usize], normalize: bool) -> Result<Vec<f32>> {
        let start = self.entries["token_embd.weight"].start;
        let file = &self.file;
        embedding_rows(ids, normalize, |id, buf| {
            let offset = start + (id * buf.len()) as u64;
            #[cfg(unix)]
            {
                use std::os::unix::fs::FileExt;
                file.read_exact_at(buf, offset)
            }
            #[cfg(not(unix))]
            {
                // Only the serial path runs on platforms without positional reads.
                let mut reader = file;
                reader.seek(SeekFrom::Start(offset))?;
                reader.read_exact(buf)
            }
        })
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

fn embedding_rows(
    ids: &[usize],
    normalize: bool,
    read: impl Fn(usize, &mut [u8]) -> std::io::Result<()> + Sync,
) -> Result<Vec<f32>> {
    if ids.iter().any(|&id| id >= VOCAB) {
        return Err(RibnError::InvalidArgument(
            "invalid Glimmer token ID".into(),
        ));
    }
    let len = ids
        .len()
        .checked_mul(H)
        .ok_or_else(|| RibnError::CapacityExceeded("Glimmer embedding size overflow".into()))?;
    let mut result = Vec::new();
    result
        .try_reserve_exact(len)
        .map_err(|e| RibnError::OutOfMemory(e.to_string()))?;
    result.resize(len, 0.);
    let rows = result.as_chunks_mut::<H>().0;
    let fill = |tokens: &[usize], rows: &mut [[f32; H]]| -> Result<()> {
        let mut buf = [0; H / 256 * 144];
        for (&id, row) in tokens.iter().zip(rows) {
            read(id, &mut buf)?;
            unpack(&buf, row);
            if normalize {
                let sum = row.iter().map(|&x| f64::from(x).powi(2)).sum::<f64>();
                let scale = (sum as f32 / H as f32 + 1e-5).sqrt().recip();
                for x in row {
                    *x *= scale;
                }
            }
        }
        Ok(())
    };

    #[cfg(unix)]
    if ids.len() >= 193 {
        const WORKERS: usize = 4;
        let chunk = ids.len().div_ceil(WORKERS);
        let completed = std::thread::scope(|scope| {
            let mut handles = Vec::with_capacity(WORKERS);
            let mut completed = 0;
            for (tokens, output) in ids.chunks(chunk).zip(rows.chunks_mut(chunk)) {
                match std::thread::Builder::new().spawn_scoped(scope, move || fill(tokens, output))
                {
                    Ok(handle) => {
                        handles.push(handle);
                        completed += tokens.len();
                    }
                    // Thread capacity is optional. Finish the unstarted suffix
                    // on the caller after the existing workers release their rows.
                    Err(_) => break,
                }
            }
            // Join every started worker even after a spawn, read or join failure.
            // Leaving a panicked worker to scope's implicit join would unwind.
            let mut status = Ok(());
            for handle in handles {
                status = status.and(handle.join().unwrap_or_else(|_| {
                    Err(RibnError::Execution(
                        "Glimmer embedding worker panicked".into(),
                    ))
                }));
            }
            status.map(|()| completed)
        })?;
        fill(&ids[completed..], &mut rows[completed..])?;
        return Ok(result);
    }
    fill(ids, rows)?;
    Ok(result)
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
    fn embeddings_match_serial_rows_across_parallel_threshold() {
        use std::io::Write;

        let path = std::env::temp_dir().join(format!("ribn-glimmer-{}.gguf", std::process::id()));
        let mut file = File::create_new(&path).unwrap();
        file.write_all(&[0; 32]).unwrap();
        let mut expected = Vec::new();
        for id in 0..3 {
            let mut packed = [0; H / 256 * 144];
            for (i, block) in packed.as_chunks_mut::<144>().0.iter_mut().enumerate() {
                block[..4].copy_from_slice(&[0, 0x38, 0, 0x34]);
                block[4..16].fill(0x11);
                block[16..].fill((i + id * 37) as u8);
            }
            file.write_all(&packed).unwrap();
            let mut row = vec![0.; H];
            unpack(&packed, &mut row);
            expected.push(row);
        }
        let entry = gguf::Entry {
            start: 32,
            kind: 12,
            shape: vec![H, VOCAB],
            bytes: H / 256 * 144 * VOCAB,
        };
        let mut model = Checkpoint {
            file,
            entries: [("token_embd.weight".into(), entry)].into(),
        };
        assert_eq!(
            model.raw_embeddings(&[2, 0]).unwrap(),
            [&expected[2][..], &expected[0]].concat()
        );
        for row in &mut expected {
            let sum = row.iter().map(|&x| f64::from(x).powi(2)).sum::<f64>();
            let scale = (sum as f32 / H as f32 + 1e-5).sqrt().recip();
            for x in row {
                *x *= scale;
            }
        }
        for count in [0, 1, 192, 193, 196] {
            let ids: Vec<_> = [2, 0, 1, 2, 1].into_iter().cycle().take(count).collect();
            let output = model.embeddings(&ids).unwrap();
            assert_eq!(output.len(), count * H);
            for (row, id) in output.as_chunks::<H>().0.iter().zip(ids) {
                assert_eq!(row.as_slice(), expected[id]);
            }
        }
        let mut ids = [3; 193]; // All reads would hit EOF; validate the last ID first.
        ids[192] = VOCAB;
        assert!(matches!(
            model.embeddings(&ids),
            Err(RibnError::InvalidArgument(_))
        ));
        ids[192] = 0;
        assert!(
            matches!(model.embeddings(&ids), Err(RibnError::Io(e)) if e.kind() == std::io::ErrorKind::UnexpectedEof)
        );
        drop(model);
        std::fs::remove_file(path).unwrap();
    }

    #[cfg(unix)]
    #[test]
    fn embedding_worker_panics_are_joined_and_reported() {
        use std::sync::atomic::{AtomicUsize, Ordering};

        // Each worker fails on its first read, including those joined after the first error.
        let started = AtomicUsize::new(0);
        let result = embedding_rows(&[0; 193], true, |_, _| {
            started.fetch_add(1, Ordering::Relaxed);
            panic!("worker failed");
        });
        assert!(matches!(result, Err(RibnError::Execution(_))));
        assert_eq!(started.into_inner(), 4);
    }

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
