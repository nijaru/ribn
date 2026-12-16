//! Bounded reads from shard one of the pinned Unsloth UD-IQ4_XS pair.
//! The directory digest pins the metadata, tensor layout and offsets, not
//! the payload. Verify both complete files with the inventory before replay.
use super::experts::Expert;
use ribn_core::{Result, RibnError};
use sha2::{Digest, Sha256};
use std::{
    collections::BTreeMap,
    fs::File,
    io::{Read, Seek, SeekFrom},
    path::Path,
};

mod checkpoint;
pub use checkpoint::{Checkpoint, Vocabulary};

const SIZE: u64 = 20_516_282_464;
const HEADER: usize = 11_006_560;
const DIRECTORY: usize = 10_948_108;
const DIGEST: [u8; 32] = [
    0xbf, 0x29, 0xc0, 0xed, 0x4c, 0x61, 0xb4, 0x8f, 0x29, 0x2a, 0x48, 0x92, 0xe6, 0xa7, 0x88, 0xcd,
    0xc1, 0x46, 0x27, 0x9f, 0x24, 0x7c, 0xbd, 0xda, 0xb5, 0x1a, 0xad, 0xf2, 0x71, 0x49, 0x10, 0xeb,
];

// GGML type IDs present in the projections and feed-forward weights.
#[derive(Clone, Copy)]
#[repr(u32)]
pub(super) enum Kind {
    F32 = 0,
    F16 = 1,
    Q8 = 8,
    Q4K = 12,
    Q5K = 13,
    Q6K = 14,
    Iq4Xs = 23,
    Bf16 = 30,
}

fn take<const N: usize>(src: &mut &[u8]) -> [u8; N] {
    *src.split_off(..N).unwrap().first_chunk().unwrap()
}

struct Entry {
    kind: u32,
    shape: Vec<usize>,
    start: u64,
    bytes: usize,
}

pub struct Shard {
    file: File,
    entries: BTreeMap<String, Entry>,
}

// Only parse the authenticated, fixed GGUF v3 directory. No tokenizer parsing
// or allocation based on untrusted lengths. Offsets are in physical file order.
fn directory(header: &[u8]) -> Result<BTreeMap<String, Entry>> {
    if header.len() != HEADER || Sha256::digest(header).as_slice() != DIGEST {
        return Err(RibnError::TensorFormat(
            "unexpected Qwen4 shard-one directory".into(),
        ));
    }
    let mut src = &header[DIRECTORY..];
    let mut entries = BTreeMap::new();
    let count = u64::from_le_bytes(header[8..16].try_into().unwrap());
    let mut records = Vec::new();
    for _ in 0..count {
        let n = u64::from_le_bytes(take(&mut src)) as usize;
        let name = std::str::from_utf8(src.split_off(..n).unwrap()).unwrap();
        let rank = u32::from_le_bytes(take(&mut src));
        let shape = (0..rank)
            .map(|_| u64::from_le_bytes(take(&mut src)) as usize)
            .collect();
        let kind = u32::from_le_bytes(take(&mut src));
        let start = HEADER as u64 + u64::from_le_bytes(take(&mut src));
        records.push((name, kind, shape, start));
    }
    let mut end = SIZE;
    for (name, kind, shape, start) in records.into_iter().rev() {
        entries.insert(
            name.to_owned(),
            Entry {
                kind,
                shape,
                start,
                bytes: (end - start) as usize,
            },
        );
        end = start;
    }
    Ok(entries)
}

// The optional prediction block is not part of the text decoder. Keep the
// ordinary embedding row-addressable on the host, like the separate PLE table.
fn base_tensor(name: &str) -> bool {
    name != "token_embd.weight" && !name.starts_with("blk.40.")
}

impl Shard {
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        let mut file = File::open(path)?;
        if file.metadata()?.len() != SIZE {
            return Err(RibnError::TensorFormat(
                "unexpected Qwen4 shard-one length".into(),
            ));
        }
        let mut header = vec![0; HEADER];
        file.read_exact(&mut header)?;
        Ok(Self {
            file,
            entries: directory(&header)?,
        })
    }

    /// Encoded bytes for the pinned base decoder, without host row lookups.
    #[must_use]
    pub fn base_weight_bytes(&self) -> usize {
        // Disjoint ranges of the authenticated directory, bounded by SIZE.
        self.entries
            .iter()
            .filter(|(name, _)| base_tensor(name))
            .map(|(_, e)| e.bytes)
            .sum()
    }

    /// Visit the device-bound tensors in file order. The consumer must
    /// drain each bounded reader before the next tensor can be published.
    pub fn visit_base_weights(
        &mut self,
        mut visit: impl FnMut(&str, usize, &mut dyn Read) -> Result<()>,
    ) -> Result<()> {
        let mut tensors: Vec<_> = self
            .entries
            .iter()
            .filter(|(name, _)| base_tensor(name))
            .collect();
        tensors.sort_unstable_by_key(|(_, e)| e.start);
        for (name, entry) in tensors {
            self.file.seek(SeekFrom::Start(entry.start))?;
            let mut source = (&mut self.file).take(entry.bytes as u64);
            visit(name, entry.bytes, &mut source)?;
            if source.limit() != 0 {
                return Err(RibnError::Execution(format!(
                    "incomplete packed upload: {name}"
                )));
            }
        }
        Ok(())
    }

    /// Read exactly one packed `Q5_K` vocabulary row, without staging the table.
    pub fn embedding(&mut self, token: u32) -> Result<super::experts::Hidden> {
        if token >= 248_320 {
            return Err(RibnError::InvalidArgument(
                "Qwen4 token outside vocabulary".into(),
            ));
        }
        let e = &self.entries["token_embd.weight"];
        if e.kind != Kind::Q5K as u32 || e.shape != [2048, 248_320] || e.bytes != 248_320 * 1408 {
            return Err(RibnError::TensorFormat(
                "unexpected Qwen4 token table".into(),
            ));
        }
        let mut row = [0; 1408];
        self.file
            .seek(SeekFrom::Start(e.start + 1408 * u64::from(token)))?;
        self.file.read_exact(&mut row)?;
        super::packed::embedding(&row)
    }

    pub(super) fn matrix(
        &mut self,
        layer: usize,
        name: &str,
        kind: Kind,
        shape: &[usize],
        expert: Option<usize>,
    ) -> Result<Vec<u8>> {
        let suffix = match name {
            "ssm_a" | "ssm_dt.bias" => "",
            _ => ".weight",
        };
        let key = format!("blk.{layer}.{name}{suffix}");
        self.read_matrix(&key, kind, shape, expert)
    }

    pub(super) fn output(&mut self, key: &str, kind: Kind, shape: &[usize]) -> Result<Vec<u8>> {
        self.read_matrix(key, kind, shape, None)
    }

    fn read_matrix(
        &mut self,
        key: &str,
        kind: Kind,
        shape: &[usize],
        expert: Option<usize>,
    ) -> Result<Vec<u8>> {
        let entry = self
            .entries
            .get(key)
            .ok_or_else(|| RibnError::TensorFormat(format!("missing {key}")))?;
        if entry.kind != kind as u32
            || entry.shape != shape
            || expert.is_some_and(|id| id >= 256 || shape.last() != Some(&256))
        {
            return Err(RibnError::TensorFormat(format!(
                "unexpected format, shape or expert for {key}"
            )));
        }
        let len = entry.bytes / if expert.is_some() { 256 } else { 1 };
        self.file.seek(SeekFrom::Start(
            entry.start + (len * expert.unwrap_or_default()) as u64,
        ))?;
        let mut buf = vec![0; len];
        self.file.read_exact(&mut buf)?;
        Ok(buf)
    }

    pub(super) fn floats(&mut self, layer: usize, name: &str, shape: &[usize]) -> Result<Vec<f32>> {
        let data = self.matrix(layer, name, Kind::F32, shape, None)?;
        Ok(data
            .as_chunks::<4>()
            .0
            .iter()
            .copied()
            .map(f32::from_le_bytes)
            .collect())
    }

    /// `None` selects the shared expert; routed reads are limited to one ID.
    pub fn expert(&mut self, layer: usize, id: Option<usize>) -> Result<Expert> {
        let mut read = |name: &str, cols, rows| match id {
            Some(_) => self.matrix(
                layer,
                &format!("ffn_{name}_exps"),
                if name == "down" {
                    Kind::Q4K
                } else {
                    Kind::Iq4Xs
                },
                &[cols, rows, 256],
                id,
            ),
            None => self.matrix(
                layer,
                &format!("ffn_{name}_shexp"),
                Kind::Q8,
                &[cols, rows],
                None,
            ),
        };
        Ok(Expert {
            gate: read("gate", 2048, 512)?,
            up: read("up", 2048, 512)?,
            down: read("down", 512, 2048)?,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reject_wrong_shard_before_parsing_offsets() {
        assert!(directory(&[0; 24]).is_err());
        assert!(directory(&vec![0; HEADER]).is_err());
        assert!(Shard::open(concat!(env!("CARGO_MANIFEST_DIR"), "/Cargo.toml")).is_err());
    }

    #[test]
    fn base_stream_excludes_host_and_prediction_rows_and_bounds_each_read() {
        let path = concat!(env!("CARGO_MANIFEST_DIR"), "/src/arch/qwen4/shard.rs");
        let data = std::fs::read(path).unwrap();
        let mut shard = Shard {
            file: File::open(path).unwrap(),
            entries: [
                "blk.4.ffn_up_exps.weight",
                "blk.40.test",
                "output.weight",
                "token_embd.weight",
            ]
            .into_iter()
            .zip([15, 10, 5, 0])
            .map(|(name, start)| {
                (
                    name.to_owned(),
                    Entry {
                        kind: 0,
                        shape: vec![1],
                        start,
                        bytes: 5,
                    },
                )
            })
            .collect(),
        };
        assert_eq!(shard.base_weight_bytes(), 10);
        assert!(shard.visit_base_weights(|_, _, _| Ok(())).is_err());
        let mut seen = Vec::new();
        shard
            .visit_base_weights(|name, len, src| {
                let mut buf = Vec::new();
                src.read_to_end(&mut buf)?;
                assert_eq!(len, buf.len());
                seen.push((name.to_owned(), buf));
                Ok(())
            })
            .unwrap();
        assert_eq!(
            seen,
            [
                ("output.weight".to_owned(), data[5..10].to_vec()),
                ("blk.4.ffn_up_exps.weight".to_owned(), data[15..20].to_vec())
            ]
        );
        shard.entries.get_mut("output.weight").unwrap().start = data.len() as u64 - 1;
        assert!(
            shard
                .visit_base_weights(|_, _, src| {
                    src.read_exact(&mut [0; 5])?;
                    Ok(())
                })
                .is_err()
        );
    }

    #[test]
    fn selected_slice_requires_matching_shape_type_and_complete_payload() {
        // A small local file supplies arbitrary bytes, not a model fixture.
        let path = concat!(env!("CARGO_MANIFEST_DIR"), "/src/arch/qwen4/shard.rs");
        let data = std::fs::read(path).unwrap();
        let mut shard = Shard {
            file: File::open(path).unwrap(),
            entries: BTreeMap::from([(
                "blk.3.test.weight".into(),
                Entry {
                    kind: 23,
                    shape: vec![256, 1, 256],
                    start: 1,
                    bytes: 256 * 136,
                },
            )]),
        };
        let read =
            |s: &mut Shard, kind, shape: &[usize], id| s.matrix(3, "test", kind, shape, Some(id));
        let dims = &[256, 1, 256];
        assert_eq!(
            read(&mut shard, Kind::Iq4Xs, dims, 1).unwrap(),
            data[137..273]
        );
        assert!(read(&mut shard, Kind::Q4K, dims, 0).is_err());
        assert!(read(&mut shard, Kind::Iq4Xs, &[1, 256, 256], 0).is_err());
        assert!(read(&mut shard, Kind::Iq4Xs, dims, 256).is_err());
        shard.entries.get_mut("blk.3.test.weight").unwrap().start = data.len() as u64 - 1;
        assert!(read(&mut shard, Kind::Iq4Xs, dims, 0).is_err());
    }
}
