//! Fixed GGUF v3 directories in physical file order. Only decode lengths
//! after matching a known header, never from unchecked file metadata.
use ribn_core::{Result, RibnError};
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;

pub(super) fn take<const N: usize>(src: &mut &[u8]) -> [u8; N] {
    *src.split_off(..N).unwrap().first_chunk().unwrap()
}

// Q4_K and Q5_K share twelve packed bytes for eight pairs of six-bit fields.
pub(super) fn scale_min(b: &[u8], g: usize) -> (u8, u8) {
    if g < 4 {
        (b[4 + g] & 63, b[8 + g] & 63)
    } else {
        (
            (b[8 + g] & 15) | ((b[g] >> 6) << 4),
            (b[8 + g] >> 4) | ((b[4 + g] >> 6) << 4),
        )
    }
}

pub(super) fn alphabet() -> [Option<u8>; 512] {
    let mut map = [None; 512];
    let mut next = 256;
    for byte in u8::MIN..=u8::MAX {
        let code = match byte {
            33..=126 | 161..=172 | 174..=255 => usize::from(byte),
            _ => {
                next += 1;
                next - 1
            }
        };
        map[code] = Some(byte);
    }
    map
}

/// Only for authenticated headers where ordinary token IDs are byte-pair ranks.
/// Offsets start at the first length-prefixed string and the first i32 type.
pub(super) fn byte_bpe(
    mut tokens: &[u8],
    mut types: &[u8],
    vocab: u32,
    pattern: &str,
) -> Result<tiktoken_rs::CoreBPE> {
    let map = alphabet();
    let mut ranks = Vec::with_capacity(vocab as usize);
    let mut controls = Vec::new();
    for id in 0..vocab {
        let len = u64::from_le_bytes(take(&mut tokens)) as usize;
        let piece = std::str::from_utf8(tokens.split_off(..len).unwrap()).unwrap();
        match i32::from_le_bytes(take(&mut types)) {
            1 => {
                let bytes = piece
                    .chars()
                    .map(|c| {
                        map.get(c as usize).copied().flatten().ok_or_else(|| {
                            RibnError::TensorFormat("invalid GGUF byte alphabet".into())
                        })
                    })
                    .collect::<Result<Vec<_>>>()?;
                // In the pinned GGUF ordinary token IDs are the original
                // tiktoken ranks, not positions in the converted merge list.
                ranks.push((bytes, id));
            }
            3 => controls.push((piece.to_owned(), id)),
            5 => {} // GGUF padding names are not processor tokens.
            _ => return Err(RibnError::TensorFormat("invalid GGUF token type".into())),
        }
    }
    tiktoken_rs::CoreBPE::new(
        ranks.into_iter().collect(),
        controls.into_iter().collect(),
        pattern,
    )
    .map_err(|err| RibnError::TensorFormat(format!("GGUF tokenizer: {err}")))
}

pub(super) struct Entry {
    pub(super) kind: u32,
    pub(super) shape: Vec<usize>,
    pub(super) start: u64,
    pub(super) bytes: usize,
}

pub(super) fn directory(
    header: &[u8],
    digest: [u8; 32],
    offset: usize,
    size: u64,
) -> Result<BTreeMap<String, Entry>> {
    if Sha256::digest(header).as_slice() != digest {
        return Err(RibnError::TensorFormat("unexpected GGUF directory".into()));
    }
    let mut src = &header[offset..];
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
        let start = header.len() as u64 + u64::from_le_bytes(take(&mut src));
        records.push((name, kind, shape, start));
    }
    let mut end = size;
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
