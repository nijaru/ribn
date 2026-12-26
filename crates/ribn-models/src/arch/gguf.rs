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
