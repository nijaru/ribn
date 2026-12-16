//! Serving identity and output bytes for the pinned pair. Token IDs in;
//! no chat template or text encoding until the Qwen4 processor is qualified.
use super::{
    Digest, File, HEADER, Path, Read, Result, RibnError, SIZE, Seek, Sha256, Shard, directory, take,
};
use ribn_core::{HostTable, TokenizerBridge};

pub struct Checkpoint {
    shard: Shard,
    table: HostTable,
}

impl Checkpoint {
    /// Verify both complete payloads on the same handles used for execution.
    /// As with other resident models, files must remain immutable while loaded.
    pub fn open(first: &Path, second: &Path) -> Result<(Self, Vocabulary)> {
        let mut file = verified(
            first,
            SIZE,
            [
                0x9a, 0xc1, 0xd6, 0xd2, 0x07, 0x65, 0x6a, 0xf4, 0x57, 0x57, 0x1f, 0x7a, 0xcd, 0x06,
                0x89, 0x6f, 0x0a, 0xf1, 0xa7, 0x1c, 0x40, 0xcd, 0x14, 0xea, 0x1c, 0x99, 0xd2, 0xc1,
                0xd2, 0xbd, 0x18, 0x32,
            ],
        )?;
        let mut header = vec![0; HEADER];
        file.read_exact(&mut header)?;
        let shard = Shard {
            file,
            entries: directory(&header)?,
        };
        let table = HostTable::from_iq4_nl_file(
            verified(
                second,
                11_520_258_240,
                [
                    0x41, 0x9b, 0x93, 0x85, 0x6e, 0x79, 0xa6, 0xf2, 0x33, 0x81, 0x60, 0xd9, 0x8d,
                    0x3b, 0x6b, 0x75, 0x04, 0x2c, 0x57, 0x78, 0x6a, 0xf9, 0x2c, 0x30, 0x10, 0x40,
                    0x5b, 0x7b, 0x80, 0x8d, 0xc4, 0xb4,
                ],
            )?,
            "per_layer_token_embd.weight",
            [160_003_584, 128],
            912,
        )?;
        Ok((Self { shard, table }, Vocabulary::from_header(&header)?))
    }

    #[must_use]
    pub fn into_parts(self) -> (Shard, HostTable) {
        (self.shard, self.table)
    }
}

fn verified(path: &Path, size: u64, digest: [u8; 32]) -> Result<File> {
    let mut file = File::open(path)?;
    if file.metadata()?.len() != size {
        return Err(RibnError::TensorFormat("wrong Qwen4 shard size".into()));
    }
    let mut hash = Sha256::new();
    let mut buf = vec![0; 1 << 20];
    loop {
        let n = file.read(&mut buf)?;
        if n == 0 {
            break;
        }
        hash.update(&buf[..n]);
    }
    if hash.finalize().as_slice() != digest {
        return Err(RibnError::TensorFormat("wrong Qwen4 shard SHA-256".into()));
    }
    file.rewind()?;
    Ok(file)
}

/// Decoded GPT byte alphabet, with control and unused rows suppressed.
pub struct Vocabulary {
    bytes: Vec<u8>,
    offsets: Vec<usize>,
}

fn alphabet() -> [Option<u8>; 512] {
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

impl Vocabulary {
    // Offsets are constants of the authenticated directory, never inferred
    // from a different GGUF. 248044 is a PLE delimiter, not generation EOS.
    fn from_header(header: &[u8]) -> Result<Self> {
        let mut tokens = &header[2953 + 16..];
        let mut types = &header[4_856_360 + 16..];
        let mut bytes = Vec::new();
        let mut offsets = vec![0];
        let map = alphabet();
        for _ in 0..248_320 {
            let len = u64::from_le_bytes(take(&mut tokens)) as usize;
            let piece = tokens.split_off(..len).unwrap();
            if i32::from_le_bytes(take(&mut types)) == 1 {
                for c in std::str::from_utf8(piece).unwrap().chars() {
                    bytes.push(map.get(c as usize).copied().flatten().ok_or_else(|| {
                        RibnError::TensorFormat("invalid Qwen4 byte alphabet".into())
                    })?);
                }
            }
            offsets.push(bytes.len());
        }
        Ok(Self { bytes, offsets })
    }
}

impl TokenizerBridge for Vocabulary {
    fn encode(&self, _: &str, _: bool) -> Result<Vec<u32>> {
        Err(RibnError::InvalidArgument(
            "Qwen4 requires prompt token IDs".into(),
        ))
    }
    fn token_bytes(&self, id: u32) -> Result<Vec<u8>> {
        let i = id as usize;
        if i >= self.vocab_size() {
            return Err(RibnError::InvalidArgument("invalid Qwen4 token ID".into()));
        }
        Ok(self.bytes[self.offsets[i]..self.offsets[i + 1]].to_vec())
    }
    fn eos_token_ids(&self) -> &[u32] {
        &[248_046]
    }
    fn vocab_size(&self) -> usize {
        self.offsets.len() - 1
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn byte_alphabet_is_bijective() {
        let map = alphabet();
        let mut values: Vec<_> = map.into_iter().flatten().collect();
        values.sort_unstable();
        assert_eq!(values, (0..=255).collect::<Vec<u8>>());
        assert_eq!(map['Ġ' as usize], Some(b' '));
        assert_eq!(map['Ċ' as usize], Some(b'\n'));
    }
}
