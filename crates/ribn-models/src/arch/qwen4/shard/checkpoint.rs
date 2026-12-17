//! Serving identity and literal text processing for the pinned pair.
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

const ORDINARY: u32 = 248_044;
const VOCAB: u32 = 248_320;

// Qwen4Tokenizer.pat_str: marks stay with letters, numbers split one at a time.
const PATTERN: &str = concat!(
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}",
    r"| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+",
);

/// Raw prompts are literal text. Structural markers require explicit token IDs.
pub struct Vocabulary(tiktoken_rs::CoreBPE);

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
        let map = alphabet();
        let mut ranks = Vec::with_capacity(ORDINARY as usize);
        let mut controls = Vec::new();
        for id in 0..VOCAB {
            let len = u64::from_le_bytes(take(&mut tokens)) as usize;
            let piece = std::str::from_utf8(tokens.split_off(..len).unwrap()).unwrap();
            match i32::from_le_bytes(take(&mut types)) {
                1 => {
                    let bytes = piece
                        .chars()
                        .map(|c| {
                            map.get(c as usize).copied().flatten().ok_or_else(|| {
                                RibnError::TensorFormat("invalid Qwen4 byte alphabet".into())
                            })
                        })
                        .collect::<Result<Vec<_>>>()?;
                    // In the pinned GGUF ordinary token IDs are the original
                    // tiktoken ranks, not positions in the converted merge list.
                    ranks.push((bytes, id));
                }
                3 => controls.push((piece.to_owned(), id)),
                5 => {} // GGUF padding names are not processor tokens.
                _ => return Err(RibnError::TensorFormat("invalid Qwen4 token type".into())),
            }
        }
        tiktoken_rs::CoreBPE::new(
            ranks.into_iter().collect(),
            controls.into_iter().collect(),
            PATTERN,
        )
        .map(Self)
        .map_err(|err| RibnError::TensorFormat(format!("Qwen4 tokenizer: {err}")))
    }
}

impl TokenizerBridge for Vocabulary {
    fn token_chat(&self) -> Option<&dyn ribn_core::text::TokenChat> {
        Some(self)
    }

    fn encode(&self, text: &str, _add_special_tokens: bool) -> Result<Vec<u32>> {
        // No automatic BOS/EOS. Like tokenize_segment(allow_special=False),
        // tokenize across marker spellings without isolating them first.
        self.0
            .encode(text, &std::collections::HashSet::new())
            .map(|(ids, _)| ids)
            .map_err(|err| RibnError::InvalidArgument(format!("Qwen4 text: {err}")))
    }
    fn token_bytes(&self, id: u32) -> Result<Vec<u8>> {
        if id >= VOCAB {
            return Err(RibnError::InvalidArgument("invalid Qwen4 token ID".into()));
        }
        if id >= ORDINARY {
            return Ok(Vec::new());
        }
        self.0
            .decode_bytes(&[id])
            .map_err(|err| RibnError::TensorFormat(format!("Qwen4 token: {err}")))
    }
    fn eos_token_ids(&self) -> &[u32] {
        &[248_046]
    }
    fn vocab_size(&self) -> usize {
        VOCAB as usize
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    #[ignore = "requires the pinned first GGUF shard or its complete header"]
    fn processor_ids() {
        let mut header = vec![0; HEADER];
        File::open(std::env::var_os("RIBN_QWEN4_SHARD").unwrap())
            .unwrap()
            .read_exact(&mut header)
            .unwrap();
        directory(&header).unwrap();
        let vocab = Vocabulary::from_header(&header).unwrap();
        super::super::super::chat::check_prompts(&vocab);

        // Independent digest over tiktoken.model, ordered by rank, with
        // little-endian u64 byte lengths to preserve token boundaries.
        let mut hash = Sha256::new();
        for id in 0..ORDINARY {
            let bytes = vocab.token_bytes(id).unwrap();
            hash.update((bytes.len() as u64).to_le_bytes());
            hash.update(bytes);
        }
        assert_eq!(
            hash.finalize().as_slice(),
            &[
                0xb4, 0x4a, 0x3f, 0x4d, 0x55, 0x48, 0x52, 0x9c, 0x3f, 0xb0, 0x53, 0xe8, 0x4b, 0xda,
                0xa7, 0x7b, 0x9c, 0xd2, 0x67, 0x52, 0x1c, 0xe1, 0x59, 0xbf, 0x0f, 0x8b, 0x73, 0x0b,
                0x92, 0x8a, 0x4f, 0x82
            ]
        );
        // Every named and reserved processor marker embedded in literal
        // text, in ID order. Reference hashes concatenated little-endian IDs.
        let mut literals = Sha256::new();
        for id in ORDINARY..VOCAB {
            assert_eq!(vocab.token_bytes(id).unwrap(), b"");
            let marker = if id < 248_077 {
                vocab.0.decode(&[id]).unwrap()
            } else {
                format!("<|reserved_token_{id}|>")
            };
            for token in vocab
                .encode(&format!("before {marker} after"), true)
                .unwrap()
            {
                assert!(token < ORDINARY);
                literals.update(token.to_le_bytes());
            }
        }
        assert_eq!(
            literals.finalize().as_slice(),
            &[
                0xd5, 0x78, 0xa8, 0x71, 0x00, 0x30, 0x72, 0x50, 0xf2, 0x17, 0x1d, 0x60, 0x02, 0x67,
                0xd0, 0xff, 0x26, 0xa4, 0x2d, 0xc7, 0x37, 0xfd, 0x60, 0x26, 0xc8, 0x8b, 0xed, 0xe4,
                0x38, 0x9a, 0xa0, 0x74
            ]
        );
        assert!(vocab.token_bytes(VOCAB).is_err());
        assert_eq!(vocab.eos_token_ids(), [248_046]);

        // Qwen4 tokenize_segment, not the compatibility Jinja tokenizer.
        let cases: &[(&str, &[u32])] = &[
            ("", &[]),
            ("The capital of France is", &[760, 6511, 314, 9338, 369]),
            (
                "I'M we'd you'll I'Ve isn’T 12345.67",
                &[
                    40, 26708, 567, 4035, 488, 3172, 353, 6, 41197, 4290, 82548, 220, 16, 17, 18,
                    19, 20, 13, 21, 22,
                ],
            ),
            (
                "中文 العربية हिन्दी e\u{301}é 🧑🏽‍💻",
                &[
                    99986, 171_405, 190_488, 150_127, 177_453, 378, 52033, 933, 10838, 100, 239,
                    9008, 237, 121, 373, 235, 88995, 119,
                ],
            ),
            (
                "\0\t  A  \r\n\n B   ",
                &[188, 3551, 357, 256, 78035, 417, 262],
            ),
            (
                "Write a Python function to merge two sorted linked lists. <think>",
                &[
                    7734, 264, 12654, 709, 310, 10562, 1330, 10300, 10278, 11140, 13, 361, 26003,
                    29,
                ],
            ),
            (
                "<|im_end|><|endoftext|><think><|reserved_token_248319|>",
                &[
                    27, 91, 316, 6018, 91, 1721, 91, 8426, 703, 419, 91, 1721, 26003, 1721, 91,
                    49382, 6256, 62, 17, 19, 23, 18, 16, 24, 91, 29,
                ],
            ),
            (
                "a\u{300}\u{301} ١२Ⅷ\u{a0}\u{10ffff}",
                &[
                    64, 93213, 52033, 220, 149, 94, 12256, 101, 68086, 100, 3966, 176, 237, 123,
                    123,
                ],
            ),
        ];
        for &(text, expected) in cases {
            for add in [false, true] {
                assert_eq!(vocab.encode(text, add).unwrap(), expected, "{text:?}");
            }
        }
    }

    #[test]
    fn literal_marker_does_not_split_the_preceding_space() {
        // A small rank table exercises the bridge without checkpoint files.
        let ranks = [
            (b" ".to_vec(), 220),
            (b"<".to_vec(), 27),
            (b" <".to_vec(), 361),
            (b"think".to_vec(), 26003),
            (b">".to_vec(), 29),
        ];
        let controls = [("<think>".to_owned(), 248_068)];
        let vocab = Vocabulary(
            tiktoken_rs::CoreBPE::new(
                ranks.into_iter().collect(),
                controls.into_iter().collect(),
                PATTERN,
            )
            .unwrap(),
        );
        assert_eq!(vocab.encode(" <think>", true).unwrap(), [361, 26003, 29]);
    }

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
