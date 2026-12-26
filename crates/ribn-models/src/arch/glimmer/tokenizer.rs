//! Literal text and structural chat. `inkling2` uses GPT-4o splitting, not its vocabulary.
use super::{VOCAB, gguf};
use ribn_core::{Result, RibnError, TokenizerBridge};

pub(super) const BOS: u32 = 200_000;
pub(super) const EOS: u32 = 200_001;
pub(super) const EOT: u32 = 200_008;

pub struct Vocabulary(tiktoken_rs::CoreBPE);

impl Vocabulary {
    pub(super) fn from_header(header: &[u8]) -> Result<Self> {
        // Fixed offsets in the digest-checked UD-Q4_K_XL header.
        gguf::byte_bpe(
            &header[1147..],
            &header[3_744_674..],
            VOCAB as u32,
            tiktoken_rs::O200K_BASE_PAT_STR,
        )
        .map(Self)
    }
}

impl TokenizerBridge for Vocabulary {
    fn token_chat(&self) -> Option<&dyn ribn_core::text::TokenChat> {
        Some(self)
    }
    fn encode(&self, text: &str, add_special_tokens: bool) -> Result<Vec<u32>> {
        let mut ids = self.0.encode_ordinary(text);
        if add_special_tokens {
            ids.insert(0, BOS);
        }
        Ok(ids)
    }
    fn token_bytes(&self, id: u32) -> Result<Vec<u8>> {
        if id >= VOCAB as u32 {
            return Err(RibnError::InvalidArgument(
                "invalid Glimmer token ID".into(),
            ));
        }
        if id >= BOS {
            return Ok(Vec::new());
        }
        self.0
            .decode_bytes(&[id])
            .map_err(|err| RibnError::TensorFormat(format!("Glimmer token: {err}")))
    }
    fn vocab_size(&self) -> usize {
        VOCAB
    }
    fn eos_token_ids(&self) -> &[u32] {
        &[EOS, EOT]
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::arch::glimmer::Checkpoint;
    use sha2::{Digest, Sha256};

    #[test]
    #[ignore = "requires RIBN_GLIMMER_GGUF"]
    fn literal_text() {
        let (_, vocab) =
            Checkpoint::open_with_vocabulary(std::env::var_os("RIBN_GLIMMER_GGUF").unwrap())
                .unwrap();
        // llama-tokenize 5595b906, --stdin --ids --no-escape --no-parse-special.
        let cases: &[(&str, &[u32])] = &[
            ("", &[]),
            ("The capital of France is", &[954, 7963, 323, 11698, 373]),
            (
                "I'M we'd you'll I'Ve isn’T 12345.67",
                &[
                    53, 92949, 101_971, 19070, 5384, 32818, 20193, 524, 64, 220, 7235, 2127, 26,
                    3804,
                ],
            ),
            (
                "中文 العربية हिन्दी e\u{301}é 🧑🏽‍💻",
                &[
                    54350, 97049, 154_812, 98999, 325, 7908, 397, 9522, 113, 239, 73601, 134,
                    12817, 68733, 132,
                ],
            ),
            (
                "\0\t  A  \r\n\n B   ",
                &[188, 9064, 352, 256, 201, 368, 410, 277],
            ),
            (
                "fn main() {\n    println!(\"{}\", 1234567890);\n}\n",
                &[
                    14899, 3081, 504, 414, 277, 32086, 191_557, 220, 7235, 19596, 30054, 28, 358,
                    714,
                ],
            ),
        ];
        for &(text, expected) in cases {
            assert_eq!(vocab.encode(text, false).unwrap(), expected, "{text:?}");
            let ids = vocab.encode(text, true).unwrap();
            assert_eq!(ids[0], BOS);
            assert_eq!(&ids[1..], expected);
        }
        let mut hash = Sha256::new();
        for id in 0..BOS {
            let b = vocab.token_bytes(id).unwrap();
            hash.update((b.len() as u64).to_le_bytes());
            hash.update(b);
        }
        assert_eq!(
            hash.finalize().as_slice(),
            &[
                0x4a, 0x59, 0x1d, 0xc8, 0x7c, 0x40, 0x2e, 0x5b, 0x3f, 0xb2, 0xf5, 0xae, 0x8f, 0xc9,
                0x91, 0x7f, 0x3d, 0xe1, 0x25, 0x91, 0x7e, 0xa1, 0xb1, 0xf0, 0xd2, 0xd8, 0x3f, 0x85,
                0x1e, 0x46, 0x86, 0x69
            ]
        );
        for id in BOS..VOCAB as u32 {
            assert_eq!(vocab.token_bytes(id).unwrap(), b"");
            let text = format!("before {} after", vocab.0.decode(&[id]).unwrap());
            let ids = vocab.encode(&text, false).unwrap();
            assert!(ids.iter().all(|&t| t < BOS));
            assert_eq!(vocab.0.decode(&ids).unwrap(), text);
        }
        assert!(vocab.token_bytes(VOCAB as u32).is_err());
        super::super::chat::check_prompts(&vocab);
        assert_eq!(vocab.eos_token_ids(), [EOS, EOT]);
    }
}
