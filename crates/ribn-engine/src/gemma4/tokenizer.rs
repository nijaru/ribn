//! Hugging Face `tokenizers`-backed [`TokenizerBridge`] for `ribn serve`.
//!
//! Loads a checkpoint `tokenizer.json`; EOS/BOS ids come from a sibling
//! `generation_config.json` when present, else from the `<eos>`/`<bos>`
//! vocabulary entries. Chat rendering follows the Gemma turn format
//! (`<|turn>role\n…<turn|>`), with any `system` content folded into the first
//! user turn, matching the Gemma 4 chat template.

use std::collections::HashSet;
use std::fmt::Write as _;
use std::path::Path;

use ribn_core::{Result, RibnError, TokenizerBridge};
use tokenizers::Tokenizer as HfTokenizer;

/// `SentencePiece` whitespace marker replaced by a space on decode.
const SP_SPACE: char = '\u{2581}';

/// Tokenizer bridge over a Hugging Face `tokenizer.json`.
pub struct HfTokenizerBridge {
    inner: HfTokenizer,
    eos_token_ids: Vec<u32>,
    bos_token_id: Option<u32>,
    /// Added tokens flagged `special`, plus every EOS id: these decode to no
    /// text bytes so control tokens never leak into completions.
    silent_ids: HashSet<u32>,
    vocab_len: usize,
}

impl HfTokenizerBridge {
    /// Load the bridge from a `tokenizer.json` path.
    ///
    /// # Errors
    /// Fails when the tokenizer file cannot be read or parsed.
    pub fn load(tokenizer_path: &Path) -> Result<Self> {
        let inner = HfTokenizer::from_file(tokenizer_path).map_err(|err| {
            RibnError::Execution(format!(
                "failed to load tokenizer {}: {err}",
                tokenizer_path.display()
            ))
        })?;
        let (mut eos_token_ids, mut bos_token_id) = generation_config_ids(tokenizer_path);
        if eos_token_ids.is_empty()
            && let Some(id) = inner.token_to_id("<eos>")
        {
            eos_token_ids.push(id);
        }
        if bos_token_id.is_none() {
            bos_token_id = inner.token_to_id("<bos>");
        }
        let mut silent_ids: HashSet<u32> = inner
            .get_added_tokens_decoder()
            .iter()
            .filter(|(_, token)| token.special)
            .map(|(id, _)| *id)
            .collect();
        silent_ids.extend(eos_token_ids.iter().copied());
        let vocab_len = inner.get_vocab_size(true);
        Ok(Self {
            inner,
            eos_token_ids,
            bos_token_id,
            silent_ids,
            vocab_len,
        })
    }
}

impl TokenizerBridge for HfTokenizerBridge {
    fn encode(&self, text: &str, add_special_tokens: bool) -> Result<Vec<u32>> {
        let mut ids = self
            .inner
            .encode(text, add_special_tokens)
            .map_err(|err| RibnError::Execution(format!("tokenization failed: {err}")))?
            .get_ids()
            .to_vec();
        // Snapshots whose post-processor adds nothing (Gemma 4 ships one)
        // still expect the BOS prefix the model was trained with.
        if add_special_tokens
            && let Some(bos) = self.bos_token_id
            && ids.first() != Some(&bos)
        {
            ids.insert(0, bos);
        }
        Ok(ids)
    }

    fn token_bytes(&self, token_id: u32) -> Result<Vec<u8>> {
        if self.silent_ids.contains(&token_id) {
            return Ok(Vec::new());
        }
        let piece = self
            .inner
            .id_to_token(token_id)
            .ok_or_else(|| RibnError::NotFound(format!("unknown token id {token_id}")))?;
        if let Some(byte) = byte_fallback_value(&piece) {
            return Ok(vec![byte]);
        }
        Ok(piece.replace(SP_SPACE, " ").into_bytes())
    }

    fn eos_token_ids(&self) -> &[u32] {
        &self.eos_token_ids
    }

    fn vocab_size(&self) -> usize {
        self.vocab_len
    }

    fn render_chat(&self, messages: &[(String, String)]) -> String {
        let mut out = String::new();
        let mut system: Option<String> = None;
        for (role, content) in messages {
            match role.as_str() {
                "system" => {
                    system = Some(match system.take() {
                        Some(prev) => format!("{prev}\n{content}"),
                        None => content.clone(),
                    });
                }
                "assistant" => {
                    let _ = write!(out, "<|turn>model\n{content}<turn|>\n");
                }
                _ => {
                    let content = match system.take() {
                        Some(sys) => format!("{sys}\n\n{content}"),
                        None => content.clone(),
                    };
                    let _ = write!(out, "<|turn>user\n{content}<turn|>\n");
                }
            }
        }
        if let Some(sys) = system.take() {
            let _ = write!(out, "<|turn>user\n{sys}<turn|>\n");
        }
        out.push_str("<|turn>model\n");
        out
    }
}

/// Parse a byte-fallback piece of the form `<0xXX>` into its byte value.
fn byte_fallback_value(piece: &str) -> Option<u8> {
    let hex = piece.strip_prefix("<0x")?.strip_suffix('>')?;
    u8::from_str_radix(hex, 16).ok()
}

/// Read `eos_token_id`/`bos_token_id` from a sibling `generation_config.json`.
fn generation_config_ids(tokenizer_path: &Path) -> (Vec<u32>, Option<u32>) {
    let Some(dir) = tokenizer_path.parent() else {
        return (Vec::new(), None);
    };
    let Ok(text) = std::fs::read_to_string(dir.join("generation_config.json")) else {
        return (Vec::new(), None);
    };
    let Ok(value) = serde_json::from_str::<serde_json::Value>(&text) else {
        return (Vec::new(), None);
    };
    let eos_token_ids = match value.get("eos_token_id") {
        Some(serde_json::Value::Number(number)) => number
            .as_u64()
            .and_then(|v| u32::try_from(v).ok())
            .into_iter()
            .collect(),
        Some(serde_json::Value::Array(items)) => items
            .iter()
            .filter_map(serde_json::Value::as_u64)
            .filter_map(|v| u32::try_from(v).ok())
            .collect(),
        _ => Vec::new(),
    };
    let bos_token_id = value
        .get("bos_token_id")
        .and_then(serde_json::Value::as_u64)
        .and_then(|v| u32::try_from(v).ok());
    (eos_token_ids, bos_token_id)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[ignore = "requires local Gemma 4 E4B snapshot (RIBN_GEMMA4_E4B)"]
    fn dump_chat_prompt_ids() {
        let dir = std::env::var("RIBN_GEMMA4_E4B").expect("RIBN_GEMMA4_E4B");
        let bridge =
            HfTokenizerBridge::load(&Path::new(&dir).join("tokenizer.json")).expect("bridge");
        let prompt = bridge.render_chat(&[(
            "user".to_owned(),
            "What is the capital of France? Answer in one short sentence.".to_owned(),
        )]);
        eprintln!("prompt={prompt:?}");
        let ids = bridge.encode(&prompt, true).expect("encode");
        eprintln!("ids={ids:?}");
        let pieces: Vec<String> = ids
            .iter()
            .map(|&id| bridge.inner.id_to_token(id).unwrap_or_default())
            .collect();
        eprintln!("pieces={pieces:?}");
    }
}
