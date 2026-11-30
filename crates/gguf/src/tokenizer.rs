//! Byte-BPE tokenization and embedded text chat templates.
use crate::{
    GgufError, MetadataValue, optional_u32, optional_u32_array, required_i32_array,
    required_string, required_string_array, required_u32,
};
use regex::Regex;
use std::collections::BTreeMap;
use std::sync::{Arc, OnceLock};

/// A text role/content pair passed to the artifact's embedded chat template.
#[derive(Clone, Debug, Eq, PartialEq, serde::Serialize)]
pub struct ChatMessage {
    role: String,
    content: String,
}

impl ChatMessage {
    #[must_use]
    pub fn new(role: impl Into<String>, content: impl Into<String>) -> Self {
        Self {
            role: role.into(),
            content: content.into(),
        }
    }

    #[must_use]
    pub fn role(&self) -> &str {
        &self.role
    }

    #[must_use]
    pub fn content(&self) -> &str {
        &self.content
    }
}

/// Options controlling the generation suffix emitted by Qwen's chat template.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub struct ChatTemplateOptions {
    add_generation_prompt: bool,
    enable_thinking: bool,
}

impl ChatTemplateOptions {
    #[must_use]
    pub const fn new(add_generation_prompt: bool, enable_thinking: bool) -> Self {
        Self {
            add_generation_prompt,
            enable_thinking,
        }
    }

    #[must_use]
    pub const fn add_generation_prompt(self) -> bool {
        self.add_generation_prompt
    }

    #[must_use]
    pub const fn enable_thinking(self) -> bool {
        self.enable_thinking
    }
}

impl Default for ChatTemplateOptions {
    fn default() -> Self {
        Self::new(true, true)
    }
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct GgufTokenizer {
    model: String,
    pretokenizer: String,
    chat_template: Option<Arc<PreparedChatTemplate>>,
    tokens: Vec<String>,
    merges: Vec<String>,
    token_types: Vec<i32>,
    /// Vocabulary spellings that encode as their own ID, longest first so that
    /// scanning at a position is greedy.
    special_markers: Vec<(String, u32)>,
    bos_token_id: Option<u32>,
    eos_token_id: u32,
    /// Additional ends of generation normalized from tokenizer metadata.
    additional_eos_token_ids: Vec<u32>,
    padding_token_id: Option<u32>,
    token_ids: BTreeMap<String, u32>,
    merge_ranks: BTreeMap<(String, String), u32>,
}

#[derive(Debug)]
struct PreparedChatTemplate {
    // MiniJinja owns the compiled input (which may be normalized), but its
    // source accessor borrows a temporary template handle, not the environment.
    source: String,
    environment: Result<minijinja::Environment<'static>, GgufError>,
}

impl PartialEq for PreparedChatTemplate {
    fn eq(&self, other: &Self) -> bool {
        self.source == other.source
    }
}

impl Eq for PreparedChatTemplate {}

impl PreparedChatTemplate {
    fn new(source: &str) -> Self {
        Self {
            source: source.to_owned(),
            // Keep syntax errors for chat requests: raw encoding does not need a template.
            environment: Self::compile(source),
        }
    }

    fn compile(source: &str) -> Result<minijinja::Environment<'static>, GgufError> {
        let mut environment = minijinja::Environment::new();
        // The environment stores the limit; MiniJinja creates fresh fuel and VM state per render.
        environment.set_fuel(Some(1_000_000));
        environment
            .set_unknown_method_callback(minijinja_contrib::pycompat::unknown_method_callback);
        environment.add_function(
            "raise_exception",
            |message: String| -> Result<String, minijinja::Error> {
                Err(minijinja::Error::new(
                    minijinja::ErrorKind::InvalidOperation,
                    message,
                ))
            },
        );
        environment
            .add_template_owned("chat", strip_hf_generation_tags(source).into_owned())
            .map_err(|error| template_error(&error))?;
        Ok(environment)
    }
}

const QWEN35_PRETOKENIZER: &str = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s+";

/// GPT-4o / Inkling 2 pretokenizer. Rust's `regex` engine has no lookahead, so
/// the final `\s+(?!\S)|\s+` branches are captured in group 1 and trimmed by
/// one trailing whitespace character whenever followed by a non-whitespace char.
const GPT4O_PRETOKENIZER: &str = concat!(
    r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?",
    r"|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?",
    r"|\p{N}{1,3}",
    r"| ?[^\s\p{L}\p{N}]+[\r\n/]*",
    r"|\s*[\r\n]+",
    r"|(\s+)",
);

fn qwen35_regex() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(QWEN35_PRETOKENIZER).expect("valid Qwen3.5 pretokenizer regex"))
}

fn gpt4o_regex() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(GPT4O_PRETOKENIZER).expect("valid GPT-4o pretokenizer regex"))
}

/// `HuggingFace` training-mask tags (`{% generation %}` / `{% endgeneration %}`) are
/// transparent no-ops during inference rendering. Replace them with empty expression
/// tags carrying identical `-` whitespace-trim markers so `MiniJinja` preserves exact
/// whitespace behavior without changing any other template construct.
fn strip_hf_generation_tags(template: &str) -> std::borrow::Cow<'_, str> {
    static RE: OnceLock<Regex> = OnceLock::new();
    if !template.contains("generation") {
        return std::borrow::Cow::Borrowed(template);
    }
    let re = RE.get_or_init(|| {
        Regex::new(r"\{%(-?)\s*(?:end)?generation\s*(-?)%\}").expect("valid generation tag regex")
    });
    re.replace_all(template, |caps: &regex::Captures<'_>| {
        format!("{{{{{} \"\" {}}}}}", &caps[1], &caps[2])
    })
}

fn pretokenize_gpt4o(text: &str) -> Result<Vec<&str>, GgufError> {
    let re = gpt4o_regex();
    let mut parts = Vec::new();
    let mut pos = 0;
    while pos < text.len() {
        let Some(captures) = re.captures_at(text, pos) else {
            return Err(GgufError::TokenizerEncoding {
                detail: "pretokenizer did not cover the complete input".to_owned(),
            });
        };
        let whole = captures
            .get(0)
            .expect("capture group 0 is always present on a match");
        if whole.start() != pos || whole.is_empty() {
            return Err(GgufError::TokenizerEncoding {
                detail: "pretokenizer did not cover the complete input".to_owned(),
            });
        }
        let mut end = whole.end();
        if captures.get(1).is_some()
            && text[end..]
                .chars()
                .next()
                .is_some_and(|ch| !ch.is_whitespace())
            && let Some((last_offset, _)) = whole.as_str().char_indices().next_back()
            && last_offset > 0
        {
            end = whole.start() + last_offset;
        }
        parts.push(&text[pos..end]);
        pos = end;
    }
    Ok(parts)
}

/// GGUF token type for tokens that carry structure rather than content.
const TOKEN_TYPE_CONTROL: i32 = 3;
/// GGUF token type for markup the vocabulary treats as one token, such as a
/// tool-call or thinking tag.
const TOKEN_TYPE_USER_DEFINED: i32 = 4;

fn byte_is_direct(byte: u8) -> bool {
    (33..=126).contains(&byte) || (161..=172).contains(&byte) || (174..=255).contains(&byte)
}

/// Vocabulary spelling for a raw byte in a byte-level BPE vocabulary.
///
/// Byte-level vocabularies store bytes that are not directly printable as a
/// shifted code point. Use this pair to build or inspect such a vocabulary.
#[must_use]
pub fn byte_token_symbol(byte: u8) -> char {
    if byte_is_direct(byte) {
        char::from(byte)
    } else {
        let rank = (0..byte)
            .filter(|candidate| !byte_is_direct(*candidate))
            .count();
        char::from_u32(256 + u32::try_from(rank).unwrap_or(0)).unwrap_or('\u{fffd}')
    }
}

/// Raw byte represented by one byte-level vocabulary symbol, if any.
#[must_use]
pub fn token_symbol_byte(character: char) -> Option<u8> {
    let codepoint = u32::from(character);
    if let Ok(byte) = u8::try_from(codepoint)
        && byte_is_direct(byte)
    {
        return Some(byte);
    }
    let rank = codepoint.checked_sub(256)?;
    let mut current_rank = 0;
    for byte in 0..=u8::MAX {
        if !byte_is_direct(byte) {
            if current_rank == rank {
                return Some(byte);
            }
            current_rank += 1;
        }
    }
    None
}

fn build_token_ids(tokens: &[String]) -> Result<BTreeMap<String, u32>, GgufError> {
    let mut token_ids = BTreeMap::new();
    for (index, token) in tokens.iter().enumerate() {
        let index = u32::try_from(index).map_err(|_| {
            GgufError::InvalidTokenizer("vocabulary is too large for a u32 token ID")
        })?;
        if token_ids.insert(token.clone(), index).is_some() {
            return Err(GgufError::InvalidTokenizer(
                "vocabulary contains duplicate tokens",
            ));
        }
    }
    Ok(token_ids)
}

fn build_merge_ranks(merges: &[String]) -> Result<BTreeMap<(String, String), u32>, GgufError> {
    let mut ranks = BTreeMap::new();
    for (rank, merge) in merges.iter().enumerate() {
        let (left, right) = merge
            .split_once(' ')
            .ok_or_else(|| GgufError::TokenizerEncoding {
                detail: format!("merge {merge:?} does not contain two symbols"),
            })?;
        if left.is_empty() || right.is_empty() || right.contains(' ') {
            return Err(GgufError::TokenizerEncoding {
                detail: format!("merge {merge:?} does not contain exactly two symbols"),
            });
        }
        let rank = u32::try_from(rank)
            .map_err(|_| GgufError::InvalidTokenizer("merge table is too large for a u32 rank"))?;
        if ranks
            .insert((left.to_owned(), right.to_owned()), rank)
            .is_some()
        {
            return Err(GgufError::InvalidTokenizer(
                "merge table contains duplicates",
            ));
        }
    }
    Ok(ranks)
}

fn build_special_markers(
    tokens: &[String],
    token_types: &[i32],
) -> Result<Vec<(String, u32)>, GgufError> {
    let mut markers = Vec::new();
    for (index, (token, token_type)) in tokens.iter().zip(token_types).enumerate() {
        if *token_type != TOKEN_TYPE_CONTROL && *token_type != TOKEN_TYPE_USER_DEFINED {
            continue;
        }
        let token_id = u32::try_from(index).map_err(|_| {
            GgufError::InvalidTokenizer("vocabulary is too large for a u32 token ID")
        })?;
        markers.push((token.clone(), token_id));
    }
    // Greedy scanning takes the longest spelling at a position, so sort by
    // descending length and keep vocabulary order within a length.
    markers.sort_by_key(|(marker, _)| std::cmp::Reverse(marker.len()));
    Ok(markers)
}

/// Additional declared EOS IDs, excluding the primary ID and duplicates.
fn additional_eos_token_ids(primary: u32, declared: Vec<u32>) -> Vec<u32> {
    let mut additional: Vec<u32> = Vec::with_capacity(declared.len());
    for token_id in declared {
        if token_id != primary && !additional.contains(&token_id) {
            additional.push(token_id);
        }
    }
    additional
}

impl GgufTokenizer {
    #[must_use]
    pub fn model(&self) -> &str {
        &self.model
    }

    #[must_use]
    pub fn pretokenizer(&self) -> &str {
        &self.pretokenizer
    }

    #[must_use]
    pub fn chat_template(&self) -> Option<&str> {
        self.chat_template
            .as_deref()
            .map(|chat| chat.source.as_str())
    }

    #[must_use]
    pub fn tokens(&self) -> &[String] {
        &self.tokens
    }

    #[must_use]
    pub fn merges(&self) -> &[String] {
        &self.merges
    }

    #[must_use]
    pub fn token_types(&self) -> &[i32] {
        &self.token_types
    }

    #[must_use]
    pub const fn bos_token_id(&self) -> Option<u32> {
        self.bos_token_id
    }

    #[must_use]
    pub const fn eos_token_id(&self) -> u32 {
        self.eos_token_id
    }

    /// End-of-generation IDs for every request, with the primary EOS first.
    /// Includes declared alternatives and the Qwen split document/turn convention.
    #[must_use]
    pub fn stop_token_ids(&self) -> Vec<u32> {
        let mut stops = Vec::with_capacity(1 + self.additional_eos_token_ids.len());
        stops.push(self.eos_token_id);
        stops.extend_from_slice(&self.additional_eos_token_ids);
        stops
    }

    /// Stop IDs for a chat request whose prompt is `prompt_tokens`.
    ///
    /// The base stop IDs always stop. So does every control token the prompt
    /// itself contains: those are the delimiters the chat template rendered for
    /// this conversation, so a model that emits one is ending or restarting a
    /// turn rather than writing text. Grounding and vision markers are control
    /// tokens too, so they stop exactly when the conversation used them, and a
    /// raw prompt without template structure adds nothing.
    #[must_use]
    pub fn chat_stop_token_ids(&self, prompt_tokens: &[u32]) -> Vec<u32> {
        let mut stops = self.stop_token_ids();
        for token_id in prompt_tokens {
            let is_control = usize::try_from(*token_id)
                .ok()
                .and_then(|index| self.token_types.get(index))
                .is_some_and(|token_type| *token_type == TOKEN_TYPE_CONTROL);
            if is_control && !stops.contains(token_id) {
                stops.push(*token_id);
            }
        }
        stops
    }

    #[must_use]
    pub const fn padding_token_id(&self) -> Option<u32> {
        self.padding_token_id
    }

    /// Encode ordinary text with an embedded GPT-2/BPE vocabulary (`qwen35`,
    /// `inkling2`, or `gpt-4o` pretokenizers). Special-token parsing is
    /// intentionally not implicit; callers must handle chat-template or
    /// special-token policy before invoking this method.
    ///
    /// # Errors
    ///
    /// Returns [`GgufError::InvalidTokenizer`] for an unsupported pretokenizer,
    /// or [`GgufError::TokenizerEncoding`] when the pretokenizer leaves a gap,
    /// a merge is malformed, or a final BPE symbol is absent from the
    /// vocabulary.
    pub fn encode(&self, text: &str) -> Result<Vec<u32>, GgufError> {
        if self.model != "gpt2" {
            return Err(GgufError::InvalidTokenizer(
                "only embedded GPT-2/BPE tokenizers are supported",
            ));
        }
        let parts: Vec<&str> = match self.pretokenizer.as_str() {
            "qwen35" => {
                let mut collected = Vec::new();
                let mut end = 0;
                for part in qwen35_regex().find_iter(text) {
                    if part.start() != end {
                        return Err(GgufError::TokenizerEncoding {
                            detail: "pretokenizer did not cover the complete input".to_owned(),
                        });
                    }
                    end = part.end();
                    collected.push(part.as_str());
                }
                if end != text.len() {
                    return Err(GgufError::TokenizerEncoding {
                        detail: "pretokenizer did not cover the complete input".to_owned(),
                    });
                }
                collected
            }
            "inkling2" | "gpt-4o" => pretokenize_gpt4o(text)?,
            _ => {
                return Err(GgufError::InvalidTokenizer(
                    "unsupported GPT-2 pretokenizer",
                ));
            }
        };
        let mut encoded = Vec::new();
        for part in parts {
            let mapped: Vec<String> = part
                .as_bytes()
                .iter()
                .map(|byte| byte_token_symbol(*byte).to_string())
                .collect();
            let symbols = self.bpe(mapped);
            for symbol in symbols {
                let token_id = self.token_ids.get(&symbol).copied().ok_or_else(|| {
                    GgufError::TokenizerEncoding {
                        detail: format!("BPE symbol {symbol:?} is absent from the vocabulary"),
                    }
                })?;
                encoded.push(token_id);
            }
        }
        Ok(encoded)
    }

    /// Decode GPT-2/BPE token IDs back to UTF-8 text.
    ///
    /// Control tokens contribute no bytes: they are structure, not text. Other
    /// special markers are returned literally, which lets callers keep
    /// stop-marker handling explicit while still supporting chat prompt and
    /// generated-text round trips.
    ///
    /// # Errors
    ///
    /// Returns [`GgufError::TokenizerEncoding`] when a token ID is outside the
    /// vocabulary, a token contains an unsupported symbol, or the decoded byte
    /// sequence is not UTF-8.
    pub fn decode(&self, token_ids: &[u32]) -> Result<String, GgufError> {
        String::from_utf8(self.decode_bytes(token_ids)?).map_err(|error| {
            GgufError::TokenizerEncoding {
                detail: format!("decoded tokens are not UTF-8: {error}"),
            }
        })
    }

    /// Decode token IDs to bytes, preserving incomplete UTF-8 at token boundaries.
    /// Text frontends choose their own finalization policy for truncated output.
    ///
    /// # Errors
    /// Returns an error for invalid token IDs or unsupported vocabulary symbols.
    pub fn decode_bytes(&self, token_ids: &[u32]) -> Result<Vec<u8>, GgufError> {
        let mut bytes = Vec::new();
        for &token_id in token_ids {
            self.append_token_bytes(token_id, &mut bytes, usize::MAX)?;
        }
        Ok(bytes)
    }

    /// Decode one token into `out`, replacing its contents and never exceeding
    /// `max_bytes`. A text frontend bounds retained decode output this way without
    /// a temporary allocation per token.
    ///
    /// # Errors
    /// Returns [`GgufError::TokenizerEncoding`] when the token ID is outside the
    /// vocabulary, contains an unsupported symbol, or would exceed `max_bytes`.
    pub fn decode_token_into(
        &self,
        token_id: u32,
        out: &mut Vec<u8>,
        max_bytes: usize,
    ) -> Result<(), GgufError> {
        out.clear();
        self.append_token_bytes(token_id, out, max_bytes)
    }

    fn append_token_bytes(
        &self,
        token_id: u32,
        out: &mut Vec<u8>,
        max_bytes: usize,
    ) -> Result<(), GgufError> {
        let index = usize::try_from(token_id).map_err(|_| GgufError::TokenizerEncoding {
            detail: format!("token ID {token_id} does not fit this platform"),
        })?;
        // A control token is structure, not text: it contributes no bytes, so a
        // marker the model emits never reaches user-visible output. Consumers
        // that need it read the token ID that accompanies the decoded text.
        if self.token_types.get(index).copied() == Some(TOKEN_TYPE_CONTROL) {
            return Ok(());
        }
        let token = self
            .tokens
            .get(index)
            .ok_or_else(|| GgufError::TokenizerEncoding {
                detail: format!("token ID {token_id} is outside the vocabulary"),
            })?;
        for character in token.chars() {
            let byte =
                token_symbol_byte(character).ok_or_else(|| GgufError::TokenizerEncoding {
                    detail: format!("token {token_id} contains unsupported symbol {character:?}"),
                })?;
            if out.len() >= max_bytes {
                return Err(GgufError::TokenizerEncoding {
                    detail: format!("token {token_id} exceeds the {max_bytes}-byte decoded limit"),
                });
            }
            out.push(byte);
        }
        Ok(())
    }

    /// Render the artifact's embedded template for text-only messages.
    ///
    /// Tool calls and multimodal payloads are not represented by this API.
    /// Unsupported template syntax or operations are errors, never a fallback
    /// to a different template. Rendering is bounded by `MiniJinja` fuel.
    ///
    /// # Errors
    /// Returns an error for missing/unsupported templates or invalid roles.
    pub fn render_chat(
        &self,
        messages: &[ChatMessage],
        options: ChatTemplateOptions,
    ) -> Result<String, GgufError> {
        self.chat_template_for(messages)?
            .render(minijinja::context! {
                messages => messages,
                add_generation_prompt => options.add_generation_prompt(),
                enable_thinking => options.enable_thinking(),
            })
            .map_err(|error| template_error(&error))
    }

    /// Render the artifact's template into `out`.
    ///
    /// Use this with a byte-limited writer to bound rendered prompt size before
    /// the caller retains it.
    ///
    /// # Errors
    /// Returns an error for missing/unsupported templates, invalid roles, or a
    /// writer that rejects the output. Rendering is bounded by `MiniJinja` fuel.
    pub fn render_chat_to<W: std::io::Write>(
        &self,
        messages: &[ChatMessage],
        options: ChatTemplateOptions,
        out: W,
    ) -> Result<(), GgufError> {
        self.chat_template_for(messages)?
            .render_captured_to(
                minijinja::context! {
                    messages => messages,
                    add_generation_prompt => options.add_generation_prompt(),
                    enable_thinking => options.enable_thinking(),
                },
                out,
            )
            .map(|_| ())
            .map_err(|error| template_error(&error))
    }

    fn chat_template_for(
        &self,
        messages: &[ChatMessage],
    ) -> Result<minijinja::Template<'_, '_>, GgufError> {
        let template = self
            .chat_template
            .as_deref()
            .ok_or(GgufError::UnsupportedPromptFormat(
                "the GGUF has no embedded chat template",
            ))?;
        if messages.iter().any(|message| {
            !matches!(
                message.role(),
                "system" | "user" | "assistant" | "developer"
            )
        }) {
            return Err(GgufError::UnsupportedPromptFormat(
                "only text chat roles are supported",
            ));
        }
        template
            .environment
            .as_ref()
            .map_err(Clone::clone)?
            .get_template("chat")
            .map_err(|error| template_error(&error))
    }

    /// Render and encode the embedded Qwen text chat template, preserving its
    /// special markers as their vocabulary IDs instead of passing them through
    /// ordinary GPT-2/BPE encoding.
    ///
    /// # Errors
    ///
    /// Returns chat-template, special-token, or ordinary tokenizer errors.
    pub fn encode_chat(
        &self,
        messages: &[ChatMessage],
        options: ChatTemplateOptions,
    ) -> Result<Vec<u32>, GgufError> {
        let rendered = self.render_chat(messages, options)?;
        self.encode_rendered(&rendered)
    }

    /// Encode already-rendered chat text, preserving the template's special
    /// markers as their vocabulary IDs instead of passing them through ordinary
    /// `GPT-2`/BPE encoding.
    ///
    /// # Errors
    /// Returns tokenizer or special-token errors.
    pub fn encode_rendered(&self, rendered: &str) -> Result<Vec<u32>, GgufError> {
        let mut encoded = Vec::new();
        let mut cursor = 0;
        while cursor < rendered.len() {
            // The longest spelling wins at a position, so a marker sharing a
            // prefix with another still encodes as a single token.
            let next = self
                .special_markers
                .iter()
                .filter_map(|(marker, token_id)| {
                    rendered[cursor..]
                        .find(marker.as_str())
                        .map(|index| (index, marker.as_str(), *token_id))
                })
                .min_by_key(|(index, marker, _)| (*index, std::cmp::Reverse(marker.len())));
            let Some((relative_index, marker, token_id)) = next else {
                encoded.extend(self.encode(&rendered[cursor..])?);
                break;
            };
            let marker_start = cursor + relative_index;
            if marker_start > cursor {
                encoded.extend(self.encode(&rendered[cursor..marker_start])?);
            }
            encoded.push(token_id);
            cursor = marker_start + marker.len();
        }
        Ok(encoded)
    }

    fn bpe(&self, mut symbols: Vec<String>) -> Vec<String> {
        while symbols.len() > 1 {
            let mut best: Option<(u32, usize)> = None;
            for index in 0..symbols.len() - 1 {
                let pair = (symbols[index].clone(), symbols[index + 1].clone());
                if let Some(&rank) = self.merge_ranks.get(&pair)
                    && best.is_none_or(|(best_rank, _)| rank < best_rank)
                {
                    best = Some((rank, index));
                }
            }
            let Some((_, index)) = best else {
                break;
            };
            let merged = format!("{}{}", symbols[index], symbols[index + 1]);
            symbols.splice(index..=index + 1, [merged]);
        }
        symbols
    }

    /// Build a tokenizer from already-parsed GGUF tokenizer metadata.
    ///
    /// This is the construction contract behind [`crate::GgufFile::tokenizer`], and it
    /// lets a host validate tokenizer behavior without opening a model file.
    ///
    /// # Errors
    /// Returns a typed error for missing, mismatched, or malformed tokenizer
    /// metadata.
    pub fn from_metadata(metadata: &BTreeMap<String, MetadataValue>) -> Result<Self, GgufError> {
        let tokens = required_string_array(metadata, "tokenizer.ggml.tokens")?;
        let merges = required_string_array(metadata, "tokenizer.ggml.merges")?;
        let token_types = required_i32_array(metadata, "tokenizer.ggml.token_type")?;
        if tokens.is_empty() || tokens.len() != token_types.len() {
            return Err(GgufError::InvalidTokenizer(
                "token and token-type arrays must have the same nonzero length",
            ));
        }
        let eos_token_id = required_u32(metadata, "tokenizer.ggml.eos_token_id")?;
        let eos_ids_key = "tokenizer.ggml.eos_token_ids";
        let declared_eos = optional_u32_array(metadata, eos_ids_key)?;
        let bos_token_id = optional_u32(metadata, "tokenizer.ggml.bos_token_id")?;
        let padding_token_id = optional_u32(metadata, "tokenizer.ggml.padding_token_id")?;
        if std::iter::once(eos_token_id)
            .chain(declared_eos.iter().copied())
            .chain(bos_token_id)
            .chain(padding_token_id)
            .any(|id| usize::try_from(id).map_or(true, |id| id >= tokens.len()))
        {
            return Err(GgufError::InvalidTokenizer(
                "special token ID outside vocabulary",
            ));
        }
        let model = required_string(metadata, "tokenizer.ggml.model")?;
        let pretokenizer = required_string(metadata, "tokenizer.ggml.pre")?;
        let mut additional_eos_token_ids = additional_eos_token_ids(eos_token_id, declared_eos);
        let is_control = |id, spelling: &str| {
            usize::try_from(id)
                .ok()
                .and_then(|index| tokens.get(index).zip(token_types.get(index)))
                .is_some_and(|(text, kind)| text == spelling && *kind == TOKEN_TYPE_CONTROL)
        };
        // Qwen chat exports can declare im_end as the single EOS and
        // endoftext as BOS, although endoftext still terminates the document.
        // Do not infer that role from BOS alone or override an explicit list.
        if !metadata.contains_key(eos_ids_key)
            && model == "gpt2"
            && pretokenizer == "qwen35"
            && is_control(eos_token_id, "<|im_end|>")
            && let Some(bos) = bos_token_id
            && is_control(bos, "<|endoftext|>")
        {
            additional_eos_token_ids.push(bos);
        }
        let token_ids = build_token_ids(&tokens)?;
        let merge_ranks = build_merge_ranks(&merges)?;
        let special_markers = build_special_markers(&tokens, &token_types)?;
        let chat_template = metadata
            .get("tokenizer.chat_template")
            .map(|value| {
                value
                    .as_str()
                    .ok_or_else(|| GgufError::MetadataTypeMismatch {
                        key: "tokenizer.chat_template".to_owned(),
                    })
            })
            .transpose()?;
        Ok(Self {
            model,
            pretokenizer,
            chat_template: chat_template.map(|source| Arc::new(PreparedChatTemplate::new(source))),
            tokens,
            merges,
            token_types,
            special_markers,
            bos_token_id,
            eos_token_id,
            additional_eos_token_ids,
            padding_token_id,
            token_ids,
            merge_ranks,
        })
    }
}

fn template_error(error: &minijinja::Error) -> GgufError {
    GgufError::TokenizerEncoding {
        detail: format!("embedded chat template: {error}"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn extracts_embedded_tokenizer_metadata() {
        let mut metadata = BTreeMap::new();
        metadata.insert(
            "tokenizer.ggml.model".to_owned(),
            MetadataValue::String("gpt2".to_owned()),
        );
        metadata.insert(
            "tokenizer.ggml.pre".to_owned(),
            MetadataValue::String("qwen35".to_owned()),
        );
        metadata.insert(
            "tokenizer.ggml.tokens".to_owned(),
            MetadataValue::Array(vec![
                MetadataValue::String("a".to_owned()),
                MetadataValue::String("b".to_owned()),
                MetadataValue::String("ab".to_owned()),
            ]),
        );
        metadata.insert(
            "tokenizer.ggml.merges".to_owned(),
            MetadataValue::Array(vec![MetadataValue::String("a b".to_owned())]),
        );
        metadata.insert(
            "tokenizer.ggml.token_type".to_owned(),
            MetadataValue::Array(vec![
                MetadataValue::I32(1),
                MetadataValue::I32(3),
                MetadataValue::I32(1),
            ]),
        );
        metadata.insert(
            "tokenizer.ggml.bos_token_id".to_owned(),
            MetadataValue::U32(1),
        );
        metadata.insert(
            "tokenizer.ggml.eos_token_id".to_owned(),
            MetadataValue::U32(2),
        );
        metadata.insert(
            "tokenizer.ggml.padding_token_id".to_owned(),
            MetadataValue::U32(0),
        );
        metadata.insert(
            "tokenizer.chat_template".to_owned(),
            MetadataValue::String("{{ messages[0].content }}".to_owned()),
        );

        let tokenizer = GgufTokenizer::from_metadata(&metadata).expect("tokenizer metadata");
        assert_eq!(tokenizer.model(), "gpt2");
        assert_eq!(tokenizer.pretokenizer(), "qwen35");
        assert_eq!(tokenizer.tokens(), &["a", "b", "ab"]);
        assert_eq!(tokenizer.merges(), &["a b"]);
        assert_eq!(tokenizer.token_types(), &[1, 3, 1]);
        assert_eq!(tokenizer.encode("ab").expect("BPE encoding"), vec![2]);
        assert_eq!(tokenizer.decode(&[2]).expect("BPE decoding"), "ab");
        assert!(matches!(
            tokenizer.decode(&[99]),
            Err(GgufError::TokenizerEncoding { .. })
        ));
        assert!(tokenizer.encode("").expect("empty encoding").is_empty());
        assert_eq!(tokenizer.bos_token_id(), Some(1));
        assert_eq!(tokenizer.eos_token_id(), 2);
        assert_eq!(tokenizer.padding_token_id(), Some(0));
        assert_eq!(tokenizer.chat_template(), Some("{{ messages[0].content }}"));
        let messages = [
            ChatMessage::new("system", " system "),
            ChatMessage::new("user", " question "),
            ChatMessage::new("assistant", " answer "),
        ];
        assert_eq!(
            tokenizer
                .render_chat(&messages, ChatTemplateOptions::default())
                .expect("Qwen chat rendering"),
            " system "
        );
        assert!(matches!(
            tokenizer.render_chat(
                &[ChatMessage::new("tool", "result")],
                ChatTemplateOptions::new(false, false),
            ),
            Err(GgufError::UnsupportedPromptFormat(_))
        ));
        assert!(matches!(
            tokenizer.encode_chat(&messages, ChatTemplateOptions::default()),
            Err(GgufError::TokenizerEncoding { .. })
        ));
    }

    #[test]
    fn encodes_qwen_chat_special_tokens_without_bpe_flattening() {
        let mut metadata = BTreeMap::new();
        metadata.insert(
            "tokenizer.ggml.model".to_owned(),
            MetadataValue::String("gpt2".to_owned()),
        );
        metadata.insert(
            "tokenizer.ggml.pre".to_owned(),
            MetadataValue::String("qwen35".to_owned()),
        );
        metadata.insert(
            "tokenizer.ggml.tokens".to_owned(),
            MetadataValue::Array(
                [
                    "<|im_start|>",
                    "<|im_end|>",
                    "<think>",
                    "</think>",
                    "a",
                    "s",
                    "i",
                    "t",
                    "n",
                    "Ċ",
                ]
                .into_iter()
                .map(|token| MetadataValue::String(token.to_owned()))
                .collect(),
            ),
        );
        metadata.insert(
            "tokenizer.ggml.merges".to_owned(),
            MetadataValue::Array(Vec::new()),
        );
        metadata.insert(
            "tokenizer.ggml.token_type".to_owned(),
            MetadataValue::Array(vec![MetadataValue::I32(4); 10]),
        );
        metadata.insert(
            "tokenizer.ggml.bos_token_id".to_owned(),
            MetadataValue::U32(0),
        );
        metadata.insert(
            "tokenizer.ggml.eos_token_id".to_owned(),
            MetadataValue::U32(1),
        );
        metadata.insert(
            "tokenizer.chat_template".to_owned(),
            MetadataValue::String("{% if add_generation_prompt %}<|im_start|>assistant\n<think>\n{% if not enable_thinking %}\n</think>\n\n{% endif %}{% endif %}".to_owned()),
        );
        let tokenizer = GgufTokenizer::from_metadata(&metadata).expect("chat tokenizer");
        assert_eq!(
            tokenizer
                .encode_chat(&[], ChatTemplateOptions::new(true, true))
                .expect("thinking generation prompt"),
            vec![0, 4, 5, 5, 6, 5, 7, 4, 8, 7, 9, 2, 9]
        );
        assert_eq!(
            tokenizer
                .encode_chat(&[], ChatTemplateOptions::new(true, false))
                .expect("non-thinking generation prompt"),
            vec![0, 4, 5, 5, 6, 5, 7, 4, 8, 7, 9, 2, 9, 9, 3, 9, 9]
        );
    }

    #[test]
    fn special_token_ids_must_be_inside_the_vocabulary() {
        let metadata = BTreeMap::from([
            (
                "tokenizer.ggml.model".to_owned(),
                MetadataValue::String("gpt2".into()),
            ),
            (
                "tokenizer.ggml.pre".to_owned(),
                MetadataValue::String("qwen35".into()),
            ),
            (
                "tokenizer.ggml.tokens".to_owned(),
                MetadataValue::Array(vec![MetadataValue::String("a".into())]),
            ),
            (
                "tokenizer.ggml.merges".to_owned(),
                MetadataValue::Array(vec![]),
            ),
            (
                "tokenizer.ggml.token_type".to_owned(),
                MetadataValue::Array(vec![MetadataValue::I32(1)]),
            ),
            (
                "tokenizer.ggml.eos_token_id".to_owned(),
                MetadataValue::U32(0),
            ),
        ]);
        assert!(GgufTokenizer::from_metadata(&metadata).is_ok());
        for (key, invalid) in [
            ("eos_token_id", MetadataValue::U32(1)),
            (
                "eos_token_ids",
                MetadataValue::Array(vec![MetadataValue::U32(1)]),
            ),
            ("bos_token_id", MetadataValue::U32(1)),
            ("padding_token_id", MetadataValue::U32(1)),
        ] {
            let mut mutated = metadata.clone();
            mutated.insert(format!("tokenizer.ggml.{key}"), invalid);
            assert!(
                matches!(
                    GgufTokenizer::from_metadata(&mutated),
                    Err(GgufError::InvalidTokenizer(
                        "special token ID outside vocabulary"
                    ))
                ),
                "{key}"
            );
        }
    }

    #[test]
    fn declared_stop_ids_include_the_metadata_array() {
        let mut metadata = BTreeMap::new();
        metadata.insert(
            "tokenizer.ggml.model".to_owned(),
            MetadataValue::String("gpt2".to_owned()),
        );
        metadata.insert(
            "tokenizer.ggml.pre".to_owned(),
            MetadataValue::String("qwen35".to_owned()),
        );
        metadata.insert(
            "tokenizer.ggml.tokens".to_owned(),
            MetadataValue::Array(
                ["a", "b", "ab"]
                    .into_iter()
                    .map(|token| MetadataValue::String(token.to_owned()))
                    .collect(),
            ),
        );
        metadata.insert(
            "tokenizer.ggml.merges".to_owned(),
            MetadataValue::Array(Vec::new()),
        );
        metadata.insert(
            "tokenizer.ggml.token_type".to_owned(),
            MetadataValue::Array(vec![MetadataValue::I32(1); 3]),
        );
        metadata.insert(
            "tokenizer.ggml.bos_token_id".to_owned(),
            MetadataValue::U32(0),
        );
        metadata.insert(
            "tokenizer.ggml.eos_token_id".to_owned(),
            MetadataValue::U32(1),
        );
        metadata.insert(
            "tokenizer.ggml.eos_token_ids".to_owned(),
            MetadataValue::Array(vec![
                MetadataValue::U32(2),
                MetadataValue::U32(1),
                MetadataValue::U32(2),
            ]),
        );

        let tokenizer = GgufTokenizer::from_metadata(&metadata).expect("tokenizer metadata");
        assert_eq!(
            tokenizer.stop_token_ids(),
            vec![1, 2],
            "the artifact's declared IDs come first, without duplicates"
        );
    }

    #[test]
    fn qwen_split_bos_and_chat_eos_preserve_the_document_stop() {
        let mut metadata = BTreeMap::from([
            (
                "tokenizer.ggml.model".to_owned(),
                MetadataValue::String("gpt2".into()),
            ),
            (
                "tokenizer.ggml.pre".to_owned(),
                MetadataValue::String("qwen35".into()),
            ),
            (
                "tokenizer.ggml.tokens".to_owned(),
                MetadataValue::Array(
                    ["<|endoftext|>", "<|im_start|>", "<|im_end|>", "x"]
                        .map(|text| MetadataValue::String(text.into()))
                        .into(),
                ),
            ),
            (
                "tokenizer.ggml.merges".to_owned(),
                MetadataValue::Array(vec![]),
            ),
            (
                "tokenizer.ggml.token_type".to_owned(),
                MetadataValue::Array([3, 3, 3, 1].map(MetadataValue::I32).into()),
            ),
            (
                "tokenizer.ggml.bos_token_id".to_owned(),
                MetadataValue::U32(0),
            ),
            (
                "tokenizer.ggml.eos_token_id".to_owned(),
                MetadataValue::U32(2),
            ),
        ]);
        let tokenizer = GgufTokenizer::from_metadata(&metadata).unwrap();
        assert_eq!(tokenizer.stop_token_ids(), [2, 0]);
        assert_eq!(tokenizer.chat_stop_token_ids(&[1, 3]), [2, 0, 1]);

        let mut other = metadata.clone();
        other.insert(
            "tokenizer.ggml.pre".into(),
            MetadataValue::String("gpt-4o".into()),
        );
        assert_eq!(
            GgufTokenizer::from_metadata(&other)
                .unwrap()
                .stop_token_ids(),
            [2]
        );

        let mut other = metadata.clone();
        other.insert("tokenizer.ggml.bos_token_id".into(), MetadataValue::U32(1));
        assert_eq!(
            GgufTokenizer::from_metadata(&other)
                .unwrap()
                .stop_token_ids(),
            [2]
        );

        // Explicit metadata takes precedence over the format convention.
        metadata.insert(
            "tokenizer.ggml.eos_token_ids".into(),
            MetadataValue::Array(vec![]),
        );
        assert_eq!(
            GgufTokenizer::from_metadata(&metadata)
                .unwrap()
                .stop_token_ids(),
            [2]
        );
    }

    #[test]
    fn rendered_markers_encode_as_the_longest_special_token() {
        let mut tokens = (0..=255_u8)
            .map(|byte| byte_token_symbol(byte).to_string())
            .collect::<Vec<_>>();
        let mut token_types = vec![1_i32; tokens.len()];
        for (spelling, token_type) in [
            ("<|turn|>", TOKEN_TYPE_CONTROL),
            ("<|turn|>x", TOKEN_TYPE_CONTROL),
            ("<|call|>", TOKEN_TYPE_USER_DEFINED),
        ] {
            tokens.push(spelling.to_owned());
            token_types.push(token_type);
        }
        let mut metadata = BTreeMap::new();
        metadata.insert(
            "tokenizer.ggml.model".to_owned(),
            MetadataValue::String("gpt2".to_owned()),
        );
        metadata.insert(
            "tokenizer.ggml.pre".to_owned(),
            MetadataValue::String("qwen35".to_owned()),
        );
        metadata.insert(
            "tokenizer.ggml.tokens".to_owned(),
            MetadataValue::Array(tokens.into_iter().map(MetadataValue::String).collect()),
        );
        metadata.insert(
            "tokenizer.ggml.merges".to_owned(),
            MetadataValue::Array(Vec::new()),
        );
        metadata.insert(
            "tokenizer.ggml.token_type".to_owned(),
            MetadataValue::Array(token_types.into_iter().map(MetadataValue::I32).collect()),
        );
        metadata.insert(
            "tokenizer.ggml.bos_token_id".to_owned(),
            MetadataValue::U32(254),
        );
        metadata.insert(
            "tokenizer.ggml.eos_token_id".to_owned(),
            MetadataValue::U32(1),
        );

        let tokenizer = GgufTokenizer::from_metadata(&metadata).expect("tokenizer metadata");
        assert_eq!(
            tokenizer.encode_rendered("<|turn|>x").expect("marker"),
            vec![257],
            "the longest spelling wins at a position"
        );
        assert_eq!(
            tokenizer.encode_rendered("<|turn|>").expect("marker"),
            vec![256]
        );
        assert_eq!(
            tokenizer.encode_rendered("<|call|>").expect("marker"),
            vec![258],
            "content markup also survives as its own token"
        );
        assert_eq!(tokenizer.decode(&[256]).expect("control decoding"), "");
        assert_eq!(
            tokenizer.decode(&[258]).expect("markup decoding"),
            "<|call|>"
        );
        assert_eq!(
            tokenizer.chat_stop_token_ids(&[256, 258, 42]),
            vec![1, 256],
            "only control delimiters the prompt used are added"
        );
    }

    fn tokenizer(template: &str) -> GgufTokenizer {
        let tokens = (0..=255_u8)
            .map(|byte| byte_token_symbol(byte).to_string())
            .collect::<Vec<_>>();
        let token_types = vec![1; 256];
        GgufTokenizer {
            model: "gpt2".into(),
            pretokenizer: "qwen35".into(),
            chat_template: Some(Arc::new(PreparedChatTemplate::new(template))),
            token_ids: build_token_ids(&tokens).unwrap(),
            special_markers: build_special_markers(&tokens, &token_types).unwrap(),
            tokens,
            merges: Vec::new(),
            merge_ranks: BTreeMap::new(),
            token_types,
            bos_token_id: Some(0),
            eos_token_id: 1,
            additional_eos_token_ids: Vec::new(),
            padding_token_id: None,
        }
    }

    #[test]
    fn byte_decoding_preserves_partial_unicode_at_a_token_limit() {
        let tokenizer = tokenizer("");
        let tokens = tokenizer.encode("A€").unwrap();
        assert_eq!(tokenizer.decode(&tokens).unwrap(), "A€");
        let partial = tokenizer.decode_bytes(&tokens[..tokens.len() - 1]).unwrap();
        assert_eq!(partial, b"A\xe2\x82");
        assert_eq!(String::from_utf8_lossy(&partial), "A�");
        assert!(tokenizer.decode(&tokens[..tokens.len() - 1]).is_err());
        assert!(tokenizer.decode_bytes(&[256]).is_err());
    }

    #[test]
    fn pinned_template_matches_python_jinja_rendering() {
        let tokenizer = tokenizer(include_str!("../tests/fixtures/qwen38-chat.jinja"));
        assert_eq!(
            tokenizer
                .render_chat(
                    &[ChatMessage::new("user", "Hello")],
                    ChatTemplateOptions::new(true, false)
                )
                .unwrap(),
            include_str!("../tests/fixtures/qwen38-chat-0.txt")
        );
        let messages = [
            ChatMessage::new("system", "Be concise"),
            ChatMessage::new("developer", "Be accurate"),
            ChatMessage::new("user", "Hello"),
            ChatMessage::new("assistant", "Hi"),
            ChatMessage::new("user", "Again"),
        ];
        assert_eq!(
            tokenizer
                .render_chat(&messages, ChatTemplateOptions::new(true, true))
                .unwrap(),
            include_str!("../tests/fixtures/qwen38-chat-1.txt")
        );
        assert!(
            tokenizer
                .render_chat(&[], ChatTemplateOptions::default())
                .is_err()
        );
        assert!(
            tokenizer
                .render_chat(
                    &[
                        ChatMessage::new("user", "Hello"),
                        ChatMessage::new("system", "late")
                    ],
                    ChatTemplateOptions::default()
                )
                .is_err()
        );
    }

    // Each inner loop uses more than half the render budget. Running it twice
    // in one render exhausts fuel, but separate renders must not share a budget.
    const REUSE_TEMPLATE: &str = "\
        {%- for pass in range(2 if enable_thinking else 1) -%}\
        {%- for i in range(100000) -%}{%- set k = i + 1 -%}{%- endfor -%}\
        {%- endfor -%}\
        {{- messages[0].content -}}\
        {%- if add_generation_prompt -%}!{%- endif -%}";

    #[test]
    fn sequential_renders_reset_context_and_fuel_after_an_error() {
        let tokenizer = tokenizer(REUSE_TEMPLATE);
        let render =
            |content, options| tokenizer.render_chat(&[ChatMessage::new("user", content)], options);
        assert_eq!(
            render("first", ChatTemplateOptions::new(true, false)).unwrap(),
            "first!"
        );
        assert!(matches!(
            render("exhausted", ChatTemplateOptions::new(false, true)),
            Err(GgufError::TokenizerEncoding { detail }) if detail.contains("engine ran out of fuel")
        ));
        let mut out = Vec::new();
        tokenizer
            .render_chat_to(
                &[ChatMessage::new("user", "last")],
                ChatTemplateOptions::new(false, false),
                &mut out,
            )
            .unwrap();
        assert_eq!(out, b"last");
    }

    #[test]
    fn parallel_renders_share_preparation_but_not_context_or_fuel() {
        let tokenizer = tokenizer(REUSE_TEMPLATE);
        let cloned = tokenizer.clone();
        assert!(Arc::ptr_eq(
            tokenizer.chat_template.as_ref().unwrap(),
            cloned.chat_template.as_ref().unwrap()
        ));
        let start = std::sync::Barrier::new(3);
        std::thread::scope(|scope| {
            let workers = [
                (&tokenizer, "first", true),
                (&tokenizer, "second", false),
                (&cloned, "third", true),
            ]
            .map(|(tokenizer, content, add_generation_prompt)| {
                let start = &start;
                scope.spawn(move || {
                    start.wait();
                    tokenizer
                        .render_chat(
                            &[ChatMessage::new("user", content)],
                            ChatTemplateOptions::new(add_generation_prompt, false),
                        )
                        .unwrap()
                })
            });
            assert_eq!(
                workers.map(|worker| worker.join().unwrap()),
                ["first!", "second", "third!"]
            );
        });
    }

    #[test]
    fn template_execution_budget_rejects_excessive_work() {
        let template = "{% for i in range(100000) %}{% for j in range(100000) %}{% set k = i + j %}{% endfor %}{% endfor %}";
        assert!(
            tokenizer(template)
                .render_chat(&[], ChatTemplateOptions::default())
                .is_err()
        );
    }

    #[test]
    fn invalid_or_unsupported_templates_are_not_replaced() {
        let malformed = tokenizer("{% invalid %}");
        assert_eq!(malformed.chat_template(), Some("{% invalid %}"));
        assert!(malformed.encode("raw prompt").is_ok());
        assert!(matches!(
            malformed.render_chat(
                &[ChatMessage::new("tool", "result")],
                ChatTemplateOptions::default()
            ),
            Err(GgufError::UnsupportedPromptFormat(
                "only text chat roles are supported"
            ))
        ));
        let options = ChatTemplateOptions::default();
        let syntax_error = malformed.render_chat(&[], options).unwrap_err();
        assert!(
            matches!(&syntax_error, GgufError::TokenizerEncoding { detail } if detail.contains("syntax error"))
        );
        assert_eq!(
            malformed.render_chat_to(&[], options, Vec::new()),
            Err(syntax_error)
        );

        for template in [
            "{{ raise_exception('invalid chat') }}",
            "{{ unknown_function() }}",
        ] {
            assert!(
                tokenizer(template)
                    .render_chat(&[], ChatTemplateOptions::default())
                    .is_err()
            );
        }
        assert_eq!(
            tokenizer("custom {{ messages[0].content }}")
                .render_chat(
                    &[ChatMessage::new("user", "Hello")],
                    ChatTemplateOptions::default()
                )
                .unwrap(),
            "custom Hello"
        );
    }

    #[test]
    fn inkling2_gpt4o_pretokenizer_and_optional_bos_match_expected_splits() {
        let parts =
            pretokenize_gpt4o("In the archive,  the blue12345 notebook's path/to  \n  123  ")
                .expect("gpt4o pretokenization");
        assert_eq!(
            parts,
            vec![
                "In",
                " the",
                " archive",
                ",",
                " ",
                " the",
                " blue",
                "123",
                "45",
                " notebook's",
                " path",
                "/to",
                "  \n",
                " ",
                " ",
                "123",
                "  ",
            ]
        );

        let tokens = (0..=255_u8)
            .map(|byte| byte_token_symbol(byte).to_string())
            .collect::<Vec<_>>();
        let mut metadata = BTreeMap::new();
        metadata.insert(
            "tokenizer.ggml.model".to_owned(),
            MetadataValue::String("gpt2".to_owned()),
        );
        metadata.insert(
            "tokenizer.ggml.pre".to_owned(),
            MetadataValue::String("inkling2".to_owned()),
        );
        metadata.insert(
            "tokenizer.ggml.tokens".to_owned(),
            MetadataValue::Array(tokens.into_iter().map(MetadataValue::String).collect()),
        );
        metadata.insert(
            "tokenizer.ggml.merges".to_owned(),
            MetadataValue::Array(Vec::new()),
        );
        metadata.insert(
            "tokenizer.ggml.token_type".to_owned(),
            MetadataValue::Array(vec![MetadataValue::I32(1); 256]),
        );
        metadata.insert(
            "tokenizer.ggml.eos_token_id".to_owned(),
            MetadataValue::U32(255),
        );

        let inkling = GgufTokenizer::from_metadata(&metadata).expect("inkling2 tokenizer");
        assert_eq!(inkling.bos_token_id(), None);
        let encoded = inkling.encode("Hello,  world!\n").expect("encode");
        assert_eq!(
            inkling.decode(&encoded).expect("decode"),
            "Hello,  world!\n"
        );

        assert_eq!(inkling.chat_template(), None);
        assert!(matches!(
            inkling.render_chat(
                &[ChatMessage::new("tool", "result")],
                ChatTemplateOptions::default()
            ),
            Err(GgufError::UnsupportedPromptFormat(
                "the GGUF has no embedded chat template"
            ))
        ));

        let gen_tpl = "{%- for m in messages -%}\
            {%- if m.role == 'assistant' -%}{%- generation -%}{{- m.content -}}{%- endgeneration -%}\
            {%- else -%}{{- m.content -}}{%- endif -%}\
            {%- endfor -%}";
        let chat = tokenizer(gen_tpl);
        assert_eq!(chat.chat_template(), Some(gen_tpl));
        assert_eq!(
            chat.render_chat(
                &[
                    ChatMessage::new("user", "Q:"),
                    ChatMessage::new("assistant", "A"),
                ],
                ChatTemplateOptions::default()
            )
            .expect("render template with HF generation tags"),
            "Q:A"
        );
    }
}
