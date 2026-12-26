//! Incremental UTF-8 streaming decoder, bounded stop-string matcher, and tokenizer bridge.
//!
//! Ported as pure, decoupled utilities from Ribn v1 (`ribn-text`).

use crate::error::{Result, RibnError};

/// Largest supported number of stop sequences per request.
pub const MAX_STOP_SEQUENCES: usize = 4;
/// Largest supported total stop-sequence bytes per request.
pub const MAX_STOP_BYTES: usize = 256;

/// Minimal model-agnostic tokenizer bridge implemented by model/CLI crates.
pub trait TokenizerBridge: Send + Sync {
    /// Structural chat encoding cannot round-trip through a rendered string.
    fn token_chat(&self) -> Option<&dyn TokenChat> {
        None
    }

    fn encode(&self, text: &str, add_special_tokens: bool) -> Result<Vec<u32>>;
    fn token_bytes(&self, token_id: u32) -> Result<Vec<u8>>;
    fn eos_token_ids(&self) -> &[u32];
    fn vocab_size(&self) -> usize;

    /// Render chat `role`/`content` messages into a single prompt string.
    ///
    /// The default is the plain `role: content` line format; model bridges
    /// override it with their native chat template.
    fn render_chat(&self, messages: &[(String, String)]) -> String {
        messages
            .iter()
            .map(|(role, content)| format!("{role}: {content}"))
            .collect::<Vec<_>>()
            .join("\n")
    }
}

/// Model-owned framing for chat protocols with structural token IDs.
pub trait TokenChat {
    fn prepare(&self, messages: &[(&str, &str)], effort: Option<&str>) -> Result<ChatPrompt>;
}

pub struct ChatPrompt {
    pub ids: Vec<u32>,
    pub output: ChatOutput,
}

/// Output framing is per request, not shared by the tokenizer.
pub enum ChatOutput {
    Plain,
    ReasoningUntil(u32),
    /// Suppress protocol headers and non-answer recipients before delivery.
    Filtered(Box<dyn ChatFilter>),
}

pub trait ChatFilter: Send {
    /// Inspect each generated token, including controls with empty text.
    /// A final decoder flush has no token ID. Errors terminate this stream.
    fn visible(&mut self, token_id: Option<u32>, text: &str) -> Result<bool>;
}

/// Incremental UTF-8 byte-stream decoder that withholds incomplete trailing multi-byte UTF-8
/// sequences until enough bytes arrive, and replaces genuinely invalid sequences with U+FFFD.
#[derive(Clone, Debug, Default)]
pub struct Utf8StreamDecoder {
    pending: Vec<u8>,
}

impl Utf8StreamDecoder {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Feed raw bytes from one decoded token piece and return the newly irrevocable valid UTF-8
    /// delta (possibly empty while accumulating a multi-byte character).
    pub fn push_bytes(&mut self, bytes: &[u8]) -> String {
        if bytes.is_empty() {
            return String::new();
        }
        self.pending.extend_from_slice(bytes);
        let mut out = String::new();
        let mut offset = 0usize;

        while offset < self.pending.len() {
            match std::str::from_utf8(&self.pending[offset..]) {
                Ok(valid) => {
                    out.push_str(valid);
                    offset = self.pending.len();
                }
                Err(err) => {
                    let valid_up_to = err.valid_up_to();
                    if valid_up_to > 0 {
                        let valid =
                            std::str::from_utf8(&self.pending[offset..offset + valid_up_to])
                                .expect("valid_up_to guarantees valid UTF-8");
                        out.push_str(valid);
                        offset += valid_up_to;
                    }
                    if let Some(invalid_len) = err.error_len() {
                        // Permanently invalid byte sequence; emit replacement char and advance.
                        out.push('\u{FFFD}');
                        offset += invalid_len;
                    } else {
                        // Incomplete multi-byte sequence at tail; wait for more bytes.
                        break;
                    }
                }
            }
        }

        if offset > 0 {
            self.pending.drain(..offset);
        }
        out
    }

    /// Flush any remaining incomplete bytes at end-of-stream as replacement characters.
    pub fn finish(&mut self) -> String {
        if self.pending.is_empty() {
            return String::new();
        }
        let remaining = std::mem::take(&mut self.pending);
        String::from_utf8_lossy(&remaining).into_owned()
    }

    #[must_use]
    pub fn has_pending(&self) -> bool {
        !self.pending.is_empty()
    }
}

/// Bounded stop-string matcher over incrementally decoded UTF-8 text.
///
/// Any suffix that could still complete a configured stop sequence is withheld so a streamed
/// delta never publishes a stop string before it is detected. Earliest start wins (breaking ties
/// by longest match).
#[derive(Clone, Debug)]
pub struct StopMatcher {
    sequences: Vec<String>,
    held: String,
    hit: bool,
    matched_stop: Option<String>,
}

/// Validate stop sequence count and byte bounds.
pub fn validate_stop_sequences(sequences: &[String]) -> Result<()> {
    if sequences.len() > MAX_STOP_SEQUENCES {
        return Err(RibnError::InvalidArgument(format!(
            "at most {MAX_STOP_SEQUENCES} stop sequences are supported, got {}",
            sequences.len()
        )));
    }
    let mut total_bytes = 0usize;
    for stop in sequences {
        if stop.is_empty() {
            return Err(RibnError::InvalidArgument(
                "stop sequences must not be empty".into(),
            ));
        }
        total_bytes = total_bytes.checked_add(stop.len()).ok_or_else(|| {
            RibnError::InvalidArgument("stop sequence byte count overflow".into())
        })?;
    }
    if total_bytes > MAX_STOP_BYTES {
        return Err(RibnError::InvalidArgument(format!(
            "stop sequences exceed {MAX_STOP_BYTES} bytes (got {total_bytes})"
        )));
    }
    Ok(())
}

impl StopMatcher {
    /// Construct a [`StopMatcher`] if `sequences` is non-empty.
    pub fn new(sequences: Vec<String>) -> Result<Option<Self>> {
        if sequences.is_empty() {
            return Ok(None);
        }
        validate_stop_sequences(&sequences)?;
        // Do not retain arbitrary caller-provided spare capacity with a live request.
        let sequences = sequences
            .into_iter()
            .map(|s| s.into_boxed_str().into_string())
            .collect();
        Ok(Some(Self {
            sequences,
            held: String::new(),
            hit: false,
            matched_stop: None,
        }))
    }

    /// True once a complete stop sequence has been observed.
    #[must_use]
    pub const fn is_hit(&self) -> bool {
        self.hit
    }

    /// The matched stop sequence, if any.
    #[must_use]
    pub fn matched_stop(&self) -> Option<&str> {
        self.matched_stop.as_deref()
    }

    /// Push newly decoded UTF-8 text and return the irrevocable prefix guaranteed not to contain
    /// any stop sequence.
    pub fn push(&mut self, text: &str) -> String {
        if self.hit || text.is_empty() {
            return String::new();
        }
        self.held.push_str(text);
        if let Some((start, stop)) = self.earliest_match() {
            self.hit = true;
            self.matched_stop = Some(stop);
            let mut safe = std::mem::take(&mut self.held);
            safe.truncate(start);
            return safe;
        }
        let keep = self.pending_prefix_len();
        let safe_end = self.held.len() - keep;
        let pending = self.held.split_off(safe_end);
        std::mem::replace(&mut self.held, pending)
    }

    /// Flush remaining buffered text at terminal EOS / max-tokens boundary.
    pub fn finish(&mut self) -> String {
        if self.hit {
            self.held.clear();
            return String::new();
        }
        if let Some((start, stop)) = self.earliest_match() {
            self.hit = true;
            self.matched_stop = Some(stop);
            let mut safe = std::mem::take(&mut self.held);
            safe.truncate(start);
            return safe;
        }
        std::mem::take(&mut self.held)
    }

    fn earliest_match(&self) -> Option<(usize, String)> {
        let mut best: Option<(usize, usize, &str)> = None;
        for stop in &self.sequences {
            if let Some(start) = self.held.find(stop.as_str()) {
                let better = match best {
                    None => true,
                    Some((cur_start, cur_len, _)) => {
                        start < cur_start || (start == cur_start && stop.len() > cur_len)
                    }
                };
                if better {
                    best = Some((start, stop.len(), stop.as_str()));
                }
            }
        }
        best.map(|(start, _, stop)| (start, stop.to_owned()))
    }

    fn pending_prefix_len(&self) -> usize {
        let mut keep = 0usize;
        for stop in &self.sequences {
            let max_prefix = stop.len().saturating_sub(1).min(self.held.len());
            for prefix_len in (1..=max_prefix).rev() {
                if !stop.is_char_boundary(prefix_len) {
                    continue;
                }
                let start = self.held.len() - prefix_len;
                if self.held.is_char_boundary(start) && self.held[start..] == stop[..prefix_len] {
                    keep = keep.max(prefix_len);
                    break;
                }
            }
        }
        keep
    }
}
