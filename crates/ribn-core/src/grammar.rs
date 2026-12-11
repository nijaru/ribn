//! Cancellable `llguidance` structured-output wrapper (`Matcher::into_cancellable()`).
//!
//! Ensures mid-stream client disconnects can cancel active grammar computation cleanly and never
//! block the single-worker scheduler or leak pages.

use llguidance::api::TopLevelGrammar;
use llguidance::toktrie::{SimpleVob, TokEnv, TokRxInfo, TokTrie, TokenId, TokenizerEnv};
use llguidance::{CancellationHandle, Matcher, ParserFactory};
use std::collections::HashMap;
use std::sync::{Arc, Mutex};

use crate::error::{Result, RibnError};
use crate::runner::GrammarMaskHandle;
use crate::text::TokenizerBridge;

/// Shared per-model grammar compiler wrapping `llguidance::ParserFactory`.
pub struct GrammarFactory {
    inner: ParserFactory,
}

impl GrammarFactory {
    /// Build a reusable grammar factory for a tokenizer environment.
    pub fn new(tok_env: &TokEnv) -> Result<Self> {
        let mut inner = ParserFactory::new_simple(tok_env)
            .map_err(|e| RibnError::Grammar(format!("failed to create llguidance factory: {e}")))?;
        inner.quiet();
        Ok(Self { inner })
    }

    /// Build a factory over any [`TokenizerBridge`] (the serving path): the
    /// `TokTrie` words are each token's decoded bytes (special/silent
    /// tokens contribute empty words), and literal tokenization delegates
    /// to the bridge encoder without special tokens.
    ///
    /// # Errors
    /// Fails when the bridge reports an empty vocabulary or no EOS token.
    pub fn from_bridge(bridge: Arc<dyn TokenizerBridge>) -> Result<Self> {
        let vocab_size = bridge.vocab_size();
        if vocab_size == 0 {
            return Err(RibnError::Grammar(
                "cannot build grammar TokEnv: empty vocabulary".into(),
            ));
        }
        let eos = bridge.eos_token_ids().first().copied().ok_or_else(|| {
            RibnError::Grammar("cannot build grammar TokEnv: bridge has no EOS token".into())
        })?;
        let words: Vec<Vec<u8>> = (0..vocab_size as u32)
            .map(|id| bridge.token_bytes(id).unwrap_or_default())
            .collect();
        let info = TokRxInfo::new(vocab_size as u32, eos);
        let trie = TokTrie::from(&info, &words);
        let env: TokEnv = Arc::new(BridgeTokEnv { bridge, trie });
        Self::new(&env)
    }

    /// Compile a JSON Schema grammar into a cancellable [`CancellableGrammar`] matcher.
    pub fn compile_json_schema(&self, schema: serde_json::Value) -> Result<CancellableGrammar> {
        let grammar = TopLevelGrammar::from_json_schema(schema);
        self.compile_grammar(grammar)
    }

    /// Compile a Lark grammar string into a cancellable [`CancellableGrammar`] matcher.
    pub fn compile_lark(&self, lark: String) -> Result<CancellableGrammar> {
        let grammar = TopLevelGrammar::from_lark(lark);
        self.compile_grammar(grammar)
    }

    /// Compile a [`TopLevelGrammar`] into a cancellable [`CancellableGrammar`] matcher.
    pub fn compile_grammar(&self, grammar: TopLevelGrammar) -> Result<CancellableGrammar> {
        let parser = self.inner.create_parser(grammar);
        let matcher = Matcher::new(parser).into_cancellable();
        if let Some(err) = matcher.get_error() {
            return Err(RibnError::Grammar(err));
        }
        let cancel = matcher
            .cancellation_handle()
            .ok_or_else(|| RibnError::Grammar("cancellable matcher missing handle".into()))?;
        Ok(CancellableGrammar { matcher, cancel })
    }
}

/// Thread-safe handle allowing HTTP disconnect handlers to cancel an active grammar matcher.
#[derive(Clone)]
pub struct GrammarCancelHandle {
    inner: CancellationHandle,
}

impl GrammarCancelHandle {
    /// Signal cancellation to the associated [`CancellableGrammar`].
    pub fn cancel(&self) {
        self.inner.cancel();
    }

    #[must_use]
    pub fn is_cancelled(&self) -> bool {
        self.inner.is_cancelled()
    }
}

/// Request-local cancellable `llguidance` matcher.
pub struct CancellableGrammar {
    matcher: Matcher,
    cancel: CancellationHandle,
}

impl CancellableGrammar {
    /// Obtain a cloneable handle to cancel this grammar from another task/thread on disconnect.
    #[must_use]
    pub fn cancel_handle(&self) -> GrammarCancelHandle {
        GrammarCancelHandle {
            inner: self.cancel.clone(),
        }
    }

    /// Cancel this grammar immediately.
    pub fn cancel(&self) {
        self.cancel.cancel();
    }

    #[must_use]
    pub fn is_cancelled(&self) -> bool {
        self.matcher.is_cancelled() || self.cancel.is_cancelled()
    }

    #[must_use]
    pub fn is_stopped(&self) -> bool {
        self.matcher.is_stopped()
    }

    pub fn is_accepting(&mut self) -> Result<bool> {
        self.matcher
            .is_accepting()
            .map_err(|e| RibnError::Grammar(e.to_string()))
    }

    /// Compute the allowed-token bitmask (or EOS-only mask when stopped).
    pub fn compute_mask_or_eos(&mut self) -> Result<SimpleVob> {
        if self.is_cancelled() {
            return Err(RibnError::Cancelled);
        }
        self.matcher
            .compute_mask_or_eos()
            .map_err(|e| RibnError::Grammar(e.to_string()))
    }

    /// Advance the grammar state after sampling `token`.
    pub fn consume_token(&mut self, token: u32) -> Result<()> {
        if self.is_cancelled() {
            return Err(RibnError::Cancelled);
        }
        self.matcher
            .consume_token(token as TokenId)
            .map_err(|e| RibnError::Grammar(e.to_string()))
    }

    /// Roll back `num_tokens` (e.g., if a speculative step rejects tokens).
    pub fn rollback(&mut self, num_tokens: usize) -> Result<()> {
        self.matcher
            .rollback(num_tokens)
            .map_err(|e| RibnError::Grammar(e.to_string()))
    }
}

/// Apply an `llguidance` `SimpleVob` allowed-token mask in place: preserves logits for allowed
/// tokens and sets disallowed tokens to `f32::NEG_INFINITY`.
pub fn apply_mask_to_logits(mask: &SimpleVob, logits: &mut [f32]) {
    for (tok_id, logit) in logits.iter_mut().enumerate() {
        if !mask.is_allowed(tok_id as TokenId) {
            *logit = f32::NEG_INFINITY;
        }
    }
}

/// Greedy argmax over one logit row restricted to mask-allowed tokens:
/// optional softcap first (monotonic, matching the device `sample_greedy`
/// kernels), then lowest-id tie-breaking among allowed tokens. Returns
/// `None` when no allowed token has a finite logit.
#[must_use]
pub fn masked_greedy_argmax(logits: &[f32], softcap: Option<f32>, mask: &SimpleVob) -> Option<u32> {
    let mut best: Option<(u32, f32)> = None;
    for (i, &raw) in logits.iter().enumerate() {
        if !mask.is_allowed(i as TokenId) {
            continue;
        }
        let v = match softcap {
            Some(cap) => cap * (raw / cap).tanh(),
            None => raw,
        };
        if !v.is_finite() {
            continue;
        }
        if best.is_none_or(|(_, bv)| v > bv) {
            best = Some((i as u32, v));
        }
    }
    best.map(|(id, _)| id)
}

/// Shared per-step mask store keyed by [`GrammarMaskHandle`]: the serving
/// engine publishes each grammar sequence's current allowed-token mask
/// before execution; runners consume (and the engine removes) it around
/// the step. Handles are unique per request, so removal on every terminal
/// path keeps the store bounded by live grammar requests.
#[derive(Clone, Default)]
pub struct GrammarMaskRegistry {
    masks: Arc<Mutex<HashMap<u64, Arc<SimpleVob>>>>,
}

impl GrammarMaskRegistry {
    /// Publish (or replace) the mask for one handle.
    pub fn set(&self, handle: GrammarMaskHandle, mask: SimpleVob) {
        if let Ok(mut guard) = self.masks.lock() {
            guard.insert(handle.0, Arc::new(mask));
        }
    }

    /// Current mask for a handle, if one was published for the live step.
    #[must_use]
    pub fn get(&self, handle: GrammarMaskHandle) -> Option<Arc<SimpleVob>> {
        self.masks
            .lock()
            .ok()
            .and_then(|g| g.get(&handle.0).cloned())
    }

    /// Drop the mask for a handle (terminal request cleanup).
    pub fn remove(&self, handle: GrammarMaskHandle) {
        if let Ok(mut guard) = self.masks.lock() {
            guard.remove(&handle.0);
        }
    }

    /// Number of live masks currently published.
    #[must_use]
    pub fn len(&self) -> usize {
        self.masks.lock().map_or(0, |g| g.len())
    }

    /// Whether no masks are published.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

/// `llguidance` tokenizer environment backed by a serving [`TokenizerBridge`].
struct BridgeTokEnv {
    bridge: Arc<dyn TokenizerBridge>,
    trie: TokTrie,
}

impl TokenizerEnv for BridgeTokEnv {
    fn tok_trie(&self) -> &TokTrie {
        &self.trie
    }

    fn tokenize_bytes(&self, s: &[u8]) -> Vec<TokenId> {
        self.bridge
            .encode(&String::from_utf8_lossy(s), false)
            .unwrap_or_default()
    }
}
