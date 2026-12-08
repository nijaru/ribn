//! Cancellable `llguidance` structured-output wrapper (`Matcher::into_cancellable()`).
//!
//! Ensures mid-stream client disconnects can cancel active grammar computation cleanly and never
//! block the single-worker scheduler or leak pages.

use llguidance::api::TopLevelGrammar;
use llguidance::toktrie::{SimpleVob, TokEnv, TokenId};
use llguidance::{CancellationHandle, Matcher, ParserFactory};

use crate::error::{Result, RibnError};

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
