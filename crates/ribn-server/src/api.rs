//! Wire-protocol adapters: `OpenAI` Chat Completions, `OpenAI` Responses, and Anthropic
//! `Messages` APIs mapped onto [`crate::engine::ServingEngine`].
//!
//! All request bodies are parsed with strict `#[serde(deny_unknown_fields)]` types; unknown or
//! unsupported fields yield HTTP 400.

use std::sync::Arc;

use axum::Json;
use axum::extract::{Path, State};
use axum::response::{IntoResponse, Response};
use futures_util::StreamExt;
use serde::Deserialize;
use serde_json::{Value, json};

use crate::engine::{EngineRequest, ServingEngine, StreamEvent};
use ribn_core::{FinishReason, RibnError, SamplingParams, TokenLogprobs, TokenizerBridge};

/// Shared HTTP state: the serving engine, tokenizer, and model identity.
pub struct AppState {
    /// Enable template-based chat, Responses and Messages. A structural
    /// token processor independently enables Chat Completions only.
    pub message_routes: bool,
    pub engine: ServingEngine,
    pub tokenizer: Arc<dyn TokenizerBridge>,
    pub model_name: String,
    /// `max_tokens` applied when a request omits it (`--max-output-tokens`).
    pub default_max_tokens: u32,
}

impl AppState {
    fn sampling_from(
        temperature: Option<f32>,
        top_p: Option<f32>,
        top_k: Option<u32>,
        seed: Option<u64>,
        max_tokens: u32,
        top_logprobs: Option<u8>,
    ) -> SamplingParams {
        SamplingParams {
            temperature: temperature.unwrap_or(0.0),
            top_p: top_p.unwrap_or(1.0),
            top_k: top_k.unwrap_or(0),
            seed: seed.unwrap_or(0),
            max_tokens,
            top_logprobs,
        }
    }
}

fn bad_request(message: impl std::fmt::Display) -> Response {
    (
        axum::http::StatusCode::BAD_REQUEST,
        Json(
            json!({ "error": { "message": message.to_string(), "type": "invalid_request_error" } }),
        ),
    )
        .into_response()
}

fn internal_error(message: impl std::fmt::Display) -> Response {
    (
        axum::http::StatusCode::INTERNAL_SERVER_ERROR,
        Json(json!({ "error": { "message": message.to_string(), "type": "server_error" } })),
    )
        .into_response()
}

/// Map an engine admission failure: invalid arguments are the client's
/// fault (400); temporary capacity limits are service unavailability (503).
fn submit_error(err: RibnError) -> Response {
    match err {
        RibnError::InvalidArgument(_) => bad_request(err),
        RibnError::CapacityExceeded(_) => (
            axum::http::StatusCode::SERVICE_UNAVAILABLE,
            Json(json!({"error": {"message": err.to_string(), "type": "server_error"}})),
        )
            .into_response(),
        _ => internal_error(err),
    }
}

/// Decoded text for an arbitrary token id (top-logprob alternatives);
/// lossy UTF-8, empty when the tokenizer cannot map the id.
fn decoded_token_text(tokenizer: &dyn TokenizerBridge, token_id: u32) -> String {
    tokenizer
        .token_bytes(token_id)
        .map_or_default(|bytes| String::from_utf8_lossy(&bytes).into_owned())
}

/// One `OpenAI` chat-completions logprobs content entry for a sampled token.
fn chat_logprob_entry(
    tokenizer: &dyn TokenizerBridge,
    token_id: u32,
    text: &str,
    logprobs: &TokenLogprobs,
) -> Value {
    json!({
        "token": text,
        "logprob": logprobs.sampled_logprob,
        "bytes": tokenizer.token_bytes(token_id).unwrap_or_default(),
        "top_logprobs": logprobs
            .top
            .iter()
            .map(|(id, lp)| json!({
                "token": decoded_token_text(tokenizer, *id),
                "logprob": lp,
                "bytes": tokenizer.token_bytes(*id).unwrap_or_default(),
            }))
            .collect::<Vec<Value>>(),
    })
}

/// Legacy completions logprobs object (parallel arrays) from collected
/// `(token_text, TokenLogprobs, text_offset)` triples.
fn legacy_logprobs_object(
    tokenizer: &dyn TokenizerBridge,
    entries: &[(String, TokenLogprobs, usize)],
) -> Value {
    json!({
        "tokens": entries.iter().map(|(text, _, _)| text).collect::<Vec<_>>(),
        "token_logprobs": entries
            .iter()
            .map(|(_, lps, _)| lps.sampled_logprob)
            .collect::<Vec<_>>(),
        "text_offset": entries.iter().map(|(_, _, off)| *off).collect::<Vec<_>>(),
        "top_logprobs": entries
            .iter()
            .map(|(_, lps, _)| Value::Object(
                lps.top
                    .iter()
                    .map(|(id, lp)| {
                        (decoded_token_text(tokenizer, *id), json!(lp))
                    })
                    .collect::<serde_json::Map<String, Value>>(),
            ))
            .collect::<Vec<Value>>(),
    })
}

fn parse_body<T: serde::de::DeserializeOwned>(body: &[u8]) -> Result<T, Response> {
    serde_json::from_slice(body).map_err(|err| bad_request(format!("invalid request body: {err}")))
}

/// Chat prompt rendering delegates to the tokenizer bridge's chat template.
fn render_chat_prompt(tokenizer: &dyn TokenizerBridge, messages: &[ChatMessage]) -> String {
    let pairs: Vec<(String, String)> = messages
        .iter()
        .map(|m| (m.role.clone(), m.content.clone()))
        .collect();
    tokenizer.render_chat(&pairs)
}

const MISSING_FINISH: &str = "stream ended without a finish event";

/// A closed mailbox is not proof of success. Stop after the first terminal,
/// even if the producer fails to close, and turn premature EOF into failure.
fn terminal_stream<S: futures_util::Stream<Item = StreamEvent> + Unpin>(
    stream: S,
) -> impl futures_util::Stream<Item = StreamEvent> {
    futures_util::stream::unfold(Some(stream), |state| async move {
        let mut stream = state?;
        let event = stream.next().await.unwrap_or_else(|| StreamEvent::Failed {
            message: MISSING_FINISH.to_owned(),
        });
        let next = matches!(event, StreamEvent::Token { .. }).then_some(stream);
        Some((event, next))
    })
}

struct Generation {
    text: String,
    reason: FinishReason,
    prompt_tokens: usize,
    cached_tokens: Option<usize>,
    completion_tokens: usize,
}

async fn collect(
    mut stream: impl futures_util::Stream<Item = StreamEvent> + Unpin,
    mut on_logprobs: impl FnMut(u32, &str, TokenLogprobs, usize),
) -> Result<Generation, Response> {
    let mut text = String::new();
    loop {
        match stream.next().await {
            Some(StreamEvent::Token {
                token_id,
                text: delta,
                logprobs,
            }) => {
                if let (Some(token_id), Some(lps)) = (token_id, logprobs) {
                    on_logprobs(token_id, &delta, lps, text.len());
                }
                text.push_str(&delta);
            }
            Some(StreamEvent::Finished {
                reason,
                prompt_tokens,
                cached_tokens,
                completion_tokens,
            }) => {
                return Ok(Generation {
                    text,
                    reason,
                    prompt_tokens,
                    cached_tokens,
                    completion_tokens,
                });
            }
            Some(StreamEvent::Failed { message }) => return Err(internal_error(message)),
            None => return Err(internal_error(MISSING_FINISH)),
        }
    }
}

fn finish_reason_str(reason: FinishReason) -> &'static str {
    match reason {
        FinishReason::Eos | FinishReason::Stop => "stop",
        FinishReason::Length => "length",
        FinishReason::Cancelled => "abort",
    }
}

// ---------------------------------------------------------------------------
// Chat Completions
// ---------------------------------------------------------------------------

#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ChatMessage {
    pub role: String,
    pub content: String,
}

/// `stop` accepts a single string or an array of strings.
#[derive(Clone, Debug, Deserialize)]
#[serde(untagged)]
pub enum StopField {
    One(String),
    Many(Vec<String>),
}

impl StopField {
    #[must_use]
    fn into_vec(self) -> Vec<String> {
        match self {
            Self::One(s) => vec![s],
            Self::Many(v) => v,
        }
    }
}

#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct JsonSchemaSpec {
    #[serde(default)]
    pub name: Option<String>,
    #[serde(default)]
    pub description: Option<String>,
    pub schema: Value,
    #[serde(default)]
    pub strict: Option<bool>,
}

#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ResponseFormat {
    #[serde(rename = "type")]
    pub kind: String,
    #[serde(default)]
    pub json_schema: Option<JsonSchemaSpec>,
}

impl ResponseFormat {
    /// Extract the JSON schema, rejecting unsupported format kinds.
    pub fn schema(&self) -> Result<Option<Value>, String> {
        match self.kind.as_str() {
            "text" if self.json_schema.is_none() => Ok(None),
            "json_object" if self.json_schema.is_none() => Ok(Some(json!({"type":"object"}))),
            "text" | "json_object" => Err("'json_schema' requires type 'json_schema'".into()),
            "json_schema" => match &self.json_schema {
                Some(spec) => Ok(Some(spec.schema.clone())),
                None => Err("response_format json_schema requires a 'schema' field".to_string()),
            },
            other => Err(format!("unsupported response_format type: {other}")),
        }
    }
}

/// Chat logprobs wire mapping: `logprobs: true` with optional
/// `top_logprobs` (default sampled-only); `top_logprobs` without
/// `logprobs: true` is a client error.
fn resolve_chat_logprobs(
    logprobs: Option<bool>,
    top_logprobs: Option<u8>,
) -> Result<Option<u8>, Response> {
    match (logprobs, top_logprobs) {
        (Some(true), top) => Ok(Some(top.unwrap_or(0))),
        (_, Some(_)) => Err(bad_request("'top_logprobs' requires 'logprobs': true")),
        _ => Ok(None),
    }
}

/// Legacy completions mapping: integer `logprobs` is the top-k width
/// (0 = sampled only), capped at the engine limit of 20.
fn resolve_legacy_logprobs(logprobs: Option<u32>) -> Result<Option<u8>, Response> {
    match logprobs {
        None => Ok(None),
        Some(k) if k <= 20 => Ok(Some(k as u8)),
        Some(_) => Err(bad_request("'logprobs' must be at most 20")),
    }
}

#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ChatCompletionRequest {
    pub model: String,
    pub messages: Vec<ChatMessage>,
    pub reasoning_effort: Option<String>,
    #[serde(default)]
    pub stream: bool,
    pub stream_options: Option<StreamOptions>,
    #[serde(default, alias = "max_completion_tokens")]
    pub max_tokens: Option<u32>,
    #[serde(default)]
    pub temperature: Option<f32>,
    #[serde(default)]
    pub top_p: Option<f32>,
    #[serde(default)]
    pub top_k: Option<u32>,
    #[serde(default)]
    pub seed: Option<u64>,
    #[serde(default)]
    pub stop: Option<StopField>,
    #[serde(default)]
    pub response_format: Option<ResponseFormat>,
    #[serde(default)]
    pub logprobs: Option<bool>,
    #[serde(default)]
    pub top_logprobs: Option<u8>,
}

/// `POST /v1/chat/completions` (streaming SSE and non-streaming).
pub async fn chat_completions(
    State(state): State<Arc<AppState>>,
    body: axum::body::Bytes,
) -> Response {
    let request: ChatCompletionRequest = match parse_body(&body) {
        Ok(req) => req,
        Err(resp) => return resp,
    };
    if request.model != state.model_name {
        return unknown_model(&request.model);
    }
    if !request.stream && request.stream_options.is_some() {
        return bad_request("'stream_options' requires 'stream': true");
    }
    if request.messages.is_empty() {
        return bad_request("'messages' must contain at least one message");
    }
    let response_schema = match request.response_format.as_ref() {
        Some(format) => match format.schema() {
            Ok(schema) => schema,
            Err(msg) => return bad_request(msg),
        },
        None => None,
    };
    let top_logprobs = match resolve_chat_logprobs(request.logprobs, request.top_logprobs) {
        Ok(top) => top,
        Err(resp) => return resp,
    };
    let want_logprobs = top_logprobs.is_some();
    let sampling = AppState::sampling_from(
        request.temperature,
        request.top_p,
        request.top_k,
        request.seed,
        request.max_tokens.unwrap_or(state.default_max_tokens),
        top_logprobs,
    );
    let result = if state.tokenizer.token_chat().is_some() {
        if request.stop.is_some() || request.response_format.is_some() || want_logprobs {
            return bad_request(
                "structural chat does not support stop, response_format or logprobs",
            );
        }
        let messages = request
            .messages
            .into_iter()
            .map(|m| (m.role, m.content))
            .collect();
        state
            .engine
            .submit_chat(messages, request.reasoning_effort, sampling)
            .await
    } else {
        if request.reasoning_effort.is_some() {
            return bad_request("reasoning_effort is unsupported");
        }
        state
            .engine
            .submit(EngineRequest {
                prompt: render_chat_prompt(state.tokenizer.as_ref(), &request.messages),
                prompt_tokens: None,
                sampling,
                stop: request.stop.map_or_default(StopField::into_vec),
                response_schema,
            })
            .await
            .map(|stream| (stream, None))
    };
    let (stream, reasoning_end) = match result {
        Ok(result) => result,
        Err(err) => return submit_error(err),
    };
    let id = format!("chatcmpl-{}", stream.req_id().0);
    let model = state.model_name.clone();

    if request.stream {
        axum::response::Sse::new(chat_sse_stream(
            stream,
            reasoning_end,
            id,
            model,
            Arc::clone(&state.tokenizer),
            request
                .stream_options
                .is_some_and(|opts| opts.include_usage),
        ))
        .into_response()
    } else {
        collect_chat(
            stream,
            reasoning_end,
            id,
            model,
            Arc::clone(&state.tokenizer),
            want_logprobs,
        )
        .await
    }
}

/// Only a structural token can switch channels. Literal marker text is data.
enum ChatField {
    Reasoning,
    Answer,
}

fn chat_field(end: &mut Option<u32>, token_id: Option<u32>) -> Option<ChatField> {
    match *end {
        Some(id) if Some(id) == token_id => {
            *end = None;
            None
        }
        Some(_) => Some(ChatField::Reasoning),
        None => Some(ChatField::Answer),
    }
}

/// Streaming chat-completions SSE chunks (delta content + optional logprobs).
fn chat_sse_stream(
    stream: crate::engine::RequestStream,
    mut reasoning_end: Option<u32>,
    id: String,
    model: String,
    tokenizer: Arc<dyn TokenizerBridge>,
    include_usage: bool,
) -> futures_util::stream::BoxStream<
    'static,
    Result<axum::response::sse::Event, std::convert::Infallible>,
> {
    let role = sse_event(&json!({
        "id": id, "object": "chat.completion.chunk", "model": model,
        "choices": [{"index":0,"delta":{"role":"assistant"},"finish_reason":null}],
    }));
    let chunks = terminal_stream(stream).flat_map(move |event| {
        let chunk = |choice: Value| sse_event(&json!({
            "id": id, "object": "chat.completion.chunk", "model": model, "choices": [choice],
        }));
        let mut events = Vec::new();
        match event {
            StreamEvent::Token { token_id, text, logprobs } => {
                let Some(field) = chat_field(&mut reasoning_end, token_id) else {
                    return futures_util::stream::iter(events);
                };
                let key = match field { ChatField::Reasoning => "reasoning_content", ChatField::Answer => "content" };
                let mut choice = json!({"index":0,"delta":{(key):text},"finish_reason":null});
                if let (Some(token_id), Some(lps)) = (token_id, logprobs) {
                    choice["logprobs"] = json!({"content":[chat_logprob_entry(tokenizer.as_ref(),token_id,&text,&lps)]});
                }
                events.push(Ok(chunk(choice)));
            }
            StreamEvent::Finished { reason, prompt_tokens, cached_tokens, completion_tokens } => {
                events.push(Ok(chunk(json!({"index":0,"delta":{},"finish_reason":finish_reason_str(reason)}))));
                if include_usage {
                    events.push(Ok(sse_event(&json!({
                        "id": id, "object":"chat.completion.chunk", "model":model, "choices":[],
                        "usage":prompt_usage(prompt_tokens,completion_tokens,cached_tokens),
                    }))));
                }
                events.push(Ok(sse_done()));
            }
            StreamEvent::Failed { message } => {
                events.push(Ok(sse_event(&json!({"error":{"message":message,"type":"server_error"}}))));
                events.push(Ok(sse_done()));
            }
        }
        futures_util::stream::iter(events)
    });
    futures_util::stream::iter([Ok(role)]).chain(chunks).boxed()
}

async fn collect_chat(
    stream: crate::engine::RequestStream,
    mut reasoning_end: Option<u32>,
    id: String,
    model: String,
    tokenizer: Arc<dyn TokenizerBridge>,
    want_logprobs: bool,
) -> Response {
    let mut lp_entries = Vec::new();
    let mut reasoning = reasoning_end.map(|_| String::new());
    let stream = stream.map(|mut event| {
        if let StreamEvent::Token { token_id, text, .. } = &mut event {
            match chat_field(&mut reasoning_end, *token_id) {
                Some(ChatField::Reasoning) => {
                    reasoning.as_mut().unwrap().push_str(text);
                    text.clear();
                }
                None => text.clear(),
                Some(ChatField::Answer) => {}
            }
        }
        event
    });
    let Generation {
        text,
        reason,
        prompt_tokens,
        cached_tokens,
        completion_tokens,
    } = match collect(stream, |id, delta, lps, _| {
        lp_entries.push(chat_logprob_entry(tokenizer.as_ref(), id, delta, &lps));
    })
    .await
    {
        Ok(result) => result,
        Err(response) => return response,
    };
    let mut value = json!({
        "id": id,
        "object": "chat.completion",
        "model": model,
        "choices": [{
            "index": 0,
            "message": { "role": "assistant", "content": text },
            "finish_reason": finish_reason_str(reason),
        }],
        "usage": prompt_usage(prompt_tokens,completion_tokens,cached_tokens),
    });
    if let Some(reasoning) = reasoning {
        value["choices"][0]["message"]["reasoning_content"] = json!(reasoning);
    }
    if want_logprobs {
        value["choices"][0]["logprobs"] = json!({ "content": lp_entries });
    }
    Json(value).into_response()
}

// ---------------------------------------------------------------------------
// Models & Completions (OpenAI legacy surface, incl. the Gate 0 SSE client)
// ---------------------------------------------------------------------------

fn model_json(model_name: &str) -> Value {
    let created = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| d.as_secs());
    json!({
        "id": model_name,
        "object": "model",
        "created": created,
        "owned_by": "ribn",
    })
}

/// `GET /v1/models`.
pub async fn list_models(State(state): State<Arc<AppState>>) -> Response {
    Json(json!({
        "object": "list",
        "data": [model_json(&state.model_name)],
    }))
    .into_response()
}

/// `GET /v1/models/{model}`.
pub async fn get_model(State(state): State<Arc<AppState>>, Path(id): Path<String>) -> Response {
    if id == state.model_name {
        Json(model_json(&state.model_name)).into_response()
    } else {
        unknown_model(&id)
    }
}

fn unknown_model(id: &str) -> Response {
    (
        axum::http::StatusCode::NOT_FOUND,
        Json(json!({ "error": {
                "message": format!("model '{id}' not found"),
                "type": "invalid_request_error",
            } })),
    )
        .into_response()
}

/// Completion finish reason: `OpenAI` completions admit only `stop`/`length`
/// (a cancelled generation surfaces as `stop` to legacy clients).
fn completion_finish_reason(reason: FinishReason) -> &'static str {
    match reason {
        FinishReason::Length => "length",
        FinishReason::Eos | FinishReason::Stop | FinishReason::Cancelled => "stop",
    }
}

#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct StreamOptions {
    #[serde(default)]
    pub include_usage: bool,
}

/// `prompt` accepts raw text, a token-id array, or a singleton text array.
#[derive(Clone, Debug, Deserialize)]
#[serde(untagged)]
pub enum CompletionPrompt {
    Text(String),
    Tokens(Vec<u32>),
    Texts(Vec<String>),
}

impl CompletionPrompt {
    fn into_parts(self) -> Result<(String, Option<Vec<u32>>), String> {
        match self {
            Self::Text(text) => Ok((text, None)),
            Self::Tokens(ids) => Ok((String::new(), Some(ids))),
            Self::Texts(mut texts) if texts.len() == 1 => {
                Ok((texts.pop().expect("len checked"), None))
            }
            Self::Texts(_) => {
                Err("multiple prompts are not supported; send exactly one".to_string())
            }
        }
    }
}

#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CompletionRequest {
    pub model: String,
    pub prompt: CompletionPrompt,
    #[serde(default, alias = "max_completion_tokens")]
    pub max_tokens: Option<u32>,
    #[serde(default)]
    pub temperature: Option<f32>,
    #[serde(default)]
    pub top_p: Option<f32>,
    #[serde(default)]
    pub top_k: Option<u32>,
    #[serde(default)]
    pub seed: Option<u64>,
    #[serde(default)]
    pub stop: Option<StopField>,
    #[serde(default)]
    pub stream: bool,
    #[serde(default)]
    pub stream_options: Option<StreamOptions>,
    #[serde(default)]
    pub n: Option<u32>,
    #[serde(default)]
    pub logprobs: Option<u32>,
}

/// `POST /v1/completions` (streaming SSE and non-streaming).
pub async fn completions(State(state): State<Arc<AppState>>, body: axum::body::Bytes) -> Response {
    let request: CompletionRequest = match parse_body(&body) {
        Ok(req) => req,
        Err(resp) => return resp,
    };
    if request.model != state.model_name {
        return unknown_model(&request.model);
    }
    if !request.stream && request.stream_options.is_some() {
        return bad_request("'stream_options' requires 'stream': true");
    }
    if request.n.is_some_and(|n| n != 1) {
        return bad_request("'n' other than 1 is not supported");
    }
    let (prompt, prompt_tokens) = match request.prompt.into_parts() {
        Ok(parts) => parts,
        Err(msg) => return bad_request(msg),
    };
    if prompt.is_empty() && prompt_tokens.as_deref().is_none_or(<[u32]>::is_empty) {
        return bad_request("'prompt' must not be empty");
    }
    let top_logprobs = match resolve_legacy_logprobs(request.logprobs) {
        Ok(top) => top,
        Err(resp) => return resp,
    };
    let want_logprobs = top_logprobs.is_some();
    let sampling = AppState::sampling_from(
        request.temperature,
        request.top_p,
        request.top_k,
        request.seed,
        request.max_tokens.unwrap_or(state.default_max_tokens),
        top_logprobs,
    );
    let engine_request = EngineRequest {
        prompt,
        prompt_tokens,
        sampling,
        stop: request.stop.map_or_default(StopField::into_vec),
        response_schema: None,
    };
    let stream = match state.engine.submit(engine_request).await {
        Ok(stream) => stream,
        Err(err) => return submit_error(err),
    };
    let id = format!("cmpl-{}", stream.req_id().0);
    let model = state.model_name.clone();
    let include_usage = request
        .stream_options
        .is_some_and(|opts| opts.include_usage);

    if request.stream {
        axum::response::Sse::new(completions_sse_stream(
            stream,
            id,
            model,
            Arc::clone(&state.tokenizer),
            include_usage,
        ))
        .into_response()
    } else {
        collect_completions(
            stream,
            id,
            model,
            Arc::clone(&state.tokenizer),
            want_logprobs,
        )
        .await
    }
}

/// Streaming legacy-completions SSE chunks (text + optional logprobs).
fn completions_sse_stream(
    stream: crate::engine::RequestStream,
    id: String,
    model: String,
    tokenizer: Arc<dyn TokenizerBridge>,
    include_usage: bool,
) -> futures_util::stream::BoxStream<
    'static,
    Result<axum::response::sse::Event, std::convert::Infallible>,
> {
    let mut lp_offset = 0usize;
    terminal_stream(stream)
        .flat_map(move |event| {
            let terminal = matches!(
                event,
                StreamEvent::Finished { .. } | StreamEvent::Failed { .. }
            );
            let chunk = match event {
                StreamEvent::Token { text, logprobs, .. } => {
                    let mut chunk = json!({
                        "id": id,
                        "object": "text_completion",
                        "model": model,
                        "choices": [{ "index": 0, "text": text, "finish_reason": null }],
                    });
                    let offset = lp_offset;
                    lp_offset += text.len();
                    if let Some(lps) = logprobs {
                        chunk["choices"][0]["logprobs"] =
                            legacy_logprobs_object(tokenizer.as_ref(), &[(text, lps, offset)]);
                    }
                    chunk
                }
                StreamEvent::Finished {
                    reason,
                    prompt_tokens,
                    cached_tokens,
                    completion_tokens,
                } => {
                    let mut frame = json!({
                        "id": id,
                        "object": "text_completion",
                        "model": model,
                        "choices": [{
                            "index": 0,
                            "text": "",
                            "finish_reason": completion_finish_reason(reason),
                        }],
                    });
                    if include_usage {
                        frame["usage"] =
                            prompt_usage(prompt_tokens, completion_tokens, cached_tokens);
                    }
                    frame
                }
                StreamEvent::Failed { message } => json!({
                    "error": { "message": message, "type": "server_error" },
                }),
            };
            let mut events: Vec<Result<axum::response::sse::Event, std::convert::Infallible>> =
                vec![Ok(sse_event(&chunk))];
            if terminal {
                events.push(Ok(sse_done()));
            }
            futures_util::stream::iter(events)
        })
        .boxed()
}

async fn collect_completions(
    stream: crate::engine::RequestStream,
    id: String,
    model: String,
    tokenizer: Arc<dyn TokenizerBridge>,
    want_logprobs: bool,
) -> Response {
    let mut lp_entries = Vec::new();
    let Generation {
        text,
        reason,
        prompt_tokens,
        cached_tokens,
        completion_tokens,
    } = match collect(stream, |_, delta, lps, offset| {
        lp_entries.push((delta.to_owned(), lps, offset));
    })
    .await
    {
        Ok(result) => result,
        Err(response) => return response,
    };
    let mut value = json!({
        "id": id,
        "object": "text_completion",
        "model": model,
        "choices": [{ "index": 0, "text": text, "finish_reason": completion_finish_reason(reason) }],
        "usage": prompt_usage(prompt_tokens,completion_tokens,cached_tokens),
    });
    if want_logprobs {
        value["choices"][0]["logprobs"] = legacy_logprobs_object(tokenizer.as_ref(), &lp_entries);
    }
    Json(value).into_response()
}

// ---------------------------------------------------------------------------
// Responses API
// ---------------------------------------------------------------------------

#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ResponsesInputItem {
    #[serde(rename = "type", default)]
    pub kind: Option<String>,
    #[serde(default)]
    pub role: Option<String>,
    pub content: String,
}

#[derive(Clone, Debug, Deserialize)]
#[serde(untagged)]
pub enum ResponsesInput {
    Text(String),
    Items(Vec<ResponsesInputItem>),
}

impl ResponsesInput {
    #[must_use]
    pub fn render(&self) -> String {
        match self {
            Self::Text(text) => text.clone(),
            Self::Items(items) => items
                .iter()
                .map(|item| match &item.role {
                    Some(role) => format!("{role}: {}", item.content),
                    None => item.content.clone(),
                })
                .collect::<Vec<_>>()
                .join("\n"),
        }
    }
}

#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ResponsesRequest {
    pub model: String,
    pub input: ResponsesInput,
    #[serde(default)]
    pub stream: bool,
    #[serde(default)]
    pub max_output_tokens: Option<u32>,
    #[serde(default)]
    pub temperature: Option<f32>,
    #[serde(default)]
    pub top_p: Option<f32>,
}

fn response_status(reason: FinishReason) -> &'static str {
    match reason {
        FinishReason::Length => "incomplete",
        FinishReason::Cancelled => "cancelled",
        FinishReason::Eos | FinishReason::Stop => "completed",
    }
}

fn incomplete_details(reason: FinishReason) -> Option<Value> {
    matches!(reason, FinishReason::Length).then(|| json!({"reason":"max_output_tokens"}))
}

/// `POST /v1/responses` (stateless by default; streaming SSE and non-streaming).
pub async fn responses(State(state): State<Arc<AppState>>, body: axum::body::Bytes) -> Response {
    let request: ResponsesRequest = match parse_body(&body) {
        Ok(req) => req,
        Err(resp) => return resp,
    };
    if request.model != state.model_name {
        return unknown_model(&request.model);
    }
    if let ResponsesInput::Items(items) = &request.input
        && items
            .iter()
            .any(|item| item.kind.as_deref().is_some_and(|kind| kind != "message"))
    {
        return bad_request("only message input items are supported");
    }
    let prompt = request.input.render();
    if prompt.trim().is_empty() {
        return bad_request("'input' must not be empty");
    }
    let sampling = AppState::sampling_from(
        request.temperature,
        request.top_p,
        None,
        None,
        request
            .max_output_tokens
            .unwrap_or(state.default_max_tokens),
        None,
    );
    let engine_request = EngineRequest {
        prompt,
        prompt_tokens: None,
        sampling,
        stop: Vec::new(),
        response_schema: None,
    };
    let stream = match state.engine.submit(engine_request).await {
        Ok(stream) => stream,
        Err(err) => return submit_error(err),
    };
    let id = format!("resp-{}", stream.req_id().0);
    let model = state.model_name.clone();

    if request.stream {
        let sse = terminal_stream(stream)
            .flat_map(move |event| {
                let events: Vec<Result<axum::response::sse::Event, std::convert::Infallible>> =
                    match &event {
                        StreamEvent::Token { text, .. } => vec![Ok(sse_event(&json!({
                            "type": "response.output_text.delta",
                            "response_id": id,
                            "delta": text,
                        })))],
                        StreamEvent::Finished {
                            prompt_tokens,
                            completion_tokens,
                            reason,
                            ..
                        } => vec![
                            Ok(sse_event(&json!({
                                "type": format!("response.{}",response_status(*reason)),
                                "response": {
                                    "id": id,
                                    "object": "response",
                                    "model": model,
                                    "status": response_status(*reason),
                                    "incomplete_details": incomplete_details(*reason),
                                    "usage": {
                                        "input_tokens": prompt_tokens,
                                        "output_tokens": completion_tokens,
                                        "total_tokens": prompt_tokens + completion_tokens,
                                    },
                                },
                            }))),
                            Ok(sse_done()),
                        ],
                        StreamEvent::Failed { message } => vec![
                            Ok(sse_event(&json!({ "type": "error", "message": message }))),
                            Ok(sse_done()),
                        ],
                    };
                futures_util::stream::iter(events)
            })
            .boxed();
        axum::response::Sse::new(sse).into_response()
    } else {
        collect_responses(stream, id, model).await
    }
}

async fn collect_responses(
    stream: crate::engine::RequestStream,
    id: String,
    model: String,
) -> Response {
    let Generation {
        text,
        reason,
        prompt_tokens,
        cached_tokens: _,
        completion_tokens,
    } = match collect(stream, |_, _, _, _| {}).await {
        Ok(result) => result,
        Err(response) => return response,
    };
    Json(json!({
        "id": id,
        "object": "response",
        "model": model,
        "status": response_status(reason),
        "incomplete_details": incomplete_details(reason),
        "output": [{
            "type": "message",
            "role": "assistant",
            "content": [{ "type": "output_text", "text": text }],
        }],
        "usage": {"input_tokens":prompt_tokens,"output_tokens":completion_tokens,"total_tokens":prompt_tokens+completion_tokens},
    }))
    .into_response()
}

// ---------------------------------------------------------------------------
// Anthropic Messages
// ---------------------------------------------------------------------------

#[derive(Clone, Debug, Deserialize)]
#[serde(tag = "type", deny_unknown_fields)]
pub enum AnthropicContentBlock {
    #[serde(rename = "text")]
    Text { text: String },
}

#[derive(Clone, Debug, Deserialize)]
#[serde(untagged)]
pub enum AnthropicContent {
    Text(String),
    Blocks(Vec<AnthropicContentBlock>),
}

impl AnthropicContent {
    #[must_use]
    pub fn render(&self) -> String {
        match self {
            Self::Text(text) => text.clone(),
            Self::Blocks(blocks) => blocks
                .iter()
                .map(|AnthropicContentBlock::Text { text }| text.as_str())
                .collect::<Vec<_>>()
                .join("\n"),
        }
    }
}

#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AnthropicMessage {
    pub role: String,
    pub content: AnthropicContent,
}

#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MessagesRequest {
    pub model: String,
    pub messages: Vec<AnthropicMessage>,
    pub max_tokens: u32,
    #[serde(default)]
    pub stream: bool,
    #[serde(default)]
    pub system: Option<String>,
    #[serde(default)]
    pub stop_sequences: Option<Vec<String>>,
    #[serde(default)]
    pub temperature: Option<f32>,
    #[serde(default)]
    pub top_p: Option<f32>,
}

fn messages_prompt(
    tokenizer: &dyn TokenizerBridge,
    system: Option<String>,
    messages: Vec<AnthropicMessage>,
) -> Result<String, Response> {
    if messages.is_empty() {
        return Err(bad_request("'messages' must contain at least one message"));
    }
    let mut pairs = Vec::with_capacity(messages.len() + 1);
    if let Some(system) = system {
        pairs.push(("system".to_owned(), system));
    }
    for message in messages {
        if matches!(&message.content, AnthropicContent::Blocks(blocks) if blocks.is_empty()) {
            return Err(bad_request("content blocks must not be empty"));
        }
        pairs.push((message.role, message.content.render()));
    }
    Ok(tokenizer.render_chat(&pairs))
}

fn anthropic_stop_reason(reason: FinishReason) -> &'static str {
    match reason {
        FinishReason::Eos | FinishReason::Cancelled => "end_turn",
        FinishReason::Length => "max_tokens",
        FinishReason::Stop => "stop_sequence",
    }
}

/// `POST /v1/messages` (Anthropic Messages; streaming SSE and non-streaming).
pub async fn messages(State(state): State<Arc<AppState>>, body: axum::body::Bytes) -> Response {
    let request: MessagesRequest = match parse_body(&body) {
        Ok(req) => req,
        Err(resp) => return resp,
    };
    if request.model != state.model_name {
        return unknown_model(&request.model);
    }
    let prompt = match messages_prompt(state.tokenizer.as_ref(), request.system, request.messages) {
        Ok(prompt) => prompt,
        Err(resp) => return resp,
    };
    let sampling = AppState::sampling_from(
        request.temperature,
        request.top_p,
        None,
        None,
        request.max_tokens,
        None,
    );
    let engine_request = EngineRequest {
        prompt,
        prompt_tokens: None,
        sampling,
        stop: request.stop_sequences.unwrap_or_default(),
        response_schema: None,
    };
    let stream = match state.engine.submit(engine_request).await {
        Ok(stream) => stream,
        Err(err) => return submit_error(err),
    };
    let id = format!("msg_{}", stream.req_id().0);
    let model = state.model_name.clone();

    if request.stream {
        let sse = anthropic_sse(stream, &id, &model).boxed();
        axum::response::Sse::new(sse).into_response()
    } else {
        let Generation {
            text,
            reason,
            prompt_tokens,
            cached_tokens: _,
            completion_tokens,
        } = match collect(stream, |_, _, _, _| {}).await {
            Ok(result) => result,
            Err(response) => return response,
        };
        Json(json!({
            "id": id,
            "type": "message",
            "role": "assistant",
            "model": model,
            "content": [{ "type": "text", "text": text }],
            "stop_reason": anthropic_stop_reason(reason),
            "stop_sequence": null,
            "usage": { "input_tokens": prompt_tokens, "output_tokens": completion_tokens },
        }))
        .into_response()
    }
}

fn anthropic_sse(
    stream: crate::engine::RequestStream,
    id: &str,
    model: &str,
) -> impl futures_util::Stream<Item = Result<axum::response::sse::Event, std::convert::Infallible>> + use<>
{
    let message_start = axum::response::sse::Event::default()
        .event("message_start")
        .data(
            json!({
                "type": "message_start",
                "message": {
                    "id": id,
                    "type": "message",
                    "role": "assistant",
                    "model": model,
                    "content": [],
                    "stop_reason": null,
                    "usage": { "input_tokens": 0, "output_tokens": 0 },
                },
            })
            .to_string(),
        );
    let block_start = sse_event_named(
        "content_block_start",
        &json!({
            "type": "content_block_start", "index": 0,
            "content_block": {"type": "text", "text": ""},
        }),
    );
    futures_util::stream::iter([Ok(message_start), Ok(block_start)]).chain(terminal_stream(stream).flat_map(move |event| {
        let events: Vec<Result<axum::response::sse::Event, std::convert::Infallible>> =
            match &event {
            StreamEvent::Token { text, .. } => vec![Ok(sse_event_named(
                "content_block_delta",
                &json!({
                    "type": "content_block_delta",
                    "index": 0,
                    "delta": { "type": "text_delta", "text": text },
                }),
            ))],
            StreamEvent::Finished {
                reason,
                completion_tokens,
                prompt_tokens,
                ..
            } => vec![
                Ok(sse_event_named(
                    "content_block_stop",
                    &json!({ "type": "content_block_stop", "index": 0 }),
                )),
                Ok(sse_event_named(
                    "message_delta",
                    &json!({
                        "type": "message_delta",
                        "delta": { "stop_reason": anthropic_stop_reason(*reason) },
                        "usage": { "input_tokens": prompt_tokens, "output_tokens": completion_tokens },
                    }),
                )),
                Ok(sse_event_named("message_stop", &json!({ "type": "message_stop" }))),
            ],
            StreamEvent::Failed { message } => vec![Ok(sse_event_named(
                "error",
                &json!({ "type": "error", "error": { "type": "server_error", "message": message } }),
            ))],
        };
        futures_util::stream::iter(events)
    }))
}

#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CountTokensRequest {
    pub model: String,
    pub messages: Vec<AnthropicMessage>,
    #[serde(default)]
    pub system: Option<String>,
}

/// `POST /v1/messages/count_tokens` (tokenization-only; no engine admission).
pub async fn count_tokens(State(state): State<Arc<AppState>>, body: axum::body::Bytes) -> Response {
    let request: CountTokensRequest = match parse_body(&body) {
        Ok(req) => req,
        Err(resp) => return resp,
    };
    if request.model != state.model_name {
        return unknown_model(&request.model);
    }
    let prompt = match messages_prompt(state.tokenizer.as_ref(), request.system, request.messages) {
        Ok(prompt) => prompt,
        Err(resp) => return resp,
    };
    let tokens = match state.tokenizer.encode(&prompt, true) {
        Ok(tokens) => tokens,
        Err(err) => return internal_error(err),
    };
    Json(json!({ "input_tokens": tokens.len() })).into_response()
}

// ---------------------------------------------------------------------------
// SSE helpers
// ---------------------------------------------------------------------------

fn sse_event(data: &Value) -> axum::response::sse::Event {
    axum::response::sse::Event::default().data(data.to_string())
}

fn sse_event_named(event: &str, data: &Value) -> axum::response::sse::Event {
    axum::response::sse::Event::default()
        .event(event)
        .data(data.to_string())
}

fn sse_done() -> axum::response::sse::Event {
    axum::response::sse::Event::default().data("[DONE]")
}

fn prompt_usage(prompt: usize, completion: usize, cached: Option<usize>) -> Value {
    let mut usage = usage_json(prompt, completion);
    if let Some(tokens) = cached {
        usage["prompt_tokens_details"] = json!({"cached_tokens":tokens});
    }
    usage
}

/// Serialize an `OpenAI` usage object (shared by tests and receipts).
#[must_use]
pub fn usage_json(prompt_tokens: usize, completion_tokens: usize) -> Value {
    json!({
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "total_tokens": prompt_tokens + completion_tokens,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use axum::http::StatusCode;
    use futures_util::stream;

    #[tokio::test]
    async fn premature_eof_is_not_success() {
        let partial = || {
            stream::iter([StreamEvent::Token {
                token_id: Some(104),
                text: "h".into(),
                logprobs: None,
            }])
        };
        let result = collect(partial(), |_, _, _, _| {}).await;
        assert!(
            matches!(result, Err(response) if response.status() == StatusCode::INTERNAL_SERVER_ERROR)
        );
        let events = terminal_stream(partial()).collect::<Vec<_>>().await;
        assert!(
            matches!(events.as_slice(), [StreamEvent::Token { .. }, StreamEvent::Failed { message }] if message == MISSING_FINISH)
        );

        let events = terminal_stream(stream::iter([StreamEvent::Failed {
            message: "original".into(),
        }]))
        .collect::<Vec<_>>()
        .await;
        assert!(
            matches!(events.as_slice(), [StreamEvent::Failed { message }] if message == "original")
        );
    }

    #[test]
    fn exhausted_capacity_is_service_unavailable() {
        let response = submit_error(RibnError::CapacityExceeded("busy".into()));
        assert_eq!(response.status(), StatusCode::SERVICE_UNAVAILABLE);
    }
}
