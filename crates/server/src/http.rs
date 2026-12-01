use std::convert::Infallible;
use std::sync::Arc;
use std::sync::atomic::Ordering;
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use bytes::Bytes;
use http_body_util::{BodyExt, Full};
use hyper::{Method, Request, Response, StatusCode, body::Incoming};
use ribn_text::TextInput;
use serde::Deserialize;
use serde_json::json;

use crate::ServerConfig;
use crate::protocol::{Operation, Output, Request as GenerationRequest};
use crate::response::{self, ApiError, Body};
use crate::state::{Readiness, RequestGuard, State};

pub(crate) async fn route(
    request: Request<Incoming>,
    state: Arc<State>,
    config: Arc<ServerConfig>,
    body_done: Arc<tokio::sync::Notify>,
) -> Result<Response<Body>, Infallible> {
    Ok(match (request.method(), request.uri().path()) {
        (&Method::GET, "/health" | "/ready") => {
            let phase = state.readiness();
            let healthy = if request.uri().path() == "/ready" {
                phase == Readiness::Serving
            } else {
                matches!(phase, Readiness::Loading | Readiness::Serving)
            };
            response::json_response(
                if healthy {
                    StatusCode::OK
                } else {
                    StatusCode::SERVICE_UNAVAILABLE
                },
                &json!({"status": phase.name()}),
            )
        }
        (&Method::GET, "/metrics") => response::response(
            StatusCode::OK,
            "text/plain; version=0.0.4",
            Full::new(Bytes::from(state.metrics_text())).boxed_unsync(),
        ),
        (&Method::GET, "/v1/models") => models_list(&request, &state, &config),
        (&Method::POST, "/tokenize") => tokenize(request, &state, &config, &body_done)
            .await
            .unwrap_or_else(|error| error.response()),
        (&Method::POST, "/v1/completions" | "/v1/chat/completions") => {
            let operation = if request.uri().path() == "/v1/completions" {
                Operation::Completion
            } else {
                Operation::Chat
            };
            state.metrics.requests.fetch_add(1, Ordering::Relaxed);
            generation(request, operation, &state, &config, &body_done)
                .await
                .unwrap_or_else(|e| {
                    state.metrics.rejected.fetch_add(1, Ordering::Relaxed);
                    e.response()
                })
        }
        (&Method::GET, path) if let Some(id) = path.strip_prefix("/v1/models/") => {
            model_retrieve(&request, id, &state, &config)
        }
        _ => response::json_response(
            StatusCode::NOT_FOUND,
            &json!({"error": {"message": "unsupported route"}}),
        ),
    })
}

fn model_card(config: &ServerConfig, state: &State) -> serde_json::Value {
    json!({
        "id": config.model_name,
        "object": "model",
        "created": state.created_unix(),
        "owned_by": "ribn",
    })
}

fn models_list(
    request: &Request<Incoming>,
    state: &State,
    config: &ServerConfig,
) -> Response<Body> {
    if request.uri().query().is_some() {
        return ApiError::bad("query parameters are unsupported").response();
    }
    if state.readiness() != Readiness::Serving {
        return ApiError::unavailable().response();
    }
    response::json_response(
        StatusCode::OK,
        &json!({
            "object": "list",
            "data": [model_card(config, state)],
        }),
    )
}

fn model_retrieve(
    request: &Request<Incoming>,
    id: &str,
    state: &State,
    config: &ServerConfig,
) -> Response<Body> {
    if request.uri().query().is_some() {
        return ApiError::bad("query parameters are unsupported").response();
    }
    if state.readiness() != Readiness::Serving {
        return ApiError::unavailable().response();
    }
    if id == config.model_name {
        response::json_response(StatusCode::OK, &model_card(config, state))
    } else {
        response::json_response(
            StatusCode::NOT_FOUND,
            &json!({"error": {"message": "unknown model", "type": "model_not_found", "code": "model_not_found", "param": "model"}}),
        )
    }
}

async fn generation(
    request: Request<Incoming>,
    operation: Operation,
    state: &Arc<State>,
    config: &ServerConfig,
    body_done: &tokio::sync::Notify,
) -> Result<Response<Body>, ApiError> {
    if state.readiness() != Readiness::Serving {
        return Err(ApiError::unavailable());
    }
    // Reserve before reading/parsing owned bodies; never queue transport waiters.
    let permit = state
        .slots
        .clone()
        .try_acquire_owned()
        .map_err(|_| ApiError::unavailable())?;
    let mut guard = RequestGuard::new(state.clone(), permit);
    let wants_timing = request
        .headers()
        .get("x-ribn-timing")
        .is_some_and(|value| value == "capture");
    let prepared = async {
        let request: GenerationRequest = read_json(request, config, body_done).await?;
        let model = state.model().ok_or_else(ApiError::unavailable)?;
        let stream = request.stream;
        let (text_request, include_usage) =
            request.prepare(operation, config, model.supports_sampling())?;
        Ok::<_, ApiError>((model, text_request, include_usage, stream))
    }
    .await;
    let (model, text_request, include_usage, stream) = match prepared {
        Ok(prepared) => prepared,
        Err(error) => {
            guard.reject();
            return Ok(error.response());
        }
    };
    let generation = if stream && wants_timing {
        let body_ready = Instant::now();
        model
            .stream_request_timed(text_request)
            .await
            .map(|(events, timing)| (events, Some((body_ready, timing))))
    } else {
        model
            .stream_request(text_request)
            .await
            .map(|events| (events, None))
    };
    let (events, timing) = match generation {
        Ok(pair) => pair,
        Err(error) => {
            guard.observe_owner();
            if error.is_request_local() {
                guard.reject();
            } else {
                guard.fail();
            }
            return Ok(ApiError::text(&error).response());
        }
    };
    let output = Output {
        operation,
        id: format!("ribn-{}", events.request_id().get()),
        model: config.model_name.clone(),
        created: SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |d| d.as_secs()),
    };
    if stream {
        // At most six JSON bytes per decoded byte, plus bounded envelope fields.
        let frame_limit = model
            .limits()
            .max_decoded_delta_bytes
            .checked_mul(6)
            .and_then(|n| n.checked_add(4096))
            .unwrap_or(config.max_response_bytes)
            .min(config.max_response_bytes);
        Ok(response::streaming(
            events,
            output,
            include_usage,
            frame_limit,
            guard,
            timing,
        ))
    } else {
        Ok(
            response::collected(events, output, config.max_response_bytes, guard)
                .await
                .unwrap_or_else(|error| error.response()),
        )
    }
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct TokenizeRequest {
    model: Option<String>,
    content: String,
}

async fn tokenize(
    request: Request<Incoming>,
    state: &State,
    config: &ServerConfig,
    body_done: &tokio::sync::Notify,
) -> Result<Response<Body>, ApiError> {
    if state.readiness() != Readiness::Serving {
        return Err(ApiError::unavailable());
    }
    let slot = state
        .slots
        .clone()
        .try_acquire_owned()
        .map_err(|_| ApiError::unavailable())?;
    let request: TokenizeRequest = read_json(request, config, body_done).await?;
    if request.model.is_some_and(|name| name != config.model_name) {
        return Err(ApiError::bad("unknown model"));
    }
    let model = state.model().ok_or_else(ApiError::unavailable)?;
    let prompt = model
        .tokenize(TextInput::Prompt(request.content))
        .await
        .map_err(|error| ApiError::text(&error))?;
    response::tokenized(prompt, slot, config.max_response_bytes)
}

async fn read_json<T: serde::de::DeserializeOwned>(
    request: Request<Incoming>,
    config: &ServerConfig,
    body_done: &tokio::sync::Notify,
) -> Result<T, ApiError> {
    if request.uri().query().is_some() {
        return Err(ApiError::bad("query parameters are unsupported"));
    }
    if request.headers().get("content-encoding").is_some() {
        return Err(ApiError::bad("content encoding is unsupported"));
    }
    let content_type = request
        .headers()
        .get("content-type")
        .and_then(|v| v.to_str().ok());
    if !content_type.is_some_and(|v| {
        v.split(';')
            .next()
            .is_some_and(|v| v.trim() == "application/json")
    }) {
        return Err(ApiError::bad("content-type must be application/json"));
    }
    if request.headers().get("content-length").is_some_and(|v| {
        v.to_str()
            .ok()
            .and_then(|v| v.parse::<u64>().ok())
            .is_some_and(|n| n > config.max_body_bytes as u64)
    }) {
        return Err(ApiError::large());
    }
    let mut body = request.into_body();
    let mut bytes = body_buffer(config.max_body_bytes);
    while let Some(frame) = body.frame().await {
        let frame = frame.map_err(|_| ApiError::bad("invalid request body"))?;
        let data = frame
            .into_data()
            .map_err(|_| ApiError::bad("request trailers are unsupported"))?;
        if data.len() > config.max_body_bytes - bytes.len() {
            return Err(ApiError::large());
        }
        let required = bytes.len() + data.len();
        if required > bytes.capacity() {
            let capacity =
                crate::buffer_capacity(bytes.capacity(), required, config.max_body_bytes);
            bytes.reserve_exact(capacity - bytes.len());
        }
        bytes.extend_from_slice(&data);
    }
    body_done.notify_one();
    serde_json::from_slice(&bytes)
        .map_err(|_| ApiError::bad("malformed or unsupported request fields"))
}

fn body_buffer(limit: usize) -> Vec<u8> {
    Vec::with_capacity(limit.min(4096))
}

#[cfg(test)]
mod tests {
    #[test]
    fn body_buffer_starts_small_under_a_large_limit() {
        assert_eq!(super::body_buffer(128 * 1024).capacity(), 4096);
        assert_eq!(super::body_buffer(512).capacity(), 512);
    }
}
