//! Axum router wiring the public HTTP surface and graceful `SIGTERM` drain.

use std::net::SocketAddr;
use std::sync::Arc;

use axum::Router;
use axum::extract::State;
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use tokio::net::TcpListener;
use tokio::signal::unix::{SignalKind, signal};

use crate::api::{self, AppState};
use ribn_core::Result;

/// Build the full router (APIs + `/metrics`, `/healthz`, `/readyz`).
pub fn build_router(state: Arc<AppState>) -> Router {
    Router::new()
        .route("/v1/models", get(api::list_models))
        .route("/v1/models/{model}", get(api::get_model))
        .route("/v1/completions", post(api::completions))
        .route("/v1/chat/completions", post(api::chat_completions))
        .route("/v1/responses", post(api::responses))
        .route("/v1/messages", post(api::messages))
        .route("/v1/messages/count_tokens", post(api::count_tokens))
        .route("/metrics", get(metrics))
        .route("/healthz", get(healthz))
        .route("/readyz", get(readyz))
        .with_state(state)
}

async fn metrics(State(state): State<Arc<AppState>>) -> Response {
    let body = state.engine.metrics().render_prometheus();
    (
        [(
            axum::http::header::CONTENT_TYPE,
            "text/plain; version=0.0.4; charset=utf-8",
        )],
        body,
    )
        .into_response()
}

async fn healthz() -> Response {
    "ok\n".into_response()
}

async fn readyz(State(state): State<Arc<AppState>>) -> Response {
    if state.engine.is_draining() {
        return (axum::http::StatusCode::SERVICE_UNAVAILABLE, "draining\n").into_response();
    }
    "ok\n".into_response()
}

/// Await `SIGTERM` (or `SIGINT` on terminals without systemd).
async fn shutdown_signal() {
    let terminate = async {
        match signal(SignalKind::terminate()) {
            Ok(mut sig) => {
                sig.recv().await;
            }
            Err(err) => {
                eprintln!("ribn: failed to install SIGTERM handler: {err}");
                std::future::pending::<()>().await;
            }
        }
    };
    tokio::select! {
        () = terminate => {},
        _ = tokio::signal::ctrl_c() => {},
    }
}

/// Bind `bind`, serve, and gracefully drain on `SIGTERM`: stop admitting, let in-flight
/// requests finish, flush the prefix cache, then exit.
///
/// # Errors
/// Returns an error if the socket cannot be bound or the server fails.
pub async fn serve_tcp(state: Arc<AppState>, bind: SocketAddr) -> Result<()> {
    let listener = TcpListener::bind(bind).await?;
    eprintln!("ribn: serving on {bind}");
    let router = build_router(Arc::clone(&state));
    axum::serve(listener, router)
        .with_graceful_shutdown(async move {
            shutdown_signal().await;
            eprintln!("ribn: SIGTERM received; draining");
            if let Err(err) = state.engine.drain().await {
                eprintln!("ribn: drain failed: {err}");
            }
        })
        .await?;
    Ok(())
}
