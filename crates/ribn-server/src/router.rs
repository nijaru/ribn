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
use hyper::server::conn::http1;
use hyper_util::{rt::TokioIo, service::TowerToHyperService};
use ribn_core::{Result, RibnError};
use std::time::Duration;
use tokio::task::JoinSet;
use tokio::time::Instant;

/// Build the full router (APIs + `/metrics`, `/healthz`, `/readyz`).
pub fn build_router(state: Arc<AppState>) -> Router {
    let router = Router::new();
    let router = if state.message_routes || state.tokenizer.token_chat().is_some() {
        router.route("/v1/chat/completions", post(api::chat_completions))
    } else {
        router
    };
    let router = if state.message_routes {
        router
            .route("/v1/responses", post(api::responses))
            .route("/v1/messages", post(api::messages))
            .route("/v1/messages/count_tokens", post(api::count_tokens))
    } else {
        router
    };
    router
        .route("/v1/models", get(api::list_models))
        .route("/v1/models/{model}", get(api::get_model))
        .route("/v1/completions", post(api::completions))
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
    if !state.engine.is_ready() {
        return (axum::http::StatusCode::SERVICE_UNAVAILABLE, "not ready\n").into_response();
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

/// Serve one HTTP/1 request per connection. Close admission before HTTP grace.
///
/// # Errors
/// Returns invalid configuration, listener, task or engine shutdown errors.
pub async fn serve_tcp(
    state: Arc<AppState>,
    bind: SocketAddr,
    max_connections: usize,
    connection_deadline: Duration,
) -> Result<()> {
    validate(bind, max_connections, connection_deadline)?;
    let listener = TcpListener::bind(bind).await?;
    eprintln!("ribn: serving on {}", listener.local_addr()?);
    let result = serve(
        listener,
        build_router(Arc::clone(&state)),
        max_connections,
        connection_deadline,
        shutdown_signal(),
        || state.engine.begin_drain(),
    )
    .await;
    let report = state.engine.drain().await?;
    eprintln!(
        "ribn: drained completed={} cancelled={} failed={} free_pages={}/{}",
        report.completed_requests,
        report.cancelled_requests,
        report.failed_requests,
        report.arena.free_pages,
        report.arena.total_pages
    );
    result
}

fn validate(bind: SocketAddr, max_connections: usize, deadline: Duration) -> Result<()> {
    if !bind.ip().is_loopback() {
        return Err(RibnError::InvalidArgument(
            "TCP binding must be loopback".into(),
        ));
    }
    if max_connections == 0 || deadline.is_zero() || Instant::now().checked_add(deadline).is_none()
    {
        return Err(RibnError::InvalidArgument(
            "expected positive connection count and representable positive deadline".into(),
        ));
    }
    Ok(())
}

async fn serve(
    listener: TcpListener,
    router: Router,
    limit: usize,
    deadline: Duration,
    shutdown: impl Future<Output = ()>,
    close_admission: impl FnOnce(),
) -> Result<()> {
    let mut connections = JoinSet::new();
    tokio::pin!(shutdown);
    // Completed tasks count against capacity until reaped; shutdown never needs a slot.
    let result = loop {
        tokio::select! {
            biased;
            () = &mut shutdown => break Ok(()),
            Some(done) = connections.join_next(), if !connections.is_empty() => {
                if let Err(err) = done {
                    break Err(RibnError::Execution(format!("HTTP connection task failed: {err}")));
                }
            }
            accepted = listener.accept(), if connections.len() < limit => {
                let (socket, _) = match accepted {
                    Ok(pair) => pair,
                    Err(err) if err.kind() == std::io::ErrorKind::ConnectionAborted => continue,
                    Err(err) => break Err(err.into()),
                };
                let Some(expires) = Instant::now().checked_add(deadline) else {
                    break Err(RibnError::InvalidArgument("connection deadline overflow".into()));
                };
                let service = TowerToHyperService::new(router.clone());
                connections.spawn(async move {
                    let connection = http1::Builder::new()
                        .keep_alive(false)
                        .serve_connection(TokioIo::new(socket), service);
                    // Peer errors and expiration are connection-local, even mid-handler.
                    tokio::select! {
                        biased;
                        () = tokio::time::sleep_until(expires) => {},
                        _ = connection => {},
                    }
                });
            }
        }
    };
    close_admission();
    drop(listener);
    // Let accepted requests finish, without extending any connection deadline
    // or waiting a full connection lifetime for a stalled peer.
    if result.is_ok() {
        let grace = tokio::time::sleep(Duration::from_secs(1));
        tokio::pin!(grace);
        while !connections.is_empty() {
            tokio::select! {
                biased;
                () = &mut grace => break,
                Some(done) = connections.join_next() => {
                    done.map_err(|err| RibnError::Execution(format!("HTTP connection task failed: {err}")))?;
                }
            }
        }
    }
    connections.shutdown().await;
    result
}

#[cfg(test)]
mod tests {
    use super::*;
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    use tokio::net::TcpStream;
    use tokio::sync::{Notify, oneshot};
    use tokio::time::timeout;

    const WAIT: Duration = Duration::from_secs(3);

    #[test]
    fn rejects_invalid_listener_settings() {
        let local = "[::1]:0".parse().unwrap();
        assert!(validate(local, 1, WAIT).is_ok());
        assert!(validate("0.0.0.0:0".parse().unwrap(), 1, WAIT).is_err());
        assert!(validate(local, 0, WAIT).is_err());
        assert!(validate(local, 1, Duration::ZERO).is_err());
        assert!(validate(local, 1, Duration::MAX).is_err());
    }

    async fn request(addr: SocketAddr, path: &str) -> TcpStream {
        let mut stream = TcpStream::connect(addr).await.unwrap();
        stream
            .write_all(format!("GET /{path} HTTP/1.1\r\nHost: localhost\r\n\r\n").as_bytes())
            .await
            .unwrap();
        stream
    }

    #[tokio::test]
    async fn saturated_listener_resumes_after_absolute_handler_deadline() {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let entered = Arc::new(Notify::new());
        let started = entered.clone();
        let router = Router::new().route("/healthz", get(healthz)).route(
            "/hold",
            get(move || async move {
                started.notify_one();
                std::future::pending::<()>().await;
            }),
        );
        let (stop, stopped) = oneshot::channel();
        let server = tokio::spawn(serve(
            listener,
            router,
            1,
            Duration::from_millis(500),
            async {
                stopped.await.unwrap();
            },
            || {},
        ));
        let mut first = request(addr, "hold").await;
        timeout(WAIT, entered.notified()).await.unwrap();
        let mut second = request(addr, "healthz").await;
        assert!(
            timeout(Duration::from_millis(80), second.readable())
                .await
                .is_err()
        );
        assert_eq!(
            timeout(WAIT, first.read_u8())
                .await
                .unwrap()
                .unwrap_err()
                .kind(),
            std::io::ErrorKind::UnexpectedEof
        );
        let mut response = String::new();
        timeout(WAIT, second.read_to_string(&mut response))
            .await
            .unwrap()
            .unwrap();
        assert!(response.starts_with("HTTP/1.1 200"));
        assert!(response.ends_with("ok\n"));
        stop.send(()).unwrap();
        timeout(WAIT, server).await.unwrap().unwrap().unwrap();
    }

    #[tokio::test]
    async fn stalled_response_allows_probes_and_drops_at_deadline() {
        stalled_response(false).await;
    }

    #[tokio::test]
    async fn shutdown_drops_stalled_response_before_connection_deadline() {
        stalled_response(true).await;
    }

    async fn stalled_response(shutdown: bool) {
        use axum::body::Body;
        use tokio::net::TcpSocket;

        let socket = TcpSocket::new_v4().unwrap();
        socket.set_send_buffer_size(4096).unwrap();
        socket.bind("127.0.0.1:0".parse().unwrap()).unwrap();
        let listener = socket.listen(8).unwrap();
        let addr = listener.local_addr().unwrap();
        let (started, mut bodies) = tokio::sync::mpsc::channel(1);
        let router = Router::new().route("/healthz", get(healthz)).route(
            "/stream",
            get(move || async move {
                // Only the response owns the sender. Closure observes body drop,
                // independently of bytes still queued in the kernel.
                let (polls, progress) = tokio::sync::watch::channel(0_u64);
                started.send(progress).await.unwrap();
                Body::from_stream(futures_util::stream::repeat_with(move || {
                    static FRAME: [u8; 65536] = [0; 65536];
                    polls.send_modify(|n| *n += 1);
                    Ok::<_, std::convert::Infallible>(&FRAME[..])
                }))
            }),
        );
        let (stop, stopped) = oneshot::channel();
        let deadline = Duration::from_secs(if shutdown { 60 } else { 1 });
        let server = tokio::spawn(serve(
            listener,
            router,
            2,
            deadline,
            async {
                stopped.await.unwrap();
            },
            || {},
        ));
        let socket = TcpSocket::new_v4().unwrap();
        socket.set_recv_buffer_size(1024).unwrap();
        let start = Instant::now();
        let mut slow = socket.connect(addr).await.unwrap();
        slow.write_all(b"GET /stream HTTP/1.1\r\nHost: localhost\r\n\r\n")
            .await
            .unwrap();
        let mut progress = timeout(WAIT, bodies.recv()).await.unwrap().unwrap();
        timeout(WAIT, progress.changed()).await.unwrap().unwrap();
        // A continuously ready producer stops being polled behind the unread socket.
        while let Ok(changed) = timeout(Duration::from_millis(80), progress.changed()).await {
            changed.unwrap();
        }
        let mut probe = request(addr, "healthz").await;
        let mut response = String::new();
        timeout(WAIT, probe.read_to_string(&mut response))
            .await
            .unwrap()
            .unwrap();
        assert!(response.ends_with("ok\n"));
        assert!(!progress.has_changed().unwrap());
        if shutdown {
            stop.send(()).unwrap();
            assert!(timeout(WAIT, progress.changed()).await.unwrap().is_err());
            assert!(start.elapsed() < deadline);
        } else {
            assert!(timeout(WAIT, progress.changed()).await.unwrap().is_err());
            assert!(start.elapsed() >= deadline);
            stop.send(()).unwrap();
        }
        timeout(WAIT, server).await.unwrap().unwrap().unwrap();
    }

    #[tokio::test]
    async fn shutdown_finishes_an_accepted_response() {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let stop = Arc::new(Notify::new());
        let stopped = stop.clone().notified_owned();
        let closed = Arc::new(Notify::new());
        let admission_closed = closed.clone();
        let router = Router::new().route(
            "/finish",
            get(move || {
                let closed = closed.clone();
                let stop = stop.clone();
                async move {
                    stop.notify_one();
                    closed.notified().await;
                    "finished"
                }
            }),
        );
        let server = tokio::spawn(serve(listener, router, 1, WAIT, stopped, move || {
            admission_closed.notify_one();
        }));
        let mut client = request(addr, "finish").await;
        let mut response = String::new();
        timeout(WAIT, client.read_to_string(&mut response))
            .await
            .unwrap()
            .unwrap();
        assert!(response.ends_with("finished"));
        server.await.unwrap().unwrap();
    }

    #[tokio::test]
    async fn shutdown_abandons_saturated_connection_without_waiting_for_deadline() {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let stop = Arc::new(Notify::new());
        let stopped = stop.clone().notified_owned();
        let router = Router::new().route(
            "/hold",
            get(move || async move {
                stop.notify_one();
                std::future::pending::<()>().await;
            }),
        );
        let server = tokio::spawn(serve(
            listener,
            router,
            1,
            Duration::from_secs(60),
            stopped,
            || {},
        ));
        let mut client = request(addr, "hold").await;
        timeout(WAIT, server).await.unwrap().unwrap().unwrap();
        assert_eq!(
            timeout(WAIT, client.read(&mut [0])).await.unwrap().unwrap(),
            0
        );
    }
}
