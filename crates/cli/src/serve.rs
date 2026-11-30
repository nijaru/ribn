use std::num::{NonZeroU32, NonZeroUsize};
use std::time::Duration;

use ribn_server::{Server, ServerConfig, ServerError};
use ribn_text::{LocalModelLoad, TextError};

use crate::cli::ServeArgs;
use crate::output::{display, loaded};

pub(crate) fn run(options: ServeArgs) -> Result<(), String> {
    let load = LocalModelLoad::resolve(options.model, options.load.into()).map_err(display)?;
    let defaults = ServerConfig::default();
    let config = ServerConfig {
        bind: options.bind.unwrap_or(defaults.bind),
        model_name: options.model_name.unwrap_or(defaults.model_name),
        max_connections: options
            .max_connections
            .map_or(defaults.max_connections, NonZeroUsize::get),
        max_requests: options
            .max_requests
            .map_or(defaults.max_requests, NonZeroUsize::get),
        max_body_bytes: options
            .max_body_bytes
            .map_or(defaults.max_body_bytes, NonZeroUsize::get),
        max_response_bytes: options
            .max_response_bytes
            .map_or(defaults.max_response_bytes, NonZeroUsize::get),
        max_output_tokens: options
            .max_output_tokens
            .map_or(defaults.max_output_tokens, NonZeroU32::get),
        connection_deadline: options
            .connection_deadline_secs
            .map_or(defaults.connection_deadline, |n| {
                Duration::from_secs(u64::from(n.get()))
            }),
    };
    let model_name = config.model_name.clone();
    let backend = load.backend_name();
    let runtime = tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()
        .map_err(|e| e.to_string())?;
    runtime.block_on(async move {
        // Register signal handlers before loading so shutdown during a blocking
        // device load settles that load into an owner and then cleans it up.
        let shutdown = shutdown_signal()?;
        let mut server = Server::bind(config).await.map_err(display)?;
        eprintln!(
            "listening on http://{}; loading {backend} as model {model_name:?}; check /ready before sending requests",
            server.local_addr()
        );
        let loading = async move {
            tokio::task::spawn_blocking(move || {
                let (owner, report) = load.load()?;
                loaded(owner.model(), report);
                Ok(owner)
            })
            .await
            .map_err(|_| TextError::InvalidInput("model loading task panicked"))?
        };
        match server.run(loading, shutdown).await {
            Ok(()) => Ok(()),
            Err(error @ ServerError::Shutdown(_)) => {
                // Only failed cleanup retains an owner to retry.
                match server.shutdown_async().await {
                    Ok(()) => Err(error.to_string()),
                    Err(retry) => Err(format!("{error}; retry failed: {retry}")),
                }
            }
            Err(error) => Err(error.to_string()),
        }
    })
}

#[cfg(unix)]
fn shutdown_signal() -> Result<impl std::future::Future<Output = ()>, String> {
    use tokio::signal::unix::{SignalKind, signal};
    let mut interrupt = signal(SignalKind::interrupt()).map_err(|e| e.to_string())?;
    let mut terminate = signal(SignalKind::terminate()).map_err(|e| e.to_string())?;
    Ok(async move {
        tokio::select! { _ = interrupt.recv() => {}, _ = terminate.recv() => {} }
    })
}

#[cfg(not(unix))]
fn shutdown_signal() -> Result<impl std::future::Future<Output = ()>, String> {
    // Constructing/polling ctrl_c registers the platform handler.
    Ok(async {
        if let Err(error) = tokio::signal::ctrl_c().await {
            eprintln!("signal handler failed: {error}");
        }
    })
}
