//! Literal text generation without a server, CLI subprocess or socket.
#[cfg(all(target_os = "linux", feature = "cuda"))]
fn main() -> Result<(), Box<dyn std::error::Error>> {
    use ribn_engine::{FinishReason, Qwen4Options, StreamEvent};
    use std::io::Write;

    let runtime = tokio::runtime::Builder::new_current_thread().build()?;
    let engine = Qwen4Options::default().load(
        std::env::var("RIBN_QWEN4_SHARD")?,
        std::env::var("RIBN_PLE_SHARD")?,
    )?;
    runtime.block_on(async {
        let result: Result<(), Box<dyn std::error::Error>> = async {
            let mut stream = engine.generate("The capital of France is", 10).await?;
            let mut out = std::io::stdout().lock();
            while let Some(event) = stream.recv().await {
                match event {
                    StreamEvent::Token { text, .. } => {
                        out.write_all(text.as_bytes())?;
                        out.flush()?;
                    }
                    StreamEvent::Finished {
                        reason: FinishReason::Cancelled,
                        ..
                    } => return Err("cancelled".into()),
                    StreamEvent::Finished { .. } => return Ok(()),
                    StreamEvent::Failed { message } => return Err(message.into()),
                }
            }
            Err("missing completion".into())
        }
        .await;
        engine.drain().await?;
        result
    })
}

#[cfg(not(all(target_os = "linux", feature = "cuda")))]
fn main() -> Result<(), &'static str> {
    Err("requires Linux and --features cuda")
}
