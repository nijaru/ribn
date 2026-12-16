//! Capture-free token-ID generation on the pinned GGUF. See benchmarks/qwen4-qualification.md.
mod probes;

use ribn_core::{Result, RibnError, SamplingParams, sample_from_logits};
use ribn_models::arch::qwen4::{sequence::Model, shard::Shard};
use std::num::NonZeroUsize;

// tokenizer.ggml.eos_token_id, not the PLE n-gram boundary.
const EOS: u32 = 248_046;

fn generate<S>(
    (mut state, mut logits): (S, Vec<f32>),
    limit: NonZeroUsize,
    mut decode: impl FnMut(S, u32) -> Result<(S, Vec<f32>)>,
) -> Result<Vec<u32>> {
    let mut ids = Vec::new();
    loop {
        let token = sample_from_logits(&logits, None, None, &SamplingParams::default(), 0.)
            .ok_or_else(|| RibnError::InvalidArgument("no finite candidate".into()))?;
        ids.push(token);
        if token == EOS || ids.len() == limit.get() {
            return Ok(ids);
        }
        (state, logits) = decode(state, token)?;
    }
}

fn main() -> std::result::Result<(), Box<dyn std::error::Error>> {
    let mut args = std::env::args().skip(1);
    let limit: NonZeroUsize = args
        .next()
        .ok_or("expected MAX_NEW_TOKENS TOKEN_ID...")?
        .parse()?;
    let tokens = args
        .map(|x| x.parse::<u32>())
        .collect::<std::result::Result<Vec<_>, _>>()?;
    if !matches!(tokens.len(), 2..=33 | 64) || tokens.iter().any(|&t| t >= 248_320) {
        return Err("expected 2–33 or 64 token IDs in 0..248320".into());
    }
    if limit.get() > 2048 - tokens.len() {
        return Err("prompt plus output budget exceeds the 2048-token dense example limit".into());
    }
    for key in [
        "RIBN_PLE_SHARD",
        "RIBN_QWEN4_POINTWISE",
        "RIBN_QWEN4_ROUTER_GEMM",
    ] {
        std::env::var_os(key).ok_or_else(|| format!("missing {key}"))?;
    }
    if tokens.len() == 64 {
        std::env::var_os("RIBN_QWEN4_FP8").ok_or("missing RIBN_QWEN4_FP8")?;
    }
    let shard =
        Shard::open(std::env::var_os("RIBN_QWEN4_SHARD").ok_or("missing RIBN_QWEN4_SHARD")?)?;
    let table = probes::ple_table()?;
    let mut weights = Model::load(shard, table)?;
    let model = weights.sequence();
    let mut expert = probes::expert::Probe::configured()?;
    let ids = probes::with_probe(|math| {
        let (model, head) = probes::prefill(model, &tokens, math)?;
        generate((model, head.logits), limit, |model, token| {
            let (next, head) = if let Some(kernel) = &mut expert {
                model.decode_with(token, kernel, math)?
            } else {
                model.decode(token, math)?
            };
            Ok((next, head.logits))
        })
    })?;
    if let Some(kernel) = expert {
        kernel.finish()?;
    }
    println!("{}", serde_json::to_string(&ids)?);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn greedy_feedback_consumes_only_nonterminal_predictions() {
        let ids = generate(
            (0, vec![0., 3., 3.]),
            NonZeroUsize::new(3).unwrap(),
            |pos, token| {
                assert_eq!(token, pos + 1);
                Ok((pos + 1, vec![0., 1., 2.]))
            },
        )
        .unwrap();
        assert_eq!(ids, [1, 2, 2]);
    }

    #[test]
    fn eos_is_reported_but_not_decoded() {
        let mut logits = vec![0.; EOS as usize + 1];
        logits[EOS as usize] = 1.;
        let ids = generate(
            ((), logits),
            NonZeroUsize::new(2).unwrap(),
            |(), _| unreachable!(),
        )
        .unwrap();
        assert_eq!(ids, [EOS]);
    }
}
