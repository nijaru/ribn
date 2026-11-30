//! Exercise ordinary Metal package loading, not a hand-assembled test facade.
#![cfg(all(target_os = "macos", feature = "metal"))]

use ribn::GenerationOptions;
use ribn_foundation::BytePool;
use ribn_text::{
    Gemma4MetalFfn, GemmaLoadReport, LocalModelLoad, LocalModelOptions, TextInput, TextOwner,
};
use serde_json::Value;
use std::path::PathBuf;

fn environment(name: &str) -> PathBuf {
    PathBuf::from(
        std::env::var_os(name)
            .unwrap_or_else(|| panic!("{name} must name the archived evidence file")),
    )
}

fn check_native_layout(package: &std::path::Path, report: GemmaLoadReport) {
    let planned = LocalModelLoad::resolve(package, LocalModelOptions::default())
        .unwrap()
        .plan_metal()
        .unwrap();
    let resident = report.metal_residency.expect("native backing grant");
    assert_eq!(resident.kv_blocks, planned.limits.num_kv_blocks);
    assert_eq!(resident.kv_bytes, planned.kv_bytes);
    assert_eq!(resident.buffer_bytes, planned.resident_bytes);
    assert_eq!(report.model_bytes, planned.weights_bytes);
}

#[test]
#[ignore = "loads the 14.9 GB package and runs the Metal decoder; use --release"]
fn gemma_text_facade_reproduces_the_archived_greedy_tokens() {
    let reference: Value =
        serde_json::from_slice(&std::fs::read(environment("RIBN_GEMMA_REFERENCE")).unwrap())
            .unwrap();
    let case = reference["cases"]
        .as_array()
        .unwrap()
        .iter()
        .find(|case| case["name"] == "chat")
        .expect("archived chat case");
    let prompt: Vec<u32> = case["prompt_ids"]
        .as_array()
        .unwrap()
        .iter()
        .map(|value| u32::try_from(value.as_u64().unwrap()).unwrap())
        .collect();
    let expected: Vec<u32> = case["steps"]
        .as_array()
        .unwrap()
        .iter()
        .map(|step| u32::try_from(step["chosen"].as_u64().unwrap()).unwrap())
        .collect();

    let authority = BytePool::new(32 << 30).shared();
    for ffn in [Gemma4MetalFfn::Native, Gemma4MetalFfn::ExperimentalGraph] {
        // This ignored qualification gate targets the M3 Max Native ModelWide
        // and experimental Graph lanes. Unsupported preparation is a failure
        // here, never fallback evidence.
        let package = environment("RIBN_GEMMA_PACKAGE");
        let (mut owner, report) = match ffn {
            Gemma4MetalFfn::Native => {
                let (owner, report) =
                    TextOwner::load_gemma_with_resident_authority(&package, None, &authority)
                        .expect("native package/text-owner assembly under a shared authority");
                check_native_layout(&package, report);
                let resident = report.metal_residency.expect("native backing grant");
                assert_eq!(resident.kv_blocks, 2048);
                assert!(resident.kv_bytes > 0);
                assert!(resident.buffer_bytes > report.model_bytes + resident.kv_bytes);
                assert_eq!(authority.granted(), resident.buffer_bytes);
                (owner, report)
            }
            Gemma4MetalFfn::ExperimentalGraph => {
                let (owner, report) = TextOwner::load_gemma(package, ffn)
                    .expect("explicit experimental Graph assembly");
                assert_eq!(report.metal_residency, None);
                (owner, report)
            }
        };
        for _ in 0..2 {
            let response = owner
                .model()
                .generate_blocking(
                    TextInput::Tokens(prompt.clone()),
                    GenerationOptions {
                        max_output_tokens: 4,
                        ..GenerationOptions::default()
                    },
                )
                .expect("text generation");
            assert_eq!(
                response.tokens, expected,
                "{ffn:?}: text facade greedy tokens"
            );
        }
        // Verify repeated determinism on a 16-token prompt (no tail under Graph).
        let first = owner
            .model()
            .generate_blocking(
                TextInput::Tokens(prompt[..16].to_vec()),
                GenerationOptions {
                    max_output_tokens: 4,
                    ..GenerationOptions::default()
                },
            )
            .expect("selected-shape text generation");
        let second = owner
            .model()
            .generate_blocking(
                TextInput::Tokens(prompt[..16].to_vec()),
                GenerationOptions {
                    max_output_tokens: 4,
                    ..GenerationOptions::default()
                },
            )
            .expect("repeated selected-shape text generation");
        assert_eq!(
            first.tokens, second.tokens,
            "{ffn:?}: repeated 16-token prefix must be deterministic"
        );
        assert_eq!(
            authority.granted(),
            report
                .metal_residency
                .map_or(0, |resident| resident.buffer_bytes)
        );
        owner
            .shutdown()
            .expect("physical shutdown through the shared model owner");
        assert_eq!(authority.granted(), 0);
    }
}
