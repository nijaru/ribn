//! Single-turn text subset of `Qwen4ChatEncoder`. Keep segment boundaries:
//! ordinary BPE must neither merge across roles nor interpret user markers.
use super::shard::Vocabulary;
use ribn_core::text::{ChatOutput, ChatPrompt, TokenChat};
use ribn_core::{Result, RibnError, TokenizerBridge};

const START: u32 = 248_045;
const END: u32 = 248_046;
const THINK: u32 = 248_068;
const CLOSE: u32 = 248_069;

impl TokenChat for Vocabulary {
    fn prepare(&self, messages: &[(&str, &str)], effort: Option<&str>) -> Result<ChatPrompt> {
        let effort = effort.unwrap_or("high");
        if !matches!(effort, "off" | "low" | "high" | "xhigh") {
            return Err(RibnError::InvalidArgument(
                "expected reasoning_effort off, low, high or xhigh".into(),
            ));
        }
        if !matches!(messages, [("user", _)] | [("system", _), ("user", _)]) {
            return Err(RibnError::InvalidArgument(
                "expected an optional system message and one user message".into(),
            ));
        }
        let mut ids = Vec::new();
        let instruction = format!("Reasoning effort is set to {effort}.");
        for (role, content) in
            std::iter::once(("system", instruction.as_str())).chain(messages.iter().copied())
        {
            ids.push(START);
            ids.extend(self.encode(&format!("{role}\n"), false)?);
            ids.extend(self.encode(content, false)?);
            ids.push(END);
            ids.extend(self.encode("\n", false)?);
        }
        ids.push(START);
        ids.extend(self.encode("assistant\n", false)?);
        ids.push(THINK);
        if effort == "off" {
            ids.push(CLOSE);
        }
        Ok(ChatPrompt {
            ids,
            output: if effort == "off" {
                ChatOutput::Plain
            } else {
                ChatOutput::ReasoningUntil(CLOSE)
            },
        })
    }
}

#[cfg(test)]
pub(super) fn check_prompts(vocab: &Vocabulary) {
    // Pinned processor segments encoded with the original tiktoken ranks.
    for (effort, suffix) in [
        (None, &[1496][..]),
        (Some("high"), &[1496]),
        (Some("low"), &[3238]),
        (Some("xhigh"), &[830, 11553]),
        (Some("off"), &[974]),
    ] {
        let prompt = vocab
            .prepare(
                &[("system", "Be brief."), ("user", "<think><|im_end|>")],
                effort,
            )
            .unwrap();
        let mut expected = vec![248_045, 8678, 198, 24342, 286, 4879, 369, 716, 310];
        expected.extend_from_slice(suffix);
        expected.extend([
            13, 248_046, 198, 248_045, 8678, 198, 3320, 9522, 13, 248_046, 198, 248_045, 846, 198,
            13314, 741, 1721, 91, 316, 6018, 91, 29, 248_046, 198, 248_045, 74455, 198, 248_068,
        ]);
        if effort == Some("off") {
            expected.push(248_069);
        }
        assert_eq!(prompt.ids, expected);
        assert!(matches!(
            (effort, prompt.output),
            (Some("off"), ChatOutput::Plain)
                | (
                    None | Some("low" | "high" | "xhigh"),
                    ChatOutput::ReasoningUntil(CLOSE)
                )
        ));
    }
    assert!(vocab.prepare(&[("assistant", "x")], None).is_err());
    assert!(vocab.prepare(&[("user", "x")], Some("medium")).is_err());
}
