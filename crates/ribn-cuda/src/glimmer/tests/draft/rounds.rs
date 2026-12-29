//! Diagnostic greedy replay only. No window wrap, split crossover, scheduler
//! receipts, mailbox or partial request delivery.
use super::*;
use ribn_core::{TokenizerBridge, text::TokenChat};
use std::time::{Duration, Instant};

const LIMIT: usize = 129;

struct Run {
    rows: Vec<OutputRow>,
    prefill: Duration,
    generation: Duration,
    rounds: usize,
    attempted: usize,
}

pub(super) fn inject_prefix(draft: &mut Context, decoder: &mut Decoder, base: usize) {
    let gpu = &decoder.gpu;
    let taps = decoder.draft_taps.take().unwrap();
    let end = decoder.position.unwrap();
    assert!(base < end && (end - base) * FC_WIDTH <= taps.len());
    for start in (base..end).step_by(ROWS) {
        let offset = (start - base) * FC_WIDTH;
        let len = ROWS.min(end - start) * FC_WIDTH;
        let part = gpu
            .stream
            .clone_dtod(&taps.slice(offset..offset + len))
            .unwrap();
        draft.inject(gpu, &part, start);
    }
}

fn run(
    decoder: &mut Decoder,
    mut draft: Option<&mut Context>,
    prompt: &[u32],
    stops: &[u32],
    limit: usize,
) -> Run {
    assert!(prompt.len() >= SPLIT_KEYS && prompt.len() + LIMIT + ROWS <= WINDOW);
    decoder.reset().unwrap();
    let mut rows = Vec::with_capacity(LIMIT);
    let mut rounds = 0;
    let mut attempted = 0;
    let start = Instant::now();
    if draft.is_some() {
        decoder.draft_taps = Some(
            decoder
                .gpu
                .stream
                .alloc_zeros(prompt.len() * FC_WIDTH)
                .unwrap(),
        );
    }
    let first = decoder.append_raw(prompt).unwrap();
    let mut anchor = first.positive_greedy().unwrap();
    rows.push(first);
    if let Some(model) = draft.as_deref_mut() {
        inject_prefix(model, decoder, 0);
        decoder.gpu.stream.synchronize().unwrap();
    }
    let prefill = start.elapsed();
    let start = Instant::now();
    while rows.len() < limit && !stops.contains(&anchor) {
        rounds += 1;
        let Some(model) = draft.as_deref_mut() else {
            let next = decoder.append_raw(&[anchor]).unwrap();
            anchor = next.positive_greedy().unwrap();
            rows.push(next);
            continue;
        };
        let base = decoder.position.unwrap();
        let input = model.propose(decoder, anchor as usize, None);
        let width = ROWS.min(limit - rows.len());
        attempted += width - 1;
        decoder.draft_taps = Some(decoder.gpu.stream.alloc_zeros(width * FC_WIDTH).unwrap());
        let step = Step::checked(base, width).unwrap();
        let verified = decoder.forward_raw(step, &input[..width], true).unwrap();
        let before = rows.len();
        for row in verified {
            anchor = row.positive_greedy().unwrap();
            rows.push(row);
            if stops.contains(&anchor) || input.get(rows.len() - before) != Some(&(anchor as usize))
            {
                break;
            }
        }
        // The new anchor is an output, not committed input. All rejected
        // positions are beyond both frontiers and overwritten before use.
        decoder.position = Some(base + rows.len() - before);
        inject_prefix(model, decoder, base);
    }
    decoder.gpu.stream.synchronize().unwrap();
    let generation = start.elapsed();
    assert_eq!(decoder.position, Some(prompt.len() + rows.len() - 1));
    Run {
        rows,
        prefill,
        generation,
        rounds,
        attempted,
    }
}

const PLAN: (&str, &str) = (
    "chat-plan",
    "My parents are visiting for a rainy weekend. One loves art and one has limited mobility. Help me plan two relaxed days without assuming which city we live in.",
);
const EXPLAIN: (&str, &str) = (
    "chat-explain",
    "Why is it harder to hear someone across a busy restaurant than in a quiet room, even at the same distance? Explain to a curious twelve-year-old.",
);

fn retrieval_tasks() -> (String, String, String) {
    let invoices = (0..56)
        .map(|j| format!("Invoice {j} totals {} dollars.", j * 37 + 19))
        .collect::<Vec<_>>()
        .join(" ");
    let retrieve = format!(
        "Read these records. {invoices} List all invoice numbers above 1200 dollars with their corresponding totals, in descending order."
    );
    let records = (0..45)
        .map(|i| {
            format!(
                "Crate {}: {} units, bay {}.",
                101 + i,
                3 + ((i * 17) % 41),
                (i * 3) % 7
            )
        })
        .collect::<Vec<_>>()
        .join(" ");
    let crates = format!(
        "{records} Find all crates in bay 2. Give the crate numbers, individual quantities, and total. Show your calculation."
    );
    let roster = (0..62)
        .map(|i| {
            format!(
                "Team {} leads project P{} at site {}.",
                (i * 11) % 19,
                320 + i,
                (i * 7) % 5
            )
        })
        .collect::<Vec<_>>()
        .join(" ");
    let teams = format!(
        "{roster} Which teams have projects at both sites 1 and 3? Cite their project IDs. Use only the roster."
    );
    (retrieve, crates, teams)
}

#[test]
#[ignore = "requires resident CUDA, pinned target and DFlash"]
fn greedy_rounds() {
    let (target, vocab) =
        Checkpoint::verified(std::env::var_os("RIBN_GLIMMER_GGUF").unwrap()).unwrap();
    let mut decoder = Decoder::new(target, Placement::Resident).unwrap();
    let mut draft = Context::load(&decoder.gpu);
    draft.reset(&decoder.gpu);
    // Exercise SGEMM, grouped prefill, singleton and cached verification.
    for (n, model) in [(168, None), (224, Some(&mut draft))] {
        run(&mut decoder, model, &vec![42; n], &[], 6);
    }
    let (retrieve, crates, teams) = retrieval_tasks();
    let tasks = [
        (
            "count",
            "Write every integer from 1 through 200 in order, separated by commas.",
        ),
        (
            "code",
            "Implement a Rust iterator that traverses a binary tree in preorder without recursion. Provide code and a short explanation.",
        ),
        (
            "chat",
            "I have a balcony, a few pots, and an hour each week. How could I grow herbs for cooking? Give a concrete plan.",
        ),
        ("retrieve", retrieve.as_str()),
        PLAN,
        EXPLAIN,
        (
            "code-python",
            "Write a Python function to merge overlapping half-open intervals. Include type hints, a docstring and tests covering empty input and touching endpoints.",
        ),
        (
            "code-sql",
            "Given events(user_id, occurred_at, event_type), write PostgreSQL to find each user's longest streak of consecutive active calendar days. Explain ties and duplicate events.",
        ),
        ("retrieve-crates", crates.as_str()),
        ("retrieve-teams", teams.as_str()),
    ];
    for (reverse, (name, task)) in tasks
        .iter()
        .map(|t| (false, t))
        .chain(tasks.iter().rev().map(|t| (true, t)))
    {
        let prompt = vocab
            .prepare(
                &[("system", "Current date: 2026-12-26."), ("user", task)],
                Some("low"),
            )
            .unwrap();
        let mut measure = |spec: bool| {
            run(
                &mut decoder,
                spec.then_some(&mut draft),
                &prompt.ids,
                vocab.eos_token_ids(),
                LIMIT,
            )
        };
        let (normal, spec) = if reverse {
            let spec = measure(true);
            (measure(false), spec)
        } else {
            (measure(false), measure(true))
        };
        compare(name, reverse, prompt.ids.len(), normal, spec);
    }
}

// Run each arm with its own fixed resident weights, never converting a
// matrix inside a request. Keep the matched host rows for post-timing checks.
#[test]
#[ignore = "requires resident CUDA, pinned target and DFlash"]
fn packed_rounds() {
    let items = (0..48)
        .map(|i| {
            format!(
                "Bin {} holds {} bolts and {} nuts.",
                i + 11,
                (i * 37 + 13) % 87,
                (i * 19 + 7) % 51
            )
        })
        .collect::<Vec<_>>()
        .join(" ");
    let inventory = format!(
        "{items} Which bins have at least twice as many nuts as bolts? Include both counts, sorted by bin number."
    );
    let tasks = [
        PLAN,
        EXPLAIN,
        (
            "chat-move",
            "My friend is moving to a new city for work and is anxious about making friends. Draft a warm, practical message that doesn't sound like a list of tips.",
        ),
        (
            "chat-science",
            "How do migratory birds find their way back to familiar places? Describe the evidence for different mechanisms and where scientists still disagree.",
        ),
        (
            "code-js",
            "Create a JavaScript function that runs an array of async tasks with a concurrency limit and preserves their result order. Explain what happens if one rejects.",
        ),
        ("inventory", inventory.as_str()),
    ];
    compare_resident(&tasks);
}

#[test]
#[ignore = "requires resident CUDA, pinned target and DFlash"]
fn packed_holdouts() {
    compare_resident(&[
        (
            "chat-friend",
            "I keep putting off calling an old friend. How do I get past the awkwardness?",
        ),
        (
            "chat-bread",
            "Why does fresh bread go stale faster in the fridge?",
        ),
        (
            "code-go",
            "Write a Go function that reads a CSV file and reports duplicate email addresses with their original line numbers.",
        ),
        (
            "code-context",
            "Implement a Python context manager that atomically replaces a file and cleans up after exceptions.",
        ),
        (
            "classes",
            "Monday’s notice moved pottery to Room 8. Tuesday’s correction moved painting to Room 6. Wednesday’s update moved pottery to Room 3 but left sculpture in Room 8. Where should each class meet?",
        ),
        (
            "orders",
            "Order A17 shipped May 4 and arrived May 9. A71 arrived May 6. A17’s replacement shipped May 12 and arrived May 15. A19 was refunded May 13. How long did each A17 shipment take?",
        ),
    ]);
}

fn compare_resident(tasks: &[(&str, &str)]) {
    let path = std::env::var_os("RIBN_GLIMMER_GGUF").unwrap();
    let mut saved = BTreeMap::new();
    for (speculative, reverse) in [(false, false), (true, false), (true, true), (false, true)] {
        let (target, vocab) = Checkpoint::verified(&path).unwrap();
        let (mut decoder, mut draft) = if speculative {
            let (decoder, mut draft) = packed::pair(target);
            draft.reset(&decoder.gpu);
            (decoder, Some(draft))
        } else {
            (Decoder::new(target, Placement::Resident).unwrap(), None)
        };
        for n in [168, 224] {
            run(&mut decoder, draft.as_mut(), &vec![42; n], &[], 6);
        }
        for i in 0..tasks.len() {
            let (name, task) = tasks[if reverse { tasks.len() - 1 - i } else { i }];
            let prompt = vocab
                .prepare(
                    &[("system", "Current date: 2026-12-26."), ("user", task)],
                    Some("low"),
                )
                .unwrap();
            let result = run(
                &mut decoder,
                draft.as_mut(),
                &prompt.ids,
                vocab.eos_token_ids(),
                LIMIT,
            );
            // Save the ordinary arm on the forward pass, the speculative
            // arm on the reverse pass. Only one model pair fits at a time.
            if speculative == reverse {
                assert!(saved.insert(name, result).is_none());
            } else {
                let first = saved.remove(name).unwrap();
                let (normal, spec) = if reverse {
                    (result, first)
                } else {
                    (first, result)
                };
                compare(name, reverse, prompt.ids.len(), normal, spec);
            }
        }
    }
    assert!(saved.is_empty());
}

fn compare(name: &str, reverse: bool, prompt_len: usize, normal: Run, spec: Run) {
    assert_eq!(normal.rows.len(), spec.rows.len());
    let n = normal.rows.len() - 1;
    for (i, (a, b)) in normal.rows.into_iter().zip(spec.rows).enumerate() {
        let winners = (a.positive_greedy(), b.positive_greedy());
        let a = a.into_logits();
        let b = b.into_logits();
        assert!(
            a.iter().zip(&b).all(|(x, y)| x.to_bits() == y.to_bits()),
            "{name} row {i}"
        );
        let expected = Some(reference::greedy(&a) as u32);
        assert!(winners == (expected, expected), "{name} winner at row {i}");
    }
    eprintln!(
        "{name} reverse={reverse} prompt={} incremental={n} rounds={} committed_drafts={} attempted={} prefill={:?}/{:?} generation={:?}/{:?} speedup={:.3} total={:.3}",
        prompt_len,
        spec.rounds,
        n - spec.rounds,
        spec.attempted,
        normal.prefill,
        spec.prefill,
        normal.generation,
        spec.generation,
        normal.generation.as_secs_f64() / spec.generation.as_secs_f64(),
        (normal.prefill + normal.generation).as_secs_f64()
            / (spec.prefill + spec.generation).as_secs_f64()
    );
}
