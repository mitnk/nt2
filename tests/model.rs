//! Checks against the real weights. Run with `cargo test --release -- --ignored`.
//!
//! The model directory is `$NT2_MODEL`, or `~/models/neutrino-2`.

use std::{ops::ControlFlow, path::PathBuf};

use nt2::{
    chat::{ChatTokenizer, Effort},
    container::Container,
    cpu::CpuEngine,
    draft::DraftWeights,
    metal::{FEW, MetalEngine},
    session::{Request, Session},
};
use serde_json::json;

fn model_dir() -> PathBuf {
    std::env::var_os("NT2_MODEL").map_or_else(
        || std::env::home_dir().expect("home directory").join("models/neutrino-2"),
        PathBuf::from,
    )
}

fn open() -> (Container, ChatTokenizer) {
    let dir = model_dir();
    let container = Container::open(&dir.join("neutrino-2-mac.weights")).expect("weights");
    (container, ChatTokenizer::load(&dir).expect("tokenizer"))
}

fn open_draft() -> DraftWeights {
    let path = model_dir().join("../neutrino-2-draft/neutrino-2-draft-mac-v4.weights");
    DraftWeights::open(&path).expect("draft head")
}

/// Tokens that reach past the sliding window.
fn long_prompt(tokenizer: &ChatTokenizer, tokens: usize) -> Vec<u32> {
    let text: String =
        (0..tokens).map(|i| format!("Item {i} costs {} coins. ", i * 37 % 101)).collect();
    let mut ids = tokenizer.encode(&text).expect("encode");
    ids.truncate(tokens);
    ids
}

fn best(logits: &[f32]) -> usize {
    (0..logits.len()).max_by(|&a, &b| logits[a].total_cmp(&logits[b])).expect("logits")
}

fn mean_difference(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(a, b)| (a - b).abs()).sum::<f32>() / a.len() as f32
}

#[test]
#[ignore = "needs the model"]
fn metal_matches_the_cpu_reference() {
    let (container, tokenizer) = open();
    let messages = [json!({"role": "user", "content": "Name a prime number."})];
    let prompt = tokenizer.encode_chat(&messages, &[], Effort::None).expect("prompt");
    let mut cpu = CpuEngine::new(&container).expect("cpu engine");
    let mut metal = MetalEngine::new(&container, 256).expect("metal engine");
    let mut hidden = Vec::new();
    for &id in &prompt {
        hidden = cpu.step(id);
    }
    let mut expected = cpu.logits(&hidden);
    let mut actual = metal.forward(&prompt).expect("forward").to_vec();
    for _ in 0..4 {
        assert!(mean_difference(&expected, &actual) < 0.3);
        assert_eq!(best(&expected), best(&actual));
        let next = best(&expected) as u32;
        expected = cpu_logits(&mut cpu, next);
        actual = metal.forward(&[next]).expect("forward").to_vec();
    }
}

fn cpu_logits(engine: &mut CpuEngine, token: u32) -> Vec<f32> {
    let hidden = engine.step(token);
    engine.logits(&hidden)
}

#[test]
#[ignore = "needs the model"]
fn batches_and_restored_state_match_single_steps() {
    let (container, tokenizer) = open();
    let prompt = long_prompt(&tokenizer, 1400);
    let mut engine = MetalEngine::new(&container, 4096).expect("metal engine");
    engine.forward(&prompt[..1100]).expect("forward");
    let snapshot = engine.snapshot();
    let batched = engine.forward(&prompt[1100..]).expect("forward").to_vec();

    // Overwrite the ring caches far beyond their slack, then go back.
    engine.forward(&prompt).expect("forward");
    engine.restore(&snapshot);
    assert_eq!(engine.position(), 1100);
    let restored = engine.forward(&prompt[1100..]).expect("forward").to_vec();
    assert_eq!(batched, restored, "restoring must be exact");

    engine.restore(&snapshot);
    let mut single = Vec::new();
    for &id in &prompt[1100..] {
        single = engine.forward(&[id]).expect("forward").to_vec();
    }
    assert_eq!(best(&batched), best(&single));
    assert!(mean_difference(&batched, &single) < 0.4);
}

#[test]
#[ignore = "needs the model"]
fn sessions_reuse_earlier_prompts() {
    let (container, tokenizer) = open();
    let engine = MetalEngine::new(&container, 2048).expect("metal engine");
    let mut session = Session::new(engine, &tokenizer).expect("session");
    let mut run = |prompt: &[u32]| {
        let request = Request {
            prompt: prompt.to_vec(),
            max_new: 12,
            temperature: 0.0,
            top_p: 1.0,
            seed: None,
            thinking_budget: 100,
            has_tools: false,
        };
        let mut tokens = Vec::new();
        let stats = session
            .generate(&request, |token, _| {
                tokens.push(token);
                ControlFlow::Continue(())
            })
            .expect("generate");
        (tokens, stats.cached_tokens)
    };
    let start = long_prompt(&tokenizer, 200);
    let other =
        tokenizer.encode(" Forget the list. What is the capital of France?").expect("encode");
    let prompt = [start.as_slice(), &other].concat();
    let (first, cached) = run(&start);
    assert_eq!(cached, 0);
    let (again, cached) = run(&start);
    assert_eq!((&again, cached), (&first, 200));
    // A different continuation of the same prefix starts from the prompt's end.
    let (extended, cached) = run(&prompt);
    assert_eq!(cached, 200);
    // An unrelated prompt replaces the state, after which a fresh run must agree.
    assert_eq!(run(&start[50..150]).1, 0);
    let (fresh, cached) = run(&prompt);
    assert_eq!(cached, 0);
    assert_eq!(fresh[0], extended[0]);
}

/// Every row count must reproduce single steps bit for bit, also after dropped tokens; otherwise
/// speculative decoding would change the output.
#[test]
#[ignore = "needs the model"]
fn verified_tokens_match_single_steps_exactly() {
    let (container, tokenizer) = open();
    let prompt = long_prompt(&tokenizer, 1100);
    let mut engine = MetalEngine::new(&container, 2048).expect("metal engine");
    // A short context, and one that is about to fill the sliding window.
    for start in [3, 1010] {
        let rest = &prompt[start..];
        engine.reset();
        engine.forward(&prompt[..start]).expect("forward");
        let state = engine.snapshot();
        let mut single = Vec::new();
        for &id in &rest[..20] {
            single.push(engine.forward(&[id]).expect("forward").to_vec());
        }
        engine.restore(&state);
        let mut at = 0;
        for rows in 1..=FEW {
            // Wrong tokens at the end, which are then dropped.
            let kept = rows.div_ceil(2);
            let mut tokens = rest[at..at + kept].to_vec();
            tokens.resize(rows, 1234);
            let logits = engine.verify(&tokens).expect("verify");
            for (i, row) in logits.chunks_exact(single[0].len()).take(kept).enumerate() {
                let difference = mean_difference(row, &single[at + i]);
                let position = start + at + i;
                assert!(row == single[at + i], "{rows} rows at {position} are off by {difference}");
            }
            engine.rewind(rows - kept);
            at += kept;
        }
    }
}

/// The draft head must not change any answer, greedy or sampled.
#[test]
#[ignore = "needs the model and the draft head"]
fn drafting_does_not_change_the_output() {
    let (container, tokenizer) = open();
    let weights = open_draft();
    let mut answers = Vec::new();
    for draft in [false, true] {
        let mut engine = MetalEngine::new(&container, 2048).expect("metal engine");
        if draft {
            engine.attach_draft(&weights).expect("draft head");
        }
        let mut session = Session::new(engine, &tokenizer).expect("session");
        let mut tokens = Vec::new();
        let (mut guessed, mut accepted) = (0, 0);
        for (text, temperature) in [
            ("Write a Python class for an LRU cache.", 0.0),
            ("Write a story about a lighthouse keeper.", 0.0),
            // Returns to the first prompt, and with it to a snapshot of the draft head.
            ("Write a story about a lighthouse keeper.", 0.6),
        ] {
            let messages = [json!({"role": "user", "content": text})];
            let request = Request {
                prompt: tokenizer.encode_chat(&messages, &[], Effort::Low).expect("prompt"),
                max_new: 150,
                temperature,
                top_p: 0.95,
                seed: Some(5),
                thinking_budget: 60, // also covers the forced end of thinking
                has_tools: false,
            };
            let stats = session
                .generate(&request, |token, _| {
                    tokens.push(token);
                    ControlFlow::Continue(())
                })
                .expect("generate");
            guessed += stats.guessed_tokens;
            accepted += stats.accepted_tokens;
        }
        // A head that lost track of the context would hardly guess anything right.
        assert!(!draft || accepted * 5 > guessed * 2, "{accepted} of {guessed} guesses right");
        answers.push(tokens);
    }
    assert_eq!(answers[0], answers[1]);
}

/// Guesses, probabilities and confidences of the official runtime, version 0.3.28.
#[test]
#[ignore = "needs the model and the draft head"]
fn guesses_match_the_official_runtime() {
    let (container, _) = open();
    let mut engine = MetalEngine::new(&container, 2048).expect("metal engine");
    let weights = open_draft();
    engine.attach_draft(&weights).expect("draft head");
    let cases = [
        (
            &[200_002][..],
            12,
            [
                (198, 0.099f32, 0.547f32),
                (12, 0.265, 0.697),
                (68_014, 0.149, 0.732),
                (12, 0.221, 0.729),
                (68_014, 0.184, 0.749),
            ],
        ),
        (
            &[200_002, 200_004][..],
            198,
            [
                (12, 0.161, 0.642),
                (220, 0.298, 0.693),
                (16, 0.241, 0.586),
                (13, 0.398, 0.677),
                (16, 0.165, 0.628),
            ],
        ),
    ];
    for (prompt, mut last, expected) in cases {
        engine.reset();
        engine.forward(prompt).expect("forward");
        for (depth, (token, probability, confidence)) in expected.into_iter().enumerate() {
            let guess = engine.guess(last, depth).expect("guess");
            assert_eq!(guess.token, token, "guess {depth} after {prompt:?}");
            assert!((guess.probability - probability).abs() < 0.02, "{guess:?}, not {probability}");
            assert!((guess.confidence - confidence).abs() < 0.02, "{guess:?}, not {confidence}");
            last = token;
        }
    }
}
