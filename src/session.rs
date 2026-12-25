//! Text generation on one engine: prompt reuse between turns, sampling and thinking limits.

use std::{ops::ControlFlow, time::Instant};

use anyhow::{Result, ensure};
use fastrand::Rng;

use crate::{
    chat::{ChatTokenizer, Control},
    metal::{MetalEngine, Snapshot},
    speculate,
};

/// Prompt ends kept for reuse. Each costs up to 170 MB of memory.
const SNAPSHOTS: usize = 2;
/// Text the model reads when its thinking is cut short, as in the official runtime.
const WRAP_UP: &str = "\n\nTime to summarize and give the final answer.";

#[derive(Debug, Clone)]
pub struct Request {
    pub prompt: Vec<u32>,
    pub max_new: usize,
    /// Zero selects the most likely token.
    pub temperature: f32,
    pub top_p: f32,
    pub seed: Option<u64>,
    /// Thinking tokens before the model is made to answer; zero prevents thinking.
    pub thinking_budget: usize,
    /// After cut thinking, lets the model choose between a tool call and an answer.
    pub has_tools: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Finish {
    /// The model ended its turn, or the caller stopped it.
    Stop,
    /// `max_new` or the context size was reached.
    Length,
}

#[derive(Debug, Clone, Copy)]
pub struct Stats {
    pub finish: Finish,
    pub prompt_tokens: usize,
    /// Prompt tokens that did not have to be evaluated again.
    pub cached_tokens: usize,
    pub new_tokens: usize,
    pub prompt_seconds: f64,
    pub decode_seconds: f64,
    /// Tokens guessed by the draft head and checked by the model, and how many were right.
    pub guessed_tokens: usize,
    pub accepted_tokens: usize,
}

/// Guessed tokens the engine has already evaluated. They are only a cache of logits: sampling
/// goes on as if they did not exist, and a guess counts if it is the token that was sampled.
#[derive(Default)]
struct Lookahead {
    guesses: Vec<u32>,
    /// Guesses used so far.
    used: usize,
}

struct Checkpoint {
    tokens: usize,
    logits: Vec<f32>,
    state: Snapshot,
}

pub struct Session<'a> {
    engine: MetalEngine<'a>,
    /// Tokens evaluated so far.
    tokens: Vec<u32>,
    /// Earlier prompt ends on the current token sequence, oldest first.
    checkpoints: Vec<Checkpoint>,
    control: Control,
    wrap_up: Vec<u32>,
    lookahead: Lookahead,
}

impl<'a> Session<'a> {
    pub fn new(engine: MetalEngine<'a>, tokenizer: &ChatTokenizer) -> Result<Self> {
        Ok(Self {
            engine,
            tokens: Vec::new(),
            checkpoints: Vec::new(),
            control: tokenizer.control(),
            wrap_up: tokenizer.encode(WRAP_UP)?,
            lookahead: Lookahead::default(),
        })
    }

    pub fn engine(&self) -> &MetalEngine<'a> {
        &self.engine
    }

    /// Evaluates `prompt`, reusing the longest known prefix. Returns its logits and that length.
    fn evaluate(&mut self, prompt: &[u32]) -> Result<(Vec<f32>, usize)> {
        let common = self.tokens.iter().zip(prompt).take_while(|(a, b)| a == b).count();
        self.checkpoints.retain(|c| c.tokens <= common);
        if common == self.tokens.len() && common < prompt.len() {
            // The prompt simply continues what was evaluated.
        } else if let Some(checkpoint) = self.checkpoints.last() {
            self.engine.restore(&checkpoint.state);
            self.tokens.truncate(checkpoint.tokens);
            if checkpoint.tokens == prompt.len() {
                return Ok((checkpoint.logits.clone(), prompt.len()));
            }
        } else {
            self.engine.reset();
            self.tokens.clear();
        }
        let cached = self.tokens.len();
        let logits = self.advance(&prompt[cached..])?;
        if self.checkpoints.len() == SNAPSHOTS {
            self.checkpoints.remove(0);
        }
        let state = self.engine.snapshot();
        self.checkpoints.push(Checkpoint { tokens: prompt.len(), logits: logits.clone(), state });
        Ok((logits, cached))
    }

    fn advance(&mut self, tokens: &[u32]) -> Result<Vec<f32>> {
        match self.engine.forward(tokens) {
            Ok(logits) => {
                self.tokens.extend_from_slice(tokens);
                Ok(logits.to_vec())
            }
            Err(error) => Err(self.forget(error)),
        }
    }

    /// After an error the state may be half updated.
    fn forget(&mut self, error: anyhow::Error) -> anyhow::Error {
        self.engine.reset();
        self.tokens.clear();
        self.checkpoints.clear();
        self.lookahead = Lookahead::default();
        error
    }

    /// Appends a generated token; `limit` is the number of tokens that may follow it. Returns the
    /// engine's logits row for the next token.
    fn step(&mut self, token: u32, limit: usize, stats: &mut Stats) -> Result<usize> {
        let ahead = &mut self.lookahead;
        if ahead.guesses.get(ahead.used) == Some(&token) {
            ahead.used += 1;
            stats.accepted_tokens += 1;
            self.tokens.push(token);
            return Ok(ahead.used);
        }
        self.drop_lookahead();
        self.tokens.push(token);
        match self.look_ahead(token, limit) {
            Ok(guesses) => {
                stats.guessed_tokens += guesses.len();
                self.lookahead = Lookahead { guesses, used: 0 };
                Ok(0)
            }
            Err(error) => Err(self.forget(error)),
        }
    }

    /// Evaluates `token`, the last of `self.tokens`, and the guesses that seem worth it.
    fn look_ahead(&mut self, token: u32, limit: usize) -> Result<Vec<u32>> {
        let mut guesses = Vec::new();
        if self.engine.has_draft() {
            let room = self.engine.max_context() - self.engine.position();
            let limit = limit.min(room.saturating_sub(1));
            guesses = speculate::repetition(&self.tokens, limit).to_vec();
            if guesses.is_empty() {
                let (engine, mut last) = (&mut self.engine, token);
                guesses = speculate::plan(limit, |depth| {
                    let guess = engine.guess(last, depth)?;
                    last = guess.token;
                    anyhow::Ok((guess.token, f64::from(guess.confidence)))
                })?;
            }
        }
        self.engine.verify(&[&[token], guesses.as_slice()].concat())?;
        Ok(guesses)
    }

    /// Takes guesses that were not sampled back out of the engine.
    fn drop_lookahead(&mut self) {
        let Lookahead { guesses, used } = std::mem::take(&mut self.lookahead);
        if !guesses.is_empty() {
            self.engine.rewind(guesses.len() - used);
        }
    }

    /// Generates until the turn ends, a limit is hit or `on_token` breaks. The second argument of
    /// `on_token` is false for wrap-up text that was put in the model's mouth.
    pub fn generate(
        &mut self,
        request: &Request,
        mut on_token: impl FnMut(u32, bool) -> ControlFlow<()>,
    ) -> Result<Stats> {
        let context = self.engine.max_context();
        ensure!(!request.prompt.is_empty(), "the prompt is empty");
        ensure!(
            request.prompt.len() < context,
            "the prompt has {} tokens, but the context holds {context}",
            request.prompt.len()
        );
        let start = Instant::now();
        let (prompt_logits, cached_tokens) = self.evaluate(&request.prompt)?;
        let prompt_seconds = start.elapsed().as_secs_f64();
        let start = Instant::now();
        let mut rng = request.seed.map_or_else(Rng::new, Rng::with_seed);
        let mut thinking = ThinkingLimit::new(request.thinking_budget);
        let mut forced: Vec<u32> = Vec::new();
        let mut hidden = 0usize;
        let limit = request.max_new.min(context - request.prompt.len());
        let mut stats = Stats {
            finish: Finish::Length,
            prompt_tokens: request.prompt.len(),
            cached_tokens,
            new_tokens: 0,
            prompt_seconds,
            decode_seconds: 0.0,
            guessed_tokens: 0,
            accepted_tokens: 0,
        };
        // Logits row of the engine, once it has evaluated a token after the prompt.
        let mut row = None;
        // Thinking starts with a special token.
        let banned = (request.thinking_budget == 0).then_some(self.control.thinking);
        while stats.new_tokens < limit {
            let (token, visible) = match forced.pop() {
                Some(token) => {
                    let visible = hidden == 0;
                    hidden = hidden.saturating_sub(1);
                    (token, visible)
                }
                None => {
                    let logits =
                        row.map_or(prompt_logits.as_slice(), |row| self.engine.logits(row));
                    (sample(logits, banned, request.temperature, request.top_p, &mut rng), true)
                }
            };
            stats.new_tokens += 1;
            if token == self.control.end_sampling {
                stats.finish = Finish::Stop;
                break;
            }
            if on_token(token, visible).is_break() {
                stats.finish = Finish::Stop;
                break;
            }
            if forced.is_empty() && thinking.exceeded(token, &self.control) {
                // In reverse, because tokens are popped from the end.
                if !request.has_tools {
                    forced.push(self.control.text);
                }
                forced.extend([self.control.model, self.control.end_message]);
                forced.extend(self.wrap_up.iter().rev());
                hidden = self.wrap_up.len();
            }
            if stats.new_tokens < limit {
                let left = limit - stats.new_tokens - 1;
                row = Some(self.step(token, left, &mut stats)?);
            }
        }
        self.drop_lookahead();
        stats.decode_seconds = start.elapsed().as_secs_f64();
        Ok(stats)
    }
}

/// Watches for thinking that runs over budget or repeats itself.
struct ThinkingLimit {
    budget: usize,
    /// Tokens of the open thinking message.
    current: Option<Vec<u32>>,
    /// Thinking tokens over the whole turn.
    used: usize,
    done: bool,
}

impl ThinkingLimit {
    const GRAM: usize = 8;
    const WINDOW: usize = 128;

    fn new(budget: usize) -> Self {
        Self { budget, current: None, used: 0, done: false }
    }

    /// Records `token`; true, at most once, when thinking must be ended.
    fn exceeded(&mut self, token: u32, control: &Control) -> bool {
        if self.done {
            return false;
        }
        if token == control.thinking {
            self.current = Some(Vec::new());
        } else if token == control.end_message {
            self.current = None;
        } else if let Some(tokens) = &mut self.current {
            tokens.push(token);
            self.used += 1;
        }
        self.done = self
            .current
            .as_ref()
            .is_some_and(|tokens| self.used >= self.budget || Self::repeats(tokens));
        self.done
    }

    /// True when the last 8 tokens occurred at least four times in the recent past.
    fn repeats(tokens: &[u32]) -> bool {
        let recent = &tokens[tokens.len().saturating_sub(Self::WINDOW)..];
        if recent.len() < 32 {
            return false;
        }
        let last = &recent[recent.len() - Self::GRAM..];
        recent.windows(Self::GRAM).filter(|gram| *gram == last).count() >= 4
    }
}

/// Largest value, written so that the compiler can vectorise it.
fn maximum(values: &[f32]) -> f32 {
    let larger = |a: f32, b: f32| if b > a { b } else { a };
    let (blocks, rest) = values.as_chunks::<32>();
    let mut max = [f32::NEG_INFINITY; 32];
    for block in blocks {
        for (m, &x) in max.iter_mut().zip(block) {
            *m = larger(*m, x);
        }
    }
    max.iter().chain(rest).copied().fold(f32::NEG_INFINITY, larger)
}

/// Draws from the smallest set of tokens holding `top_p` of the probability, except `banned`.
fn sample(logits: &[f32], banned: Option<u32>, temperature: f32, top_p: f32, rng: &mut Rng) -> u32 {
    let mut max = maximum(logits);
    let owned;
    let mut logits = logits;
    if let Some(banned) = banned.filter(|&token| logits[token as usize] >= max - 18.0 * temperature)
    {
        let mut copy = logits.to_vec();
        copy[banned as usize] = f32::NEG_INFINITY;
        max = maximum(&copy);
        owned = copy;
        logits = &owned;
    }
    if temperature <= 1e-5 {
        return logits.iter().position(|&x| x == max).unwrap_or(0) as u32;
    }
    // Everything below e^-18 of the best token is negligible.
    let floor = max - 18.0 * temperature;
    let mut candidates: Vec<(u32, f64)> = (0..)
        .zip(logits)
        .filter(|(_, x)| **x >= floor)
        .map(|(i, &x)| (i, f64::from((x - max) / temperature).exp()))
        .collect();
    candidates.sort_by(|a, b| b.1.total_cmp(&a.1));
    let total: f64 = candidates.iter().map(|c| c.1).sum();
    let mut kept = 0.0;
    let count = candidates
        .iter()
        .take_while(|c| {
            let keep = kept < f64::from(top_p) * total;
            kept += if keep { c.1 } else { 0.0 };
            keep
        })
        .count()
        .max(1);
    let mut target = rng.f64() * kept;
    for &(token, weight) in &candidates[..count] {
        target -= weight;
        if target < 0.0 {
            return token;
        }
    }
    candidates[count - 1].0
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;

    use super::*;

    const CONTROL: Control =
        Control { model: 1, text: 2, thinking: 3, tool_call: 4, end_message: 5, end_sampling: 6 };

    #[test]
    fn sampling_respects_temperature_and_nucleus() {
        let logits = [0.0, 2.0, 1.9, -9.0];
        let mut rng = Rng::with_seed(7);
        assert_eq!(sample(&logits, None, 0.0, 1.0, &mut rng), 1);
        assert!((0..200).all(|_| sample(&logits, None, 1.0, 0.4, &mut rng) == 1));
        let mut counts = HashMap::new();
        for _ in 0..4000 {
            *counts.entry(sample(&logits, None, 1.0, 1.0, &mut rng)).or_insert(0) += 1;
        }
        assert_eq!(sample(&logits, Some(1), 0.0, 1.0, &mut rng), 2);
        assert!((0..200).all(|_| sample(&logits, Some(1), 1.0, 1.0, &mut rng) != 1));
        let ratio = f64::from(counts[&2]) / f64::from(counts[&1]);
        assert!((ratio - (-0.1f64).exp()).abs() < 0.12, "{ratio}");
    }

    #[test]
    fn thinking_stops_at_the_budget_once() {
        let mut limit = ThinkingLimit::new(3);
        let hits: Vec<bool> = [3, 10, 11, 12, 13].map(|t| limit.exceeded(t, &CONTROL)).to_vec();
        assert_eq!(hits, [false, false, false, true, false]);
        let mut limit = ThinkingLimit::new(3);
        assert!(![3, 10, 5, 1, 2, 10, 11, 12, 13].iter().any(|&t| limit.exceeded(t, &CONTROL)));
    }

    #[test]
    fn thinking_stops_when_it_loops() {
        let mut limit = ThinkingLimit::new(10_000);
        limit.exceeded(3, &CONTROL);
        assert!(!(0..500).any(|i| limit.exceeded(100 + i, &CONTROL)));
        assert!((0..60).any(|i| limit.exceeded(1000 + i % 10, &CONTROL)));
    }
}
