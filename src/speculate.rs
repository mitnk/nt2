//! Decides which tokens are worth checking together with the next one.
//!
//! The numbers here were chosen by replaying recorded guesses for ten prompts, greedy and sampled.

use crate::metal::FEW;

/// Milliseconds to evaluate 1 to [`FEW`] rows, and to make a guess, on an M5 Pro. Only their
/// ratios matter.
const VERIFY_MS: [f64; FEW] = [12.6, 16.3, 19.2, 21.9, 25.3, 28.1, 32.7, 37.5];
const GUESS_MS: f64 = 1.1;
/// How sure the next guess will be, relative to the last one.
const NEXT_CONFIDENCE: f64 = 0.9;
/// Repeated tokens that make it likely that the text goes on as it did before.
const REPEATED: usize = 8;

/// Expected tokens per millisecond when checking `count` guesses, whose chances of being reached
/// and right are in `reach`, after making `made` guesses.
fn speed(reach: &[f64], count: usize, made: usize) -> f64 {
    let tokens = 1.0 + reach[..count].iter().sum::<f64>();
    tokens / (VERIFY_MS[count] + made as f64 * GUESS_MS)
}

/// The best number of guesses to check, and its speed.
fn best(reach: &[f64]) -> (usize, f64) {
    (0..=reach.len())
        .map(|count| (count, speed(reach, count, reach.len())))
        .fold((0, 0.0), |best, option| if option.1 > best.1 { option } else { best })
}

/// Calls `guess`, which returns a token and its confidence, for as long as that is expected to
/// pay off. Returns the tokens worth checking, at most `limit`.
pub fn plan<E>(
    limit: usize,
    mut guess: impl FnMut(usize) -> Result<(u32, f64), E>,
) -> Result<Vec<u32>, E> {
    let limit = limit.min(FEW - 1);
    let (mut tokens, mut reach) = (Vec::new(), Vec::<f64>::new());
    while tokens.len() < limit {
        let (token, confidence) = guess(tokens.len())?;
        tokens.push(token);
        // The draft head is too sure of itself.
        let chance = confidence.powf(1.5);
        let reached = reach.last().unwrap_or(&1.0) * chance;
        reach.push(reached);
        // Another guess must promise to beat what is there already.
        let now = best(&reach).1;
        reach.push(reached * chance * NEXT_CONFIDENCE);
        let hoped = best(&reach).1;
        reach.pop();
        if hoped <= now {
            break;
        }
    }
    tokens.truncate(best(&reach).0);
    Ok(tokens)
}

/// What followed the last time the latest tokens occurred in `tokens`, if they did: at most
/// `limit` tokens. This finds quoted and copied text without asking the draft head.
pub fn repetition(tokens: &[u32], limit: usize) -> &[u32] {
    let Some(start) = tokens.len().checked_sub(REPEATED) else { return &[] };
    let (last, limit) = (&tokens[start..], limit.min(FEW - 1));
    let found = (0..start).rev().find(|&at| &tokens[at..at + REPEATED] == last);
    found.map_or(&[], |at| {
        let next = at + REPEATED;
        &tokens[next..tokens.len().min(next + limit)]
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn planned(limit: usize, confidence: f64) -> usize {
        plan(limit, |i| Ok::<_, ()>((i as u32, confidence))).unwrap().len()
    }

    #[test]
    fn confidence_decides_the_length() {
        assert!(planned(100, 1.0) >= 5);
        assert_eq!(planned(2, 1.0), 2);
        assert_eq!(planned(100, 0.1), 0);
        assert_eq!(planned(0, 1.0), 0);
        assert!((1..5).contains(&planned(100, 0.8)));
    }

    #[test]
    fn repetition_continues_the_latest_match() {
        let phrase = [1, 2, 3, 4, 5, 6, 7, 8];
        let text = [&phrase[..], &[20, 21], &phrase, &[30, 31, 32], &phrase].concat();
        assert_eq!(repetition(&text, 2), [30, 31]);
        assert_eq!(repetition(&text, 100), [30, 31, 32, 1, 2, 3, 4]);
        assert!(repetition(&phrase, 5).is_empty());
        assert!(repetition(&phrase[..3], 5).is_empty());
        // Overlapping matches end where the text ends.
        assert_eq!(repetition(&[7; 9], 5), [7]);
    }
}
