//! Guesses of what comes next, for the model to check several tokens at once.
//!
//! To write a token, a processor reads all the weights of the model again, and waits for the memory
//! more than it computes. Checking three guesses takes it a third longer than writing one token. A wrong guess only costs time: the tokens are those the model would have chosen anyway.

use std::collections::HashMap;

/// The longest run of tokens looked for.
const LONGEST: usize = 4;

/// Guesses that what followed the last tokens before, in the prompt or in the answer, follows them
/// again: names, figures, code and quotes come back often.
pub(crate) struct Lookup {
    tokens: Vec<u32>,
    /// Where each run of 1 to `LONGEST` tokens last ended, but for the runs that end the text.
    ends: [HashMap<[u32; LONGEST], usize>; LONGEST],
    /// Tokens that were right lately, after a run of each length, and those that were looked at.
    record: [(f32, f32); LONGEST],
}

/// How long a check of so many guesses takes, next to writing one token: measured on a processor
/// with AVX-512 and AMX. Numbers, and not the time it takes at the moment, for the same request to
/// go through the same steps each time.
const COSTS: [(usize, f32); 5] = [(3, 1.35), (5, 1.7), (7, 2.1), (15, 2.6), (31, 3.8)];

/// The number of guesses that writes fastest, if each is right with this probability.
fn worth(right: f32, most: usize) -> usize {
    let mut best = (0, 1.);
    for (count, cost) in COSTS {
        let count = count.min(most);
        // A guess is only of use if all those before are right.
        let tokens: f32 = (0..=count as i32).map(|n| right.powi(n)).sum();
        if tokens / cost > best.1 {
            best = (count, tokens / cost);
        }
    }
    best.0
}

fn run(tokens: &[u32], end: usize, len: usize) -> Option<[u32; LONGEST]> {
    let mut run = [u32::MAX; LONGEST];
    run[..len].copy_from_slice(&tokens[end.checked_sub(len)?..end]);
    Some(run)
}

/// Guesses, and the length of the run they come from.
#[derive(Default)]
pub(crate) struct Guess {
    pub tokens: Vec<u32>,
    len: usize,
}

impl Lookup {
    pub fn new(tokens: &[u32]) -> Lookup {
        let mut lookup = Lookup {
            tokens: vec![],
            ends: Default::default(),
            record: [0.3, 0.5, 0.7, 0.8].map(|right| (4. * right, 4.)),
        };
        lookup.extend(tokens);
        lookup
    }

    pub fn tokens(&self) -> &[u32] {
        &self.tokens
    }

    pub fn extend(&mut self, tokens: &[u32]) {
        for token in tokens {
            // The runs that ended the text do not any more.
            let end = self.tokens.len();
            for (len, ends) in (1..).zip(&mut self.ends) {
                if let Some(run) = run(&self.tokens, end, len) {
                    ends.insert(run, end);
                }
            }
            self.tokens.push(*token);
        }
    }

    /// At most `most` tokens, as many as it pays to check: none if they are often wrong.
    pub fn guess(&self, most: usize) -> Guess {
        let found = (1..=LONGEST).rev().find_map(|len| {
            let run = run(&self.tokens, self.tokens.len(), len)?;
            Some((len, *self.ends[len - 1].get(&run)?))
        });
        let Some((len, start)) = found else { return Guess::default() };
        let (right, seen) = self.record[len - 1];
        // Past the end, what is guessed goes on the same way.
        let next = self.tokens[start..].iter().cycle();
        Guess { tokens: next.take(worth(right / seen, most)).copied().collect(), len }
    }

    /// Learns how many tokens of a guess were right.
    pub fn learn(&mut self, guess: &Guess, right: usize) {
        if !guess.tokens.is_empty() {
            let wrong = (right < guess.tokens.len()) as usize;
            let record = &mut self.record[guess.len - 1];
            record.0 = 0.9 * record.0 + right as f32;
            record.1 = 0.9 * record.1 + (right + wrong) as f32;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn follows_the_longest_run_then_the_latest() {
        let mut lookup = Lookup::new(&[1, 2, 3, 4, 5, 9, 2, 3, 7, 7, 8, 1, 2, 3]);
        // `1, 2, 3` was at the start, `2, 3` alone more lately.
        assert_eq!(lookup.guess(3).tokens, [4, 5, 9]);
        lookup.extend(&[4, 6, 2, 3]);
        assert_eq!(lookup.guess(2).tokens, [4, 6]);
        assert!(lookup.guess(0).tokens.is_empty());
        assert_eq!(Lookup::new(&[5, 8, 9, 8, 9]).guess(3).tokens, [8, 9, 8]);
        lookup.extend(&[100]);
        assert!(lookup.guess(7).tokens.is_empty());
        assert!(Lookup::new(&[]).guess(7).tokens.is_empty());
    }

    #[test]
    fn stops_when_wrong_too_often() {
        let mut lookup = Lookup::new(&[1, 2, 3, 4, 5, 1, 2, 3]);
        for _ in 0..20 {
            let guess = lookup.guess(4);
            lookup.learn(&guess, 0);
        }
        assert!(lookup.guess(4).tokens.is_empty());
        // Not judged by the others.
        lookup.extend(&[4, 5]);
        assert_eq!(lookup.guess(3).tokens, [1, 2, 3]);
    }

    #[test]
    fn guesses_more_when_it_is_right() {
        assert_eq!([0., 0.2, 0.5, 0.9, 1.].map(|right| worth(right, 31)), [0, 0, 3, 15, 31]);
        assert_eq!([0, 2, 6, 31].map(|most| worth(1., most)), [0, 2, 5, 31]);
        let mut lookup = Lookup::new(&[1, 2, 3, 4, 5, 6, 1, 2, 3]);
        let first = lookup.guess(31);
        for _ in 0..5 {
            lookup.learn(&first, first.tokens.len());
        }
        assert!(lookup.guess(31).tokens.len() > first.tokens.len());
    }
}
