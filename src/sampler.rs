//! The choice of a token out of the scores of all.

use serde::{Deserialize, Serialize};

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Sampling {
    /// 0 takes the best token each time.
    pub temperature: f32,
    /// Choose among this many of the best tokens. 0 is all of them.
    pub top_k: usize,
    /// Choose among the best tokens that together have this probability.
    pub top_p: f32,
    /// Leave out the tokens less probable than this part of the best one.
    pub min_p: f32,
    /// Divides the scores of the tokens seen lately. 1 changes nothing.
    pub repeat_penalty: f32,
    /// How many tokens are lately.
    pub repeat_last: usize,
    pub seed: u64,
}

impl Default for Sampling {
    fn default() -> Self {
        Sampling {
            temperature: 0.,
            top_k: 0,
            top_p: 1.,
            min_p: 0.,
            repeat_penalty: 1.,
            repeat_last: 64,
            seed: 0,
        }
    }
}

pub struct Sampler {
    options: Sampling,
    random: u64,
}

impl Sampler {
    pub fn new(options: &Sampling) -> Sampler {
        Sampler { options: options.clone(), random: options.seed }
    }

    /// Between 0 and 1, which it never is (SplitMix64).
    fn uniform(&mut self) -> f32 {
        self.random = self.random.wrapping_add(0x9e3779b97f4a7c15);
        let mut z = self.random;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
        ((z ^ (z >> 31)) >> 41) as f32 / (1u32 << 23) as f32
    }

    /// The next token after `seen`. A score of minus infinity forbids its token. `None` if all are.
    pub fn sample(&mut self, scores: &mut [f32], seen: &[u32]) -> Option<u32> {
        let Sampling { temperature, top_k, top_p, min_p, repeat_penalty, repeat_last, .. } =
            self.options;
        if repeat_penalty != 1. {
            let mut lately = seen[seen.len().saturating_sub(repeat_last)..].to_vec();
            lately.sort_unstable();
            lately.dedup();
            for token in lately {
                let Some(score) = scores.get_mut(token as usize) else { continue };
                *score =
                    if *score > 0. { *score / repeat_penalty } else { *score * repeat_penalty };
            }
        }
        let best = (0..scores.len())
            .filter(|t| scores[*t] > f32::NEG_INFINITY)
            .reduce(|a, b| if scores[b] > scores[a] { b } else { a })?;
        if temperature <= 0. {
            return Some(best as u32);
        }
        // Relative to the best token: no exponential overflows.
        let top = scores[best];
        let mut tokens: Vec<(u32, f32)> = scores
            .iter()
            .enumerate()
            .filter(|(_, s)| **s > f32::NEG_INFINITY)
            .map(|(t, s)| (t as u32, ((s - top) / temperature).exp()))
            .filter(|(_, p)| *p >= min_p && *p > 0.)
            .collect();
        let by_probability =
            |a: &(u32, f32), b: &(u32, f32)| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0));
        if top_k > 0 && top_k < tokens.len() {
            tokens.select_nth_unstable_by(top_k, by_probability);
            tokens.truncate(top_k);
        }
        let mut total: f32 = tokens.iter().map(|t| t.1).sum();
        if top_p < 1. {
            tokens.sort_unstable_by(by_probability);
            let mut sum = 0.;
            let keep = tokens.iter().take_while(|t| {
                let before = sum;
                sum += t.1;
                before < top_p * total
            });
            let keep = keep.count().max(1);
            tokens.truncate(keep);
            total = tokens.iter().map(|t| t.1).sum();
        }
        let mut left = self.uniform() * total;
        for (token, p) in &tokens {
            left -= p;
            if left < 0. {
                return Some(*token);
            }
        }
        // Only a rounding brings here.
        Some(best as u32)
    }
}

#[cfg(test)]
mod tests {
    use std::f32::consts::LN_2;

    use super::*;

    fn frequencies(options: Sampling, scores: &[f32], seen: &[u32]) -> Vec<f32> {
        let mut sampler = Sampler::new(&options);
        let mut count = vec![0f32; scores.len()];
        for _ in 0..20_000 {
            count[sampler.sample(&mut scores.to_vec(), seen).unwrap() as usize] += 1. / 20_000.;
        }
        count
    }

    fn close(a: &[f32], b: &[f32]) {
        assert!(a.iter().zip(b).all(|(a, b)| (a - b).abs() < 0.015), "{a:?} {b:?}");
    }

    const HALVES: [f32; 4] = [0., LN_2, -LN_2, f32::NEG_INFINITY];

    #[test]
    fn follows_the_probabilities() {
        let hot = Sampling { temperature: 1., ..Default::default() };
        close(&frequencies(hot.clone(), &HALVES, &[]), &[2. / 7., 4. / 7., 1. / 7., 0.]);
        let cut = |s: Sampling| frequencies(s, &HALVES, &[]);
        let two = [1. / 3., 2. / 3., 0., 0.];
        close(&cut(Sampling { top_k: 2, ..hot.clone() }), &two);
        close(&cut(Sampling { top_p: 0.8, ..hot.clone() }), &two);
        close(&cut(Sampling { min_p: 0.4, ..hot.clone() }), &two);
        close(&cut(Sampling { top_p: 0.1, ..hot.clone() }), &[0., 1., 0., 0.]);
        close(&cut(Sampling { temperature: 0.5, ..hot }), &[4. / 21., 16. / 21., 1. / 21., 0.]);
    }

    #[test]
    fn best_first_and_forbidden_never() {
        let mut sampler = Sampler::new(&Sampling::default());
        assert_eq!(sampler.sample(&mut HALVES.to_vec(), &[]), Some(1));
        assert_eq!(sampler.sample(&mut [f32::NEG_INFINITY; 3], &[]), None);
        let mut sampler = Sampler::new(&Sampling { repeat_penalty: 2., ..Default::default() });
        assert_eq!(sampler.sample(&mut [2., 3., -1.], &[1, 1]), Some(0));
        assert_eq!(sampler.sample(&mut [-1., -1.5], &[0]), Some(1));
    }
}
