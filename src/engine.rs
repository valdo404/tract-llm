//! Prompts in, answers out: the caches, the choice of the tokens and the grammar put together.

use std::ops::ControlFlow;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use anyhow::{Result, anyhow, ensure};

use crate::draft::{Guess, Lookup};
use crate::prefix::PrefixCache;
use crate::sampler::Sampler;
use crate::session::common;
use crate::{Model, Sampling, Session};

/// What to answer to, and how.
#[derive(Clone, Debug)]
pub struct Request {
    pub prompt: String,
    pub sampling: Sampling,
    pub max_tokens: usize,
    /// Tokens guessed ahead at most, for the model to check them at once: the answer is the same,
    /// sooner when it takes up the prompt or repeats itself. 0 writes the tokens one by one.
    pub guesses: usize,
    #[cfg(feature = "json")]
    pub grammar: Option<crate::Grammar>,
}

impl Request {
    pub fn new(prompt: impl Into<String>) -> Request {
        Request {
            prompt: prompt.into(),
            sampling: Sampling::default(),
            max_tokens: 1024,
            guesses: 31,
            #[cfg(feature = "json")]
            grammar: None,
        }
    }
}

/// Why an answer ends.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Finish {
    /// The model said so, or its grammar did.
    Stop,
    /// It has as many tokens as were asked for.
    Length,
    /// The caller stopped it.
    Cancelled,
}

#[derive(Clone, Debug, Default)]
pub struct Stats {
    /// Tokens of the prompt.
    pub prompt: usize,
    /// Those of them that did not have to go through the model again.
    pub reused: usize,
    /// Tokens guessed while writing.
    pub guessed: usize,
    /// Those of them that were right.
    pub right: usize,
    /// From the request to the scores of the first token.
    pub reading: Duration,
    /// From there to the end.
    pub writing: Duration,
}

#[derive(Clone, Debug)]
pub struct Answer {
    pub text: String,
    pub tokens: Vec<u32>,
    pub finish: Finish,
    pub stats: Stats,
}

/// A model, and what it remembers from a request to the next.
pub struct Engine {
    model: Arc<Model>,
    prefixes: Mutex<PrefixCache>,
    idle: Mutex<Option<Session>>,
}

const PREFIX_BYTES: usize = 512 << 20;

impl Engine {
    pub fn new(model: Arc<Model>) -> Engine {
        Engine::with_prefix_cache(model, PREFIX_BYTES)
    }

    /// Keeps to `bytes` of keys and values of past prompts, beside those of the last one.
    pub fn with_prefix_cache(model: Arc<Model>, bytes: usize) -> Engine {
        Engine { model, prefixes: Mutex::new(PrefixCache::new(bytes)), idle: Mutex::new(None) }
    }

    pub fn model(&self) -> &Arc<Model> {
        &self.model
    }

    /// Answers a request. `on_text` gets the text as it comes, and may stop it.
    ///
    /// Requests may come from several threads. They then share the processor.
    pub fn generate(
        &self,
        request: &Request,
        on_text: impl FnMut(&str) -> ControlFlow<()>,
    ) -> Result<Answer> {
        let start = Instant::now();
        let prompt = self.model.encode(&request.prompt)?;
        ensure!(!prompt.is_empty(), "An empty prompt");
        let idle = self.idle.lock().unwrap().take();
        let mut session = idle.map_or_else(|| Session::new(&self.model), Ok)?;
        let reused = self.resume(&mut session, &prompt)?;
        let answer = self.answer(&mut session, request, &prompt, reused, start, on_text)?;
        let tokens = session.tokens().to_vec();
        self.prefixes.lock().unwrap().insert(&tokens, |range| session.copy_out(range))?;
        *self.idle.lock().unwrap() = Some(session);
        Ok(answer)
    }

    /// Leaves in the session the longest known start of the prompt. Returns its length.
    fn resume(&self, session: &mut Session, prompt: &[u32]) -> Result<usize> {
        // The last token is run whatever happens: what comes next is told by its output.
        let prompt = &prompt[..prompt.len() - 1];
        let held = common(session.tokens(), prompt);
        session.truncate(held);
        let pieces = self.prefixes.lock().unwrap().find(prompt, held)?;
        pieces.iter().try_for_each(|piece| session.copy_in(piece))?;
        Ok(session.tokens().len())
    }

    fn answer(
        &self,
        session: &mut Session,
        request: &Request,
        prompt: &[u32],
        reused: usize,
        start: Instant,
        mut on_text: impl FnMut(&str) -> ControlFlow<()>,
    ) -> Result<Answer> {
        #[cfg(feature = "json")]
        let mut guide = request
            .grammar
            .as_ref()
            .map(|grammar| crate::grammar::Guide::new(&self.model, grammar))
            .transpose()?;
        let mut sampler = Sampler::new(&request.sampling);
        let mut decoder = self.model.tokenizer.decode_stream(true);
        let mut answer = Answer {
            text: String::new(),
            tokens: vec![],
            finish: Finish::Length,
            stats: Stats { prompt: prompt.len(), reused, ..Default::default() },
        };
        let guesses = if self.model.head.is_some() { request.guesses } else { 0 };
        let mut lookup = Lookup::new(prompt);
        // The scores of what comes after the known tokens, then after each guess. The first `right`
        // guesses are known to be so.
        let mut scores = session.feed_and_score(&prompt[reused..], 1)?;
        let (mut guess, mut right) = (Guess::default(), 0);
        let mut known = session.tokens().len();
        answer.stats.reading = start.elapsed();
        let writing = Instant::now();
        'answer: while answer.tokens.len() < request.max_tokens {
            #[cfg(feature = "json")]
            if let Some(guide) = &mut guide {
                guide.mask(&mut scores[right])?;
            }
            let token = sampler
                .sample(&mut scores[right], lookup.tokens())
                .ok_or_else(|| anyhow!("The model gave no token a score"))?;
            if self.model.end_tokens().contains(&token) {
                answer.finish = Finish::Stop;
                break;
            }
            #[allow(unused_mut)]
            let mut next = vec![token];
            #[cfg(feature = "json")]
            if let Some(guide) = &mut guide {
                next.extend(guide.accept(token)?);
            }
            next.truncate(request.max_tokens - answer.tokens.len());
            for token in &next {
                answer.tokens.push(*token);
                if let Some(text) = decoder.step(*token).map_err(|e| anyhow!(e))? {
                    answer.text.push_str(&text);
                    if on_text(&text).is_break() {
                        answer.finish = Finish::Cancelled;
                        break 'answer;
                    }
                }
            }
            #[cfg(feature = "json")]
            if answer.tokens.len() < request.max_tokens
                && guide.as_ref().is_some_and(|g| g.is_over())
            {
                answer.finish = Finish::Stop;
                break;
            }
            lookup.extend(&next);
            let taken = common(&next, &guess.tokens[right..]);
            right += taken;
            if taken == next.len() {
                continue;
            }
            let left = request.max_tokens - answer.tokens.len();
            if left > 0 {
                // Wrong from there on, or past the guesses.
                session.truncate(known + right);
                answer.stats.right += right;
                lookup.learn(&guess, right);
                next.drain(..taken);
                guess = lookup.guess(guesses.min(left - 1));
                right = 0;
                answer.stats.guessed += guess.tokens.len();
                next.extend(&guess.tokens);
                scores = session.feed_and_score(&next, guess.tokens.len() + 1)?;
                known = session.tokens().len() - guess.tokens.len();
            }
        }
        session.truncate(known + right);
        answer.stats.right += right;
        answer.stats.writing = writing.elapsed();
        Ok(answer)
    }
}
