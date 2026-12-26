//! One sequence of tokens, and what the model remembers of it.

use std::collections::HashMap;
use std::sync::Arc;
use std::time::{Duration, Instant};

use anyhow::{Context, Result, ensure};
use tract_linalg::multithread::multithread_tract_scope;
use tract_nnef::prelude::*;
use tract_nnef::tract_core::plan::eval;
use tract_transformers::ops::inplace_kv_cache::InPlaceKvSdpaState;

use crate::Model;
use crate::prefix::Piece;

pub struct Session {
    model: Arc<Model>,
    state: TypedSimpleState,
    head: Option<TypedSimpleState>,
    /// The tokens that the caches hold.
    tokens: Vec<u32>,
}

/// Length of the common start of two sequences.
pub(crate) fn common(a: &[u32], b: &[u32]) -> usize {
    a.iter().zip(b).take_while(|(a, b)| a == b).count()
}

/// The last `count` positions of `[1, S, D]`.
fn ends(hidden: &Tensor, count: usize) -> TractResult<TValue> {
    let len = hidden.shape()[1];
    Ok(hidden.slice(1, len - count, len)?.into_tvalue())
}

impl Session {
    pub fn new(model: &Arc<Model>) -> Result<Session> {
        let head = model.head.as_ref().map(|head| head.spawn()).transpose()?;
        Ok(Session { model: model.clone(), state: model.plan.spawn()?, head, tokens: vec![] })
    }

    /// The tokens that went through the model.
    pub fn tokens(&self) -> &[u32] {
        &self.tokens
    }

    fn caches(&mut self) -> impl Iterator<Item = &mut InPlaceKvSdpaState> {
        self.state.op_states.iter_mut().flatten().filter_map(|s| s.downcast_mut())
    }

    /// Goes back to the first `len` tokens.
    pub fn truncate(&mut self, len: usize) {
        if len < self.tokens.len() {
            self.tokens.truncate(len);
            self.caches().for_each(|cache| cache.truncate(len));
        }
    }

    /// Runs `tokens` through the model, after those it has seen. Returns the scores of the token
    /// that comes next.
    pub fn feed(&mut self, tokens: &[u32]) -> Result<Vec<f32>> {
        self.feed_and_score(tokens, 1)?.pop().context("No scores")
    }

    /// The same, with the scores of what comes after each of the `last` tokens, in their order.
    pub fn feed_and_score(&mut self, tokens: &[u32], last: usize) -> Result<Vec<Vec<f32>>> {
        ensure!(last > 0 && last <= tokens.len(), "Scores of {last} tokens of {}", tokens.len());
        ensure!(last == 1 || self.model.head.is_some(), "The model scores its last token only");
        let mut scores = vec![];
        let mut left = tokens.len();
        for chunk in tokens.chunks(self.model.chunk) {
            left -= chunk.len();
            let wanted = last.saturating_sub(left).min(chunk.len());
            let held = self.tokens.len();
            match self.run(chunk, wanted) {
                Ok(found) => scores.extend(found),
                Err(e) => {
                    // Some of the caches may have grown.
                    self.caches().for_each(|cache| cache.truncate(held));
                    return Err(e);
                }
            }
            self.tokens.extend(chunk);
        }
        Ok(scores)
    }

    fn run(&mut self, tokens: &[u32], wanted: usize) -> Result<Vec<Vec<f32>>> {
        let input = tvec!(self.model.input(tokens)?);
        let output = multithread_tract_scope(self.model.executor.clone(), || {
            let output = self.state.run(input)?.swap_remove(0);
            match &mut self.head {
                Some(head) if wanted > 0 => {
                    Ok(head.run(tvec!(ends(&output, wanted)?))?.swap_remove(0))
                }
                _ => TractResult::Ok(output),
            }
        })?;
        if wanted == 0 {
            return Ok(vec![]);
        }
        let output = output.cast_to::<f32>()?;
        let output = output.try_as_plain_ram()?.as_slice::<f32>()?;
        let vocabulary = self.model.vocabulary();
        let from = output.len() - wanted * vocabulary;
        Ok(output[from..].chunks_exact(vocabulary).map(|scores| scores.to_vec()).collect())
    }

    /// Runs one group of tokens like `feed`, and tells how long each kind of operator took, the
    /// longest first, with how many of them there are.
    pub fn profile(&mut self, tokens: &[u32]) -> Result<Vec<(String, Duration, usize)>> {
        ensure!(!tokens.is_empty(), "Nothing to run through the model");
        let input = tvec!(self.model.input(tokens)?);
        let mut times: HashMap<String, (Duration, usize)> = HashMap::new();
        multithread_tract_scope(self.model.executor.clone(), || {
            let mut run = |state: &mut TypedSimpleState, input| {
                state.run_plan_with_eval(input, |turn, state, node, input| {
                    let start = Instant::now();
                    let output = eval(turn, state, node, input);
                    let time = times.entry(node.op.name().to_string()).or_default();
                    *time = (time.0 + start.elapsed(), time.1 + 1);
                    output
                })
            };
            let output = run(&mut self.state, input)?;
            if let Some(head) = &mut self.head {
                run(head, tvec!(ends(&output[0], 1)?))?;
            }
            TractResult::Ok(())
        })?;
        self.tokens.extend(tokens);
        let mut times: Vec<_> = times.into_iter().map(|(op, (time, n))| (op, time, n)).collect();
        times.sort_by_key(|t| std::cmp::Reverse(t.1));
        Ok(times)
    }

    /// Copies what the caches hold of the tokens of `range`.
    pub(crate) fn copy_out(&mut self, range: std::ops::Range<usize>) -> Result<Vec<[Tensor; 2]>> {
        let model = self.model.clone();
        self.caches()
            .zip(&model.cache_types)
            .map(|(cache, dt)| {
                // The caches are in f32: what the model computed in f16 takes half of it.
                let [k, v] = cache.range(range.clone())?;
                Ok([k.cast_to_dt(*dt)?.into_owned(), v.cast_to_dt(*dt)?.into_owned()])
            })
            .collect()
    }

    /// Adds tokens that went through the model in another session, after the same ones.
    pub(crate) fn copy_in(&mut self, piece: &Piece) -> Result<()> {
        ensure!(piece.caches.len() == self.model.cache_types.len());
        for (cache, [k, v]) in self.caches().zip(&piece.caches) {
            cache.append([k, v])?;
        }
        self.tokens.extend(&piece.tokens);
        Ok(())
    }
}
