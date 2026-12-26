//! What the model remembers of the prompts it has seen, for the next ones that start alike.
//!
//! The tokens make a tree, each branch of which carries the keys and values of its own tokens
//! only: a system prompt that a hundred conversations share is held once. This is the
//! RadixAttention of SGLang (Zheng et al., 2023), whose tree we take as it is, eviction of the
//! leaf used longest ago included.

use std::sync::Arc;

use anyhow::{Result, ensure};
use tract_nnef::prelude::Tensor;

use crate::session::common;

/// Consecutive tokens, with their keys and values in each attention.
pub struct Piece {
    pub tokens: Vec<u32>,
    pub caches: Vec<[Tensor; 2]>,
}

/// The axis of the tokens in keys and values, `[batch, heads, tokens, width]`.
const AXIS: usize = 2;

impl Piece {
    fn bytes(&self) -> usize {
        self.caches.iter().flatten().map(|t| t.len() * t.datum_type().size_of()).sum()
    }

    fn slice(&self, range: std::ops::Range<usize>) -> Result<Piece> {
        let cut = |t: &Tensor| t.slice(AXIS, range.start, range.end);
        let caches =
            self.caches.iter().map(|[k, v]| Ok([cut(k)?, cut(v)?])).collect::<Result<_>>()?;
        Ok(Piece { tokens: self.tokens[range.clone()].to_vec(), caches })
    }
}

struct Node {
    piece: Arc<Piece>,
    children: Vec<Node>,
    used: u64,
}

#[derive(Default)]
pub struct PrefixCache {
    roots: Vec<Node>,
    clock: u64,
    bytes: usize,
    budget: usize,
}

impl PrefixCache {
    /// A cache that keeps to `budget` bytes. None at all with 0.
    pub fn new(budget: usize) -> PrefixCache {
        PrefixCache { budget, ..Default::default() }
    }

    /// Bytes of keys and values held.
    pub fn bytes(&self) -> usize {
        self.bytes
    }

    /// The pieces that make the longest known start of `tokens`, from the position `from` on.
    pub fn find(&mut self, tokens: &[u32], from: usize) -> Result<Vec<Arc<Piece>>> {
        self.clock += 1;
        let (mut nodes, mut at, mut pieces) = (&mut self.roots, 0, vec![]);
        while let Some(node) = nodes.iter_mut().find(|n| tokens.get(at) == Some(&n.piece.tokens[0]))
        {
            node.used = self.clock;
            let len = common(&node.piece.tokens, &tokens[at..]);
            let start = from.saturating_sub(at);
            if start == 0 && len == node.piece.tokens.len() {
                pieces.push(node.piece.clone());
            } else if start < len {
                pieces.push(Arc::new(node.piece.slice(start..len)?));
            }
            at += len;
            if len < node.piece.tokens.len() {
                break;
            }
            nodes = &mut node.children;
        }
        Ok(pieces)
    }

    /// How many of the first `tokens` are known.
    pub fn known(&self, tokens: &[u32]) -> usize {
        let (mut nodes, mut at) = (&self.roots, 0);
        while let Some(node) = nodes.iter().find(|n| tokens.get(at) == Some(&n.piece.tokens[0])) {
            let len = common(&node.piece.tokens, &tokens[at..]);
            at += len;
            if len < node.piece.tokens.len() {
                break;
            }
            nodes = &node.children;
        }
        at
    }

    /// Keeps `tokens`. `copy` gives the keys and values of the positions that are not known yet.
    pub fn insert(
        &mut self,
        tokens: &[u32],
        copy: impl FnOnce(std::ops::Range<usize>) -> Result<Vec<[Tensor; 2]>>,
    ) -> Result<()> {
        let known = self.known(tokens);
        if self.budget == 0 || known == tokens.len() {
            return Ok(());
        }
        let piece = Piece { tokens: tokens[known..].to_vec(), caches: copy(known..tokens.len())? };
        ensure!(piece.caches.iter().flatten().all(|t| t.shape()[AXIS] == piece.tokens.len()));
        let bytes = piece.bytes();
        if bytes > self.budget {
            return Ok(());
        }
        self.clock += 1;
        let (clock, mut nodes, mut at) = (self.clock, &mut self.roots, 0);
        while at < known {
            let next = nodes.iter().position(|n| n.piece.tokens[0] == tokens[at]).unwrap();
            let node = &mut nodes[next];
            node.used = clock;
            let len = common(&node.piece.tokens, &tokens[at..]);
            if len < node.piece.tokens.len() {
                // The two go apart within this node.
                let end = Arc::new(node.piece.slice(len..node.piece.tokens.len())?);
                node.piece = Arc::new(node.piece.slice(0..len)?);
                let children = std::mem::take(&mut node.children);
                // Not younger than what is above it, for the eviction to take leaves first.
                node.children.push(Node { piece: end, children, used: clock - 1 });
            }
            at += len;
            nodes = &mut nodes[next].children;
        }
        nodes.push(Node { piece: Arc::new(piece), children: vec![], used: clock });
        self.bytes += bytes;
        while self.bytes > self.budget {
            self.bytes -= evict(&mut self.roots);
        }
        Ok(())
    }
}

/// When the leaf of these trees that was used longest ago was.
fn oldest(nodes: &[Node]) -> Option<u64> {
    nodes.iter().map(|n| oldest(&n.children).unwrap_or(n.used)).min()
}

/// Drops that leaf. Returns its bytes.
fn evict(nodes: &mut Vec<Node>) -> usize {
    let Some(ix) =
        (0..nodes.len()).min_by_key(|ix| oldest(&nodes[*ix].children).unwrap_or(nodes[*ix].used))
    else {
        return 0;
    };
    if nodes[ix].children.is_empty() {
        nodes.swap_remove(ix).piece.bytes()
    } else {
        evict(&mut nodes[ix].children)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Keys and values that tell which token they come from: one attention, two heads.
    fn caches(tokens: &[u32]) -> Vec<[Tensor; 2]> {
        let make = |plus: f32| {
            let one: Vec<f32> = tokens.iter().map(|t| *t as f32 + plus).collect();
            Tensor::from_shape(&[1, 2, tokens.len(), 1], &[one.clone(), one].concat()).unwrap()
        };
        vec![[make(0.), make(0.5)]]
    }

    fn insert(cache: &mut PrefixCache, tokens: &[u32]) -> usize {
        let mut copied = 0;
        cache
            .insert(tokens, |range| {
                copied = range.len();
                Ok(caches(&tokens[range]))
            })
            .unwrap();
        copied
    }

    fn check(cache: &mut PrefixCache, tokens: &[u32], from: usize, expected: usize) {
        let pieces = cache.find(tokens, from).unwrap();
        let found: Vec<u32> = pieces.iter().flat_map(|p| p.tokens.clone()).collect();
        assert_eq!(found, tokens[from.min(expected)..expected]);
        for piece in pieces {
            assert_eq!(piece.caches, caches(&piece.tokens));
        }
        assert_eq!(cache.known(tokens), expected);
    }

    #[test]
    fn shared_starts_are_held_once() {
        let mut cache = PrefixCache::new(1 << 20);
        assert_eq!(insert(&mut cache, &[1, 2, 3, 4]), 4);
        assert_eq!(insert(&mut cache, &[1, 2, 5]), 1);
        assert_eq!(insert(&mut cache, &[1, 2]), 0);
        assert_eq!(insert(&mut cache, &[7]), 1);
        assert_eq!(insert(&mut cache, &[1, 2, 5, 6, 8]), 2);
        assert_eq!(cache.bytes(), 8 * 2 * 2 * 4);
        check(&mut cache, &[1, 2, 3, 4, 9], 0, 4);
        check(&mut cache, &[1, 2, 5, 6, 9], 0, 4);
        check(&mut cache, &[1, 2, 5, 6, 9], 1, 4);
        check(&mut cache, &[1, 2, 5, 6, 9], 3, 4);
        check(&mut cache, &[1, 9], 0, 1);
        check(&mut cache, &[9], 0, 0);
        check(&mut cache, &[], 0, 0);
    }

    #[test]
    fn the_leaf_used_longest_ago_goes_first() {
        // Six tokens, of 16 bytes each.
        let mut cache = PrefixCache::new(6 * 16);
        insert(&mut cache, &[1, 2, 3]);
        insert(&mut cache, &[1, 2, 4]);
        insert(&mut cache, &[5, 6]);
        check(&mut cache, &[1, 2, 3], 0, 3);
        insert(&mut cache, &[7]);
        check(&mut cache, &[1, 2, 4], 0, 2);
        check(&mut cache, &[1, 2, 3], 0, 3);
        check(&mut cache, &[5, 6], 0, 2);
        assert!(cache.bytes() <= 6 * 16);
        // More than the whole budget: not kept, and nothing is lost for it.
        insert(&mut cache, &[9; 7]);
        check(&mut cache, &[9; 7], 0, 0);
        check(&mut cache, &[7], 0, 1);
    }

    #[test]
    fn no_budget_no_copy() {
        let mut cache = PrefixCache::new(0);
        assert_eq!(insert(&mut cache, &[1, 2]), 0);
        assert_eq!(cache.known(&[1, 2]), 0);
    }
}
