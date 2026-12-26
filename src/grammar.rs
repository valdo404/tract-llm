//! Answers held to a form: before each token, those that would leave it are forbidden.
//!
//! The work is that of `llguidance`, which vLLM, SGLang and llama.cpp can use as well.

use anyhow::{Context, Result, anyhow};
use llguidance::api::TopLevelGrammar;
use llguidance::{Matcher, ParserFactory};
use serde_json::{Value, json};
use toktrie_hf_tokenizers::ByteTokenizer;

use crate::Model;

/// The form of an answer.
#[derive(Clone, Debug, PartialEq)]
pub enum Grammar {
    /// A JSON value that this schema takes.
    JsonSchema(Value),
    /// A regular expression that matches the whole answer.
    Regex(String),
    /// A grammar in the variant of Lark that `llguidance` documents.
    Lark(String),
}

impl Grammar {
    /// Any JSON object.
    pub fn json_object() -> Grammar {
        Grammar::JsonSchema(json!({"type": "object"}))
    }

    fn compile(&self) -> TopLevelGrammar {
        match self {
            Grammar::JsonSchema(schema) => {
                let mut schema = schema.clone();
                if let Some(schema) = schema.as_object_mut() {
                    // Free to, a small model may write spaces for ever. With no space at all, it has
                    // to go on from tokens it seldom saw, and says anything: this is the usual form.
                    schema.entry("x-guidance").or_insert_with(|| {
                        json!({
                            "whitespace_flexible": false,
                            "item_separator": ", ",
                            "key_separator": ": ",
                        })
                    });
                }
                TopLevelGrammar::from_json_schema(schema)
            }
            Grammar::Regex(regex) => TopLevelGrammar::from_regex(regex),
            Grammar::Lark(grammar) => TopLevelGrammar::from_lark(grammar.clone()),
        }
    }
}

pub(crate) fn factory(model: &Model) -> Result<ParserFactory> {
    let mut tokenizer = ByteTokenizer::from_tokenizer(model.tokenizer.clone())?;
    if !model.end_tokens().is_empty() {
        tokenizer.set_eos_tokens(model.end_tokens());
    }
    let mut factory =
        ParserFactory::new_simple(&tokenizer.into_tok_env(Some(model.vocabulary()))?)?;
    factory.quiet();
    Ok(factory)
}

/// Where an answer is in its grammar.
pub(crate) struct Guide(Matcher);

impl Guide {
    pub fn new(model: &Model, grammar: &Grammar) -> Result<Guide> {
        let parser = model.parsers()?.create_parser(grammar.compile())?;
        let guide = Guide(Matcher::new(Ok(parser)));
        guide.0.get_error().map_or(Ok(guide), |e| Err(anyhow!(e)))
    }

    /// Leaves the scores of the tokens that may come next only.
    pub fn mask(&mut self, scores: &mut [f32]) -> Result<()> {
        let mask = self.0.compute_mask_or_eos().context("Following the grammar")?;
        for (token, score) in scores.iter_mut().enumerate() {
            if token >= mask.len() || !mask.get(token) {
                *score = f32::NEG_INFINITY;
            }
        }
        Ok(())
    }

    /// Goes past a token. Returns those that can only follow, which the model has no say in.
    pub fn accept(&mut self, token: u32) -> Result<Vec<u32>> {
        self.0.consume_token(token)?;
        if self.0.is_stopped() {
            return Ok(vec![]);
        }
        let forced = self.0.compute_ff_tokens();
        self.0.consume_tokens(&forced)?;
        Ok(forced)
    }

    /// Whether nothing can be added.
    pub fn is_over(&self) -> bool {
        self.0.is_stopped()
    }
}
