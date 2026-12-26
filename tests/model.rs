//! With a real model: `TRACT_LLM_MODEL` and `TRACT_LLM_TOKENIZER` say where its files are.
//! Without them these tests are skipped, and say so.

use std::ops::ControlFlow;
use std::sync::{Arc, OnceLock};

use serde_json::{Value, json};
use tract_llm::{Answer, Engine, Finish, Grammar, Model, Options, Request, Sampling};

fn model() -> Option<Arc<Model>> {
    static MODEL: OnceLock<Option<Arc<Model>>> = OnceLock::new();
    MODEL
        .get_or_init(|| {
            let files = ["TRACT_LLM_MODEL", "TRACT_LLM_TOKENIZER"].map(std::env::var_os);
            let [Some(model), Some(tokenizer)] = files else {
                eprintln!("SKIPPED: no TRACT_LLM_MODEL and TRACT_LLM_TOKENIZER");
                return None;
            };
            Some(Model::load(model, tokenizer, &Options::default()).unwrap())
        })
        .clone()
}

fn turn(system: &str, user: &str) -> String {
    format!(
        "<|im_start|>system\n{system}<|im_end|>\n<|im_start|>user\n{user}<|im_end|>\n\
         <|im_start|>assistant\n<think>\n\n</think>\n\n"
    )
}

fn ask(engine: &Engine, prompt: &str, max_tokens: usize, grammar: Option<Grammar>) -> Answer {
    let request = Request { max_tokens, grammar, ..Request::new(prompt) };
    let mut streamed = String::new();
    let answer = engine
        .generate(&request, |text| {
            streamed += text;
            ControlFlow::Continue(())
        })
        .unwrap();
    assert_eq!(streamed, answer.text);
    answer
}

const SYSTEM: &str = "You are the guide of a small museum of clocks in Besançon. Answer in one \
                      short sentence, and never speak of the opening hours.";

/// What a prompt shares with one before is not run again, and changes nothing to the answer.
#[test]
fn known_starts_are_reused_and_change_nothing() {
    let Some(model) = model() else { return };
    let engine = Engine::new(model.clone());
    let a = turn(SYSTEM, "What is the oldest clock here made of?");
    let b = turn(SYSTEM, "Which town are we in?");
    let first = ask(&engine, &a, 24, None);
    assert_eq!(first.stats.reused, 0);
    let second = ask(&engine, &b, 24, None);
    assert!(second.stats.reused > 25, "{:?}", second.stats);
    assert!(second.text.contains("Besan"), "{}", second.text);
    // Out of the tree this time: the session holds `b`.
    let again = ask(&engine, &a, 24, None);
    assert_eq!(again.stats.reused, again.stats.prompt - 1);
    assert_eq!(again.text, first.text);
    let alone = ask(&Engine::with_prefix_cache(model, 0), &b, 24, None);
    assert_eq!(alone.stats.reused, 0);
    assert_eq!(alone.text, second.text);
}

#[test]
fn json_follows_its_schema() {
    let Some(model) = model() else { return };
    let engine = Engine::new(model);
    let schema = json!({
        "type": "object",
        "properties": {
            "city": {"type": "string", "maxLength": 20},
            "country": {"enum": ["France", "Spain", "Italy"]},
            "population_in_millions": {"type": "number"},
            "rivers": {"type": "array", "items": {"type": "string", "maxLength": 20}, "maxItems": 2}
        },
        "required": ["city", "country", "population_in_millions", "rivers"],
        "additionalProperties": false
    });
    let prompt = turn("You extract data.", "Tell me about Paris.");
    let answer = ask(&engine, &prompt, 200, Some(Grammar::JsonSchema(schema)));
    assert_eq!(answer.finish, Finish::Stop, "{}", answer.text);
    let value: Value = serde_json::from_str(&answer.text).unwrap();
    let keys: Vec<&String> = value.as_object().unwrap().keys().collect();
    assert_eq!(keys, ["city", "country", "population_in_millions", "rivers"]);
    assert_eq!((&value["city"], &value["country"]), (&json!("Paris"), &json!("France")));
    assert!(value["population_in_millions"].is_number());
    assert!(value["rivers"].as_array().unwrap().len() <= 2);
}

#[test]
fn regular_expressions_hold_and_bad_grammars_are_refused() {
    let Some(model) = model() else { return };
    let engine = Engine::new(model);
    let prompt = turn("Answer.", "When did the French Revolution begin?");
    let answer = ask(&engine, &prompt, 20, Some(Grammar::Regex("[0-9]{4}".into())));
    assert_eq!((answer.text.as_str(), answer.finish), ("1789", Finish::Stop));
    let bad = Grammar::JsonSchema(json!({"type": "no such type"}));
    let request = Request { grammar: Some(bad), ..Request::new(prompt.clone()) };
    assert!(engine.generate(&request, |_| ControlFlow::Continue(())).is_err());
    // The engine still answers after that.
    assert!(!ask(&engine, &prompt, 5, None).text.is_empty());
}

#[test]
fn answers_stop_when_told_to() {
    let Some(model) = model() else { return };
    let engine = Engine::new(model);
    let prompt = turn("Answer.", "Count from 1 to 100.");
    let request = Request::new(prompt.clone());
    let answer = engine.generate(&request, |_| ControlFlow::Break(())).unwrap();
    assert_eq!((answer.finish, answer.tokens.len()), (Finish::Cancelled, 1));
    let answer = ask(&engine, &prompt, 7, None);
    assert_eq!((answer.finish, answer.tokens.len()), (Finish::Length, 7));
}

/// Guessing changes the time an answer takes, and nothing else: neither the tokens, best or drawn,
/// nor the form, nor what is kept for the next request.
#[test]
fn guesses_change_nothing_to_the_answers() {
    let Some(model) = model() else { return };
    let text = "The clock of the cathedral has seventy dials and thirty thousand parts. It was built \
                between 1858 and 1860 by Auguste-Lucien Vérité, and shows the hour in sixteen \
                places around the world, the tides in eight ports of France, and the eclipses.";
    let prompt = turn("You repeat what you are given, word for word.", text);
    let drawn = Sampling { temperature: 0.7, top_p: 0.9, seed: 7, ..Default::default() };
    let names = json!({"type": "array", "items": {"enum": ["clock", "cathedral", "tides"]},
                       "minItems": 6, "maxItems": 6});
    for (sampling, grammar) in [
        (Sampling::default(), None),
        (drawn, None),
        (Sampling::default(), Some(Grammar::JsonSchema(names))),
    ] {
        let answer = |guesses: usize, max_tokens: usize| {
            let engine = Engine::new(model.clone());
            let (sampling, grammar) = (sampling.clone(), grammar.clone());
            let request =
                Request { guesses, max_tokens, sampling, grammar, ..Request::new(prompt.clone()) };
            let first = engine.generate(&request, |_| ControlFlow::Continue(())).unwrap();
            // The keys and values of wrong guesses are gone.
            let again = engine.generate(&request, |_| ControlFlow::Continue(())).unwrap();
            assert_eq!(again.tokens, first.tokens);
            first
        };
        for max_tokens in [100, 41] {
            let (alone, guessed) = (answer(0, max_tokens), answer(31, max_tokens));
            assert_eq!(guessed.tokens, alone.tokens);
            assert_eq!((guessed.finish, alone.stats.guessed), (alone.finish, 0));
            assert!(guessed.stats.right <= guessed.stats.guessed);
            assert!(grammar.is_some() || guessed.stats.right > 10, "{:?}", guessed.stats);
        }
    }
}
