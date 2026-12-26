//! Large language models inside a Rust application, on tract.
//!
//! ```no_run
//! # fn main() -> anyhow::Result<()> {
//! use tract_llm::{Engine, Model, Options, Request};
//!
//! let model = Model::load("model.nnef.tgz", "tokenizer.json", &Options::default())?;
//! let engine = Engine::new(model);
//! let answer = engine.generate(&Request::new("Once upon a time"), |text| {
//!     print!("{text}");
//!     std::ops::ControlFlow::Continue(())
//! })?;
//! println!("{} tokens", answer.tokens.len());
//! # Ok(()) }
//! ```

#[cfg(feature = "template")]
pub mod chat;
mod draft;
pub mod engine;
#[cfg(feature = "json")]
pub mod grammar;
pub mod model;
pub mod prefix;
pub mod sampler;
#[cfg(feature = "server")]
pub mod server;
pub mod session;

#[cfg(feature = "template")]
pub use chat::{ChatTemplate, Message};
pub use engine::{Answer, Engine, Finish, Request, Stats};
#[cfg(feature = "json")]
pub use grammar::Grammar;
pub use model::{Model, Options};
pub use sampler::Sampling;
pub use session::Session;
