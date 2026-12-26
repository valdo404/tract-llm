//! Conversations, written the way a model was taught to read them.

use std::path::Path;

use anyhow::{Context, Result};
use minijinja::syntax::SyntaxConfig;
use minijinja::value::Serde;
use minijinja::{Environment, Value};
use serde::{Deserialize, Serialize};

use crate::Model;

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Message {
    /// `system`, `user` or `assistant`.
    pub role: String,
    pub content: String,
}

impl Message {
    pub fn new(role: &str, content: impl Into<String>) -> Message {
        Message { role: role.to_string(), content: content.into() }
    }
}

/// The form of Qwen and of many others.
const CHATML: &str = "\
{%- for message in messages -%}
{{ '<|im_start|>' + message.role + '\\n' + message.content + '<|im_end|>\\n' }}
{%- endfor -%}
{%- if add_generation_prompt -%}{{ '<|im_start|>assistant\\n' }}{%- endif -%}
{%- if may_think and enable_thinking is false -%}{{ '<think>\\n\\n</think>\\n\\n' }}{%- endif -%}";

pub struct ChatTemplate {
    environment: Environment<'static>,
    variables: serde_json::Map<String, serde_json::Value>,
}

impl ChatTemplate {
    /// The template of a `tokenizer_config.json`.
    pub fn from_config(path: impl AsRef<Path>) -> Result<ChatTemplate> {
        let config = std::fs::read(path.as_ref())
            .with_context(|| format!("Reading {}", path.as_ref().display()))?;
        let config: serde_json::Value = serde_json::from_slice(&config)?;
        let source = config["chat_template"].as_str().context("No chat_template in it")?;
        let mut template = ChatTemplate::new(source)?;
        for name in ["bos_token", "eos_token"] {
            let token = config[name].as_str().or_else(|| config[name]["content"].as_str());
            template.variables.insert(name.into(), token.unwrap_or_default().into());
        }
        Ok(template)
    }

    /// The form that the tokens of the model hint at, for want of a template.
    pub fn guess(model: &Model) -> Result<ChatTemplate> {
        model
            .tokenizer
            .token_to_id("<|im_start|>")
            .context("This model needs its own chat template: give its tokenizer_config.json")?;
        let mut template = ChatTemplate::new(CHATML)?;
        let may_think = model.tokenizer.token_to_id("<think>").is_some();
        template.variables.insert("may_think".into(), may_think.into());
        Ok(template)
    }

    pub fn new(source: &str) -> Result<ChatTemplate> {
        let mut environment = Environment::new();
        // Templates are written for the Jinja of Python, and for its strings.
        environment
            .set_syntax(SyntaxConfig::builder().trim_blocks(true).lstrip_blocks(true).build()?);
        environment
            .set_unknown_method_callback(minijinja_contrib::pycompat::unknown_method_callback);
        environment.add_function("raise_exception", |message: String| -> Result<Value, _> {
            Err(minijinja::Error::new(minijinja::ErrorKind::InvalidOperation, message))
        });
        environment.add_template_owned("chat", source.to_string())?;
        Ok(ChatTemplate { environment, variables: Default::default() })
    }

    /// The prompt for the assistant to speak after `messages`. `think` allows or not a model to
    /// reason before it answers, if its template knows of it.
    pub fn prompt(&self, messages: &[Message], think: Option<bool>) -> Result<String> {
        let mut variables = self.variables.clone();
        variables.insert("messages".into(), serde_json::to_value(messages)?);
        variables.insert("add_generation_prompt".into(), true.into());
        if let Some(think) = think {
            variables.insert("enable_thinking".into(), think.into());
        }
        Ok(self.environment.get_template("chat")?.render(Value::from(Serde(&variables)))?)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn chatml() {
        let messages = [Message::new("system", "Be brief."), Message::new("user", "Hi {{x}}")];
        let prompt = ChatTemplate::new(CHATML).unwrap().prompt(&messages, None).unwrap();
        assert_eq!(
            prompt,
            "<|im_start|>system\nBe brief.<|im_end|>\n<|im_start|>user\nHi {{x}}<|im_end|>\n\
             <|im_start|>assistant\n"
        );
        let mut template = ChatTemplate::new(CHATML).unwrap();
        assert_eq!(template.prompt(&messages, Some(false)).unwrap(), prompt);
        // A model that reasons goes straight to its answer after an empty reasoning.
        template.variables.insert("may_think".into(), true.into());
        assert_eq!(template.prompt(&messages, Some(true)).unwrap(), prompt);
        let direct = template.prompt(&messages, Some(false)).unwrap();
        assert_eq!(direct, prompt + "<think>\n\n</think>\n\n");
    }

    #[test]
    fn templates_may_refuse_and_use_strings_of_python() {
        let source = "{% if messages[0].content.startswith('no') %}{{ raise_exception('never') }}\
                      {% endif %}{{ messages[0].content.strip() }}{{ enable_thinking }}";
        let template = ChatTemplate::new(source).unwrap();
        let prompt = |text| template.prompt(&[Message::new("user", text)], Some(false));
        assert_eq!(prompt(" yes ").unwrap(), "yesFalse");
        assert!(format!("{:?}", prompt("no").unwrap_err()).contains("never"));
    }
}
