//! An HTTP server with the part of the API of OpenAI that a chat needs, and a page to chat.

use std::ops::ControlFlow;
use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};

use anyhow::{Result, anyhow};
use axum::extract::State;
use axum::http::StatusCode;
use axum::response::sse::{Event, Sse};
use axum::response::{Html, IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use serde::Deserialize;
use serde_json::{Value, json};
use tokio::sync::{Semaphore, mpsc};
use tokio_stream::StreamExt;
use tokio_stream::wrappers::UnboundedReceiverStream;

use crate::{Answer, ChatTemplate, Engine, Finish, Grammar, Message, Request, Sampling};

pub struct Server {
    pub engine: Engine,
    pub template: ChatTemplate,
    pub name: String,
    turn: Arc<Semaphore>,
}

impl Server {
    pub fn new(engine: Engine, template: ChatTemplate, name: impl Into<String>) -> Server {
        // One answer at a time, in the order of the requests: each has all the threads.
        Server { engine, template, name: name.into(), turn: Arc::new(Semaphore::new(1)) }
    }

    /// The routes, to serve or to add to those of an application.
    pub fn router(self) -> Router {
        Router::new()
            .route("/", get(|| async { Html(include_str!("chat.html")) }))
            .route("/v1/models", get(models))
            .route("/v1/chat/completions", post(completions))
            .with_state(Arc::new(self))
    }
}

#[derive(Deserialize)]
struct ChatRequest {
    messages: Vec<ChatMessage>,
    #[serde(default)]
    stream: bool,
    max_tokens: Option<usize>,
    max_completion_tokens: Option<usize>,
    temperature: Option<f32>,
    top_p: Option<f32>,
    top_k: Option<usize>,
    min_p: Option<f32>,
    seed: Option<u64>,
    response_format: Option<ResponseFormat>,
    /// As vLLM and SGLang name it.
    #[serde(default)]
    chat_template_kwargs: TemplateOptions,
    n: Option<usize>,
    stop: Option<Value>,
    tools: Option<Value>,
}

#[derive(Deserialize)]
struct ChatMessage {
    role: String,
    content: Content,
}

#[derive(Deserialize)]
#[serde(untagged)]
enum Content {
    Text(String),
    Parts(Vec<Part>),
}

#[derive(Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
enum Part {
    Text { text: String },
}

#[derive(Default, Deserialize)]
struct TemplateOptions {
    enable_thinking: Option<bool>,
}

#[derive(Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
enum ResponseFormat {
    Text,
    JsonObject,
    JsonSchema { json_schema: Schema },
}

#[derive(Deserialize)]
struct Schema {
    schema: Value,
}

struct Refusal(StatusCode, String);

impl IntoResponse for Refusal {
    fn into_response(self) -> Response {
        (self.0, Json(json!({"error": {"message": self.1}}))).into_response()
    }
}

fn bad(e: impl std::fmt::Display) -> Refusal {
    Refusal(StatusCode::BAD_REQUEST, e.to_string())
}

fn asked(server: &Server, body: ChatRequest) -> Result<Request, Refusal> {
    let given = |v: &Option<Value>| v.as_ref().is_some_and(|v| !v.is_null() && *v != json!([]));
    if given(&body.tools) || given(&body.stop) || body.n.is_some_and(|n| n != 1) {
        return Err(bad("tools, stop and n are not supported"));
    }
    let messages: Vec<Message> = body
        .messages
        .into_iter()
        .map(|m| match m.content {
            Content::Text(text) => Message::new(&m.role, text),
            Content::Parts(parts) => {
                let text = parts.into_iter().map(|Part::Text { text }| text).collect::<String>();
                Message::new(&m.role, text)
            }
        })
        .collect();
    let grammar = match body.response_format {
        None | Some(ResponseFormat::Text) => None,
        Some(ResponseFormat::JsonObject) => Some(Grammar::json_object()),
        Some(ResponseFormat::JsonSchema { json_schema }) => {
            Some(Grammar::JsonSchema(json_schema.schema))
        }
    };
    // The grammar leaves no room for a reasoning.
    let think =
        if grammar.is_some() { Some(false) } else { body.chat_template_kwargs.enable_thinking };
    let default = Sampling::default();
    Ok(Request {
        prompt: server.template.prompt(&messages, think).map_err(bad)?,
        sampling: Sampling {
            temperature: body.temperature.unwrap_or(0.6),
            top_p: body.top_p.unwrap_or(0.95),
            top_k: body.top_k.unwrap_or(20),
            min_p: body.min_p.unwrap_or(default.min_p),
            seed: body.seed.unwrap_or_else(|| now().as_nanos() as u64),
            ..default
        },
        max_tokens: body.max_completion_tokens.or(body.max_tokens).unwrap_or(1024),
        grammar,
        ..Request::new(String::new())
    })
}

fn now() -> std::time::Duration {
    SystemTime::now().duration_since(UNIX_EPOCH).unwrap_or_default()
}

fn reason(finish: Finish) -> &'static str {
    if finish == Finish::Length { "length" } else { "stop" }
}

fn usage(answer: &Answer) -> Value {
    let stats = &answer.stats;
    json!({
        "prompt_tokens": stats.prompt,
        "completion_tokens": answer.tokens.len(),
        "total_tokens": stats.prompt + answer.tokens.len(),
        "prompt_tokens_details": {"cached_tokens": stats.reused},
        "reading_ms": stats.reading.as_millis() as u64,
        "writing_ms": stats.writing.as_millis() as u64,
    })
}

/// Runs a request on a thread of its own, once its turn comes.
async fn run(
    server: Arc<Server>,
    request: Request,
    on_text: impl FnMut(&str) -> ControlFlow<()> + Send + 'static,
) -> Result<Answer> {
    let turn = server.turn.clone().acquire_owned().await?;
    tokio::task::spawn_blocking(move || {
        let _turn = turn;
        server.engine.generate(&request, on_text)
    })
    .await
    .map_err(|e| anyhow!(e))?
}

async fn models(State(server): State<Arc<Server>>) -> Json<Value> {
    Json(json!({"object": "list", "data": [{"id": server.name, "object": "model"}]}))
}

async fn completions(
    State(server): State<Arc<Server>>,
    Json(body): Json<ChatRequest>,
) -> Result<Response, Refusal> {
    let stream = body.stream;
    let request = asked(&server, body)?;
    let (id, created) = (format!("chatcmpl-{:x}", now().as_nanos()), now().as_secs());
    let model = server.name.clone();
    if !stream {
        let answer = run(server, request, |_| ControlFlow::Continue(()))
            .await
            .map_err(|e| Refusal(StatusCode::INTERNAL_SERVER_ERROR, format!("{e:#}")))?;
        return Ok(Json(json!({
            "id": id, "object": "chat.completion", "created": created, "model": model,
            "choices": [{
                "index": 0,
                "message": {"role": "assistant", "content": answer.text},
                "finish_reason": reason(answer.finish),
            }],
            "usage": usage(&answer),
        }))
        .into_response());
    }
    let chunk = move |delta: Value, finish: Option<&str>| {
        json!({
            "id": id, "object": "chat.completion.chunk", "created": created, "model": model,
            "choices": [{"index": 0, "delta": delta, "finish_reason": finish}],
        })
    };
    let (sender, receiver) = mpsc::unbounded_channel::<String>();
    tokio::spawn(async move {
        let _ = sender.send(chunk(json!({"role": "assistant", "content": ""}), None).to_string());
        let (texts, delta) = (sender.clone(), chunk.clone());
        let answer = run(server, request, move |text| {
            // Nobody listens any more: stop there.
            match texts.send(delta(json!({"content": text}), None).to_string()) {
                Ok(()) => ControlFlow::Continue(()),
                Err(_) => ControlFlow::Break(()),
            }
        });
        let last = match answer.await {
            Ok(answer) => {
                let mut last = chunk(json!({}), Some(reason(answer.finish)));
                last["usage"] = usage(&answer);
                last
            }
            Err(e) => json!({"error": {"message": format!("{e:#}")}}),
        };
        let _ = sender.send(last.to_string());
        let _ = sender.send("[DONE]".to_string());
    });
    let events = UnboundedReceiverStream::new(receiver)
        .map(|data| Ok::<_, std::convert::Infallible>(Event::default().data(data)));
    Ok(Sse::new(events).into_response())
}
