//! OpenAI-compatible HTTP server. One thread owns the model; requests queue for it.

use std::{
    convert::Infallible,
    net::SocketAddr,
    ops::ControlFlow,
    sync::{Arc, mpsc as std_mpsc},
    time::{Duration, Instant, SystemTime, UNIX_EPOCH},
};

use anyhow::{Context, Result};
use axum::{
    Json, Router,
    extract::{DefaultBodyLimit, Request as HttpRequest, State, rejection::JsonRejection},
    http::{HeaderMap, StatusCode, header},
    middleware::{self, Next},
    response::{IntoResponse, Response, Sse, sse},
    routing::{get, post},
};
use futures_util::{Stream, StreamExt, stream};
use serde_json::{Value, json};
use tokio::{net::TcpListener, sync::mpsc};
use tokio_stream::wrappers::UnboundedReceiverStream;

use crate::{
    chat::{ChatTokenizer, Effort},
    output::{Event, OutputParser},
    session::{Finish, Request, Session, Stats},
};

pub const MODEL_ID: &str = "neutrino-2";
const MAX_BODY_BYTES: usize = 16 << 20;
/// Requests that may wait for the model before new ones are refused.
const QUEUE: usize = 32;
/// Time between speed logs while an answer is generated.
const LOG_INTERVAL: Duration = Duration::from_secs(5);

/// Defaults for request fields that are left out.
#[derive(Debug, Clone)]
pub struct Defaults {
    pub max_new: usize,
    pub temperature: f32,
    pub top_p: f32,
    pub effort: Effort,
}

struct Job {
    request: Request,
    stops: Vec<String>,
    reply: mpsc::UnboundedSender<Reply>,
}

enum Reply {
    Event(Event),
    Done(Stats),
    Failed(String),
}

struct App {
    jobs: std_mpsc::SyncSender<Job>,
    tokenizer: Arc<ChatTokenizer>,
    defaults: Defaults,
    max_context: usize,
    api_key: Option<String>,
    loopback: bool,
}

struct ApiError(StatusCode, String);

impl ApiError {
    fn bad(message: impl Into<String>) -> Self {
        Self(StatusCode::BAD_REQUEST, message.into())
    }
}

impl IntoResponse for ApiError {
    fn into_response(self) -> Response {
        let kind = if self.0.is_client_error() { "invalid_request_error" } else { "server_error" };
        (self.0, Json(json!({"error": {"message": self.1, "type": kind}}))).into_response()
    }
}

/// The local time with its UTC offset, which starts every log line of the server.
pub fn timestamp() -> impl std::fmt::Display {
    jiff::ZonedDateTime::now().strftime("%Y-%m-%d %H:%M:%S %:z")
}

/// Serves until interrupted. Runs the model on the calling thread, because it borrows the
/// weights; the network side runs on its own runtime.
pub fn serve(
    session: &mut Session,
    tokenizer: Arc<ChatTokenizer>,
    address: SocketAddr,
    defaults: Defaults,
    api_key: Option<String>,
) -> Result<()> {
    let (jobs, queue) = std_mpsc::sync_channel::<Job>(QUEUE);
    let app = Arc::new(App {
        jobs,
        tokenizer: tokenizer.clone(),
        defaults,
        max_context: session.engine().max_context(),
        api_key,
        loopback: address.ip().is_loopback(),
    });
    let runtime =
        tokio::runtime::Builder::new_multi_thread().worker_threads(2).enable_all().build()?;
    let listener = runtime
        .block_on(TcpListener::bind(address))
        .with_context(|| format!("cannot listen on {address}"))?;
    println!("{} Listening on http://{}/v1", timestamp(), listener.local_addr()?);
    let router = router(app);
    let server = runtime.spawn(async move {
        axum::serve(listener, router)
            .with_graceful_shutdown(async {
                // Without a signal handler the default action still ends the process.
                let _ = tokio::signal::ctrl_c().await;
            })
            .await
    });
    // Ends when the server has dropped its sender after shutdown.
    for job in queue {
        run(session, &tokenizer, job);
    }
    runtime.block_on(server)?.context("server failed")
}

/// Measures decoding speed over successive intervals of one answer.
#[derive(Default)]
struct SpeedMeter {
    /// Start of the current interval; unset until the first token, so prompt time is left out.
    since: Option<Instant>,
    tokens: usize,
}

impl SpeedMeter {
    /// Records a token; returns the tokens per second whenever an interval is complete.
    fn record(&mut self, now: Instant) -> Option<f64> {
        let Some(since) = self.since else {
            self.since = Some(now);
            return None;
        };
        self.tokens += 1;
        let elapsed = now - since;
        if elapsed < LOG_INTERVAL {
            return None;
        }
        let rate = self.tokens as f64 / elapsed.as_secs_f64();
        *self = Self { since: Some(now), tokens: 0 };
        Some(rate)
    }
}

/// Runs one job; a failed send means the client is gone, which stops generation.
fn run(session: &mut Session, tokenizer: &ChatTokenizer, job: Job) {
    if job.reply.is_closed() {
        return;
    }
    let mut parser = OutputParser::new(tokenizer, &job.request.prompt, job.stops);
    let mut failure = None;
    let mut meter = SpeedMeter::default();
    let send_all = |events: Vec<Event>| {
        events.into_iter().all(|event| job.reply.send(Reply::Event(event)).is_ok())
    };
    let result = session.generate(&job.request, |token, visible| {
        if let Some(rate) = meter.record(Instant::now()) {
            eprintln!("{} decode: {rate:.1} tok/s", timestamp());
        }
        if !visible {
            return if job.reply.is_closed() {
                ControlFlow::Break(())
            } else {
                ControlFlow::Continue(())
            };
        }
        match parser.push(token) {
            Ok(events) => {
                if send_all(events) && !parser.stopped() && !job.reply.is_closed() {
                    ControlFlow::Continue(())
                } else {
                    ControlFlow::Break(())
                }
            }
            Err(error) => {
                failure = Some(error);
                ControlFlow::Break(())
            }
        }
    });
    let last = match (failure, result) {
        (None, Ok(stats)) => match parser.finish() {
            Ok(events) => {
                send_all(events);
                Reply::Done(stats)
            }
            Err(error) => Reply::Failed(format!("{error:#}")),
        },
        (Some(error), _) | (None, Err(error)) => Reply::Failed(format!("{error:#}")),
    };
    // The client may have left; there is nobody else to tell.
    let _ = job.reply.send(last);
}

fn router(app: Arc<App>) -> Router {
    Router::new()
        .route("/v1/models", get(models))
        .route("/v1/chat/completions", post(chat))
        .route_layer(middleware::from_fn_with_state(app.clone(), guard))
        .route("/health", get(|| async { Json(json!({"status": "ok"})) }))
        .fallback(|| async { ApiError(StatusCode::NOT_FOUND, "unknown endpoint".into()) })
        .layer(DefaultBodyLimit::max(MAX_BODY_BYTES))
        .with_state(app)
}

/// Checks the API key, and on loopback the `Host` header, so that web pages cannot reach the
/// server through a rebound DNS name.
async fn guard(State(app): State<Arc<App>>, request: HttpRequest, next: Next) -> Response {
    match check_access(&app, request.headers()) {
        Ok(()) => next.run(request).await,
        Err(error) => error.into_response(),
    }
}

fn check_access(app: &App, headers: &HeaderMap) -> Result<(), ApiError> {
    let value = |name| headers.get(name).and_then(|v| v.to_str().ok());
    if app.loopback {
        let host = value(header::HOST).unwrap_or_default();
        let name =
            if host.ends_with(']') { host } else { host.rsplit_once(':').map_or(host, |h| h.0) };
        if !matches!(name, "localhost" | "127.0.0.1" | "[::1]") {
            return Err(ApiError(StatusCode::FORBIDDEN, "unexpected Host header".into()));
        }
    }
    if let Some(key) = &app.api_key {
        let given = value(header::AUTHORIZATION).and_then(|v| v.strip_prefix("Bearer "));
        if !given.is_some_and(|given| same_secret(given, key)) {
            return Err(ApiError(StatusCode::UNAUTHORIZED, "invalid API key".into()));
        }
    }
    Ok(())
}

/// Compares without revealing the position of the first difference.
fn same_secret(a: &str, b: &str) -> bool {
    a.len() == b.len() && a.bytes().zip(b.bytes()).fold(0, |d, (a, b)| d | (a ^ b)) == 0
}

async fn models(State(app): State<Arc<App>>) -> Json<Value> {
    Json(json!({"object": "list", "data": [{
        "id": MODEL_ID, "object": "model", "created": 0, "owned_by": "fermion-research",
        "context_length": app.max_context,
    }]}))
}

/// Optional number between `min` and `max`.
fn number(body: &Value, name: &str, [min, max]: [f64; 2]) -> Result<Option<f64>, ApiError> {
    match &body[name] {
        Value::Null => Ok(None),
        value => {
            value.as_f64().filter(|x| (min..=max).contains(x)).map(Some).ok_or_else(|| {
                ApiError::bad(format!("{name} must be a number from {min} to {max}"))
            })
        }
    }
}

/// Optional non-negative integer.
fn integer(body: &Value, name: &str) -> Result<Option<u64>, ApiError> {
    match &body[name] {
        Value::Null => Ok(None),
        value => value
            .as_u64()
            .map(Some)
            .ok_or_else(|| ApiError::bad(format!("{name} must be a non-negative integer"))),
    }
}

fn check_messages(messages: &[Value]) -> Result<(), ApiError> {
    for (i, message) in messages.iter().enumerate() {
        let role = message["role"].as_str().unwrap_or_default();
        if !matches!(role, "system" | "developer" | "user" | "assistant" | "tool") {
            return Err(ApiError::bad(format!("messages[{i}] has an unknown role")));
        }
        match &message["content"] {
            Value::Null | Value::String(_) => {}
            Value::Array(parts) => {
                let is_text = |part: &Value| {
                    part.is_string()
                        || (matches!(part["type"].as_str(), None | Some("text" | "input_text"))
                            && part["text"].is_string())
                };
                if !parts.iter().all(is_text) {
                    let message = format!("messages[{i}]: this server accepts text content only");
                    return Err(ApiError::bad(message));
                }
            }
            _ => return Err(ApiError::bad(format!("messages[{i}].content must be text"))),
        }
        let is_named = |call: &Value| call["function"]["name"].is_string();
        let calls = &message["tool_calls"];
        if !calls.is_null() && !calls.as_array().is_some_and(|calls| calls.iter().all(is_named)) {
            let message =
                format!("messages[{i}].tool_calls must be a list of named function calls");
            return Err(ApiError::bad(message));
        }
    }
    Ok(())
}

/// Validates an OpenAI request body and turns it into a generation request and stop strings.
fn parse_request(app: &App, body: &Value) -> Result<(Request, Vec<String>), ApiError> {
    let messages = body["messages"]
        .as_array()
        .filter(|m| !m.is_empty())
        .ok_or_else(|| ApiError::bad("messages must be a non-empty array"))?;
    check_messages(messages)?;
    if !matches!(body["n"].as_u64(), None | Some(1)) {
        return Err(ApiError::bad("n must be 1"));
    }
    let tools = match (&body["tools"], &body["tool_choice"]) {
        (_, Value::String(choice)) if choice == "none" => &[],
        (_, Value::Null) => body["tools"].as_array().map_or(&[][..], Vec::as_slice),
        (_, Value::String(choice)) if choice == "auto" => {
            body["tools"].as_array().map_or(&[][..], Vec::as_slice)
        }
        _ => return Err(ApiError::bad("tool_choice must be \"auto\" or \"none\"")),
    };
    let is_named = |tool: &Value| {
        tool["function"]["name"].is_string()
            || (tool["function"].is_null() && tool["name"].is_string())
    };
    if !tools.iter().all(is_named) {
        return Err(ApiError::bad("every tool needs a function name"));
    }
    let effort = match &body["reasoning_effort"] {
        Value::Null => app.defaults.effort,
        value => value.as_str().and_then(Effort::parse).ok_or_else(|| {
            ApiError::bad("reasoning_effort must be none, minimal, low, medium, high, xhigh or max")
        })?,
    };
    let stops = match &body["stop"] {
        Value::Null => Vec::new(),
        Value::String(stop) => vec![stop.clone()],
        Value::Array(stops) if stops.len() <= 16 && stops.iter().all(Value::is_string) => {
            stops.iter().filter_map(Value::as_str).map(str::to_owned).collect()
        }
        _ => return Err(ApiError::bad("stop must be a string or up to 16 strings")),
    };
    let max_new = match integer(body, "max_completion_tokens")? {
        Some(n) => Some(n),
        None => integer(body, "max_tokens")?,
    };
    if max_new == Some(0) {
        return Err(ApiError::bad("max_tokens must be at least 1"));
    }
    let max_new =
        max_new.map_or(app.defaults.max_new, |n| usize::try_from(n).unwrap_or(usize::MAX));
    let max_new = max_new.min(app.max_context);
    let prompt = app
        .tokenizer
        .encode_chat(messages, tools, effort)
        .map_err(|e| ApiError::bad(format!("{e:#}")))?;
    if prompt.len() >= app.max_context {
        return Err(ApiError::bad(format!(
            "the prompt has {} tokens, but the context holds {}",
            prompt.len(),
            app.max_context
        )));
    }
    let thinking_budget = integer(body, "thinking_budget")?
        .map_or(effort.thinking_budget(max_new), |n| usize::try_from(n).unwrap_or(usize::MAX));
    let request = Request {
        prompt,
        max_new,
        temperature: number(body, "temperature", [0.0, 2.0])?
            .map_or(app.defaults.temperature, |x| x as f32),
        top_p: number(body, "top_p", [0.0, 1.0])?.map_or(app.defaults.top_p, |x| x as f32),
        seed: integer(body, "seed")?,
        thinking_budget,
        has_tools: !tools.is_empty(),
    };
    Ok((request, stops))
}

fn usage(stats: &Stats) -> Value {
    json!({
        "prompt_tokens": stats.prompt_tokens,
        "completion_tokens": stats.new_tokens,
        "total_tokens": stats.prompt_tokens + stats.new_tokens,
        "prompt_tokens_details": {"cached_tokens": stats.cached_tokens},
    })
}

fn finish_reason(stats: &Stats, tool_calls: usize) -> &'static str {
    match stats.finish {
        Finish::Length => "length",
        Finish::Stop if tool_calls > 0 => "tool_calls",
        Finish::Stop => "stop",
    }
}

fn tool_call_json(id: &str, index: usize, name: &str, arguments: &str) -> Value {
    json!({"index": index, "id": format!("call_{id}_{index}"), "type": "function",
           "function": {"name": name, "arguments": arguments}})
}

async fn chat(
    State(app): State<Arc<App>>,
    body: Result<Json<Value>, JsonRejection>,
) -> Result<Response, ApiError> {
    let Json(body) = body.map_err(|e| ApiError(e.status(), e.body_text()))?;
    let stream = body["stream"].as_bool().unwrap_or(false);
    let include_usage = body["stream_options"]["include_usage"].as_bool().unwrap_or(false);
    let parse = {
        let app = app.clone();
        tokio::task::spawn_blocking(move || parse_request(&app, &body))
    };
    let (request, stops) =
        parse.await.map_err(|e| ApiError(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))??;
    let (reply, replies) = mpsc::unbounded_channel();
    app.jobs.try_send(Job { request, stops, reply }).map_err(|_| {
        ApiError(StatusCode::SERVICE_UNAVAILABLE, "too many requests are waiting".into())
    })?;
    let id = format!("{:016x}", fastrand::u64(..));
    let created = SystemTime::now().duration_since(UNIX_EPOCH).map_or(0, |d| d.as_secs());
    if stream {
        let events = stream_reply(replies, id, created, include_usage);
        return Ok(Sse::new(events).keep_alive(sse::KeepAlive::default()).into_response());
    }
    whole_reply(replies, &id, created).await.map(IntoResponse::into_response)
}

async fn whole_reply(
    mut replies: mpsc::UnboundedReceiver<Reply>,
    id: &str,
    created: u64,
) -> Result<Json<Value>, ApiError> {
    let (mut thinking, mut text, mut calls) = (String::new(), String::new(), Vec::new());
    while let Some(reply) = replies.recv().await {
        match reply {
            Reply::Event(Event::Thinking(part)) => thinking.push_str(&part),
            Reply::Event(Event::Text(part)) => text.push_str(&part),
            Reply::Event(Event::ToolCall { name, arguments }) => {
                calls.push(tool_call_json(id, calls.len(), &name, &arguments));
            }
            Reply::Done(stats) => {
                let content =
                    if text.is_empty() && !calls.is_empty() { Value::Null } else { text.into() };
                let mut message = json!({"role": "assistant", "content": content});
                if !thinking.is_empty() {
                    message["reasoning_content"] = thinking.into();
                }
                let reason = finish_reason(&stats, calls.len());
                if !calls.is_empty() {
                    message["tool_calls"] = calls.into();
                }
                return Ok(Json(json!({
                    "id": format!("chatcmpl-{id}"), "object": "chat.completion",
                    "created": created, "model": MODEL_ID,
                    "choices": [{"index": 0, "message": message, "finish_reason": reason}],
                    "usage": usage(&stats),
                })));
            }
            Reply::Failed(message) => {
                return Err(ApiError(StatusCode::INTERNAL_SERVER_ERROR, message));
            }
        }
    }
    Err(ApiError(StatusCode::INTERNAL_SERVER_ERROR, "the model thread stopped".into()))
}

fn stream_reply(
    replies: mpsc::UnboundedReceiver<Reply>,
    id: String,
    created: u64,
    include_usage: bool,
) -> impl Stream<Item = Result<sse::Event, Infallible>> {
    let chunk = {
        let id = id.clone();
        move |choices: Value| {
            json!({"id": format!("chatcmpl-{id}"), "object": "chat.completion.chunk",
                   "created": created, "model": MODEL_ID, "choices": choices})
        }
    };
    let delta = |delta: Value| json!([{"index": 0, "delta": delta, "finish_reason": null}]);
    let first = chunk(delta(json!({"role": "assistant", "content": ""}))).to_string();
    let mut calls = 0;
    let rest = UnboundedReceiverStream::new(replies).flat_map(move |reply| {
        let payloads = match reply {
            Reply::Event(Event::Thinking(text)) => {
                vec![chunk(delta(json!({"reasoning_content": text}))).to_string()]
            }
            Reply::Event(Event::Text(text)) => {
                vec![chunk(delta(json!({"content": text}))).to_string()]
            }
            Reply::Event(Event::ToolCall { name, arguments }) => {
                let call = tool_call_json(&id, calls, &name, &arguments);
                calls += 1;
                vec![chunk(delta(json!({"tool_calls": [call]}))).to_string()]
            }
            Reply::Done(stats) => {
                let reason = finish_reason(&stats, calls);
                let end = json!([{"index": 0, "delta": {}, "finish_reason": reason}]);
                let mut payloads = vec![chunk(end).to_string()];
                if include_usage {
                    let mut last = chunk(json!([]));
                    last["usage"] = usage(&stats);
                    payloads.push(last.to_string());
                }
                payloads.push("[DONE]".to_owned());
                payloads
            }
            Reply::Failed(message) => {
                vec![json!({"error": {"message": message, "type": "server_error"}}).to_string()]
            }
        };
        stream::iter(payloads)
    });
    stream::iter([first]).chain(rest).map(|data| Ok(sse::Event::default().data(data)))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn numbers_are_range_checked() {
        let body = json!({"a": 0.5, "b": 3, "c": "x", "d": -1});
        assert_eq!(number(&body, "a", [0.0, 2.0]).ok(), Some(Some(0.5)));
        assert_eq!(number(&body, "missing", [0.0, 2.0]).ok(), Some(None));
        assert!(number(&body, "b", [0.0, 2.0]).is_err());
        assert!(number(&body, "c", [0.0, 2.0]).is_err());
        assert!(integer(&body, "d").is_err());
    }

    #[test]
    fn only_text_messages_are_accepted() {
        let ok = json!([{"role": "user", "content": [{"type": "text", "text": "hi"}]},
                        {"role": "assistant", "content": null}]);
        assert!(check_messages(ok.as_array().unwrap()).is_ok());
        for bad in [
            json!([{"role": "user", "content": [{"type": "image_url", "image_url": {}}]}]),
            json!([{"role": "wizard", "content": "hi"}]),
            json!([{"role": "user", "content": 3}]),
            json!(["hi"]),
            json!([{"role": "assistant", "tool_calls": ["f"]}]),
        ] {
            assert!(check_messages(bad.as_array().unwrap()).is_err(), "{bad}");
        }
    }

    #[test]
    fn speed_is_reported_once_per_interval() {
        let (mut meter, start) = (SpeedMeter::default(), Instant::now());
        // Ten tokens per second, then twenty.
        let slow = (0..=50).map(|i| i * 100);
        let fast = (1..=100).map(|i| 5000 + i * 50);
        let rates: Vec<f64> = slow
            .chain(fast)
            .filter_map(|ms| meter.record(start + Duration::from_millis(ms)))
            .collect();
        assert_eq!(rates, [10.0, 20.0]);
    }

    #[test]
    fn secrets_compare_exactly() {
        assert!(same_secret("abc", "abc"));
        assert!(!same_secret("abc", "abd") && !same_secret("abc", "ab"));
    }
}
