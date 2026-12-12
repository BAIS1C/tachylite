use crate::chat_format::{ChatFormat, Message, Role};
use axum::body::{Body, Bytes};
use axum::extract::{DefaultBodyLimit, State};
use axum::http::{HeaderMap, StatusCode, header};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use serde::Deserialize;
use serde_json::{Value, json};
use std::collections::BTreeMap;
use std::ffi::{OsStr, OsString};
use std::io;
use std::net::Ipv4Addr;
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use subtle::ConstantTimeEq;
use tachylite_blackwell::qwen4;
use tokio::net::TcpListener;
use tokio::sync::{mpsc, oneshot};

const ALIAS: &str = "tachylite";
const QWEN4_EXPERT_SLOTS: u32 = 40 * 256;

struct Launch {
    port: u16,
    bearer: String,
    model: PathBuf,
    context: i32,
    options: qwen4::ManagedOptions,
}

impl Launch {
    fn parse(args: impl IntoIterator<Item = OsString>) -> Result<Self, &'static str> {
        let mut values = BTreeMap::new();
        let mut args = args.into_iter();
        while let Some(option) = args.next() {
            let option = option.into_string().map_err(|_| "invalid launch flag")?;
            let value = args.next().ok_or("missing launch flag value")?;
            if values.insert(option, value).is_some() {
                return Err("duplicate launch flag");
            }
        }
        if values.remove("--mmproj").is_some() {
            return Err("external projectors are unavailable in native Qwen4 text chat");
        }
        let model = PathBuf::from(values.remove("--model").ok_or("missing model path")?);
        if !model.is_absolute()
            || model.extension() != Some(OsStr::new("basalt"))
            || !model.is_file()
        {
            return Err("a readable absolute .basalt model path is required");
        }
        let mut take = |key: &str| {
            values
                .remove(key)
                .and_then(|value| value.into_string().ok())
        };
        if take("--host").as_deref() != Some("127.0.0.1") {
            return Err("only IPv4 loopback listening is supported");
        }
        let port = take("--port")
            .and_then(|value| value.parse().ok())
            .filter(|port| *port != 0)
            .ok_or("invalid port")?;
        let bearer = take("--api-key")
            .filter(|key| key.len() == 64 && key.bytes().all(|byte| byte.is_ascii_hexdigit()))
            .ok_or("a 64-digit per-launch bearer is required")?;
        let context = positive(take("--ctx-size"))
            .and_then(|size| i32::try_from(size.get()).ok())
            .filter(|size| *size > 1)
            .ok_or("invalid context size")?;
        let batch = positive(take("--batch-size")).ok_or("invalid batch size")?;
        let prefill = match take("--ubatch-size") {
            None => batch,
            Some(size) => positive(Some(size))
                .filter(|size| *size <= batch)
                .ok_or("invalid microbatch size")?,
        };
        let ple = take("--ple-io")
            .filter(|mode| matches!(mode.as_str(), "ram" | "direct"))
            .ok_or("native Qwen4 PLE placement must be ram or direct")?;
        if take("--kv").as_deref() != Some("fp16") || take("--draft-mode").as_deref() != Some("off")
        {
            return Err("native Qwen4 requires FP16 KV and draft mode off");
        }
        let expert_cache = match take("--expert-cache") {
            None => None,
            Some(size) => Some(
                positive(Some(size))
                    .filter(|size| size.get() <= QWEN4_EXPERT_SLOTS)
                    .ok_or("invalid expert cache size")?,
            ),
        };
        if !values.is_empty() {
            return Err("unknown launch flag");
        }
        Ok(Self {
            port,
            bearer,
            model,
            context,
            options: qwen4::ManagedOptions {
                prefill,
                direct_ple: ple == "direct",
                expert_cache,
            },
        })
    }
}

fn positive(value: Option<String>) -> Option<std::num::NonZeroU32> {
    value?.parse().ok()
}

struct Server {
    bearer: String,
    context: usize,
    gpu_uuid: String,
    loaded: Arc<AtomicBool>,
    requests: mpsc::Sender<Work>,
}

impl Server {
    fn authorized(&self, headers: &HeaderMap) -> bool {
        headers
            .get(header::AUTHORIZATION)
            .and_then(|value| value.as_bytes().strip_prefix(b"Bearer "))
            .is_some_and(|key| bool::from(key.ct_eq(self.bearer.as_bytes())))
    }
}

pub(crate) async fn run() -> io::Result<()> {
    let launch = Launch::parse(std::env::args_os().skip(1)).map_err(io::Error::other)?;
    let gpu_uuid = std::env::var("EVERYWEAR_GPU_UUID_PIN")
        .map_err(|_| io::Error::other("missing managed GPU UUID pin"))?;
    let listener = TcpListener::bind((Ipv4Addr::LOCALHOST, launch.port)).await?;
    let (requests, mut queue) = mpsc::channel::<Work>(1);
    let loaded = Arc::new(AtomicBool::new(false));
    let server = Arc::new(Server {
        bearer: launch.bearer,
        context: launch.context as usize,
        gpu_uuid: gpu_uuid.clone(),
        loaded: Arc::clone(&loaded),
        requests,
    });

    let mut worker = tokio::task::spawn_blocking(move || -> io::Result<()> {
        let format = ChatFormat::load(&launch.model)
            .map_err(|error| io::Error::other(format!("Qwen4 tokenizer: {error}")))?;
        qwen4::with_managed_session(
            &launch.model,
            &gpu_uuid,
            launch.context,
            launch.options,
            |session| {
                loaded.store(true, Ordering::Release);
                while let Some(work) = queue.blocking_recv() {
                    work.run(&format, session, launch.context as usize);
                }
                loaded.store(false, Ordering::Release);
                Ok(())
            },
        )
        .map_err(io::Error::other)
    });

    let routes = Router::new()
        .route("/health", get(health))
        .route("/capabilities", get(capabilities))
        .route("/v1/residency", get(residency))
        .route("/v1/chat/completions", post(chat))
        .layer(DefaultBodyLimit::max(1024 * 1024))
        .with_state(server);
    tokio::select! {
        result = axum::serve(listener, routes) => result,
        result = &mut worker => result.map_err(io::Error::other)?,
    }
}

async fn health(State(server): State<Arc<Server>>, headers: HeaderMap) -> Response {
    if !server.authorized(&headers) {
        return StatusCode::UNAUTHORIZED.into_response();
    }
    if !server.loaded.load(Ordering::Acquire) {
        return StatusCode::SERVICE_UNAVAILABLE.into_response();
    }
    Json(json!({"status": "ok", "service": ALIAS, "loaded": true})).into_response()
}

async fn capabilities(State(server): State<Arc<Server>>, headers: HeaderMap) -> Response {
    if !server.authorized(&headers) {
        return StatusCode::UNAUTHORIZED.into_response();
    }
    Json(json!({
        "service": ALIAS, "backend": "native-qwen4", "backendVersion": env!("CARGO_PKG_VERSION"),
        "target": "nvidia-blackwell", "chat": true, "stream": true, "images": false,
        "reasoning": false, "sampling": "greedy", "contextSize": server.context
    }))
    .into_response()
}

async fn residency(State(server): State<Arc<Server>>, headers: HeaderMap) -> Response {
    if !server.authorized(&headers) {
        return StatusCode::UNAUTHORIZED.into_response();
    }
    if !server.loaded.load(Ordering::Acquire) {
        return StatusCode::SERVICE_UNAVAILABLE.into_response();
    }
    Json(json!({
        "source": "native-qwen4", "state": "loaded", "deviceUuid": server.gpu_uuid,
        "pid": std::process::id()
    }))
    .into_response()
}

#[derive(Deserialize)]
struct ChatRequest {
    messages: Vec<Message>,
    max_tokens: usize,
    #[serde(default)]
    stream: bool,
    #[serde(default)]
    temperature: f64,
    #[serde(default)]
    enable_thinking: bool,
    #[serde(default)]
    chat_template_kwargs: ChatTemplateOptions,
    tools: Option<Value>,
}

#[derive(Default, Deserialize)]
struct ChatTemplateOptions {
    #[serde(default)]
    enable_thinking: bool,
}

struct Work {
    request: ChatRequest,
    accepted: oneshot::Sender<Result<(), &'static str>>,
    events: mpsc::Sender<ChatEvent>,
}

enum ChatEvent {
    Text(String),
    Complete {
        finish: &'static str,
        usage: Value,
        timings: Value,
    },
    Failed,
}

impl Work {
    fn run(self, format: &ChatFormat, session: &mut qwen4::Session, context: usize) {
        if self.accepted.is_closed() || self.events.is_closed() {
            return;
        }
        let ids = match format.render(&self.request.messages) {
            Ok(ids) if ids.len().saturating_add(self.request.max_tokens) <= context => ids,
            Ok(_) => {
                let _ = self
                    .accepted
                    .send(Err("the prompt and output exceed the context"));
                return;
            }
            Err(_) => {
                let _ = self
                    .accepted
                    .send(Err("could not tokenize the Qwen4 prompt"));
                return;
            }
        };
        if self.accepted.send(Ok(())).is_err() {
            return;
        }

        let mut pending = Vec::new();
        let turn = session.generate_chat_cancellable(
            qwen4::TokenRequest {
                ids: &ids,
                output_limit: self.request.max_tokens,
                stop_tokens: &format.stop,
            },
            &[],
            |token| {
                if self.events.is_closed() {
                    return false;
                }
                let Some(bytes) = token.and_then(|id| format.bytes(id)) else {
                    return true;
                };
                pending.extend_from_slice(bytes);
                let text = take_utf8(&mut pending);
                text.is_empty() || self.events.blocking_send(ChatEvent::Text(text)).is_ok()
            },
        );
        let outcome = match turn {
            Ok(outcome) => outcome,
            Err(qwen4::Error::Cancelled) => return,
            Err(error) => {
                eprintln!("tachylite-server: {error}");
                let _ = self.events.blocking_send(ChatEvent::Failed);
                return;
            }
        };
        if !pending.is_empty()
            && self
                .events
                .blocking_send(ChatEvent::Text(
                    String::from_utf8_lossy(&pending).into_owned(),
                ))
                .is_err()
        {
            return;
        }
        let finish = if outcome
            .turn
            .tokens
            .last()
            .is_some_and(|token| format.stop.contains(token))
        {
            "stop"
        } else {
            "length"
        };
        let completion = outcome.turn.tokens.len();
        let _ = self.events.blocking_send(ChatEvent::Complete {
            finish,
            usage: json!({
                "prompt_tokens": ids.len(),
                "completion_tokens": completion,
                "total_tokens": ids.len() + completion
            }),
            timings: json!({
                "cache_n": outcome.cached_prompt_tokens,
                "prompt_n": ids.len().saturating_sub(1 + outcome.cached_prompt_tokens),
                "prompt_ms": outcome.turn.prefill.as_secs_f64() * 1000.0,
                "predicted_n": completion,
                "predicted_ms": outcome.turn.decode.as_secs_f64() * 1000.0
            }),
        });
    }
}

// Keep only an incomplete trailing UTF-8 sequence for the next token.
fn take_utf8(pending: &mut Vec<u8>) -> String {
    let mut text = String::new();
    let mut consumed = 0;
    while consumed < pending.len() {
        match std::str::from_utf8(&pending[consumed..]) {
            Ok(rest) => {
                text.push_str(rest);
                consumed = pending.len();
            }
            Err(error) => {
                let valid = error.valid_up_to();
                text.push_str(std::str::from_utf8(&pending[consumed..consumed + valid]).unwrap());
                consumed += valid;
                let Some(invalid) = error.error_len() else {
                    break;
                };
                text.push('\u{fffd}');
                consumed += invalid;
            }
        }
    }
    pending.drain(..consumed);
    text
}

fn bad_request(message: &'static str) -> Response {
    (
        StatusCode::BAD_REQUEST,
        Json(json!({"error": {"message": message}})),
    )
        .into_response()
}

async fn chat(State(server): State<Arc<Server>>, headers: HeaderMap, bytes: Bytes) -> Response {
    if !server.authorized(&headers) {
        return StatusCode::UNAUTHORIZED.into_response();
    }
    if !server.loaded.load(Ordering::Acquire) {
        return StatusCode::SERVICE_UNAVAILABLE.into_response();
    }
    let Ok(request) = serde_json::from_slice::<ChatRequest>(&bytes) else {
        return bad_request("a Qwen4 text completion request is required");
    };
    if request.messages.is_empty()
        || !matches!(
            request.messages.last().map(|message| message.role),
            Some(Role::User)
        )
        || request.max_tokens == 0
        || request.max_tokens >= server.context
    {
        return bad_request("a user turn and an output budget within the context are required");
    }
    if request.temperature != 0.0
        || request.enable_thinking
        || request.chat_template_kwargs.enable_thinking
        || request.tools.is_some()
    {
        return bad_request("native Qwen4 supports greedy text chat with thinking disabled");
    }

    let streaming = request.stream;
    let (accepted, checked) = oneshot::channel();
    let (events, mut output) = mpsc::channel(16);
    match server.requests.try_send(Work {
        request,
        accepted,
        events,
    }) {
        Ok(()) => {}
        Err(mpsc::error::TrySendError::Full(_)) => {
            return StatusCode::TOO_MANY_REQUESTS.into_response();
        }
        Err(mpsc::error::TrySendError::Closed(_)) => {
            return StatusCode::SERVICE_UNAVAILABLE.into_response();
        }
    }
    match checked.await {
        Ok(Ok(())) => {}
        Ok(Err(message)) => return bad_request(message),
        Err(_) => return StatusCode::SERVICE_UNAVAILABLE.into_response(),
    }
    if streaming {
        let events = futures_util::stream::unfold(Some(output), |receiver| async {
            let mut receiver = receiver?;
            let event = match receiver.recv().await {
                Some(ChatEvent::Text(content)) => {
                    let chunk = json!({"object": "chat.completion.chunk", "model": ALIAS,
                        "choices": [{"index": 0, "delta": {"content": content}}]});
                    return Some((Ok(format!("data: {chunk}\n\n")), Some(receiver)));
                }
                Some(ChatEvent::Complete {
                    finish,
                    usage,
                    timings,
                }) => {
                    let chunk = json!({"object": "chat.completion.chunk", "model": ALIAS,
                        "choices": [{"index": 0, "delta": {}, "finish_reason": finish}],
                        "usage": usage, "timings": timings});
                    Ok(format!("data: {chunk}\n\ndata: [DONE]\n\n"))
                }
                _ => Err(io::Error::other("native Qwen4 turn failed")),
            };
            Some((event, None))
        });
        return (
            [(header::CONTENT_TYPE, "text/event-stream")],
            Body::from_stream(events),
        )
            .into_response();
    }

    let mut content = String::new();
    while let Some(event) = output.recv().await {
        match event {
            ChatEvent::Text(text) => content.push_str(&text),
            ChatEvent::Complete {
                finish,
                usage,
                timings,
            } => {
                return Json(json!({
                    "object": "chat.completion", "model": ALIAS,
                    "choices": [{"index": 0, "message": {"role": "assistant", "content": content},
                        "finish_reason": finish}],
                    "usage": usage, "timings": timings
                }))
                .into_response();
            }
            ChatEvent::Failed => break,
        }
    }
    StatusCode::INTERNAL_SERVER_ERROR.into_response()
}
