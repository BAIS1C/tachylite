#[cfg(any(
    feature = "portable",
    all(windows, any(feature = "native-v2", feature = "native-qwen4"))
))]
use crate::launch::LaunchConfig;
#[cfg(feature = "native-v2")]
use crate::parsers::{ParsedToolCall, StreamDelta, StreamParser, parse_assistant_output};
#[cfg(not(feature = "native-v2"))]
use crate::parsers::{ParsedToolCall, parse_assistant_output};
use axum::body::{Body, Bytes};
use axum::extract::{DefaultBodyLimit, State};
use axum::http::{HeaderMap, StatusCode, header};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use serde::Deserialize;
use serde_json::{Value, json};
use std::io;
#[cfg(any(
    test,
    feature = "portable",
    all(windows, any(feature = "native-v2", feature = "native-qwen4"))
))]
use std::net::Ipv4Addr;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use subtle::ConstantTimeEq;
use tachylite_blackwell::v2::{SamplingConfigV2, TelemetryV2};
#[cfg(any(
    test,
    feature = "portable",
    all(windows, any(feature = "native-v2", feature = "native-qwen4"))
))]
use tokio::net::TcpListener;
use tokio::sync::{mpsc, oneshot};

const ALIAS: &str = "tachylite";
pub const MAX_BODY_BYTES: usize = 16 * 1024 * 1024;
const MAX_VRAM_RESERVE_MIB: i64 = 262_144;

#[derive(Clone)]
pub(crate) struct Server {
    bearer: String,
    context: usize,
    gpu_uuid: String,
    backend_name: &'static str,
    supports_v2_features: bool,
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

pub(crate) fn build_router(server: Arc<Server>) -> Router {
    Router::new()
        .route("/health", get(health))
        .route("/capabilities", get(capabilities))
        .route("/v1/residency", get(residency))
        .route("/v1/status", get(status))
        .route("/v1/vram", get(vram_status).post(vram))
        .route("/v1/kv/trim", post(kv_trim))
        .route("/v1/chat/completions", post(chat))
        .layer(DefaultBodyLimit::max(MAX_BODY_BYTES))
        .with_state(server)
}

#[cfg(any(
    feature = "portable",
    all(windows, any(feature = "native-v2", feature = "native-qwen4"))
))]
pub(crate) async fn run() -> io::Result<()> {
    let launch = LaunchConfig::parse(std::env::args_os().skip(1)).map_err(io::Error::other)?;
    #[cfg(feature = "portable")]
    if launch.strata_bin.is_some() {
        let gpu_uuid =
            std::env::var("EVERYWEAR_GPU_UUID_PIN").unwrap_or_else(|_| "portable".into());
        let listener = TcpListener::bind((Ipv4Addr::LOCALHOST, launch.port)).await?;
        let (requests, queue) = mpsc::channel::<Work>(1);
        let loaded = Arc::new(AtomicBool::new(false));
        let server = Arc::new(Server {
            bearer: launch.bearer.clone(),
            context: launch.context as usize,
            gpu_uuid,
            backend_name: "portable-strata",
            supports_v2_features: true,
            loaded: Arc::clone(&loaded),
            requests,
        });
        let mut worker = crate::portable_worker::spawn_worker(launch, loaded, queue);
        let routes = build_router(server);
        return tokio::select! {
            result = axum::serve(listener, routes) => result,
            result = &mut worker => result.map_err(io::Error::other)?,
        };
    }

    #[cfg(all(windows, any(feature = "native-v2", feature = "native-qwen4")))]
    {
        let gpu_uuid = std::env::var("EVERYWEAR_GPU_UUID_PIN")
            .map_err(|_| io::Error::other("missing managed GPU UUID pin"))?;
        let listener = TcpListener::bind((Ipv4Addr::LOCALHOST, launch.port)).await?;
        let (requests, queue) = mpsc::channel::<Work>(1);
        let loaded = Arc::new(AtomicBool::new(false));
        let supports_v2 = cfg!(feature = "native-v2");
        let backend_name = if supports_v2 {
            "native-v2"
        } else {
            "native-qwen4"
        };
        let server = Arc::new(Server {
            bearer: launch.bearer.clone(),
            context: launch.context as usize,
            gpu_uuid: gpu_uuid.clone(),
            backend_name,
            supports_v2_features: supports_v2,
            loaded: Arc::clone(&loaded),
            requests,
        });

        let mut worker = spawn_worker(launch, gpu_uuid, loaded, queue);
        let routes = build_router(server);
        tokio::select! {
            result = axum::serve(listener, routes) => result,
            result = &mut worker => result.map_err(io::Error::other)?,
        }
    }

    #[cfg(not(all(windows, any(feature = "native-v2", feature = "native-qwen4"))))]
    {
        let _ = launch;
        Err(io::Error::other(
            "portable mode requires --strata-bin <path> and a .gguf model",
        ))
    }
}

#[cfg(feature = "native-v2")]
fn spawn_worker(
    launch: LaunchConfig,
    gpu_uuid: String,
    loaded: Arc<AtomicBool>,
    mut queue: mpsc::Receiver<Work>,
) -> tokio::task::JoinHandle<io::Result<()>> {
    use tachylite_blackwell::native_v2::{self, ManagedOptionsV2};

    tokio::task::spawn_blocking(move || -> io::Result<()> {
        let uuids: Vec<&str> = gpu_uuid.split(',').collect();
        let opts = ManagedOptionsV2 {
            prefill: Some(launch.prefill),
            direct_ple: launch.direct_ple,
            kv: launch.kv,
            draft_mode: launch.draft_mode,
            spec: launch.spec,
            expert_cache: launch.expert_cache,
            vram_reserve_mib: launch.vram_reserve_mib,
            ram_reserve_mib: launch.ram_reserve_mib,
            gpu_mode: launch.gpu_mode,
        };
        native_v2::with_session(&launch.model, &uuids, launch.context, &opts, |session| {
            loaded.store(true, Ordering::Release);
            while let Some(work) = queue.blocking_recv() {
                match work {
                    Work::Status { reply } => {
                        let res = session
                            .telemetry()
                            .map_err(|e| format!("telemetry failed: {e}"));
                        let _ = reply.send(res);
                    }
                    Work::Vram {
                        vram_reserve_mib,
                        reply,
                    } => {
                        let res = session
                            .set_vram_reserve(vram_reserve_mib)
                            .map_err(|e| format!("vram reserve failed: {e}"));
                        let _ = reply.send(res);
                    }
                    #[cfg(feature = "portable")]
                    Work::VramQuery { reply, .. } => {
                        let _ = reply.send(Err("vram query requires portable backend".into()));
                    }
                    Work::KvTrim { positions, reply } => {
                        let res = session
                            .kv_trim(positions)
                            .and_then(|()| session.telemetry())
                            .map(|t| t.experts_by_card.first().map_or(0, |c| c.slots))
                            .map_err(|e| format!("kv trim failed: {e}"));
                        let _ = reply.send(res);
                    }
                    Work::Chat(chat_work) => {
                        run_v2_chat(chat_work, session, launch.context as usize);
                    }
                }
            }
            loaded.store(false, Ordering::Release);
            Ok(())
        })
        .map_err(io::Error::other)
    })
}

#[cfg(feature = "native-v2")]
fn run_v2_chat(
    work: ChatWork,
    session: &mut tachylite_blackwell::native_v2::SessionV2,
    context: usize,
) {
    use tachylite_blackwell::native_v2::ChatMessageV2;

    if work.accepted.is_closed() || work.events.is_closed() {
        return;
    }
    let is_muse = session.info().arch == crate::muse_glimmer::ARCHITECTURE;
    let tools_slice = work.tools.as_deref().unwrap_or(&[]);
    let ids = if is_muse {
        let muse_messages: Vec<crate::muse_glimmer::MuseMessage<'_>> = work
            .messages
            .iter()
            .map(|m| crate::muse_glimmer::MuseMessage {
                role: &m.role,
                content: &m.content,
                reasoning: m.reasoning_content.as_deref(),
                tool_calls_json: m.tool_calls_json.as_deref(),
                tool_name: m.name.as_deref(),
            })
            .collect();
        let today = crate::muse_glimmer::civil_date(
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map_or(0, |d| d.as_secs()),
        );
        let prompt = match crate::muse_glimmer::render_prompt(
            &muse_messages,
            tools_slice,
            crate::muse_glimmer::reasoning_strength(work.enable_thinking),
            &today,
        ) {
            Ok(p) => p,
            Err(msg) => {
                let _ = work.accepted.send(Err(msg));
                return;
            }
        };
        match session.encode_text(&prompt, true) {
            Ok(ids) if ids.len().saturating_add(work.max_tokens) <= context => ids,
            Ok(_) => {
                let _ = work
                    .accepted
                    .send(Err("the prompt and output exceed the context"));
                return;
            }
            Err(_) => {
                let _ = work.accepted.send(Err("could not tokenize the prompt"));
                return;
            }
        }
    } else {
        let messages: Vec<ChatMessageV2> = work
            .messages
            .iter()
            .map(|m| ChatMessageV2 {
                role: m.role.clone(),
                content: m.content.clone(),
                reasoning_content: m.reasoning_content.clone(),
                tool_calls_json: m.tool_calls_json.clone(),
            })
            .collect();
        let tools_json = work
            .tools
            .as_ref()
            .and_then(|tools| serde_json::to_string(tools).ok());
        match session.format_chat(&messages, tools_json.as_deref(), work.enable_thinking) {
            Ok(ids) if ids.len().saturating_add(work.max_tokens) <= context => ids,
            Ok(_) => {
                let _ = work
                    .accepted
                    .send(Err("the prompt and output exceed the context"));
                return;
            }
            Err(_) => {
                let _ = work.accepted.send(Err("could not tokenize the prompt"));
                return;
            }
        }
    };
    if work.accepted.send(Ok(())).is_err() {
        return;
    }

    let stop_tokens = session.info().stop_tokens.clone();
    let mut parser = StreamParser::new(work.enable_thinking);
    let mut muse_parser = is_muse.then(|| crate::muse_glimmer::MuseParser::new(tools_slice));
    let mut emitted_tools: Vec<ParsedToolCall> = Vec::new();

    let turn = session.generate_cancellable_text(
        &ids,
        work.max_tokens,
        &stop_tokens,
        work.sampling,
        true,
        |token, piece| {
            if work.events.is_closed() {
                return false;
            }
            let Some(tok) = token else {
                return true;
            };
            if stop_tokens.contains(&tok) || piece.is_empty() {
                return true;
            }
            let deltas = if let Some(mp) = muse_parser.as_mut() {
                mp.push(piece)
            } else {
                parser.push(piece)
            };
            for delta in deltas {
                let ev = match delta {
                    StreamDelta::Reasoning(s) => ChatEvent::Reasoning(s),
                    StreamDelta::Content(s) => ChatEvent::Text(s),
                    StreamDelta::ToolCall(tc) => {
                        emitted_tools.push(tc.clone());
                        ChatEvent::ToolCall(tc)
                    }
                };
                if work.events.blocking_send(ev).is_err() {
                    return false;
                }
            }
            true
        },
    );

    let outcome = match turn {
        Ok(outcome) => outcome,
        Err(tachylite_blackwell::native_v2::Error::Cancelled) => return,
        Err(error) => {
            eprintln!("tachylite-server: {error}");
            let _ = work.events.blocking_send(ChatEvent::Failed);
            return;
        }
    };

    let trailing = if let Some(mp) = muse_parser.as_mut() {
        mp.finish()
    } else {
        parser.finish()
    };
    for delta in trailing {
        let ev = match delta {
            StreamDelta::Reasoning(s) => ChatEvent::Reasoning(s),
            StreamDelta::Content(s) => ChatEvent::Text(s),
            StreamDelta::ToolCall(tc) => {
                emitted_tools.push(tc.clone());
                ChatEvent::ToolCall(tc)
            }
        };
        if work.events.blocking_send(ev).is_err() {
            return;
        }
    }

    let hit_stop = outcome
        .tokens
        .last()
        .is_some_and(|t| stop_tokens.contains(t));
    let finish = if !emitted_tools.is_empty() && hit_stop {
        "tool_calls"
    } else if hit_stop {
        "stop"
    } else {
        "length"
    };
    let completion = outcome.tokens.len();
    let _ = work.events.blocking_send(ChatEvent::Complete {
        finish,
        usage: json!({
            "prompt_tokens": ids.len(),
            "completion_tokens": completion,
            "total_tokens": ids.len() + completion
        }),
        timings: json!({
            "cache_n": outcome.cached_prompt_tokens,
            "prompt_n": ids.len().saturating_sub(1 + outcome.cached_prompt_tokens),
            "prompt_ms": outcome.prefill.as_secs_f64() * 1000.0,
            "predicted_n": completion,
            "predicted_ms": outcome.decode.as_secs_f64() * 1000.0,
            "draft_offered": outcome.draft_offered,
            "draft_accepted": outcome.draft_accepted
        }),
    });
}

#[cfg(all(feature = "native-qwen4", not(feature = "native-v2")))]
fn spawn_worker(
    launch: LaunchConfig,
    gpu_uuid: String,
    loaded: Arc<AtomicBool>,
    mut queue: mpsc::Receiver<Work>,
) -> tokio::task::JoinHandle<io::Result<()>> {
    use crate::chat_format::{ChatFormat, Message, Role};
    use tachylite_blackwell::qwen4;

    tokio::task::spawn_blocking(move || -> io::Result<()> {
        if !matches!(
            launch.kv,
            tachylite_blackwell::v2::KvPrecisionV2::Fp16
        ) || !matches!(
            launch.draft_mode,
            tachylite_blackwell::v2::DraftModeV2::Off
        ) {
            return Err(io::Error::other(
                "native-qwen4 requires FP16 KV and draft mode off",
            ));
        }
        let format = ChatFormat::load(&launch.model)
            .map_err(|error| io::Error::other(format!("Qwen4 tokenizer: {error}")))?;
        let options = qwen4::ManagedOptions {
            prefill: launch.prefill,
            direct_ple: launch.direct_ple,
            expert_cache: launch.expert_cache,
            vram_reserve_mib: launch.vram_reserve_mib,
        };
        qwen4::with_managed_session(
            &launch.model,
            &gpu_uuid,
            launch.context,
            options,
            |session| {
                loaded.store(true, Ordering::Release);
                while let Some(work) = queue.blocking_recv() {
                    match work {
                        Work::Status { reply } => {
                            let _ = reply.send(Ok(TelemetryV2 {
                                arch: "qwen4exp".into(),
                                context_size: launch.context,
                                kv_precision: "fp16".into(),
                                kv_bytes: -1,
                                elastic_kv_ceiling: -1,
                                experts_by_card: Vec::new(),
                                off_card_expert_share: 0.0,
                                tier_hits: Default::default(),
                                drafter_active: false,
                                max_window: 1,
                            }));
                        }
                        Work::Vram { reply, .. } => {
                            let _ = reply.send(Err("vram reserve adjustment requires native-v2".into()));
                        }
                        #[cfg(feature = "portable")]
                        Work::VramQuery { reply, .. } => {
                            let _ = reply.send(Err("vram query requires portable backend".into()));
                        }
                        Work::KvTrim { reply, .. } => {
                            let _ = reply.send(Err("kv trim requires native-v2".into()));
                        }
                        Work::Chat(chat_work) => {
                            if chat_work.accepted.is_closed() || chat_work.events.is_closed() {
                                continue;
                            }
                            if !chat_work.sampling.is_greedy()
                                || chat_work.enable_thinking
                                || chat_work.tools.is_some()
                            {
                                let _ = chat_work.accepted.send(Err(
                                    "native Qwen4 supports greedy text chat with thinking disabled",
                                ));
                                continue;
                            }
                            let mapped: Result<Vec<Message>, &'static str> = chat_work
                                .messages
                                .iter()
                                .map(|m| {
                                    let role = match m.role.as_str() {
                                        "system" | "developer" => Role::System,
                                        "user" => Role::User,
                                        "assistant" => Role::Assistant,
                                        _ => return Err("unsupported role for native Qwen4"),
                                    };
                                    Ok(Message {
                                        role,
                                        content: m.content.clone(),
                                    })
                                })
                                .collect();
                            let msgs = match mapped {
                                Ok(m) => m,
                                Err(msg) => {
                                    let _ = chat_work.accepted.send(Err(msg));
                                    continue;
                                }
                            };
                            let ids = match format.render(&msgs) {
                                Ok(ids)
                                    if ids.len().saturating_add(chat_work.max_tokens)
                                        <= launch.context as usize =>
                                {
                                    ids
                                }
                                Ok(_) => {
                                    let _ = chat_work
                                        .accepted
                                        .send(Err("the prompt and output exceed the context"));
                                    continue;
                                }
                                Err(_) => {
                                    let _ = chat_work
                                        .accepted
                                        .send(Err("could not tokenize the Qwen4 prompt"));
                                    continue;
                                }
                            };
                            if chat_work.accepted.send(Ok(())).is_err() {
                                continue;
                            }
                            let mut pending = Vec::new();
                            let turn = session.generate_chat_cancellable(
                                qwen4::TokenRequest {
                                    ids: &ids,
                                    output_limit: chat_work.max_tokens,
                                    stop_tokens: &format.stop,
                                },
                                &[],
                                |token| {
                                    if chat_work.events.is_closed() {
                                        return false;
                                    }
                                    let Some(bytes) = token.and_then(|id| format.bytes(id)) else {
                                        return true;
                                    };
                                    pending.extend_from_slice(bytes);
                                    let text = take_utf8(&mut pending);
                                    text.is_empty()
                                        || chat_work
                                            .events
                                            .blocking_send(ChatEvent::Text(text))
                                            .is_ok()
                                },
                            );
                            let outcome = match turn {
                                Ok(outcome) => outcome,
                                Err(qwen4::Error::Cancelled) => continue,
                                Err(error) => {
                                    eprintln!("tachylite-server: {error}");
                                    let _ = chat_work.events.blocking_send(ChatEvent::Failed);
                                    continue;
                                }
                            };
                            if !pending.is_empty()
                                && chat_work
                                    .events
                                    .blocking_send(ChatEvent::Text(
                                        String::from_utf8_lossy(&pending).into_owned(),
                                    ))
                                    .is_err()
                            {
                                continue;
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
                            let _ = chat_work.events.blocking_send(ChatEvent::Complete {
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
                }
                loaded.store(false, Ordering::Release);
                Ok(())
            },
        )
        .map_err(io::Error::other)
    })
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
        "service": ALIAS,
        "backend": server.backend_name,
        "backendVersion": env!("CARGO_PKG_VERSION"),
        "target": if server.backend_name == "portable-strata" { "portable" } else { "nvidia-blackwell" },
        "chat": true,
        "stream": true,
        "images": false,
        "reasoning": server.supports_v2_features,
        "tools": server.supports_v2_features,
        "sampling": if server.supports_v2_features { "configurable" } else { "greedy" },
        "contextSize": server.context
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
        "source": server.backend_name,
        "state": "loaded",
        "deviceUuid": server.gpu_uuid,
        "pid": std::process::id()
    }))
    .into_response()
}

async fn status(State(server): State<Arc<Server>>, headers: HeaderMap) -> Response {
    if !server.authorized(&headers) {
        return StatusCode::UNAUTHORIZED.into_response();
    }
    if !server.loaded.load(Ordering::Acquire) {
        return StatusCode::SERVICE_UNAVAILABLE.into_response();
    }
    let (reply, rx) = oneshot::channel();
    match server.requests.try_send(Work::Status { reply }) {
        Ok(()) => {}
        Err(mpsc::error::TrySendError::Full(_)) => {
            return StatusCode::TOO_MANY_REQUESTS.into_response();
        }
        Err(mpsc::error::TrySendError::Closed(_)) => {
            return StatusCode::SERVICE_UNAVAILABLE.into_response();
        }
    }
    match rx.await {
        Ok(Ok(telemetry)) => Json(json!({
            "arch": telemetry.arch,
            "context_size": telemetry.context_size,
            "kv_precision": telemetry.kv_precision,
            "kv_bytes": telemetry.kv_bytes,
            "elastic_kv_ceiling": telemetry.elastic_kv_ceiling,
            "experts_by_card": telemetry.experts_by_card,
            "off_card_expert_share": telemetry.off_card_expert_share,
            "tier_hits": {
                "gpu": telemetry.tier_hits.gpu,
                "ram": telemetry.tier_hits.ram,
                "ssd": telemetry.tier_hits.ssd
            },
            "drafter_active": telemetry.drafter_active
        }))
        .into_response(),
        Ok(Err(msg)) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(json!({"error": {"message": msg}})),
        )
            .into_response(),
        Err(_) => StatusCode::SERVICE_UNAVAILABLE.into_response(),
    }
}

#[derive(Deserialize)]
struct VramRequest {
    vram_reserve_mib: i64,
    #[cfg(feature = "portable")]
    #[serde(default)]
    device: Option<u32>,
}

async fn vram_status(State(server): State<Arc<Server>>, headers: HeaderMap) -> Response {
    if !server.authorized(&headers) {
        return StatusCode::UNAUTHORIZED.into_response();
    }
    if !server.loaded.load(Ordering::Acquire) {
        return StatusCode::SERVICE_UNAVAILABLE.into_response();
    }
    #[cfg(feature = "portable")]
    if server.backend_name == "portable-strata" {
        let (reply, rx) = oneshot::channel();
        match server.requests.try_send(Work::VramQuery {
            reserve_mib: None,
            device: None,
            reply,
        }) {
            Ok(()) => {}
            Err(mpsc::error::TrySendError::Full(_)) => {
                return StatusCode::TOO_MANY_REQUESTS.into_response();
            }
            Err(mpsc::error::TrySendError::Closed(_)) => {
                return StatusCode::SERVICE_UNAVAILABLE.into_response();
            }
        }
        return match rx.await {
            Ok(Ok(value)) => Json(value).into_response(),
            Ok(Err(msg)) => (
                StatusCode::BAD_REQUEST,
                Json(json!({"error": {"message": msg}})),
            )
                .into_response(),
            Err(_) => StatusCode::SERVICE_UNAVAILABLE.into_response(),
        };
    }
    (
        StatusCode::NOT_IMPLEMENTED,
        Json(json!({"error": {"message": "GET /v1/vram requires portable-strata"}})),
    )
        .into_response()
}

async fn vram(State(server): State<Arc<Server>>, headers: HeaderMap, bytes: Bytes) -> Response {
    if !server.authorized(&headers) {
        return StatusCode::UNAUTHORIZED.into_response();
    }
    if !server.loaded.load(Ordering::Acquire) {
        return StatusCode::SERVICE_UNAVAILABLE.into_response();
    }
    let Ok(req) = serde_json::from_slice::<VramRequest>(&bytes) else {
        return bad_request("expected JSON {\"vram_reserve_mib\": N}");
    };
    if req.vram_reserve_mib < 0 || req.vram_reserve_mib > MAX_VRAM_RESERVE_MIB {
        return bad_request("vram_reserve_mib out of range");
    }
    #[cfg(feature = "portable")]
    if server.backend_name == "portable-strata" {
        let (reply, rx) = oneshot::channel();
        match server.requests.try_send(Work::VramQuery {
            reserve_mib: Some(req.vram_reserve_mib as u32),
            device: req.device,
            reply,
        }) {
            Ok(()) => {}
            Err(mpsc::error::TrySendError::Full(_)) => {
                return StatusCode::TOO_MANY_REQUESTS.into_response();
            }
            Err(mpsc::error::TrySendError::Closed(_)) => {
                return StatusCode::SERVICE_UNAVAILABLE.into_response();
            }
        }
        return match rx.await {
            Ok(Ok(value)) => Json(value).into_response(),
            Ok(Err(msg)) => (
                StatusCode::BAD_REQUEST,
                Json(json!({"error": {"message": msg}})),
            )
                .into_response(),
            Err(_) => StatusCode::SERVICE_UNAVAILABLE.into_response(),
        };
    }
    let (reply, rx) = oneshot::channel();
    match server.requests.try_send(Work::Vram {
        vram_reserve_mib: req.vram_reserve_mib,
        reply,
    }) {
        Ok(()) => {}
        Err(mpsc::error::TrySendError::Full(_)) => {
            return StatusCode::TOO_MANY_REQUESTS.into_response();
        }
        Err(mpsc::error::TrySendError::Closed(_)) => {
            return StatusCode::SERVICE_UNAVAILABLE.into_response();
        }
    }
    match rx.await {
        Ok(Ok(expert_slots)) => Json(json!({ "expert_slots": expert_slots })).into_response(),
        Ok(Err(msg)) => (
            StatusCode::BAD_REQUEST,
            Json(json!({"error": {"message": msg}})),
        )
            .into_response(),
        Err(_) => StatusCode::SERVICE_UNAVAILABLE.into_response(),
    }
}

#[derive(Deserialize)]
struct KvTrimRequest {
    positions: i64,
}

async fn kv_trim(State(server): State<Arc<Server>>, headers: HeaderMap, bytes: Bytes) -> Response {
    if !server.authorized(&headers) {
        return StatusCode::UNAUTHORIZED.into_response();
    }
    if !server.loaded.load(Ordering::Acquire) {
        return StatusCode::SERVICE_UNAVAILABLE.into_response();
    }
    let Ok(req) = serde_json::from_slice::<KvTrimRequest>(&bytes) else {
        return bad_request("expected JSON {\"positions\": N}");
    };
    if req.positions < 0 || req.positions > server.context as i64 {
        return bad_request("positions out of range");
    }
    let (reply, rx) = oneshot::channel();
    match server.requests.try_send(Work::KvTrim {
        positions: req.positions,
        reply,
    }) {
        Ok(()) => {}
        Err(mpsc::error::TrySendError::Full(_)) => {
            return StatusCode::TOO_MANY_REQUESTS.into_response();
        }
        Err(mpsc::error::TrySendError::Closed(_)) => {
            return StatusCode::SERVICE_UNAVAILABLE.into_response();
        }
    }
    match rx.await {
        Ok(Ok(expert_slots)) => Json(json!({
            "trimmed": true,
            "positions": req.positions,
            "expert_slots": expert_slots
        }))
        .into_response(),
        Ok(Err(msg)) => (
            StatusCode::BAD_REQUEST,
            Json(json!({"error": {"message": msg}})),
        )
            .into_response(),
        Err(_) => StatusCode::SERVICE_UNAVAILABLE.into_response(),
    }
}

#[derive(Deserialize)]
struct ChatRequest {
    messages: Vec<ChatMessageInput>,
    #[serde(alias = "max_completion_tokens")]
    max_tokens: usize,
    #[serde(default)]
    stream: bool,
    #[serde(default)]
    temperature: f64,
    #[serde(default = "default_top_p")]
    top_p: f64,
    #[serde(default)]
    min_p: f64,
    #[serde(default)]
    top_k: i32,
    #[serde(default)]
    seed: Option<u64>,
    #[serde(default)]
    enable_thinking: Option<bool>,
    #[serde(default)]
    chat_template_kwargs: ChatTemplateOptions,
    #[serde(default)]
    tools: Option<Vec<Value>>,
}

fn default_top_p() -> f64 {
    1.0
}

#[derive(Deserialize)]
struct ChatMessageInput {
    role: String,
    #[serde(default)]
    content: Value,
    #[serde(default)]
    reasoning_content: Option<String>,
    #[serde(default)]
    tool_calls: Option<Value>,
    #[serde(default)]
    name: Option<String>,
}

#[derive(Default, Deserialize)]
struct ChatTemplateOptions {
    #[serde(default)]
    enable_thinking: Option<bool>,
}

#[derive(Clone, Debug)]
pub(crate) struct NormalizedMessage {
    pub(crate) role: String,
    pub(crate) content: String,
    #[cfg_attr(not(feature = "native-v2"), allow(dead_code))]
    pub(crate) reasoning_content: Option<String>,
    #[cfg_attr(not(feature = "native-v2"), allow(dead_code))]
    pub(crate) tool_calls_json: Option<String>,
    #[cfg_attr(not(feature = "native-v2"), allow(dead_code))]
    pub(crate) name: Option<String>,
}

pub(crate) struct ChatWork {
    pub(crate) messages: Vec<NormalizedMessage>,
    pub(crate) max_tokens: usize,
    pub(crate) sampling: SamplingConfigV2,
    #[cfg_attr(not(any(feature = "native-v2", feature = "native-qwen4")), allow(dead_code))]
    pub(crate) enable_thinking: bool,
    #[cfg_attr(not(any(feature = "native-v2", feature = "native-qwen4")), allow(dead_code))]
    pub(crate) tools: Option<Vec<Value>>,
    pub(crate) accepted: oneshot::Sender<Result<(), &'static str>>,
    pub(crate) events: mpsc::Sender<ChatEvent>,
}

pub(crate) enum Work {
    Chat(ChatWork),
    Status {
        reply: oneshot::Sender<Result<TelemetryV2, String>>,
    },
    Vram {
        vram_reserve_mib: i64,
        reply: oneshot::Sender<Result<i64, String>>,
    },
    #[cfg(feature = "portable")]
    VramQuery {
        reserve_mib: Option<u32>,
        device: Option<u32>,
        reply: oneshot::Sender<Result<Value, String>>,
    },
    KvTrim {
        #[cfg_attr(not(any(feature = "native-v2", feature = "native-qwen4")), allow(dead_code))]
        positions: i64,
        reply: oneshot::Sender<Result<i64, String>>,
    },
}

pub(crate) enum ChatEvent {
    #[cfg_attr(not(feature = "native-v2"), allow(dead_code))]
    Reasoning(String),
    Text(String),
    #[cfg_attr(not(feature = "native-v2"), allow(dead_code))]
    ToolCall(ParsedToolCall),
    Complete {
        finish: &'static str,
        usage: Value,
        timings: Value,
    },
    Failed,
}

fn flatten_content(value: &Value) -> Result<String, &'static str> {
    match value {
        Value::Null => Ok(String::new()),
        Value::String(s) => Ok(s.clone()),
        Value::Array(parts) => {
            let mut out = String::new();
            for part in parts {
                if let Some(text) = part.get("text").and_then(Value::as_str) {
                    out.push_str(text);
                } else {
                    return Err("only text content parts are supported");
                }
            }
            Ok(out)
        }
        _ => Err("message content must be a string or array of text parts"),
    }
}

// Keep only an incomplete trailing UTF-8 sequence for the next token.
#[allow(dead_code)]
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
        return bad_request("a chat completion request is required");
    };
    if request.messages.is_empty()
        || !matches!(
            request.messages.last().map(|m| m.role.as_str()),
            Some("user" | "tool")
        )
        || request.max_tokens == 0
        || request.max_tokens >= server.context
    {
        return bad_request("a user or tool turn and an output budget within the context are required");
    }

    let sampling = SamplingConfigV2 {
        temperature: request.temperature as f32,
        top_p: request.top_p as f32,
        min_p: request.min_p as f32,
        top_k: request.top_k,
        seed: request.seed.unwrap_or(0),
        counter: 0,
        greedy: request.temperature <= 0.0,
    };
    if let Err(msg) = sampling.validate() {
        return bad_request(msg);
    }

    let enable_thinking = request
        .enable_thinking
        .or(request.chat_template_kwargs.enable_thinking)
        .unwrap_or(false);
    let tools = request.tools.filter(|t| !t.is_empty());

    if !server.supports_v2_features
        && (!sampling.is_greedy() || enable_thinking || tools.is_some())
    {
        return bad_request("native Qwen4 supports greedy text chat with thinking disabled");
    }

    let mut normalized = Vec::with_capacity(request.messages.len());
    for msg in &request.messages {
        let content = match flatten_content(&msg.content) {
            Ok(c) => c,
            Err(err) => return bad_request(err),
        };
        let tool_calls_json = msg
            .tool_calls
            .as_ref()
            .and_then(|v| serde_json::to_string(v).ok());
        normalized.push(NormalizedMessage {
            role: msg.role.clone(),
            content,
            reasoning_content: msg.reasoning_content.clone(),
            tool_calls_json,
            name: msg.name.clone(),
        });
    }

    let streaming = request.stream;
    let (accepted, checked) = oneshot::channel();
    let (events, mut output) = mpsc::channel(32);
    match server.requests.try_send(Work::Chat(ChatWork {
        messages: normalized,
        max_tokens: request.max_tokens,
        sampling,
        enable_thinking,
        tools,
        accepted,
        events,
    })) {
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
        Ok(Err(message)) => {
            #[cfg(feature = "portable")]
            if message == crate::portable_worker::MISSING_TOKENIZER_ERROR {
                return (
                    StatusCode::NOT_IMPLEMENTED,
                    Json(json!({"error": {"message": message}})),
                )
                    .into_response();
            }
            return bad_request(message);
        }
        Err(_) => return StatusCode::SERVICE_UNAVAILABLE.into_response(),
    }

    if streaming {
        let stream_state = (output, 0usize);
        let events = futures_util::stream::unfold(Some(stream_state), |state| async {
            let (mut receiver, mut tool_idx) = state?;
            let event = match receiver.recv().await {
                Some(ChatEvent::Reasoning(reasoning)) => {
                    let chunk = json!({
                        "object": "chat.completion.chunk",
                        "model": ALIAS,
                        "choices": [{"index": 0, "delta": {"reasoning_content": reasoning}}]
                    });
                    return Some((Ok(format!("data: {chunk}\n\n")), Some((receiver, tool_idx))));
                }
                Some(ChatEvent::Text(content)) => {
                    let chunk = json!({
                        "object": "chat.completion.chunk",
                        "model": ALIAS,
                        "choices": [{"index": 0, "delta": {"content": content}}]
                    });
                    return Some((Ok(format!("data: {chunk}\n\n")), Some((receiver, tool_idx))));
                }
                Some(ChatEvent::ToolCall(tc)) => {
                    let idx = tool_idx;
                    tool_idx += 1;
                    let chunk = json!({
                        "object": "chat.completion.chunk",
                        "model": ALIAS,
                        "choices": [{
                            "index": 0,
                            "delta": {
                                "tool_calls": [{
                                    "index": idx,
                                    "id": tc.id,
                                    "type": tc.kind,
                                    "function": tc.function
                                }]
                            }
                        }]
                    });
                    return Some((Ok(format!("data: {chunk}\n\n")), Some((receiver, tool_idx))));
                }
                Some(ChatEvent::Complete {
                    finish,
                    usage,
                    timings,
                }) => {
                    let final_finish = if tool_idx > 0 && finish == "stop" {
                        "tool_calls"
                    } else {
                        finish
                    };
                    let chunk = json!({
                        "object": "chat.completion.chunk",
                        "model": ALIAS,
                        "choices": [{"index": 0, "delta": {}, "finish_reason": final_finish}],
                        "usage": usage,
                        "timings": timings
                    });
                    Ok(format!("data: {chunk}\n\ndata: [DONE]\n\n"))
                }
                _ => Err(io::Error::other("native turn failed")),
            };
            Some((event, None))
        });
        return (
            [(header::CONTENT_TYPE, "text/event-stream")],
            Body::from_stream(events),
        )
            .into_response();
    }

    let mut reasoning = String::new();
    let mut content = String::new();
    let mut tool_calls: Vec<ParsedToolCall> = Vec::new();
    while let Some(event) = output.recv().await {
        match event {
            ChatEvent::Reasoning(r) => reasoning.push_str(&r),
            ChatEvent::Text(text) => content.push_str(&text),
            ChatEvent::ToolCall(tc) => tool_calls.push(tc),
            ChatEvent::Complete {
                finish,
                usage,
                timings,
            } => {
                // If backend emitted raw unparsed text (e.g. legacy qwen4), run parser defensively.
                let (final_reasoning, final_content, final_tools) =
                    if reasoning.is_empty() && tool_calls.is_empty() {
                        let parsed = parse_assistant_output(&content, enable_thinking);
                        (parsed.reasoning_content, parsed.content, parsed.tool_calls)
                    } else {
                        let r = if reasoning.trim().is_empty() {
                            None
                        } else {
                            Some(reasoning.trim().to_string())
                        };
                        let c = if content.trim().is_empty() && !tool_calls.is_empty() {
                            None
                        } else if content.trim().is_empty() {
                            Some(String::new())
                        } else {
                            Some(content.trim().to_string())
                        };
                        (r, c, tool_calls)
                    };

                let mut message = json!({
                    "role": "assistant",
                    "content": final_content,
                });
                if let Some(rc) = final_reasoning {
                    message["reasoning_content"] = json!(rc);
                }
                if !final_tools.is_empty() {
                    message["tool_calls"] = json!(final_tools);
                }
                let final_finish = if !final_tools.is_empty() && finish == "stop" {
                    "tool_calls"
                } else {
                    finish
                };
                return Json(json!({
                    "object": "chat.completion",
                    "model": ALIAS,
                    "choices": [{
                        "index": 0,
                        "message": message,
                        "finish_reason": final_finish
                    }],
                    "usage": usage,
                    "timings": timings
                }))
                .into_response();
            }
            ChatEvent::Failed => break,
        }
    }
    StatusCode::INTERNAL_SERVER_ERROR.into_response()
}

#[cfg(test)]
mod tests {
    use super::*;
    use tachylite_blackwell::v2::{CardExpertsV2, TierHitsV2};

    const BEARER: &str = "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef";

    fn spawn_mock_worker() -> (Arc<Server>, tokio::task::JoinHandle<()>) {
        let (requests, mut queue) = mpsc::channel::<Work>(8);
        let loaded = Arc::new(AtomicBool::new(true));
        let server = Arc::new(Server {
            bearer: BEARER.into(),
            context: 32_768,
            gpu_uuid: "GPU-f679838b-5590-b573-0fef-5b8acb8f38d6".into(),
            backend_name: "native-v2",
            supports_v2_features: true,
            loaded: Arc::clone(&loaded),
            requests,
        });

        let handle = tokio::spawn(async move {
            let mut slots: i64 = 4096;
            while let Some(work) = queue.recv().await {
                match work {
                    Work::Status { reply } => {
                        let _ = reply.send(Ok(TelemetryV2 {
                            arch: "qwen4exp".into(),
                            context_size: 32_768,
                            kv_precision: "k8v5".into(),
                            kv_bytes: 512_000,
                            elastic_kv_ceiling: 65_536,
                            experts_by_card: vec![CardExpertsV2 {
                                device: 0,
                                slots,
                                bytes: 8_589_934_592,
                            }],
                            off_card_expert_share: 0.125,
                            tier_hits: TierHitsV2 {
                                gpu: 900,
                                ram: 95,
                                ssd: 5,
                            },
                            drafter_active: true,
                            max_window: 8,
                        }));
                    }
                    Work::Vram {
                        vram_reserve_mib,
                        reply,
                    } => {
                        slots = 8192 - (vram_reserve_mib / 256);
                        let _ = reply.send(Ok(slots));
                    }
                    #[cfg(feature = "portable")]
                    Work::VramQuery { reply, .. } => {
                        let _ = reply.send(Err("vram query requires portable backend".into()));
                    }
                    Work::KvTrim {
                        positions: _,
                        reply,
                    } => {
                        slots += 64;
                        let _ = reply.send(Ok(slots));
                    }
                    Work::Chat(chat_work) => {
                        let _ = chat_work.accepted.send(Ok(()));
                        let _ = chat_work
                            .events
                            .send(ChatEvent::Reasoning("checking tool schema".into()))
                            .await;
                        let _ = chat_work
                            .events
                            .send(ChatEvent::ToolCall(ParsedToolCall {
                                id: "call_0".into(),
                                kind: "function".into(),
                                function: crate::parsers::ParsedToolFunction {
                                    name: "lookup".into(),
                                    arguments: "{\"q\":\"blackwell\"}".into(),
                                },
                            }))
                            .await;
                        let _ = chat_work
                            .events
                            .send(ChatEvent::Complete {
                                finish: "stop",
                                usage: json!({"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15}),
                                timings: json!({"cache_n": 0}),
                            })
                            .await;
                    }
                }
            }
        });
        (server, handle)
    }

    async fn http_roundtrip(
        server: Arc<Server>,
        method: &str,
        uri: &str,
        auth: Option<&str>,
        body: Vec<u8>,
    ) -> (StatusCode, String) {
        let listener = TcpListener::bind((Ipv4Addr::LOCALHOST, 0)).await.unwrap();
        let addr = listener.local_addr().unwrap();
        let (tx, rx) = oneshot::channel::<()>();
        let router = build_router(server);
        let srv = tokio::spawn(async move {
            let _ = axum::serve(listener, router)
                .with_graceful_shutdown(async {
                    let _ = rx.await;
                })
                .await;
        });

        let mut req = format!(
            "{method} {uri} HTTP/1.1\r\nHost: 127.0.0.1:{}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n",
            addr.port(),
            body.len()
        );
        if let Some(token) = auth {
            req.push_str(&format!("Authorization: Bearer {token}\r\n"));
        }
        req.push_str("\r\n");

        let stream = tokio::net::TcpStream::connect(addr).await.unwrap();
        let mut raw_req = req.into_bytes();
        raw_req.extend_from_slice(&body);

        let mut sent = 0;
        while sent < raw_req.len() {
            stream.writable().await.unwrap();
            match stream.try_write(&raw_req[sent..]) {
                Ok(n) => sent += n,
                Err(ref e) if e.kind() == io::ErrorKind::WouldBlock => continue,
                Err(e) => panic!("write failed: {e}"),
            }
        }

        let mut resp_bytes = Vec::new();
        let mut chunk = [0u8; 4096];
        loop {
            stream.readable().await.unwrap();
            match stream.try_read(&mut chunk) {
                Ok(0) => break,
                Ok(n) => resp_bytes.extend_from_slice(&chunk[..n]),
                Err(ref e) if e.kind() == io::ErrorKind::WouldBlock => continue,
                Err(e) => panic!("read failed: {e}"),
            }
        }
        let _ = tx.send(());
        let _ = srv.await;

        let resp_str = String::from_utf8_lossy(&resp_bytes).into_owned();
        let (head, body_part) = resp_str.split_once("\r\n\r\n").unwrap();
        let status_code = head
            .lines()
            .next()
            .unwrap()
            .split_whitespace()
            .nth(1)
            .unwrap()
            .parse::<u16>()
            .unwrap();
        (StatusCode::from_u16(status_code).unwrap(), body_part.to_string())
    }

    #[tokio::test]
    async fn endpoints_enforce_constant_time_bearer_auth() {
        let (server, _worker) = spawn_mock_worker();
        let wrong = "ffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffff";
        for (method, path) in [
            ("GET", "/v1/status"),
            ("POST", "/v1/vram"),
            ("POST", "/v1/kv/trim"),
            ("POST", "/v1/chat/completions"),
        ] {
            let (code, _) = http_roundtrip(Arc::clone(&server), method, path, None, vec![]).await;
            assert_eq!(code, StatusCode::UNAUTHORIZED);
            let (code, _) =
                http_roundtrip(Arc::clone(&server), method, path, Some(wrong), vec![]).await;
            assert_eq!(code, StatusCode::UNAUTHORIZED);
            let (code, _) =
                http_roundtrip(Arc::clone(&server), method, path, Some("short"), vec![]).await;
            assert_eq!(code, StatusCode::UNAUTHORIZED);
        }
    }

    #[tokio::test]
    async fn status_vram_and_kv_trim_endpoints_return_expected_json() {
        let (server, _worker) = spawn_mock_worker();

        let (code, body) =
            http_roundtrip(Arc::clone(&server), "GET", "/v1/status", Some(BEARER), vec![]).await;
        assert_eq!(code, StatusCode::OK);
        let status_json: Value = serde_json::from_str(&body).unwrap();
        assert_eq!(status_json["arch"], "qwen4exp");
        assert_eq!(status_json["context_size"], 32_768);
        assert_eq!(status_json["kv_precision"], "k8v5");
        assert_eq!(status_json["kv_bytes"], 512_000);
        assert_eq!(status_json["elastic_kv_ceiling"], 65_536);
        assert_eq!(status_json["experts_by_card"][0]["slots"], 4096);
        assert_eq!(status_json["off_card_expert_share"], 0.125);
        assert_eq!(status_json["tier_hits"]["gpu"], 900);
        assert_eq!(status_json["tier_hits"]["ram"], 95);
        assert_eq!(status_json["tier_hits"]["ssd"], 5);
        assert_eq!(status_json["drafter_active"], true);

        let (code, body) = http_roundtrip(
            Arc::clone(&server),
            "POST",
            "/v1/vram",
            Some(BEARER),
            br#"{"vram_reserve_mib":2048}"#.to_vec(),
        )
        .await;
        assert_eq!(code, StatusCode::OK);
        let vram_json: Value = serde_json::from_str(&body).unwrap();
        assert_eq!(vram_json["expert_slots"], 8184);

        let (code, body) = http_roundtrip(
            Arc::clone(&server),
            "POST",
            "/v1/kv/trim",
            Some(BEARER),
            br#"{"positions":512}"#.to_vec(),
        )
        .await;
        assert_eq!(code, StatusCode::OK);
        let trim_json: Value = serde_json::from_str(&body).unwrap();
        assert_eq!(trim_json["trimmed"], true);
        assert_eq!(trim_json["positions"], 512);
        assert_eq!(trim_json["expert_slots"], 8248);
    }

    #[tokio::test]
    async fn chat_completions_supports_sampling_thinking_tools_and_16mib_body() {
        let (server, _worker) = spawn_mock_worker();
        let req_body = serde_json::to_vec(&json!({
            "messages": [{"role": "user", "content": "find blackwell"}],
            "max_tokens": 128,
            "temperature": 0.6,
            "top_p": 0.95,
            "min_p": 0.05,
            "top_k": 40,
            "enable_thinking": true,
            "tools": [{"type": "function", "function": {"name": "lookup"}}]
        }))
        .unwrap();
        let (code, body) = http_roundtrip(
            Arc::clone(&server),
            "POST",
            "/v1/chat/completions",
            Some(BEARER),
            req_body,
        )
        .await;
        assert_eq!(code, StatusCode::OK);
        let resp: Value = serde_json::from_str(&body).unwrap();
        assert_eq!(resp["choices"][0]["finish_reason"], "tool_calls");
        assert_eq!(
            resp["choices"][0]["message"]["reasoning_content"],
            "checking tool schema"
        );
        assert_eq!(
            resp["choices"][0]["message"]["tool_calls"][0]["function"]["name"],
            "lookup"
        );

        // Verify DefaultBodyLimit was raised above 1 MiB (e.g., 2 MiB JSON payload succeeds).
        let big_text = "a".repeat(2 * 1024 * 1024);
        let big_body = serde_json::to_vec(&json!({
            "messages": [{"role": "user", "content": big_text}],
            "max_tokens": 64
        }))
        .unwrap();
        let (code, _) = http_roundtrip(
            Arc::clone(&server),
            "POST",
            "/v1/chat/completions",
            Some(BEARER),
            big_body,
        )
        .await;
        assert_eq!(code, StatusCode::OK);

        // Verify > 16 MiB is rejected with 413 Payload Too Large.
        let oversized = vec![b' '; MAX_BODY_BYTES + 1024];
        let (code, _) = http_roundtrip(
            Arc::clone(&server),
            "POST",
            "/v1/chat/completions",
            Some(BEARER),
            oversized,
        )
        .await;
        assert_eq!(code, StatusCode::PAYLOAD_TOO_LARGE);

        // Verify streaming SSE emits reasoning_content, tool_calls, and [DONE].
        let sse_req = serde_json::to_vec(&json!({
            "messages": [{"role": "user", "content": "stream tool"}],
            "max_tokens": 64,
            "stream": true,
            "enable_thinking": true
        }))
        .unwrap();
        let (code, sse_body) = http_roundtrip(
            Arc::clone(&server),
            "POST",
            "/v1/chat/completions",
            Some(BEARER),
            sse_req,
        )
        .await;
        assert_eq!(code, StatusCode::OK);
        assert!(sse_body.contains("\"reasoning_content\":\"checking tool schema\""));
        assert!(sse_body.contains("\"tool_calls\""));
        assert!(sse_body.contains("\"finish_reason\":\"tool_calls\""));
        assert!(sse_body.contains("data: [DONE]"));
    }

    #[cfg(feature = "portable")]
    #[tokio::test]
    async fn portable_vram_endpoints_and_501_missing_tokenizer_work() {
        let (requests, mut queue) = mpsc::channel::<Work>(8);
        let loaded = Arc::new(AtomicBool::new(true));
        let server = Arc::new(Server {
            bearer: BEARER.into(),
            context: 16_384,
            gpu_uuid: "portable".into(),
            backend_name: "portable-strata",
            supports_v2_features: true,
            loaded,
            requests,
        });

        let _worker = tokio::spawn(async move {
            while let Some(work) = queue.recv().await {
                match work {
                    Work::VramQuery {
                        reserve_mib,
                        device: _,
                        reply,
                    } => {
                        let slots = reserve_mib.map_or(4096, |r| 8192 - r / 2);
                        let _ = reply.send(Ok(json!({
                            "expert_slots": slots,
                            "vram_free_mib": 14_000,
                            "per_device": [{"device": 0, "mapped_mib": 6144, "free_mib": 14_000}],
                        })));
                    }
                    Work::Chat(chat_work) => {
                        let _ = chat_work
                            .accepted
                            .send(Err(crate::portable_worker::MISSING_TOKENIZER_ERROR));
                    }
                    Work::KvTrim { reply, .. } => {
                        let _ = reply.send(Err("kv trim unsupported".into()));
                    }
                    _ => {}
                }
            }
        });

        let (code, body) =
            http_roundtrip(Arc::clone(&server), "GET", "/v1/vram", Some(BEARER), vec![]).await;
        assert_eq!(code, StatusCode::OK);
        let get_vram: Value = serde_json::from_str(&body).unwrap();
        assert_eq!(get_vram["expert_slots"], 4096);
        assert_eq!(get_vram["vram_free_mib"], 14_000);

        let (code, body) = http_roundtrip(
            Arc::clone(&server),
            "POST",
            "/v1/vram",
            Some(BEARER),
            br#"{"vram_reserve_mib":2048}"#.to_vec(),
        )
        .await;
        assert_eq!(code, StatusCode::OK);
        let post_vram: Value = serde_json::from_str(&body).unwrap();
        assert_eq!(post_vram["expert_slots"], 7168);

        let chat_req = serde_json::to_vec(&json!({
            "messages": [{"role": "user", "content": "hi"}],
            "max_tokens": 16
        }))
        .unwrap();
        let (code, body) = http_roundtrip(
            Arc::clone(&server),
            "POST",
            "/v1/chat/completions",
            Some(BEARER),
            chat_req,
        )
        .await;
        assert_eq!(code, StatusCode::NOT_IMPLEMENTED);
        let err_json: Value = serde_json::from_str(&body).unwrap();
        assert_eq!(
            err_json["error"]["message"],
            crate::portable_worker::MISSING_TOKENIZER_ERROR
        );
    }
}
