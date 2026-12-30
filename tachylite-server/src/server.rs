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
use std::time::Duration;

mod control;
use control::{Backend, Operation, Outcome};
pub(crate) use control::{Control, Dispatch};
use subtle::ConstantTimeEq;
use tachylite_blackwell::v2::{SamplingConfigV2, TelemetryV2};
#[cfg(feature = "portable")]
use tachylite_portable::strata::StrataDialect;
#[cfg(any(
    test,
    feature = "portable",
    all(windows, any(feature = "native-v2", feature = "native-qwen4"))
))]
use tokio::net::TcpListener;
use tokio::sync::{mpsc, oneshot};

const ALIAS: &str = "tachylite";
pub(crate) const CHAT_CONTROLS: [&str; 6] = [
    "<|im_start|>",
    "<|im_end|>",
    "<|endoftext|>",
    "</s>",
    "<eos>",
    "<|eot_id|>",
];
pub const MAX_BODY_BYTES: usize = 16 * 1024 * 1024;
const MAX_VRAM_RESERVE_MIB: i64 = 262_144;

#[derive(Clone)]
pub(crate) struct Server {
    bearer: String,
    gpu_uuid: String,
    control: Arc<Control>,
    requests: mpsc::Sender<Dispatch>,
}

impl Server {
    fn authorized(&self, headers: &HeaderMap) -> bool {
        headers
            .get(header::AUTHORIZATION)
            .and_then(|value| value.as_bytes().strip_prefix(b"Bearer "))
            .is_some_and(|key| bool::from(key.ct_eq(self.bearer.as_bytes())))
    }
}

#[cfg(any(
    feature = "portable",
    all(windows, any(feature = "native-v2", feature = "native-qwen4"))
))]
fn session(backend: Backend, launch: &LaunchConfig) -> Arc<Control> {
    let portable = backend == Backend::Portable;
    Control::new(
        backend,
        launch.context as usize,
        json!({
            "batch":launch.batch.get(), "prefill":launch.prefill.get(), "ple_direct":launch.direct_ple,
            "batch_ple_effect":if portable {"legacy_unevaluated"} else {"requested"},
            "requested_kv":launch.requested_kv(),"requested_draft":launch.draft_mode.cli_name(),
            "requested_reserve_mib":launch.vram_reserve_mib.map(|v| v.get()),
            "reserve_enforcement":null, "effective_kv":null
        }),
    )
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

#[cfg(feature = "portable")]
fn portable_gpu_pin(
    dialect: StrataDialect,
    requested: Result<String, std::env::VarError>,
    visible: Result<String, std::env::VarError>,
) -> io::Result<String> {
    use std::env::VarError;

    match dialect {
        StrataDialect::Legacy => return Ok(requested.unwrap_or_else(|_| "portable".into())),
        StrataDialect::V0242Main | StrataDialect::V0242Muse => {}
    }
    let visible = match visible {
        Ok(value) => Some(value),
        Err(VarError::NotPresent) => None,
        Err(VarError::NotUnicode(_)) => {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "CUDA_VISIBLE_DEVICES must be Unicode for stock Strata",
            ));
        }
    };
    let pin = match requested {
        Ok(pin) => pin,
        Err(VarError::NotPresent) => return Ok("portable".into()),
        Err(VarError::NotUnicode(_)) => {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "EVERYWEAR_GPU_UUID_PIN must be Unicode for stock Strata",
            ));
        }
    };
    let uuid = pin.strip_prefix("GPU-");
    if !uuid.is_some_and(|uuid| {
        uuid.len() == 36
            && uuid.bytes().enumerate().all(|(index, byte)| {
                if matches!(index, 8 | 13 | 18 | 23) {
                    byte == b'-'
                } else {
                    byte.is_ascii_hexdigit()
                }
            })
    }) {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "EVERYWEAR_GPU_UUID_PIN must contain one full NVIDIA GPU UUID for stock Strata",
        ));
    }
    if !visible
        .is_some_and(|devices| devices.starts_with("GPU-") && devices.eq_ignore_ascii_case(&pin))
    {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "CUDA_VISIBLE_DEVICES must match the single requested GPU UUID for stock Strata",
        ));
    }
    Ok(pin)
}

#[cfg(any(
    feature = "portable",
    all(windows, any(feature = "native-v2", feature = "native-qwen4"))
))]
pub(crate) async fn run() -> io::Result<()> {
    let launch = LaunchConfig::parse(std::env::args_os().skip(1)).map_err(io::Error::other)?;
    #[cfg(feature = "portable")]
    if launch.strata_bin.is_some() {
        let gpu_uuid = portable_gpu_pin(
            launch.strata_dialect,
            std::env::var("EVERYWEAR_GPU_UUID_PIN"),
            std::env::var("CUDA_VISIBLE_DEVICES"),
        )?;
        let listener = TcpListener::bind((Ipv4Addr::LOCALHOST, launch.port)).await?;
        let (requests, queue) = mpsc::channel::<Dispatch>(1);
        let control = session(Backend::Portable, &launch);
        let server = Arc::new(Server {
            bearer: launch.bearer.clone(),
            gpu_uuid,
            control: control.clone(),
            requests,
        });
        let worker = crate::portable_worker::spawn_worker(launch, control.clone(), queue);
        // Keep authenticated diagnostics available after an uncertain child is retired.
        tokio::spawn(async move {
            if !matches!(worker.await, Ok(Ok(()))) {
                control.retire();
                eprintln!("tachylite-server: portable worker unavailable");
            }
        });
        return axum::serve(listener, build_router(server)).await;
    }

    #[cfg(all(windows, any(feature = "native-v2", feature = "native-qwen4")))]
    {
        let gpu_uuid = std::env::var("EVERYWEAR_GPU_UUID_PIN")
            .map_err(|_| io::Error::other("missing managed GPU UUID pin"))?;
        let listener = TcpListener::bind((Ipv4Addr::LOCALHOST, launch.port)).await?;
        let (requests, queue) = mpsc::channel::<Dispatch>(1);
        let backend = if cfg!(feature = "native-v2") {
            Backend::NativeV2
        } else {
            Backend::Qwen4
        };
        let control = session(backend, &launch);
        let server = Arc::new(Server {
            bearer: launch.bearer.clone(),
            gpu_uuid: gpu_uuid.clone(),
            control: control.clone(),
            requests,
        });

        let mut worker = spawn_worker(launch, gpu_uuid, control, queue);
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
    control: Arc<Control>,
    mut queue: mpsc::Receiver<Dispatch>,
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
            let limit = usize::try_from(session.info().context_size)
                .unwrap_or(0)
                .min(launch.context as usize);
            let tokenizer_ok = session
                .encode_text("a", false)
                .is_ok_and(|ids| !ids.is_empty());
            control.ready(
                limit,
                tokenizer_ok,
                Some(json!({
                    "source":"native_callback","abi":2,"tokenizer_probe":tokenizer_ok,
                    "family":session.info().arch,"draft_active":session.info().drafter_active,
                })),
            );
            while let Some(dispatch) = queue.blocking_recv() {
                let Some((work, _running)) = dispatch.start() else {
                    continue;
                };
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
                        if reply.is_closed() {
                            continue;
                        }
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
                        if reply.is_closed() {
                            continue;
                        }
                        let res = match session.kv_trim(positions) {
                            Err(_) => {
                                control.retire();
                                Err("kv trim outcome uncertain".into())
                            }
                            Ok(()) => {
                                _running.trim_applied();
                                session
                                    .telemetry()
                                    .ok()
                                    .and_then(|t| t.experts_by_card.first().map(|c| c.slots))
                                    .filter(|slots| *slots >= 0)
                                    .ok_or_else(|| TRIM_UNOBSERVED.into())
                            }
                        };
                        let _ = reply.send(res);
                    }
                    Work::Chat(chat_work) => {
                        run_v2_chat(chat_work, session, limit, &control);
                    }
                }
            }
            control.retire();
            Ok(())
        })
        .map_err(io::Error::other)
    })
}

// Give an active reader time to drain a burst without trapping a native
// callback behind a permanently full response channel.
#[cfg(any(test, feature = "native-v2", feature = "native-qwen4"))]
fn native_event(
    events: &mpsc::Sender<ChatEvent>,
    mut event: ChatEvent,
    control: &Control,
) -> Result<(), ()> {
    let start = std::time::Instant::now();
    loop {
        match events.try_send(event) {
            Ok(()) => return Ok(()),
            Err(mpsc::error::TrySendError::Closed(_)) => return Err(()),
            Err(mpsc::error::TrySendError::Full(held)) => {
                if control.cancelled() || start.elapsed() >= Duration::from_millis(50) {
                    return Err(());
                }
                event = held;
                std::thread::sleep(Duration::from_millis(1));
            }
        }
    }
}

#[cfg(feature = "native-v2")]
fn run_v2_chat(
    work: ChatWork,
    session: &mut tachylite_blackwell::native_v2::SessionV2,
    context: usize,
    control: &Control,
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
            if work.events.is_closed() || control.cancelled() {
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
                if native_event(&work.events, ev, control).is_err() {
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
            control.retire();
            eprintln!("tachylite-server: {error}");
            let _ = native_event(&work.events, ChatEvent::Failed, control);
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
        if native_event(&work.events, ev, control).is_err() {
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
    let _ = native_event(
        &work.events,
        ChatEvent::Complete {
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
        },
        control,
    );
}

#[cfg(all(feature = "native-qwen4", not(feature = "native-v2")))]
fn spawn_worker(
    launch: LaunchConfig,
    gpu_uuid: String,
    control: Arc<Control>,
    mut queue: mpsc::Receiver<Dispatch>,
) -> tokio::task::JoinHandle<io::Result<()>> {
    use crate::chat_format::{ChatFormat, Message, Role};
    use tachylite_blackwell::qwen4;

    tokio::task::spawn_blocking(move || -> io::Result<()> {
        if !matches!(launch.kv, tachylite_blackwell::v2::KvPrecisionV2::Fp16)
            || !matches!(launch.draft_mode, tachylite_blackwell::v2::DraftModeV2::Off)
        {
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
                control.ready(launch.context as usize, true, None);
                while let Some(dispatch) = queue.blocking_recv() {
                    let Some((work, _running)) = dispatch.start() else { continue };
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
                                    if chat_work.events.is_closed() || control.cancelled() {
                                        return false;
                                    }
                                    let Some(bytes) = token.and_then(|id| format.bytes(id)) else {
                                        return true;
                                    };
                                    pending.extend_from_slice(bytes);
                                    let text = take_utf8(&mut pending);
                                    text.is_empty()
                                        || native_event(&chat_work.events, ChatEvent::Text(text), &control)
                                            .is_ok()
                                },
                            );
                            let outcome = match turn {
                                Ok(outcome) => outcome,
                                Err(qwen4::Error::Cancelled) => continue,
                                Err(error) => {
                                    eprintln!("tachylite-server: {error}");
                                    let _ = native_event(&chat_work.events, ChatEvent::Failed, &control);
                                    continue;
                                }
                            };
                            if !pending.is_empty()
                                && native_event(&chat_work.events, ChatEvent::Text(
                                        String::from_utf8_lossy(&pending).into_owned(),
                                    ), &control)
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
                            let _ = native_event(&chat_work.events, ChatEvent::Complete {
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
                            }, &control);
                        }
                    }
                }
                control.retire();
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
    if !server.control.readiness().1 {
        return StatusCode::SERVICE_UNAVAILABLE.into_response();
    }
    Json(json!({"status": "ok", "service": ALIAS, "loaded": true})).into_response()
}

async fn capabilities(State(server): State<Arc<Server>>, headers: HeaderMap) -> Response {
    if !server.authorized(&headers) {
        return StatusCode::UNAUTHORIZED.into_response();
    }
    if wants_evidence(&headers) {
        return Json(server.control.evidence()).into_response();
    }
    let backend = server.control.backend;
    let (_, chat, limit) = server.control.readiness();
    Json(json!({
        "service": ALIAS,
        "backend": backend.name(),
        "backendVersion": env!("CARGO_PKG_VERSION"),
        "target": if backend == Backend::Portable { "portable" } else { "nvidia-blackwell" },
        "chat": chat,
        "stream": chat,
        "images": false,
        "reasoning": chat && backend.structured(),
        "tools": chat && server.control.tools_ready(),
        "sampling": if backend.sampling() { "configurable" } else { "greedy" },
        "contextSize": limit
    }))
    .into_response()
}

async fn residency(State(server): State<Arc<Server>>, headers: HeaderMap) -> Response {
    if !server.authorized(&headers) {
        return StatusCode::UNAUTHORIZED.into_response();
    }
    if !server.control.readiness().0 {
        return StatusCode::SERVICE_UNAVAILABLE.into_response();
    }
    Json(json!({
        "source": server.control.backend.name(),
        "state": "loaded",
        "deviceUuid": server.gpu_uuid,
        "pid": std::process::id()
    }))
    .into_response()
}

const TRIM_UNOBSERVED: &str = "trim applied but slot observation unavailable";
const CONTROL_BUDGET: Duration = Duration::from_secs(2);
const CHAT_BUDGET: Duration = Duration::from_secs(300);

fn wants_evidence(headers: &HeaderMap) -> bool {
    headers
        .get("x-tachylite-evidence")
        .is_some_and(|v| v == "1")
}

fn refusal(status: StatusCode, message: &'static str) -> Response {
    (status, Json(json!({"error":{"message":message}}))).into_response()
}

impl Server {
    async fn command<T>(
        &self,
        make: impl FnOnce(oneshot::Sender<Result<T, String>>) -> Work,
        project: impl FnOnce(T, &control::Pending) -> Value,
    ) -> Response {
        let (reply, rx) = oneshot::channel();
        let work = make(reply);
        let trim = matches!(work, Work::KvTrim { .. });
        let mut pending = match self.control.submit(&self.requests, work, CONTROL_BUDGET) {
            Ok(p) => p,
            Err(code) => return refusal(code, "operation unavailable for this session"),
        };
        match pending.wait(rx).await {
            Some(Ok(Ok(value))) => {
                let body = project(value, &pending);
                if pending.finish(Outcome::Success) {
                    Json(body).into_response()
                } else {
                    refusal(StatusCode::SERVICE_UNAVAILABLE, "stale worker result")
                }
            }
            Some(Ok(Err(msg))) if trim && msg == TRIM_UNOBSERVED => {
                if pending.finish(Outcome::AppliedUnobserved) || pending.applied_unobserved() {
                    refusal(StatusCode::BAD_GATEWAY, TRIM_UNOBSERVED)
                } else {
                    refusal(StatusCode::SERVICE_UNAVAILABLE, "stale trim result")
                }
            }
            Some(Ok(Err(_))) => {
                pending.finish(Outcome::Failed);
                refusal(
                    StatusCode::BAD_GATEWAY,
                    "worker operation failed, outcome unconfirmed",
                )
            }
            Some(Err(_)) => {
                pending.finish(Outcome::Failed);
                refusal(StatusCode::SERVICE_UNAVAILABLE, "worker unavailable")
            }
            None => {
                pending.finish(Outcome::Uncertain);
                if pending.applied_unobserved() {
                    refusal(StatusCode::GATEWAY_TIMEOUT, TRIM_UNOBSERVED)
                } else {
                    refusal(
                        StatusCode::GATEWAY_TIMEOUT,
                        "worker deadline expired, outcome unconfirmed",
                    )
                }
            }
        }
    }
}

async fn status(State(server): State<Arc<Server>>, headers: HeaderMap) -> Response {
    if !server.authorized(&headers) {
        return StatusCode::UNAUTHORIZED.into_response();
    }
    if wants_evidence(&headers) {
        return Json(server.control.evidence()).into_response();
    }
    server.command(|reply| Work::Status { reply }, |telemetry,pending| {
        pending.observe_native(&telemetry);
        json!({
            "arch":telemetry.arch,"context_size":telemetry.context_size,
            "kv_precision":telemetry.kv_precision,"kv_bytes":telemetry.kv_bytes,
            "elastic_kv_ceiling":telemetry.elastic_kv_ceiling,"experts_by_card":telemetry.experts_by_card,
            "off_card_expert_share":telemetry.off_card_expert_share,"tier_hits":telemetry.tier_hits,
            "drafter_active":telemetry.drafter_active
        })
    }).await
}

#[derive(Deserialize)]
struct VramRequest {
    vram_reserve_mib: i64,
    #[serde(default)]
    device: Option<u32>,
}

async fn vram_status(State(server): State<Arc<Server>>, headers: HeaderMap) -> Response {
    if !server.authorized(&headers) {
        return StatusCode::UNAUTHORIZED.into_response();
    }
    #[cfg(feature = "portable")]
    if server.control.backend.supports(Operation::VramRead) {
        return server
            .command(
                |reply| Work::VramQuery {
                    reserve_mib: None,
                    device: None,
                    reply,
                },
                |v, _| v,
            )
            .await;
    }
    refusal(
        StatusCode::NOT_IMPLEMENTED,
        "GET /v1/vram requires portable-strata",
    )
}

async fn vram(State(server): State<Arc<Server>>, headers: HeaderMap, bytes: Bytes) -> Response {
    if !server.authorized(&headers) {
        return StatusCode::UNAUTHORIZED.into_response();
    }
    let Ok(req) = serde_json::from_slice::<VramRequest>(&bytes) else {
        return bad_request("expected a reserve in MiB");
    };
    if !(0..=MAX_VRAM_RESERVE_MIB).contains(&req.vram_reserve_mib) {
        return bad_request("vram_reserve_mib out of range");
    }
    #[cfg(feature = "portable")]
    if server.control.backend == Backend::Portable {
        return server
            .command(
                |reply| Work::VramQuery {
                    reserve_mib: Some(req.vram_reserve_mib as u32),
                    device: req.device,
                    reply,
                },
                |v, _| v,
            )
            .await;
    }
    if req.device.is_some() {
        return bad_request("a native reserve cannot target one device");
    }
    server
        .command(
            |reply| Work::Vram {
                vram_reserve_mib: req.vram_reserve_mib,
                reply,
            },
            |slots, _| json!({"expert_slots":slots}),
        )
        .await
}

#[derive(Deserialize)]
struct KvTrimRequest {
    positions: i64,
}

async fn kv_trim(State(server): State<Arc<Server>>, headers: HeaderMap, bytes: Bytes) -> Response {
    if !server.authorized(&headers) {
        return StatusCode::UNAUTHORIZED.into_response();
    }
    if !server.control.backend.supports(Operation::Trim) {
        return refusal(StatusCode::NOT_IMPLEMENTED, "kv trim requires native-v2");
    }
    let Ok(req) = serde_json::from_slice::<KvTrimRequest>(&bytes) else {
        return bad_request("expected a position count");
    };
    if req.positions < 0 || req.positions > server.control.readiness().2 as i64 {
        return bad_request("positions out of range");
    }
    server
        .command(
            |reply| Work::KvTrim {
                positions: req.positions,
                reply,
            },
            |slots, _| json!({"trimmed":true,"positions":req.positions,"expert_slots":slots}),
        )
        .await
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
    #[serde(flatten)]
    extra: serde_json::Map<String, Value>,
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
    #[serde(flatten)]
    extra: serde_json::Map<String, Value>,
}

#[derive(Default, Deserialize)]
struct ChatTemplateOptions {
    #[serde(default)]
    enable_thinking: Option<bool>,
    #[serde(flatten)]
    extra: serde_json::Map<String, Value>,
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
    #[cfg_attr(
        not(any(feature = "native-v2", feature = "native-qwen4")),
        allow(dead_code)
    )]
    pub(crate) enable_thinking: bool,
    #[cfg_attr(
        not(any(feature = "native-v2", feature = "native-qwen4")),
        allow(dead_code)
    )]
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
        #[cfg_attr(
            not(any(feature = "native-v2", feature = "native-qwen4")),
            allow(dead_code)
        )]
        positions: i64,
        reply: oneshot::Sender<Result<i64, String>>,
    },
}

impl Work {
    fn closed(&self) -> bool {
        match self {
            Work::Chat(w) => w.accepted.is_closed() || w.events.is_closed(),
            Work::Status { reply } => reply.is_closed(),
            Work::Vram { reply, .. } | Work::KvTrim { reply, .. } => reply.is_closed(),
            #[cfg(feature = "portable")]
            Work::VramQuery { reply, .. } => reply.is_closed(),
        }
    }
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
                if part
                    .get("type")
                    .is_some_and(|v| v != "text" && v != "input_text")
                    || part.get("image_url").is_some()
                {
                    return Err("only text content parts are supported");
                }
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
    let backend = server.control.backend;
    let (loaded, ready, limit) = server.control.readiness();
    if !loaded {
        return StatusCode::SERVICE_UNAVAILABLE.into_response();
    }
    if !ready {
        #[cfg(feature = "portable")]
        if backend == Backend::Portable {
            return refusal(
                StatusCode::NOT_IMPLEMENTED,
                server
                    .control
                    .chat_reason()
                    .unwrap_or(crate::portable_worker::MISSING_TOKENIZER_ERROR),
            );
        }
        return refusal(
            StatusCode::NOT_IMPLEMENTED,
            "chat unavailable for this session",
        );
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
        || request.max_tokens >= limit
    {
        return bad_request(
            "a user or tool turn and an output budget within the context are required",
        );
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

    let portable_tools = backend == Backend::Portable && server.control.tools_ready();
    let tool_turn = portable_tools
        && request.tools.as_ref().is_some_and(|t| !t.is_empty())
        && request.extra.get("tool_choice").is_none_or(|v| v != "none");
    if !backend.structured() {
        let thinking = request.enable_thinking == Some(true)
            || request.chat_template_kwargs.enable_thinking == Some(true);
        if thinking
            || (!portable_tools && request.tools.as_ref().is_some_and(|v| !v.is_empty()))
            || !request.chat_template_kwargs.extra.is_empty()
            || request.extra.iter().any(|(k, v)| {
                k != "model"
                    && !(portable_tools && k == "tool_choice" && (v == "auto" || v == "none"))
            })
        {
            return bad_request("this backend supports plain text chat only");
        }
        if !backend.sampling() && (!sampling.is_greedy() || request.seed.is_some())
            || request.min_p != 0.0
            || request.seed == Some(0)
            || (sampling.is_greedy() && (request.top_k != 0 || request.top_p != 1.0))
        {
            return bad_request("requested sampling controls unavailable for this backend");
        }
    }
    let enable_thinking = request
        .enable_thinking
        .or(request.chat_template_kwargs.enable_thinking)
        .unwrap_or(false);
    let tools = request
        .tools
        .filter(|t| !t.is_empty() && (backend.structured() || tool_turn));

    let mut normalized = Vec::with_capacity(request.messages.len());
    for msg in &request.messages {
        let content = match flatten_content(&msg.content) {
            Ok(c) => c,
            Err(err) => return bad_request(err),
        };
        if !backend.structured()
            && ((!tool_turn && msg.tool_calls.is_some())
                || msg.reasoning_content.is_some()
                || (msg.name.is_some() && !(tool_turn && msg.role == "tool"))
                || msg.extra.iter().any(|(k, v)| {
                    !(tool_turn && msg.role == "tool" && k == "tool_call_id" && v.is_string())
                })
                || (!(tool_turn && msg.role == "tool")
                    && !matches!(
                        msg.role.as_str(),
                        "system" | "user" | "assistant" | "developer"
                    ))
                || (backend == Backend::Portable
                    && (msg.role == "developer"
                        || CHAT_CONTROLS.iter().any(|s| content.contains(s)))))
        {
            return bad_request("message is incompatible with the plain text template");
        }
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

    #[cfg(feature = "portable")]
    let tools = if tool_turn {
        let mut declarations = tools.unwrap_or_default();
        let ids: Vec<_> = request
            .messages
            .iter()
            .map(|m| m.extra.get("tool_call_id").and_then(Value::as_str))
            .collect();
        if let Err(reason) =
            crate::portable_worker::tools::validate(&mut declarations).and_then(|_| {
                crate::portable_worker::tools::history(&mut normalized, &ids, &declarations)
            })
        {
            return bad_request(reason);
        }
        Some(declarations)
    } else {
        tools
    };
    let streaming = request.stream;
    let (accepted, checked) = oneshot::channel();
    let (events, mut output) = mpsc::channel(32);
    let mut pending = match server.control.submit(
        &server.requests,
        Work::Chat(ChatWork {
            messages: normalized,
            max_tokens: request.max_tokens,
            sampling,
            enable_thinking,
            tools,
            accepted,
            events,
        }),
        CHAT_BUDGET,
    ) {
        Ok(pending) => pending,
        Err(code) => return refusal(code, "chat unavailable for this session"),
    };
    match pending.wait(checked).await {
        Some(Ok(Ok(()))) => {}
        Some(Ok(Err(message))) => {
            pending.finish(Outcome::Failed);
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
        None => return StatusCode::GATEWAY_TIMEOUT.into_response(),
        _ => {
            pending.finish(Outcome::Failed);
            return StatusCode::SERVICE_UNAVAILABLE.into_response();
        }
    }

    if streaming {
        let stream_state = (output, 0usize, pending);
        let events = futures_util::stream::unfold(Some(stream_state), |state| async {
            let (mut receiver, mut tool_idx, mut pending) = state?;
            let next = pending.wait(receiver.recv()).await.flatten();
            if matches!(next, Some(ChatEvent::Failed)) {
                pending.finish(Outcome::Failed);
                return Some((Err(io::Error::other("generation failed")), None));
            }
            if !pending.valid() {
                pending.finish(Outcome::Uncertain);
                return Some((Err(io::Error::other("stale or expired turn")), None));
            }
            let event = match next {
                Some(ChatEvent::Reasoning(reasoning)) => {
                    let chunk = json!({
                        "object": "chat.completion.chunk",
                        "model": ALIAS,
                        "choices": [{"index": 0, "delta": {"reasoning_content": reasoning}}]
                    });
                    return Some((
                        Ok(format!("data: {chunk}\n\n")),
                        Some((receiver, tool_idx, pending)),
                    ));
                }
                Some(ChatEvent::Text(content)) => {
                    let chunk = json!({
                        "object": "chat.completion.chunk",
                        "model": ALIAS,
                        "choices": [{"index": 0, "delta": {"content": content}}]
                    });
                    return Some((
                        Ok(format!("data: {chunk}\n\n")),
                        Some((receiver, tool_idx, pending)),
                    ));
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
                    return Some((
                        Ok(format!("data: {chunk}\n\n")),
                        Some((receiver, tool_idx, pending)),
                    ));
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
                    if pending.finish(Outcome::Success) {
                        Ok(format!("data: {chunk}\n\ndata: [DONE]\n\n"))
                    } else {
                        Err(io::Error::other("stale or expired turn"))
                    }
                }
                _ => {
                    pending.finish(Outcome::Failed);
                    Err(io::Error::other("turn failed"))
                }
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
    while let Some(event) = pending.wait(output.recv()).await.flatten() {
        // A retired worker may still have an error in its private output queue.
        // Drain its bounded deltas only to recover that error, never to publish them.
        if matches!(event, ChatEvent::Failed) {
            pending.finish(Outcome::Failed);
            return refusal(StatusCode::BAD_GATEWAY, "generation failed");
        }
        if !pending.valid() {
            continue;
        }
        match event {
            ChatEvent::Reasoning(r) => reasoning.push_str(&r),
            ChatEvent::Text(text) => content.push_str(&text),
            ChatEvent::ToolCall(tc) => tool_calls.push(tc),
            ChatEvent::Complete {
                finish,
                usage,
                timings,
            } => {
                if !pending.finish(Outcome::Success) {
                    return StatusCode::SERVICE_UNAVAILABLE.into_response();
                }
                // Plain workers have already produced visible text, including literal tags.
                let (final_reasoning, final_content, final_tools) = if tool_turn {
                    (
                        None,
                        (!content.is_empty() || tool_calls.is_empty()).then_some(content),
                        tool_calls,
                    )
                } else if !backend.structured() {
                    (None, Some(content), Vec::new())
                } else if reasoning.is_empty() && tool_calls.is_empty() {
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
            ChatEvent::Failed => unreachable!("failure handled before stale replies"),
        }
    }
    if pending.finish(Outcome::Failed) {
        StatusCode::INTERNAL_SERVER_ERROR.into_response()
    } else {
        StatusCode::SERVICE_UNAVAILABLE.into_response()
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use tachylite_blackwell::v2::{CardExpertsV2, TierHitsV2};

    pub(crate) const BEARER: &str =
        "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef";

    fn spawn_mock_worker() -> (Arc<Server>, tokio::task::JoinHandle<()>) {
        let (requests, mut queue) = mpsc::channel::<Dispatch>(1);
        let control = Control::new(Backend::NativeV2, 32_768, Value::Null);
        control.ready(32_768, true, None);
        let server = Arc::new(Server {
            bearer: BEARER.into(),
            gpu_uuid: "GPU-f679838b-5590-b573-0fef-5b8acb8f38d6".into(),
            control,
            requests,
        });

        let handle = tokio::spawn(async move {
            let mut slots: i64 = 4096;
            while let Some(dispatch) = queue.recv().await {
                let Some((work, _running)) = dispatch.start() else {
                    continue;
                };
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

    pub(crate) async fn http_roundtrip(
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
        (
            StatusCode::from_u16(status_code).unwrap(),
            body_part.to_string(),
        )
    }

    #[tokio::test]
    async fn endpoints_enforce_constant_time_bearer_auth() {
        let (server, _worker) = spawn_mock_worker();
        let wrong = "ffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffff";
        for (method, path) in [
            ("GET", "/health"),
            ("GET", "/capabilities"),
            ("GET", "/v1/residency"),
            ("GET", "/v1/vram"),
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

        let (code, body) = http_roundtrip(
            Arc::clone(&server),
            "GET",
            "/v1/status",
            Some(BEARER),
            vec![],
        )
        .await;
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

    mod contracts;

    pub(crate) fn portable_fixture() -> (Arc<Server>, Arc<Control>, mpsc::Receiver<Dispatch>) {
        let (requests, queue) = mpsc::channel(1);
        let control = Control::new(Backend::Portable, 16, Value::Null);
        let server = Arc::new(Server {
            bearer: BEARER.into(),
            gpu_uuid: "portable".into(),
            control: control.clone(),
            requests,
        });
        (server, control, queue)
    }

    #[cfg(feature = "portable")]
    #[test]
    fn strata_kv_requests_reach_only_the_matching_dialect() {
        use crate::portable_worker::launch_spec_from_config;
        use std::ffi::OsString;
        use std::fs;

        let nonce = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir = std::env::temp_dir().join(format!("strata-kv-{}-{nonce}", std::process::id()));
        fs::create_dir(&dir).unwrap();
        for name in [
            "model.gguf",
            "model.basalt",
            "strata.exe",
            "index.txt",
            "native_experts.txt",
        ] {
            fs::write(dir.join(name), b"test only").unwrap();
        }
        fs::write(dir.join("dense.bin"), b"strata pack map v1\n").unwrap();
        let launch = |dialect: Option<StrataDialect>, extra: &[&str]| {
            let mut args = [
                "--host",
                "127.0.0.1",
                "--port",
                "18080",
                "--api-key",
                BEARER,
                "--ctx-size",
                "4096",
                "--batch-size",
                "256",
                "--ple-io",
                "direct",
                "--model",
            ]
            .map(OsString::from)
            .to_vec();
            if let Some(dialect) = dialect {
                args.push(dir.join("model.gguf").into());
                args.push("--strata-bin".into());
                args.push(dir.join("strata.exe").into());
                if dialect != StrataDialect::Legacy {
                    args.extend(["--strata-dialect", dialect.label()].map(OsString::from));
                }
                if dialect == StrataDialect::V0242Main {
                    args.push("--strata-pack".into());
                    args.push(dir.as_os_str().to_owned());
                }
            } else {
                args.push(dir.join("model.basalt").into());
            }
            args.extend(extra.iter().copied().map(OsString::from));
            LaunchConfig::parse(args)
        };
        assert!(launch(None, &["--strata-kv", "fp16"]).is_err());
        let native = launch(None, &["--kv", "k8v5"]).unwrap();
        assert_eq!(
            session(Backend::NativeV2, &native).evidence()["launch"]["requested_kv"],
            "k8v5"
        );
        let formats = [
            "auto", "fp16", "bf16", "int8", "fp8", "k8v4", "q8_0", "q5_0", "q4_0", "q4_1", "nvfp4",
            "q3", "k8v5", "",
        ];
        for (dialect, allowed) in [
            (
                StrataDialect::V0242Main,
                &["fp16", "bf16", "int8", "fp8", "q4_0", "k8v4"][..],
            ),
            (
                StrataDialect::V0242Muse,
                &["auto", "fp16", "q8_0", "q5_0", "q4_0", "q4_1", "nvfp4"][..],
            ),
            (StrataDialect::Legacy, &[][..]),
        ] {
            let check = |cfg: LaunchConfig, requested: Option<&str>| {
                let evidence = session(Backend::Portable, &cfg).evidence();
                assert_eq!(
                    evidence["launch"].get("requested_kv"),
                    Some(&json!(requested))
                );
                assert_eq!(evidence["launch"].get("effective_kv"), Some(&Value::Null));
                let spec = launch_spec_from_config(&cfg).unwrap();
                let args = spec.build_args_for(dialect).unwrap();
                assert_eq!(
                    args.iter().filter(|s| *s == "--kv").count(),
                    usize::from(requested.is_some())
                );
                assert!(!args.iter().any(|s| s == "--strata-kv" || s == "--kv-swa"));
                if let Some(value) = requested {
                    assert!(args.windows(2).any(|pair| pair == ["--kv", value]));
                }
            };
            check(launch(Some(dialect), &[]).unwrap(), None);
            for format in formats {
                let parsed = launch(Some(dialect), &["--strata-kv", format]);
                assert_eq!(
                    parsed.is_ok(),
                    allowed.contains(&format),
                    "{dialect:?} {format}"
                );
                if let Ok(cfg) = parsed {
                    check(cfg, Some(format));
                }
            }
            for other in ["--kv", "--strata-kv"] {
                assert!(launch(Some(dialect), &["--strata-kv", "fp16", other, "fp16"]).is_err());
            }
        }
    }

    #[cfg(feature = "portable")]
    #[test]
    fn strata_kv_evidence_only_publishes_consistent_reports_while_ready() {
        use StrataDialect::{V0242Main as Main, V0242Muse as Muse};
        for (dialect, request, report, effective) in [
            (Main, None, Some(("fp16", None)), Some("fp16")),
            (Main, Some("k8v4"), Some(("k8v4", None)), Some("k8v4")),
            (Main, Some("int8"), Some(("fp16", None)), None),
            (
                Muse,
                Some("auto"),
                Some(("q5_0", Some("fp16"))),
                Some("q5_0"),
            ),
            (Muse, Some("q4_1"), Some(("q4_0", Some("fp16"))), None),
            (Muse, Some("q4_1"), None, None),
        ] {
            let launch = json!({"requested_kv":request,"effective_kv":null});
            let c = Control::new(Backend::Portable, 16, launch.clone());
            c.portable_protocol(dialect, None, report);
            assert_eq!(c.evidence()["launch"], launch);
            c.portable_ready(13, true, true, false, false, 1);
            c.portable_protocol(dialect, None, Some(("bf16", None)));
            let ready = c.evidence();
            assert_eq!(ready["launch"]["requested_kv"], json!(request));
            assert_eq!(ready["launch"]["effective_kv"], json!(effective));
            assert_eq!(
                ready["launch"]["effective_kv_source"],
                json!(effective.map(|_| "strata_info"))
            );
            assert_eq!(
                ready["launch"]["effective_kv_swa"],
                json!(effective.and(report).and_then(|(_, swa)| swa))
            );
            assert_eq!(ready["observation"], Value::Null);
            c.retire();
            assert_eq!(c.evidence()["launch"], launch);
        }
    }

    #[cfg(feature = "portable")]
    #[test]
    fn stock_strata_gpu_pin_requires_one_matching_uuid() {
        use std::env::VarError;

        const GPU: &str = "GPU-12345678-90ab-cdef-0123-456789abcdef";
        const OTHER_GPU: &str = "GPU-abcdef01-2345-6789-abcd-ef0123456789";
        for dialect in [StrataDialect::V0242Main, StrataDialect::V0242Muse] {
            assert_eq!(
                portable_gpu_pin(dialect, Ok(GPU.into()), Ok(GPU.to_ascii_uppercase())).unwrap(),
                GPU,
            );
            assert_eq!(
                portable_gpu_pin(dialect, Err(VarError::NotPresent), Ok("0,1".into())).unwrap(),
                "portable",
            );
            for (pin, visible) in [
                (Ok(GPU.into()), Err(VarError::NotPresent)),
                (Ok(GPU.into()), Ok(OTHER_GPU.into())),
                (Ok(GPU.into()), Ok(format!("{GPU},{OTHER_GPU}"))),
                (Ok(GPU.into()), Ok("0".into())),
                (Ok("GPU-12345678".into()), Ok("GPU-12345678".into())),
                (Ok("".into()), Ok("".into())),
                (Ok(GPU.into()), Err(VarError::NotUnicode("fixture".into()))),
                (Err(VarError::NotUnicode("fixture".into())), Ok(GPU.into())),
                (
                    Err(VarError::NotPresent),
                    Err(VarError::NotUnicode("fixture".into())),
                ),
            ] {
                assert_eq!(
                    portable_gpu_pin(dialect, pin, visible).unwrap_err().kind(),
                    io::ErrorKind::InvalidInput,
                );
            }
        }
    }

    #[cfg(feature = "portable")]
    #[test]
    fn legacy_strata_gpu_metadata_keeps_its_existing_fallback() {
        use std::env::VarError;

        assert_eq!(
            portable_gpu_pin(
                StrataDialect::Legacy,
                Ok("legacy-device".into()),
                Err(VarError::NotPresent),
            )
            .unwrap(),
            "legacy-device",
        );
        assert_eq!(
            portable_gpu_pin(
                StrataDialect::Legacy,
                Err(VarError::NotUnicode("fixture".into())),
                Err(VarError::NotUnicode("fixture".into())),
            )
            .unwrap(),
            "portable",
        );
    }

    #[cfg(feature = "portable")]
    #[tokio::test]
    async fn portable_vram_endpoints_and_501_missing_tokenizer_work() {
        let (server, control, mut queue) = portable_fixture();
        control.ready(16, false, None);

        let _worker = tokio::spawn(async move {
            while let Some(dispatch) = queue.recv().await {
                let Some((work, _running)) = dispatch.start() else {
                    continue;
                };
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
