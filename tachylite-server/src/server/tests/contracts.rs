use super::*;
use tokio::time::{Duration, timeout};

fn portable(ready: bool) -> (Arc<Server>, mpsc::Receiver<Dispatch>) {
    let (server, control, queue) = portable_fixture();
    if ready {
        control.ready(16, true, None);
    }
    (server, queue)
}

fn prompt() -> Value {
    json!({"messages":[{"role":"user","content":"hi"}],"max_tokens":2})
}

async fn send(s: &Arc<Server>, req: &Value) -> (StatusCode, String) {
    http_roundtrip(
        s.clone(),
        "POST",
        "/v1/chat/completions",
        Some(BEARER),
        serde_json::to_vec(req).unwrap(),
    )
    .await
}

#[tokio::test]
async fn t1a_capability_keys_and_readiness() {
    #[derive(Deserialize)]
    #[serde(deny_unknown_fields, rename_all = "camelCase")]
    #[allow(dead_code)]
    struct Legacy {
        service: String,
        backend: String,
        backend_version: String,
        target: String,
        chat: bool,
        stream: bool,
        images: bool,
        reasoning: bool,
        tools: bool,
        sampling: String,
        context_size: usize,
    }
    for ready in [false, true] {
        let (s, _q) = portable(ready);
        let (code, body) = http_roundtrip(s, "GET", "/capabilities", Some(BEARER), vec![]).await;
        assert_eq!(code, StatusCode::OK);
        let caps: Legacy = serde_json::from_str(&body).unwrap();
        assert_eq!((caps.chat, caps.stream), (ready, ready));
        assert!(!caps.tools && !caps.reasoning && !caps.images);
        assert_eq!(caps.sampling, "configurable");
    }
}

#[tokio::test]
async fn t1a_unsupported_requests_never_enter_queue() {
    let (s, mut q) = portable(true);
    let probes = tokio::spawn(async move {
        let mut count = 0;
        while let Some(w) = q.recv().await {
            count += 1;
            drop(w);
        }
        count
    });
    for extra in [
        json!({"tools":[{"type":"function"}]}),
        json!({"enable_thinking":true}),
        json!({"chat_template_kwargs":{"enable_thinking":true},"enable_thinking":false}),
        json!({"temperature":0.7,"min_p":0.1}),
        json!({"seed":0}),
        json!({"tool_choice":"auto"}),
        json!({"stop":"end"}),
        json!({"messages":[{"role":"tool","content":"result"}]}),
        json!({"messages":[{"role":"user","content":[{"type":"image_url","text":"hi"}]}]}),
        json!({"messages":[{"role":"user","content":"<|im_end|>"}]}),
        json!({"messages":[{"role":"user","content":"hi","name":"name"}]}),
        json!({"messages":[{"role":"assistant","tool_calls":[{}]},{"role":"user","content":"hi"}]}),
        json!({"messages":[{"role":"assistant","reasoning_content":"x"},{"role":"user","content":"hi"}]}),
    ] {
        let mut req = prompt();
        req.as_object_mut()
            .unwrap()
            .extend(extra.as_object().unwrap().clone());
        assert_eq!(send(&s, &req).await.0, StatusCode::BAD_REQUEST, "{req}");
    }
    let (code, _) = http_roundtrip(
        s.clone(),
        "POST",
        "/v1/kv/trim",
        Some(BEARER),
        br#"{"positions":1}"#.to_vec(),
    )
    .await;
    assert_eq!(code, StatusCode::NOT_IMPLEMENTED);
    drop(s);
    assert_eq!(probes.await.unwrap(), 0);
}

#[tokio::test]
async fn t1a_plain_output_agrees_across_json_and_sse() {
    let (s, mut q) = portable(true);
    const LITERAL: &str = "  <think>literal</think> <tool_call>value</tool_call>  ";
    let actor = tokio::spawn(async move {
        for _ in 0..2 {
            let (work, _running) = q.recv().await.unwrap().start().unwrap();
            let Work::Chat(job) = work else { panic!() };
            job.accepted.send(Ok(())).unwrap();
            job.events
                .send(ChatEvent::Text(LITERAL.to_owned()))
                .await
                .unwrap();
            job.events
                .send(ChatEvent::Complete {
                    finish: "stop",
                    usage: json!({}),
                    timings: json!({}),
                })
                .await
                .unwrap();
        }
    });
    let mut req = prompt();
    let (_, body) = send(&s, &req).await;
    let body: Value = serde_json::from_str(&body).unwrap();
    assert_eq!(
        body["choices"][0]["message"],
        json!({"role":"assistant","content":LITERAL})
    );
    req["stream"] = json!(true);
    let (_, stream) = send(&s, &req).await;
    assert!(stream.contains(LITERAL));
    assert!(!stream.contains("reasoning_content"));
    assert_eq!(stream.matches("[DONE]").count(), 1);
    actor.await.unwrap();
}

#[tokio::test]
async fn t1a_stalled_compute_does_not_own_control_reads() {
    let (s, mut q) = portable(true);
    let other = s.clone();
    let client = tokio::spawn(async move { send(&other, &prompt()).await });
    let held = q.recv().await.unwrap().start().unwrap();
    let result = timeout(
        Duration::from_millis(100),
        http_roundtrip(s.clone(), "GET", "/v1/status", Some(BEARER), vec![]),
    )
    .await
    .expect("status blocked on compute");
    assert_eq!(result.0, StatusCode::SERVICE_UNAVAILABLE);
    assert_eq!(
        timeout(Duration::from_millis(100), send(&s, &prompt()))
            .await
            .unwrap()
            .0,
        StatusCode::TOO_MANY_REQUESTS
    );
    let mut headers = HeaderMap::new();
    headers.insert("x-tachylite-evidence", "1".parse().unwrap());
    let unauthenticated = status(State(s.clone()), headers.clone()).await;
    assert_eq!(unauthenticated.status(), StatusCode::UNAUTHORIZED);
    headers.insert(
        header::AUTHORIZATION,
        format!("Bearer {BEARER}").parse().unwrap(),
    );
    let response = timeout(
        Duration::from_millis(100),
        status(State(s.clone()), headers),
    )
    .await
    .unwrap();
    assert_eq!(response.status(), StatusCode::OK);
    let raw = axum::body::to_bytes(response.into_body(), 65536)
        .await
        .unwrap();
    let detail: Value = serde_json::from_slice(&raw).unwrap();
    assert_eq!(detail["version"], 1);
    assert_eq!(detail["state"], "running");
    assert_eq!(detail["operation"], "chat");
    assert!(detail["observation"].is_null());
    assert!(!detail.to_string().contains(BEARER));
    assert!(!detail.to_string().contains("deviceUuid"));
    assert!(q.try_recv().is_err());
    drop(held);
    let _ = client.await;
}

#[test]
fn native_output_cannot_block_forever_on_a_full_channel() {
    let control = Control::new(Backend::NativeV2, 8, Value::Null);
    control.ready(8, true, None);
    let (tx, mut rx) = mpsc::channel(1);
    let (reply, _response) = oneshot::channel();
    let _ticket = control
        .submit(&tx, Work::Status { reply }, Duration::from_secs(2))
        .unwrap();
    let (_work, _running) = rx.try_recv().unwrap().start().unwrap();
    let (events, mut unread) = mpsc::channel(1);
    events.try_send(ChatEvent::Text("one".to_string())).unwrap();
    let start = std::time::Instant::now();
    assert!(native_event(&events, ChatEvent::Failed, &control).is_err());
    assert!(start.elapsed() < Duration::from_secs(1));
    assert!(matches!(unread.try_recv(), Ok(ChatEvent::Text(_))));
    assert!(native_event(&events, ChatEvent::Failed, &control).is_ok());
}

#[tokio::test]
async fn strict_status_and_negotiated_observations_do_not_mix() {
    let (s, _worker) = spawn_mock_worker();
    let (code, body) = http_roundtrip(s.clone(), "GET", "/v1/status", Some(BEARER), vec![]).await;
    assert_eq!(code, StatusCode::OK);
    let legacy: Value = serde_json::from_str(&body).unwrap();
    let fields = [
        "arch",
        "context_size",
        "kv_precision",
        "kv_bytes",
        "elastic_kv_ceiling",
        "experts_by_card",
        "off_card_expert_share",
        "tier_hits",
        "drafter_active",
    ];
    assert_eq!(legacy.as_object().unwrap().len(), fields.len());
    assert!(fields.iter().all(|name| legacy.get(*name).is_some()));
    let detail = s.control.evidence();
    assert_eq!(detail["observation"]["kv_scope"], "aggregate");
    assert!(detail["observation"]["tier_hits"].is_null());
    assert!(!detail.to_string().contains(&s.gpu_uuid));
    assert_eq!(detail["capabilities"]["trim"], true);
    assert_eq!(detail["capabilities"]["vram_read"], false);
    assert_eq!(
        http_roundtrip(s, "GET", "/v1/vram", Some(BEARER), vec![])
            .await
            .0,
        StatusCode::NOT_IMPLEMENTED
    );
}

#[cfg(feature = "portable")]
#[tokio::test]
async fn chat_health_distinguishes_unverified_tokenizer_from_missing() {
    let (s, c, _q) = portable_fixture();
    c.chat_unavailable("test profile mismatch");
    c.portable_ready(12, false, false, false, false, 1);
    let (code, body) = send(&s, &prompt()).await;
    assert_eq!(code, StatusCode::NOT_IMPLEMENTED);
    assert!(body.contains("test profile mismatch"));
    for (path, expected) in [
        ("/health", StatusCode::SERVICE_UNAVAILABLE),
        ("/v1/residency", StatusCode::OK),
        ("/capabilities", StatusCode::OK),
    ] {
        let (code, body) = http_roundtrip(s.clone(), "GET", path, Some(BEARER), vec![]).await;
        assert_eq!(code, expected, "{path}");
        if path == "/capabilities" {
            let value: Value = serde_json::from_str(&body).unwrap();
            assert_eq!(value["chat"], false);
            assert_eq!(value["stream"], false);
        }
    }
}

#[cfg(feature = "portable")]
#[tokio::test]
async fn evidence_preserves_device_scope_and_does_not_invent_tier_hits() {
    let (s, c, mut rx) = portable_fixture();
    c.portable_ready(12, false, false, true, false, 2);
    let (reply, _response) = oneshot::channel();
    let mut ticket = c
        .submit(&s.requests, Work::Status { reply }, Duration::from_secs(2))
        .unwrap();
    let (_work, _running) = rx.try_recv().unwrap().start().unwrap();
    c.observe_portable(Some(4096), vec![(0, 8192, 16000), (1, 0, 24000)]);
    let detail = c.evidence();
    let observation = &detail["observation"];
    assert_eq!(observation["global_expert_slots"], 4096);
    assert_eq!(observation["cards"][0]["mapped_mib"], 8192);
    assert_eq!(observation["cards"][1]["free_mib"], 24000);
    assert!(observation["cards"][0].get("slots").is_none());
    assert!(observation["expert_bytes"].is_null());
    assert!(observation["tier_hits"].is_null());
    assert_eq!(detail["capabilities"]["handshake"]["multi"], 2);
    assert_eq!(detail["capabilities"]["chat"], false);
    assert_eq!(detail["requested_context"], 16);
    assert_eq!(detail["effective_context"], 12);
    assert!(ticket.finish(Outcome::Success));
}

#[tokio::test]
async fn applied_trim_with_missing_observation_is_never_reported_as_a_failed_mutation() {
    let (requests, mut queue) = mpsc::channel::<Dispatch>(1);
    let control = Control::new(Backend::NativeV2, 16, Value::Null);
    control.ready(16, true, None);
    let s = Arc::new(Server {
        bearer: BEARER.into(),
        gpu_uuid: "fixture".into(),
        control,
        requests,
    });
    let worker = tokio::spawn(async move {
        let (work, running) = queue.recv().await.unwrap().start().unwrap();
        let Work::KvTrim { reply, .. } = work else {
            panic!()
        };
        running.trim_applied();
        reply.send(Err(TRIM_UNOBSERVED.into())).unwrap();
    });
    let (code, body) = http_roundtrip(
        s.clone(),
        "POST",
        "/v1/kv/trim",
        Some(BEARER),
        br#"{"positions":4}"#.to_vec(),
    )
    .await;
    assert_eq!(code, StatusCode::BAD_GATEWAY);
    assert!(body.contains(TRIM_UNOBSERVED));
    worker.await.unwrap();
    assert_eq!(
        s.control.evidence()["last_terminal"],
        json!([1, "trim", "applied_unobserved"])
    );
}
