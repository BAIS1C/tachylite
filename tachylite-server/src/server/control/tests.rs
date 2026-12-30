use super::*;
use tokio::sync::oneshot;

const FIXTURE: &str = include_str!("../../../tests/fixtures/worker_lifecycle_v1.json");

#[test]
fn lifecycle_fixture_replays_and_rejects_contradictions() {
    let decode = || serde_json::from_str::<Trace>(FIXTURE).unwrap();
    let expected = replay::Summary {
        last: Some((2, Operation::Chat, Outcome::Uncertain)),
        reaped: Some(true),
    };
    assert_eq!(decode().replay(), Ok(expected));
    assert_eq!(decode().replay(), decode().replay());
    for mutate in [
        |t: &mut Trace| t.dropped += 1,
        |t: &mut Trace| t.version += 1,
        |t: &mut Trace| t.events[1].epoch += 1,
        |t: &mut Trace| t.events[7].job = Some(5),
        |t: &mut Trace| t.events[9].tick_us = 1,
        |t: &mut Trace| t.events[6].sequence = 9,
        |t: &mut Trace| t.events[11].transition = Transition::Terminal(Outcome::Success),
        |t: &mut Trace| t.events[7].transition = Transition::Terminal(Outcome::Failed),
        |t: &mut Trace| {
            t.events.pop_back();
        },
    ] {
        let mut t = decode();
        mutate(&mut t);
        assert!(t.replay().is_err());
    }
}

fn control() -> Arc<Control> {
    let control = Control::new(Backend::NativeV2, 64, Value::Null);
    control.ready(48, true, None);
    control
}

#[cfg(feature = "portable")]
#[test]
fn portable_vram_negotiation_gates_capabilities_and_dispatch_together() {
    for (query, reserve) in [(false, false), (false, true), (true, true)] {
        let c = Control::new(Backend::Portable, 4096, Value::Null);
        c.portable_vram_support(query, reserve);
        c.portable_ready(4096, false, true, false, false, 1);
        // A second announcement cannot upgrade the live session.
        c.portable_vram_support(true, true);
        let caps = &c.evidence()["capabilities"];
        assert_eq!(caps["vram_read"], query);
        assert_eq!(caps["reserve"], reserve);
        assert_eq!(caps["status"], true);
        for (reserve_mib, allowed) in [(None, query), (Some(3072), reserve)] {
            let (tx, rx) = mpsc::channel(1);
            let (reply, _response) = oneshot::channel();
            let result = c.submit(
                &tx,
                Work::VramQuery {
                    reserve_mib,
                    device: None,
                    reply,
                },
                Duration::from_secs(1),
            );
            assert_eq!(rx.len(), usize::from(allowed));
            assert_eq!(
                result.err(),
                (!allowed).then_some(StatusCode::NOT_IMPLEMENTED)
            );
        }
    }
}

#[test]
fn queued_mutations_recheck_limits_lease_and_receiver() {
    for reason in ["expired", "disconnected", "retired", "abandoned"] {
        let c = control();
        let (tx, mut rx) = mpsc::channel(1);
        let (reply, response) = oneshot::channel();
        let budget = if reason == "expired" {
            Duration::ZERO
        } else {
            Duration::from_secs(10)
        };
        let mut pending = c
            .submit(
                &tx,
                Work::KvTrim {
                    positions: 4,
                    reply,
                },
                budget,
            )
            .unwrap();
        match reason {
            "retired" => c.retire(),
            "disconnected" => drop(response),
            "abandoned" => {
                pending.finish(Outcome::Cancelled);
            }
            _ => {}
        }
        assert!(rx.try_recv().unwrap().start().is_none());
        assert!(!pending.finish(Outcome::Success));
        assert_ne!(c.lock().last.unwrap().2, Outcome::Success);
    }
}

#[test]
fn stale_reply_does_not_commit_after_retirement_or_override_cleanup() {
    let c = control();
    let (tx, mut rx) = mpsc::channel(1);
    let (reply, _response) = oneshot::channel();
    let mut pending = c
        .submit(
            &tx,
            Work::Vram {
                vram_reserve_mib: 100,
                reply,
            },
            Duration::from_secs(2),
        )
        .unwrap();
    let (_, running) = rx.try_recv().unwrap().start().unwrap();
    c.retire();
    assert!(!pending.finish(Outcome::Success));
    assert!(!pending.finish(Outcome::Failed));
    drop(running);
    c.cleanup(false);
    c.cleanup(true);
    let evidence = c.evidence();
    assert_eq!(evidence["child_reaped"], false);
    assert_eq!(
        evidence["last_terminal"],
        json!([1, "reserve", "uncertain"])
    );
    let trace: Trace = serde_json::from_value(evidence["trace"].clone()).unwrap();
    assert_eq!(trace.replay().unwrap().reaped, Some(false));
}

#[test]
fn cancellation_keeps_the_owner_until_return_and_never_implies_reclamation() {
    let c = control();
    let (tx, mut rx) = mpsc::channel(1);
    let (reply, _response) = oneshot::channel();
    let pending = c
        .submit(
            &tx,
            Work::KvTrim {
                positions: 7,
                reply,
            },
            Duration::from_secs(2),
        )
        .unwrap();
    let (_, running) = rx.try_recv().unwrap().start().unwrap();
    drop(pending);
    let before = c.evidence();
    assert_eq!(before["state"], "draining");
    assert_eq!(before["last_terminal"], json!([1, "trim", "uncertain"]));
    assert!(before["bytes_reclaimed"].is_null());
    assert!(before["moves_completed"].is_null());
    let (reply, _response) = oneshot::channel();
    assert_eq!(
        c.submit(&tx, Work::Status { reply }, Duration::from_secs(1))
            .err(),
        Some(StatusCode::SERVICE_UNAVAILABLE)
    );
    drop(running);
    assert_eq!(c.evidence()["state"], "ready");
}

#[tokio::test]
async fn stalled_client_cannot_hold_executor_past_its_deadline() {
    let c = control();
    let (tx, mut rx) = mpsc::channel(1);
    let (reply, _response) = oneshot::channel();
    let _held = c
        .submit(&tx, Work::Status { reply }, Duration::from_millis(30))
        .unwrap();
    let (_, running) = rx.try_recv().unwrap().start().unwrap();
    drop(running);
    tokio::time::sleep(Duration::from_millis(60)).await;
    assert_eq!(c.evidence()["state"], "ready");
    assert_eq!(
        c.evidence()["last_terminal"],
        json!([1, "status", "uncertain"])
    );
}

#[tokio::test]
async fn acknowledged_trim_survives_a_stalled_observation() {
    let c = control();
    let (tx, mut rx) = mpsc::channel(1);
    let (reply, _response) = oneshot::channel();
    let pending = c
        .submit(
            &tx,
            Work::KvTrim {
                positions: 2,
                reply,
            },
            Duration::from_millis(50),
        )
        .unwrap();
    let (_, running) = rx.try_recv().unwrap().start().unwrap();
    running.trim_applied();
    tokio::time::sleep(Duration::from_millis(90)).await;
    assert!(pending.applied_unobserved());
    assert_eq!(c.evidence()["state"], "draining");
    drop(running);
    assert_eq!(
        c.evidence()["last_terminal"],
        json!([1, "trim", "applied_unobserved"])
    );
}

#[test]
fn overflowing_history_is_incomplete_but_terminal_is_authoritative() {
    let c = control();
    let (tx, mut rx) = mpsc::channel(1);
    for _ in 0..40 {
        let (reply, _response) = oneshot::channel();
        let mut pending = c
            .submit(&tx, Work::Status { reply }, Duration::from_secs(2))
            .unwrap();
        let (_work, _running) = rx.try_recv().unwrap().start().unwrap();
        pending.observe_native(&tachylite_blackwell::v2::TelemetryV2 {
            kv_bytes: 4 * 1024 * 1024,
            ..Default::default()
        });
        assert!(pending.finish(Outcome::Success));
    }
    c.cleanup(true);
    let evidence = c.evidence();
    assert_eq!(evidence["last_terminal"], json!([40, "status", "success"]));
    assert_eq!(evidence["observation"]["kv_bytes"], 4 * 1024 * 1024);
    assert!(evidence["observation"]["tier_hits"].is_null());
    assert_eq!(evidence["trace_complete"], false);
    let s = c.lock();
    assert_eq!(s.trace.events.len(), EVENT_LIMIT);
    assert!(s.trace.dropped > 0);
    assert!(s.trace.replay().is_err());
}
