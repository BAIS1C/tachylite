use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::OnceLock;
use std::time::{Duration, Instant};

use tachylite_portable::strata::{
    StrataCleanup, StrataDone, StrataError, StrataLaunchSpec, StrataProcess, StrataSampling,
    StrataTimeouts,
};

fn fixture() -> &'static Path {
    static FIXTURE: OnceLock<PathBuf> = OnceLock::new();
    FIXTURE.get_or_init(|| {
        let source = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/strata_child.rs");
        let test_dir = std::env::current_exe().expect("integration test executable");
        let executable = test_dir
            .parent()
            .expect("directory of integration test executable")
            .join(format!(
                "strata-child-{}{}",
                std::process::id(),
                std::env::consts::EXE_SUFFIX
            ));
        let rustc = std::env::var_os("RUSTC").unwrap_or_else(|| "rustc".into());
        let output = Command::new(rustc)
            .arg("--edition=2024")
            .arg(&source)
            .arg("-o")
            .arg(&executable)
            .output()
            .expect("run rustc for the synthetic executable");
        assert!(
            output.status.success(),
            "{}",
            String::from_utf8_lossy(&output.stderr)
        );
        executable
    })
}

fn spawn(mode: &str) -> StrataProcess {
    StrataProcess::spawn_with_timeouts(&spec(mode), timeouts()).expect("synthetic READY")
}

fn timeouts() -> StrataTimeouts {
    StrataTimeouts {
        startup: Duration::from_millis(800),
        frame: Duration::from_millis(300),
        generation: Duration::from_secs(3),
        vram: Duration::from_millis(200),
        write: Duration::from_millis(200),
        stop: Duration::from_millis(200),
        shutdown: Duration::from_millis(250),
        reap: Duration::from_millis(700),
    }
}

fn spec(mode: &str) -> StrataLaunchSpec {
    StrataLaunchSpec {
        executable: fixture().to_owned(),
        model_path: PathBuf::from(mode),
        mmproj_path: None,
        draft_model_path: None,
        ctx_size: None,
        vram_elastic_mib: None,
        extra_args: Vec::new(),
    }
}

#[test]
fn malformed_a_cannot_leak_tokens_or_done_to_b() {
    let mut failed = spawn("malformed");
    assert!(
        failed
            .generate(
                4,
                &StrataSampling::default(),
                &[1],
                |_| {},
                |_| {},
                || false
            )
            .is_err()
    );

    let mut leaked = Vec::new();
    let result = failed.generate(
        4,
        &StrataSampling::default(),
        &[2],
        |token| leaked.push(token),
        |_| {},
        || false,
    );
    assert!(
        result.is_err() && leaked.is_empty(),
        "B read A's response: tokens={leaked:?}, result={result:?}"
    );
    drop(failed);

    let mut fresh = spawn("normal");
    let mut tokens = Vec::new();
    let result = fresh
        .generate(
            4,
            &StrataSampling::default(),
            &[2],
            |token| tokens.push(token),
            |_| {},
            || false,
        )
        .expect("B succeeds in a fresh process");
    assert_eq!(tokens, [202]);
    assert_eq!(result.prompt_ms, 4.0);
    assert_eq!(result.decode_ms, 5.0);
    fresh.shutdown().expect("fresh child exits cleanly");
}

#[test]
fn startup_deadlines_and_frame_limits_reap_the_child() {
    for (mode, deadline_expected) in [
        ("no_ready", true),
        ("partial_ready", true),
        ("oversized_ready", false),
        ("info_flood", false),
    ] {
        let start = Instant::now();
        let result = StrataProcess::spawn_with_timeouts(&spec(mode), timeouts());
        let Err(StrataError::Startup { source, cleanup }) = result else {
            panic!("{mode}: expected explicit startup and cleanup results");
        };
        assert!(cleanup.is_reaped(), "{mode}: {cleanup:?}");
        assert_eq!(
            matches!(*source, StrataError::Timeout("READY")),
            deadline_expected,
            "{mode}: {source}"
        );
        assert!(start.elapsed() < Duration::from_secs(3), "{mode}");
        assert_fresh_turn();
    }
}

#[test]
fn ambiguous_or_incomplete_generation_retires_and_requires_fresh_child() {
    for mode in ["duplicate", "unknown_finish", "partial_gen"] {
        let mut child = spawn(mode);
        let mut tokens = Vec::new();
        let err = call(&mut child, 1, &mut tokens, || false).unwrap_err();
        if mode == "partial_gen" {
            assert!(matches!(err, StrataError::Timeout("GEN response")), "{err}");
            assert!(tokens.is_empty());
        } else {
            assert!(matches!(err, StrataError::Protocol(_)), "{err}");
        }
        assert_retired(&mut child);
        assert_fresh_turn();
    }
}

#[test]
fn continuous_progress_cannot_extend_the_generation_budget() {
    let mut budgets = timeouts();
    budgets.generation = Duration::from_millis(160);
    let mut child = StrataProcess::spawn_with_timeouts(&spec("progress_forever"), budgets).unwrap();
    let mut progresses = 0;
    let start = Instant::now();
    let result = child.generate(
        4,
        &StrataSampling::default(),
        &[1],
        |_| {},
        |_| progresses += 1,
        || false,
    );
    assert!(
        matches!(result, Err(StrataError::Timeout("GEN response"))),
        "{result:?}"
    );
    assert!(progresses > 0);
    assert!(start.elapsed() < Duration::from_secs(2));
    assert_retired(&mut child);
    assert_fresh_turn();
}

#[test]
fn cancellation_polls_during_silent_generation_and_negotiates_stop() {
    let mut child = spawn("cooperative_stop");
    let mut tokens = Vec::new();
    let start = Instant::now();
    let done = call(&mut child, 1, &mut tokens, || {
        start.elapsed() >= Duration::from_millis(40)
    })
    .expect("silent GEN acknowledges negotiated STOP");
    assert_eq!(done.finish, "cancel");
    assert!(tokens.is_empty());
    assert!(child.is_reusable());
    let done = call(&mut child, 2, &mut tokens, || false).unwrap();
    assert_eq!(done.finish, "eos");
    assert_eq!(tokens, [202]);
    child.shutdown().unwrap();

    for mode in ["no_stop", "ignored_stop", "racing_stop"] {
        let mut child = spawn(mode);
        let mut tokens = Vec::new();
        let start = Instant::now();
        let err = call(&mut child, 1, &mut tokens, || {
            start.elapsed() >= Duration::from_millis(40)
        })
        .unwrap_err();
        if mode == "ignored_stop" {
            assert!(
                matches!(err, StrataError::Timeout("STOP acknowledgement")),
                "{err}"
            );
        } else {
            assert!(matches!(err, StrataError::Cancelled), "{err}");
        }
        assert!(start.elapsed() < Duration::from_secs(2), "{mode}");
        assert!(tokens.is_empty());
        assert_retired(&mut child);
        assert_fresh_turn();
    }
}

#[test]
fn vram_acknowledgement_and_pipe_writes_are_bounded() {
    for (mode, reserve, device) in [
        ("late_vram", None, None),
        ("bare_vram", Some(2048), None),
        ("wrong_scope", Some(2048), Some(1)),
    ] {
        let mut child = spawn(mode);
        let err = child.vram(reserve, device).unwrap_err();
        if mode == "late_vram" {
            assert!(
                matches!(err, StrataError::Timeout("VRAM acknowledgement")),
                "{err}"
            );
        } else {
            assert!(matches!(err, StrataError::Protocol(_)), "{err}");
        }
        assert_retired(&mut child);
        assert_fresh_turn();
    }

    let prompt = vec![123_456_789; 256_000];
    for should_cancel in [false, true] {
        let mut child = spawn("no_read");
        let err = child
            .generate(
                4,
                &StrataSampling::default(),
                &prompt,
                |_| {},
                |_| {},
                || should_cancel,
            )
            .unwrap_err();
        if should_cancel {
            assert!(matches!(err, StrataError::Cancelled), "{err}");
        } else {
            assert!(
                matches!(err, StrataError::Timeout("command write")),
                "{err}"
            );
        }
        assert_retired(&mut child);
        assert_fresh_turn();
    }
}

#[test]
fn shutdown_reports_primary_error_and_confirmed_exit_separately() {
    let (result, cleanup) = spawn("normal").shutdown_with_outcome();
    assert!(result.is_ok());
    assert_eq!(cleanup, StrataCleanup::CleanExit);

    let (result, cleanup) = spawn("ignore_quit").shutdown_with_outcome();
    assert!(
        matches!(result, Err(StrataError::Timeout("QUIT exit"))),
        "{result:?}"
    );
    assert_eq!(cleanup, StrataCleanup::ForcedExit);

    let (result, cleanup) = spawn("nonzero_quit").shutdown_with_outcome();
    assert!(matches!(result, Err(StrataError::ExitFailed(status)) if status.code() == Some(17)));
    assert_eq!(cleanup, StrataCleanup::UncleanExit);
    assert_fresh_turn();
}

fn call(
    child: &mut StrataProcess,
    token: u32,
    tokens: &mut Vec<u32>,
    should_cancel: impl FnMut() -> bool,
) -> Result<StrataDone, StrataError> {
    child.generate(
        4,
        &StrataSampling::default(),
        &[token],
        |token| tokens.push(token),
        |_| {},
        should_cancel,
    )
}

fn assert_retired(child: &mut StrataProcess) {
    assert!(!child.is_reusable());
    assert!(
        child
            .cleanup_outcome()
            .is_some_and(StrataCleanup::is_reaped)
    );
    let mut tokens = Vec::new();
    assert!(matches!(
        call(child, 2, &mut tokens, || false),
        Err(StrataError::Retired)
    ));
    assert!(tokens.is_empty());
}

fn assert_fresh_turn() {
    let mut fresh = spawn("normal");
    let mut tokens = Vec::new();
    let done = call(&mut fresh, 2, &mut tokens, || false).unwrap();
    assert_eq!(tokens, [202]);
    assert_eq!(done.prompt_ms, 4.0);
    assert_eq!(done.decode_ms, 5.0);
    fresh.shutdown().unwrap();
}
