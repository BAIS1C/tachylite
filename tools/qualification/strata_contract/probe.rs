// Codex Desktop GPT-6 (gpt-6). Host-only checks against Tachylite's own parser.
use std::fmt::Write as _;
use std::path::PathBuf;

// The extracted pure functions only construct these two variants. No thiserror,
// child transport, or other Cargo dependencies are required for the fixture.
#[derive(Debug)]
pub enum StrataError {
    Protocol(String),
    InvalidCommand(String),
}

include!("wire.rs");

use StrataDialect::{Legacy, V0242Main as Main, V0242Muse as Muse};

fn launch_and_gen() {
    let mut spec = StrataLaunchSpec {
        executable: "engine".into(),
        model_path: "model.gguf".into(),
        mmproj_path: None,
        draft_model_path: None,
        ctx_size: Some(4096),
        vram_elastic_mib: Some(2048),
        extra_args: vec!["--kv".into(), "k8v4".into()],
    };
    assert_eq!(
        spec.build_args_for(Main).unwrap().join(" "),
        "--serve --native model.gguf --max-context 4096 --vram-elastic --vram-reserve-mib 2048 --kv k8v4"
    );
    assert!(spec.build_args_for(Muse).is_err());
    spec.vram_elastic_mib = None;
    spec.draft_model_path = Some("draft.gguf".into());
    spec.extra_args[1] = "q5_0".into();
    assert_eq!(
        spec.build_args_for(Muse).unwrap().join(" "),
        "--serve --model model.gguf --draft draft.gguf --ctx 4096 --kv q5_0"
    );
    assert!(spec.build_args_for(Main).is_err());
    let sampling = StrataSampling {
        temperature: Some(0.7),
        top_p: Some(0.9),
        top_k: Some(40),
        seed: Some(4),
    };
    let ids = &[10, 20, 30];
    let cmd = format_gen_command_for(Muse, 2, &sampling, ids).unwrap();
    assert_eq!(
        cmd,
        format_gen_command_for(Main, 2, &sampling, ids).unwrap()
    );
    assert!(format_gen_command_for(Main, 0, &sampling, ids).is_err());
    println!("{cmd}");
}

fn rejected_suffix(line: &str) {
    let Err(StrataError::Protocol(message)) = parse_done_line_for(Main, line) else {
        panic!("the v0.2.42 contract must reject the new telemetry suffix");
    };
    assert_eq!(message, "unexpected main DONE field");
}

fn main() {
    let args: Vec<_> = std::env::args().skip(1).collect();
    if args.is_empty() {
        return launch_and_gen();
    }
    let [version, muse_ready, muse_done, main_ready, main_done] = args.as_slice() else {
        panic!("expected the version and two READY/DONE pairs");
    };
    let main = parse_ready_line_for(Main, main_ready).unwrap();
    assert!(main.can_stop && main.can_hold && main.can_hold_batch);
    assert_eq!(main.max_context, 4096);
    let muse = parse_ready_line_for(Muse, muse_ready).unwrap();
    assert!(muse.can_stop && !muse.can_hold && !muse.can_hold_batch);
    assert_eq!(muse.max_context, 4096);
    assert!(parse_ready_line_for(Legacy, muse_ready).is_err());
    assert!(parse_ready_line_for(Main, "READY 0 stop").is_err());
    assert!(parse_ready_line_for(Muse, main_ready).is_err());
    let turn = parse_done_line_for(Muse, muse_done).unwrap();
    assert_eq!((turn.generated, turn.prompt_tokens), (1, 3));
    assert!(parse_done_line_for(Muse, &format!("{muse_done} extra")).is_err());
    match version.as_str() {
        "v0.2.42" => {
            let turn = parse_done_line_for(Main, main_done).unwrap();
            assert_eq!((turn.hits, turn.lookups), (Some(1), Some(2)));
            println!("Main and Muse accepted");
        }
        "v0.2.46" => {
            // Isolate the first incompatible key and the optional final counter.
            let (base, _) = main_done.split_once(" drafter=").unwrap();
            parse_done_line_for(Main, base).unwrap();
            rejected_suffix(&format!("{base} drafter=none"));
            rejected_suffix(main_done.split_once(" cpu_experts=").unwrap().0);
            rejected_suffix(main_done);
            println!("Muse accepted. Main rejected as expected (unexpected main DONE field)");
        }
        _ => panic!("unrecognized fixture"),
    }
}
