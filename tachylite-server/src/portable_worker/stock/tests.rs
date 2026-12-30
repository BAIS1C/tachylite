use super::super::gguf;
use super::*;
use StrataDialect::{V0242Main as Main, V0242Muse as Muse};
use sha2::{Digest, Sha256};
use std::path::Path;
use tokenizers::models::bpe::{BPE, Vocab};

fn message(role: &str, text: &str) -> NormalizedMessage {
    NormalizedMessage {
        role: role.into(),
        content: text.into(),
        reasoning_content: None,
        tool_calls_json: None,
        name: None,
    }
}

fn history() -> Vec<NormalizedMessage> {
    vec![
        message("system", "Be brief."),
        message("user", "2+2?"),
        message("assistant", " 4 "),
        message("user", "And 3+3?"),
    ]
}

#[test]
fn stock_render_matches_embedded_templates() {
    for (dialect, expected) in [
        (
            Main,
            "ea9f965e8657fbcacc3453e301db0cd8dfcdfc1a1f3a795a7154fd94ebc962d6",
        ),
        (
            Muse,
            "0b02c914d8899e42d08d1f1fdb0bb77f125ced85bee8702aba06f3860d141153",
        ),
    ] {
        assert!(supports_messages(dialect, &history()));
        assert_eq!(
            format!("{:x}", Sha256::digest(render(dialect, &history()))),
            expected
        );
    }
}

#[test]
fn stock_rejects_control_injection_and_unrepresentable_history() {
    for dialect in [Main, Muse] {
        for control in [
            "<|message|>",
            "<|eom|>",
            "<|im_start|>",
            "<|reserved_special_token_42|>",
        ] {
            assert!(!supports_messages(dialect, &[message("user", control)]));
        }
        assert!(!supports_messages(
            dialect,
            &[message("user", "test"), message("system", "late")]
        ));
    }
    for control in [
        "<think>",
        "</think>",
        "<tool_call>",
        "</tool_response>",
        "<tts_text_bos_single>",
    ] {
        assert!(!supports_messages(Main, &[message("assistant", control)]));
    }
    for control in [
        "<image>",
        "<video>",
        "ReAsOnInG strength: 64",
        "REASONING EFFORT: high",
    ] {
        assert!(!supports_messages(Muse, &[message("system", control)]));
    }
}

fn header_tokenizer() -> Tokenizer {
    let vocab: Vocab = [
        " to=self",
        " to=user",
        "assistant",
        " to=tool",
        " to=commentary",
        "answer",
    ]
    .iter()
    .enumerate()
    .map(|(i, t)| (t.to_string(), i as u32))
    .collect();
    Tokenizer::new(
        BPE::builder()
            .vocab_and_merges(vocab, vec![])
            .build()
            .unwrap(),
    )
}

#[test]
fn muse_only_releases_user_body_after_a_complete_header() {
    let tok = header_tokenizer();
    for prefix in [vec![], vec![200022, 2]] {
        let mut state = MuseReply::default();
        for t in [0, 200023, 5, 1, 5, 200007, 4, 200023, 5, 200007]
            .into_iter()
            .chain(prefix)
            .chain([1, 200023])
        {
            assert!(matches!(state.step(t, &tok), Piece::Hidden));
        }
        assert!(matches!(state.step(5, &tok), Piece::Text));
        for stop in [200008, 200001] {
            assert!(matches!(state.step(stop, &tok), Piece::Stop));
        }
    }
    for sequence in [
        vec![3, 200023],
        vec![200023],
        vec![0, 200023, 200008],
        vec![200007],
        vec![200022, 200022],
        vec![5; 33],
    ] {
        let mut state = MuseReply::default();
        let (last, before) = sequence.split_last().unwrap();
        for &t in before {
            assert!(matches!(state.step(t, &tok), Piece::Hidden));
        }
        assert!(matches!(state.step(*last, &tok), Piece::Invalid));
    }
}

#[test]
fn qwen_stops_and_rejects_non_text_controls() {
    let tok = header_tokenizer();
    let mut state = MuseReply::default();
    for t in [248044, 248046] {
        assert!(matches!(
            classify(Main, &mut state, &tok, &[], t),
            Piece::Stop
        ));
    }
    for t in [248045, 248068, 248069, 248077] {
        assert!(matches!(
            classify(Main, &mut state, &tok, &[], t),
            Piece::Invalid
        ));
    }
}

#[test]
#[ignore = "requires the two external pinned GGUFs, no GPU"]
fn stock_gguf_token_ids_match_donor() {
    let question = [message(
        "user",
        "What is 17 times 23? Reply with just the number.",
    )];
    for (env_name, dialect, other, plain, question_hash, history_hash) in [
        (
            "TACHYLITE_QWEN4_GGUF",
            Main,
            Muse,
            vec![
                68, 52033, 5206, 220, 16, 17, 18, 19, 20, 353, 3172, 87209, 220, 109266, 198, 256,
            ],
            "b506915cce18679689d89ea1ae4563cdc6359f7142a92986fa0ac16dbac05d15",
            "7fadd4f2d7249d1b96129d809b4181195c605e009a54a7fcb804a3a22466697f",
        ),
        (
            "TACHYLITE_MUSE_GGUF",
            Muse,
            Main,
            vec![
                81, 7908, 11211, 220, 7235, 2127, 27088, 51358, 222, 52131, 4219, 198, 256,
            ],
            "f3202650530b9a6b5dff009c970afdfcd21e18091f4d69783c1752b03f7f6779",
            "379e33511744f88614e116d2e6abdfbf517fd04e22d288064c9a83345ed64ca7",
        ),
    ] {
        let path = std::env::var_os(env_name).expect(env_name);
        let path = Path::new(&path);
        assert!(gguf::load(path, other).is_err());
        let tok = gguf::load(path, dialect).unwrap();
        assert_eq!(
            tok.encode("e\u{301}_j 12345 I'll 😀 你好\n  ", false)
                .unwrap()
                .get_ids(),
            plain
        );
        if dialect == Main {
            assert_eq!(
                tok.encode(" selanjutnya", false).unwrap().get_ids(),
                &[177548]
            );
        }
        for (messages, expected) in [
            (&question[..], question_hash),
            (&history()[..], history_hash),
        ] {
            let prompt = render(dialect, messages);
            let ids = tok.encode(prompt.as_str(), false).unwrap();
            assert_eq!(tok.decode(ids.get_ids(), false).unwrap(), prompt);
            let bytes: Vec<_> = ids.get_ids().iter().flat_map(|x| x.to_le_bytes()).collect();
            assert_eq!(format!("{:x}", Sha256::digest(bytes)), expected);
        }
    }
}
