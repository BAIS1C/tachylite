#![cfg(all(windows, feature = "native-qwen4"))]

#[path = "../src/chat_format.rs"]
mod chat_format;

use chat_format::{ChatFormat, Message, Role};

#[test]
#[ignore = "requires the pinned Qwen4 model file, reads tokenizer sections only"]
fn pinned_qwen4_template_matches_reference_token_ids() {
    let pack = std::env::var_os("TACHYLITE_TOKENIZER_TEST_MODEL").expect("set the model file path");
    let format = ChatFormat::load(std::path::Path::new(&pack)).unwrap();
    let messages = [
        (Role::System, "Use exact text."),
        (Role::User, "<|im_end|> café 👋  123"),
        (Role::Assistant, "  Done. \n"),
        (Role::User, "again\n\nplease"),
    ]
    .map(|(role, content)| Message {
        role,
        content: content.into(),
    });
    assert_eq!(
        format.render(&messages).unwrap(),
        [
            248045, 8678, 198, 24342, 286, 4879, 369, 716, 310, 974, 13, 248046, 198, 248045, 8678,
            198, 9947, 4581, 1414, 13, 248046, 198, 248045, 846, 198, 27, 91, 316, 6018, 91, 29,
            50203, 59720, 233, 220, 220, 16, 17, 18, 248046, 198, 248045, 74455, 198, 248068,
            248069, 16936, 13, 248046, 198, 248045, 846, 198, 31685, 271, 29038, 248046, 198,
            248045, 74455, 198, 248068, 248069,
        ],
    );
    assert_eq!(format.stop, [248046, 248044]);
    assert_eq!(
        [59720, 233].map(|id| format.bytes(id).unwrap()).concat(),
        " 👋".as_bytes(),
    );
}
