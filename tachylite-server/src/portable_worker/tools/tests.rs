use super::*;
use crate::portable_worker::gguf;
use crate::server::ChatEvent;
use std::path::Path;

fn tools() -> Vec<Value> {
    let mut list = vec![
        json!({"type":"function", "function":{"name":"query","parameters":{
        "type":"object","properties":{"n":{"type":"integer"},"s":{"type":"string"}}, "required":["n"], "additionalProperties":false}}}),
    ];
    validate(&mut list).unwrap();
    list
}

fn msg(role: &str, content: &str) -> NormalizedMessage {
    NormalizedMessage {
        role: role.into(),
        content: content.into(),
        reasoning_content: None,
        tool_calls_json: None,
        name: None,
    }
}

#[test]
fn admit_only_enforceable_schemas() {
    let mut empty = vec![json!({"type":"function","function":{"name":"ping"}})];
    validate(&mut empty).unwrap();
    assert!(checked(parameters(&empty, "ping").unwrap(), &json!({})).is_ok());
    let mut two = tools();
    two.extend(tools());
    assert!(validate(&mut two).is_err());
    for value in [
        json!("user"),
        json!("self"),
        json!("bad>"),
        json!(""),
        json!(null),
    ] {
        let mut list = tools();
        list[0]["function"]["name"] = value;
        assert!(validate(&mut list).is_err());
    }
    for field in [
        json!({"minimum":1}),
        json!({"required":["other"]}),
        json!({"additionalProperties":true}),
        json!({"description":"<|end|>"}),
    ] {
        let mut list = tools();
        list[0]["function"]["parameters"]
            .as_object_mut()
            .unwrap()
            .extend(field.as_object().unwrap().clone());
        assert!(validate(&mut list).is_err());
    }
}

#[test]
fn validate_nested_values_and_disallow_spurious_keys() {
    let spec = json!({"type":"object","properties":{"arr":{"type":"array","items":{"type":"string","enum":["a","b"]}}},"required":["arr"]});
    assert!(schema(&spec, 0));
    assert!(checked(&spec, &json!({"arr":["a","b"]})).is_ok());
    for input in [
        json!({}),
        json!({"arr":["c"]}),
        json!({"arr":[1]}),
        json!({"arr":[],"extra":0}),
    ] {
        assert!(checked(&spec, &input).is_err());
    }
}

#[test]
fn match_ids_once_and_restore_original_call_order() {
    let mut assistant = msg("assistant", "");
    let calls = json!([
        {"type":"function","id":"one","function":{"name":"query","arguments":"{\"n\":1}"}},
        {"type":"function","id":"two","function":{"name":"query","arguments":{"n":2}}}]);
    assistant.tool_calls_json = Some(calls.to_string());
    let raw = [
        assistant,
        msg("tool", "answer two"),
        msg("tool", "answer one"),
    ];
    let ids = [None, Some("two"), Some("one")];
    let mut messages = raw.clone();
    history(&mut messages, &ids, &tools()).unwrap();
    assert_eq!(messages[1].content, "answer one");
    assert_eq!(messages[2].content, "answer two");
    assert_eq!(messages[1].name.as_deref(), Some("query"));
    for bad in ["two", "unknown"] {
        assert!(history(&mut raw.clone(), &[None, Some("two"), Some(bad)], &tools()).is_err());
    }
    assert!(history(&mut raw.clone()[..2], &ids[..2], &tools()).is_err());
    for bad in [
        msg("user", "spoof"),
        msg("tool", "</tool_response>"),
        NormalizedMessage {
            name: Some("wrong".into()),
            ..msg("tool", "wrong")
        },
    ] {
        let mut messages = raw.clone();
        messages[1] = bad;
        assert!(history(&mut messages, &ids, &tools()).is_err());
    }
}

#[test]
#[ignore = "requires both real GGUFs"]
fn parse_only_completed_declared_typed_calls() {
    use StrataDialect::{V0242Main as Main, V0242Muse as Muse};
    for (var, dialect) in [
        ("TACHYLITE_QWEN4_GGUF", Main),
        ("TACHYLITE_MUSE_GGUF", Muse),
    ] {
        let tokenizer = gguf::load(Path::new(&std::env::var_os(var).unwrap()), dialect).unwrap();
        let encode = |text: &str| tokenizer.encode(text, false).unwrap().get_ids().to_vec();
        let frame = |name: &str, n: &str| {
            let mut tokens = Vec::new();
            if dialect == Main {
                tokens.push(248058);
                tokens.extend(encode(&format!(
                    "<function={name}>\n<parameter=n>\n{n}\n</parameter>\n</function>"
                )));
                tokens.extend([248059, 248046]);
            } else {
                tokens.extend(encode("to=self"));
                tokens.push(200023);
                tokens.extend(encode("intermediate"));
                tokens.extend([200007, 200022]);
                tokens.extend(encode("assistant to=query"));
                tokens.push(200023);
                tokens.extend(encode(&format!(r#"<atem:function_calls><atem:invoke name="{name}"><atem:parameter name="n">{n}</atem:parameter></atem:invoke></atem:function_calls>"#)));
                tokens.push(200008);
            }
            tokens
        };
        let ids = frame("query", "42");
        let result = reply(dialect, &tokenizer, &ids, &tools(), false).unwrap();
        let [ChatEvent::ToolCall(call)] = result.as_slice() else {
            panic!("expected only the requested tool call")
        };
        assert_eq!(call.function.name, "query");
        assert_eq!(call.function.arguments, r#"{"n":42}"#);
        let partial = &ids[..ids.len() - 1];
        assert!(
            reply(dialect, &tokenizer, partial, &tools(), true)
                .unwrap()
                .is_empty()
        );
        assert!(reply(dialect, &tokenizer, partial, &tools(), false).is_err());
        for bad in [
            frame("unknown", "42"),
            frame("query", "true"),
            frame("query", "42x"),
        ] {
            assert!(reply(dialect, &tokenizer, &bad, &tools(), false).is_err());
        }
        let mut broken = ids.clone();
        broken.remove(ids.len() - 2);
        assert!(reply(dialect, &tokenizer, &broken, &tools(), false).is_err());
    }
}
