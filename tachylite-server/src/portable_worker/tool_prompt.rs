//! Tool turns for the two bound Strata v0.2.42 profiles. The server validates
//! names, schemas, reserved markers and call/result order before dispatch.
//! Call IDs only correlate requests and results. Neither template prints them.

use super::{NormalizedMessage, StrataDialect};
use crate::muse_glimmer::{MuseMessage, call_arguments, render_with_examples, spaced_json};
use serde_json::Value;
use std::fmt::Write;

pub(super) fn render(
    dialect: StrataDialect,
    messages: &[NormalizedMessage],
    tools: &[Value],
) -> Result<String, &'static str> {
    match dialect {
        StrataDialect::Legacy => Err("the legacy portable template cannot represent tools"),
        StrataDialect::V0242Main => qwen(messages, tools),
        StrataDialect::V0242Muse => {
            let turns: Vec<_> = messages
                .iter()
                .map(|msg| MuseMessage {
                    role: &msg.role,
                    content: &msg.content,
                    reasoning: None,
                    tool_calls_json: msg.tool_calls_json.as_deref(),
                    tool_name: msg.name.as_deref(),
                })
                .collect();
            // Match serve/muse_dialect.py flat_tools(). Strata supplies no
            // current_date and resolves effort "off" to "low" (strength 8).
            let flat = tools.iter().all(|tool| {
                tool.get("function").unwrap_or(tool)["name"]
                    .as_str()
                    .is_some_and(|name| !name.contains('.'))
            });
            render_with_examples(&turns, tools, 8, None, flat)
        }
    }
}

const QWEN_HEAD: &str = r#"

# Tools

You may call one or more functions to assist with the user query.

You are provided with function signatures within <tools></tools> XML tags:
<tools>
"#;

const QWEN_TAIL: &str = r#"</tools>

If you choose to call a function, use exactly this format:
<tool_call>
<function={function-name}>
<parameter={parameter-name}>
{parameter-value}
</parameter>
</function>
</tool_call>"#;

fn qwen(messages: &[NormalizedMessage], tools: &[Value]) -> Result<String, &'static str> {
    let mut out = String::from("<|im_start|>system\nReasoning effort is set to off.");
    if !tools.is_empty() {
        out.push_str(QWEN_HEAD);
        for tool in tools {
            // The donor unwraps the OpenAI object, then constructs a wrapper
            // in this order. Function members retain their insertion order.
            let function = spaced_json(tool.get("function").unwrap_or(tool));
            writeln!(out, "{{\"type\": \"function\", \"function\": {function}}}").unwrap();
        }
        out.push_str(QWEN_TAIL);
    }
    out.push_str("<|im_end|>\n");
    for msg in messages {
        writeln!(out, "<|im_start|>{}", msg.role).unwrap();
        match msg.role.as_str() {
            "user" | "system" => out.push_str(&msg.content),
            "tool" => writeln!(out, "{}", msg.content).unwrap(),
            "assistant" => {
                out.push_str("<think></think>");
                out.push_str(msg.content.trim());
                if let Some(calls) = &msg.tool_calls_json {
                    let calls: Vec<Value> = serde_json::from_str(calls)
                        .map_err(|_| "tool calls are not a JSON list")?;
                    for call in &calls {
                        let (name, args) = call_arguments(call)?;
                        let params = args
                            .as_object()
                            .ok_or("tool call arguments are not an object")?;
                        writeln!(out, "<tool_call>\n<function={name}>").unwrap();
                        for (key, value) in params {
                            writeln!(out, "<parameter={key}>").unwrap();
                            match value {
                                Value::String(text) => out.push_str(text),
                                other => out.push_str(&spaced_json(other)),
                            }
                            out.push_str("\n</parameter>\n");
                        }
                        out.push_str("</function>\n</tool_call>");
                    }
                }
            }
            _ => return Err("unsupported Qwen4 message role"),
        }
        out.push_str("<|im_end|>\n");
    }
    out.push_str("<|im_start|>assistant\n<think></think>");
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::super::gguf;
    use super::*;
    use StrataDialect::{V0242Main as Main, V0242Muse as Muse};
    use serde_json::json;
    use sha2::{Digest, Sha256};
    use std::path::Path;

    fn msg(role: &str, content: &str) -> NormalizedMessage {
        NormalizedMessage {
            role: role.into(),
            content: content.into(),
            reasoning_content: None,
            tool_calls_json: None,
            name: None,
        }
    }

    // The same three requests go through frontend.openai_to_messages(),
    // ChatTemplate.render() and Tokenizer.from_gguf() at 64056e7d.
    fn requests() -> [(Vec<NormalizedMessage>, Vec<Value>); 3] {
        let city = json!({"type": "function", "function": {
            "name": "city_code", "description": "Find a city code.",
            "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]},
        }});
        let clock = json!({"type": "function", "function": {"name": "clock", "parameters": {}}});
        let a = json!({"id": "call_a", "type": "function", "function": {"name": "city_code", "arguments": r#"{"city":"Zürich"}"#}});
        let b = json!({"id": "call_b", "type": "function", "function": {"name": "clock", "arguments": {}}});
        let turn = |text: &str, calls: Value| NormalizedMessage {
            tool_calls_json: Some(calls.to_string()),
            ..msg("assistant", text)
        };
        let result = |name: &str, text: &str| NormalizedMessage {
            name: Some(name.into()),
            ..msg("tool", text)
        };
        let question = msg("user", "Code for Zürich?");
        [
            (vec![question.clone()], vec![city.clone()]),
            (
                vec![question, turn("", json!([a])), result("city_code", "ZRH")],
                vec![city.clone()],
            ),
            (
                vec![
                    msg("system", "Be brief."),
                    msg("user", "Hello."),
                    msg("assistant", " Hi. "),
                    msg("user", "Code for Zürich and time?"),
                    turn("Checking.", json!([a, b])),
                    result("city_code", "ZRH"),
                    result("clock", "08:30"),
                ],
                vec![city, clock],
            ),
        ]
    }

    #[test]
    fn tool_prompts_match_donor() {
        for (dialect, hashes) in [
            (
                Main,
                [
                    "0c89d6eb3b476e7998aafbe2a871eb72565dcc0bf5bee00ba1e162f99859e3e1",
                    "775801ffffe05569226dbf90a441afd35d9783225b6a22a72943bfbf762f747c",
                    "dfe0d95a8897421b9452bccc4a774a6a770c17708572e2907c604428e2ccbbda",
                ],
            ),
            (
                Muse,
                [
                    "1b17487cfc17142145db3db8dc89c5348a8d2fea52f47c3fac9fe38929ba1e4c",
                    "d9c28bbba951d0a242648e829357a0980ebeecf9e4cbf52c06181ac1e11f0b54",
                    "0576d13e0d5ed20cc272e3e1121f71e76091e7d7d55673efcca2f52615f31c44",
                ],
            ),
        ] {
            for ((messages, tools), hash) in requests().into_iter().zip(hashes) {
                let prompt = render(dialect, &messages, &tools).unwrap();
                assert_eq!(format!("{:x}", Sha256::digest(&prompt)), hash, "{prompt}");
            }
        }
    }

    #[test]
    fn tool_arguments_preserve_strings_and_json_values() {
        let mut turn = msg("assistant", "");
        turn.tool_calls_json = Some(
            json!([{"function": {
                "name": "find", "arguments": {"zip": " 01234 ", "options": [true, 2, null]}
            }}])
            .to_string(),
        );
        let messages = [turn];
        let main = render(Main, &messages, &[]).unwrap();
        assert!(main.contains("<parameter=zip>\n 01234 \n</parameter>"));
        assert!(main.contains("<parameter=options>\n[true, 2, null]\n</parameter>"));
        let muse = render(Muse, &messages, &[]).unwrap();
        assert!(muse.contains("<atem:parameter name=\"zip\"> 01234 </atem:parameter>"));
        assert!(muse.contains("<atem:parameter name=\"options\">[true, 2, null]</atem:parameter>"));
        assert!(render(StrataDialect::Legacy, &messages, &[]).is_err());
    }

    #[test]
    #[ignore = "requires the two external pinned GGUFs, no GPU"]
    fn tool_gguf_token_ids_match_donor() {
        for (variable, dialect, hashes) in [
            (
                "TACHYLITE_QWEN4_GGUF",
                Main,
                [
                    "d7f2270d673a8b83fc23a8fbcf2b9200939a48481c1e7a075a41f2a4d531ba6a",
                    "96197f9f79de73e4d83e2bd7e8bbc412ddfbcabc64c232e2dad1a860be55cef3",
                    "637978623b30fd0493672f6efb337557c1457d82e8a31c9be0642f54ee87022f",
                ],
            ),
            (
                "TACHYLITE_MUSE_GGUF",
                Muse,
                [
                    "b79a68467a89a9e8b38cb79cf3e4f96bbad040a9bb0af5309da419fe74872a7d",
                    "82264b41fd05dee5340fc67db2a0fe3a1d184d59087d685ffc8cd62c4c84ce7c",
                    "e97578cfeb97d92cf76c910cedafb3ca4090c44673442c4c480672e4bce53dc0",
                ],
            ),
        ] {
            let path = std::env::var_os(variable).expect(variable);
            let tok = gguf::load(Path::new(&path), dialect).unwrap();
            for ((messages, tools), hash) in requests().into_iter().zip(hashes) {
                let text = render(dialect, &messages, &tools).unwrap();
                let encoded = tok.encode(text.as_str(), false).unwrap();
                assert_eq!(tok.decode(encoded.get_ids(), false).unwrap(), text);
                let mut digest = Sha256::new();
                for id in encoded.get_ids() {
                    digest.update(id.to_le_bytes());
                }
                assert_eq!(format!("{:x}", digest.finalize()), hash);
            }
        }
    }
}
