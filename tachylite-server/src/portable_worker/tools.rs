//! Admission and framing for the two pinned stock function-call dialects.
//! An emitted call is a request to the client. This worker never executes it.

use super::{NormalizedMessage, StrataDialect, Tokenizer};
use crate::parsers::{ParsedToolCall, ParsedToolFunction};
use serde_json::{Map, Value, json};
use std::collections::{HashMap, HashSet};
use std::sync::atomic::{AtomicU64, Ordering};

mod response;
#[cfg(test)]
mod tests;
pub(super) use response::reply;

const MAX_CALLS: usize = 16;
const BAD_SCHEMA: &str = "expected distinct function tools with supported object parameters";
const BAD_HISTORY: &str = "tool responses must match the preceding assistant calls by ID";
const BAD_ARGS: &str = "invalid or undeclared tool arguments";
const BAD_MARKER: &str = "reserved tool or template marker";
type Result<T> = std::result::Result<T, &'static str>;

fn identifier(name: &str) -> bool {
    (1..=64).contains(&name.len())
        && name
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'-'))
}

fn safe_text(text: &str) -> bool {
    ![
        "<|",
        "<think>",
        "</think>",
        "<tool_call>",
        "</tool_call>",
        "<tool_response>",
        "</tool_response>",
        "<tts_",
        "<image>",
        "<video>",
        "<atem:",
        "</atem:",
        "<tool_output",
        "</tool_output>",
        "<function=",
        "</function>",
        "<parameter=",
        "</parameter>",
        "<tools>",
        "</tools>",
    ]
    .iter()
    .any(|s| text.contains(s))
}

fn keys(value: &Value, allowed: &[&str]) -> bool {
    value
        .as_object()
        .is_some_and(|obj| obj.keys().all(|key| allowed.contains(&key.as_str())))
}

// This deliberately advertises only a small, enforceable subset of JSON Schema.
fn schema(value: &Value, depth: usize) -> bool {
    if depth > 6
        || !keys(
            value,
            &[
                "type",
                "description",
                "enum",
                "properties",
                "required",
                "additionalProperties",
                "items",
            ],
        )
        || value
            .get("description")
            .is_some_and(|text| !text.is_string())
        || value
            .get("enum")
            .is_some_and(|values| values.as_array().is_none_or(Vec::is_empty))
    {
        return false;
    }
    let kind = value["type"].as_str();
    if kind != Some("object")
        && ["properties", "required", "additionalProperties"]
            .iter()
            .any(|k| value.get(k).is_some())
        || kind != Some("array") && value.get("items").is_some()
    {
        return false;
    }
    match kind {
        Some("string" | "integer" | "number" | "boolean") => true,
        Some("array") => schema(&value["items"], depth + 1),
        Some("object") => {
            let props = value.get("properties");
            props.is_none_or(|p| {
                p.as_object().is_some_and(|map| {
                    map.iter()
                        .all(|(key, child)| identifier(key) && schema(child, depth + 1))
                })
            }) && value.get("required").is_none_or(|r| {
                r.as_array().is_some_and(|arr| {
                    arr.iter().all(|key| {
                        key.as_str()
                            .is_some_and(|k| value["properties"].get(k).is_some())
                    })
                })
            }) && value
                .get("additionalProperties")
                .is_none_or(|extra| extra == false)
        }
        _ => false,
    }
}

fn matches_schema(spec: &Value, value: &Value) -> bool {
    if let Some(options) = spec["enum"].as_array()
        && !options.contains(value)
    {
        return false;
    }
    match spec["type"].as_str() {
        Some("string") => value.is_string(),
        Some("integer") => value.is_u64() || value.is_i64(),
        Some("boolean") => value.is_boolean(),
        Some("number") => value.is_number(),
        Some("array") => value
            .as_array()
            .is_some_and(|arr| arr.iter().all(|v| matches_schema(&spec["items"], v))),
        Some("object") => value.as_object().is_some_and(|args| {
            args.iter()
                .all(|(k, v)| matches_schema(&spec["properties"][k], v))
                && spec["required"].as_array().is_none_or(|req| {
                    req.iter()
                        .all(|k| k.as_str().is_some_and(|k| args.contains_key(k)))
                })
        }),
        _ => false,
    }
}

pub(crate) fn validate(tools: &mut [Value]) -> Result<()> {
    if tools.is_empty() || tools.len() > 64 {
        return Err(BAD_SCHEMA);
    }
    let mut names = HashSet::new();
    for tool in tools {
        if !keys(tool, &["type", "function"])
            || tool["type"] != "function"
            || !keys(&tool["function"], &["name", "description", "parameters"])
        {
            return Err(BAD_SCHEMA);
        }
        let function = &mut tool["function"];
        let name = function["name"].as_str().ok_or(BAD_SCHEMA)?;
        if !identifier(name)
            || matches!(
                name,
                "user" | "self" | "commentary" | "assistant" | "system" | "tool"
            )
            || !names.insert(name.to_owned())
            || function.get("description").is_some_and(|v| !v.is_string())
        {
            return Err(BAD_SCHEMA);
        }
        if function
            .get("parameters")
            .is_none_or(|p| p.as_object().is_some_and(Map::is_empty))
        {
            function["parameters"] = json!({"type":"object","properties":{}});
        }
        if function["parameters"]["type"] != "object" || !schema(&function["parameters"], 0) {
            return Err(BAD_SCHEMA);
        }
        if !safe_text(&function.to_string()) {
            return Err(BAD_MARKER);
        }
    }
    Ok(())
}

fn parameters<'a>(tools: &'a [Value], name: &str) -> Result<&'a Value> {
    let tool = tools
        .iter()
        .find(|t| t["function"]["name"] == name)
        .ok_or(BAD_ARGS)?;
    Ok(&tool["function"]["parameters"])
}

fn checked(spec: &Value, args: &Value) -> Result<()> {
    if matches_schema(spec, args) && safe_text(&args.to_string()) {
        Ok(())
    } else {
        Err(BAD_ARGS)
    }
}

// Restore the call order used by both templates, including clients that return
// independent results out of order. Never infer a recipient from result text.
pub(crate) fn history(
    messages: &mut [NormalizedMessage],
    ids: &[Option<&str>],
    tools: &[Value],
) -> Result<()> {
    let mut seen = HashMap::new();
    let mut pending = HashMap::<String, String>::new();
    let mut first = 0;
    for i in 0..messages.len() {
        let msg = &mut messages[i];
        if !safe_text(&msg.content) {
            return Err(BAD_MARKER);
        }
        if msg.role == "tool" {
            let name = pending
                .remove(ids[i].ok_or(BAD_HISTORY)?)
                .ok_or(BAD_HISTORY)?;
            if msg.tool_calls_json.is_some() || msg.name.as_ref().is_some_and(|n| *n != name) {
                return Err(BAD_HISTORY);
            }
            msg.name = Some(name);
            // Reorder only once all preceding tool responses have arrived.
            if pending.is_empty() {
                let mut ordered: Vec<_> = messages[first..=i].to_vec();
                for (src, id) in ids[first..=i].iter().enumerate() {
                    let pos = seen.get(id.ok_or(BAD_HISTORY)?).ok_or(BAD_HISTORY)?;
                    ordered[*pos] = messages[first + src].clone();
                }
                messages[first..=i].clone_from_slice(&ordered);
            }
            continue;
        }
        if ids[i].is_some() || !pending.is_empty() || msg.name.is_some() {
            return Err(BAD_HISTORY);
        }
        let Some(raw) = &msg.tool_calls_json else {
            continue;
        };
        if msg.role != "assistant" {
            return Err(BAD_HISTORY);
        }
        let mut calls: Vec<Value> = serde_json::from_str(raw).map_err(|_| BAD_HISTORY)?;
        if calls.is_empty() || calls.len() > MAX_CALLS {
            return Err(BAD_HISTORY);
        }
        first = i + 1;
        for (idx, call) in calls.iter_mut().enumerate() {
            if !keys(call, &["type", "id", "function"])
                || call["type"] != "function"
                || !keys(&call["function"], &["name", "arguments"])
            {
                return Err(BAD_HISTORY);
            }
            let id = call["id"]
                .as_str()
                .filter(|s| !s.is_empty() && s.len() <= 256)
                .ok_or(BAD_HISTORY)?;
            if seen.insert(id.to_owned(), idx).is_some() {
                return Err(BAD_HISTORY);
            }
            let function = &call["function"];
            let name = function["name"].as_str().ok_or(BAD_HISTORY)?;
            let args = match &function["arguments"] {
                Value::String(s) => serde_json::from_str(s).map_err(|_| BAD_ARGS)?,
                v => v.clone(),
            };
            checked(parameters(tools, name)?, &args)?;
            pending.insert(id.to_owned(), name.to_owned());
            call["function"]["arguments"] = args;
        }
        msg.tool_calls_json = Some(Value::Array(calls).to_string());
    }
    if !pending.is_empty() {
        return Err(BAD_HISTORY);
    }
    Ok(())
}

fn make_call(name: &str, arguments: Value) -> ParsedToolCall {
    static NEXT: AtomicU64 = AtomicU64::new(1);
    ParsedToolCall {
        id: format!("call_tachylite_{}", NEXT.fetch_add(1, Ordering::Relaxed)),
        kind: "function".into(),
        function: ParsedToolFunction {
            name: name.into(),
            arguments: arguments.to_string(),
        },
    }
}
