//! Muse Glimmer 1.5 chat format: the model's published template, and a reply made of messages to
//! recipients (`self` is reasoning, `user` and `commentary` are visible text, any other name is a
//! tool call). Framing tokens reach the parser behind [`MARK`], so a reply that merely quotes
//! `<|eom|>` as text keeps it.

use crate::parsers::{ParsedToolCall, ParsedToolFunction, StreamDelta};
use serde_json::Value;
use std::fmt::Write;

pub const ARCHITECTURE: &str = "museglimmer";
/// Precedes the text of a special token in the pieces handed to [`MuseParser`].
pub const MARK: char = tachylite_blackwell::v2::SPECIAL_TOKEN_MARK;
const HEADER_LIMIT: usize = 512;

pub struct MuseMessage<'a> {
    pub role: &'a str,
    pub content: &'a str,
    pub reasoning: Option<&'a str>,
    pub tool_calls_json: Option<&'a str>,
    pub tool_name: Option<&'a str>,
}

fn esc(text: &str) -> String {
    text.replace("<|", "< |").replace("<image>", "< image>").replace("<video>", "< video>")
}

fn esc_header(text: &str) -> String {
    esc(text).replace(['\r', '\n'], " ")
}

fn esc_attr(text: &str) -> String {
    esc_header(text)
        .replace('&', "&amp;")
        .replace('"', "&quot;")
        .replace('\'', "&#39;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
}

fn unescape_attr(text: &str) -> String {
    text.replace("&quot;", "\"")
        .replace("&#39;", "'")
        .replace("&lt;", "<")
        .replace("&gt;", ">")
        .replace("&amp;", "&")
}

/// JSON spaced the way the template's `tojson` writes it (`", "` and `": "`).
pub(crate) fn spaced_json(value: &Value) -> String {
    match value {
        Value::Array(items) => {
            format!("[{}]", items.iter().map(spaced_json).collect::<Vec<_>>().join(", "))
        }
        Value::Object(map) => {
            let fields: Vec<_> = map
                .iter()
                .map(|(key, item)| format!("{}: {}", Value::from(key.as_str()), spaced_json(item)))
                .collect();
            format!("{{{}}}", fields.join(", "))
        }
        other => other.to_string(),
    }
}

fn function_of(tool: &Value) -> &Value {
    tool.get("function").unwrap_or(tool)
}

fn function_line(function: &Value) -> Result<String, &'static str> {
    let name = function.get("name").and_then(Value::as_str).ok_or("a tool has no name")?;
    let description = function.get("description").and_then(Value::as_str).unwrap_or("");
    let parameters = match function.get("parameters").and_then(Value::as_object) {
        Some(map) if !map.is_empty() => {
            let mut text = spaced_json(&Value::Object(map.clone()));
            if !map.contains_key("additionalProperties") {
                text.pop();
                text.push_str(", \"additionalProperties\": false}");
            }
            text
        }
        _ => "{\"type\": \"object\", \"properties\": {}, \"additionalProperties\": false}".into(),
    };
    Ok(format!(
        "\n{{\"name\": {}, \"description\": {}, \"parameters\": {}}}",
        esc(&Value::from(name).to_string()),
        esc(&Value::from(description).to_string()),
        esc(&parameters)
    ))
}

const TOOLS_HEAD: &str = r#"In this environment you have access to a set of tools you can use to answer the user's question.

You can invoke a function by writing a "<atem:function_calls>" block like the following:
<atem:function_calls>
<atem:invoke name="$FUNCTION_NAME">
<atem:parameter name="$PARAMETER_NAME">$PARAMETER_VALUE</atem:parameter>
...
</atem:invoke>
</atem:function_calls>

String and scalar parameters should be specified as is, while lists and objects should use JSON format. Note that spaces for string values are not stripped. The output is not expected to be valid XML and is parsed with regular expressions.
Here are the functions available in JSONSchema format:
// Tool metadata
{"name": "", "description": ""}
// Function schemas"#;

const TOOLS_TAIL: &str = r#"

Here are examples of how to call functions in the tool set. To make parallel tool calls, emit each call as its own message (one tool call per message) in consecutive messages, as shown below:
(If the tool namespace is not specified, invoke the function directly as `example_function_name_1` rather than `example_tool_name_1.example_function_name_1`)

to=example_tool_name_1.example_function_name_1

<atem:function_calls>
<atem:invoke name="example_tool_name_1.example_function_name_1">
<atem:parameter name="example_parameter_1">value_1</atem:parameter>
</atem:invoke>
</atem:function_calls>

to=example_tool_name_2.example_function_name_2

<atem:function_calls>
<atem:invoke name="example_tool_name_2.example_function_name_2">
<atem:parameter name="example_parameter_2">This is the value for the second parameter
that can span
"multiple" lines
</atem:parameter>
<atem:parameter name="example_parameter_3">value_3</atem:parameter>
</atem:invoke>
</atem:function_calls>

Tool Use Constraints:
You can only invoke one tool call in a single message. To invoke multiple tools in parallel, emit them across separate messages in the same assistant turn, one per message."#;

fn recipients(first_tool: Option<&str>) -> String {
    let mut text = String::from(
        "Use the appropriate recipient for each message:\n\n\
         - \"self\": private reasoning and tool planning.\n\
         - \"commentary\": user-visible intermediate updates while the assistant will continue working, including messages sent to the user before or between tool calls.\n",
    );
    let mut names = String::from("\"self\", \"commentary\"");
    if let Some(name) = first_tool {
        let _ = write!(names, ", \"{}\"", esc_header(&format!("[func_name] (e.g., {name})")));
        text.push_str("- \"tool\" or \"[tool name]\": the name of the tool to call.\n");
    }
    names.push_str(", \"user\"");
    let _ = write!(
        text,
        "- \"user\": messages that end the assistant turn, such as a completed response or clarification question that waits for the user's reply; do not use for pre-tool updates or partial responses.\n\n# Valid recipients: {names}."
    );
    text
}

pub(crate) fn call_arguments(call: &Value) -> Result<(&str, Value), &'static str> {
    let function = function_of(call);
    let name = function.get("name").and_then(Value::as_str).ok_or("a tool call has no name")?;
    let arguments = match function.get("arguments") {
        Some(Value::String(text)) if text.trim().is_empty() => Value::Object(Default::default()),
        Some(Value::String(text)) => {
            serde_json::from_str(text).map_err(|_| "tool call arguments are not JSON")?
        }
        Some(value) => value.clone(),
        None => Value::Object(Default::default()),
    };
    Ok((name, arguments))
}

fn render_call(call: &Value) -> Result<(String, String), &'static str> {
    let (name, arguments) = call_arguments(call)?;
    let arguments = arguments.as_object().ok_or("tool call arguments are not an object")?;
    let mut body = format!("<atem:function_calls>\n<atem:invoke name=\"{}\">\n", esc_attr(name));
    for (key, value) in arguments {
        let text = match value {
            Value::String(text) => esc(text),
            other => esc(&spaced_json(other)),
        };
        let _ = writeln!(body, "<atem:parameter name=\"{}\">{text}</atem:parameter>", esc_attr(key));
    }
    body.push_str("</atem:invoke>\n</atem:function_calls>");
    Ok((esc_header(name), body))
}

fn is_system(role: &str) -> bool {
    matches!(role, "system" | "developer")
}

/// The template has no switch that turns reasoning off, so "off" asks for its lowest strength.
pub const fn reasoning_strength(enable_thinking: bool) -> u32 {
    if enable_thinking { 512 } else { 8 }
}

/// The whole prompt, ending in `<|start|>assistant`.
pub fn render_prompt(
    messages: &[MuseMessage<'_>],
    tools: &[Value],
    strength: u32,
    current_date: &str,
) -> Result<String, &'static str> {
    render_with_examples(messages, tools, strength, Some(current_date), false)
}

pub(crate) fn render_with_examples(
    messages: &[MuseMessage<'_>],
    tools: &[Value],
    strength: u32,
    current_date: Option<&str>,
    flat_examples: bool,
) -> Result<String, &'static str> {
    let (instructions, rest) = match messages.first() {
        Some(first) if is_system(first.role) => (esc(first.content), &messages[1..]),
        _ => (String::new(), messages),
    };
    let instructions = instructions
        .replace("Reasoning effort", "Reasoning strength")
        .replace("Reasoning Effort", "Reasoning Strength")
        .replace("reasoning effort", "reasoning strength")
        .replace("REASONING EFFORT", "REASONING STRENGTH");

    let mut parts = vec![
        "You are an open source large language model trained by Meta Superintelligence Labs".into(),
        "Knowledge cutoff: 2026-02-28.".into(),
    ];
    if let Some(date) = current_date {
        parts.push(format!("Current date: {date}."));
    }
    let names_strength = instructions.to_lowercase().contains("reasoning strength:");
    if !instructions.is_empty() {
        parts.push(instructions);
    }
    if !tools.is_empty() {
        let mut text = String::from(TOOLS_HEAD);
        for tool in tools {
            text.push_str(&function_line(function_of(tool))?);
        }
        if flat_examples {
            // Strata v0.2.42 adapts only its two fixed examples for flat tools.
            // Never substitute inside a client's description, schema or history.
            let examples = TOOLS_TAIL
                .replace(
                    "(If the tool namespace is not specified, invoke the function directly as `example_function_name_1` rather than `example_tool_name_1.example_function_name_1`)",
                    "(These tools have no namespace. Use each function name exactly as declared.)",
                )
                .replace("example_tool_name_1.", "")
                .replace("example_tool_name_2.", "");
            text.push_str(&examples);
        } else {
            text.push_str(TOOLS_TAIL);
        }
        parts.push(text);
    }
    if !names_strength {
        parts.push(format!("Reasoning strength: {strength}."));
    }
    let first_tool = tools.first().and_then(|tool| function_of(tool).get("name")?.as_str());
    parts.push(recipients(first_tool));

    let mut out =
        format!("<|begin_of_text|><|start|>system<|message|>{}<|eot|>", parts.join("\n\n"));
    for (index, message) in rest.iter().enumerate() {
        let body = esc(message.content);
        match message.role {
            role if is_system(role) => {
                let _ = write!(out, "<|start|>{role}<|message|>{body}<|eot|>");
            }
            "user" => {
                let _ = write!(out, "<|start|>user<|message|>{body}<|eot|>");
            }
            "tool" => {
                let name = message
                    .tool_name
                    .filter(|name| !name.is_empty())
                    .ok_or("a tool result names no tool")?;
                let _ = write!(
                    out,
                    "<|start|>tool {}<|message|><tool_output name=\"{}\">\n{body}\n</tool_output><|eot|>",
                    esc_header(name),
                    esc_attr(name)
                );
            }
            "assistant" => {
                let reasoning = message.reasoning.filter(|text| !text.is_empty());
                if let Some(text) = reasoning {
                    let _ = write!(out, "<|start|>assistant to=self<|message|>{}<|eom|>", esc(text));
                }
                let calls: Vec<Value> = match message.tool_calls_json {
                    Some(text) => {
                        serde_json::from_str(text).map_err(|_| "tool calls are not a JSON list")?
                    }
                    None => Vec::new(),
                };
                if calls.is_empty() {
                    if !body.is_empty() || reasoning.is_none() {
                        let _ = write!(out, "<|start|>assistant to=user<|message|>{body}<|eot|>");
                    }
                    continue;
                }
                if !body.is_empty() {
                    let _ = write!(out, "<|start|>assistant to=commentary<|message|>{body}<|eom|>");
                }
                let more = rest.get(index + 1).is_some_and(|next| next.role == "assistant");
                for (at, call) in calls.iter().enumerate() {
                    let (name, text) = render_call(call)?;
                    let end = if more || at + 1 < calls.len() { "<|eom|>" } else { "<|eot|>" };
                    let _ = write!(out, "<|start|>assistant to={name}<|message|>{text}{end}");
                }
            }
            _ => return Err("a message has a role this model does not know"),
        }
    }
    out.push_str("<|start|>assistant");
    Ok(out)
}

/// `YYYY-MM-DD` (UTC) for a Unix time.
pub fn civil_date(unix_seconds: u64) -> String {
    let z = (unix_seconds / 86_400) as i64 + 719_468;
    let era = z / 146_097;
    let doe = z % 146_097;
    let yoe = (doe - doe / 1_460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let day = doy - (153 * mp + 2) / 5 + 1;
    let month = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = yoe + era * 400 + i64::from(month <= 2);
    format!("{year:04}-{month:02}-{day:02}")
}

enum State {
    Header,
    Reasoning,
    Content,
    /// A message addressed to a tool; parse_calls reads the call names from its body.
    Call,
}

/// Streams a reply that continues a prompt ending in `<|start|>assistant`.
pub struct MuseParser {
    state: State,
    buffer: String,
    tools: Vec<Value>,
    next_tool_id: usize,
}

impl MuseParser {
    pub fn new(tools: &[Value]) -> Self {
        Self {
            state: State::Header,
            buffer: String::new(),
            tools: tools.to_vec(),
            next_tool_id: 0,
        }
    }

    pub fn push(&mut self, piece: &str) -> Vec<StreamDelta> {
        self.buffer.push_str(piece);
        let mut out = Vec::new();
        self.drain(&mut out);
        out
    }

    pub fn finish(&mut self) -> Vec<StreamDelta> {
        let mut out = Vec::new();
        self.drain(&mut out);
        if matches!(self.state, State::Header) {
            let text = std::mem::take(&mut self.buffer).replace(MARK, "");
            // A header cut short says nothing; anything else is text the model wrote without one.
            let head = text.trim_start();
            if !head.is_empty() && !head.starts_with("to=") && !head.starts_with("<|") {
                out.push(StreamDelta::Content(text));
            }
        } else {
            self.end_message(&mut out);
        }
        out
    }

    fn drain(&mut self, out: &mut Vec<StreamDelta>) {
        loop {
            if matches!(self.state, State::Header) {
                let close = format!("{MARK}<|message|>");
                if let Some(at) = self.buffer.find(&close) {
                    let header = self.buffer[..at].to_string();
                    self.buffer.drain(..at + close.len());
                    let recipient = header
                        .split_once("to=")
                        .and_then(|(_, rest)| rest.split_whitespace().next())
                        .unwrap_or("user");
                    self.state = match recipient {
                        "self" => State::Reasoning,
                        "user" | "commentary" => State::Content,
                        _ => State::Call,
                    };
                    continue;
                }
                if self.buffer.len() > HEADER_LIMIT {
                    self.state = State::Content;
                    continue;
                }
                return;
            }
            let Some(at) = self.buffer.find(MARK) else {
                if !matches!(self.state, State::Call) {
                    let text = std::mem::take(&mut self.buffer);
                    self.emit(text, out);
                }
                return;
            };
            // The mark and the token after it arrive in one piece.
            let after = &self.buffer[at + MARK.len_utf8()..];
            let ends = ["<|eom|>", "<|eot|>", "<|end_of_text|>", "<|start|>"]
                .into_iter()
                .find(|token| after.starts_with(token));
            let Some(token) = ends else {
                // Another special token inside a message carries no text.
                let len = after.find("|>").map_or(after.len(), |end| end + 2);
                self.buffer.drain(at..at + MARK.len_utf8() + len);
                continue;
            };
            let tail = self.buffer.split_off(at + MARK.len_utf8() + token.len());
            self.buffer.truncate(at);
            self.end_message(out);
            self.buffer = tail;
            self.state = State::Header;
        }
    }

    fn emit(&self, text: String, out: &mut Vec<StreamDelta>) {
        if !text.is_empty() {
            out.push(match self.state {
                State::Reasoning => StreamDelta::Reasoning(text),
                _ => StreamDelta::Content(text),
            });
        }
    }

    fn end_message(&mut self, out: &mut Vec<StreamDelta>) {
        let body = std::mem::take(&mut self.buffer);
        if !matches!(self.state, State::Call) {
            self.emit(body, out);
            return;
        }
        let calls = parse_calls(&body, &self.tools);
        if calls.is_empty() {
            self.emit(body, out);
            return;
        }
        for (name, arguments) in calls {
            out.push(StreamDelta::ToolCall(ParsedToolCall {
                id: format!("call_{}", self.next_tool_id),
                kind: "function".into(),
                function: ParsedToolFunction { name, arguments: arguments.to_string() },
            }));
            self.next_tool_id += 1;
        }
    }
}

fn parse_calls(body: &str, tools: &[Value]) -> Vec<(String, Value)> {
    let mut calls = Vec::new();
    let mut rest = body;
    while let Some((name, after)) = named_tag(rest, "<atem:invoke") {
        let Some(end) = after.find("</atem:invoke>") else { break };
        let schema = tools
            .iter()
            .map(function_of)
            .find(|function| function.get("name").and_then(Value::as_str) == Some(name.as_str()));
        let mut arguments = serde_json::Map::new();
        let mut inner = &after[..end];
        while let Some((key, value)) = named_tag(inner, "<atem:parameter") {
            let Some(close) = value.find("</atem:parameter>") else { break };
            let raw = &value[..close];
            let kind = schema
                .and_then(|s| s.pointer("/parameters/properties")?.get(&key)?.get("type")?.as_str());
            let parsed = match kind {
                Some("string") => None,
                _ => serde_json::from_str(raw).ok(),
            };
            arguments.insert(key, parsed.unwrap_or_else(|| Value::from(raw)));
            inner = &value[close..];
        }
        calls.push((name, Value::Object(arguments)));
        rest = &after[end..];
    }
    calls
}

/// The `name` of the first `tag` in `text` and what follows its `>`.
fn named_tag<'a>(text: &'a str, tag: &str) -> Option<(String, &'a str)> {
    let rest = &text[text.find(tag)? + tag.len()..];
    let rest = &rest[rest.find("name=\"")? + 6..];
    let quote = rest.find('"')?;
    let close = quote + rest[quote..].find('>')?;
    Some((unescape_attr(&rest[..quote]), &rest[close + 1..]))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Expected prompts were rendered from the template Meta publishes with the model.
    #[test]
    fn prompts_match_the_published_template() {
        let cases: Vec<Value> =
            serde_json::from_str(include_str!("../tests/fixtures/muse_glimmer_prompts.json"))
                .unwrap();
        assert!(cases.len() >= 5);
        for case in &cases {
            let text = |m: &Value, key: &str| m.get(key).and_then(Value::as_str).map(String::from);
            let owned: Vec<_> = case["messages"]
                .as_array()
                .unwrap()
                .iter()
                .map(|m| {
                    (
                        text(m, "role").unwrap(),
                        text(m, "content").unwrap_or_default(),
                        text(m, "reasoning_content"),
                        m.get("tool_calls").map(Value::to_string),
                        text(m, "name"),
                    )
                })
                .collect();
            let messages: Vec<_> = owned
                .iter()
                .map(|(role, content, reasoning, calls, name)| MuseMessage {
                    role,
                    content,
                    reasoning: reasoning.as_deref(),
                    tool_calls_json: calls.as_deref(),
                    tool_name: name.as_deref(),
                })
                .collect();
            let tools = case["tools"].as_array().cloned().unwrap_or_default();
            let strength = case["strength"].as_u64().unwrap() as u32;
            let got = render_prompt(&messages, &tools, strength, "2026-12-25").unwrap();
            assert_eq!(got, case["expected"].as_str().unwrap(), "{}", case["name"]);
        }
    }

    fn run(pieces: &[&str], tools: &[Value]) -> (String, String, Vec<ParsedToolCall>) {
        let mut parser = MuseParser::new(tools);
        let mut deltas = Vec::new();
        for piece in pieces {
            // `^` stands for the mark of a special token.
            deltas.extend(parser.push(&piece.replace('^', &MARK.to_string())));
        }
        deltas.extend(parser.finish());
        let (mut reasoning, mut content, mut calls) = (String::new(), String::new(), Vec::new());
        for delta in deltas {
            match delta {
                StreamDelta::Reasoning(s) => reasoning.push_str(&s),
                StreamDelta::Content(s) => content.push_str(&s),
                StreamDelta::ToolCall(call) => calls.push(call),
            }
        }
        (reasoning, content, calls)
    }

    #[test]
    fn a_reply_splits_into_reasoning_and_answer() {
        let (reasoning, content, calls) = run(
            &[
                " to", "=self", "^<|message|>", "Two plus", " two.", "^<|eom|>", "^<|start|>",
                "assistant", " to=user", "^<|message|>", "It is 4. The marker ", "<|eom|>", " is text.",
            ],
            &[],
        );
        assert_eq!(reasoning, "Two plus two.");
        assert_eq!(content, "It is 4. The marker <|eom|> is text.");
        assert!(calls.is_empty());
    }

    #[test]
    fn a_reply_cut_inside_its_reasoning_is_not_shown_as_an_answer() {
        let (reasoning, content, _) = run(&[" to=self", "^<|message|>", "still thinking"], &[]);
        assert_eq!((reasoning.as_str(), content.as_str()), ("still thinking", ""));
        assert_eq!(run(&[" to=us"], &[]).1, "");
    }

    #[test]
    fn parallel_calls_keep_their_types() {
        let tools = [serde_json::json!({"type": "function", "function": {"name": "find", "parameters":
            {"type": "object", "properties": {"zip": {"type": "string"}, "top": {"type": "integer"}}}}})];
        let call = "<atem:function_calls>\n<atem:invoke name=\"find\">\n<atem:parameter name=\"zip\">01234</atem:parameter>\n<atem:parameter name=\"top\">3</atem:parameter>\n</atem:invoke>\n</atem:function_calls>";
        let (_, content, calls) = run(
            &[
                " to=commentary", "^<|message|>", "Looking.", "^<|eom|>", "^<|start|>", "assistant to=find",
                "^<|message|>", call, "^<|eom|>", "^<|start|>", "assistant to=find", "^<|message|>", call,
            ],
            &tools,
        );
        assert_eq!(content, "Looking.");
        assert_eq!(calls.len(), 2);
        assert_ne!(calls[0].id, calls[1].id);
        let arguments: Value = serde_json::from_str(&calls[1].function.arguments).unwrap();
        assert_eq!(arguments, serde_json::json!({"zip": "01234", "top": 3}));
    }

    #[test]
    fn dates_are_civil() {
        assert_eq!(civil_date(0), "1970-01-01");
        assert_eq!(civil_date(1_709_164_800), "2024-02-29");
        assert_eq!(civil_date(1_798_156_800), "2026-12-25");
    }
}
