//! Pure-Rust parsers for reasoning blocks (`<think>...</think>`) and tool calls
//! (Qwen3.8 `<tool_call><function=...>` and DeepSeek `<｜DSML｜ calls>`).

use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

const THINK_OPEN: &str = "<think>";
const THINK_CLOSE: &str = "</think>";
const QWEN_TOOL_OPEN: &str = "<tool_call>";
const QWEN_TOOL_CLOSE: &str = "</tool_call>";
const DSML_PREFIX: &str = "<\u{ff5c}DSML\u{ff5c}";
const DSML_CALLS_CLOSE_SPACED: &str = "</\u{ff5c}DSML\u{ff5c} calls>";
const DSML_CALLS_CLOSE_TIGHT: &str = "</\u{ff5c}DSML\u{ff5c}calls>";

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ParsedToolFunction {
    pub name: String,
    pub arguments: String,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ParsedToolCall {
    pub id: String,
    #[serde(rename = "type")]
    pub kind: String,
    pub function: ParsedToolFunction,
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ParsedAssistantOutput {
    pub reasoning_content: Option<String>,
    pub content: Option<String>,
    pub tool_calls: Vec<ParsedToolCall>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum StreamDelta {
    Reasoning(String),
    Content(String),
    ToolCall(ParsedToolCall),
}

/// Parses complete assistant text into `reasoning_content`, visible `content`, and `tool_calls`.
pub fn parse_assistant_output(raw: &str, starts_in_thinking: bool) -> ParsedAssistantOutput {
    let (reasoning, remainder) = split_thinking(raw, starts_in_thinking);
    let (visible, tool_calls) = extract_tool_calls(&remainder, 0);

    let reasoning_trimmed = reasoning.trim();
    let reasoning_content = if reasoning_trimmed.is_empty() {
        None
    } else {
        Some(reasoning_trimmed.to_string())
    };

    let visible_trimmed = visible.trim();
    let content = if visible_trimmed.is_empty() {
        if tool_calls.is_empty() {
            Some(String::new())
        } else {
            None
        }
    } else {
        Some(visible_trimmed.to_string())
    };

    ParsedAssistantOutput {
        reasoning_content,
        content,
        tool_calls,
    }
}

fn split_thinking(raw: &str, starts_in_thinking: bool) -> (String, String) {
    let mut reasoning = String::new();
    let mut visible = String::new();
    let mut rest = raw;

    if starts_in_thinking && !rest.trim_start().starts_with(THINK_OPEN) {
        if let Some(end) = rest.find(THINK_CLOSE) {
            reasoning.push_str(&rest[..end]);
            rest = &rest[end + THINK_CLOSE.len()..];
        } else {
            return (rest.to_string(), String::new());
        }
    }

    while !rest.is_empty() {
        let Some(open) = rest.find(THINK_OPEN) else {
            visible.push_str(rest);
            break;
        };
        visible.push_str(&rest[..open]);
        let after_open = &rest[open + THINK_OPEN.len()..];
        if let Some(close) = after_open.find(THINK_CLOSE) {
            if !reasoning.is_empty() && !reasoning.ends_with('\n') {
                reasoning.push('\n');
            }
            reasoning.push_str(&after_open[..close]);
            rest = &after_open[close + THINK_CLOSE.len()..];
        } else {
            if !reasoning.is_empty() && !reasoning.ends_with('\n') {
                reasoning.push('\n');
            }
            reasoning.push_str(after_open);
            break;
        }
    }
    (reasoning, visible)
}

fn extract_tool_calls(text: &str, start_index: usize) -> (String, Vec<ParsedToolCall>) {
    let mut visible = String::new();
    let mut calls = Vec::new();
    let mut rest = text;
    let mut next_id = start_index;

    while !rest.is_empty() {
        let qwen_pos = rest.find(QWEN_TOOL_OPEN);
        let dsml_pos = find_dsml_open(rest);

        let pick_qwen = match (qwen_pos, dsml_pos) {
            (None, None) => {
                visible.push_str(rest);
                break;
            }
            (Some(q), None) => Some(q),
            (Some(q), Some((d, _))) if q <= d => Some(q),
            _ => None,
        };

        if let Some(q) = pick_qwen {
            visible.push_str(&rest[..q]);
            let after = &rest[q + QWEN_TOOL_OPEN.len()..];
            if let Some(close) = after.find(QWEN_TOOL_CLOSE) {
                let block = &after[..close];
                let parsed = parse_qwen_tool_block(block, &mut next_id);
                if parsed.is_empty() {
                    // Preserve malformed/literal block if no valid call parsed.
                    visible.push_str(
                        &rest[q..q + QWEN_TOOL_OPEN.len() + close + QWEN_TOOL_CLOSE.len()],
                    );
                } else {
                    calls.extend(parsed);
                }
                rest = &after[close + QWEN_TOOL_CLOSE.len()..];
            } else {
                visible.push_str(&rest[q..]);
                break;
            }
        } else if let Some((d, close_tag)) = dsml_pos {
            visible.push_str(&rest[..d]);
            let after_block_start = &rest[d..];
            if let Some(close) = after_block_start.find(close_tag) {
                let block = &after_block_start[..close + close_tag.len()];
                let parsed = parse_dsml_tool_block(block, &mut next_id);
                if parsed.is_empty() {
                    visible.push_str(block);
                } else {
                    calls.extend(parsed);
                }
                rest = &after_block_start[close + close_tag.len()..];
            } else {
                visible.push_str(&rest[d..]);
                break;
            }
        }
    }

    (visible, calls)
}

fn find_dsml_open(text: &str) -> Option<(usize, &'static str)> {
    let mut offset = 0;
    while let Some(rel) = text[offset..].find(DSML_PREFIX) {
        let pos = offset + rel;
        let after = &text[pos + DSML_PREFIX.len()..];
        if after.starts_with(" calls>") {
            return Some((pos, DSML_CALLS_CLOSE_SPACED));
        }
        if after.starts_with("calls>") {
            return Some((pos, DSML_CALLS_CLOSE_TIGHT));
        }
        if after.starts_with(" invoke ") || after.starts_with("invoke ") {
            return Some((pos, "</\u{ff5c}DSML\u{ff5c} invoke>"));
        }
        offset = pos + DSML_PREFIX.len();
    }
    None
}

fn parse_qwen_tool_block(block: &str, next_id: &mut usize) -> Vec<ParsedToolCall> {
    let mut calls = Vec::new();
    let mut rest = block;
    while let Some(fn_start) = rest.find("<function=") {
        let after_eq = &rest[fn_start + "<function=".len()..];
        let Some(name_end) = after_eq.find('>') else {
            break;
        };
        let fn_name = after_eq[..name_end].trim();
        let body_start = &after_eq[name_end + 1..];
        let (body, next_rest) = match body_start.find("</function>") {
            Some(end) => (&body_start[..end], &body_start[end + "</function>".len()..]),
            None => (body_start, ""),
        };

        let mut args = Map::new();
        let mut p_rest = body;
        while let Some(p_start) = p_rest.find("<parameter=") {
            let after_peq = &p_rest[p_start + "<parameter=".len()..];
            let Some(p_name_end) = after_peq.find('>') else {
                break;
            };
            let param_name = after_peq[..p_name_end].trim();
            let val_start = &after_peq[p_name_end + 1..];
            let Some(p_close) = val_start.find("</parameter>") else {
                break;
            };
            let raw_val = strip_single_edge_newlines(&val_start[..p_close]);
            args.insert(param_name.to_string(), parse_param_value(raw_val, None));
            p_rest = &val_start[p_close + "</parameter>".len()..];
        }

        if !fn_name.is_empty() {
            calls.push(make_tool_call(next_id, fn_name, Value::Object(args)));
        }
        rest = next_rest;
    }

    if calls.is_empty()
        && let Ok(Value::Object(obj)) = serde_json::from_str::<Value>(block.trim())
        && let Some(name) = obj.get("name").and_then(Value::as_str)
    {
        let args = obj
            .get("arguments")
            .cloned()
            .unwrap_or_else(|| Value::Object(Map::new()));
        calls.push(make_tool_call(next_id, name, args));
    }

    calls
}

fn parse_dsml_tool_block(block: &str, next_id: &mut usize) -> Vec<ParsedToolCall> {
    let mut calls = Vec::new();
    let mut offset = 0;
    while let Some(rel) = block[offset..].find(DSML_PREFIX) {
        let pos = offset + rel;
        let after = &block[pos + DSML_PREFIX.len()..];
        let invoke_rest = if let Some(s) = after.strip_prefix(" invoke ") {
            s
        } else if let Some(s) = after.strip_prefix("invoke ") {
            s
        } else {
            offset = pos + DSML_PREFIX.len();
            continue;
        };

        let Some(tag_end) = invoke_rest.find('>') else {
            break;
        };
        let attrs = &invoke_rest[..tag_end];
        let Some(fn_name) = extract_xml_attr(attrs, "name") else {
            offset = pos + DSML_PREFIX.len() + tag_end;
            continue;
        };
        let body_start = &invoke_rest[tag_end + 1..];
        let close_spaced = format!("{DSML_PREFIX} invoke>").replace('<', "</");
        let close_tight = format!("{DSML_PREFIX}invoke>").replace('<', "</");
        let (body, consumed_to) = if let Some(c) = body_start.find(&close_spaced) {
            (&body_start[..c], c + close_spaced.len())
        } else if let Some(c) = body_start.find(&close_tight) {
            (&body_start[..c], c + close_tight.len())
        } else {
            (body_start, body_start.len())
        };

        let mut args = Map::new();
        let mut p_off = 0;
        while let Some(p_rel) = body[p_off..].find(DSML_PREFIX) {
            let p_pos = p_off + p_rel;
            let p_after = &body[p_pos + DSML_PREFIX.len()..];
            let param_rest = if let Some(s) = p_after.strip_prefix(" parameter ") {
                s
            } else if let Some(s) = p_after.strip_prefix("parameter ") {
                s
            } else {
                p_off = p_pos + DSML_PREFIX.len();
                continue;
            };
            let Some(p_tag_end) = param_rest.find('>') else {
                break;
            };
            let p_attrs = &param_rest[..p_tag_end];
            let val_start = &param_rest[p_tag_end + 1..];
            let p_close_spaced = format!("</\u{ff5c}DSML\u{ff5c} parameter>");
            let p_close_tight = format!("</\u{ff5c}DSML\u{ff5c}parameter>");
            let (raw_val, p_adv) = if let Some(c) = val_start.find(&p_close_spaced) {
                (&val_start[..c], c + p_close_spaced.len())
            } else if let Some(c) = val_start.find(&p_close_tight) {
                (&val_start[..c], c + p_close_tight.len())
            } else {
                break;
            };
            if let Some(p_name) = extract_xml_attr(p_attrs, "name") {
                let is_string = extract_xml_attr(p_attrs, "string").map(|s| s == "true");
                args.insert(p_name, parse_param_value(raw_val, is_string));
            }
            p_off = p_pos + DSML_PREFIX.len() + (param_rest.len() - val_start.len()) + p_adv;
        }

        calls.push(make_tool_call(next_id, &fn_name, Value::Object(args)));
        offset = pos + DSML_PREFIX.len() + (invoke_rest.len() - body_start.len()) + consumed_to;
    }
    calls
}

fn extract_xml_attr(attrs: &str, name: &str) -> Option<String> {
    let pattern = format!("{name}=\"");
    let start = attrs.find(&pattern)? + pattern.len();
    let end = attrs[start..].find('"')?;
    Some(attrs[start..start + end].to_string())
}

fn strip_single_edge_newlines(s: &str) -> &str {
    let s = s.strip_prefix("\r\n").or_else(|| s.strip_prefix('\n')).unwrap_or(s);
    s.strip_suffix("\r\n").or_else(|| s.strip_suffix('\n')).unwrap_or(s)
}

fn parse_param_value(raw: &str, explicit_string: Option<bool>) -> Value {
    if explicit_string == Some(true) {
        return Value::String(raw.to_string());
    }
    let trimmed = raw.trim();
    if explicit_string == Some(false)
        || trimmed.starts_with('{')
        || trimmed.starts_with('[')
        || matches!(trimmed, "true" | "false" | "null")
        || trimmed.parse::<i64>().is_ok()
        || trimmed.parse::<f64>().is_ok()
    {
        if let Ok(val) = serde_json::from_str::<Value>(trimmed) {
            return val;
        }
    }
    Value::String(raw.to_string())
}

fn make_tool_call(next_id: &mut usize, name: &str, arguments: Value) -> ParsedToolCall {
    let id = format!("call_{}", *next_id);
    *next_id += 1;
    let arguments_str = match arguments {
        Value::String(s) => s,
        other => serde_json::to_string(&other).unwrap_or_else(|_| "{}".to_string()),
    };
    ParsedToolCall {
        id,
        kind: "function".to_string(),
        function: ParsedToolFunction {
            name: name.to_string(),
            arguments: arguments_str,
        },
    }
}

/// Incremental parser for SSE streaming of `<think>...</think>` and tool call blocks.
pub struct StreamParser {
    in_thinking: bool,
    saw_first_chunk: bool,
    buffer: String,
    active_tool_close: Option<&'static str>,
    next_tool_id: usize,
}

impl StreamParser {
    pub fn new(starts_in_thinking: bool) -> Self {
        Self {
            in_thinking: starts_in_thinking,
            saw_first_chunk: false,
            buffer: String::new(),
            active_tool_close: None,
            next_tool_id: 0,
        }
    }

    pub fn push(&mut self, piece: &str) -> Vec<StreamDelta> {
        self.buffer.push_str(piece);
        self.drain(false)
    }

    pub fn finish(&mut self) -> Vec<StreamDelta> {
        self.drain(true)
    }

    fn drain(&mut self, eof: bool) -> Vec<StreamDelta> {
        let mut out = Vec::new();
        loop {
            if let Some(close_tag) = self.active_tool_close {
                if let Some(pos) = self.buffer.find(close_tag) {
                    let block_end = pos + close_tag.len();
                    let block = self.buffer[..block_end].to_string();
                    self.buffer.drain(..block_end);
                    self.active_tool_close = None;
                    let (visible, calls) = extract_tool_calls(&block, self.next_tool_id);
                    self.next_tool_id += calls.len();
                    for call in calls {
                        out.push(StreamDelta::ToolCall(call));
                    }
                    if !visible.is_empty() {
                        out.push(StreamDelta::Content(visible));
                    }
                    continue;
                }
                if eof && !self.buffer.is_empty() {
                    let leftover = std::mem::take(&mut self.buffer);
                    self.active_tool_close = None;
                    out.push(StreamDelta::Content(leftover));
                }
                break;
            }

            if self.in_thinking {
                if !self.saw_first_chunk {
                    let trimmed = self.buffer.trim_start();
                    if trimmed.is_empty() && !eof {
                        break;
                    }
                    if trimmed.starts_with(THINK_OPEN) {
                        let skip = self.buffer.len() - trimmed.len() + THINK_OPEN.len();
                        self.buffer.drain(..skip);
                    }
                    self.saw_first_chunk = true;
                }
                if let Some(pos) = self.buffer.find(THINK_CLOSE) {
                    let chunk = self.buffer[..pos].to_string();
                    self.buffer.drain(..pos + THINK_CLOSE.len());
                    self.in_thinking = false;
                    if !chunk.is_empty() {
                        out.push(StreamDelta::Reasoning(chunk));
                    }
                    continue;
                }
                let emit_len = if eof {
                    self.buffer.len()
                } else {
                    safe_prefix_len(&self.buffer, &[THINK_CLOSE])
                };
                if emit_len > 0 {
                    let chunk: String = self.buffer.drain(..emit_len).collect();
                    out.push(StreamDelta::Reasoning(chunk));
                }
                break;
            }

            self.saw_first_chunk = true;
            let think_pos = self.buffer.find(THINK_OPEN);
            let qwen_pos = self.buffer.find(QWEN_TOOL_OPEN);
            let dsml_pos = find_dsml_open(&self.buffer);

            let earliest = [
                think_pos.map(|p| (p, "think")),
                qwen_pos.map(|p| (p, "qwen")),
                dsml_pos.map(|(p, _)| (p, "dsml")),
            ]
            .into_iter()
            .flatten()
            .min_by_key(|(p, _)| *p);

            match earliest {
                Some((pos, "think")) => {
                    if pos > 0 {
                        let chunk: String = self.buffer.drain(..pos).collect();
                        out.push(StreamDelta::Content(chunk));
                    }
                    self.buffer.drain(..THINK_OPEN.len());
                    self.in_thinking = true;
                    continue;
                }
                Some((pos, "qwen")) => {
                    if pos > 0 {
                        let chunk: String = self.buffer.drain(..pos).collect();
                        out.push(StreamDelta::Content(chunk));
                    }
                    self.active_tool_close = Some(QWEN_TOOL_CLOSE);
                    continue;
                }
                Some((pos, "dsml")) => {
                    if pos > 0 {
                        let chunk: String = self.buffer.drain(..pos).collect();
                        out.push(StreamDelta::Content(chunk));
                    }
                    let (_, close_tag) = find_dsml_open(&self.buffer).unwrap();
                    self.active_tool_close = Some(close_tag);
                    continue;
                }
                _ => {
                    let emit_len = if eof {
                        self.buffer.len()
                    } else {
                        safe_prefix_len(
                            &self.buffer,
                            &[
                                THINK_OPEN,
                                QWEN_TOOL_OPEN,
                                "<\u{ff5c}DSML\u{ff5c} calls>",
                                "<\u{ff5c}DSML\u{ff5c}calls>",
                                "<\u{ff5c}DSML\u{ff5c} invoke ",
                                "<\u{ff5c}DSML\u{ff5c}invoke ",
                            ],
                        )
                    };
                    if emit_len > 0 {
                        let chunk: String = self.buffer.drain(..emit_len).collect();
                        out.push(StreamDelta::Content(chunk));
                    }
                    break;
                }
            }
        }
        out
    }
}

fn safe_prefix_len(buf: &str, tags: &[&str]) -> usize {
    let mut hold = 0usize;
    for tag in tags {
        let max_check = tag.len().saturating_sub(1).min(buf.len());
        for len in 1..=max_check {
            if buf.is_char_boundary(buf.len() - len) && tag.as_bytes().starts_with(&buf.as_bytes()[buf.len() - len..]) {
                hold = hold.max(len);
            }
        }
    }
    buf.len() - hold
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_think_blocks_with_and_without_opening_tag() {
        let out = parse_assistant_output("<think>\nstep 1\nstep 2\n</think>\n\nFinal answer.", false);
        assert_eq!(out.reasoning_content.as_deref(), Some("step 1\nstep 2"));
        assert_eq!(out.content.as_deref(), Some("Final answer."));
        assert!(out.tool_calls.is_empty());

        let cont = parse_assistant_output("hidden chain\n</think>\nVisible reply.", true);
        assert_eq!(cont.reasoning_content.as_deref(), Some("hidden chain"));
        assert_eq!(cont.content.as_deref(), Some("Visible reply."));
    }

    #[test]
    fn parses_qwen38_tool_call_blocks() {
        let raw = concat!(
            "<think>Need weather data</think>\n",
            "<tool_call>\n",
            "<function=get_weather>\n",
            "<parameter=city>\nSingapore\n</parameter>\n",
            "<parameter=days>\n3\n</parameter>\n",
            "<parameter=metric>\ntrue\n</parameter>\n",
            "</function>\n",
            "</tool_call>"
        );
        let out = parse_assistant_output(raw, false);
        assert_eq!(out.reasoning_content.as_deref(), Some("Need weather data"));
        assert_eq!(out.content, None);
        assert_eq!(out.tool_calls.len(), 1);
        assert_eq!(out.tool_calls[0].id, "call_0");
        assert_eq!(out.tool_calls[0].function.name, "get_weather");
        let args: Value = serde_json::from_str(&out.tool_calls[0].function.arguments).unwrap();
        assert_eq!(args["city"], "Singapore");
        assert_eq!(args["days"], 3);
        assert_eq!(args["metric"], true);
    }

    #[test]
    fn parses_deepseek_dsml_tool_blocks() {
        let raw = concat!(
            "<｜DSML｜ calls>\n",
            "<｜DSML｜ invoke name=\"search\">\n",
            "<｜DSML｜ parameter name=\"query\" string=\"true\">rust async</｜DSML｜ parameter>\n",
            "<｜DSML｜ parameter name=\"limit\" string=\"false\">5</｜DSML｜ parameter>\n",
            "</｜DSML｜ invoke>\n",
            "</｜DSML｜ calls>"
        );
        let out = parse_assistant_output(raw, false);
        assert_eq!(out.tool_calls.len(), 1);
        assert_eq!(out.tool_calls[0].function.name, "search");
        let args: Value = serde_json::from_str(&out.tool_calls[0].function.arguments).unwrap();
        assert_eq!(args["query"], "rust async");
        assert_eq!(args["limit"], 5);
    }

    #[test]
    fn stream_parser_handles_split_tags_without_leaking_partials() {
        let mut p = StreamParser::new(false);
        let mut events = Vec::new();
        for piece in [
            "Hel",
            "lo <th",
            "ink>why</th",
            "ink> world <tool_",
            "call><function=ping><parameter=x>1</parameter></function></tool_call>",
        ] {
            events.extend(p.push(piece));
        }
        events.extend(p.finish());

        let reasoning: String = events
            .iter()
            .filter_map(|e| match e {
                StreamDelta::Reasoning(s) => Some(s.as_str()),
                _ => None,
            })
            .collect();
        let content: String = events
            .iter()
            .filter_map(|e| match e {
                StreamDelta::Content(s) => Some(s.as_str()),
                _ => None,
            })
            .collect();
        let tools: Vec<_> = events
            .iter()
            .filter_map(|e| match e {
                StreamDelta::ToolCall(tc) => Some(tc.clone()),
                _ => None,
            })
            .collect();

        assert_eq!(reasoning, "why");
        assert_eq!(content, "Hello  world ");
        assert_eq!(tools.len(), 1);
        assert_eq!(tools[0].function.name, "ping");
    }
}
