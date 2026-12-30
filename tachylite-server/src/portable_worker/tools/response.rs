//! Only a completed, validated turn can publish a tool call. Parse reserved
//! token IDs before decoding so ordinary text cannot switch Muse recipients.
use super::*;
use crate::server::ChatEvent;

const MALFORMED: &str = "incomplete or malformed tool response";

fn parse_call(mut body: &str, recipient: Option<&str>, tools: &[Value]) -> Result<ParsedToolCall> {
    let muse = recipient.is_some();
    let (start, end, prefix, close) = if muse {
        body = body
            .trim()
            .strip_prefix("<atem:function_calls>")
            .and_then(|s| s.strip_suffix("</atem:function_calls>"))
            .ok_or(MALFORMED)?;
        (
            "<atem:invoke name=",
            "</atem:invoke>",
            "<atem:parameter name=",
            "</atem:parameter>",
        )
    } else {
        ("<function=", "</function>", "<parameter=", "</parameter>")
    };
    fn tag<'a>(input: &'a str, prefix: &str) -> Result<(&'a str, &'a str)> {
        let (value, next) = input
            .trim_start()
            .strip_prefix(prefix)
            .and_then(|s| s.split_once('>'))
            .ok_or(MALFORMED)?;
        let value = value.trim();
        let name = value
            .strip_prefix('"')
            .and_then(|s| s.strip_suffix('"'))
            .unwrap_or(value);
        if !identifier(name) {
            return Err(MALFORMED);
        }
        Ok((name, next))
    }
    let (name, rest) = tag(body, start)?;
    if recipient.is_some_and(|r| name != r) {
        return Err(MALFORMED);
    }
    let spec = parameters(tools, name)?;
    let mut rest = rest.trim_end().strip_suffix(end).ok_or(MALFORMED)?;
    let mut args = Map::new();
    while !rest.trim().is_empty() {
        let (key, value) = tag(rest, prefix)?;
        let (value, tail) = value.split_once(close).ok_or(MALFORMED)?;
        rest = tail;
        let value = if muse {
            value
        } else {
            let v = value.strip_prefix('\n').unwrap_or(value);
            v.strip_suffix('\n').unwrap_or(v)
        };
        let param = spec["properties"].get(key).ok_or(BAD_ARGS)?;
        let parsed = if param["type"] == "string" {
            Value::String(value.into())
        } else {
            serde_json::from_str(value).map_err(|_| BAD_ARGS)?
        };
        if args.insert(key.into(), parsed).is_some() {
            return Err(BAD_ARGS);
        }
    }
    let args = Value::Object(args);
    checked(spec, &args)?;
    Ok(make_call(name, args))
}

fn decode(tok: &Tokenizer, ids: &[u32]) -> Result<String> {
    let text = tok.decode(ids, false).map_err(|_| MALFORMED)?;
    if text.contains('\u{fffd}') {
        return Err(MALFORMED);
    }
    Ok(text)
}

fn qwen(tok: &Tokenizer, ids: &[u32], tools: &[Value]) -> Result<Vec<ChatEvent>> {
    let mut events = Vec::new();
    let mut rest = ids;
    while !rest.is_empty() {
        let end = rest
            .iter()
            .position(|&id| id >= 248044)
            .unwrap_or(rest.len());
        let text = decode(tok, &rest[..end])?;
        if !text.is_empty() && (events.is_empty() || !text.trim().is_empty()) {
            if !events.is_empty() || !safe_text(&text) {
                return Err(MALFORMED);
            }
            events.push(ChatEvent::Text(text));
        }
        if end == rest.len() {
            break;
        }
        if rest[end] != 248058 {
            return Err(MALFORMED);
        }
        rest = &rest[end + 1..];
        let close = rest.iter().position(|&id| id >= 248044).ok_or(MALFORMED)?;
        if rest[close] != 248059 {
            return Err(MALFORMED);
        }
        events.push(ChatEvent::ToolCall(parse_call(
            &decode(tok, &rest[..close])?,
            None,
            tools,
        )?));
        rest = &rest[close + 1..];
    }
    Ok(events)
}

fn muse(tok: &Tokenizer, ids: &[u32], tools: &[Value]) -> Result<Vec<ChatEvent>> {
    let mut events = Vec::new();
    let mut rest = ids;
    loop {
        rest = rest.strip_prefix(&[200022]).unwrap_or(rest);
        let marker = rest.iter().position(|&id| id >= 200000).ok_or(MALFORMED)?;
        if rest[marker] != 200023 || marker > 96 {
            return Err(MALFORMED);
        }
        let header = decode(tok, &rest[..marker])?;
        let target = header
            .strip_prefix("assistant ")
            .unwrap_or(&header)
            .trim()
            .strip_prefix("to=")
            .ok_or(MALFORMED)?;
        rest = &rest[marker + 1..];
        let end = rest
            .iter()
            .position(|&id| id >= 200000)
            .unwrap_or(rest.len());
        let body = &rest[..end];
        let last = end == rest.len();
        match target {
            "self" | "commentary" if !last => {} // Never decode private or intermediate content.
            "user" if last && events.is_empty() => {
                let text = decode(tok, body)?;
                if !safe_text(&text) {
                    return Err(MALFORMED);
                }
                events.push(ChatEvent::Text(text));
            }
            name => {
                parameters(tools, name)?;
                events.push(ChatEvent::ToolCall(parse_call(
                    &decode(tok, body)?,
                    Some(name),
                    tools,
                )?));
            }
        }
        if last {
            break;
        }
        if rest[end] != 200007 {
            return Err(MALFORMED);
        }
        rest = &rest[end + 1..];
    }
    Ok(events)
}

pub(crate) fn reply(
    dialect: StrataDialect,
    tok: &Tokenizer,
    ids: &[u32],
    tools: &[Value],
    length: bool,
) -> Result<Vec<ChatEvent>> {
    let Some((&stop, payload)) = ids.split_last() else {
        return Err(MALFORMED);
    };
    let ended = match dialect {
        StrataDialect::V0242Main => matches!(stop, 248044 | 248046),
        StrataDialect::V0242Muse => matches!(stop, 200001 | 200008),
        StrataDialect::Legacy => return Err(MALFORMED),
    };
    // A partial action or channel must never be dispatched to the client.
    if !ended && length {
        return Ok(Vec::new());
    }
    if !ended {
        return Err(MALFORMED);
    }
    let events = if dialect == StrataDialect::V0242Main {
        qwen(tok, payload, tools)?
    } else {
        muse(tok, payload, tools)?
    };
    if events.len() > MAX_CALLS + 1
        || events
            .iter()
            .filter(|e| matches!(e, ChatEvent::ToolCall(_)))
            .count()
            > MAX_CALLS
    {
        return Err(MALFORMED);
    }
    Ok(events)
}
