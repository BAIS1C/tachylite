//! Plain-text subset of the two pinned embedded templates and their wire replies.
//! The tokenizer profile selects the dialect before chat can be advertised.

use super::{NormalizedMessage, StrataDialect, Tokenizer, render_chat_prompt};
use std::fmt::Write;

#[cfg(test)]
mod tests;

pub(crate) fn supports_messages(dialect: StrataDialect, messages: &[NormalizedMessage]) -> bool {
    if dialect == StrataDialect::Legacy {
        return true;
    }
    messages.iter().enumerate().all(|(i, msg)| {
        let text = msg.content.as_str();
        if text.contains("<|") || (msg.role == "system" && i != 0) {
            return false;
        }
        match dialect {
            StrataDialect::V0242Main => ![
                "<think>",
                "</think>",
                "<tool_call>",
                "</tool_call>",
                "<tool_response>",
                "</tool_response>",
                "<tts_pad>",
                "<tts_text_bos>",
                "<tts_text_eod>",
                "<tts_text_bos_single>",
            ]
            .iter()
            .any(|marker| text.contains(marker)),
            StrataDialect::V0242Muse => {
                if text.contains("<image>") || text.contains("<video>") {
                    return false;
                }
                if msg.role == "system" {
                    let lower = text.to_ascii_lowercase();
                    return !lower.contains("reasoning effort")
                        && !lower.contains("reasoning strength:");
                }
                true
            }
            StrataDialect::Legacy => unreachable!(),
        }
    })
}

pub(super) fn render(dialect: StrataDialect, messages: &[NormalizedMessage]) -> String {
    match dialect {
        StrataDialect::Legacy => render_chat_prompt(messages),
        StrataDialect::V0242Main => {
            let mut out =
                String::from("<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n");
            for msg in messages {
                writeln!(out, "<|im_start|>{}", msg.role).unwrap();
                if msg.role == "assistant" {
                    out.push_str("<think></think>");
                    out.push_str(msg.content.trim());
                } else {
                    out.push_str(&msg.content);
                }
                out.push_str("<|im_end|>\n");
            }
            out.push_str("<|im_start|>assistant\n<think></think>");
            out
        }
        StrataDialect::V0242Muse => {
            let mut out = String::from(MUSE_START);
            let mut turns = messages;
            if let Some((first, rest)) = messages.split_first()
                && first.role == "system"
            {
                if !first.content.is_empty() {
                    out.push_str(&first.content);
                    out.push_str("\n\n");
                }
                turns = rest;
            }
            out.push_str(MUSE_INSTRUCTIONS);
            for msg in turns {
                let role = if msg.role == "assistant" {
                    "assistant to=user"
                } else {
                    "user"
                };
                write!(out, "<|start|>{role}<|message|>{}<|eot|>", msg.content).unwrap();
            }
            out.push_str("<|start|>assistant");
            out
        }
    }
}

// Literal text from the bound Muse-Glimmer 1.5 chat template, lowest reasoning level.
const MUSE_START: &str = "<|begin_of_text|><|start|>system<|message|>You are an open source large language model trained by Meta Superintelligence Labs\n\nKnowledge cutoff: 2026-02-28.\n\n";
const MUSE_INSTRUCTIONS: &str = r#"Reasoning strength: 8.

Use the appropriate recipient for each message:

- "self": private reasoning and tool planning.
- "commentary": user-visible intermediate updates while the assistant will continue working, including messages sent to the user before or between tool calls.
- "user": messages that end the assistant turn, such as a completed response or clarification question that waits for the user's reply; do not use for pre-tool updates or partial responses.

# Valid recipients: "self", "commentary", "user".<|eot|>"#;

pub(super) enum Piece {
    Text,
    Hidden,
    Stop,
    Invalid,
}

#[derive(Default)]
pub(super) enum MuseReply {
    // The prompt already ends with the assistant role. A new message after
    // EOM can include an explicit start marker and another assistant role.
    #[default]
    Start,
    Header(Vec<u32>),
    Hidden,
    User,
}

impl MuseReply {
    pub(super) fn step(&mut self, token: u32, tokenizer: &Tokenizer) -> Piece {
        const EOM: u32 = 200007;
        const START: u32 = 200022;
        const MESSAGE: u32 = 200023;
        if matches!(token, 200001 | 200008) {
            return if matches!(self, Self::User) {
                Piece::Stop
            } else {
                Piece::Invalid
            };
        }
        match (&mut *self, token) {
            (Self::Start, START) => *self = Self::Header(Vec::new()),
            (Self::Start, 0..200000) => *self = Self::Header(vec![token]),
            (Self::Header(header), 0..200000) if header.len() < 32 => header.push(token),
            (Self::Header(header), MESSAGE) => {
                let Ok(text) = tokenizer.decode(header, false) else {
                    return Piece::Invalid;
                };
                let recipient = text.strip_prefix("assistant ").unwrap_or(&text).trim();
                *self = match recipient {
                    "to=self" | "to=commentary" => Self::Hidden,
                    "to=user" => Self::User,
                    _ => return Piece::Invalid,
                };
            }
            (Self::Hidden, EOM) => *self = Self::Start,
            (Self::Hidden, 0..200000) => {}
            (Self::User, 0..200000) => return Piece::Text,
            _ => return Piece::Invalid,
        }
        Piece::Hidden
    }
}

pub(super) fn classify(
    dialect: StrataDialect,
    muse: &mut MuseReply,
    tokenizer: &Tokenizer,
    legacy_stops: &[u32],
    token: u32,
) -> Piece {
    match dialect {
        StrataDialect::V0242Muse => muse.step(token, tokenizer),
        StrataDialect::V0242Main => match token {
            248044 | 248046 => Piece::Stop,
            0..248044 => Piece::Text,
            _ => Piece::Invalid,
        },
        StrataDialect::Legacy if legacy_stops.contains(&token) => Piece::Stop,
        StrataDialect::Legacy => Piece::Text,
    }
}
