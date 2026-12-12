use serde::Deserialize;
use std::fs::File;
use std::io::{self, Read, Seek, SeekFrom};
use std::path::Path;
use tokenizers::models::bpe::{BPE, Vocab};
use tokenizers::pre_tokenizers::{
    byte_level::ByteLevel,
    sequence::Sequence,
    split::{Split, SplitPattern},
};
use tokenizers::{SplitDelimiterBehavior, Tokenizer};

const HEADER_SIZE: usize = 64;
const ENTRY_SIZE: usize = 128;
const TABLE_END: u64 = 64 * 1024;
const MAX_TOKENIZER_SECTION: u64 = 16 * 1024 * 1024;

#[derive(Deserialize)]
struct TokenizerMetadata {
    model: String,
    pre: String,
    pre_pattern: String,
    special_ids: SpecialIds,
}

#[derive(Deserialize)]
struct SpecialIds {
    #[serde(rename = "tokenizer.ggml.eos_token_id")]
    eos: i32,
}

#[derive(Deserialize)]
pub(crate) struct Message {
    pub(crate) role: Role,
    pub(crate) content: String,
}

#[derive(Clone, Copy, Deserialize)]
#[serde(rename_all = "lowercase")]
pub(crate) enum Role {
    System,
    User,
    Assistant,
}

pub(crate) struct ChatFormat {
    tokenizer: Tokenizer,
    token_bytes: Vec<Option<Vec<u8>>>,
    start: i32,
    end: i32,
    think_open: i32,
    think_close: i32,
    pub(crate) stop: [i32; 2],
}

impl ChatFormat {
    pub(crate) fn load(path: &Path) -> io::Result<Self> {
        let sections = read_tokenizer_sections(path)?;
        let [metadata, vocab, merges, types] = sections;
        let metadata: TokenizerMetadata = serde_json::from_slice(&metadata)?;
        if metadata.model != "gpt2" || metadata.pre != "qwen4" {
            return Err(invalid("native chat requires the Qwen4 tokenizer"));
        }
        let mut vocab: Vocab = serde_json::from_slice(&vocab)?;
        let types: Vec<u8> = serde_json::from_slice(&types)?;
        if types.len() != vocab.len() || !types.iter().all(|kind| matches!(kind, 1 | 3 | 5)) {
            return Err(invalid("unsupported Qwen4 token types"));
        }
        let control = |name: &str| {
            vocab
                .get(name)
                .copied()
                .filter(|&id| types.get(id as usize) == Some(&3))
                .map(|id| id as i32)
                .ok_or_else(|| invalid("missing Qwen4 control token"))
        };
        let start = control("<|im_start|>")?;
        let end = control("<|im_end|>")?;
        let think_open = control("<think>")?;
        let think_close = control("</think>")?;
        let stop = [end, control("<|endoftext|>")?];
        if metadata.special_ids.eos != end {
            return Err(invalid("unexpected Qwen4 EOS token"));
        }
        let mut token_bytes = vec![None; types.len()];
        for (token, &id) in &vocab {
            match types.get(id as usize) {
                // GGUF conversions may mark reserved padding IDs as unused (5).
                // Like control tokens, they never enter the plain BPE or decoded text.
                Some(3 | 5) => {}
                Some(1) => {
                    let bytes = token
                        .chars()
                        .map(decode_byte)
                        .collect::<Option<Vec<_>>>()
                        .ok_or_else(|| invalid("invalid byte-level vocabulary token"))?;
                    token_bytes[id as usize] = Some(bytes);
                }
                _ => return Err(invalid("invalid vocabulary token ID")),
            }
        }
        // Control literals are only ever emitted by the template. The plain BPE
        // vocabulary must not treat user-supplied control spellings as directives.
        vocab.retain(|_, id| types[*id as usize] == 1);
        let merges = std::str::from_utf8(&merges)
            .map_err(invalid)?
            .lines()
            .map(|line| {
                line.split_once(' ')
                    .filter(|(left, right)| {
                        !left.is_empty() && !right.is_empty() && !right.contains(' ')
                    })
                    .map(|(left, right)| (left.to_owned(), right.to_owned()))
                    .ok_or_else(|| invalid("invalid Qwen4 merge pair"))
            })
            .collect::<io::Result<Vec<_>>>()?;
        let bpe = BPE::builder()
            .vocab_and_merges(vocab, merges)
            .ignore_merges(true)
            .build()
            .map_err(invalid)?;
        let mut tokenizer = Tokenizer::new(bpe);
        let split = Split::new(
            SplitPattern::Regex(metadata.pre_pattern),
            SplitDelimiterBehavior::Isolated,
            false,
        )
        .map_err(invalid)?;
        tokenizer.with_pre_tokenizer(Some(Sequence::new(vec![
            split.into(),
            ByteLevel::new(false, false, false).into(),
        ])));
        Ok(Self {
            tokenizer,
            token_bytes,
            start,
            end,
            think_open,
            think_close,
            stop,
        })
    }

    pub(crate) fn render(&self, messages: &[Message]) -> io::Result<Vec<i32>> {
        // The reference encoder writes the selected effort in its own system turn.
        let mut ids = Vec::new();
        let effort = Message {
            role: Role::System,
            content: "Reasoning effort is set to off.".into(),
        };
        for Message { role, content } in std::iter::once(&effort).chain(messages) {
            ids.push(self.start);
            match role {
                Role::System => self.encode("system\n", &mut ids)?,
                Role::User => self.encode("user\n", &mut ids)?,
                Role::Assistant => {
                    self.encode("assistant\n", &mut ids)?;
                    ids.extend([self.think_open, self.think_close]);
                }
            }
            let content = if matches!(role, Role::Assistant) {
                content.trim()
            } else {
                content
            };
            self.encode(content, &mut ids)?;
            ids.push(self.end);
            self.encode("\n", &mut ids)?;
        }
        ids.push(self.start);
        self.encode("assistant\n", &mut ids)?;
        ids.extend([self.think_open, self.think_close]);
        Ok(ids)
    }

    fn encode(&self, piece: &str, ids: &mut Vec<i32>) -> io::Result<()> {
        let encoded = self.tokenizer.encode(piece, false).map_err(invalid)?;
        ids.extend(encoded.get_ids().iter().map(|&id| id as i32));
        Ok(())
    }

    pub(crate) fn bytes(&self, token: i32) -> Option<&[u8]> {
        self.token_bytes.get(token as usize)?.as_deref()
    }
}

fn read_tokenizer_sections(path: &Path) -> io::Result<[Vec<u8>; 4]> {
    let mut file = File::open(path)?;
    let size = file.metadata()?.len();
    let mut header = [0; HEADER_SIZE];
    file.read_exact(&mut header)?;
    let count = u32::from_le_bytes(header[12..16].try_into().unwrap()) as usize;
    if &header[..12] != b"BASALTMF\x02\0\0\0"
        || u64::from_le_bytes(header[16..24].try_into().unwrap()) != size
        || count > (TABLE_END as usize - HEADER_SIZE) / ENTRY_SIZE
    {
        return Err(invalid("invalid .basalt v2 section table"));
    }

    let wanted = [
        "tokenizer/tokenizer.json",
        "tokenizer/vocab.json",
        "tokenizer/merges.txt",
        "tokenizer/token_type.json",
    ];
    let mut locations = [None; 4];
    for _ in 0..count {
        let mut entry = [0; ENTRY_SIZE];
        file.read_exact(&mut entry)?;
        let name = entry[..64].split(|&b| b == 0).next().unwrap();
        if let Some(index) = wanted.iter().position(|key| key.as_bytes() == name) {
            let offset = u64::from_le_bytes(entry[64..72].try_into().unwrap());
            let len = u64::from_le_bytes(entry[72..80].try_into().unwrap());
            if offset < TABLE_END
                || len == 0
                || len > MAX_TOKENIZER_SECTION
                || offset.checked_add(len).is_none_or(|end| end > size)
                || locations[index].replace((offset, len)).is_some()
            {
                return Err(invalid("invalid tokenizer section extent"));
            }
        }
    }
    let mut sections = [const { Vec::new() }; 4];
    for (section, location) in sections.iter_mut().zip(locations) {
        let (offset, len) = location.ok_or_else(|| invalid("missing tokenizer section"))?;
        file.seek(SeekFrom::Start(offset))?;
        section.resize(len as usize, 0);
        file.read_exact(section)?;
    }
    Ok(sections)
}

fn decode_byte(ch: char) -> Option<u8> {
    match ch as u32 {
        b @ (33..=126 | 161..=172 | 174..=255) => Some(b as u8),
        b @ 256..=288 => Some((b - 256) as u8),
        b @ 289..=322 => Some((b - 289 + 127) as u8),
        323 => Some(173),
        _ => None,
    }
}

fn invalid(error: impl std::fmt::Display) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, error.to_string())
}
