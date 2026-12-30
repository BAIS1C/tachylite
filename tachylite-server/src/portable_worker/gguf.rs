//! Embedded GGUF profiles for the pinned v0.2.42 executables.
//! Only the metadata drives tokenization. Never execute a template or trust a filename.

use super::{
    StrataDialect, load_adjacent_tokenizer, read_gguf_bytes, read_u32, read_u64, skip_gguf_value,
};
use sha2::{Digest, Sha256};
use std::io::{self, Read};
use std::path::Path;
use tokenizers::models::bpe::{BPE, Vocab};
use tokenizers::pre_tokenizers::{
    byte_level::ByteLevel,
    sequence::Sequence,
    split::{Split, SplitPattern},
};
use tokenizers::{AddedToken, SplitDelimiterBehavior, Tokenizer};

const UNSUPPORTED: &str = "GGUF tokenizer or template does not match the selected Strata profile";
const MAX_HEADER: u64 = 16 << 20;

// SHA-256 over the complete raw general.architecture and tokenizer.* fields,
// in file order, including each key length, key, type and value. This covers
// duplicate fields, the template, byte vocabulary, merge order and special IDs.
// Only the profile is bound. Model weights and auxiliary packs are separate.
const QWEN: &str = "ea120afc610dbda46e893a0278f2b3abe91bf85378495987ffdd6afd6932acfd";
const MUSE: &str = "dcece80a337e2a437afb71bf351f159fd09f9400e9c0d5cd3156cd26dc44360b";

// Qwen4 uses the Qwen 3.5 split with single digits and combining marks.
// Muse's llama4 rule uses the o200k split with up to three digits.
const QWEN_SPLIT: &str = concat!(
    r"(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])",
    r"|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}",
    r"| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"
);
const MUSE_SPLIT: &str = concat!(
    r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?",
    r"|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?",
    r"|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+"
);

pub(super) fn load(model: &Path, dialect: StrataDialect) -> Result<Tokenizer, &'static str> {
    let (expected, pattern, ignore_merges) = match dialect {
        StrataDialect::Legacy => return load_adjacent_tokenizer(model),
        StrataDialect::V0242Main => (QWEN, QWEN_SPLIT, true),
        StrataDialect::V0242Muse => (MUSE, MUSE_SPLIT, false),
    };
    let mut header = Vec::new();
    std::fs::File::open(model)
        .and_then(|file| file.take(MAX_HEADER).read_to_end(&mut header))
        .map_err(|_| UNSUPPORTED)?;
    let fields = verified_fields(&header, expected).map_err(|_| UNSUPPORTED)?;
    fields
        .tokenizer(pattern, ignore_merges)
        .map_err(|_| UNSUPPORTED)
}

#[derive(Default)]
struct Fields<'a> {
    tokens: &'a [u8],
    types: &'a [u8],
    merges: &'a [u8],
}

fn verified_fields<'a>(mut data: &'a [u8], expected: &str) -> io::Result<Fields<'a>> {
    let mut magic = [0; 4];
    data.read_exact(&mut magic)?;
    if &magic != b"GGUF" || !matches!(read_u32(&mut data)?, 2 | 3) {
        return Err(io::Error::other(UNSUPPORTED));
    }
    let _tensors = read_u64(&mut data)?;
    let count = read_u64(&mut data)?;
    if count > 65_536 {
        return Err(io::Error::other(UNSUPPORTED));
    }

    let mut fields = Fields::default();
    let mut hash = Sha256::new();
    for _ in 0..count {
        let start = data;
        let key = read_gguf_bytes(&mut data, 65_536)?;
        let kind = read_u32(&mut data)?;
        let value = data;
        skip_gguf_value(&mut data, kind)?;
        if key == b"general.architecture" || key.starts_with(b"tokenizer.") {
            hash.update(&start[..start.len() - data.len()]);
            let payload = &value[..value.len() - data.len()];
            match key.as_slice() {
                b"tokenizer.ggml.tokens" => fields.tokens = payload,
                b"tokenizer.ggml.token_type" => fields.types = payload,
                b"tokenizer.ggml.merges" => fields.merges = payload,
                _ => {}
            }
        }
    }
    if format!("{:x}", hash.finalize()) != expected {
        return Err(io::Error::other(UNSUPPORTED));
    }
    Ok(fields)
}

fn array(data: &mut &[u8], kind: u32) -> io::Result<u32> {
    let element = read_u32(data)?;
    let count = read_u64(data)?;
    if element != kind || !(1..=1_000_000).contains(&count) {
        return Err(io::Error::other(UNSUPPORTED));
    }
    Ok(count as u32)
}

fn string(data: &mut &[u8]) -> tokenizers::Result<String> {
    Ok(String::from_utf8(read_gguf_bytes(data, 65_536)?)?)
}

impl Fields<'_> {
    fn tokenizer(mut self, pattern: &str, ignore_merges: bool) -> tokenizers::Result<Tokenizer> {
        let size = array(&mut self.tokens, 8)?;
        if size != array(&mut self.types, 5)? {
            return Err(UNSUPPORTED.into());
        }
        let mut vocab = Vocab::default();
        vocab.reserve(size as usize);
        let mut special = Vec::new();
        for id in 0..size {
            let text = string(&mut self.tokens)?;
            if read_u32(&mut self.types)? == 3 {
                special.push(AddedToken::from(text.clone(), true).normalized(false));
            }
            vocab.insert(text, id);
        }
        let count = array(&mut self.merges, 8)?;
        let mut merges = Vec::with_capacity(count as usize);
        for _ in 0..count {
            let pair = string(&mut self.merges)?;
            let (left, right) = pair.split_once(' ').ok_or(UNSUPPORTED)?;
            merges.push((left.to_owned(), right.to_owned()));
        }

        let model = BPE::builder()
            .vocab_and_merges(vocab, merges)
            .ignore_merges(ignore_merges)
            .build()?;
        let mut tokenizer = Tokenizer::new(model);
        let split = Split::new(
            SplitPattern::Regex(pattern.to_owned()),
            SplitDelimiterBehavior::Isolated,
            false,
        )?;
        let byte_level = ByteLevel::new(false, false, false);
        tokenizer.with_pre_tokenizer(Some(Sequence::new(vec![split.into(), byte_level.into()])));
        tokenizer.with_decoder(Some(byte_level));
        tokenizer.add_special_tokens(special)?;
        if tokenizer.get_vocab_size(true) != size as usize {
            return Err(UNSUPPORTED.into());
        }
        Ok(tokenizer)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn field(key: &str, value: &str) -> Vec<u8> {
        let mut bytes = (key.len() as u64).to_le_bytes().to_vec();
        bytes.extend_from_slice(key.as_bytes());
        bytes.extend(8u32.to_le_bytes());
        bytes.extend((value.len() as u64).to_le_bytes());
        bytes.extend_from_slice(value.as_bytes());
        bytes
    }

    #[test]
    fn binding_includes_every_tokenizer_field_and_architecture() {
        let arch = field("general.architecture", "fixture");
        let pre = field("tokenizer.ggml.pre", "split");
        let template = field("tokenizer.chat_template", "example");
        let note = field("general.name", "test");
        let raw = [arch.as_slice(), &pre, &template].concat();
        let pin = format!("{:x}", Sha256::digest(raw));
        let verify = |fields: &[&[u8]]| {
            let mut header = b"GGUF".to_vec();
            header.extend(3u32.to_le_bytes());
            header.extend(0u64.to_le_bytes());
            header.extend((fields.len() as u64).to_le_bytes());
            header.extend(fields.concat());
            verified_fields(&header, &pin).is_ok()
        };
        assert!(verify(&[&arch, &pre, &note, &template]));
        assert!(!verify(&[&arch, &template]));
        assert!(!verify(&[&arch, &pre, &pre, &template]));
        assert!(!verify(&[
            &arch,
            &pre,
            &template,
            &field("tokenizer.extra", "x")
        ]));
        assert!(!verify(&[&pre, &template]));
        assert!(!verify(&[&arch, &template, &pre]));
        assert!(!verify(&[
            &arch,
            &pre,
            &field("tokenizer.chat_template", "changed")
        ]));
        assert!(!verify(&[&arch, &pre, &template[..template.len() - 1]]));
    }
}
