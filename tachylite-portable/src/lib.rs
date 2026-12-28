#![forbid(unsafe_code)]

//! Portable GGUF sessions (`CpuSession` and `strata --serve` process driver) for Tachylite.

pub mod strata;

use std::{fs::File, io::BufReader, path::Path, time::Instant};

use candle_core::{Device, Tensor, quantized::gguf_file::Content};
use candle_transformers::models::{quantized_qwen2, quantized_qwen3};
use tachylite_backend_api::TokenTurn;

#[derive(Debug, thiserror::Error)]
pub enum Error {
    #[error(transparent)]
    Io(#[from] std::io::Error),
    #[error(transparent)]
    Tensor(#[from] candle_core::Error),
    #[error("GGUF is missing {0}")]
    MissingMetadata(String),
    #[error("Tachylite CPU does not support GGUF architecture {0}")]
    UnsupportedArchitecture(String),
    #[error("prompt, stop IDs or output budget exceed the GGUF vocabulary or context")]
    InvalidRequest,
}

enum Weights {
    Qwen2(quantized_qwen2::ModelWeights),
    Qwen3(quantized_qwen3::ModelWeights),
}

pub struct CpuSession {
    weights: Weights,
    architecture: String,
    context: usize,
    vocabulary: usize,
}

impl CpuSession {
    pub fn load(path: &Path) -> Result<Self, Error> {
        let mut input = BufReader::new(File::open(path)?);
        let gguf = Content::read(&mut input)?;
        let metadata = |key: &str| {
            gguf.metadata
                .get(key)
                .ok_or_else(|| Error::MissingMetadata(key.into()))
        };
        let architecture = metadata("general.architecture")?.to_string()?.clone();
        if !matches!(architecture.as_str(), "qwen2" | "qwen3") {
            return Err(Error::UnsupportedArchitecture(architecture));
        }
        let context = metadata(&format!("{architecture}.context_length"))?.to_u32()? as usize;
        let vocabulary = metadata("tokenizer.ggml.tokens")?.to_vec()?.len();
        let weights = match architecture.as_str() {
            "qwen2" => Weights::Qwen2(quantized_qwen2::ModelWeights::from_gguf(
                gguf,
                &mut input,
                &Device::Cpu,
            )?),
            "qwen3" => Weights::Qwen3(quantized_qwen3::ModelWeights::from_gguf(
                gguf,
                &mut input,
                &Device::Cpu,
            )?),
            _ => return Err(Error::UnsupportedArchitecture(architecture)),
        };
        Ok(Self {
            weights,
            architecture,
            context,
            vocabulary,
        })
    }

    pub fn architecture(&self) -> &str {
        &self.architecture
    }

    /// Run one independent greedy turn. The session retains weights between turns.
    pub fn generate(
        &mut self,
        ids: &[i32],
        output_limit: usize,
        stop_tokens: &[i32],
    ) -> Result<TokenTurn, Error> {
        if ids.is_empty()
            || output_limit == 0
            || ids.len().saturating_add(output_limit) > self.context
            || ids
                .iter()
                .chain(stop_tokens)
                .any(|&id| usize::try_from(id).map_or(true, |index| index >= self.vocabulary))
        {
            return Err(Error::InvalidRequest);
        }
        match &mut self.weights {
            Weights::Qwen2(weights) => weights.clear_kv_cache(),
            Weights::Qwen3(weights) => weights.clear_kv_cache(),
        }
        let start = Instant::now();
        let prefix = ids.len() - 1;
        if prefix > 0 {
            self.forward(&ids[..prefix], 0)?;
        }
        let prefill = start.elapsed();
        let decode_start = Instant::now();
        let mut input = ids[prefix];
        let mut tokens = Vec::with_capacity(output_limit);
        let mut first_token = None;
        for position in prefix..prefix + output_limit {
            let logits = self.forward(&[input], position)?;
            input = i32::try_from(logits.squeeze(0)?.argmax(0)?.to_scalar::<u32>()?)
                .map_err(|_| Error::InvalidRequest)?;
            first_token.get_or_insert_with(|| start.elapsed());
            tokens.push(input);
            if stop_tokens.contains(&input) {
                break;
            }
        }
        Ok(TokenTurn {
            tokens,
            prefill,
            first_token: first_token.ok_or(Error::InvalidRequest)?,
            decode: decode_start.elapsed(),
        })
    }

    fn forward(&mut self, ids: &[i32], offset: usize) -> Result<Tensor, Error> {
        // Candle's quantized Qwen3 CPU attention supports one sequence at a time.
        let input: Vec<u32> = ids.iter().map(|&id| id as u32).collect();
        let input = Tensor::new(input.as_slice(), &Device::Cpu)?.unsqueeze(0)?;
        Ok(match &mut self.weights {
            Weights::Qwen2(weights) => weights.forward(&input, offset)?,
            Weights::Qwen3(weights) => weights.forward(&input, offset)?,
        })
    }
}
