use std::{io, path::Path};
use tachylite_blackwell::qwen4::{
    Error, KvCache, Placement, Session, TokenRequest, Tuning, generate_with_tuning,
    with_cached_session,
};

struct Input {
    ids: Vec<i32>,
    cold: bool,
    boundaries: Vec<i32>,
}

impl Input {
    fn read(path: &str, cold: bool) -> Result<Self, Box<dyn std::error::Error>> {
        Ok(Self {
            ids: std::fs::read_to_string(path)?
                .split_ascii_whitespace()
                .map(str::parse)
                .collect::<Result<_, _>>()?,
            cold,
            boundaries: Vec::new(),
        })
    }
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<_> = std::env::args().collect();
    if let [_, worker, model, context] = args.as_slice()
        && worker == "--benchmark-worker"
    {
        let tuning = Tuning {
            expert_adapt_every: Some(0),
            ..Tuning::default()
        };
        return Ok(with_cached_session(
            Path::new(model),
            &std::env::var("EVERYWEAR_GPU_UUID_PIN")?,
            tuning,
            context.parse()?,
            serve_benchmark,
        )?);
    }
    let [_, model, input, context, limit, stop, options @ ..] = args.as_slice() else {
        return Err("usage: qwen4_tokens MODEL.basalt INPUT_IDS CONTEXT MAX_NEW STOP_ID [--then INPUT_IDS | --cold INPUT_IDS]... [--cut PREVIOUS_PREFILL_END]... [--kv fp16|int8|k8v5] [--split] [--reserve-mib MIB] [--kv-resident TOKENS] [--adapt-every TOKENS]".into());
    };
    let mut inputs = vec![Input::read(input, false)?];
    let uuid = std::env::var("EVERYWEAR_GPU_UUID_PIN")?;
    let mut tuning = Tuning::default();
    let mut split = false;
    let mut options = options.iter();
    while let Some(flag) = options.next() {
        if flag == "--split" {
            split = true;
            continue;
        }
        let value = options.next().ok_or("missing value for tuning flag")?;
        match flag.as_str() {
            "--kv" => {
                tuning.kv = match value.as_str() {
                    "fp16" => KvCache::Fp16,
                    "int8" => KvCache::Int8,
                    "k8v5" => KvCache::K8V5,
                    _ => return Err("unknown KV type".into()),
                }
            }
            "--reserve-mib" => tuning.vram_reserve_mib = Some(value.parse()?),
            "--kv-resident" => tuning.kv_resident_tokens = Some(value.parse()?),
            "--adapt-every" => tuning.expert_adapt_every = Some(value.parse()?),
            "--then" | "--cold" => inputs.push(Input::read(value, flag == "--cold")?),
            "--cut" => inputs
                .last_mut()
                .ok_or("missing prompt")?
                .boundaries
                .push(value.parse()?),
            _ => return Err(format!("unknown flag {flag}").into()),
        }
    }
    let context = context.parse()?;
    let limit = limit.parse()?;
    let stop = [stop.parse()?];
    if inputs.len() > 1 || !inputs[0].boundaries.is_empty() {
        if split {
            return Err("warm prefix qualification requires a single device".into());
        }
        return Ok(with_cached_session(
            Path::new(model),
            &uuid,
            tuning,
            context,
            |session| -> Result<(), Error> {
                for (index, input) in inputs.iter().enumerate() {
                    if input.cold {
                        session.clear_prefix();
                    }
                    let outcome = session.generate_chat(
                        TokenRequest {
                            ids: &input.ids,
                            output_limit: limit,
                            stop_tokens: &stop,
                        },
                        &input.boundaries,
                    )?;
                    println!(
                        "turn={} cached_prompt_tokens={} checkpoint_bytes={}",
                        index + 1,
                        outcome.cached_prompt_tokens,
                        outcome.checkpoint_bytes
                    );
                    print_turn(input.ids.len(), &outcome.turn);
                }
                Ok(())
            },
        )?);
    }
    let uuids: Vec<_> = uuid.split(',').collect();
    let placement = if split {
        Placement::LayerSplit { gpu_uuids: &uuids }
    } else {
        Placement::Single { gpu_uuid: &uuid }
    };
    let turn = generate_with_tuning(
        Path::new(model),
        placement,
        tuning,
        context,
        &inputs[0].ids,
        limit,
        &stop,
    )?;
    print_turn(inputs[0].ids.len(), &turn);
    Ok(())
}

fn serve_benchmark(session: &mut Session) -> Result<(), Error> {
    println!("BENCH ready");
    for line in io::stdin().lines() {
        let line = line.map_err(|_| Error::InvalidRequest)?;
        let fields: Vec<_> = line.split(';').collect();
        let [cache, limit, cuts, ids] = fields.as_slice() else {
            return Err(Error::InvalidRequest);
        };
        let parse_ids = |field: &str| {
            field
                .split_ascii_whitespace()
                .map(str::parse)
                .collect::<Result<Vec<i32>, _>>()
                .map_err(|_| Error::InvalidRequest)
        };
        let ids = parse_ids(ids)?;
        let boundaries = parse_ids(cuts)?;
        if *cache == "cold" {
            session.clear_prefix();
        }
        let stop_tokens = [248046];
        let result = session.generate_chat_stream(
            TokenRequest {
                ids: &ids,
                output_limit: limit.parse().map_err(|_| Error::InvalidRequest)?,
                stop_tokens: &stop_tokens,
            },
            &boundaries,
            |token| println!("BENCH token {token}"),
        )?;
        println!(
            "BENCH done {} {}",
            result.cached_prompt_tokens,
            result.turn.tokens.len()
        );
    }
    Ok(())
}

fn print_turn(prompt_tokens: usize, turn: &tachylite_blackwell::qwen4::Turn) {
    println!(
        "prompt_tokens={} output_tokens={} prefill_ms={:.3} first_token_ms={:.3} decode_ms={:.3}",
        prompt_tokens,
        turn.tokens.len(),
        turn.prefill.as_secs_f64() * 1000.0,
        turn.first_token.as_secs_f64() * 1000.0,
        turn.decode.as_secs_f64() * 1000.0
    );
    println!("token_ids={:?}", turn.tokens);
}
