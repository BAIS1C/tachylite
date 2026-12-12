use std::{path::Path, time::Instant};
use tachylite_portable::CpuSession;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let [_, model, input, limit, stop, runs]: [String; 6] = std::env::args()
        .collect::<Vec<_>>()
        .try_into()
        .map_err(|_| "usage: gguf_tokens MODEL.gguf INPUT_IDS MAX_NEW STOP_ID RUNS")?;
    let ids = std::fs::read_to_string(input)?
        .split_ascii_whitespace()
        .map(str::parse)
        .collect::<Result<Vec<_>, _>>()?;
    let start = Instant::now();
    let mut session = CpuSession::load(Path::new(&model))?;
    let limit = limit.parse()?;
    let stop = stop.parse()?;
    let runs: usize = runs.parse()?;
    if runs == 0 {
        return Err("RUNS must be positive".into());
    }
    println!(
        "backend=cpu architecture={} model_load_ms={:.3}",
        session.architecture(),
        start.elapsed().as_secs_f64() * 1000.0
    );
    for run in 1..=runs {
        let turn = session.generate(&ids, limit, &[stop])?;
        println!(
            "run={run} prompt_tokens={} output_tokens={} prefill_ms={:.3} first_token_ms={:.3} decode_ms={:.3}",
            ids.len(),
            turn.tokens.len(),
            turn.prefill.as_secs_f64() * 1000.0,
            turn.first_token.as_secs_f64() * 1000.0,
            turn.decode.as_secs_f64() * 1000.0
        );
        println!("token_ids={:?}", turn.tokens);
    }
    Ok(())
}
