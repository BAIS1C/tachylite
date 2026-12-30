use std::io::{self, BufRead, Write};
use std::thread;
use std::time::Duration;

fn main() -> io::Result<()> {
    let mode = std::env::args().nth(3).expect("synthetic mode");
    let mut stdout = io::BufWriter::new(io::stdout().lock());
    match mode.as_str() {
        "no_ready" | "partial_ready" => {
            if mode == "partial_ready" {
                write!(stdout, "READY max_ctx=8388608")?;
                stdout.flush()?;
            }
            stall();
            return Ok(());
        }
        "oversized_ready" => {
            write!(stdout, "{}", "x".repeat(70_000))?;
            stdout.flush()?;
            stall();
            return Ok(());
        }
        "info_flood" => {
            for _ in 0..300 {
                writeln!(stdout, "INFO startup")?;
            }
            stdout.flush()?;
            stall();
            return Ok(());
        }
        "no_stop" => writeln!(stdout, "READY max_ctx=8388608")?,
        _ => writeln!(stdout, "READY max_ctx=8388608 stop")?,
    }
    stdout.flush()?;
    if mode == "no_read" {
        stall();
        return Ok(());
    }

    let mut stops = 0;
    for command in io::stdin().lock().lines() {
        let command = command?;
        match command.as_str() {
            "GEN 4 -- 1" if mode == "malformed" => {
                writeln!(stdout, "T invalid\nT 999\nDONE 1 1 8 9 eos")?;
            }
            "GEN 4 -- 1" if mode == "duplicate" => {
                writeln!(stdout, "T 101\nDONE 1 1 2 3 eos\nDONE 1 1 8 9 eos")?;
            }
            "GEN 4 -- 1" if mode == "unknown_finish" => {
                writeln!(stdout, "DONE 0 1 2 3 unexpected")?
            }
            "GEN 4 -- 1" if mode == "partial_gen" => write!(stdout, "T 101")?,
            "GEN 4 -- 1" if mode == "progress_forever" => {
                for _ in 0..100 {
                    writeln!(stdout, "PP 1/1 2ms 500 tok/s")?;
                    stdout.flush()?;
                    thread::sleep(Duration::from_millis(40));
                }
            }
            "GEN 4 -- 1"
                if matches!(
                    mode.as_str(),
                    "cooperative_stop" | "no_stop" | "ignored_stop" | "racing_stop"
                ) => {}
            "GEN 4 -- 1" => writeln!(stdout, "T 101\nDONE 1 1 2 3 eos")?,
            "GEN 4 -- 2" if mode != "cooperative_stop" || stops == 1 => {
                writeln!(stdout, "T 202\nDONE 1 1 4 5 eos")?;
            }
            "STOP" if mode == "ignored_stop" => {}
            "STOP" if mode == "racing_stop" => {
                writeln!(stdout, "DONE 0 1 2 3 eos\nERR stale STOP reply")?
            }
            "STOP" => {
                stops += 1;
                writeln!(stdout, "DONE 0 1 2 3 stopped")?;
            }
            "VRAM" if mode == "late_vram" => {
                thread::sleep(Duration::from_millis(500));
                writeln!(stdout, "VRAM expert_slots=99")?;
            }
            "VRAM 2048 1" if mode == "wrong_scope" => writeln!(stdout, "VRAM cards=0:1024:2048")?,
            "VRAM 2048" if mode == "bare_vram" => writeln!(stdout, "VRAM")?,
            "QUIT" if mode == "ignore_quit" => stall(),
            "QUIT" if mode == "nonzero_quit" => std::process::exit(17),
            "QUIT" => break,
            _ => writeln!(stdout, "ERR unexpected command")?,
        }
        stdout.flush()?;
    }
    Ok(())
}

fn stall() {
    // Bound the synthetic process itself if the parent or test harness misbehaves.
    thread::sleep(Duration::from_secs(4));
}
