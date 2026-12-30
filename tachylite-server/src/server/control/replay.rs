//! A trace can verify ordering and reported outcomes, never placement or reclamation.
use super::{Operation, Outcome, Trace, Transition::*};

#[derive(Debug, PartialEq, Eq)]
pub(super) struct Summary {
    pub(super) last: Option<(u64, Operation, Outcome)>,
    pub(super) reaped: Option<bool>,
}

impl Trace {
    pub(super) fn replay(&self) -> Result<Summary, &'static str> {
        if self.version != 1 || self.dropped != 0 || self.events.len() > super::EVENT_LIMIT {
            return Err("unsupported or incomplete trace");
        }
        let epoch = self.events.front().ok_or("empty trace")?.epoch;
        let mut previous = 0;
        let mut ready = false;
        let mut retired = false;
        let mut reaped = None;
        let mut job = 0;
        let mut active = None;
        let mut running = false;
        let mut cancelling = false;
        let mut terminal = false;
        let mut last = None;
        for (index, event) in self.events.iter().enumerate() {
            if event.epoch != epoch
                || epoch == 0
                || event.sequence != index as u64 + 1
                || event.tick_us < previous
            {
                return Err("stale, missing or unordered event");
            }
            previous = event.tick_us;
            let t = event.transition;
            let key = event.job.zip(event.operation);
            if event.job.is_some() != event.operation.is_some() {
                return Err("partial job identity");
            }
            if index < 3 {
                if key.is_some() || t != [Requested, Admitted, Loading][index] {
                    return Err("invalid startup");
                }
                continue;
            }
            match t {
                Ready if key.is_none() && !ready && !retired => ready = true,
                Queued if ready && !retired && active.is_none() && event.job == Some(job + 1) => {
                    active = key;
                    job += 1;
                    running = false;
                    cancelling = false;
                    terminal = false;
                }
                Retired if key.is_none() && !retired => retired = true,
                Reaped | Residual if key.is_none() && retired && reaped.is_none() => {
                    reaped = Some(t == Reaped);
                }
                _ if key.is_none() || key != active => return Err("stale job"),
                Running if !retired && !running && !terminal => running = true,
                Cancelling if running && !terminal && !cancelling => cancelling = true,
                Terminal(outcome) if !terminal => {
                    if outcome == Outcome::Success && (!running || cancelling || retired) {
                        return Err("invalid success");
                    }
                    if outcome == Outcome::AppliedUnobserved
                        && (!running || event.operation != Some(Operation::Trim))
                    {
                        return Err("invalid trim acknowledgement");
                    }
                    terminal = true;
                    last = Some((job, event.operation.unwrap(), outcome));
                }
                Released if terminal => active = None,
                _ => return Err("invalid transition"),
            }
        }
        if active.is_some() || self.events.len() < 3 || !retired || reaped.is_none() {
            return Err("incomplete lifecycle");
        }
        Ok(Summary { last, reaped })
    }
}
