//! Bounded host-side transport for a single Strata child.

use std::io::{self, Read, Write};
use std::process::{Child, ChildStdin, ChildStdout, ExitStatus};
use std::sync::mpsc::{self, Receiver, RecvTimeoutError, SyncSender, TryRecvError};
use std::thread;
use std::time::{Duration, Instant};

use super::{MAX_FRAME_BYTES, StrataError, Transport};

pub(super) const POLL_INTERVAL: Duration = Duration::from_millis(15);
const READ_CHUNK_BYTES: usize = 8192;
const READ_QUEUE_SIZE: usize = 8;

struct WriteRequest {
    line: String,
    result: SyncSender<io::Result<()>>,
}

pub(super) struct PipeTransport {
    stdout: Receiver<io::Result<Vec<u8>>>,
    stdin: SyncSender<WriteRequest>,
    chunk: Vec<u8>,
    offset: usize,
    partial: Vec<u8>,
}

impl PipeTransport {
    pub(super) fn start(mut stdin: ChildStdin, mut stdout: ChildStdout) -> io::Result<Self> {
        let (chunks_tx, chunks_rx) = mpsc::sync_channel(READ_QUEUE_SIZE);
        let (writes_tx, writes_rx) = mpsc::sync_channel::<WriteRequest>(1);

        thread::Builder::new()
            .name("strata-stdout".into())
            .spawn(move || {
                let mut buffer = [0; READ_CHUNK_BYTES];
                loop {
                    let chunk = match stdout.read(&mut buffer) {
                        Ok(0) => break,
                        Ok(len) => Ok(buffer[..len].to_vec()),
                        Err(err) if err.kind() == io::ErrorKind::Interrupted => continue,
                        Err(err) => {
                            let _ = chunks_tx.send(Err(err));
                            break;
                        }
                    };
                    if chunks_tx.send(chunk).is_err() {
                        break;
                    }
                }
            })?;

        thread::Builder::new()
            .name("strata-stdin".into())
            .spawn(move || {
                while let Ok(request) = writes_rx.recv() {
                    let result = stdin
                        .write_all(request.line.as_bytes())
                        .and_then(|()| stdin.write_all(b"\n"))
                        .and_then(|()| stdin.flush());
                    let failed = result.is_err();
                    if request.result.send(result).is_err() || failed {
                        break;
                    }
                }
            })?;

        Ok(Self {
            stdout: chunks_rx,
            stdin: writes_tx,
            chunk: Vec::new(),
            offset: 0,
            partial: Vec::new(),
        })
    }
}

impl Transport for PipeTransport {
    fn read_frame(&mut self, until: Instant) -> Result<Option<String>, StrataError> {
        loop {
            if Instant::now() >= until {
                return Ok(None);
            }

            if self.offset == self.chunk.len() {
                let remaining = until.saturating_duration_since(Instant::now());
                match self.stdout.recv_timeout(remaining) {
                    Ok(chunk) => {
                        self.chunk = chunk?;
                        self.offset = 0;
                    }
                    Err(RecvTimeoutError::Timeout) => return Ok(None),
                    Err(RecvTimeoutError::Disconnected) => {
                        return Err(StrataError::Protocol("unexpected EOF from child".into()));
                    }
                }
            }

            let available = &self.chunk[self.offset..];
            let newline = available.iter().position(|&byte| byte == b'\n');
            let end = newline.unwrap_or(available.len());
            if self.partial.len() + end > MAX_FRAME_BYTES {
                return Err(StrataError::Protocol(
                    "incoming frame exceeds byte limit".into(),
                ));
            }
            self.partial.extend_from_slice(&available[..end]);
            self.offset += end;
            if newline.is_some() {
                self.offset += 1;
                let frame = String::from_utf8(std::mem::take(&mut self.partial))
                    .map_err(|_| StrataError::Protocol("child frame is not UTF-8".into()))?;
                return Ok(Some(frame));
            }
        }
    }

    fn write_line(
        &mut self,
        line: &str,
        until: Instant,
        should_cancel: &mut dyn FnMut() -> bool,
    ) -> Result<(), StrataError> {
        let (result_tx, result_rx) = mpsc::sync_channel(1);
        self.stdin
            .try_send(WriteRequest {
                line: line.to_owned(),
                result: result_tx,
            })
            .map_err(|_| StrataError::Protocol("child stdin writer unavailable".into()))?;

        loop {
            let remaining = until.saturating_duration_since(Instant::now());
            if remaining.is_zero() {
                return Err(StrataError::Timeout("command write"));
            }
            match result_rx.recv_timeout(remaining.min(POLL_INTERVAL)) {
                Ok(result) => return Ok(result?),
                Err(RecvTimeoutError::Timeout) if should_cancel() => {
                    return Err(StrataError::Cancelled);
                }
                Err(RecvTimeoutError::Timeout) => {}
                Err(RecvTimeoutError::Disconnected) => {
                    return Err(StrataError::Protocol("child stdin writer exited".into()));
                }
            }
        }
    }

    fn ensure_idle(&mut self) -> Result<(), StrataError> {
        if self.offset < self.chunk.len() || !self.partial.is_empty() {
            return Err(StrataError::Protocol(
                "bytes outside the current child response".into(),
            ));
        }
        match self.stdout.try_recv() {
            Ok(Ok(_)) => Err(StrataError::Protocol(
                "bytes outside the current child response".into(),
            )),
            Ok(Err(err)) => Err(err.into()),
            Err(TryRecvError::Empty) => Ok(()),
            Err(TryRecvError::Disconnected) => {
                Err(StrataError::Protocol("child stdout closed".into()))
            }
        }
    }
}

pub(super) fn poll_exit(child: &mut Child, until: Instant) -> io::Result<Option<ExitStatus>> {
    loop {
        if let Some(status) = child.try_wait()? {
            return Ok(Some(status));
        }
        let remaining = until.saturating_duration_since(Instant::now());
        if remaining.is_zero() {
            return Ok(None);
        }
        thread::sleep(remaining.min(POLL_INTERVAL));
    }
}
