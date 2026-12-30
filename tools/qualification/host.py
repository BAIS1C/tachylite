"""Local supervision for single-device Tachylite measurements. Python 3.11+, psutil."""
import ctypes
import hashlib
import http.client
import json
import os
from pathlib import Path
import secrets
import socket
import subprocess
import threading
import time

import psutil


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def smi(fields):
    result = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=" + fields, "--format=csv,noheader,nounits"],
        timeout=15, text=True,
    ).strip().splitlines()
    if len(result) != 1:
        raise RuntimeError("select a single physical NVIDIA GPU for this suite")
    return [part.strip() for part in result[0].split(",")]


def available():
    if os.name != "nt":
        raise RuntimeError("Windows commit guard required for this runner")
    # MEMORYSTATUSEX, bytes available to this process, distinct from free RAM.
    status = (ctypes.c_uint64 * 8)()
    status[0] = ctypes.sizeof(status)
    if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
        raise ctypes.WinError()
    return status[4] >> 20, status[2] >> 20


def stop_tree(process):
    if not process.is_running():
        return
    children = process.children(recursive=True)
    for child in reversed(children + [process]):
        try:
            child.terminate()
        except psutil.NoSuchProcess:
            pass
    _, live = psutil.wait_procs(children + [process], timeout=10)
    if live:
        raise RuntimeError("test child did not retire")


class LocalServer:
    def __init__(self, server, engine, argv, output, min_commit, gpu_name):
        self.server, self.engine, self.argv = server, engine, argv
        self.directory, self.min_commit = output, min_commit
        self.gpu_name = gpu_name
        self.key = secrets.token_hex(32)
        self.finished = threading.Event()
        self.error = None
        self.samples = []

    def _watch(self):
        try:
            psutil.cpu_percent()
            while not self.finished.wait(.25):
                commit, ram = available()
                self.minimum = min(self.minimum, commit)
                if commit < 6144 or ram < 2048:
                    raise RuntimeError("test stopped at Windows memory floor")
                if len(self.samples) == 0 or time.monotonic() - self.samples[-1][0] >= .75:
                    self.samples.append((time.monotonic(), int(smi("memory.used")[0]), psutil.cpu_percent()))
        except Exception as error:
            self.error = error
            stop_tree(self.process)

    def request(self, body=None, route="/v1/chat/completions", *, ready=False):
        if self.error:
            raise self.error
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=3 if ready else 310)
        headers = {"Authorization": "Bearer " + self.key, "Content-Type": "application/json"}
        if ready:
            headers["X-Tachylite-Evidence"] = "1"
        try:
            conn.request("POST" if body is not None else "GET", route,
                         None if body is None else json.dumps(body), headers)
            response = conn.getresponse()
            if response.status != 200:
                if ready and response.status == 503:
                    return {}
                raise RuntimeError(f"HTTP {response.status} on {route}")
            if body and body.get("stream"):
                return read_stream(response)
            return json.load(response)
        finally:
            conn.close()

    def __enter__(self):
        name, driver, capacity, used, uuid = smi("name,driver_version,memory.total,memory.used,uuid")
        if self.gpu_name != name:
            raise RuntimeError("GPU does not match selected profile")
        self.minimum, ram = available()
        if self.minimum < self.min_commit or ram < 8192:
            raise RuntimeError(f"insufficient headroom ({self.minimum} MiB free commit, {ram} MiB RAM)")
        self.gpu = dict(name=name, driver=driver, capacity_mib=int(capacity), before_mib=int(used))
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            self.port = sock.getsockname()[1]
        env = {k: v for k, v in os.environ.items()
               if not k.startswith(("STRATA_", "GLIMMER_", "TACHYLITE_"))}
        env.update(CUDA_VISIBLE_DEVICES=uuid, CUDA_MODULE_LOADING="LAZY",
                   TEMP=str(self.directory), TMP=str(self.directory))
        start = time.monotonic()
        command = [self.server, "--host", "127.0.0.1", "--port", str(self.port),
                   *self.argv, "--api-key", self.key]
        self.process = psutil.Popen(command, cwd=self.directory, env=env,
                                    stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL)
        self.watch = threading.Thread(target=self._watch, daemon=True)
        self.watch.start()
        try:
            while time.monotonic() - start < 300:
                if self.process.poll() is not None:
                    raise RuntimeError("server exited during load")
                try:
                    state = self.request(route="/v1/status", ready=True)
                    if state.get("loaded"):
                        break
                    if state.get("state") == "retired":
                        raise RuntimeError("server retired during load")
                except (ConnectionError, TimeoutError):
                    pass
                time.sleep(.25)
            else:
                raise RuntimeError("server readiness deadline")
            self.request(route="/health")
            self.load_s = time.monotonic() - start
            child, = [p for p in self.process.children(recursive=True)
                      if self.engine.samefile(p.exe())]
            if not any(Path(m.path).name.lower() == "nvcuda.dll" for m in child.memory_maps()):
                raise RuntimeError("CUDA module missing from engine")
            self.gpu["ready_mib"] = int(smi("memory.used")[0])
            return self
        except BaseException:
            self.__exit__(None, None, None)
            raise

    def __exit__(self, *exc):
        self.finished.set()
        self.watch.join(17)
        stop_tree(self.process)
        if self.error:
            raise self.error


def read_stream(lines):
    calls, pieces, final, done = [], [], None, False
    for line in lines:
        if not line.strip():
            continue
        if done or not line.startswith(b"data:"):
            raise ValueError("invalid stream sequence")
        data = line[5:].strip()
        if data == b"[DONE]":
            done = True
            continue
        if final is not None:
            raise ValueError("content after terminal frame")
        obj = json.loads(data)
        choice, = obj["choices"]
        delta = choice["delta"]
        pieces.append(delta.get("content", ""))
        for call in delta.get("tool_calls", []):
            if call.pop("index") != len(calls):
                raise ValueError("unexpected tool index")
            calls.append(call)
        if choice.get("finish_reason"):
            if delta:
                raise ValueError("data in terminal frame")
            final = obj
    if not final or not done:
        raise ValueError("incomplete SSE")
    msg = {"role": "assistant", "content": "".join(pieces)}
    if calls:
        msg["tool_calls"] = calls
    final["choices"][0]["message"] = msg
    return final
