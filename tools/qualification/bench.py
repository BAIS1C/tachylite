"""Repeatable Windows CUDA benchmarks for the standalone Tachylite server."""
import argparse
import datetime
import hashlib
import json
from pathlib import Path
import statistics
import time

from host import LocalServer, sha, smi

SGT = datetime.timezone(datetime.timedelta(hours=8))
PROMPTS = {
    "prose": "Write a detailed 800-word practical guide to growing culinary herbs on a balcony. Start with a paragraph about drainage.",
    "code": "Write a complete Python library for an LRU cache with time based expiration, thread safety, detailed comments, examples and unit tests. Begin with Python code.",
    "sample": "Write a 900-word travel story about a train trip through mountain villages. Begin on the train. Use dialogue and sensory detail.",
}
NEEDLE = "The delivery reference for the blue container is VTK-58341."
QUESTION = "What is the delivery reference for the blue container? Reply only with the reference."
# Fixed token-friendly text, with the actual prompt count always taken from the API.
FILLER = " The shipment arrived at the station on time."


def profile(data, name, context, draft, kv):
    cfg = data[name]
    model, engine = Path(cfg["model"]).resolve(strict=True), Path(cfg["engine"]).resolve(strict=True)
    argv = ["--model", str(model), "--ctx-size", str(context), "--batch-size", "256",
            "--ple-io", "direct", "--strata-bin", str(engine),
            "--strata-dialect", "v0.2.42-" + ("main" if name == "qwen4" else "muse")]
    if name == "qwen4":
        argv.extend(["--strata-pack", str(Path(cfg["pack"]).resolve(strict=True)),
                     "--strata-experts", "mmap", "--strata-expert-profile",
                     str(Path(cfg["ranks"]).resolve(strict=True)),
                     "--vram-reserve-mib", str(cfg["reserve_mib"])])
    if draft:
        argv.extend(["--draft-mode", "dflash2", "--strata-draft",
                     str(Path(cfg["draft"]).resolve(strict=True))])
        if name == "qwen4":
            argv.extend(["--strata-draft-vocab", str(Path(cfg["vocab"]).resolve(strict=True))])
    if kv != "default":
        argv.extend(["--strata-kv", kv])
    return engine, argv


def verify_tools(server, stream):
    definitions = []
    for name, prop in (("city_code", "city"), ("country_code", "country")):
        definitions.append(dict(type="function", function=dict(
            name=name, description="Look up the private code for a " + prop,
            parameters=dict(type="object", properties={prop: dict(type="string")},
                            required=[prop], additionalProperties=False))))
    task = ('Use the appropriate tool once to get the private city code. '
            'The city argument must be exactly "Tokyo". After the result reply with only the exact code.')
    messages = [dict(role="user", content=task)]
    body = dict(temperature=0, max_tokens=512, stream=stream, messages=messages,
                tools=definitions, tool_choice="auto")
    first = server.request(body)["choices"][0]
    assistant = first["message"]
    call, = assistant["tool_calls"]
    fn = call["function"]
    if (first["finish_reason"] != "tool_calls" or call["type"] != "function" or not call["id"]
            or fn["name"] != "city_code" or json.loads(fn["arguments"]) != {"city": "Tokyo"}):
        raise RuntimeError("wrong tool selection or arguments for synthetic Tokyo probe")
    messages.extend([assistant, dict(role="tool", tool_call_id=call["id"], content="TYO73")])
    reply = server.request(body)["choices"][0]
    if (reply["finish_reason"] != "stop" or reply["message"].get("tool_calls")
            or (reply["message"]["content"] or "").strip() != "TYO73"):
        raise RuntimeError("wrong correlated result")


def prompt(case, repetition, fill):
    # The salt changes early in the user turn so repeated prompts cannot look like fresh prefill.
    tag = f"Trial {repetition + 7}. "
    if case == "recall":
        return tag + NEEDLE + FILLER * fill + "\n" + QUESTION
    if case == "context":
        return tag + NEEDLE + FILLER * fill + "\n" + PROMPTS["prose"]
    return tag + PROMPTS[case]


def measure(server, name, case, index, budget, fill):
    query = prompt(case, index, fill)
    body = dict(messages=[dict(role="user", content=query)], max_tokens=budget,
                temperature=0.7 if case == "sample" else 0.0)
    if case == "sample":
        body.update(seed=4200 + index, top_p=0.9)
    start = time.perf_counter()
    result = server.request(body)
    elapsed = time.perf_counter() - start
    choice, = result["choices"]
    text = choice["message"]["content"] or ""
    usage, clocks = result["usage"], result["timings"]
    count, inputs = usage["completion_tokens"], usage["prompt_tokens"]
    if (not text.strip() or choice["finish_reason"] not in ("length", "stop")
            or any(t in text for t in ("<think>", "<|", "<tool_call>", "\ufffd"))
            or not 0 < count <= budget or count != clocks["predicted_n"]
            or usage["total_tokens"] != inputs + count
            or not 0 <= clocks["cache_n"] <= inputs or not clocks["predicted_ms"] > 0):
        raise RuntimeError(f"unusable completion on {case} at {index}, "
                           f"finish={choice['finish_reason']}, visible={len(text.strip())}, "
                           f"replacement={chr(65533) in text}, usage={usage}, timings={clocks}")
    if case == "recall" and text.strip() != "VTK-58341":
        raise RuntimeError("failed exact recall")
    if case != "recall" and count != budget:
        raise RuntimeError(f"early stop on {case} at {count} of {budget}")
    # Muse's timer starts after token one. Main's DONE timer covers the generation count.
    timed = count - int(name == "muse")
    offered, accepted = clocks.get("drafts_offered", 0), clocks.get("drafts_accepted", 0)
    if not 0 <= accepted <= offered:
        raise RuntimeError("invalid draft accounting")
    return dict(case=case, index=index, warmup=index < 0, temperature=body["temperature"],
                seed=body.get("seed"), input_tokens=inputs, cached=clocks["cache_n"],
                output_tokens=count, timed_tokens=timed, visible_chars=len(text),
                decode_ms=clocks["predicted_ms"], prompt_ms=clocks["prompt_ms"],
                decode_tps=timed * 1000 / clocks["predicted_ms"], http_s=elapsed,
                offered=offered, accepted=accepted,
                prompt_hash=hashlib.sha256(query.encode()).hexdigest(),
                output_hash=hashlib.sha256(text.encode()).hexdigest())


def run(args):
    data = json.loads(args.config.read_text(encoding="utf-8-sig"))
    cfg = data[args.model]
    server = Path(data["server"]).resolve(strict=True)
    engine, argv = profile(data, args.model, args.context, args.draft, args.kv)
    directory = args.out.resolve()
    directory.mkdir(parents=True)
    with (directory / "measurements.jsonl").open("x", encoding="utf8") as stream:
        def log(event, **details):
            stamp = datetime.datetime.now(SGT).isoformat(timespec="milliseconds")
            print(json.dumps(dict(event=event, sgt=stamp, **details), allow_nan=False),
                  file=stream, flush=True)
        log("start", schema=1, model=args.model, weights=Path(cfg["model"]).name,
            model_bytes=Path(cfg["model"]).stat().st_size, engine_sha256=sha(engine),
            server_sha256=sha(server), draft=args.draft, kv_requested=args.kv,
            draft_sha256=sha(cfg["draft"]) if args.draft else None, ctx_limit=args.context,
            repeats=args.repeat, tokens=args.tokens, reserve_mib=cfg.get("reserve_mib"))
        with LocalServer(server, engine, argv, directory, cfg["min_commit_mib"], data["gpu"]) as live:
            launch = live.request(route="/v1/status", ready=True)["launch"]
            log("ready", gpu=live.gpu, load_s=live.load_s, kv=launch.get("effective_kv"),
                kv_swa=launch.get("effective_kv_swa"), source=launch.get("effective_kv_source"))
            if args.kv not in ("default", "auto") and launch.get("effective_kv") != args.kv:
                raise RuntimeError("engine did not confirm requested KV")
            print(f"Ready after {live.load_s:.1f} s", flush=True)
            if not args.skip_tools:
                for stream_mode in (False, True):
                    verify_tools(live, stream_mode)
                    log("tool_pass", stream=stream_mode)
            for case in args.cases:
                rows = []
                for index in range(-1, args.repeat):
                    row = measure(live, args.model, case, index, args.tokens, args.fill)
                    log("turn", **row)
                    if index >= 0:
                        rows.append(row)
                offers = sum(r["offered"] for r in rows)
                accepts = sum(r["accepted"] for r in rows)
                if args.draft and case != "recall" and not (offers and accepts):
                    raise RuntimeError("drafting requested but no accepted proposals")
                median = statistics.median(r["decode_tps"] for r in rows)
                print(f"{case} {median:.2f} tok/s, {accepts}/{offers} drafts, "
                      f"{rows[-1]['input_tokens']} prompt tokens", flush=True)
            peak = max([live.gpu["ready_mib"], int(smi("memory.used")[0])]
                       + [sample[1] for sample in live.samples])
            load = [s[2] for s in live.samples]
        log("complete", board_peak_mib=peak, minimum_commit_mib=live.minimum,
            median_cpu_pct=statistics.median(load) if load else None)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    parser.add_argument("model", choices=["muse", "qwen4"])
    parser.add_argument("out", type=Path)
    parser.add_argument("--draft", action="store_true")
    parser.add_argument("--skip-tools", action="store_true")
    parser.add_argument("--kv", default="default")
    parser.add_argument("--context", type=int, default=4096)
    parser.add_argument("--repeat", type=int, default=5)
    parser.add_argument("--tokens", type=int, default=256)
    parser.add_argument("--fill", type=int, default=0)
    parser.add_argument("--cases", nargs="+", choices=[*PROMPTS, "recall", "context"], default=list(PROMPTS))
    opts = parser.parse_args()
    if not 1 <= opts.repeat <= 50 or not 32 <= opts.tokens <= 2048:
        parser.error("expected 1..50 repetitions and 32..2048 output tokens")
    if not 0 <= opts.fill <= 50000 or ({"context", "recall"} & set(opts.cases) and not opts.fill):
        parser.error("provide --fill 1..50000 for long context")
    run(opts)
