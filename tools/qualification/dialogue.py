"""Standalone 16-turn recall and tool selection. Codex Desktop GPT-6 (gpt-6)."""
import argparse
import datetime
import hashlib
import json
from pathlib import Path

from bench import SGT, profile
from host import LocalServer, sha


def turns():
    yield "Remember the original parcel key HZ4772. Reply only with OK.", "OK"
    for i in range(1, 8):
        yield f"Separate shipment {i} goes to dock {30 + i}. Reply only with the dock number.", str(30 + i)
    yield "Which dock was for shipment 2? Reply only with its number.", "32"
    for i in range(8, 14):
        yield f"Separate shipment {i} goes to dock {30 + i}. Reply only with the dock number.", str(30 + i)
    yield "What was the original parcel key? Reply only with the key.", "HZ4772"


def recall(server, log):
    history = []
    for number, (question, expected) in enumerate(turns(), 1):
        history.append(dict(role="user", content=question))
        stream = number % 2 == 0
        result = server.request(dict(messages=history, max_tokens=512, temperature=0, stream=stream))
        choice, = result["choices"]
        text = choice["message"].get("content") or ""
        valid = (choice["finish_reason"] == "stop" and not choice["message"].get("tool_calls")
                 and text.strip() == expected)
        clock = result["timings"]
        log("recall", turn=number, stream=stream, passed=valid,
            visible_sha256=hashlib.sha256(text.encode()).hexdigest(),
            input_tokens=result["usage"]["prompt_tokens"], output_tokens=result["usage"]["completion_tokens"],
            cached=clock["cache_n"], offered=clock.get("drafts_offered", 0),
            accepted=clock.get("drafts_accepted", 0))
        if not valid:
            raise RuntimeError(f"recall mismatch at turn {number}")
        history.append(dict(role="assistant", content=text))


def tool_choice(server, stream):
    # Keep the country lookup second. The original benchmark expects the first tool.
    tools = []
    for field in ("city", "country"):
        tools.append(dict(type="function", function=dict(
            name=field + "_code", description="Find the private shipping code for a " + field,
            parameters=dict(type="object", properties={field: dict(type="string")},
                            required=[field], additionalProperties=False))))
    task = ("Look up the private shipping code for the country Canada. Use the appropriate tool once. "
            "After receiving the result, reply with only the exact code.")
    messages = [dict(role="user", content=task)]
    body = dict(messages=messages, tools=tools, tool_choice="auto", max_tokens=512,
                temperature=0, stream=stream)
    choice, = server.request(body)["choices"]
    message = choice["message"]
    call, = message["tool_calls"]
    if (choice["finish_reason"] != "tool_calls" or call["type"] != "function" or not call["id"]
            or call["function"]["name"] != "country_code"
            or json.loads(call["function"]["arguments"]) != {"country": "Canada"}):
        raise RuntimeError("incorrect selection or arguments")
    messages.extend([message, dict(role="tool", tool_call_id=call["id"], content="MZ439")])
    final, = server.request(body)["choices"]
    if (final["finish_reason"] != "stop" or final["message"].get("tool_calls")
            or (final["message"].get("content") or "").strip() != "MZ439"):
        raise RuntimeError("incorrect follow-up")


def run(args):
    data = json.loads(args.config.read_text(encoding="utf-8-sig"))
    cfg = data[args.model]
    server = Path(data["server"]).resolve(strict=True)
    engine, argv = profile(data, args.model, 4096, args.draft, args.kv)
    directory = args.out.resolve()
    directory.mkdir(parents=True)
    with (directory / "dialogue.jsonl").open("x", encoding="utf8") as stream:
        def log(event, **details):
            stamp = datetime.datetime.now(SGT).isoformat(timespec="milliseconds")
            print(json.dumps(dict(event=event, sgt=stamp, **details), allow_nan=False),
                  file=stream, flush=True)

        log("start", model=args.model, weights=Path(cfg["model"]).name, kv=args.kv, draft=args.draft,
            server_sha256=sha(server), engine_sha256=sha(engine),
            draft_sha256=sha(cfg["draft"]) if args.draft else None)
        with LocalServer(server, engine, argv, directory, cfg["min_commit_mib"], data["gpu"]) as live:
            launch = live.request(route="/v1/status", ready=True)["launch"]
            if launch.get("effective_kv_source") != "strata_info" or launch.get("effective_kv") != args.kv:
                raise RuntimeError("KV unavailable or unconfirmed")
            log("ready", gpu=live.gpu, kv=launch["effective_kv"], swa=launch.get("effective_kv_swa"))
            recall(live, log)
            for streaming in (False, True):
                tool_choice(live, streaming)
                log("country_code", stream=streaming, passed=True)
        log("complete", minimum_commit_mib=live.minimum)
    print("PASS", args.model, args.kv, "16-turn recall and country selection over JSON and SSE")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    parser.add_argument("model", choices=("qwen4", "muse"))
    parser.add_argument("out", type=Path)
    parser.add_argument("--kv", required=True)
    parser.add_argument("--draft", action="store_true")
    run(parser.parse_args())
