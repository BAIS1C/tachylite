"""Audit balanced private graph comparisons using the retained launch and turn records."""
import argparse
import json
import math
from pathlib import Path
from statistics import median


def require(ok, message):
    if not ok:
        raise ValueError(message)


def audit(records, model):
    runs = [r for r in records if r["event"] == "median"]
    require(records[-1]["event"] == "summary", "unfinished log")
    require([r["run"] for r in runs] == [0, 1, 2, 3], "expected four complete launches")
    require("".join(r["mode"] for r in runs) in ("0110", "1001"), "expected balanced order")
    require(all(r["config"] == runs[0]["config"] for r in runs), "engine configuration changed")
    speeds = {"0": [], "1": []}
    previous = None
    total = 0
    for run in runs:
        enabled = run["mode"] == "1"
        if model == "qwen4":
            c = run["counters"]
            require(c["graph"] == int(enabled) and c["attempts"] > 0 and c["failed"] == 0
                    and c["target"] > 0 and c["draft_other"] == 0
                    and (c["draft"], c["eager"]) == ((c["attempts"], 0) if enabled
                                                        else (0, c["attempts"])),
                    "unconfirmed Qwen4 drafter mode")
        elif model == "muse":
            c = run["counts"]
            require(c["enabled"] == int(enabled) and c["launch_failed"] == 0
                    and c["conditional"] > 0 and c["attempts"] > 0,
                    "missing Muse graph evidence")
            if enabled:
                require(c["started"] == c["attempts"] and not c["declined"] and c["launches"] > 0,
                        "capture not confirmed")
            else:
                require(c["attempts"] == c["declined"] and c["started"] == c["launches"] == 0
                        and c["direct_width1"] > 0, "residual graph replay")
        else:
            raise ValueError("unknown model")
        turns = [r for r in records if r["event"] == "turn" and r["run"] == run["run"]]
        hashes = [(t["warmup"], t["token_sha256"]) for t in turns]
        require(previous is None or previous == hashes, "token IDs differ at a corresponding turn")
        previous = hashes
        steady = [t["engine_tps"] for t in turns if not t["warmup"]]
        require(len(steady) == run["turns"] >= 5 and len(steady) < len(turns), "insufficient turns")
        require(all(math.isfinite(x) and x > 0 for x in steady), "invalid speed")
        require(math.isclose(median(steady), run["engine_tps"]), "median disagreement")
        total += len(steady)
        speeds[run["mode"]].append(median(steady))
    off, on = map(median, [speeds["0"], speeds["1"]])
    return dict(model=model, matched_timed_turns=total, eager_tps=off, replay_tps=on,
                change_pct=(on / off - 1) * 100, launch_medians=speeds,
                scope="drafter only, target graphs active" if model == "qwen4" else "Muse engine")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=["muse", "qwen4"])
    parser.add_argument("log", type=Path)
    args = parser.parse_args()
    print(json.dumps(audit([json.loads(line) for line in
                           args.log.read_text(encoding="utf8").splitlines()], args.model), indent=2))
