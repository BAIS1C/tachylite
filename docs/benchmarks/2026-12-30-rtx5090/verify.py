"""Replay this receipt offline. Codex Desktop GPT-6 (gpt-6), 2026-12-30 SGT."""
import csv
from io import StringIO
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parents[2] / "tools" / "qualification"))
import graph_check
import report


def check(value, message):
    if not value:
        raise ValueError(message)


def records(path):
    return [json.loads(line) for line in path.read_text(encoding="utf8").splitlines()]


def sheet(folder, names, draft_only=False):
    paths = [folder / name / "measurements.jsonl" for name in names]
    platform, rows = report.aggregate(paths, draft_only=draft_only)
    check(len(rows) == 6, "incomplete sheet")
    expected = (folder / "Tachylite.svg").read_text(encoding="utf8").rstrip("\n")
    check(report.render(platform, rows) == expected, "figure differs from records")
    table = StringIO()
    writer = csv.DictWriter(table, fieldnames=rows[0].keys())
    writer.writeheader()
    writer.writerows(rows)
    with (folder / "Tachylite.csv").open(encoding="utf8", newline="") as source:
        check(list(csv.reader(source)) == list(csv.reader(StringIO(table.getvalue()))),
              "CSV differs from records")
    print("PASS", platform[4], "tokens, six rows, SVG and CSV")


def paired(model):
    pairs = []
    for path in ("base", "draft"):
        log = ROOT / "paired512" / (model + "-" + path) / "measurements.jsonl"
        turns = {}
        for row in records(log):
            if row["event"] != "turn" or row["warmup"]:
                continue
            key = row["case"], row["index"]
            check(key not in turns, "duplicate turn")
            expected = 512 if model == "qwen4" else 511
            check(row["timed_tokens"] == expected and row["visible_chars"] > 0, "token accounting")
            check(abs(row["decode_tps"] - expected * 1000 / row["decode_ms"]) < 1e-7, "timing")
            if path == "base":
                check(row["accepted"] == row["offered"] == 0, "drafts on control")
            turns[key] = row
        pairs.append(turns)
    off, on = pairs
    check(len(off) == 15 and off.keys() == on.keys(), "unmatched workloads")
    for key in off:
        for field in ("prompt_hash", "temperature", "seed", "output_tokens", "input_tokens", "cached"):
            check(off[key][field] == on[key][field], f"{key} differs on {field}")
    same = sum(off[k]["output_hash"] == on[k]["output_hash"] for k in off)
    print(model, "matched visible text hashes", str(same) + "/15")
    check(same == {"muse": 0, "qwen4": 15}[model], "reported text agreement changed")
    graph = graph_check.audit(records(ROOT / (model + "-graph.jsonl")), model)
    check(graph["matched_timed_turns"] == 32, "graph coverage")
    print("PASS", graph["scope"], "32 timed turns, graph delta %.2f%%" % graph["change_pct"])


if __name__ == "__main__":
    sheet(ROOT / "paired512", ["qwen4-draft", "qwen4-base", "muse-draft", "muse-base"])
    sheet(ROOT, ["qwen4-draft", "muse-draft"], draft_only=True)
    for name in ("qwen4", "muse"):
        paired(name)
    check(len(list(report.read(ROOT / "tundra-muse" / "measurements.jsonl"))) == 3,
          "incomplete Tundra test")
    print("PASS Tundra Windows Muse, three tasks")
