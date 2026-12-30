"""Generate the long-prompt companion sheet. Codex Desktop GPT-6 (gpt-6)."""
import csv
from html import escape
import json
from pathlib import Path
from statistics import median
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parents[2] / "tools" / "qualification"))
import report


def load(folder):
    files = [folder / name / "measurements.jsonl" for name in ("long248-base", "long248-draft")]
    platform, rows = report.aggregate(files)
    row, = rows
    if row["case"] != "context" or row["model"] != "qwen4" or platform[4:6] != (256, 5):
        raise ValueError("expected five Qwen4 long turns per mode")
    pair = []
    for path in files:
        start, _, _, _, turns = next(report.read(path))
        if start["reserve_mib"] != 19000 or start["ctx_limit"] != 262144:
            raise ValueError("placement or context changed")
        for t in turns:
            if t["cached"] or not 248000 <= t["input_tokens"] < 248100 or t["temperature"] != 0:
                raise ValueError("unexpected prefix reuse, input size or sampling")
        pair.append(turns)
    if any(a["input_tokens"] != b["input_tokens"] for a, b in zip(*pair)):
        raise ValueError("prompt token mismatch")
    row["same_visible"] = sum(a["output_hash"] == b["output_hash"] for a, b in zip(*pair))
    for mode, turns in zip(("plain", "draft"), pair):
        row[mode + "_pp"] = median(t["input_tokens"] * 1000 / t["prompt_ms"] for t in turns)
        row[mode + "_prefill_s"] = median(t["prompt_ms"] for t in turns) / 1000
        row[mode + "_decode_s"] = median(t["decode_ms"] for t in turns) / 1000
    return platform, row


def render(platform, r):
    # Use the header and background from the matching short-prompt sheet.
    header, marker, _ = report.render(platform, [r]).partition('<text x="78" y="555"')
    if not marker:
        raise ValueError("report header changed")
    parts = [header]
    navy, blue, gray = "#102338", "#006da4", "#4a627b"

    def text(x, y, value, size=28, colour=navy, weight=500, end=False):
        align = "end" if end else "start"
        parts.append(f'<text x="{x}" y="{y}" font-family="Segoe UI,Arial,sans-serif" '
                     f'font-size="{size}" font-weight="{weight}" fill="{colour}" '
                     f'text-anchor="{align}">{escape(str(value))}</text>')

    def box(x, y, w, h, fill, radius=8):
        parts.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{radius}" fill="{fill}"/>')

    text(78, 509, "LONG PROMPT   /   DFLASH-2", 26, blue, 700)
    text(68, 679, f"{r['draft_tps']:.1f}", 164, "url(#ink)", 750)
    text(586, 677, "tok/s", 44, navy, 700, True)
    text(78, 748, "Qwen4-35B-A3B", 42, navy, 700)
    text(78, 802, "UD-IQ4_XS   /   INT8 cache", 30, gray)
    box(78, 864, 570, 2, "#bad7e9")
    text(78, 956, "248K", 62, blue, 700)
    text(367, 956, "0", 62, blue, 700)
    text(78, 1005, "Input tokens", 28, gray)
    text(367, 1005, "Cached tokens", 28, gray)
    text(78, 1185, "github.com/BAIS1C/tachylite", 29, blue, 650)
    text(78, 1236, f"{platform[-1]}  ·  SGT  ·  {platform[3][:12]}", 25, gray)
    box(704, 61, 1638, 1228, "url(#panel)", 46)
    text(768, 153, "Reading and answering a 248K prompt", 54, navy, 750)
    text(768, 219, f"{r['prompt_min']:,} to {r['prompt_max']:,} input tokens   /   256 generated tokens   /   Five timed turns per mode", 30, gray)
    text(775, 311, "MEASURE", 24, gray, 700)
    text(1918, 311, "NO DRAFT", 24, gray, 700, True)
    text(2266, 311, "DFLASH-2", 24, blue, 700, True)
    metrics = [("Decode", "tokens / second", "tps", ".1f"),
               ("Prompt processing", "tokens / second", "pp", ",.0f"),
               ("Time to process input", "seconds", "prefill_s", ".2f"),
               ("Time to generate", "seconds", "decode_s", ".2f"),
               ("Full HTTP request", "seconds", "http_s", ".2f"),
               ("Peak board memory", "GiB, sampled", "board_mib", ".2f")]
    for i, (label, unit, field, fmt) in enumerate(metrics):
        y = 332 + 123*i
        if not i:
            box(753, y, 1543, 122, "#e1f5ff", 20)
        else:
            box(772, y, 1500, 1, "#cfe0eb")
        text(778, y+53, label, 33, navy, 700)
        text(778, y+91, unit, 24, gray)
        a, b = [r[mode + "_" + field] / (1024 if field == "board_mib" else 1)
                for mode in ("plain", "draft")]
        box(1282, y+39, 357*a/max(a, b), 16, "#a1b5ca")
        box(1282, y+66, 357*b/max(a, b), 16, "url(#blue)")
        text(1918, y+76, format(a, fmt), 40, gray, 600, True)
        text(2266, y+76, format(b, fmt), 43, blue, 750, True)
    text(774, 1137, "Each row has its own scale. Times and rates are medians. Board memory includes other applications.", 25, gray)
    text(774, 1185, "Repeated filler followed by a prose request. One warmup per mode. Greedy decode includes internal tokens.", 25, gray)
    text(774, 1233, f"Visible text matched on {r['same_visible']} of 5 pairs. DFlash-2 accepted {r['accepted']:,} of {r['offered']:,} proposals. VRAM reserve was 19,000 MiB.", 25, gray)
    parts.append("</svg>\n")
    return "".join(parts)


if __name__ == "__main__":
    source, out = map(Path, sys.argv[1:])
    platform, row = load(source)
    image = render(platform, row)
    out.mkdir(parents=True)
    with (out / "Tachylite.svg").open("x", encoding="utf8", newline="\n") as f:
        f.write(image)
    with (out / "Tachylite.csv").open("x", encoding="utf8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=row.keys())
        writer.writeheader()
        writer.writerow(row)
    print(json.dumps(row, indent=2))
