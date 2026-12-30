"""Generate a 16:9 vector sheet and CSV only from complete matched Windows runs."""
import argparse
import csv
from html import escape
import json
import math
from pathlib import Path
from statistics import median

NAMES = {"qwen4": "Qwen4-35B-A3B", "muse": "Muse-Glimmer 1.5 30B"}
TASKS = {"code": "Python", "prose": "Prose", "sample": "Sampled chat", "context": "Long prompt"}


def read(path):
    rows = [json.loads(line) for line in path.read_text(encoding="utf8").splitlines()]
    start, ready, end = rows[0], rows[1], rows[-1]
    if (start["event"], ready["event"], end["event"]) != ("start", "ready", "complete"):
        raise ValueError("unfinished run")
    if start["repeats"] < 5 or start["schema"] != 1:
        raise ValueError("five measured turns per case required")
    if [r["stream"] for r in rows if r["event"] == "tool_pass"] != [False, True]:
        raise ValueError("JSON and SSE tool probes required")
    if (ready.get("source") != "strata_info" or not ready.get("kv")
            or start["kv_requested"] not in ("default", "auto", ready["kv"])):
        raise ValueError("unconfirmed KV format")
    start["kv"], start["kv_swa"] = ready["kv"], ready["kv_swa"]
    for task in TASKS:
        turns = [r for r in rows if r["event"] == "turn" and r["case"] == task]
        if not turns:
            continue
        if [r["index"] for r in turns] != list(range(-1, start["repeats"])):
            raise ValueError("missing or duplicate turn")
        if any(t["warmup"] != (t["index"] == -1) or t["output_tokens"] != start["tokens"]
               or not math.isfinite(t["decode_tps"]) or t["decode_tps"] <= 0 for t in turns):
            raise ValueError("invalid timed turn")
        yield start, ready["gpu"], end, task, turns[1:]


def aggregate(paths, *, draft_only=False):
    pairs = {}
    platform = None
    for path in paths:
        for start, gpu, end, task, turns in read(path):
            ident = (gpu["name"], gpu["driver"], gpu["capacity_mib"], start["server_sha256"],
                     start["tokens"], start["repeats"], start["sgt"][:10])
            if platform and platform != ident:
                raise ValueError("mixed hardware, software, dates or test counts")
            platform = ident
            key = (start["model"], task)
            group = pairs.setdefault(key, {})
            if start["draft"] in group:
                raise ValueError("duplicate test configuration")
            group[start["draft"]] = start, end, turns
    results = []
    for (model, task), runs in pairs.items():
        if set(runs) != ({True} if draft_only else {False, True}):
            raise ValueError("missing comparison")
        b, b_end, draft = runs[True]
        if draft_only:
            a, a_end, plain = b, {}, []
        else:
            a, a_end, plain = runs[False]
        if any(a[k] != b[k] for k in ("weights", "model_bytes", "engine_sha256", "kv_requested",
                                      "ctx_limit", "reserve_mib", "kv", "kv_swa")):
            raise ValueError("weight, binary, cache or placement request changed")
        for x, y in zip(plain, draft, strict=not draft_only):
            if any(x[k] != y[k] for k in ("input_tokens", "temperature", "prompt_hash", "seed")):
                raise ValueError("unmatched prompts")
        offers, accepts = (sum(t[k] for t in draft) for k in ("offered", "accepted"))
        if not 0 < accepts <= offers:
            raise ValueError("draft activity unconfirmed")
        off = [r["decode_tps"] for r in plain]
        on = [r["decode_tps"] for r in draft]
        quant = Path(a["weights"]).stem.removeprefix("Muse-Glimmer-1.5-30B-GSQ-RCO-")
        quant = quant.removeprefix("Qwen4-35B-A3B-").split("-00001")[0]
        results.append(dict(model=model, quant=quant, case=task, kv=a["kv"], swa=a["kv_swa"],
                            requested_kv=a["kv_requested"],
                            context_limit=a["ctx_limit"], prompt_min=min(r["input_tokens"] for r in draft),
                            prompt_max=max(r["input_tokens"] for r in draft),
                            plain_tps=median(off) if off else None, draft_tps=median(on),
                            change_pct=100*(median(on)/median(off)-1) if off else None,
                            plain_min=min(off, default=None), plain_max=max(off, default=None),
                            draft_min=min(on), draft_max=max(on),
                            accepted=accepts, offered=offers, plain_board_mib=a_end.get("board_peak_mib"),
                            draft_board_mib=b_end["board_peak_mib"], plain_cpu_pct=a_end.get("median_cpu_pct"),
                            draft_cpu_pct=b_end["median_cpu_pct"],
                            plain_http_s=median(t["http_s"] for t in plain) if plain else None,
                            draft_http_s=median(t["http_s"] for t in draft)))
    if not 1 <= len(results) <= 8:
        raise ValueError("expected one to eight comparisons")
    return platform, sorted(results, key=lambda r: -r["draft_tps"])


def render(platform, rows):
    gpu, driver, capacity, build, tokens, repeats, date = platform
    gpu = gpu.removeprefix("NVIDIA GeForce ")
    top = rows[0]
    single = top["plain_tps"] is None
    peak = max(max(r["draft_tps"], r["plain_tps"] or 0) for r in rows)
    parts = ['''<svg xmlns="http://www.w3.org/2000/svg" width="2400" height="1350" viewBox="0 0 2400 1350">
<defs>
<linearGradient id="sky" x2="95%" y2="80%"><stop stop-color="#f8fcff"/><stop offset=".5" stop-color="#e6f2fc"/><stop offset="1" stop-color="#bfe8fa"/></linearGradient>
<linearGradient id="panel" x2="85%" y2="80%"><stop stop-color="#fff"/><stop offset="1" stop-color="#f1fbff"/></linearGradient>
<linearGradient id="ink"><stop stop-color="#0b2b48"/><stop offset="1" stop-color="#0076ac"/></linearGradient>
<linearGradient id="blue"><stop stop-color="#22b4ee"/><stop offset="1" stop-color="#00649c"/></linearGradient>
<filter id="shadow" x="-10%" y="-10%" width="120%" height="130%"><feDropShadow dy="22" stdDeviation="32" flood-color="#19547e" flood-opacity=".14"/></filter>
</defs><rect width="2400" height="1350" fill="url(#sky)"/>''']
    def label(x, y, value, size, color="#102338", weight=500, anchor="start", space=0):
        parts.append(f'<text x="{x}" y="{y}" font-family="Segoe UI,Arial,sans-serif" font-size="{size}" '
                     f'font-weight="{weight}" fill="{color}" text-anchor="{anchor}" '
                     f'letter-spacing="{space}">{escape(str(value))}</text>')
    def box(x, y, w, h, radius, color):
        parts.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{radius}" fill="{color}"/>')
    muted, blue = "#4a627b", "#006da4"
    for i in range(11):
        y = 92 + i * 126
        parts.append(f'<path d="M-10 {y} C430 {y-115} 1250 {y+288} 2450 {y-140}" '
                     'stroke="#379ed1" stroke-opacity=".16" stroke-width="2" fill="none"/>')
    parts.append('<path d="M76 86 L186 86 L165 109 L125 109 L80 184 L95 113 L58 113 Z" fill="url(#ink)"/>'
                 '<path d="M138 118 L159 118 L82 184 Z" fill="url(#blue)"/>')
    label(202, 150, "TACHYLITE", 70, weight=750, space=3)
    label(78, 225, "Standalone inference  /  Windows", 34, muted)
    label(78, 300, gpu, 42, blue, 750)
    label(78, 350, f"{capacity/1024:.1f} GiB reported   ·   Driver {driver}", 28, muted)
    label(78, 555, "FASTEST DFLASH-2 MEDIAN", 25, blue, 750, space=2)
    value = f"{top['draft_tps']:.1f}"
    label(67, 718, value, 158 if len(value) <= 5 else 135, "url(#ink)", 750, space=-6)
    label(590, 715, "tok/s", 43, weight=750, anchor="end")
    label(78, 793, NAMES[top["model"]], 39, weight=700)
    label(78, 843, f"{top['quant']}   /   {TASKS[top['case']]}", 30, muted)
    box(78, 900, 570, 2, 1, "#bad7e9")
    label(78, 986, str(tokens), 55, blue, 700)
    label(350, 986, str(repeats), 55, blue, 700)
    label(78, 1031, "Output tokens", 26, muted)
    label(350, 1031, "Timed runs", 26, muted)
    label(78, 1185, "github.com/BAIS1C/tachylite", 29, blue, 650)
    label(78, 1236, f"{date}  ·  SGT  ·  {build[:12]}", 25, muted)
    parts.append('<rect x="704" y="61" width="1638" height="1228" rx="46" fill="url(#panel)" filter="url(#shadow)"/>')
    label(759, 154, "DFlash-2 across workloads", 56, weight=750)
    label(759, 211, "Median engine decode speed in tokens per second", 30, muted)
    if not single:
        box(1670, 186, 40, 16, 8, "#a1b5ca")
        label(1722, 206, "No draft", 24, muted)
    box(1862, 186, 40, 16, 8, "url(#blue)")
    label(1915, 206, "DFlash-2", 24, blue, 650)
    for x, name, anchor in [(778,"MODEL  /  TASK","start"), (1292,"DECODE","start"),
                           (1745,"MIN" if single else "OFF","end"),
                           (1905,"MEDIAN" if single else "ON","end"),
                           (2096,"MAX" if single else "CHANGE","end"),
                           (2274,"ACCEPTED","end")]:
        label(x, 288, name, 22, muted, 700, anchor, 1)
    rowh = 808 / len(rows)
    for i, r in enumerate(rows):
        y = 312 + rowh*i
        mid = y + rowh/2
        if i == 0:
            box(750,y,1544,rowh-4,22,"#e1f5ff")
        else:
            box(770,y,1508,1,0,"#cfe0eb")
        label(778,mid-5,NAMES[r["model"]],31,weight=700)
        label(778,mid+31,f"{TASKS[r['case']]}   ·   {r['quant']}   ·   {r['kv']}",23,muted)
        if single:
            box(1292,mid-14,320*r["draft_tps"]/peak,26,13,"url(#blue)")
        else:
            box(1292,mid-22,320*r["plain_tps"]/peak,16,8,"#a1b5ca")
            box(1292,mid+3,320*r["draft_tps"]/peak,16,8,"url(#blue)")
        label(1745,mid+11,f"{r['draft_min'] if single else r['plain_tps']:.1f}",34,muted,600,"end")
        label(1905,mid+11,f"{r['draft_tps']:.1f}",39,blue,750,"end")
        if single:
            label(2096,mid+11,f"{r['draft_max']:.1f}",34,muted,600,"end")
        else:
            label(2096,mid+11,f"{r['change_pct']:+.1f}%",32,blue if r["change_pct"]>=0 else "#9c4526",700,"end")
        label(2274,mid+11,f"{100*r['accepted']/r['offered']:.1f}%",31,weight=650,anchor="end")
    low, high = min(r["prompt_min"] for r in rows), max(r["prompt_max"] for r in rows)
    label(774,1172,f"{low:,} to {high:,} input tokens   ·   One warmup per task   ·   Greedy except sampled chat (T=0.7)",25,muted)
    label(774,1217,"KV labels show the engine’s global format. Acceptance is the share of draft proposals accepted.",24,muted)
    label(774,1258,"JSON and streaming tool probes passed. Counts include internal tokens. Client timings in CSV.",24,muted)
    return "".join(parts) + "</svg>"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--draft-only", action="store_true", help="Only measured draft ranges, no gain claims")
    parser.add_argument("runs", type=Path, nargs="+")
    args = parser.parse_args()
    device, comparisons = aggregate([p / "measurements.jsonl" for p in args.runs], draft_only=args.draft_only)
    svg = render(device, comparisons)
    args.out.mkdir(parents=True)
    with (args.out / "Tachylite.svg").open("x", encoding="utf8") as f:
        f.write(svg)
    with (args.out / "Tachylite.csv").open("x", encoding="utf8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=comparisons[0].keys())
        writer.writeheader()
        writer.writerows(comparisons)
