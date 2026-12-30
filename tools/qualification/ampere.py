"""Run the RTX 3090 kit with the four original GGUFs and Qwen4 drafter pack."""
import argparse
import datetime
import json
import os
from pathlib import Path
import subprocess
import sys

from host import available, sha, smi

HERE = Path(__file__).resolve().parent
FILES = {
    "qwen4": "Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf",
    "sibling": "Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf",
    "q_draft": "qwen4-35b-a3b-dflash2.q4_0.pack",
    "muse": "Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_XXS.gguf",
    "m_draft": "dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf",
}


def verify(folder):
    manifest = json.loads((HERE / "checksums.json").read_text(encoding="utf8"))
    for name, expected in manifest.items():
        if sha(HERE/name) != expected:
            raise ValueError(f"kit file failed integrity check: {name}")
    matches = {}
    for label, name in FILES.items():
        choices = list(folder.rglob(name))
        if len(choices) != 1:
            raise ValueError(f"expected exactly one {name} below the weights directory")
        matches[label] = choices[0]
    if matches["qwen4"].parent != matches["sibling"].parent:
        raise ValueError("keep both Qwen shards in the same directory")
    for label, digest in json.loads((HERE/"models.json").read_text(encoding="utf8")).items():
        if sha(matches[label]) != digest:
            raise ValueError(f"wrong file version: {matches[label].name}")
    return matches


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("models", type=Path, help="Directory holding the five local model files")
    parser.add_argument("--check", action="store_true", help="Check files and device only")
    parser.add_argument("--out", type=Path, default=HERE/"results")
    args = parser.parse_args()
    gpu = smi("name")[0]
    if gpu != "NVIDIA GeForce RTX 3090":
        raise RuntimeError("This particular profile requires one RTX 3090")
    files = verify(args.models.resolve(strict=True))
    print("Verified RTX 3090, kit and original weights.", flush=True)
    if args.check:
        return
    if available()[0] < 29200:
        raise RuntimeError("Allow at least 29,200 MiB of free Windows commit for the full suite")
    now = datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8)))
    out = args.out.resolve() / now.strftime("%Y%m%d-%H%M%S-SGT")
    out.mkdir(parents=True)
    direct = out / "direct"
    support = HERE / "support" / "terminal"
    python = [sys.executable, "-B"]
    subprocess.run([*python, support/"tools/qwen4_direct.py", "--gguf", files["qwen4"],
                    "--out", direct], check=True)
    config = dict(gpu=gpu, server=HERE/"tachylite-server.exe",
                  qwen4=dict(model=files["qwen4"], draft=files["q_draft"], engine=HERE/"strata.exe",
                             pack=direct/"pack", ranks=support/"data/qwen4_strp_ranks.bin",
                             vocab=support/"data/draft_vocab.bin", min_commit_mib=27500,
                             reserve_mib=4096),
                  muse=dict(model=files["muse"], draft=files["m_draft"],
                            engine=HERE/"strata-glimmer.exe", min_commit_mib=29200))
    with (out/"local.json").open("x", encoding="utf8") as stream:
        json.dump(config, stream, default=os.fspath)
    results = []
    for model, kv in [("qwen4", "int8"), ("muse", "q8_0")]:
        for draft in [True, False] if model == "qwen4" else [False, True]:
            run = out / (model + ("-draft" if draft else "-base"))
            print(run.name, flush=True)
            subprocess.run([*python, HERE/"bench.py", out/"local.json", model, run,
                            "--kv", kv, "--tokens", "512", *(["--draft"] if draft else [])], check=True)
            results.append(run)
    subprocess.run([*python, HERE/"report.py", out/"sheet", *results], check=True)
    print("Results in", out/"sheet")


if __name__ == "__main__":
    main()
