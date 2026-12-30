"""Offline Tundra GGUF checks. Codex Desktop GPT-6 (gpt-6)."""
import argparse
import datetime as dt
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
PIN = "e5d89473018c48b8d47407c4d8815824da9cb67a"
GLIMMER = "engine/src/glimmer"
WEIGHTS = f"{GLIMMER}/sm86/glimmer/weights"
FILES = (
    "LICENSE", "NOTICE", "THIRD_PARTY_LICENSES.md", f"{GLIMMER}/sm86/LICENSE",
    "engine/include/strata/artifact/gguf_reader.hpp",
    "engine/include/strata/artifact/gguf_split.hpp",
    "engine/include/strata/artifact/model_family.hpp",
    "engine/include/strata/core/geometry.hpp",
    "engine/include/strata/core/geometry_checks.hpp",
    "engine/include/strata/core/geometries/q4_lite.hpp",
    f"{GLIMMER}/glimmer_gguf.hpp",
    f"{WEIGHTS}/gguf.cpp", f"{WEIGHTS}/weights.hpp", f"{WEIGHTS}/layout.hpp",
)


def create(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as output:
        output.write(data)


def extract(repo, out, env):
    # Read only the immutable Git objects. Ignore the donor's checked-out files.
    hashes = {}
    for name in FILES:
        data = subprocess.check_output(
            ["git", "--no-replace-objects", "-C", repo, "cat-file", "blob", f"{PIN}:{name}"],
            env=env, timeout=30,
        )
        create(out / name, data)
        hashes[name] = hashlib.sha256(data).hexdigest()
    return hashes


def compile_probe(out, env):
    # Match the include override selected by cmake/strata_geometry.cmake.
    create(out / "selected/strata/core/geometry_selected.hpp",
           b'#include "strata/core/geometries/q4_lite.hpp"\n')
    includes = ("selected", "engine/include", GLIMMER, WEIGHTS)
    sources = ("probe.cpp", f"{WEIGHTS}/gguf.cpp")
    windows = os.name == "nt"
    compiler = env.get("CXX") or ("cl" if windows else "c++")
    exe = out / ("probe.exe" if windows else "probe")
    if windows:
        cmd = [compiler, "/nologo", "/MD", "/EHsc", "/std:c++20", "/utf-8", "/O1",
               "/DSTRATA_WITH_LOOP=1", "/DGLIMMER_GGUF", *("/I" + s for s in includes),
               *sources, "/Fe:" + exe.name]
    else:
        cmd = [compiler, "-std=c++20", "-O1", "-DSTRATA_WITH_LOOP=1", "-DGLIMMER_GGUF",
               *("-I" + s for s in includes), *sources, "-o", exe.name]
    subprocess.run(cmd, cwd=out, env=env, timeout=300, check=True)
    return exe


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key, text in (
        ("tundra", "Local Git repository containing Tundra v0.2.1"),
        ("qwen", "Qwen4 UD-IQ4_XS first shard, with the second shard alongside"),
        ("muse", "Muse-Glimmer 1.5 30B GSQ-RCO IQ3_XXS GGUF"),
        ("draft", "Muse INT4-Q4_K GGUF with BF16 selectors"),
        ("out", "New private directory for source, host executable and evidence"),
    ):
        parser.add_argument("--" + key, required=True, type=Path, help=text)
    args = parser.parse_args()
    repo = args.tundra.resolve(strict=True)
    inputs = [path.resolve(strict=True) for path in (args.qwen, args.muse, args.draft)]
    for path in inputs:
        with path.open("rb") as f:
            if f.read(4) != b"GGUF":
                parser.error(f"Expected a GGUF file at {path}")
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="-1", GIT_NO_LAZY_FETCH="1",
               GIT_TERMINAL_PROMPT="0", OMP_NUM_THREADS="1", TEMP=str(out),
               TMP=str(out), TMPDIR=str(out))
    hashes = extract(repo, out, env)
    source = (HERE / "probe.cpp").read_bytes()
    create(out / "probe.cpp", source)
    exe = compile_probe(out, env)
    result = subprocess.run([exe, *inputs], cwd=out, env=env, timeout=180,
                            stdout=subprocess.PIPE, text=True, errors="replace")
    print(result.stdout, end="")
    result.check_returncode()
    report = {
        "author": "Codex Desktop GPT-6 (gpt-6)",
        "sgt": dt.datetime.now(dt.timezone(dt.timedelta(hours=8))).isoformat(timespec="seconds"),
        "scope": "CPU-only GGUF checks. No CUDA execution or HTTP chat.",
        "tundra_commit": PIN,
        "source_sha256": hashes,
        "probe_sha256": hashlib.sha256(source).hexdigest(),
        "host_executable_sha256": hashlib.sha256(exe.read_bytes()).hexdigest(),
        "qwen4_q4_lite": "geometry and tensor spans passed",
        "muse_standard": "headers and selected tensor spans passed",
        "muse_sm86_target": "accepted by GGUF loader",
        "muse_sm86_draft": "rejected as expected, selector_hidden requires Q4_K",
        "output": result.stdout.splitlines(),
    }
    create(out / "result.json", (json.dumps(report, indent=2) + "\n").encode())


if __name__ == "__main__":
    try:
        main()
    except (OSError, subprocess.SubprocessError) as exc:
        sys.exit(str(exc))
