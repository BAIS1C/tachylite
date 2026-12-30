"""Offline Strata source and protocol checks. Codex Desktop GPT-6 (gpt-6)."""
import argparse
import datetime as dt
import hashlib
import json
import os
from pathlib import Path
import re
import string
import subprocess
import tempfile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
PINS = {
    "v0.2.42": "64056e7d70b1a39ab2a69bb5bb33896e881a7bfd",
    "v0.2.46": "d339af10f7739b49ffcf49349250d7aef39a45a3",
}
GLIMMER = "engine/src/glimmer/"
MAIN_FLAGS = """
    --serve --native --max-context --native-dense-gguf --ple-gguf --mmap-experts
    --expert-profile --expert-cache --prefill --spec --draft --draft-model
    --mtp-draft-vocab --suffix-draft --lookup-max-t --draft-tap --draft-fallback
    --draft-conf --pack --kv --vram-elastic --vram-reserve-mib
""".split()
EXE = ".exe" if os.name == "nt" else ""


def run(cwd, *args):
    output = subprocess.run(args, cwd=cwd, stdout=subprocess.PIPE, timeout=120, check=True)
    return output.stdout.decode("utf-8", errors="replace").replace("\r\n", "\n").strip()


def git(repo, *args):
    return subprocess.check_output(
        ["git", "--no-replace-objects", "-C", repo, *args], timeout=30,
        env={**os.environ, "GIT_NO_LAZY_FETCH": "1", "GIT_ALLOW_PROTOCOL": ""},
    )


def source(repo, commit, hashes):
    def read(name):
        data = git(repo, "cat-file", "blob", commit + ":" + name)
        hashes[name] = hashlib.sha256(data).hexdigest()
        return data
    return read


def create(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as destination:
        destination.write(data if isinstance(data, bytes) else data.encode())


def one(text, pattern):
    matches = re.findall(pattern, text, re.MULTILINE | re.DOTALL)
    if len(matches) != 1:
        raise ValueError(f"Expected exactly one match for {pattern}, got {len(matches)}")
    return matches[0]


def rust_probe(out, report):
    # Compile the real pure functions, excluding transport and its dependencies.
    commit = git(ROOT, "rev-parse", "--verify", "HEAD").decode().strip()
    report["tachylite"] = {"commit": commit, "files": {}}
    read = source(ROOT, commit, report["tachylite"]["files"])
    driver = read("tachylite-portable/src/strata.rs").decode()
    items = [
        "pub enum StrataDialect", "impl StrataDialect", "pub struct StrataReady",
        "pub struct StrataSampling", "pub struct StrataDone", "pub struct StrataLaunchSpec",
        "impl StrataLaunchSpec", "fn format_gen_command_for", "fn parse_ready_line_for",
        "fn parse_done_line_for", "fn next_done_field", "fn parse_u64", "fn parse_non_negative_f64",
    ]
    wire = "\n".join(one(driver, rf"^{item}\b.*?^}}") for item in items)
    create(out / "wire.rs", "#[derive(Debug, Clone, Copy, PartialEq, Eq)]\n" + wire)
    create(out / "probe.rs", (HERE / "probe.rs").read_bytes())
    exe = out / ("probe" + EXE)
    run(out, "rustc", "--edition=2024", "probe.rs", "-o", exe)
    report["gen"] = run(out, exe)
    return exe


def compile_cpp(directory, stem):
    exe = directory / (stem + EXE)
    if os.name == "nt":
        run(directory, "cl", "/nologo", "/EHsc", "/utf-8", "/std:c++20", "/UNDEBUG",
            "/I.", stem + ".cpp", "/Fe" + exe.name)
    else:
        run(directory, os.environ.get("CXX", "c++"), "-std=c++20", "-UNDEBUG", "-pthread",
            "-I.", stem + ".cpp", "-o", exe)
    return exe


def upstream_tests(directory, read, candidate):
    headers = ["glimmer_protocol.hpp", "glimmer_runtime_flags.hpp"]
    tests = [
        "engine/tests/glimmer_protocol_test.cpp", "engine/tests/glimmer_runtime_flags_test.cpp",
        GLIMMER + "tests/glimmer_protocol_tests.cpp",
    ]
    if candidate:
        headers.append("glimmer_slot_cache.hpp")
        path = "strata/program/telemetry_format.hpp"
        create(directory / path, read("engine/include/" + path))
        tests.append("engine/tests/program/telemetry_test.cpp")
    for header in headers:
        create(directory / header, read(GLIMMER + header))
    results = {}
    for path in tests:
        create(directory / Path(path).name, read(path))
        results[path] = run(directory, compile_cpp(directory, Path(path).stem))
        print("PASS", path)
    return results


def fixture(read, candidate, result):
    def text(path):
        return read(path).decode().replace("\r\n", "\n")

    main = text("engine/src/program/generate.cpp")
    muse = text(GLIMMER + "glimmer_main.cpp")
    cmake = text("engine/CMakeLists.txt")
    result["engine"] = one(cmake, r"project\(strata VERSION ([0-9.]+) ")
    for flag in MAIN_FLAGS:
        assert f'a == "{flag}"' in main, flag
    assert 'a == "--serve"' in muse
    assert main.index("context=%lld kv=%s kv_resident=%lld") < main.index('"READY %lld')
    assert muse.index("kv_global=%s kv_swa=%s") < muse.index('"READY %d')
    result["main_cli_tokens"] = MAIN_FLAGS

    # Build paths are source checks only. Never invoke build scripts or package managers.
    build = text("terminal/tools/hip/build_windows.bat")
    for option in ("STRATA_ENABLE_HIP=ON", "STRATA_ENABLE_CUDA=OFF", "STRATA_NATIVE_EXPERTS=ON",
                   "STRATA_PORTABLE=ON", "CMAKE_HIP_ARCHITECTURES="):
        assert "-D" + option in build, option
    targets = one(build, r'if not defined STRATA_HIP_ARCHS set "STRATA_HIP_ARCHS=([^"]+)"')
    result["windows_hip_targets"] = targets.split(";")
    assert "STRATA_BUILD_GLIMMER requires native NVIDIA CUDA" in cmake
    assert "STRATA_GLIMMER_HIP=1" in text(GLIMMER + "CMakeLists.txt")
    assert "STRATA_KV_FP8=1" in text("engine/cmake/strata_geometry.cmake")

    with_fp8, without_fp8 = re.findall(r'if \((o\.kv != "fp16".*?)\) \{', main)
    assert '"fp8"' in with_fp8 and '"fp8"' not in without_fp8
    template = string.Template((HERE / "fixture.cpp.in").read_text(encoding="utf-8"))
    return template.substitute(
        candidate=int(candidate), with_fp8=with_fp8, without_fp8=without_fp8,
        kv_enum=one(text(GLIMMER + "glimmer_engine.hpp"), r"enum class KvMode \{.*?\n\};"),
        parse_muse_kv=one(muse, r"bool parse_kv_mode\(.*?\n\}"),
        main_ready=one(main, r'std::printf\(("READY %lld[^"]*"),'),
        muse_ready=one(muse, r'std::printf\(("READY %d[^"]*"),'),
        main_done=one(main, r'std::printf\(("DONE %lld\b[^"]*"\s*"[^"]*"),'),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--v042", required=True, type=Path, help="Local Strata v0.2.42 git checkout")
    parser.add_argument("--v046", required=True, type=Path, help="Local Strata v0.2.46 git checkout")
    parser.add_argument("--out", type=Path, help="Parent for a new scratch directory (default system temp)")
    args = parser.parse_args()
    if not __debug__:
        parser.error("Run without -O. The fixtures require assertions.")
    donors = {"v0.2.42": args.v042, "v0.2.46": args.v046}
    for tag, repo in donors.items():
        if git(repo, "rev-parse", "--verify", PINS[tag] + "^{commit}").decode().strip() != PINS[tag]:
            raise ValueError(f"Missing {tag} commit {PINS[tag]}")

    parent = (args.out or Path(tempfile.gettempdir())).resolve()
    if parent.is_relative_to(ROOT) and not parent.is_relative_to(ROOT / "target"):
        parser.error("Keep donor sources outside the worktree or under its ignored target directory.")
    parent.mkdir(parents=True, exist_ok=True)
    out = Path(tempfile.mkdtemp(prefix="strata-contract-", dir=parent))
    print("Scratch directory", out, flush=True)
    os.environ.update(TEMP=str(out), TMP=str(out), TMPDIR=str(out))
    sgt = dt.timezone(dt.timedelta(hours=8))
    report = {
        "scope": "cpu_source_fixtures", "created": dt.datetime.now(sgt).isoformat(),
        "harness_author": "Codex Desktop GPT-6 (gpt-6)",
    }
    probe = rust_probe(out, report)
    for tag, repo in donors.items():
        result = report[tag] = {"commit": PINS[tag], "files": {}}
        read = source(repo, PINS[tag], result["files"])
        directory = out / tag
        directory.mkdir()
        candidate = tag == "v0.2.46"
        print(tag, PINS[tag])
        result["upstream_tests"] = upstream_tests(directory, read, candidate)
        create(directory / "fixture.cpp", fixture(read, candidate, result))
        exe = compile_cpp(directory, "fixture")
        result["lines"] = run(directory, exe, report["gen"]).splitlines()
        result["outcome"] = run(directory, probe, tag, *result["lines"])
        print(result["outcome"])
    create(out / "report.json", json.dumps(report, indent=2) + "\n")
    print("PASS 7 upstream CPU tests and 2 versioned protocol fixtures")


if __name__ == "__main__":
    main()
