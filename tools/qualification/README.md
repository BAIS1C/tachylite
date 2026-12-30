# Standalone Tachylite qualification

This directory tests the portable runtime described in the [runtime wiki](../../docs/wiki/modules/tachylite-runtime.md). Build the release server with `cargo build --locked --release -p tachylite-server --features portable`. Pin both the child revision and its compiled geometry. Keep weights, credentials, generated maps and binaries out of Git.

## Offline checks

Use Python 3.11 or later with psutil. Run `python -B tools/qualification/test_qualification.py` from the repository root. The tests check framing, missing comparisons, input alignment, incomplete runs and median calculations.

* [Strata protocol](strata_contract/README.md) compares stock Main and Muse wire fixtures. Strata 0.2.46 Main extends DONE. The pinned Main parser rejects this extension.
* [PhaseAttn Vulkan](phase_vulkan/README.md) compares CPU packing and small synthetic GPU operations. A passing attention probe alone cannot qualify a model.
* [Tundra](tundra_contract/) checks target geometry and draft compatibility. The standard Windows and optimized Linux loaders differ. A successful load of the target proves nothing about its drafter.

## Windows hardware run

Use one visible NVIDIA device, its matching driver and the selected Strata build's DLLs. Supply your own trusted binaries and original GGUFs. Make a private JSON file outside Git with absolute paths. The CUDA engine uses the sibling shards beside the first Qwen file. Prepare a fresh mapped pack on each machine with the pinned Strata `terminal/tools/qwen4_direct.py`. Use the real model and device names.

```json
{
  "server": "D:/lab/tachylite-server.exe",
  "gpu": "NVIDIA GeForce RTX 5090",
  "qwen4": {
    "model": "D:/lab/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf",
    "engine": "D:/lab/strata.exe",
    "pack": "D:/lab/direct/pack",
    "ranks": "D:/lab/qwen4_strp_ranks.bin",
    "draft": "D:/lab/qwen4-35b-a3b-dflash2.q4_0.pack",
    "vocab": "D:/lab/draft_vocab.bin",
    "reserve_mib": 4096,
    "min_commit_mib": 33500
  },
  "muse": {
    "model": "D:/lab/Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_XXS.gguf",
    "engine": "D:/lab/strata-glimmer.exe",
    "draft": "D:/lab/dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf",
    "min_commit_mib": 29200
  }
}
```

The sample commit thresholds are local starting estimates. Keep headroom for other applications. The Windows guard retires this run below 6144 MiB of available commit or 2048 MiB of free physical RAM. Run sequentially from this directory, on a quiet machine. Use new output directories for repeats.

```powershell
py -3 -B bench.py D:/lab/local.json qwen4 D:/lab/qd --draft --kv int8 --tokens 512
py -3 -B bench.py D:/lab/local.json qwen4 D:/lab/qb --kv int8 --tokens 512
py -3 -B bench.py D:/lab/local.json muse D:/lab/mb --kv q8_0 --tokens 512
py -3 -B bench.py D:/lab/local.json muse D:/lab/md --draft --kv q8_0 --tokens 512
py -3 -B report.py D:/lab/report D:/lab/qd D:/lab/qb D:/lab/md D:/lab/mb
```

A short Muse response budget can end in the reasoning channel. The runner fails an empty response. A full run first tests a synthetic typed tool call and its correlated result through JSON and SSE. The benchmark requests an identical output budget on every turn. It rejects early stops, unmatched inputs, missing draft activity and missing cache confirmation. It does not evaluate generated code. Do not compare runs under different CPU or device pressure.

Use `report.py --draft-only D:/lab/range D:/lab/qd D:/lab/md` to show absolute distributions without a speedup. The SVG and CSV use one warmup and at least five measured observations per row. The client wall time covers the complete HTTP request. Engine decode uses generated tokens divided by DONE decode time for Main and one fewer timed token for Muse. The time budget includes hidden channels and delimiters. Board usage is sampled across the whole card. The reported cache length is distinct from the actual prompt count.

For longer contexts specify `--context 40960 --fill 3641 --cases recall context`. The filler count controls repetition of a synthetic sentence. Record actual prompt tokens and cached prefix separately. The single reference lookup is a smoke check only.

## Graph evidence

`graph_check.py qwen4 qwen.jsonl` and `graph_check.py muse muse.jsonl` validate records from separately instrumented Strata measurement builds. Stock HTTP responses do not include capture counters. Each test alternates four launches in 0110 or 1001 order and requires the same configuration and matching token digests at every corresponding turn. The quoted figure is the median of the two per-launch medians for each mode. Qwen4 compares only the DFlash-2 drafter while target graphs stay enabled. Muse verifies no residual graph launches in the eager control. These measurements cannot be added to the server's DFlash speedup.

## Ampere kit

`ampere.py` is the entry point for a separately assembled local sm_86 package. It requires the same pinned support files, build and model manifests, hashes and matching weights. It never downloads weights. A successful cross-build needs a separate run on the RTX 3090 before quoting results.
