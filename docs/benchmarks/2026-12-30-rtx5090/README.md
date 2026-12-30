# Tachylite on one RTX 5090

Codex Desktop GPT-6 (gpt-6), 30 December 2026 SGT
Vault-consulted: everywear/2026-12-30_tachylite_four_references_nvidia_amd_update_plan.md

## What to quote

[Short-prompt sheet](paired512/Tachylite.svg) · [Data and ranges](paired512/Tachylite.csv) · [248K sheet](paired248k/Tachylite.svg) · [Long-prompt data](paired248k/Tachylite.csv)

A single Windows RTX 5090 with driver 621.47 ran the standalone Tachylite HTTP server at `c54ff14` with Strata 0.2.42 (`64056e7`). Global KV precision was confirmed from the running engine. Qwen4 used UD-IQ4_XS and INT8. Muse used GSQ-RCO IQ3_XXS, Q8_0 and an FP16 sliding window. [Model file hashes](models.json) cover the two Qwen4 shards, Muse target and both companions. The replicas use local files and authenticated loopback HTTP.

| Model | Workload | Draft off, tok/s | DFlash-2, tok/s | Change |
| --- | --- | ---: | ---: | ---: |
| Qwen4-35B-A3B | Python | 307.6 | 539.3 | +75.4% |
| Qwen4-35B-A3B | Prose | 286.3 | 332.3 | +16.0% |
| Qwen4-35B-A3B | Sampled chat | 246.1 | 272.7 | +10.8% |
| Muse-Glimmer 1.5 30B | Python | 110.1 | 232.0 | +110.8% |
| Muse-Glimmer 1.5 30B | Prose | 104.0 | 139.5 | +34.1% |
| Muse-Glimmer 1.5 30B | Sampled chat | 45.7 | 91.2 | +99.4% |

Medians of five timed turns after one warmup per condition. Each short turn generated 512 tokens including internal tokens. Input lengths were 52 to 176, with a 4,096-token limit. Greedy except sampled chat at temperature 0.7, top-p 0.9 and seeds 4200 to 4204. Main times 512 tokens. Muse starts timing after the first and times 511. HTTP timings include processing and response delivery. Sampled board use includes other applications. The Qwen4 reserve was 4,096 MiB. We held the reserve and expert profile fixed within each pair. Different draft allocations can still change actual residency.

Paired visible text digests agreed on 15 of 15 Qwen4 turns and **0 of 15 Muse turns**, including greedy requests. The table measures throughput. It cannot establish quality, identical token sequences or general-purpose tool reliability. Sessions ran in blocks with baseline first on the short comparisons, without randomized crossover. Busy-host attempts and incomplete trials were excluded. The 256-token [earlier sheet](Tachylite.svg) uses a different server hash and displays absolute rates only. An early Muse control failed to return usable prose within 256 tokens.

## Filled contexts

In the matched 248K test, **drafting reduced Qwen4 decode by 11.4%**. Baseline reached 73.17 tok/s versus 64.84 with DFlash-2. Full HTTP time was 25.47 versus 26.17 seconds. Prompt processing alone took 21.46 versus 21.97 seconds. Visible text digests differed in all five pairs. Neither the short-prompt gains nor other engines' published numbers predict this result.

Use the Qwen4 command in the qualification guide with a 19,000 MiB reserve, `--context 262144 --fill 27549 --cases context --tokens 256 --repeat 5`, once with `--draft` and once without. This run tested the draft block first. Each request waited one second before starting its timer. The prompts contain repeated filler and a prose question. The service reported 248,011 to 248,012 input tokens and zero cached tokens on all ten timed requests. Whole-board peak samples were 23.60 GiB without drafting and 23.33 GiB with it. These include display and unrelated usage. The 19,000 MiB reserve changes expert placement relative to the short-prompt test.

Separate single-turn diagnostics recovered a fixed reference at [32,830](qwen4-32k/measurements.jsonl), [131,137](q128-b/measurements.jsonl) and [248,002](incomplete-recall-248k.jsonl) input tokens after warmup. The first two follow-on prose turns reused 18,240 and 111,272 tokens. The third series returned HTTP 429 after a prose warmup. Its log is explicitly marked incomplete and excluded from the paired comparison. Earlier low-headroom runs stopped at the Windows guard. It remained enabled throughout.

## Dialogue and tools

The paired short-prompt runs required automatic selection of a city lookup with an explicit Tokyo argument and a correlated result, through both JSON and SSE. An earlier ambiguous city prompt failed and was excluded. The separate [dialogue test](../../../tools/qualification/dialogue.py) alternates JSON and SSE over 16 turns. After all answers pass, it asks the model to select the second of two tools for a Canadian shipping code and return its result, once per transport. No external tools execute. One script per configuration, no generalized accuracy claim.

| Model | Global KV | No draft | DFlash-2 |
| --- | --- | --- | --- |
| Qwen4 | INT8 | [Pass](dialogue/q-int8.jsonl) | [Pass](dialogue/q-chat.jsonl) |
| Qwen4 | FP16 | [Turn 12 mismatch](dialogue/q-control.jsonl) | [Turn 12 mismatch](dialogue/q-fp16d.jsonl) |
| Muse | Q8_0 | [Pass](dialogue/m-q8.jsonl) | [Pass](dialogue/m-chat.jsonl) |
| Muse | FP16 | [Pass](dialogue/m-control.jsonl) | [Pass](dialogue/m-fp16d.jsonl) |

Both Qwen4 FP16 runs produced the same unexpected visible digest at the dock-number question. They stopped before the final key recall and country lookup. Neither is a pass. The test does not isolate a model, kernel or cache implementation cause. Re-run with `py -3 -B tools/qualification/dialogue.py local.json qwen4 target/recall-01 --kv int8 --draft` using the offline configuration, a fresh directory and the appropriate model and flags.

## CUDA Graphs

The [Qwen4](qwen4-graph.jsonl) and [Muse](muse-graph.jsonl) controls used separate, instrumented engine builds with FP16 KV and 128 generated tokens. Four launches ran in eager, replay, replay, eager order. Each used two warmups and eight timed turns. Compare the median of two launch medians for each mode. All 32 timed turns per model matched token digests by ordinal across launches. The logs omit paths and generated text.

* Qwen4 drafter replay raised 319.18 to 393.12 tok/s (+23.17%). Target graphs remained enabled.
* Muse engine replay raised 155.37 to 179.39 tok/s (+15.46%). Eager had no residual launches.

These are independent controls. Adding either percentage to a DFlash-2 result would double count work. Production HTTP does not report graph capture or launch counts.

## Native and portable builds

* The [native-v2 check](native-v2.jsonl) used the combined portable and native server with the pinned Basalt 0.11.0 DLL and a 272,827,984,796-byte DeepSeek V4.1 Flash pack. Windows selected a 36,676 MiB host reserve. Available commit stayed at or above 15,351 MiB. Of 384 experts per layer, 29 were on the GPU and 355 were file-backed. No RAM expert tier was admitted. Load took 65.6 seconds. A two-token answer took 57.67 seconds cold, 0.12 seconds with a warm prefix and 2.12 seconds after a trim. The ten checks include matched DLL, JSON, SSE, cache reuse and reset. The harness stopped the server after testing and checked its exit. This is a functional pass with a significant cold-start cost.
* The Basalt 0.12.0 trial at `09a63c2` configured a CUDA build and compiled the bridge object. A full replacement DLL and hardware run are outstanding. The 0.2.46 Strata Main wire fixture sent extra DONE fields the strict reader rejects. Keep 0.2.42 for these records.
* The [standard Windows Tundra Glimmer build](tundra-muse/measurements.jsonl) at `e5d8947` ran through Tachylite on the same Muse target and companion. At 256 output tokens its five-turn medians were 185.71 tok/s for Python, 143.39 for prose and 97.55 for sampled chat. The separate optimized Linux sm_86 reader rejects the BF16 draft selector, which requires Q4_K in that reader.
* Qwen4 and Muse were also built for sm_86. Static inspection found 60 and five sm_86 cubins respectively. Actual RTX 3090 execution remains outstanding. No model files, runtime packages or unpublished local paths are required to read these records.

## PhaseAttn Vulkan

The [probe logs](vulkan/) cover synthetic three-query attention with head width 128 and 128 KV rows, using stock and patched builds from llama.cpp `1579b0254` with PhaseAttn v3 `30c75f7`. Device tolerance was 0.01 for maximum absolute and relative L2 error. FP16 and Q4_0 controls passed on both GPUs.

* RTX 5090 default Q3/E8 attention failed at relative L2 1. With `GGML_VK_DISABLE_COOPMAT2=1` confined to the child, Q3/E8 and Q2/E8 attention and the Phase row operations passed.
* AMD Radeon integrated graphics `1002:13c0` passed the two attention pairs with both cooperative matrix paths disabled. Q3 encoding matched. The Q3-to-F32 copy faulted in `amdvlk64.dll` with code `0xc0000005`. The cause remains open. Avoid that path on this driver.

The Vulkan experiment remains isolated. There is no full-model AMD, HIP, KUDA, PhaseAttn speed or production compatibility claim.

## Reproduce

[Standalone instructions](../../../tools/qualification/README.md) cover the real-model runs. [Cargo gate output](cargo-results.txt) records 98 workspace and 65 portable server tests. These suites overlap. The combined native-v2 and portable release and test binaries built separately. The combined server test executable also passed all 65 tests. See the [runtime wiki](../../wiki/modules/tachylite-runtime.md) sections on portable protocol and worker, DFlash-2 and CUDA Graphs, portable cache precision, native v2 prefix and trim, and verification.

From the root with Python 3.11+ use a fresh output directory for the context sheet.

```powershell
$e = "docs/benchmarks/2026-12-30-rtx5090"
py -3 -B "$e/verify.py"
py -3 -B "$e/context_sheet.py" $e target/context-replay
py -3 -B -m unittest discover -s tools/qualification -p "test_*.py"
```
