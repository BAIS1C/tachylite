# Tundra GGUF loader checks

Run this offline CPU test against [Tundra v0.2.1](https://github.com/alesha-pro/Tundra/tree/e5d89473018c48b8d47407c4d8815824da9cb67a) and local GGUFs. The optimized Linux sm86 loader rejects this particular draft. **A passing test requires that exact rejection.** The standard Windows Glimmer reader and the optimized Linux loader take different paths.

## Run

Use Python 3.11 or newer, Git and a 64-bit C++20 compiler. On Windows, use an x64 Visual Studio developer shell with MSVC. On Linux, use `python3` and `c++`. The optional `CXX` variable names one compiler executable. No CUDA toolkit, GPU or Python packages are needed for this probe.

Supply an existing Git repository with all required blobs at commit `e5d89473018c48b8d47407c4d8815824da9cb67a`. The script reads the pinned files from Git and compiles in a fresh private folder. The checkout can be on a different branch. Pass the first Qwen shard with its original sibling in the same directory. Keep the model files and donor outside the output folder.

From the Tachylite root, replace the path placeholders and use a new output directory for each run.

```text
py -3 -B tools/qualification/tundra_contract/check.py --tundra "<local-tundra-git>" --qwen "<Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf>" --muse "<Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_XXS.gguf>" --draft "<dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf>" --out "target/tundra-contract-01"
```

On success, `result.json` records the source pin, source and executable hashes, observed tensor details, and the two expected failures. The tool reads model metadata and selected tensors. It does not identify models by a full-file digest. The output directory retains the extracted upstream files and host executable for local inspection. Upstream licenses and notices apply to the extracted sources.

## What the checks establish

| Path | Required result |
| --- | --- |
| Qwen4 UD-IQ4_XS | The donor opens both shards, recognizes the 40-layer `q4_lite` geometry, finds the PLE table in shard two and checks all tensor spans. The first gate expert uses IQ4_XS. |
| Standard Muse | The donor reader opens both headers. The probe checks selected shapes, spans, types and draft taps. The target uses BF16 embeddings and an IQ3_XXS attention output. All three draft selectors are BF16. |
| Optimized sm86 target | The donor GGUF loader accepts the target with 418 matrix entries and 209 views. |
| Optimized sm86 draft | The same loader must reject `selector_hidden` because its auxiliary projection path requires Q4_K. Passing the draft as a target must instead fail the architecture check. |

The C++ test links [the donor GGUF implementation](https://github.com/alesha-pro/Tundra/blob/e5d89473018c48b8d47407c4d8815824da9cb67a/engine/src/glimmer/sm86/glimmer/weights/gguf.cpp#L96-L104) unchanged. A small constructor in `probe.cpp` selects only [the GGUF branch](https://github.com/alesha-pro/Tundra/blob/e5d89473018c48b8d47407c4d8815824da9cb67a/engine/src/glimmer/sm86/glimmer/weights/loader.cpp#L101-L104) so the unrelated Linux-only archive path stays out of the host test.

GPU uploads, inference, draft acceptance rates, chat templates and wire compatibility require separate tests. See the [standalone runtime contracts](../../../docs/wiki/modules/tachylite-runtime.md).

Prepared by Codex Desktop GPT-6 (gpt-6).
