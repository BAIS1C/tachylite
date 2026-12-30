# Offline Strata protocol checks

These host tests compare two local [Strata](https://github.com/Niko1221/Strata) revisions with the v0.2.42 dialects in Tachylite's committed Rust driver. A passing run **requires rejection** of the v0.2.46 Main telemetry record. Keep the runtime pinned to v0.2.42 while qualifying a newer protocol.

| Input | Strata commit | Engine |
| --- | --- | --- |
| `--v042` | [64056e7d70b1a39ab2a69bb5bb33896e881a7bfd](https://github.com/Niko1221/Strata/tree/64056e7d70b1a39ab2a69bb5bb33896e881a7bfd) | 0.1.94 |
| `--v046` | [d339af10f7739b49ffcf49349250d7aef39a45a3](https://github.com/Niko1221/Strata/tree/d339af10f7739b49ffcf49349250d7aef39a45a3) | 0.1.98 |

## Run

Use a trusted local Tachylite checkout, Python 3.11 or newer, Git, Rust with edition 2024 support and a C++20 host compiler. On Windows, use an x64 Visual Studio developer shell. Elsewhere use `python3` and `c++` or set `CXX` to the compiler executable. From the Tachylite root, run

```text
py -3 -B tools/qualification/strata_contract/check.py --v042 <local-strata-42> --v046 <local-strata-46>
```

Both arguments accept working or bare Git repositories containing the indicated commit and blobs. One repository containing both revisions can supply both arguments. The runner reads the pinned objects and Tachylite `HEAD` with Git transport disabled. Uncommitted driver edits are excluded.

Each run creates a fresh directory under the system temporary directory. Use `--out <parent>` to select another scratch location outside the worktree or under its ignored `target` directory. The printed path retains the generated sources, local test binaries and, on success, `report.json` with source hashes, CLI checks, upstream test output and wire records. Keep donor files and binaries in scratch storage. No package manager, GPU, model, download or engine build is needed.

## What the test covers

- Seven upstream CPU test runs cover Glimmer protocol and runtime flags on both pins and the new telemetry formatter on v0.2.46.
- The Rust probe compiles selected launch, generation and parser functions from [strata.rs](../../../tachylite-portable/src/strata.rs). A local error enum stands in for the transport library. The probe checks Main and Muse arguments, invalid configurations and a sampled `GEN` command that both upstream Glimmer parsers must accept.
- The C++ fixture uses extracted KV validation predicates, the Muse parser, positional ready formats and completion emitters. Main FP8 depends on the build. Muse has separate global and sliding-window formats. The Windows HIP build options and standalone Glimmer build gate are source checks only.
- The [v0.2.46 formatter](https://github.com/Niko1221/Strata/blob/d339af10f7739b49ffcf49349250d7aef39a45a3/engine/include/strata/program/telemetry_format.hpp) appends telemetry after `chunk` and `experts_streamed`. The Main parser must accept the prefix and reject that same prefix with just `drafter=none`, or with the full extension with and without `cpu_experts`. Both Muse completion fixtures must pass.

The fixture uses synthetic counts. Full server tests, engine builds, model loads and hardware qualification remain separate checks.

Prepared by Codex Desktop GPT-6 (gpt-6).
