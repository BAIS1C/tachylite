# Tachylite

Tachylite is a standalone MIT-licensed Rust inference runtime for local LLMs. It provides a six-crate workspace covering model architecture metadata, 3-tier GPU/RAM/SSD residency planning, backend admission contracts, a native Windows Blackwell CUDA backend, a portable non-Blackwell backend, and a local OpenAI-compatible HTTP/SSE server.

## Architecture

- **`tachylite-core`** — Architecture definitions, KV geometry calculations, and typed runtime options.
- **`tachylite-residency`** — Deterministic 3-tier (`FullGpu`, `HostRamPin`, `DiskStream`) expert and KV residency planner with trace replay.
- **`tachylite-backend-api`** — Hardware admission rules, session contracts, and parity tests.
- **`tachylite-blackwell`** — Native Windows Blackwell (`sm_120`) C++/CUDA attach seam against an unmodified, pinned [Basalt](https://github.com/jesdga95/basalt) donor (`v0.11.0`, commit `14a54d72362ff3c92d15acc19fd3054cf20bc3b6`), with `BASALT_MODELS=all` covering 10 compiled families (`qwen4exp`, `qwen35`/`qwen35moe`, `deepseek41`, `inkling2`, `gemma4`, `museglimmer`, `mistral5`, `ernie55`, `glm5next`, `hy4flash`).
- **`tachylite-portable`** — Non-Blackwell hardware admission (`sm_75`/`sm_86`/`sm_89`/AMD/Intel/Apple/CPU), [Strata](https://github.com/TeksEdge/strata) `v0.2.42` `--serve` native process driver, and portable GGUF worker integration (Slices 1–2 implemented; live physical GGUF multi-GPU qualification in progress).
- **`tachylite-server`** — Localhost HTTP/SSE server (`POST /v1/chat/completions`, `GET /v1/status`, `POST /v1/vram`, `POST /v1/kv/trim`), constant-time bearer auth, Blackwell + Portable worker dispatch, Muse Glimmer / DeepSeek DSML / Qwen tool & thinking parsers, and dynamic VRAM reservation handoff.

### Upstream Donor Policy

Tachylite keeps upstream native donors unmodified and pinned by commit hash. All runtime ownership, residency planning, API surfaces, parsers, and telemetry live in the Rust workspace crates so upstream upgrades require adapting only the thin native attach seam (`attach.cmake` and `bridge.cpp`).

### Qualification Honesty

- **Blackwell (`tachylite-blackwell`, Basalt `v0.11.0`):** Compiling all 10 model families is not a claim that all 10 have passed live multi-card qualification. DeepSeek V4.1 Flash (`272.8 GB` `.basalt`) has passed live RTX 5090 3-tier smoke verification; see [BENCHMARKS.md](BENCHMARKS.md).
- **Portable (`tachylite-portable`, Strata `v0.2.42`):** Slices 1 and 2 (non-Blackwell admission, process driver, HTTP/SSE worker, and `/v1/vram` reservation contract) are implemented and unit-tested. Live physical GGUF inference qualification across 4 GB–32 GB GPUs is open.

## Active Directions (See GitHub Discussions)

Work on Tachylite's next engine capabilities is tracked openly in [GitHub Discussions](https://github.com/BAIS1C/tachylite/discussions):

1. **Portable Non-Blackwell & Universal Split (`sm_75` / `sm_86` / `sm_89`):** Bringing fast GGUF + GPU/RAM/NVMe split inference to consumer GPUs from 4 GB laptops up through 12 GB, 16 GB, and 24 GB rigs.
2. **Tiered & Reversible Long-Context KV Qualification:** Matched accuracy-gated benchmarking of Split-Attention KV, HorizonKV v0.8.0 (full-archival), and Reversible FoldKV across 4 GB–32 GB hardware tiers.
3. **DFlash-2 Speculative Tree Verification:** Evaluating block-diffusion speculative drafting and tree verification, particularly for amortizing host-RAM bandwidth on offloaded MoE models.

## Development

Use Rust with edition 2024 support. Run the workspace unit and contract tests with:

```bash
cargo test --locked --workspace
```

### Native Windows Blackwell Build (`tachylite-blackwell`)

Requires Visual Studio C++ build tools, CMake, Ninja, CUDA 13.5 toolkit, and a clean pinned checkout of Basalt `v0.11.0` (`14a54d72362ff3c92d15acc19fd3054cf20bc3b6`).

Run `tachylite-blackwell/native/build.ps1` with `-BasaltSource`, `-BuildDirectory`, and `-CudaToolkit`. Point `TACHYLITE_CUDA_TOOLKIT` at that toolkit and `TACHYLITE_V2_LIBRARY_DIR` at the generated import library directory, then build the server:

```bash
cargo build --release --locked -p tachylite-server --features native-v2
```

Native builds link `cudart_static` statically and load `cublas64_13.dll` and `cublasLt64_13.dll` dynamically from the engine directory. Model weights and NVIDIA redistributables are separate downloads.

## License

MIT — see [LICENSE](LICENSE) and [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md). Preserve upstream notices when distributing native builds.

— BAIS1C
