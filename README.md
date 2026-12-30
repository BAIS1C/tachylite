# Tachylite

Tachylite is a standalone Rust inference runtime for local LLMs, licensed under [MIT + NO CLAUDE (MITNC-1.0)](LICENSE). It runs an OpenAI-compatible local HTTP/SSE server with native Blackwell and portable GGUF backends, plus planning for GPU, RAM and disk residency.

## RTX 5090 qualification

![Original Tachylite RTX 5090 benchmark, 256 output tokens. Qwen4 Python reached a median of 439.8 tokens per second with DFlash-2.](docs/benchmarks/2026-12-30-rtx5090/Tachylite.svg)

The original run generated **256 tokens** per request. The follow-up below generated **512 tokens** and tested drafting off and on with the same prompts. Each figure reports the median of five timed runs. Compare the two settings within each row.

![Paired RTX 5090 benchmark, 512 output tokens. Qwen4 Python reached 307.6 tokens per second with drafting off and 539.3 with DFlash-2.](docs/benchmarks/2026-12-30-rtx5090/paired512/Tachylite.svg)

[248K filled-context test](docs/benchmarks/2026-12-30-rtx5090/paired248k/Tachylite.svg) · [Measurements, prompt lengths and test limits](docs/benchmarks/2026-12-30-rtx5090/README.md) · [Run the standalone tests](tools/qualification/README.md)

Qwen4-35B-A3B and Muse-Glimmer 1.5 30B completed real GGUF chat and tool calls on one Windows RTX 5090. The tests cover DFlash-2, cache precision, JSON and streaming responses. Separate instrumented builds tested CUDA Graphs. The DeepSeek V4.1 Flash native test covers loading, cache reuse, trimming and a two-token response.

**Our next target is long-context decoding.** At 248,011 to 248,012 input tokens, Qwen4 with INT8 KV decoded at 73.17 tok/s with drafting off and 64.84 tok/s with DFlash-2. We plan to test shorter draft windows and switch drafting off when verification costs more than it saves.

## Architecture

- **`tachylite-core`** — Architecture definitions, KV geometry calculations, and typed runtime options.
- **`tachylite-residency`** — Deterministic 3-tier (`FullGpu`, `HostRamPin`, `DiskStream`) expert and KV residency planner with trace replay.
- **`tachylite-backend-api`** — Hardware admission rules, session contracts, and parity tests.
- **`tachylite-blackwell`** — Native Windows Blackwell (`sm_120`) C++/CUDA attach seam against an unmodified, pinned [Basalt](https://github.com/jesdga95/basalt) donor (`v0.11.0`, commit `14a54d72362ff3c92d15acc19fd3054cf20bc3b6`), with `BASALT_MODELS=all` covering 10 compiled families (`qwen4exp`, `qwen35`/`qwen35moe`, `deepseek41`, `inkling2`, `gemma4`, `museglimmer`, `mistral5`, `ernie55`, `glm5next`, `hy4flash`).
- **`tachylite-portable`** supports hardware admission, process management and a pinned Strata `v0.2.42` GGUF worker. Hardware admission alone does not prove execution on a device.
- **`tachylite-server`** — Localhost HTTP/SSE server (`POST /v1/chat/completions`, `GET /v1/status`, `POST /v1/vram`, `POST /v1/kv/trim`), constant-time bearer auth, Blackwell + Portable worker dispatch, Muse Glimmer / DeepSeek DSML / Qwen tool & thinking parsers, and dynamic VRAM reservation handoff.

### Upstream Donor Policy

Tachylite keeps upstream native donors unmodified and pinned by commit hash. All runtime ownership, residency planning, API surfaces, parsers, and telemetry live in the Rust workspace crates so upstream upgrades require adapting only the thin native attach seam (`attach.cmake` and `bridge.cpp`).

### Qualification Honesty

- **Blackwell (`tachylite-blackwell`, Basalt `v0.11.0`):** Compiling all 10 model families is not a claim that all 10 have passed live multi-card qualification. DeepSeek V4.1 Flash (`272.8 GB` `.basalt`) has passed live RTX 5090 3-tier smoke verification; see [BENCHMARKS.md](BENCHMARKS.md).
- **Portable (`tachylite-portable`, Strata `v0.2.42`)** has real single-GPU GGUF receipts on the RTX 5090. Other hardware, including RTX 3090 and AMD model inference, still needs independent qualification.

## Active Directions (See GitHub Discussions)

Work on Tachylite's next engine capabilities is tracked openly in [GitHub Discussions](https://github.com/BAIS1C/tachylite/discussions):

1. **Portable Non-Blackwell & Universal Split (`sm_75` / `sm_86` / `sm_89`):** Bringing fast GGUF + GPU/RAM/NVMe split inference to consumer GPUs from 4 GB laptops up through 12 GB, 16 GB, and 24 GB rigs.
2. **Tiered & Reversible Long-Context KV Qualification:** Matched accuracy-gated benchmarking of Split-Attention KV, HorizonKV v0.8.0 (full-archival), and Reversible FoldKV across 4 GB–32 GB hardware tiers.
3. **DFlash-2 Speculative Tree Verification:** Evaluating block-diffusion speculative drafting and tree verification, particularly for amortizing host-RAM bandwidth on offloaded MoE models.

## Development

Read the [standalone runtime contracts](docs/wiki/modules/tachylite-runtime.md) for operation readiness, supported portable chat profiles, the optional evidence response and offline regression checks. The default server build selects no executor. Run the portable server suite separately with `cargo test --locked --offline -p tachylite-server --features portable`.

Use Rust with edition 2024 support. Run the workspace unit and contract tests with:

```bash
cargo test --locked --workspace
```

### Native Windows Blackwell Build (`tachylite-blackwell`)

Requires Visual Studio C++ build tools, CMake, Ninja, CUDA 13.5 toolkit, and a clean pinned checkout of Basalt `v0.11.0` (`14a54d72362ff3c92d15acc19fd3054cf20bc3b6`).

Run `tachylite-blackwell/native/build.ps1` with `-BasaltSource`, `-BuildDirectory`, and `-CudaToolkit`. Point `TACHYLITE_CUDA_TOOLKIT` at that toolkit and `TACHYLITE_NATIVE_LIBRARY_DIR` at the generated import library directory. Verify that the loaded DLL comes from the same bridge revision. ABI 2 alone cannot identify the prefix-history fix. Then build the server:

```bash
cargo build --release --locked -p tachylite-server --features native-v2
```

Native builds link `cudart_static` statically and load `cublas64_13.dll` and `cublasLt64_13.dll` dynamically from the engine directory. Model weights and NVIDIA redistributables are separate downloads.

## License

[MIT + NO CLAUDE (MITNC-1.0)](LICENSE) applies to original Tachylite work in this revision. Third-party components retain their own licenses. See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) for the Basalt MIT notice and native distribution requirements.

— BAIS1C
