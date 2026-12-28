# Tachylite

Tachylite is a standalone MIT-licensed Rust inference runtime for local LLMs. It provides a six-crate workspace covering model architecture metadata, 3-tier GPU/RAM/SSD residency planning, backend admission contracts, a native Windows Blackwell CUDA backend, a portable non-Blackwell backend, and a local OpenAI-compatible HTTP/SSE server.

## Architecture

- **`tachylite-core`** — Architecture definitions, KV geometry calculations, and typed runtime options.
- **`tachylite-residency`** — Deterministic 3-tier (`FullGpu`, `HostRamPin`, `DiskStream`) expert and KV residency planner with trace replay.
- **`tachylite-backend-api`** — Hardware admission rules, session contracts, and parity tests.
- **`tachylite-blackwell`** — Native Windows Blackwell (`sm_120`) C++/CUDA attach seam against an unmodified, pinned [Basalt](https://github.com/jesdga95/basalt) donor (`v0.11.0`, commit `14a54d72362ff3c92d15acc19fd3054cf20bc3b6`), with `BASALT_MODELS=all` covering 10 compiled families (`qwen4exp`, `qwen35`/`qwen35moe`, `deepseek41`, `inkling2`, `gemma4`, `museglimmer`, `mistral5`, `ernie55`, `glm5next`, `hy4flash`).
- **`tachylite-portable`** — Portable non-Blackwell backend crate.
- **`tachylite-server`** — Localhost HTTP/SSE server (`POST /v1/chat/completions`, `GET /v1/status`, `POST /v1/vram`, `POST /v1/kv/trim`), constant-time bearer auth, Muse Glimmer / DeepSeek DSML / Qwen tool & thinking parsers, and dynamic VRAM reservation handoff.

### Upstream Donor Policy

Tachylite keeps upstream native donors unmodified and pinned by commit hash. All runtime ownership, residency planning, API surfaces, parsers, and telemetry live in the Rust workspace crates so upstream upgrades require adapting only the thin native attach seam (`attach.cmake` and `bridge.cpp`).

### Qualification Honesty

Compiling all 10 Basalt `v0.11.0` model families is not a claim that all 10 families have passed live multi-card qualification. See [BENCHMARKS.md](BENCHMARKS.md) for the exact models, hardware, and smoke receipts verified so far.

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
