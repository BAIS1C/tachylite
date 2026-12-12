# Tachylite

Tachylite is a Rust inference runtime. Its Windows Blackwell backend runs Qwen4 through native code and CUDA kernels from Basalt v0.7.2 (commit c696074aa19b348df8efcdf2ce5da31f3a61293e). Tachylite supplies the Rust server, backend interfaces, session ownership and residency planning. The portable crate has a separate CPU GGUF implementation.

This repository contains the six-crate engine workspace from the Everywear 0.1.50 R3 source snapshot 43c863f3d208be3ade663249e75c9acef1230e09. Everywear packages its desktop adapter and signed catalog separately. Model weights and NVIDIA redistributables are separate downloads.

## Development

Use Rust with edition 2024 support. Run the CPU-side core, residency and contract tests with:

    cargo test --locked -p tachylite-core -p tachylite-residency -p tachylite-backend-api

The native Windows build requires Visual Studio C++ tools, CMake, Ninja, a compatible CUDA 13 toolkit, and the clean pinned Basalt checkout. Run tachylite-blackwell/native/build.ps1 with -BasaltSource, -BuildDirectory and -CudaToolkit. Point TACHYLITE_CUDA_TOOLKIT at that toolkit and TACHYLITE_QWEN4_LIBRARY_DIR at the directory containing the generated import library. Build the server with:

    cargo build --release --locked -p tachylite-server --features native-qwen4

The repository carries the MIT license and upstream attribution in THIRD_PARTY_NOTICES.md. Preserve upstream notices when distributing native builds. See [Basalt](https://github.com/jesdga95/basalt) and the [Everywear R3 binary release](https://github.com/BAIS1C/everywear-releases/releases/tag/everywear-tachylite-runtime-v0.1.50-r3).

Anti Gravity, Neon 4, and Codex Desktop (GPT-6) contributed to the Tachylite source extraction.
