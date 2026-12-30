# PhaseAttn Vulkan kernel probe for Windows x64

This standalone diagnostic exercises one GGML operator per graph. It uses synthetic data, needs no GGUF and makes no network requests. A pass covers the selected kernels, device and flags. It establishes no model, throughput or full runtime result.

## Build the CPU checks

Start an x64 MSVC Developer PowerShell with `cl.exe` and `dumpbin.exe`. Supply your own Vulkan SDK and matching shared Release builds of [llama.cpp at 1579b02545274244eb159d204218d8dfab37baf0](https://github.com/ggml-org/llama.cpp/tree/1579b02545274244eb159d204218d8dfab37baf0). Keep one stock and one with the [PhaseAttn v3.0.0 Vulkan patch](https://github.com/jacksonjp0311-gif/phase-attn/tree/30c75f757e1e992b6aa0dccbec2e14ca8598dc6e/llamacpp). Both projects use the MIT license. The patch SHA256 is `e6ca79f5c2f200eb5f2a7c85341430806656a04f62d4b3ee4ddf32e9986a070b`.

Example from this directory with caller-supplied source and build directories. Use fresh output paths outside the source tree. The example assumes a single-configuration Ninja build with `GGML_VULKAN=ON`, `BUILD_SHARED_LIBS=ON` and `GGML_OPENMP=OFF`. Supply `-VulkanSdk` if `VULKAN_SDK` is unset.

```powershell
.\build.ps1 -Variant stock -IncludeDir "$StockSource\ggml\include" -LibraryDir "$StockBuild\ggml\src" -DllDir "$StockBuild\bin" -OutDir "$Work\stock"
.\build.ps1 -Variant patched -IncludeDir "$PhaseSource\ggml\include" -LibraryDir "$PhaseBuild\ggml\src" -DllDir "$PhaseBuild\bin" -OutDir "$Work\phase"
```

The script checks the Phase export in `ggml-base.dll`, stages `ggml-base.dll`, `ggml-cpu.dll` and `ggml-vulkan.dll`, prints SHA256 hashes and runs `--cpu all`. Supply all three libraries and headers from the same trusted build. Vulkan is delay-loaded. CPU checks use unpacked F32 attention and a cast in place of the missing CPU Phase GET_ROWS operation.

## Opt in to device tests

Use the adapter ID printed by `--list`. Duplicate matches are refused. Run FP16 and Q4_0 controls in a clean shell before Phase. Keep both the process exit code and the final `PASS` line.

```powershell
& "$Work\stock\phase-probe2.exe" --list
& "$Work\stock\phase-probe2.exe" --device $Device controls
& "$Work\phase\phase-probe2.exe" --device $Device controls
.\run-phase.ps1 -Probe "$Work\phase\phase-probe2.exe" -Device $Device
```

The launcher accepts NVIDIA and AMD IDs in `vvvv:dddd` form. It sets `GGML_VK_DISABLE_COOPMAT2=1` only in the Phase child, and on AMD also sets `GGML_VK_DISABLE_COOPMAT=1`. By default it tests Q3/E8 and Q2/E8 attention only. Use `-WhatIf` to preview or `-IncludeRows` on NVIDIA to add cast, SET_ROWS and GET_ROWS tests.

* On an RTX 5090, default cooperative matrix 2 returned zero for Q3/E8 attention. The pinned `flash_attn_cm2.comp` omits Phase formats in the K/V decode switches. With CM2 disabled, both attention pairs and the three Phase row formats passed.
* On AMD `1002:13c0`, both attention pairs passed with the two flags above. A separate Phase Q3 to F32 copy triggered an access violation in `amdvlk64.dll`. The launcher blocks AMD Phase row tests. Avoid raw full Phase sweeps on this driver.

The attention reference uses CPU-packed keys and values, 128 rows, one 128-wide head and three unmasked queries. It compares to scalar double-precision softmax with maximum absolute error and relative L2 limits of 0.01 on device. The graph tensor limit is 1 MiB per submission, excluding driver and runtime allocations.

Probe and qualification notes by Codex Desktop GPT-6 (gpt-6).
