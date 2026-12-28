# Third-party notices

## Tachylite v2.1 native engine (Basalt v0.11.0, all 10 families)

`engine/tachylite_native.dll` links the source and CUDA kernels of an unmodified, pinned Basalt
checkout through Tachylite's attach seam (`attach.cmake`, `bridge.cpp`). Built with
`BASALT_MODELS=all` and `CMAKE_CUDA_ARCHITECTURES=120-real`.

- Upstream: jesdga95/basalt
- Version: v0.11.0
- Commit: 14a54d72362ff3c92d15acc19fd3054cf20bc3b6
- Distributed with: `notices/Basalt-LICENSE` (MIT, reproduced below) and
  `notices/Basalt-THIRD_PARTY_LICENSES`, copied from that checkout.
- `data/profiles/*.prof` are Basalt's own profile files from the same checkout.

`engine/tachylite_native.dll` links `cudart_static` (the NVIDIA CUDA 13.5 runtime) statically
and loads `engine/cublas64_13.dll` and `engine/cublasLt64_13.dll` dynamically at runtime via
Basalt's `cublas_library.cpp` (`LoadLibraryExW` from the `engine/` directory). Both the statically
linked CUDA runtime code and the redistributed cuBLAS DLLs are covered by the NVIDIA CUDA Toolkit
EULA in `notices/NVIDIA-CUDA-LICENSE`.

## Earlier waves

Tachylite 0.1.50 W1A contains standalone clean-room Rust host crates
anchored on the Basalt v0.7.2 contract. It contains no vendored Basalt
source or linked Basalt code in this wave.

- Upstream: jesdga95/basalt
- Version: v0.7.2
- Commit: c696074aa19b348df8efcdf2ce5da31f3a61293e
- Annotated tag object: a8e988c6af9fda55c7523121939009d3ec6c7980


MIT License

Copyright (c) 2026 Jesús Gulfo

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.

## Native W1B benchmark build

The opt-in Qwen4 build links the source and CUDA kernels from the pinned Basalt commit above. Its build hook changes the ready-session entry point for Tachylite's library. Preserve the pinned checkout's LICENSE and THIRD_PARTY_LICENSES with any distributed native artifacts. The prototype build uses those inputs from the build workspace.
