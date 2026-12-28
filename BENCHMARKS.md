# Tachylite Benchmarks & Smoke Receipts

All measurements below record the exact model, hardware, and build state tested. Compiled support for additional architectures is not treated as live hardware qualification until reproduced with a receipt.

---

## 1. Tachylite v2.1 (Basalt v0.11.0) — RTX 5090 3-Tier Smoke (`deepseek41`)

Live Windows RTX 5090 (32 GB VRAM, Blackwell `sm_120`) standalone unpacked-archive verification with CUDA stripped from `PATH` (confirming dynamic loading of bundled `cublas64_13.dll` and `cublasLt64_13.dll` from the engine directory):

- **Model:** DeepSeek V4.1 Flash (`272.8 GB` `.basalt` pack, `deepseek41` family)
- **Launch config:** `--ctx-size 8192 --kv fp8 --ple-io direct --draft-mode off`
- **Load time & 3-tier placement:** `211.2 s`
  - **GPU VRAM:** `50/384` experts/layer (`2,000` expert slots, `17.6 GB`)
  - **CUDA-pinned host RAM:** `108/384` experts/layer (`44.7 GiB`)
  - **NVMe SSD:** remainder (`DiskStream`)
- **Live VRAM reservation (`POST /v1/vram`, `vram_reserve_mib: 2048`):** returned `{"expert_slots": 2000}`
- **Inference smoke (`POST /v1/chat/completions`, `"What is 17 times 23? Reply with just the number."`):**
  - Output: `"391"` (`finish_reason: "stop"`, `predicted_n: 2`, `predicted_ms: 2420.7 ms`)
- **Post-chat telemetry (`GET /v1/status`):**
  - `kv_bytes`: `25,165,824`
  - `off_card_expert_share`: `0.8698`
  - `tier_hits`: `gpu: 110`, `ram: 135`, `ssd: 235`
- **Teardown:** `0` leftover processes

This verifies end-to-end 3-tier placement, dynamic cuBLAS loading, live VRAM reservation, inference, telemetry, and teardown for `deepseek41` on RTX 5090. Live RTX 5090 smoke runs for the remaining compiled Basalt `v0.11.0` families remain open pending local `.basalt` test packs.

---

## 2. Historical Tachylite R3 (Basalt v0.7.2) — RTX 5090 (`qwen4exp`)

A Windows RTX 5090 lab comparison used the same Qwen4 35B A3B NVFP4 model, 32K context, one stream, and a 128-token output limit. These are historical measurements of the R3 builds and have not yet been independently reproduced on a second card.

| Engine | First token | Decode | Full response |
| --- | ---: | ---: | ---: |
| Tachylite (R3) | 961.7 ms | 322.5 tokens/s | 1354.9 ms |
| Basalt (v0.7.2) | 1018.8 ms | 300.6 tokens/s | 1450.6 ms |

Tachylite decoded 7.3% faster on this workload. In a separate warm short-answer HTTP test at 32K, Basalt returned its first visible text in 54.403 ms and Tachylite in 72.582 ms.

The [verified Tachylite telemetry run](https://www.localmaxxing.com/en/runs/cmxigxc2k0024nq01k9m1774m/qwen4-35b-a3b-nvfp4-rtx-5090-319-2-tps) used a different workload (`319.2 tok/s`).

— BAIS1C
