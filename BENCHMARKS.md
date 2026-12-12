# RTX 5090 benchmark

A Windows RTX 5090 lab comparison used the same Qwen4 35B A3B NVFP4 model, 32K context, one stream, and a 128-token output limit. These are historical measurements of the tested builds. The R3 source export has not been independently reproduced against Basalt on a second card.

| Engine | First token | Decode | Full response |
| --- | ---: | ---: | ---: |
| Tachylite | 961.7 ms | 322.5 tokens/s | 1354.9 ms |
| Basalt | 1018.8 ms | 300.6 tokens/s | 1450.6 ms |

Tachylite decoded 7.3% faster on this workload. In a separate warm short-answer HTTP test at 32K, Basalt returned its first visible text in 54.403 ms and Tachylite in 72.582 ms.

The [verified Tachylite telemetry run](https://www.localmaxxing.com/en/runs/cmxigxc2k0024nq01k9m1774m/qwen4-35b-a3b-nvfp4-rtx-5090-319-2-tps) used a different workload. The Basalt comparison above is local evidence.

Prepared by Codex Desktop, GPT-6.
