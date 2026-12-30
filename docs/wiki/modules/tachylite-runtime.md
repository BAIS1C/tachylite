# Standalone runtime contracts

This guide covers the standalone Rust workspace and the contracts under test. It describes the intended safety properties. Check the fixtures for implemented coverage. A mock or scripted child cannot establish native hardware behaviour.

## Server and session ownership

The feature gates in tachylite-server/src/main.rs select the available executors. launch.rs parses a single launch. server.rs binds IPv4 loopback with a per-launch bearer and a 16 MiB body limit. The seven authenticated paths are /health, /capabilities, /v1/residency, /v1/status, /v1/vram (GET and POST), /v1/kv/trim and /v1/chat/completions. Preserve legacy representations. Explicitly negotiate additional evidence.

Use one serial executor per session. Admission, readiness, lifecycle and observation belong to the server. Never route control reads behind unbounded compute. Distinguish a listening socket, child READY, usable chat and operation-specific availability. Refuse unsupported requests before queueing them. Report a failed observation separately from an acknowledged mutation. An accepted reserve is not measured reclamation.

## Native v2 prefix and trim

server.rs dispatches to native_v2.rs inside the one-use with_session callback. Preserve ABI 2, ordered pin validation and the one-running-sequence limit. v2.rs is available for tests without CUDA. native/bridge.cpp owns the Basalt v0.11.0 attach seam and resident state. prepare_chat processes a prefix before the final input token. Only strictly interior cuts are valid. Exact reuse must restore history to the checkpoint length before decode. A trim, error or cancellation must not leave an invalid hint. Protect the source pin, donor and legacy Qwen4 path. Native builds, parity, timing and GPU evidence are separate gates.

## Portable protocol and worker

portable_worker.rs maps the launch, validates the tokenizer and ChatML prompt, dispatches chat and projects observations. tachylite-portable/src/strata.rs drives the external child. The process owns real compute. Negotiate STOP, bound blocking work and retire a stream with ambiguous framing. Log cleanup separately from the first error. A new session must not read bytes from an old turn. Keep tool and reasoning support consistent with the actual request sent. Apply the same visible-text contract to JSON and SSE. Never infer template compatibility solely from a neighbouring file.

### Strata v0.2.42 executables

Select the executable and its protocol together. The default preserves the original driver contract. There is no automatic family detection. The release tag v0.2.42 at `64056e7d` reports engine version 0.1.94. A version string alone cannot verify an executable.

| Server flag | Rust dialect | Expected child |
| --- | --- | --- |
| Omitted | `Legacy` | The original `READY max_ctx=...` protocol |
| `--strata-dialect v0.2.42-main` | `V0242Main` | `strata --serve --native <GGUF> --max-context <N>` with matching compiled geometry |
| `--strata-dialect v0.2.42-muse` | `V0242Muse` | `strata-glimmer --serve --model <GGUF> --ctx <N>` |

Pass an absolute `--strata-bin` and `--model` to the server. Library callers use `StrataProcess::spawn_with_dialect`. The two pinned protocols carry positional READY, PP and DONE fields and comma-separated token IDs. Both require a matching tokenizer and template for HTTP chat. A successful token-ID turn only proves the child and driver can process those IDs.

Main requires a matching Qwen4 pack. There are two launch forms for the q4_lite build.

* Direct mapping uses `--model <original first shard> --strata-pack <mapped pack>`. Prepare the mapped pack with the pinned donor's `terminal/tools/qwen4_direct.py` in a new private directory. Keep the sibling shards together. Mappings refer to the original files.
* Prepared weights use `--model <trunk40.gguf> --strata-pack <IQ pack> --strata-ple-gguf <PLE shard>`. Use the donor's `qwen4_split_gguf.py` followed by `iq_pack.py --compat-bf16`. Preserve the original shards for the PLE table.

Without a companion, the server checks the pack files and passes the pinned IQ settings `--expert-cache auto --prefill 4096 --spec 2`. The engine requires a verification window of at least two and may report a larger window. No MTP sidecar is selected. The server checks readability and the direct map header. The operator must supply corresponding model and pack files. The worker does not authenticate their provenance.

For a file-backed Qwen4 launch, use `--strata-experts mmap --strata-expert-profile <absolute STRP path>`. This selects mapped expert reads and direct PLE. Use a matching 40 by 256 profile, such as the pinned donor's `terminal/data/qwen4_strp_ranks.bin`, when the VRAM cache holds only part of the model. A VRAM reserve alone does not prevent allocating a CPU expert arena.

### DFlash-2 and CUDA Graphs

Drafting is opt-in. Add the following arguments to the appropriate text launch. File paths must be absolute. The worker validates the file signatures and dialect. The engine checks the tensor geometry. Keep the original model, vocabulary and companion together.

| Dialect | Additional server arguments | Engine behavior |
| --- | --- | --- |
| Main | `--draft-mode dflash2 --strata-draft <DF2P pack> --strata-draft-vocab <draft_vocab.bin>` | Qwen4 block-input taps, 0.35 confidence, MTP fallback disabled. The requested verification window defaults to 6. Override with `--spec 2` through `--spec 16`. |
| Muse | `--draft-mode dflash2 --strata-draft <dflash.gguf>` | Muse DFlash companion, depth 15 by default. Use `--spec` to select 4, 7, 8 or 15. |

Both companion paths disable suffix drafting. Read the negotiated handshake for the requested mode and window, then the completed turn's `timings.drafts_offered` and `timings.drafts_accepted` for measured proposals. Portable `drafter_active` becomes true once such a turn reports at least one proposal. In-engine CUDA graph capture and replay depend on the engine and shape. Neither a selected draft window nor an accepted proposal proves graph replay. Verify replay separately with counters, matched output, unchanged cache placement and a warmup. Preserve the stock executables for serving.

The Muse dialect also recognizes Tundra v0.2.1 standard Glimmer's exact paired `kv=...` and `kv_vram_mib=...` suffix after `READY <capacity> stop`. It checks the syntax and discards the memory estimate. The optimized Linux sm_86 loader has different selector requirements. Do not substitute that loader for the tested standard Windows engine on the strength of a matching handshake.

On Main, a bare `VRAM` resets the reserve. Muse has no VRAM command. For both, idle legacy status uses READY metadata and preserves placeholders for unavailable telemetry. Read negotiated capabilities before attempting a change. Main requires elastic VRAM support for an explicit reserve. An external projector is refused by Main. Muse refuses a startup reserve.

For stock CUDA launches, keep any supplied GPU UUID pin consistent with the single visible device. A launch pin is a request. Check the loaded modules and GPU separately. The negotiated handshake distinguishes the selected protocol and the Main launch arguments from the child's reported state. Main accepts a sampled top-k of 1 through 64. Zero omits the option. Stock text turns require the terminal prompt and output counts to match the IDs sent and the token frames received, including any in-flight frames after STOP.

### Portable cache precision

Use `--strata-kv` with a pinned stock dialect. Main accepts `fp16`, `bf16`, `int8`, `fp8`, `q4_0` or `k8v4`. Muse accepts `auto`, `fp16`, `q8_0`, `q5_0`, `q4_0`, `q4_1` or `nvfp4` for the global cache. Compiled support still depends on the child and device. Omit the flag to leave the engine default alone. Never combine it with native `--kv`. Muse sets sliding-window precision independently.

With `X-Tachylite-Evidence: 1`, read `launch.requested_kv` and `launch.effective_kv` separately. The latter comes from an unambiguous, compatible startup summary after readiness. Look for `effective_kv_source` set to `strata_info` and, for Muse, `effective_kv_swa`. Missing or contradictory reports leave the effective format unknown. No field measures memory allocation. Do not select PhaseAttn formats through the Strata option.

For the hardware procedure and repeatable offline tests see [standalone qualification](../../../tools/qualification/README.md).

### Native model profiles

For DeepSeek 4.1 on Windows, omitting `--ram-reserve-mib` selects a host reserve using free physical memory, free system commit and verified GPU capacity. It preserves the donor's 2048 MiB default and adds the portion of GPU capacity plus 2048 MiB setup allowance not already covered by excess commit. An explicit value takes precedence. The host reserve affects expert placement. Check remaining Windows commit before startup and during cold prefill, particularly when other models can start concurrently.

For native v2 builds stage the pinned donor's complete `data/profiles` directory beside the directory containing the executable. DeepSeek checks for the dspark profile even with drafting off.

## Evidence and replay

Preserve unknown values, provenance and observation time. A global slot count cannot be multiplied by card count. A reported mapping does not establish expert residency. A bounded, versioned event history records transitions without prompt, content, paths, credentials or device identities. Replay must reject incomplete or out-of-order evidence. tachylite-residency planner replay covers proposals only. Do not alter routing, policy or kernels.

## Verification

Run cargo test --locked --offline --workspace and the separate tachylite-server portable feature suite. The default server build selects no executor. Test scripted protocol errors and clean follow-up turns, authentication, strict clients, deadlines, cancellation and trace replay. Keep native-v2, native-qwen4, donor integration, real model compatibility and physical telemetry explicitly separate.

## Client behaviour

All routes require the per-launch bearer. Legacy successes keep their existing keys. A plain chat reply preserves whitespace and literal tags in both JSON and SSE. An unsuccessful stream has no success marker.

| Route | Availability and evidence |
| --- | --- |
| GET /health | 200 once chat is ready. Returns 503 during load, if the tokenizer is unusable or after retirement. |
| GET /capabilities | Available during load. Chat and stream follow readiness. Native v2 and the two ready stock portable dialects expose tools. Reasoning output is native v2 only. |
| GET /v1/residency | Legacy loaded-session identity. No allocation or physical placement claim. |
| GET /v1/status | Legacy telemetry when idle. A busy executor returns 503. Use negotiated evidence below for an independent read. |
| GET /v1/vram | Legacy portable only. Device-wide mapped and free MiB are separate from the global slot count. |
| POST /v1/vram | Legacy portable, Main advertising elastic VRAM, and native v2. Acknowledgement measures no reclaimed bytes. Native rejects per-device requests. |
| POST /v1/kv/trim | Native v2 only. Acknowledged trim with unavailable slot observation is reported separately. Do not retry an uncertain mutation automatically. |
| POST /v1/chat/completions | One turn at a time. Unsupported options fail before dispatch. A chat without a verified tokenizer returns 501. A retired session returns 503. |

Set the request header `X-Tachylite-Evidence: 1` on GET /capabilities or GET /v1/status for a versioned snapshot in place of the legacy response. The snapshot reads the supervisor directly. Session and job identifiers are process-local. Compare monotonic timestamps only within that process. The lease revision is local. No external budget is inferred. The latest observation is attributed to one job. Null measurements are unavailable. Legacy zero counters or a GGUF container name do not establish measured tier traffic or precision.

An independent deadline guards the response even when the consumer stops polling it. The current local budgets are 2 seconds for a control reply and 300 seconds for a chat. The executor retains ownership until it actually returns. A deadline does not interrupt native FFI. The child driver has its own startup, write, frame, generation, STOP and reap limits. Cancellation signals STOP only if advertised. An ambiguous response retires the child and requires a clean launch. The server never retries a turn automatically. Untagged output emitted only after a later command by a misbehaving child cannot be correlated reliably.

## Portable chat profile

The legacy dialect requires an adjacent tokenizer.json whose JSON matches GGUF metadata `tokenizer.huggingface.json`, the complete indexed vocabulary, verified special markers and the matching EOS ID. Its exact plain ChatML template is defined in portable_worker.rs.

The two stock v0.2.42 dialects use the tokenizer embedded in the selected GGUF. No sidecar, Python process or template execution is required. Each dialect accepts one exact metadata profile. An unsupported profile disables chat and keeps status and supported controls available after the handshake. The worker never falls back to another dialect.

| Launch dialect | Qualified profile | Plain chat behaviour |
| --- | --- | --- |
| `v0.2.42-main` | Qwen4 35B A3B UD-IQ4_XS, original mapped shards or prepared 40-block trunk | Qwen4 split and whole-piece BPE lookup, reasoning off, empty thinking block. Both end markers terminate output. |
| `v0.2.42-muse` | Muse-Glimmer 1.5 30B GSQ-RCO IQ3_XXS | llama4 split, one BOS, lowest reasoning strength. Visible text must address the user. Named tool messages use the separate validated path. |

[gguf.rs](../../../tachylite-server/src/portable_worker/gguf.rs) reads at most 16 MiB and hashes the concatenation of the complete on-disk `general.architecture` and `tokenizer.*` entries in file order using SHA-256. Include the little-endian key length, key, type and entire encoded value for each entry. The digest binds the template, flags, token types, full indexed vocabulary, ordered merges and special IDs. A different field order also fails. This does not verify weights, packs or executable identity. A new profile needs reference comparisons and real inference checks.

[stock.rs](../../../tachylite-server/src/portable_worker/stock.rs) accepts an optional initial system instruction and plain user and assistant turns ending in a user question. Reserved markers and attempts to override Muse reasoning through a system instruction are refused. Both paths verify that the rendered prompt survives tokenization exactly. Muse uses its lowest available reasoning setting internally. Count all generated tokens, including hidden channels and delimiters, against the budget. A very short limit may yield empty text and `finish_reason=length`. A complete reply requires a recognized user channel. Do not send model output directly to a decoder before checking channel boundaries.

Build with `cargo build --release --locked --offline -p tachylite-server --features portable`. Use the launch forms above with a per-launch 64-hex-digit `--api-key`, IPv4 loopback, `--ctx-size 4096 --batch-size 256 --ple-io direct` and the matching model files. Authenticate every request. Wait for a 200 from /health. POST /v1/chat/completions with a budget such as 256 and set `stream` to true for SSE.

For the read-only parity test, set `TACHYLITE_QWEN4_GGUF` and `TACHYLITE_MUSE_GGUF` to the respective model paths and run `cargo test --locked --offline -p tachylite-server --features portable stock_gguf_token_ids_match_donor -- --ignored`. It checks both directions of dialect mismatch, multilingual text and the exact single-turn and history prompt IDs. It does not start a child or use the GPU.

### Portable tool calling

The stock dialects support an array of function tools and automatic choice. Omit `tool_choice` or use `auto`. Use `none` for plain turns without tool history. Forced or named choices are unsupported. Supply the same declarations for follow-ups and correlate each result with its preceding call via `tool_call_id`. Independent results are restored to call order. Each declaration has an object parameter schema. The implementation enforces declared keys, required fields, scalar types, enums and nested arrays or objects. Unsupported constraints are refused.

The client executes calls. The worker waits for a complete response before publishing a structured call to JSON or SSE. A truncated call cannot be dispatched. Private Muse messages stay hidden. See [prompt rendering](../../../tachylite-server/src/portable_worker/tool_prompt.rs), [admission](../../../tachylite-server/src/portable_worker/tools.rs) and [output validation](../../../tachylite-server/src/portable_worker/tools/response.rs). Use `cargo test --locked --offline -p tachylite-server --features portable -- --include-ignored` with both fixture variables to include the prompt and call checks.

Context is capped at the smaller launch and READY limit. The portable path forwards temperature, top-p, positive top-k and a nonzero seed where supported. Explicit seed zero, nonzero min-p, uncorrelated tool results, reasoning history, image input, template control markers and unsupported options are refused. Batch and PLE remain required legacy placeholders. Custom microbatch, nondefault native KV, unsupported draft modes and unsupported placement settings are rejected. Projector forwarding alone enables no image chat.

## Replay and proof limits

The supervisor retains the latest 128 lifecycle events and counts evictions. The terminal outcome lives separately. A complete replay requires one ordered epoch, matching operation IDs, a terminal result and release for each job, retirement and a cleanup observation. In-flight and overflowed histories are incomplete. Use [the synthetic sequence](../../../tachylite-server/tests/fixtures/worker_lifecycle_v1.json) and run `cargo test --locked --offline -p tachylite-server --features portable lifecycle_fixture_replays_and_rejects_contradictions`. The fixture tests do not load user weights.

The Rust native fixture uses test-only FFI functions. The companion C++ compile-time assertions exercise the helper shared by the real bridge. Neither loads a donor library. The portable process tests compile a small local Rust child. They exercise its pipes and exit status, without testing a real backend or process descendants.
