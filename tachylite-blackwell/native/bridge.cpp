#include "program/generate/run.hpp"
#include "program/serve/session_engine.hpp"
#include "basalt/core/checkpoint_transfer.hpp"
#include "basalt/core/model_file.hpp"
#include "basalt/kernels/sampler.hpp"
#include "basalt/model/adapter.hpp"
#include "basalt/program/options.hpp"
#include "basalt/program/tokenizer.hpp"
#include "prefix_contract.hpp"

#include <algorithm>
#include <climits>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <exception>
#include <string>
#include <vector>

using basalt::model::ModelSession;
using ReadyV2 = int32_t (*)(void* context, void* session, int32_t vocabulary);

extern "C" {

typedef struct TachyliteV2ModelInfo {
    char arch[64];
    char kv_precision[32];
    int32_t vocab_size;
    int32_t context_size;
    int32_t max_window;
    int32_t drafter_active;
    int32_t stop_tokens[8];
    int32_t n_stop_tokens;
} TachyliteV2ModelInfo;

typedef struct TachyliteV2ChatMessage {
    const char* role;
    const char* content;
    const char* reasoning_content;
    const char* tool_calls_json;
} TachyliteV2ChatMessage;

typedef struct TachyliteV2SampleParams {
    float temperature;
    float top_p;
    float min_p;
    int32_t top_k;
    uint64_t seed;
    uint64_t counter;
    int32_t greedy;
} TachyliteV2SampleParams;

typedef struct TachyliteV2CardExperts {
    int32_t device;
    int64_t slots;
    uint64_t bytes;
} TachyliteV2CardExperts;

typedef struct TachyliteV2Telemetry {
    int64_t kv_bytes;
    int64_t elastic_kv_ceiling;
    double off_card_expert_share;
    int64_t expert_hits;
    int64_t expert_lookups;
    int64_t expert_offloaded;
    int64_t expert_files;
    int32_t n_cards;
    int32_t max_window;
    int32_t drafter_active;
    TachyliteV2CardExperts cards[8];
} TachyliteV2Telemetry;

}  // extern "C"

namespace {

constexpr int32_t kAbiVersion = 2;
constexpr size_t kMaxCheckpointBytes = 512ULL * 1024ULL * 1024ULL;

struct BridgeSession {
    ModelSession* session = nullptr;
    basalt::model::LoadedModel* model = nullptr;
    const basalt::model::ModelAdapter* adapter = nullptr;
    basalt::program::CommonOptions* options = nullptr;
    basalt::core::ModelFile* model_file = nullptr;
    basalt::program::Tokenizer tokenizer;
    basalt::model::ModelAdapter::PreTokenizer pretokenizer{};
    bool tokenizer_loaded = false;
    int32_t vocab_size = 0;
    int32_t context_size = 0;
    bool drafter_active = false;
    std::string arch;
    std::string kv_precision;
    std::vector<int32_t> stop_tokens;
    std::vector<uint8_t> checkpoint;
    int32_t checkpoint_pos = 0;
    std::vector<int32_t> cached_tokens;
    bool unusable = false;
};

struct ActiveRun {
    ReadyV2 ready = nullptr;
    void* context = nullptr;
};

thread_local ActiveRun* g_active_run = nullptr;

int32_t status_code(const basalt::model::Result& result) {
    if (result.ok()) return 0;
    std::fprintf(stderr, "Tachylite v2: %s\n", result.message.c_str());
    return result.status == basalt::model::Status::Refused ? 2 : 1;
}

bool load_tokenizer(BridgeSession& bridge) {
    if (!bridge.model_file || !bridge.adapter) return false;
    std::vector<uint8_t> vj, mj, tj, cj;
    std::string err;
    if (!basalt::core::read_range(bridge.model_file->range("tokenizer/vocab.json"), vj, err) ||
        !basalt::core::read_range(bridge.model_file->range("tokenizer/merges.txt"), mj, err) ||
        !basalt::core::read_range(bridge.model_file->range("tokenizer/token_type.json"), tj, err)) {
        std::fprintf(stderr, "Tachylite v2 tokenizer read failed: %s\n", err.c_str());
        return false;
    }

    auto pre = bridge.adapter->pretokenizer();
    if (basalt::core::read_range(bridge.model_file->range("tokenizer/tokenizer.json"), cj, err)) {
        const std::string_view json(reinterpret_cast<const char*>(cj.data()), cj.size());
        auto named = [&](const basalt::model::ModelAdapter::PreTokenizer& candidate) {
            return candidate.name && candidate.name[0] != '\0' &&
                   json.find(std::string("\"pre\": \"") + candidate.name + "\"") != std::string_view::npos;
        };
        for (const auto& candidate : bridge.adapter->pretokenizers()) {
            if (named(candidate)) {
                pre = candidate;
                break;
            }
        }
    }

    bridge.pretokenizer = pre;
    bridge.tokenizer.set_pretokenize(pre.split);
    bridge.tokenizer.set_ignore_merges(pre.ignore_merges);
    bridge.tokenizer.set_sentencepiece(pre.sentencepiece);
    if (!bridge.tokenizer.load(
            std::string_view(reinterpret_cast<const char*>(vj.data()), vj.size()),
            std::string_view(reinterpret_cast<const char*>(mj.data()), mj.size()),
            std::string_view(reinterpret_cast<const char*>(tj.data()), tj.size()),
            err)) {
        std::fprintf(stderr, "Tachylite v2 tokenizer load failed: %s\n", err.c_str());
        return false;
    }
    bridge.tokenizer_loaded = true;
    return true;
}

bool save_prefix(BridgeSession& bridge, int32_t pos) {
    auto& session = *bridge.session;
    if (session.running_bytes() == 0) {
        bridge.checkpoint.clear();
        bridge.checkpoint_pos = pos;
        return true;
    }
    basalt::core::RunningState state;
    if (status_code(session.running_state(pos, true, state)) != 0 ||
        state.bytes() == 0 || state.bytes() > kMaxCheckpointBytes) {
        return false;
    }
    bridge.checkpoint.resize(state.bytes());
    std::memcpy(bridge.checkpoint.data(), state.head.data(), state.head.size());
    std::string error;
    if (!basalt::core::running_copy_out(state, bridge.checkpoint.data(), error)) {
        std::fprintf(stderr, "Tachylite v2 checkpoint save: %s\n", error.c_str());
        return false;
    }
    bridge.checkpoint_pos = pos;
    return true;
}

bool restore_prefix(BridgeSession& bridge, const int32_t* ids, int32_t pos) {
    if (bridge.checkpoint.empty() ||
        !tachylite::prefix::match_and_bound(bridge.cached_tokens, ids, pos, bridge.checkpoint_pos)) {
        return false;
    }

    // A failed or interrupted donor restore can have changed running state.
    // Only an ordinary position or token mismatch can fall back to cold prefill.
    bridge.unusable = true;
    auto& session = *bridge.session;
    basalt::core::RunningState state;
    if (status_code(session.running_state(pos, false, state)) != 0 ||
        state.bytes() != bridge.checkpoint.size()) {
        return false;
    }
    std::string error;
    if (!basalt::core::running_copy_in(state, bridge.checkpoint.data(), error)) {
        std::fprintf(stderr, "Tachylite v2 checkpoint restore: %s\n", error.c_str());
        return false;
    }
    if (status_code(session.running_restored(pos, bridge.checkpoint.data())) != 0 ||
        status_code(session.set_history(ids, pos)) != 0) {
        return false;
    }
    bridge.unusable = false;
    return true;
}

void copy_cstr(char* dst, size_t cap, const std::string& src) {
    if (!dst || cap == 0) return;
    const size_t n = std::min(src.size(), cap - 1);
    if (n > 0) std::memcpy(dst, src.data(), n);
    dst[n] = '\0';
}

void append_plain(std::string& text, std::vector<basalt::program::Tokenizer::Span>& plain, const char* s) {
    if (!s || s[0] == '\0') return;
    const size_t begin = text.size();
    text.append(s);
    const size_t end = text.size();
    if (end > begin) plain.push_back({begin, end});
}

void render_chat_prompt(
    const BridgeSession& bridge,
    const TachyliteV2ChatMessage* messages,
    size_t n_messages,
    const char* tools_json,
    int32_t enable_thinking,
    std::string& out_text,
    std::vector<basalt::program::Tokenizer::Span>& out_plain
) {
    out_text.clear();
    out_plain.clear();

    const bool has_tools = tools_json && tools_json[0] != '\0' && std::strcmp(tools_json, "null") != 0 &&
                           std::strcmp(tools_json, "[]") != 0;
    const std::string& arch = bridge.arch;

    if (arch == "gemma4") {
        for (size_t i = 0; i < n_messages; ++i) {
            const char* role = messages[i].role ? messages[i].role : "user";
            const char* mapped_role = std::strcmp(role, "assistant") == 0 ? "model" : role;
            out_text += "<|turn>";
            out_text += mapped_role;
            out_text += "\n";
            if (i == 0 && has_tools && std::strcmp(mapped_role, "system") == 0) {
                append_plain(out_text, out_plain, messages[i].content);
                out_text += "\n\nTools:\n";
                append_plain(out_text, out_plain, tools_json);
            } else {
                append_plain(out_text, out_plain, messages[i].content);
            }
            out_text += "<turn|>\n";
        }
        out_text += "<|turn>model\n";
        out_text += enable_thinking ? "<|channel>thought\n" : "<|channel>thought\n<channel|>";
        return;
    }

    if (arch == "inkling2") {
        for (size_t i = 0; i < n_messages; ++i) {
            const char* role = messages[i].role ? messages[i].role : "user";
            if (std::strcmp(role, "system") == 0 || std::strcmp(role, "developer") == 0) {
                out_text += "<|message_system|>";
                append_plain(out_text, out_plain, messages[i].content);
                if (has_tools && i == 0) {
                    out_text += "\nTools:\n";
                    append_plain(out_text, out_plain, tools_json);
                }
                out_text += "<|end_message|>";
            } else if (std::strcmp(role, "assistant") == 0) {
                out_text += "<|message_model|>";
                if (messages[i].reasoning_content && messages[i].reasoning_content[0] != '\0') {
                    out_text += "<|content_thinking|>";
                    append_plain(out_text, out_plain, messages[i].reasoning_content);
                    out_text += "<|end_message|><|message_model|>";
                }
                out_text += "<|content_text|>";
                append_plain(out_text, out_plain, messages[i].content);
                out_text += "<|end_message|>";
            } else {
                out_text += "<|message_user|>";
                append_plain(out_text, out_plain, messages[i].content);
                out_text += "<|end_message|>";
            }
        }
        out_text += "<|message_model|>";
        out_text += enable_thinking ? "<|content_thinking|>" : "<|content_text|>";
        return;
    }

    if (arch == "deepseek41") {
        const std::string ds_bos = "<\xef\xbd\x9c" "begin\xe2\x96\x81" "of\xe2\x96\x81" "sentence\xef\xbd\x9c>";
        const std::string ds_user = "<\xef\xbd\x9c" "User\xef\xbd\x9c>";
        const std::string ds_asst = "<\xef\xbd\x9c" "Assistant\xef\xbd\x9c>";
        const std::string ds_eos = "<\xef\xbd\x9c" "end\xe2\x96\x81" "of\xe2\x96\x81" "sentence\xef\xbd\x9c>";
        out_text += ds_bos;
        size_t idx = 0;
        if (idx < n_messages && messages[idx].role &&
            (std::strcmp(messages[idx].role, "system") == 0 || std::strcmp(messages[idx].role, "developer") == 0)) {
            append_plain(out_text, out_plain, messages[idx].content);
            ++idx;
        }
        if (has_tools) {
            out_text += "\n\nTools:\n";
            append_plain(out_text, out_plain, tools_json);
        }
        for (; idx < n_messages; ++idx) {
            const char* role = messages[idx].role ? messages[idx].role : "user";
            if (std::strcmp(role, "assistant") == 0) {
                out_text += ds_asst;
                if (messages[idx].reasoning_content && messages[idx].reasoning_content[0] != '\0') {
                    out_text += "<think>\n";
                    append_plain(out_text, out_plain, messages[idx].reasoning_content);
                    out_text += "\n</think>\n";
                }
                append_plain(out_text, out_plain, messages[idx].content);
                out_text += ds_eos;
            } else {
                out_text += ds_user;
                append_plain(out_text, out_plain, messages[idx].content);
            }
        }
        out_text += ds_asst;
        out_text += enable_thinking ? "<think>\n" : "</think>\n";
        return;
    }

    // Qwen family (qwen4exp, qwen35, qwen35moe)
    std::string sys_merged;
    size_t idx = 0;
    while (idx < n_messages && messages[idx].role &&
           (std::strcmp(messages[idx].role, "system") == 0 || std::strcmp(messages[idx].role, "developer") == 0)) {
        if (messages[idx].content && messages[idx].content[0] != '\0') {
            if (!sys_merged.empty()) sys_merged += "\n";
            sys_merged += messages[idx].content;
        }
        ++idx;
    }
    if (arch == "qwen4exp" && !enable_thinking && !has_tools) {
        out_text += "<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n";
    }
    if (!sys_merged.empty() || has_tools) {
        out_text += "<|im_start|>system\n";
        if (has_tools) {
            out_text += "# Tools\n\nYou have access to the following functions:\n\n<tools>\n";
            append_plain(out_text, out_plain, tools_json);
            out_text += "\n</tools>\n\nIf you choose to call a function ONLY reply in the following format with NO suffix:\n\n"
                        "<tool_call>\n<function=example_function_name>\n<parameter=example_parameter_1>\nvalue_1\n</parameter>\n</function>\n</tool_call>";
            if (!sys_merged.empty()) out_text += "\n\n";
        }
        append_plain(out_text, out_plain, sys_merged.c_str());
        out_text += "<|im_end|>\n";
    }
    for (; idx < n_messages; ++idx) {
        const char* role = messages[idx].role ? messages[idx].role : "user";
        out_text += "<|im_start|>";
        out_text += role;
        out_text += "\n";
        if (std::strcmp(role, "assistant") == 0) {
            if (messages[idx].reasoning_content && messages[idx].reasoning_content[0] != '\0') {
                out_text += "<think>\n";
                append_plain(out_text, out_plain, messages[idx].reasoning_content);
                out_text += "\n</think>\n\n";
            } else {
                out_text += "<think></think>";
            }
            append_plain(out_text, out_plain, messages[idx].content);
        } else if (std::strcmp(role, "tool") == 0) {
            out_text += "<tool_response>\n";
            append_plain(out_text, out_plain, messages[idx].content);
            out_text += "\n</tool_response>";
        } else {
            append_plain(out_text, out_plain, messages[idx].content);
        }
        out_text += "<|im_end|>\n";
    }
    out_text += "<|im_start|>assistant\n";
    out_text += enable_thinking ? "<think>\n" : "<think></think>";
}

}  // namespace

namespace basalt::program::serve {
int tachylite_session(
    CommonOptions& options,
    basalt::core::ModelFile& file,
    const basalt::model::ModelAdapter& adapter,
    basalt::model::Started& started
) {
    if (!g_active_run || !g_active_run->ready || started.sessions.empty() || !started.model) return 1;
    const auto vocab = started.model->desc().n_vocab;
    if (vocab <= 0 || vocab > INT32_MAX) return 1;
    if (auto result = started.sessions[0]->prepare(); !result.ok()) return status_code(result);

    BridgeSession bridge;
    bridge.session = started.sessions[0].get();
    bridge.model = started.model.get();
    bridge.adapter = &adapter;
    bridge.options = &options;
    bridge.model_file = &file;
    bridge.vocab_size = static_cast<int32_t>(vocab);
    bridge.context_size = static_cast<int32_t>(std::min<int64_t>(options.max_context, INT32_MAX));
    bridge.drafter_active = options.spec >= 2 && bridge.session->max_window() > 1;
    bridge.arch = adapter.arch() ? adapter.arch() : "";
    bridge.kv_precision = options.kv.empty() ? "fp16" : options.kv;
    for (int64_t eos : options.eos_ids) {
        if (eos >= 0 && eos <= INT32_MAX) {
            bridge.stop_tokens.push_back(static_cast<int32_t>(eos));
        }
    }
    if (!load_tokenizer(bridge)) return 1;

    return g_active_run->ready(g_active_run->context, &bridge, bridge.vocab_size);
}
}  // namespace basalt::program::serve

extern "C" {

__declspec(dllexport) int32_t tachylite_v2_abi_version() noexcept {
    return kAbiVersion;
}

__declspec(dllexport) int32_t tachylite_v2_run(
    int argc,
    char** argv,
    ReadyV2 ready,
    void* ctx
) noexcept {
    if (g_active_run || !ready) return 1;
    ActiveRun run{ready, ctx};
    struct ClearRun {
        ~ClearRun() { g_active_run = nullptr; }
    } clear;
    g_active_run = &run;
    try {
        return basalt::program::generate::run(argc, argv);
    } catch (const std::exception& error) {
        std::fprintf(stderr, "Tachylite v2 run: %s\n", error.what());
        return 1;
    } catch (...) {
        return 1;
    }
}

__declspec(dllexport) int32_t tachylite_v2_model_info(
    void* raw,
    TachyliteV2ModelInfo* out_info
) noexcept {
    try {
        if (!raw || !out_info) return 1;
        const auto& bridge = *static_cast<const BridgeSession*>(raw);
        std::memset(out_info, 0, sizeof(*out_info));
        copy_cstr(out_info->arch, sizeof(out_info->arch), bridge.arch);
        copy_cstr(out_info->kv_precision, sizeof(out_info->kv_precision), bridge.kv_precision);
        out_info->vocab_size = bridge.vocab_size;
        out_info->context_size = bridge.context_size;
        out_info->max_window = bridge.session ? bridge.session->max_window() : 1;
        out_info->drafter_active = bridge.drafter_active ? 1 : 0;
        const int32_t n_stop = static_cast<int32_t>(std::min<size_t>(bridge.stop_tokens.size(), 8));
        out_info->n_stop_tokens = n_stop;
        for (int32_t i = 0; i < n_stop; ++i) {
            out_info->stop_tokens[i] = bridge.stop_tokens[static_cast<size_t>(i)];
        }
        return 0;
    } catch (...) {
        return 1;
    }
}

__declspec(dllexport) int32_t tachylite_v2_format_chat(
    void* raw,
    const TachyliteV2ChatMessage* messages,
    size_t n_messages,
    const char* tools_json,
    int32_t enable_thinking,
    int32_t* out_ids,
    size_t out_cap,
    size_t* out_len
) noexcept {
    try {
        if (!raw || !out_len || (n_messages > 0 && !messages)) return 1;
        auto& bridge = *static_cast<BridgeSession*>(raw);
        if (!bridge.tokenizer_loaded) return 1;

        std::string text;
        std::vector<basalt::program::Tokenizer::Span> plain;
        render_chat_prompt(bridge, messages, n_messages, tools_json, enable_thinking, text, plain);

        std::vector<int32_t> ids;
        std::string err;
        if (!bridge.tokenizer.encode(text, true, plain, {}, ids, err)) {
            std::fprintf(stderr, "Tachylite v2 format_chat: %s\n", err.c_str());
            return 1;
        }
        *out_len = ids.size();
        if (!out_ids || out_cap < ids.size()) {
            return 2;
        }
        if (!ids.empty()) {
            std::memcpy(out_ids, ids.data(), ids.size() * sizeof(int32_t));
        }
        return 0;
    } catch (...) {
        return 1;
    }
}

__declspec(dllexport) int32_t tachylite_v2_encode_text(
    void* raw,
    const char* text,
    int32_t allow_special,
    int32_t* out_ids,
    size_t out_cap,
    size_t* out_len
) noexcept {
    try {
        if (!raw || !text || !out_len) return 1;
        auto& bridge = *static_cast<BridgeSession*>(raw);
        if (!bridge.tokenizer_loaded) return 1;
        std::vector<int32_t> ids;
        std::string err;
        if (!bridge.tokenizer.encode(std::string(text), allow_special != 0, {}, {}, ids, err)) {
            std::fprintf(stderr, "Tachylite v2 encode_text: %s\n", err.c_str());
            return 1;
        }
        *out_len = ids.size();
        if (!out_ids || out_cap < ids.size()) {
            return 2;
        }
        if (!ids.empty()) {
            std::memcpy(out_ids, ids.data(), ids.size() * sizeof(int32_t));
        }
        return 0;
    } catch (...) {
        return 1;
    }
}

__declspec(dllexport) int32_t tachylite_v2_detokenize(
    void* raw,
    const int32_t* tokens,
    size_t n_tokens,
    int32_t include_special,
    char* out_buf,
    size_t out_cap,
    size_t* out_len
) noexcept {
    try {
        if (!raw || !out_len || (n_tokens > 0 && !tokens)) return 1;
        const auto& bridge = *static_cast<const BridgeSession*>(raw);
        if (!bridge.tokenizer_loaded) return 1;

        std::string decoded;
        for (size_t i = 0; i < n_tokens; ++i) {
            const int32_t id = tokens[i];
            if (id < 0 || id >= bridge.vocab_size) return 1;
            if (!include_special && bridge.tokenizer.is_special(id)) continue;
            decoded += bridge.tokenizer.token_bytes(id);
        }
        if (bridge.pretokenizer.sentencepiece) {
            // Convert SentencePiece U+2581 space marker ("\xe2\x96\x81") to ASCII space.
            const std::string spm_space = "\xe2\x96\x81";
            size_t pos = 0;
            while ((pos = decoded.find(spm_space, pos)) != std::string::npos) {
                decoded.replace(pos, spm_space.size(), 1, ' ');
                pos += 1;
            }
        }
        *out_len = decoded.size();
        if (!out_buf || out_cap < decoded.size()) {
            return 2;
        }
        if (!decoded.empty()) {
            std::memcpy(out_buf, decoded.data(), decoded.size());
        }
        return 0;
    } catch (...) {
        return 1;
    }
}

__declspec(dllexport) int32_t tachylite_v2_prepare_chat(
    void* raw,
    const int32_t* ids,
    int32_t count,
    int32_t reuse,
    int32_t cache,
    const int32_t* boundaries,
    size_t n_boundaries,
    int32_t* cached,
    size_t* checkpoint_bytes
) noexcept {
    try {
        if (!raw || !cached || !checkpoint_bytes || (count > 0 && !ids) ||
            !tachylite::prefix::valid_boundaries(count, reuse, boundaries, n_boundaries)) return 1;
        auto& bridge = *static_cast<BridgeSession*>(raw);
        if (bridge.unusable) return 1;
        auto& session = *bridge.session;

        *cached = 0;
        *checkpoint_bytes = 0;
        if (const int32_t rc = status_code(session.kv_back(count + 1)); rc != 0) return rc;

        const int32_t start = (reuse > 0 && restore_prefix(bridge, ids, reuse)) ? reuse : 0;
        if (bridge.unusable) return 1;
        *cached = start;
        if (start == count && count > 0) {
            *checkpoint_bytes = bridge.checkpoint.size();
            return 0;
        }

        bridge.checkpoint_pos = 0;
        int32_t pos = start;
        for (size_t i = 0; i <= n_boundaries; ++i) {
            const int32_t end = (i == n_boundaries) ? count : boundaries[i];
            if (end <= pos) continue;
            basalt::model::PrefillRequest request;
            request.tokens = ids + pos;
            request.pos = pos;
            request.n_tokens = end - pos;
            request.total_tokens = end - pos;
            request.rows_after = 0;
            const auto result = session.prefill_chunk(request);
            session.end_prompt();
            if (!result.ok()) return status_code(result);
            pos = end;
        }

        if (count == 0) {
            bridge.cached_tokens.clear();
        } else {
            bridge.cached_tokens.assign(ids, ids + count);
        }
        if (cache && count > 0 && !save_prefix(bridge, count)) {
            bridge.checkpoint.clear();
            bridge.checkpoint_pos = 0;
        }
        if (bridge.checkpoint_pos > 0) {
            *checkpoint_bytes = bridge.checkpoint.size();
        }
        return 0;
    } catch (...) {
        return 1;
    }
}

__declspec(dllexport) int32_t tachylite_v2_decode_step(
    void* raw,
    int32_t anchor,
    int32_t pos,
    int32_t use_draft,
    const TachyliteV2SampleParams* sampling,
    int32_t* out_tokens,
    int32_t out_cap,
    int32_t* out_count,
    int32_t* out_draft_offered,
    int32_t* out_draft_accepted
) noexcept {
    try {
        if (!raw || !out_tokens || out_cap <= 0 || !out_count) return 1;
        auto& bridge = *static_cast<BridgeSession*>(raw);
        if (bridge.unusable) return 1;
        auto& session = *bridge.session;

        const bool is_greedy = !sampling || sampling->greedy != 0 || sampling->temperature <= 0.0f;
        basalt::kernels::SamplerParams sp;
        if (!is_greedy) {
            sp.greedy = false;
            sp.temperature = sampling->temperature;
            sp.top_p = sampling->top_p > 0.0f ? sampling->top_p : 1.0f;
            sp.min_p = sampling->min_p >= 0.0f ? sampling->min_p : 0.0f;
            sp.top_k = sampling->top_k;
            sp.seed = sampling->seed;
            sp.counter = sampling->counter;
            sp.draw_drafts = false;
        }

        const int max_win = std::max(1, std::min(session.max_window(), out_cap));
        std::vector<int32_t> window(static_cast<size_t>(max_win));
        std::vector<int32_t> rows(static_cast<size_t>(max_win), -1);
        window[0] = anchor;

        int n_draft = 0;
        if (use_draft != 0 && max_win > 1) {
            const basalt::model::Result dres = session.draft_begin(anchor, pos, max_win - 1);
            if (dres.ok()) {
                std::vector<float> conf(static_cast<size_t>(max_win - 1));
                const basalt::model::Result er =
                    session.draft_end(window.data() + 1, conf.data(), max_win - 1, n_draft, {});
                if (!er.ok() && er.status != basalt::model::Status::NotImplemented) {
                    return status_code(er);
                }
            } else if (dres.status != basalt::model::Status::NotImplemented) {
                return status_code(dres);
            }
        }
        n_draft = std::max(0, std::min(n_draft, max_win - 1));
        const int T = 1 + n_draft;

        if (const int32_t rc = status_code(session.kv_back(pos + T)); rc != 0) return rc;
        if (const int32_t rc = status_code(session.round_begin(1)); rc != 0) return rc;

        basalt::model::DecodeRequest request;
        request.tokens = window.data();
        request.n_tokens = T;
        request.pos = pos;
        request.sampling = is_greedy ? nullptr : &sp;
        if (T > 1) {
            request.row_tokens = rows.data();
        } else {
            request.next_token = rows.data();
        }
        int tree_acc = -1;
        if (T > 1) request.tree_accepted = &tree_acc;

        if (const int32_t rc = status_code(session.decode_window(request)); rc != 0) return rc;

        int accepted = 0;
        if (T > 1) {
            if (tree_acc >= 0) {
                accepted = std::min(tree_acc, T - 1);
            } else {
                while (accepted < T - 1 && window[static_cast<size_t>(accepted + 1)] == rows[static_cast<size_t>(accepted)]) {
                    ++accepted;
                }
            }
        }
        const int kept = std::min(accepted + 1, out_cap);
        ModelSession* sessions[] = {&session};
        if (const int32_t rc = status_code(session.decode_kept(sessions, &kept, 1)); rc != 0) return rc;

        for (int i = 0; i < kept; ++i) {
            out_tokens[i] = rows[static_cast<size_t>(i)];
            bridge.cached_tokens.push_back(rows[static_cast<size_t>(i)]);
        }
        *out_count = kept;
        if (out_draft_offered) *out_draft_offered = n_draft;
        if (out_draft_accepted) *out_draft_accepted = accepted;
        return 0;
    } catch (...) {
        return 1;
    }
}

__declspec(dllexport) int32_t tachylite_v2_kv_trim(void* raw, int64_t positions) noexcept {
    try {
        if (!raw || positions < 0) return 1;
        auto& bridge = *static_cast<BridgeSession*>(raw);
        if (bridge.unusable) return 1;
        auto& session = *bridge.session;
        bridge.unusable = true;
        (void) session.trim_kv(positions);
        session.kv_trim(positions);
        session.kv_room_take();
        const size_t keep = static_cast<size_t>(positions);
        if (bridge.cached_tokens.size() > keep) {
            bridge.cached_tokens.resize(keep);
        }
        if (bridge.checkpoint_pos > positions) {
            bridge.checkpoint.clear();
            bridge.checkpoint_pos = 0;
        }
        bridge.unusable = false;
        return 0;
    } catch (...) {
        return 1;
    }
}

__declspec(dllexport) int32_t tachylite_v2_set_vram_reserve(
    void* raw,
    int64_t mib,
    int64_t* out_slots
) noexcept {
    try {
        if (!raw || !out_slots) return 1;
        auto& bridge = *static_cast<BridgeSession*>(raw);
        int64_t slots = -1;
        const int32_t rc = status_code(bridge.session->set_vram_reserve(mib, slots));
        *out_slots = slots;
        return rc;
    } catch (...) {
        return 1;
    }
}

__declspec(dllexport) int32_t tachylite_v2_set_low_memory(
    void* raw,
    int32_t low,
    int64_t* out_slots
) noexcept {
    try {
        if (!raw || !out_slots) return 1;
        auto& bridge = *static_cast<BridgeSession*>(raw);
        int64_t slots = -1;
        const int32_t rc = status_code(bridge.session->set_low_memory(low != 0, slots));
        *out_slots = slots;
        return rc;
    } catch (...) {
        return 1;
    }
}

__declspec(dllexport) int32_t tachylite_v2_telemetry(
    void* raw,
    TachyliteV2Telemetry* out_stats
) noexcept {
    try {
        if (!raw || !out_stats) return 1;
        const auto& bridge = *static_cast<const BridgeSession*>(raw);
        auto& session = *bridge.session;
        std::memset(out_stats, 0, sizeof(*out_stats));

        // -1: the session does not say.
        const auto kv_cards = session.kv_by_card();
        out_stats->kv_bytes = kv_cards.empty() ? -1 : 0;
        for (const auto& card : kv_cards) out_stats->kv_bytes += static_cast<int64_t>(card.bytes);
        out_stats->elastic_kv_ceiling = session.kv_ceiling();
        out_stats->off_card_expert_share = session.off_card_expert_share();

        const auto counts = session.expert_counts();
        out_stats->expert_hits = counts.hits;
        out_stats->expert_lookups = counts.lookups;
        out_stats->expert_offloaded = counts.offloaded;
        out_stats->expert_files = counts.files;

        const auto cards = session.experts_by_card();
        const int32_t n_cards = static_cast<int32_t>(std::min<size_t>(cards.size(), 8));
        out_stats->n_cards = n_cards;
        for (int32_t i = 0; i < n_cards; ++i) {
            out_stats->cards[i].device = cards[static_cast<size_t>(i)].device;
            out_stats->cards[i].slots = cards[static_cast<size_t>(i)].slots;
            out_stats->cards[i].bytes = cards[static_cast<size_t>(i)].bytes;
        }
        out_stats->max_window = session.max_window();
        out_stats->drafter_active = bridge.drafter_active ? 1 : 0;
        return 0;
    } catch (...) {
        return 1;
    }
}

}  // extern "C"
