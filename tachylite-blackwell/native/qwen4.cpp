#include "program/generate/run.hpp"
#include "program/serve/session_engine.hpp"
#include "basalt/core/checkpoint_transfer.hpp"

#include <cstdio>
#include <cstring>
#include <exception>

using basalt::model::ModelSession;
using Ready = int (*)(void* context, void* session, int32_t vocabulary);

namespace {
struct Callback {
    Ready ready;
    void* context;
    std::vector<uint8_t> checkpoint;
    int32_t checkpoint_pos = 0;
};
thread_local Callback* active = nullptr;
constexpr size_t max_checkpoint_bytes = 256 * 1024 * 1024;

int status(const basalt::model::Result& result) {
    if (result.ok()) return 0;
    std::fprintf(stderr, "Tachylite Qwen4: %s\n", result.message.c_str());
    return 1;
}

bool save_prefix(ModelSession& session, int32_t pos, Callback& callback) {
    basalt::core::RunningState state;
    if (status(session.running_state(pos, true, state)) != 0 ||
        state.bytes() == 0 || state.bytes() > max_checkpoint_bytes)
        return false;
    callback.checkpoint.resize(state.bytes());
    std::memcpy(callback.checkpoint.data(), state.head.data(), state.head.size());
    std::string error;
    if (!basalt::core::running_copy_out(state, callback.checkpoint.data(), error)) {
        std::fprintf(stderr, "Tachylite Qwen4 checkpoint save: %s\n", error.c_str());
        return false;
    }
    callback.checkpoint_pos = pos;
    return true;
}

bool restore_prefix(ModelSession& session, const int32_t* ids, int32_t pos, const Callback& callback) {
    if (callback.checkpoint_pos != pos) return false;
    basalt::core::RunningState state;
    if (status(session.running_state(pos, false, state)) != 0 || state.bytes() != callback.checkpoint.size())
        return false;
    std::string error;
    if (!basalt::core::running_copy_in(state, callback.checkpoint.data(), error)) {
        std::fprintf(stderr, "Tachylite Qwen4 checkpoint restore: %s\n", error.c_str());
        return false;
    }
    return status(session.running_restored(pos, callback.checkpoint.data())) == 0 &&
           status(session.set_history(ids, pos)) == 0;
}
}  // namespace

namespace basalt::program::serve {
int tachylite_session(CommonOptions&, basalt::core::ModelFile&, const basalt::model::ModelAdapter&,
                     basalt::model::Started& started) {
    if (!active || started.sessions.size() != 1 || !started.model) return 1;
    const auto vocab = started.model->desc().n_vocab;
    if (vocab <= 0 || vocab > INT32_MAX) return 1;
    if (auto result = started.sessions[0]->prepare(); !result.ok()) return status(result);
    return active->ready(active->context, started.sessions[0].get(), static_cast<int32_t>(vocab));
}
}  // namespace basalt::program::serve

extern "C" __declspec(dllexport) int tachylite_qwen4_run(int argc, char** argv, Ready ready, void* context) noexcept {
    if (active || !ready) return 1;
    Callback callback{ready, context, {}};
    struct ClearCallback { ~ClearCallback() { active = nullptr; } } clear;
    active = &callback;
    try {
        return basalt::program::generate::run(argc, argv);
    } catch (const std::exception& error) {
        std::fprintf(stderr, "Tachylite Qwen4 load: %s\n", error.what());
        return 1;
    } catch (...) {
        return 1;
    }
}

extern "C" __declspec(dllexport) int tachylite_qwen4_prepare_chat(
    void* raw, const int32_t* ids, int32_t count, int32_t reuse, int32_t cache,
    const int32_t* boundaries, size_t n_boundaries, int32_t* cached, size_t* checkpoint_bytes) noexcept {
    try {
        auto& session = *static_cast<ModelSession*>(raw);
        if (!active || count < 0 || reuse < 0 || reuse > count) return 1;
        bool is_boundary = reuse == 0 || reuse == count;
        int32_t previous = 0;
        for (size_t i = 0; i < n_boundaries; ++i) {
            if (boundaries[i] <= previous || boundaries[i] >= count) return 1;
            previous = boundaries[i];
            is_boundary |= reuse == previous;
        }
        if (!is_boundary) return 1;
        *cached = 0;
        *checkpoint_bytes = 0;
        if (auto result = session.kv_back(count + 1); !result.ok()) return status(result);
        const int32_t start = reuse > 0 && restore_prefix(session, ids, reuse, *active) ? reuse : 0;
        *cached = start;
        if (start == count && count > 0) {
            *checkpoint_bytes = active->checkpoint.size();
            return 0;
        }
        active->checkpoint_pos = 0;
        int32_t pos = start;
        for (size_t i = 0; i <= n_boundaries; ++i) {
            const int32_t end = i == n_boundaries ? count : boundaries[i];
            if (end <= pos) continue;
            basalt::model::PrefillRequest request;
            request.tokens = ids + pos;
            request.pos = pos;
            request.n_tokens = end - pos;
            // Replaying the same segment uses the same prefill extent. The
            // model can read the anchor at ids[end], which is in the prompt.
            request.total_tokens = end - pos;
            request.rows_after = 0;
            const auto result = session.prefill_chunk(request);
            session.end_prompt();
            if (!result.ok()) return status(result);
            pos = end;
        }
        if (cache && count > 0 && !save_prefix(session, count, *active)) active->checkpoint.clear();
        if (active->checkpoint_pos > 0) *checkpoint_bytes = active->checkpoint.size();
        return 0;
    } catch (...) {
        return 1;
    }
}

extern "C" __declspec(dllexport) int tachylite_qwen4_prepare_turn(
    void* raw, const int32_t* ids, int32_t count, int32_t reuse, int32_t cache,
    int32_t* cached, size_t* checkpoint_bytes) noexcept {
    return tachylite_qwen4_prepare_chat(raw, ids, count, reuse, cache, nullptr, 0, cached, checkpoint_bytes);
}

extern "C" __declspec(dllexport) int tachylite_qwen4_prefill(void* raw, const int32_t* ids, int32_t count) noexcept {
    int32_t cached = 0;
    size_t bytes = 0;
    return tachylite_qwen4_prepare_turn(raw, ids, count, 0, 0, &cached, &bytes);
}

extern "C" __declspec(dllexport) int tachylite_qwen4_decode(void* raw, int32_t token, int32_t pos, int32_t* next) noexcept {
    try {
        auto& session = *static_cast<ModelSession*>(raw);
        if (auto result = session.kv_back(pos + 1); !result.ok()) return status(result);
        if (auto result = session.round_begin(1); !result.ok()) return status(result);
        basalt::model::DecodeRequest request;
        request.tokens = &token;
        request.n_tokens = 1;
        request.pos = pos;
        request.next_token = next;
        if (auto result = session.decode_window(request); !result.ok()) return status(result);
        ModelSession* sessions[] = {&session};
        const int kept = 1;
        return status(session.decode_kept(sessions, &kept, 1));
    } catch (...) {
        return 1;
    }
}
