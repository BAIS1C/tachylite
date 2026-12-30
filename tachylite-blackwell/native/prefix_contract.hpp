#pragma once

#include <stddef.h>
#include <stdint.h>

namespace tachylite::prefix {

constexpr bool valid_boundaries(int32_t count, int32_t reuse, const int32_t* cuts, size_t n_cuts) {
    if (count < 0 || count == INT32_MAX || reuse < 0 || reuse > count) return false;
    bool is_boundary = reuse == 0 || reuse == count;
    int32_t previous = 0;
    for (size_t i = 0; i < n_cuts; ++i) {
        if (!cuts || cuts[i] <= previous || cuts[i] >= count) return false;
        previous = cuts[i];
        is_boundary |= reuse == previous;
    }
    return is_boundary;
}

template <typename History>
constexpr bool match_and_bound(History& history, const int32_t* ids, int32_t pos, int32_t saved_pos) {
    if (!ids || pos <= 0 || saved_pos != pos || static_cast<size_t>(pos) > history.size()) return false;
    const size_t keep = static_cast<size_t>(pos);
    for (size_t i = 0; i < keep; ++i) {
        if (ids[i] != history[i]) return false;
    }
    history.resize(keep);
    return true;
}

}  // namespace tachylite::prefix
