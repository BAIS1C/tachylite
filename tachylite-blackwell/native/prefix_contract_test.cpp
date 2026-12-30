#include "prefix_contract.hpp"

using tachylite::prefix::match_and_bound;
using tachylite::prefix::valid_boundaries;

constexpr int32_t interior[] = {3};
constexpr int32_t zero[] = {0};
constexpr int32_t terminal[] = {4};
constexpr int32_t duplicate[] = {2, 2};
constexpr int32_t unordered[] = {3, 2};
constexpr int32_t other_interior[] = {2};

static_assert(valid_boundaries(3, 3, nullptr, 0));
static_assert(valid_boundaries(4, 3, interior, 1));
static_assert(valid_boundaries(3, 0, nullptr, 0));
static_assert(valid_boundaries(2, 0, nullptr, 0));
static_assert(valid_boundaries(0, 0, nullptr, 0));
static_assert(!valid_boundaries(3, 3, interior, 1));
static_assert(!valid_boundaries(4, 0, zero, 1));
static_assert(!valid_boundaries(4, 0, terminal, 1));
static_assert(!valid_boundaries(4, 0, duplicate, 2));
static_assert(!valid_boundaries(4, 0, unordered, 2));
static_assert(!valid_boundaries(4, 3, other_interior, 1));
static_assert(!valid_boundaries(4, 0, nullptr, 1));
static_assert(!valid_boundaries(4, -1, nullptr, 0));
static_assert(!valid_boundaries(4, 5, nullptr, 0));
static_assert(!valid_boundaries(-1, 0, nullptr, 0));
static_assert(!valid_boundaries(INT32_MAX, 0, nullptr, 0));

struct FixtureHistory {
    int32_t ids[8] = {10, 11, 12, 88};
    size_t count = 4;

    constexpr size_t size() const { return count; }
    constexpr int32_t operator[](size_t i) const { return ids[i]; }
    constexpr void resize(size_t keep) { count = keep; }
};

constexpr bool exact_replays_bound_history() {
    const int32_t input[] = {10, 11, 12, 99};
    FixtureHistory history;
    for (int32_t token = 1; token <= 3; ++token) {
        if (!match_and_bound(history, input, 3, 3) || history.size() != 3) return false;
        history.ids[history.count++] = token;
        if (history.size() != 4 || history[3] != token) return false;
    }
    return true;
}

constexpr bool mismatches_leave_history_unchanged() {
    const int32_t input[] = {10, 99, 12};
    FixtureHistory history;
    return !match_and_bound(history, input, 3, 3) &&
           !match_and_bound(history, history.ids, 3, 2) &&
           !match_and_bound(history, history.ids, 5, 5) &&
           history.size() == 4 && history[3] == 88;
}

static_assert(exact_replays_bound_history());
static_assert(mismatches_leave_history_unchanged());
