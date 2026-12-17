#pragma once

// ALDRISE W8 adaptive verify width (port of w8c_adapt.cuh's host policy).
// The proposal tree's reach is exp(path log-probability). Summing it estimates the expected
// accepted length including the bonus; the highest-reach nodes are kept, breaking ties in DFS
// order. A child's reach is bounded by its parent's, so the retained set is ancestor closed.
#include <algorithm>
#include <cstdint>

namespace infernix::models::qwen4_exp::detail::w8 {

struct Choice {
    int m           = 0;
    unsigned keep   = 0;
    float mass      = 0.0F;
};

inline Choice choose(const float* reach, int n) {
    if (reach == nullptr || n < 12 || n > 32) { return {n, 0, 0.0F}; }
    float mass = 0.0F;
    int order[32];
    for (int i = 0; i < n; ++i) {
        if (!(reach[i] >= 0.0F && reach[i] <= 1.0F) || (!i && reach[i] != 1.0F)) { return {n, 0, 0.0F}; }
        mass += reach[i];
        order[i] = i;
    }
    const int m = (mass <= 3.5F || n < 16) ? 12 : ((mass < 6.0F || n < 24) ? 16 : 24);
    if (m == n) { return {m, 0, mass}; }
    std::partial_sort(order, order + m, order + n, [reach](int a, int b) {
        return reach[a] != reach[b] ? reach[a] > reach[b] : a < b;
    });
    unsigned keep = 0;
    for (int t = 0; t < m; ++t) { keep |= 1u << order[t]; }
    return {m, keep, mass};
}

} // namespace infernix::models::qwen4_exp::detail::w8
