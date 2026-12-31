#pragma once
#include "miniprefix/request.h"
#include <algorithm>
#include <cmath>
#include <random>

namespace miniprefix::sampling {
inline double uniform() {
    thread_local std::mt19937 random(std::random_device{}());
    return std::generate_canonical<double, 53>(random);
}

// The caller validates logits and supplies a uniform draw in [0, 1).
inline TokenId
select(const std::vector<float>& logits, const GenerationOptions& options, double draw) {
    const auto best = std::max_element(logits.begin(), logits.end());
    const auto greedy = static_cast<TokenId>(best - logits.begin());
    if (!options.samples())
        return greedy;

    struct Candidate {
        double weight;
        TokenId token;
    };
    std::vector<Candidate> candidates;
    candidates.reserve(logits.size());
    double mass = 0;
    for (std::size_t i = 0; i < logits.size(); ++i) {
        const double weight = std::exp((double(logits[i]) - *best) / options.temperature);
        mass += weight;
        candidates.push_back({weight, static_cast<TokenId>(i)});
    }
    auto first = candidates.begin();
    if (options.top_p < 1) {
        // Retain the smallest prefix reaching top_p, including the crossing token.
        // Pop only that prefix into the tail instead of sorting the vocabulary.
        const double target = mass * options.top_p;
        if (target <= 1)
            return greedy;
        const auto less = [](const Candidate& a, const Candidate& b) {
            return a.weight == b.weight ? a.token > b.token : a.weight < b.weight;
        };
        std::make_heap(candidates.begin(), candidates.end(), less);
        first = candidates.end();
        mass = 0;
        while (first != candidates.begin() && mass < target) {
            std::pop_heap(candidates.begin(), first, less);
            mass += (--first)->weight;
        }
    }
    double remaining = draw * mass;
    for (; first != candidates.end(); ++first) {
        remaining -= first->weight;
        if (remaining < 0)
            return first->token;
    }
    return greedy; // Round-off at the upper endpoint.
}
} // namespace miniprefix::sampling
