#pragma once

#include "tinyinfer/backend/cpu/incremental_decode.h"

namespace tinyinfer::cpu {

// Offline ablation only. Swap one matrix between two exclusively owned K4
// plans from the same checkpoint. Swap it back after destroying the context.
class Int4Probe {
public:
    static void exchange(DecoderPlan& a, DecoderPlan& b, std::size_t layer, Projection kind);
};

} // namespace tinyinfer::cpu
