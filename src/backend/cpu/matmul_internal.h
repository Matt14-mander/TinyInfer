#pragma once

#include "tinyinfer/backend/cpu/matmul_kernel.h"
#include <algorithm>
#include <atomic>
#include <stdexcept>

namespace tinyinfer::cpu {

namespace matmul_detail {
inline void
validate_packed_matmul(const Tensor& lhs, const PackedMatMulRhs& rhs, const Tensor& output) {
    if (rhs.preinterleaved())
        throw std::invalid_argument("preinterleaved weights require INT8 activations");
    if (lhs.dtype() != DataType::Float32 || output.dtype() != DataType::Float32) {
        throw std::invalid_argument("CPU packed MatMul supports only float32 tensors");
    }
    if (lhs.rank() != 2 || output.rank() != 2) {
        throw std::invalid_argument("CPU packed MatMul expects rank-2 tensors");
    }
    if (static_cast<std::size_t>(lhs.shape()[1]) != rhs.inner()) {
        throw std::invalid_argument("CPU packed MatMul inner dimensions must match");
    }
    if (output.shape()[0] != lhs.shape()[0] ||
        static_cast<std::size_t>(output.shape()[1]) != rhs.columns()) {
        throw std::invalid_argument("CPU packed MatMul output shape is incorrect");
    }
    if (!output.is_contiguous()) {
        throw std::invalid_argument("CPU packed MatMul output must be contiguous");
    }
}

template <class Fn>
void split_columns(ThreadPool* pool,
                   std::size_t rows,
                   const PackedMatMulRhs& rhs,
                   std::size_t tile,
                   Fn fn,
                   std::size_t requested = 0) {
    const auto n = rhs.columns();
    if (!pool || pool->size() == 1 || n <= tile)
        return fn(0, n);
    const auto tiles = 1 + (n - 1) / tile;
    // INT8 reduces traffic but still performs the full FP32 MAC count.
    const auto team = requested
                          ? std::min({requested, pool->size(), tiles})
                          : projection_threads(*pool, rows, rhs.inner() * n * sizeof(float), tiles);
    if (team == 1)
        return fn(0, n);
    // Claim independent tiles on demand so faster cores can take extra
    // columns. No reduction crosses a worker boundary.
    if (pool->policy() == ThreadPolicy::Hybrid && rows >= 16) {
        std::atomic<std::size_t> next{0};
        pool->parallel_for(
            team,
            [&](std::size_t, std::size_t) {
                for (;;) {
                    const auto index = next.fetch_add(1, std::memory_order_relaxed);
                    if (index >= tiles)
                        break;
                    fn(index * tile, index + 1 == tiles ? n : (index + 1) * tile);
                }
            },
            team);
        return;
    }
    pool->parallel_for(
        tiles,
        [&](std::size_t begin, std::size_t end) {
            fn(begin * tile, end == tiles ? n : end * tile);
        },
        team);
}

void project_int8(const Tensor& lhs, const PackedMatMulRhs& rhs, Tensor& output, ThreadPool* pool);
} // namespace matmul_detail

} // namespace tinyinfer::cpu
