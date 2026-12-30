#pragma once
#include <cstddef>
#include <cublas_v2.h>
#include <cuda_runtime.h>

namespace tinyinfer::mpfx {
struct ModelConfig;
}
namespace miniprefix {
struct RunnerStats;
using tinyinfer::mpfx::ModelConfig;
namespace cuda_detail {
void check(cudaError_t status, const char* what);
void blas(cublasStatus_t status);

// Internal grow-only allocation. Growth discards contents, as before; callers
// synchronize outstanding use before growth or destruction. No implicit copies.
struct Allocation {
    float* data = nullptr;
    std::size_t bytes = 0;
    Allocation() = default;
    Allocation(const Allocation&) = delete;
    Allocation& operator=(const Allocation&) = delete;
    ~Allocation();
    void ensure(std::size_t size, RunnerStats& stats);
    template <class T> T* as() const {
        return reinterpret_cast<T*>(data);
    }
};

// Explicit initialization keeps device creation after runner config validation.
// reset/destruction are best-effort cleanup; checked completion remains explicit.
class StreamBlas {
    cudaStream_t stream_ = nullptr;
    cublasHandle_t handle_ = nullptr;

public:
    StreamBlas() = default;
    StreamBlas(const StreamBlas&) = delete;
    StreamBlas& operator=(const StreamBlas&) = delete;
    ~StreamBlas();
    void initialize(cublasMath_t math = CUBLAS_PEDANTIC_MATH);
    cudaStream_t stream() const;
    cublasHandle_t handle() const;
    void synchronize(const char* what) const;
    void synchronize_noexcept() const noexcept;
    void reset() noexcept;
};

// Model temporaries only: excludes weights, KV payload and device block tables.
struct Workspace {
    Allocation x, norm, q, k, v, attention, projection, gate, up, logits, tokens, positions, tables,
        last_rows;
    void ensure(int rows,
                const ModelConfig& config,
                RunnerStats& stats,
                bool batch = false,
                int output_rows = 0,
                bool mixed = false);
    std::size_t bytes() const;
};
} // namespace cuda_detail
} // namespace miniprefix
