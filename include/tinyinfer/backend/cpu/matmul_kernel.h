#pragma once

#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <vector>

#include "tinyinfer/backend/cpu/gemm_epilogue.h"
#include "tinyinfer/backend/cpu/thread_pool.h"
#include "tinyinfer/core/tensor.h"

namespace tinyinfer::cpu {

struct MatMulBlockSize {
    std::size_t rows{32};
    std::size_t columns{32};
    std::size_t inner{32};
};

// FP32 Panel64 falls back to [K,N] for unsupported widths. Int8Panel64
// stores compact panels with an unpadded final panel and FP32 group scales.
// Experimental Int4K4 is activation-INT8 only, with K divisible by 4 and N by 64.
enum class WeightLayout { RowMajor, Panel64, Int8Panel64, Int4K4 };

class PackedMatMulRhs {
public:
    explicit PackedMatMulRhs(const Tensor& rhs);
    static constexpr std::size_t quant_group = 128; // P10 default
    PackedMatMulRhs(const Tensor& rhs,
                    bool transpose,
                    WeightLayout layout = WeightLayout::RowMajor,
                    std::size_t group_size = quant_group);

    std::size_t inner() const noexcept {
        return inner_;
    }
    std::size_t columns() const noexcept {
        return columns_;
    }
    WeightLayout layout() const noexcept {
        return layout_;
    }
    std::size_t group_size() const noexcept {
        return group_size_;
    }
    // In-place conversion to W8A8-only K4 blocks. Logical shape and scales stay unchanged.
    void preinterleave_w8a8();
    bool preinterleaved() const noexcept {
        return preinterleaved_;
    }
    const std::uint8_t* int4_data() const noexcept {
        return mapped_int4_ ? mapped_int4_.get() : nibbles_.data();
    }
    const std::int8_t* int8_data() const noexcept {
        return mapped_int8_ ? mapped_int8_.get() : quantized_.data();
    }
    // [ceil(K/group_size()), N], one symmetric scale per output column.
    const float* scales() const noexcept {
        return mapped_scales_ ? mapped_scales_.get() : scales_.data();
    }
    // FP32 accessors are unavailable for quantized weights.
    std::size_t row_stride() const noexcept {
        if (layout_ == WeightLayout::Int8Panel64 || layout_ == WeightLayout::Int4K4)
            return 0;
        return layout_ == WeightLayout::Panel64 ? 64 : columns_;
    }
    // Start of a column at k=0. Successive K values are row_stride() apart.
    const float* column_data(std::size_t col) const noexcept {
        if (!data())
            return nullptr;
        if (layout_ == WeightLayout::RowMajor)
            return data() + col;
        return data() + (col / 64) * inner_ * 64 + col % 64;
    }
    const float* data() const noexcept {
        if (mapped_fp32_)
            return mapped_fp32_.get();
        return data_.empty() ? nullptr : data_.data();
    }
    std::size_t size_bytes() const noexcept {
        if (mapped_bytes_)
            return mapped_bytes_;
        return (data_.size() + scales_.size()) * sizeof(float) + quantized_.size() +
               nibbles_.size();
    }

private:
    friend class ProjectionScheduler;
    friend class PackedCheckpoint;
    PackedMatMulRhs() = default;
    std::size_t inner_{0};
    std::size_t columns_{0};
    WeightLayout layout_{WeightLayout::RowMajor};
    bool preinterleaved_ = false;
    std::size_t group_size_{0};
    std::shared_ptr<const float> mapped_fp32_, mapped_scales_;
    std::shared_ptr<const std::int8_t> mapped_int8_;
    std::shared_ptr<const std::uint8_t> mapped_int4_;
    std::size_t mapped_bytes_ = 0;
    std::vector<float> data_;
    std::vector<std::int8_t> quantized_;
    std::vector<std::uint8_t> nibbles_;
    std::vector<float> scales_;
};

// The original 4x32 path remains available on every platform. Other
// tiles only specialize preinterleaved INT8 on AVX-VNNI.
enum class W8A8Tile { Auto, Baseline, Rows4, Rows5, Rows6, Mixed };
// Mixed is the unguarded experiment used to measure the 256-row regression.
constexpr W8A8Tile prefill_ffn_tile(
    std::size_t rows, std::size_t k, std::size_t n, std::size_t group, bool parallel) noexcept {
    if (!parallel || group != 64 || rows < 64)
        return W8A8Tile::Baseline;
    // Both measured thread counts regressed on this SmolLM2 FFN shape.
    if (rows == 256 && ((k == 576 && n == 1536) || (k == 1536 && n == 576)))
        return W8A8Tile::Baseline;
    return k > n ? W8A8Tile::Rows5 : W8A8Tile::Rows4;
}
enum class W8A8Kernel { Auto, Scalar, Avx2, AvxVnni };
bool w8a8_kernel_available(W8A8Kernel kernel) noexcept;
W8A8Kernel default_w8a8_kernel() noexcept;

// One symmetric scale per input row and K group. Quantize once, then
// reuse the active prefix for any projections of the same activation.
class W8A8Workspace {
public:
    W8A8Workspace(std::int64_t max_rows,
                  std::int64_t max_width,
                  std::size_t group_size,
                  std::shared_ptr<Allocator> allocator = default_allocator(),
                  W8A8Kernel kernel = W8A8Kernel::Auto);
    W8A8Kernel kernel() const noexcept {
        return kernel_;
    }
    // A batch pool enables vector peak scans and row partitioning for large
    // inputs. Failed conversions leave the workspace unprojectable.
    void quantize(const Tensor& input, ThreadPool* batch_pool = nullptr);
    // Zero uses the pool policy. Explicit teams are bounded by pool and tile count.
    void project(const PackedMatMulRhs& weights,
                 Tensor& output,
                 ThreadPool* pool = nullptr,
                 std::size_t team = 0,
                 W8A8Tile tile = W8A8Tile::Baseline) const;
    std::size_t size_bytes() const {
        return values_.size_bytes() + scales_.size_bytes();
    }

private:
    friend class ProjectionScheduler;
    friend class DecodeContext;
    struct Target {
        const PackedMatMulRhs& weights;
        Tensor& output;
        std::size_t team;
    };
    // Decoder owns the disjoint output buffers and the quantized input.
    void project_joint(std::initializer_list<Target> targets,
                       ThreadPool& pool,
                       W8A8Tile tile = W8A8Tile::Baseline,
                       bool balance = false) const;
    void validate_projection(const PackedMatMulRhs& weights, const Tensor& output) const;
    void project_range(const PackedMatMulRhs& weights,
                       Tensor& output,
                       std::size_t first,
                       std::size_t last,
                       W8A8Tile tile,
                       std::size_t row_start,
                       std::size_t row_count) const;
    W8A8Kernel kernel_;
    std::size_t group_, rows_ = 0, width_ = 0;
    Tensor values_, scales_;
};

// Clear correctness oracle. It deliberately uses Tensor's indexed API.
void matmul_reference(const Tensor& lhs, const Tensor& rhs, Tensor& output);

// Direct pointer implementation that respects arbitrary positive strides.
void matmul_strided(const Tensor& lhs, const Tensor& rhs, Tensor& output);

// Cache-blocked implementation used by the public MatMul operator.
void matmul_blocked(const Tensor& lhs,
                    const Tensor& rhs,
                    Tensor& output,
                    MatMulBlockSize block_size = {});

// Number of participants including the caller, before nested-call fallback.
std::size_t projection_threads(const ThreadPool& pool,
                               std::size_t rows,
                               std::size_t weight_bytes,
                               std::size_t column_tiles) noexcept;

// Uses reusable contiguous RHS packing and a platform SIMD micro-kernel.
void matmul_packed_simd(const Tensor& lhs,
                        const PackedMatMulRhs& rhs,
                        Tensor& output,
                        MatMulBlockSize block_size = {},
                        ThreadPool* pool = nullptr);

// Applies affine/ReLU before the final K-block store. Strided columns use a
// separate direct epilogue fallback; zero-K products still apply the epilogue.
void matmul_packed_gemm(const Tensor& lhs,
                        const PackedMatMulRhs& rhs,
                        Tensor& output,
                        const GemmEpilogue& epilogue,
                        MatMulBlockSize block_size = {});

// Single-row FP32 projection [1,K] x [K,N]. Output must be disjoint from lhs.
void gemv_packed_simd(const Tensor& lhs,
                      const PackedMatMulRhs& rhs,
                      Tensor& output,
                      ThreadPool* pool = nullptr);

// Multi-row projections. Uses the same packing and K order as matmul_packed_simd.
void prefill_packed_simd(const Tensor& lhs,
                         const PackedMatMulRhs& rhs,
                         Tensor& output,
                         bool optimize_short = true,
                         ThreadPool* pool = nullptr);

std::size_t matmul_simd_width() noexcept;

// Conservative measured policy, not a claim that every supported fusion is faster.
bool prefer_gemm_fusion(std::size_t rows,
                        std::size_t inner,
                        std::size_t columns,
                        const GemmEpilogue& epilogue) noexcept;

} // namespace tinyinfer::cpu
