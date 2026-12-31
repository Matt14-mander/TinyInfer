#pragma once
#include "miniprefix/model.h"
#include <cuda_runtime.h>
#include <math_constants.h>

namespace miniprefix::cuda_detail {
template <class Scalar>
__global__ void
embedding_kernel(float* x, const Scalar* weights, const int* tokens, int rows, int width) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < rows * width)
        x[i] = static_cast<float>(weights[std::size_t(tokens[i / width]) * width + i % width]);
}
template <bool AddResidual, class Scalar>
__global__ void rms_kernel(float* x,
                           const Scalar* weight,
                           Scalar* out,
                           int width,
                           float eps,
                           const int* source_rows = nullptr,
                           const float* residual = nullptr) {
    __shared__ float sums[256];
    const int row = blockIdx.x, lane = threadIdx.x;
    float sum = 0;
    const int source_row = source_rows ? source_rows[row] : row;
    float* source = x + source_row * width;
    for (int d = lane; d < width; d += 256) {
        float v = source[d];
        if constexpr (AddResidual) {
            v += residual[source_row * width + d];
            source[d] = v; // Keep the rounded FP32 residual for the next sublayer.
        }
        sum += v * v;
    }
    sums[lane] = sum;
    __syncthreads();
    for (int step = 128; step; step /= 2) {
        if (lane < step)
            sums[lane] += sums[lane + step];
        __syncthreads();
    }
    const float scale = 1.0F / sqrtf(sums[0] / width + eps);
    for (int d = lane; d < width; d += 256)
        out[row * width + d] =
            static_cast<Scalar>(source[d] * scale * static_cast<float>(weight[d]));
}
template <class Scalar>
__global__ void rope_kernel(float* x,
                            int count,
                            int heads,
                            int dim,
                            int start,
                            float theta,
                            const int* positions,
                            const Scalar* bias) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count * heads * (dim / 2))
        return;
    int d = i % (dim / 2), headrow = i / (dim / 2), row = headrow / heads;
    float angle = float(positions ? positions[row] : start + row) / powf(theta, float(2 * d) / dim);
    float cs = cosf(angle), sn = sinf(angle);
    int a = headrow * dim + d, b = a + dim / 2;
    float va = x[a], vb = x[b];
    // Qwen2 adds the projection bias before rotation, once per incoming row.
    if (bias) {
        const int offset = (headrow % heads) * dim + d;
        va += static_cast<float>(bias[offset]);
        vb += static_cast<float>(bias[offset + dim / 2]);
    }
    x[a] = va * cs - vb * sn;
    x[b] = vb * cs + va * sn;
}
template <class Kv, class Scalar>
__global__ void append_kernel(const float* k,
                              const float* v,
                              const Scalar* value_bias,
                              Kv* keys,
                              Kv* values,
                              const int* table,
                              int n,
                              int width,
                              int start,
                              int layer,
                              int layers,
                              int block_tokens,
                              const int* positions,
                              const int* const* tables) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n * width) {
        const int row = i / width, token = positions ? positions[row] : start + row;
        if (tables)
            table = tables[row];
        const auto offset =
            ((std::size_t(table[token / block_tokens]) * layers + layer) * block_tokens +
             token % block_tokens) *
                width +
            i % width;
        keys[offset] = static_cast<Kv>(k[i]);
        const float value = value_bias ? v[i] + static_cast<float>(value_bias[i % width]) : v[i];
        values[offset] = static_cast<Kv>(value);
    }
}
template <class Scalar>
__global__ void swiglu_kernel(const float* gate, const float* up, Scalar* out, int count) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) {
        float v = gate[i];
        out[i] = static_cast<Scalar>((v / (1 + expf(-v))) * up[i]);
    }
}
// One block per output row. Any nonfinite logit invalidates the whole row.
__global__ void greedy_kernel(const float* logits, int vocabulary, TokenId* ids) {
    const int lane = threadIdx.x;
    const float* row = logits + std::size_t(blockIdx.x) * vocabulary;
    float best = -CUDART_INF_F;
    int id = 0;
    bool invalid = false;
    for (int i = lane; i < vocabulary; i += blockDim.x) {
        const float value = row[i];
        invalid |= !isfinite(value);
        if (value > best) {
            best = value;
            id = i;
        }
    }
    if (__syncthreads_or(invalid)) {
        if (lane == 0)
            ids[blockIdx.x] = -1;
        return;
    }
    __shared__ float values[256];
    __shared__ int indices[256];
    values[lane] = best;
    indices[lane] = id;
    __syncthreads();
    for (int stride = 128; stride; stride /= 2) {
        if (lane < stride) {
            const int other = lane + stride;
            if (values[other] > values[lane] ||
                (values[other] == values[lane] && indices[other] < indices[lane])) {
                values[lane] = values[other];
                indices[lane] = indices[other];
            }
        }
        __syncthreads();
    }
    if (lane == 0)
        ids[blockIdx.x] = indices[0];
}
} // namespace miniprefix::cuda_detail
