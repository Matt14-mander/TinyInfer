#pragma once

#include "tinyinfer/core/tensor.h"

#include <map>
#include <memory>
#include <string>

namespace tinyinfer::mpfx {

// MPFX0001 is bias-free. MPFX0002 adds Q/K/V bias and an optional second EOS.
// Linear weights use [input, output] in both formats.
struct ModelConfig {
    int layers = 0, hidden = 0, intermediate = 0, heads = 0, kv_heads = 0, vocabulary = 0,
        context = 0, eos = 0;
    float rms_epsilon = 0, rope_theta = 0;
    bool tied = true;
    bool qkv_bias = false;
    int secondary_eos = -1;
    int head_dimension() const {
        return hidden / heads;
    }
    int kv_width() const {
        return kv_heads * head_dimension();
    }
    void validate() const;
};
struct ModelWeights {
    ModelConfig config;
    std::map<std::string, tinyinfer::Tensor> tensors;
    static std::shared_ptr<ModelWeights> load(const std::string& path);
    const tinyinfer::Tensor& get(const std::string& name) const;
};

} // namespace tinyinfer::mpfx
