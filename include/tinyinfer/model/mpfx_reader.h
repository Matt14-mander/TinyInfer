#pragma once

#include "tinyinfer/model/mpfx.h"
#include <fstream>

namespace tinyinfer::mpfx {
// Index the file once. Consumers can upload and drop each tensor independently.
class ModelReader {
public:
    explicit ModelReader(const std::string& path);
    const ModelConfig& config() const {
        return config_;
    }
    Tensor get(const std::string& name);
    std::shared_ptr<ModelWeights> load();

private:
    ModelConfig config_;
    std::ifstream file_;
    struct Entry {
        Shape shape;
        std::streamoff offset;
    };
    std::map<std::string, Entry> index_;
};
} // namespace tinyinfer::mpfx
