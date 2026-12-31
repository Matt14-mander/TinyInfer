#include "tinyinfer/model/mpfx_reader.h"

#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>

namespace tinyinfer::mpfx {
void ModelConfig::validate() const {
    if (layers < 1 || layers > 128 || hidden < 2 || hidden > 8192 || intermediate < 1 ||
        intermediate > 65536 || heads < 1 || kv_heads < 1 || hidden % heads || heads % kv_heads ||
        (hidden / heads) % 2 || hidden / heads > 256 || vocabulary < 2 || vocabulary > 262144 ||
        context < 1 || context > 131072 || eos < 0 || eos >= vocabulary || secondary_eos < -1 ||
        secondary_eos >= vocabulary || secondary_eos == eos || !std::isfinite(rms_epsilon) ||
        rms_epsilon <= 0 || !std::isfinite(rope_theta) || rope_theta <= 1)
        throw std::invalid_argument("unsupported/invalid MPFX configuration");
}
const tinyinfer::Tensor& ModelWeights::get(const std::string& name) const {
    return tensors.at(name);
}
namespace {
template <class T> T read(std::ifstream& file) {
    T value{};
    if (!file.read(reinterpret_cast<char*>(&value), sizeof(T)))
        throw std::runtime_error("truncated model");
    return value;
}
} // namespace
std::shared_ptr<ModelWeights> ModelWeights::load(const std::string& path) {
    return ModelReader(path).load();
}
ModelReader::ModelReader(const std::string& path) : file_(path, std::ios::binary) {
    auto& file = file_;
    if (!file)
        throw std::runtime_error("cannot open model: " + path);
    char magic[8];
    if (!file.read(magic, 8) ||
        (std::memcmp(magic, "MPFX0001", 8) && std::memcmp(magic, "MPFX0002", 8)))
        throw std::runtime_error("invalid model format");
    auto& c = config_;
    c.qkv_bias = magic[7] == '2';
    int* fields[] = {&c.layers,
                     &c.hidden,
                     &c.intermediate,
                     &c.heads,
                     &c.kv_heads,
                     &c.vocabulary,
                     &c.context,
                     &c.eos};
    for (auto* field : fields)
        *field = read<std::int32_t>(file);
    c.rms_epsilon = read<float>(file);
    c.rope_theta = read<float>(file);
    auto tied = read<std::uint32_t>(file);
    if (tied > 1)
        throw std::runtime_error("invalid tied flag");
    c.tied = tied != 0;
    if (c.qkv_bias)
        c.secondary_eos = read<std::int32_t>(file);
    c.validate();
    std::map<std::string, tinyinfer::Shape> expected{
        {"model.embed_tokens.weight", {c.vocabulary, c.hidden}}, {"model.norm.weight", {c.hidden}}};
    if (!c.tied)
        expected["lm_head.weight"] = {c.hidden, c.vocabulary};
    for (int layer = 0; layer < c.layers; ++layer) {
        auto p = "model.layers." + std::to_string(layer) + ".";
        expected[p + "input_layernorm.weight"] = {c.hidden};
        expected[p + "post_attention_layernorm.weight"] = {c.hidden};
        expected[p + "self_attn.q_proj.weight"] = {c.hidden, c.hidden};
        expected[p + "self_attn.k_proj.weight"] = {c.hidden, c.kv_width()};
        expected[p + "self_attn.v_proj.weight"] = {c.hidden, c.kv_width()};
        if (c.qkv_bias) {
            expected[p + "self_attn.q_proj.bias"] = {c.hidden};
            expected[p + "self_attn.k_proj.bias"] = {c.kv_width()};
            expected[p + "self_attn.v_proj.bias"] = {c.kv_width()};
        }
        expected[p + "self_attn.o_proj.weight"] = {c.hidden, c.hidden};
        expected[p + "mlp.gate_proj.weight"] = {c.hidden, c.intermediate};
        expected[p + "mlp.up_proj.weight"] = {c.hidden, c.intermediate};
        expected[p + "mlp.down_proj.weight"] = {c.intermediate, c.hidden};
    }
    const auto count = read<std::uint32_t>(file);
    if (count != expected.size())
        throw std::runtime_error("model tensor count mismatch");
    const auto file_bytes = std::filesystem::file_size(path);
    for (std::uint32_t i = 0; i < count; ++i) {
        auto length = read<std::uint32_t>(file);
        if (length < 1 || length > 256)
            throw std::runtime_error("invalid tensor name");
        std::string name(length, '\0');
        if (!file.read(name.data(), length))
            throw std::runtime_error("truncated name");
        auto found = expected.find(name);
        if (found == expected.end() || index_.count(name))
            throw std::runtime_error("unknown/duplicate tensor: " + name);
        auto rank = read<std::uint32_t>(file);
        if (rank != found->second.size())
            throw std::runtime_error("tensor rank mismatch");
        tinyinfer::Shape shape;
        std::uint64_t elements = 1;
        for (std::uint32_t d = 0; d < rank; ++d) {
            auto dim = read<std::int32_t>(file);
            if (dim != found->second[d])
                throw std::runtime_error("tensor shape mismatch: " + name);
            shape.push_back(dim);
            elements *= dim;
        }
        auto bytes = read<std::uint64_t>(file);
        const auto offset = static_cast<std::uint64_t>(file.tellg());
        if (bytes != elements * sizeof(float) || offset > file_bytes || bytes > file_bytes - offset)
            throw std::runtime_error("invalid tensor bytes");
        index_.emplace(name, Entry{std::move(shape), static_cast<std::streamoff>(offset)});
        if (!file.seekg(static_cast<std::streamoff>(bytes), std::ios::cur))
            throw std::runtime_error("truncated tensor");
    }
    if (static_cast<std::uint64_t>(file.tellg()) != file_bytes)
        throw std::runtime_error("trailing model data");
}
Tensor ModelReader::get(const std::string& name) {
    const auto& entry = index_.at(name);
    Tensor tensor(entry.shape);
    float* data = tensor.data<float>();
    if (!file_.seekg(entry.offset) ||
        !file_.read(reinterpret_cast<char*>(data),
                    static_cast<std::streamsize>(tensor.size_bytes())))
        throw std::runtime_error("truncated tensor");
    for (std::size_t j = 0; j < tensor.numel(); ++j)
        if (!std::isfinite(data[j]))
            throw std::runtime_error("nonfinite weights: " + name);
    return tensor;
}
std::shared_ptr<ModelWeights> ModelReader::load() {
    auto model = std::make_shared<ModelWeights>();
    model->config = config_;
    for (const auto& item : index_)
        model->tensors.emplace(item.first, get(item.first));
    return model;
}

} // namespace tinyinfer::mpfx
