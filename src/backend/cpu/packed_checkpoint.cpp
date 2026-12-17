#include "packed_checkpoint.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <limits>
#include <stdexcept>

namespace tinyinfer::cpu {
namespace {
constexpr char magic[] = "MPFQ0001";
constexpr std::size_t magic_size = sizeof(magic) - 1;
static_assert(sizeof(float) == 4 && std::numeric_limits<float>::is_iec559);

void check_platform() {
    const std::uint16_t one = 1;
    if (*reinterpret_cast<const unsigned char*>(&one) != 1)
        throw std::runtime_error("MPFQ requires a little-endian host");
}

void check_options(const Int8Options& options) {
    if (options.group_size != 32 && options.group_size != 64 && options.group_size != 128)
        throw std::invalid_argument("invalid MPFQ group size");
}

// FNV-1a over the header after the magic and the entire payload.
void update(std::uint64_t& hash, const void* data, std::size_t bytes) {
    const auto* p = static_cast<const unsigned char*>(data);
    for (std::size_t i = 0; i < bytes; ++i) {
        hash ^= p[i];
        hash *= 1099511628211ULL;
    }
}

std::uint64_t file_bytes(const mpfx::ModelConfig& c, const Int8Options& options) {
    // ModelConfig::validate bounds all dimensions. Do products in 64 bits.
    const std::uint64_t h = c.hidden, f = c.intermediate, v = c.vocabulary;
    const auto group = options.group_size;
    auto matrix = [group](std::uint64_t k, std::uint64_t n) {
        return n * (k + 4 * ((k + group - 1) / group));
    };
    const auto layer = 8*h + 2*matrix(h,h) + 2*matrix(h,c.kv_width()) +
                       2*matrix(h,f) + matrix(f,h);
    const auto head = options.fp32_head ? 4*h*v : matrix(h,v);
    return magic_size + 12*4 + 4*(v*h + h) + head + c.layers*layer + 8;
}

void check_floats(const float* data, std::size_t count, bool positive = false) {
    for (std::size_t i = 0; i < count; ++i)
        if (!std::isfinite(data[i]) || (positive && data[i] <= 0))
            throw std::runtime_error("invalid MPFQ float or scale");
}
}  // namespace

MpfxDecoder load_mpfx_decoder(const std::string& path, std::optional<std::int64_t> capacity) {
    std::ifstream file(path, std::ios::binary);
    char tag[magic_size];
    if (file.read(tag, sizeof(tag)) && !std::memcmp(tag, magic, sizeof(tag)))
        return PackedCheckpoint(std::move(file), capacity).load();
    return load_mpfx_decoder(path, capacity, WeightLayout::RowMajor);
}

void PackedCheckpoint::read(void* dst, std::size_t bytes) {
    if (!file_.read(static_cast<char*>(dst), static_cast<std::streamsize>(bytes)))
        throw std::runtime_error("truncated MPFQ checkpoint");
    update(hash_, dst, bytes);
}

PackedCheckpoint::PackedCheckpoint(std::ifstream&& after_magic, std::optional<std::int64_t> capacity)
    : file_(std::move(after_magic)) {
    check_platform();
    std::int32_t dims[8];
    read(dims, sizeof(dims));
    auto& c = config;
    c.layers = dims[0]; c.hidden = dims[1]; c.intermediate = dims[2]; c.heads = dims[3];
    c.kv_heads = dims[4]; c.vocabulary = dims[5]; c.context = dims[6]; c.eos = dims[7];
    read(&c.rms_epsilon, 4);
    read(&c.rope_theta, 4);
    std::uint32_t flags, group;
    read(&flags, 4);
    read(&group, 4);
    if (flags & ~3u) throw std::runtime_error("unknown MPFQ flags");
    c.tied = (flags & 1) != 0;
    c.validate();
    options = {capacity.value_or(c.context), c.rms_epsilon, c.rope_theta,
               WeightLayout::Int8Panel64, {group, (flags & 2) != 0}};
    check_options(options.int8);
    if (options.capacity <= 0 || options.capacity > c.context)
        throw std::invalid_argument("decoder capacity outside MPFQ context range");
    const auto expected = file_bytes(c, options.int8);
    const auto payload = file_.tellg();
    file_.seekg(0, std::ios::end);
    if (expected > std::numeric_limits<std::size_t>::max() ||
        file_.tellg() != std::streampos(static_cast<std::streamoff>(expected)))
        throw std::runtime_error("MPFQ file length mismatch");
    file_.seekg(payload);
}

Tensor PackedCheckpoint::tensor(const Shape& shape) {
    Tensor t(shape);
    read(t.data<float>(), t.size_bytes());
    check_floats(t.data<float>(), t.numel());
    return t;
}

PackedMatMulRhs PackedCheckpoint::matrix(std::size_t k, std::size_t n, bool fp32) {
    PackedMatMulRhs w;
    w.inner_ = k;
    w.columns_ = n;
    if (fp32) {
        w.layout_ = n % 64 ? WeightLayout::RowMajor : WeightLayout::Panel64;
        w.data_.resize(k*n);
        read(w.data_.data(), k*n*sizeof(float));
        check_floats(w.data_.data(), k*n);
    } else {
        w.layout_ = WeightLayout::Int8Panel64;
        w.group_size_ = options.int8.group_size;
        w.quantized_.resize(k*n);
        w.scales_.resize(((k-1)/w.group_size_ + 1)*n);
        read(w.quantized_.data(), k*n);
        if (std::find(w.quantized_.begin(), w.quantized_.end(), -128) != w.quantized_.end())
            throw std::runtime_error("invalid signed MPFQ weight");
        read(w.scales_.data(), w.scales_.size()*sizeof(float));
        check_floats(w.scales_.data(), w.scales_.size(), true);
    }
    return w;
}

void PackedCheckpoint::finish() {
    std::uint64_t stored;
    if (!file_.read(reinterpret_cast<char*>(&stored), sizeof(stored)) || stored != hash_ ||
        file_.peek() != std::char_traits<char>::eof())
        throw std::runtime_error("invalid MPFQ checksum or trailing bytes");
}

void export_int8_mpfx(const std::string& source, const std::string& destination, Int8Options options) {
    check_platform();
    check_options(options);
    const auto model = mpfx::ModelWeights::load(source);
    const auto& c = model->config;
    // Exclusive creation protects both existing exports and the source itself.
    auto* file = std::fopen(destination.c_str(), "wbx");
    if (!file) throw std::runtime_error("cannot create new MPFQ file: " + destination);
    try {
        std::uint64_t hash = 14695981039346656037ULL;
        auto raw = [&](const void* data, std::size_t bytes) {
            if (std::fwrite(data, 1, bytes, file) != bytes)
                throw std::runtime_error("MPFQ write failed");
        };
        auto write = [&](const void* data, std::size_t bytes) {
            raw(data, bytes);
            update(hash, data, bytes);
        };
        raw(magic, magic_size);
        const std::int32_t dims[] = {c.layers, c.hidden, c.intermediate, c.heads, c.kv_heads,
                                     c.vocabulary, c.context, c.eos};
        const std::uint32_t flags = (c.tied ? 1u : 0u) | (options.fp32_head ? 2u : 0u);
        const auto group = static_cast<std::uint32_t>(options.group_size);
        write(dims, sizeof(dims));
        write(&c.rms_epsilon, 4);
        write(&c.rope_theta, 4);
        write(&flags, 4);
        write(&group, 4);
        auto tensor = [&](const std::string& name) {
            const auto& t = model->get(name);
            write(t.data<float>(), t.size_bytes());
        };
        auto matrix = [&](const std::string& name, bool transpose = false, bool fp32 = false) {
            PackedMatMulRhs w(model->get(name), transpose,
                fp32 ? WeightLayout::Panel64 : WeightLayout::Int8Panel64, options.group_size);
            if (fp32) write(w.data(), w.size_bytes());
            else {
                const auto bytes = w.inner()*w.columns();
                write(w.int8_data(), bytes);
                write(w.scales(), w.size_bytes() - bytes);
            }
        };
        tensor("model.embed_tokens.weight");
        tensor("model.norm.weight");
        matrix(c.tied ? "model.embed_tokens.weight" : "lm_head.weight", c.tied, options.fp32_head);
        for (int i = 0; i < c.layers; ++i) {
            const auto prefix = "model.layers." + std::to_string(i) + ".";
            tensor(prefix + "input_layernorm.weight");
            tensor(prefix + "post_attention_layernorm.weight");
            for (auto name : {"self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj",
                              "self_attn.o_proj", "mlp.up_proj", "mlp.down_proj", "mlp.gate_proj"})
                matrix(prefix + name + ".weight");
        }
        raw(&hash, sizeof(hash));
        const int status = std::fclose(file);
        file = nullptr;
        if (status || std::filesystem::file_size(destination) != file_bytes(c, options))
            throw std::runtime_error("incomplete MPFQ export");
    } catch (...) {
        if (file) std::fclose(file);
        std::remove(destination.c_str());
        throw;
    }
}
}  // namespace tinyinfer::cpu
