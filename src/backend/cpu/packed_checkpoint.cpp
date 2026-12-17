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
constexpr char k4_magic[] = "MPFQ0002";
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

// MPFQ0002 stores the effective layer mask, including global overrides.
// The mask uses Projection order even though Down precedes Gate on disk.
WeightLayout layout(const LlamaOptions& o, Projection kind, std::size_t layer = 0) {
    if (kind == Projection::Head) {
        if (o.int8.fp32_head) return WeightLayout::Panel64;
        return o.int4.int8_head ? WeightLayout::Int8Panel64 : o.layout;
    }
    if (o.layout == WeightLayout::Int4K4 &&
        !o.int4.int8_layers.at(layer)[static_cast<std::size_t>(kind)])
        return WeightLayout::Int4K4;
    return WeightLayout::Int8Panel64;
}

std::uint64_t file_bytes(const mpfx::ModelConfig& c, const LlamaOptions& o) {
    // Validated dimensions bound these products. Check every layout before allocation.
    const std::uint64_t h = c.hidden, f = c.intermediate, v = c.vocabulary;
    const auto group = o.int8.group_size;
    auto matrix = [&](std::uint64_t k, std::uint64_t n, Projection kind, int layer = 0) {
        const auto type = layout(o, kind, layer);
        if (type == WeightLayout::Panel64) return 4*k*n;
        const bool four = type == WeightLayout::Int4K4;
        if (four && (k % 4 || n % 64))
            throw std::invalid_argument("invalid MPFQ INT4 tile dimensions");
        return k*n/(four ? 2 : 1) + 4*n*((k+group-1)/group);
    };
    auto bytes = matrix(h,v,Projection::Head);
    for (int i = 0; i < c.layers; ++i) {
        bytes += matrix(h,h,Projection::Query,i) + matrix(h,h,Projection::Output,i)
               + matrix(h,c.kv_width(),Projection::Key,i) + matrix(h,c.kv_width(),Projection::Value,i)
               + matrix(h,f,Projection::Up,i) + matrix(h,f,Projection::Gate,i)
               + matrix(f,h,Projection::Down,i);
    }
    if (o.int4.max_packed_bytes && bytes > *o.int4.max_packed_bytes)
        throw std::length_error("INT4 plan exceeds packed weight budget");
    return magic_size + 12*4 + o.int4.int8_layers.size() + 4*h*(v + 1 + 2*c.layers) + bytes + 8;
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
    if (file.read(tag, sizeof(tag))) {
        const bool k4 = !std::memcmp(tag, k4_magic, sizeof(tag));
        if (k4 || !std::memcmp(tag, magic, sizeof(tag)))
            return PackedCheckpoint(std::move(file), capacity, k4).load();
    }
    return load_mpfx_decoder(path, capacity, WeightLayout::RowMajor);
}

void PackedCheckpoint::read(void* dst, std::size_t bytes) {
    if (!file_.read(static_cast<char*>(dst), static_cast<std::streamsize>(bytes)))
        throw std::runtime_error("truncated MPFQ checkpoint");
    update(hash_, dst, bytes);
}

PackedCheckpoint::PackedCheckpoint(std::ifstream&& after_magic, std::optional<std::int64_t> capacity,
                                   bool k4)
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
    if ((flags & ~(k4 ? 7u : 3u)) || (flags & 6u) == 6u)
        throw std::runtime_error("invalid MPFQ flags");
    c.tied = (flags & 1) != 0;
    c.validate();
    options = {capacity.value_or(c.context), c.rms_epsilon, c.rope_theta,
               k4 ? WeightLayout::Int4K4 : WeightLayout::Int8Panel64, {group, (flags & 2) != 0}};
    if (k4) {
        options.int4.int8_head = (flags & 4) != 0;
        options.int4.int8_layers.resize(c.layers);
        for (auto& mask : options.int4.int8_layers) {
            std::uint8_t bits;
            read(&bits, 1);
            if (bits & 0x80) throw std::runtime_error("invalid MPFQ precision mask");
            for (std::size_t j = 0; j < mask.size(); ++j) mask[j] = (bits & (1u << j)) != 0;
        }
    }
    check_options(options.int8);
    if (options.capacity <= 0 || options.capacity > c.context)
        throw std::invalid_argument("decoder capacity outside MPFQ context range");
    const auto expected = file_bytes(c, options);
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

PackedMatMulRhs PackedCheckpoint::matrix(std::size_t k, std::size_t n, Projection kind,
                                       std::size_t layer) {
    PackedMatMulRhs w;
    w.inner_ = k;
    w.columns_ = n;
    w.layout_ = layout(options, kind, layer);
    if (w.layout_ == WeightLayout::Panel64) {
        w.layout_ = n % 64 ? WeightLayout::RowMajor : WeightLayout::Panel64;
        w.data_.resize(k*n);
        read(w.data_.data(), k*n*sizeof(float));
        check_floats(w.data_.data(), k*n);
    } else {
        w.group_size_ = options.int8.group_size;
        w.preinterleaved_ = options.layout == WeightLayout::Int4K4;
        if (w.layout_ == WeightLayout::Int4K4) {
            w.nibbles_.resize(k*n/2);
            read(w.nibbles_.data(), w.nibbles_.size());
            // Symmetric [-7,7] is stored with a bias of 8. Zero is reserved.
            for (auto byte : w.nibbles_)
                if (!(byte & 15) || !(byte >> 4))
                    throw std::runtime_error("invalid MPFQ nibble");
        } else {
            w.quantized_.resize(k*n);
            read(w.quantized_.data(), k*n);
            if (std::find(w.quantized_.begin(), w.quantized_.end(), -128) != w.quantized_.end())
                throw std::runtime_error("invalid signed MPFQ weight");
        }
        w.scales_.resize(((k-1)/w.group_size_ + 1)*n);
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

static void export_packed(const std::string& source, const std::string& destination, LlamaOptions o) {
    check_platform();
    check_options(o.int8);
    const auto model = mpfx::ModelWeights::load(source);
    const auto& c = model->config;
    const bool k4 = o.layout == WeightLayout::Int4K4;
    if (k4) {
        auto& masks = o.int4.int8_layers;
        if (masks.empty()) masks.resize(c.layers);
        if (masks.size() != static_cast<std::size_t>(c.layers) || (o.int4.int8_head && o.int8.fp32_head))
            throw std::invalid_argument("inconsistent INT4 plan");
        if (o.int4.int8_attention)
            for (auto& mask : masks)
                std::fill_n(mask.begin(), static_cast<std::size_t>(Projection::Up), true);
    }
    const auto expected = file_bytes(c, o);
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
        raw(k4 ? k4_magic : magic, magic_size);
        const std::int32_t dims[] = {c.layers, c.hidden, c.intermediate, c.heads, c.kv_heads,
                                     c.vocabulary, c.context, c.eos};
        const std::uint32_t flags = (c.tied ? 1u : 0u) | (o.int8.fp32_head ? 2u : 0u) |
                                    (o.int4.int8_head ? 4u : 0u);
        const auto group = static_cast<std::uint32_t>(o.int8.group_size);
        write(dims, sizeof(dims));
        write(&c.rms_epsilon, 4);
        write(&c.rope_theta, 4);
        write(&flags, 4);
        write(&group, 4);
        for (const auto& mask : o.int4.int8_layers) {
            std::uint8_t bits = 0;
            for (std::size_t j = 0; j < mask.size(); ++j)
                if (mask[j]) bits |= static_cast<std::uint8_t>(1u << j);
            write(&bits, 1);
        }
        auto tensor = [&](const std::string& name) {
            const auto& t = model->get(name);
            write(t.data<float>(), t.size_bytes());
        };
        auto matrix = [&](const std::string& name, Projection kind, int layer = 0) {
            const auto type = layout(o, kind, layer);
            PackedMatMulRhs w(model->get(name), kind == Projection::Head && c.tied, type, o.int8.group_size);
            if (type == WeightLayout::Panel64) {
                write(w.data(), w.size_bytes());
                return;
            }
            const bool four = type == WeightLayout::Int4K4;
            const auto bytes = w.inner()*w.columns()/(four ? 2 : 1);
            if (four) write(w.int4_data(), bytes);
            else {
                if (k4) w.preinterleave_w8a8();
                write(w.int8_data(), bytes);
            }
            write(w.scales(), w.size_bytes() - bytes);
        };
        tensor("model.embed_tokens.weight");
        tensor("model.norm.weight");
        matrix(c.tied ? "model.embed_tokens.weight" : "lm_head.weight", Projection::Head);
        for (int i = 0; i < c.layers; ++i) {
            const auto prefix = "model.layers." + std::to_string(i) + ".";
            tensor(prefix + "input_layernorm.weight");
            tensor(prefix + "post_attention_layernorm.weight");
            matrix(prefix + "self_attn.q_proj.weight", Projection::Query, i);
            matrix(prefix + "self_attn.k_proj.weight", Projection::Key, i);
            matrix(prefix + "self_attn.v_proj.weight", Projection::Value, i);
            matrix(prefix + "self_attn.o_proj.weight", Projection::Output, i);
            matrix(prefix + "mlp.up_proj.weight", Projection::Up, i);
            matrix(prefix + "mlp.down_proj.weight", Projection::Down, i);
            matrix(prefix + "mlp.gate_proj.weight", Projection::Gate, i);
        }
        raw(&hash, sizeof(hash));
        const int status = std::fclose(file);
        file = nullptr;
        if (status || std::filesystem::file_size(destination) != expected)
            throw std::runtime_error("incomplete MPFQ export");
    } catch (...) {
        if (file) std::fclose(file);
        std::remove(destination.c_str());
        throw;
    }
}

void export_int8_mpfx(const std::string& source, const std::string& destination, Int8Options options) {
    LlamaOptions o;
    o.layout = WeightLayout::Int8Panel64;
    o.int8 = options;
    export_packed(source, destination, std::move(o));
}

void export_int4_mpfx(const std::string& source, const std::string& destination, Int4Plan plan) {
    LlamaOptions o;
    o.layout = WeightLayout::Int4K4;
    o.int8 = plan.quantization;
    o.int4 = std::move(plan.overrides);
    export_packed(source, destination, std::move(o));
}
}  // namespace tinyinfer::cpu
