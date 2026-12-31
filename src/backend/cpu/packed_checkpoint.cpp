#include "packed_checkpoint.h"
#include "tinyinfer/model/mpfx_reader.h"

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
constexpr char aligned_magic[] = "MPFQ0003";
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
        if (o.int8.fp32_head)
            return WeightLayout::Panel64;
        return o.int4.int8_head ? WeightLayout::Int8Panel64 : o.layout;
    }
    if (o.layout == WeightLayout::Int4K4 &&
        !o.int4.int8_layers.at(layer)[static_cast<std::size_t>(kind)])
        return WeightLayout::Int4K4;
    return WeightLayout::Int8Panel64;
}

constexpr std::size_t pad(std::uint64_t bytes) {
    return (64 - bytes % 64) % 64;
}

std::uint64_t file_bytes(const mpfx::ModelConfig& c, const LlamaOptions& o, bool aligned) {
    std::uint64_t padding = 0;
    auto block = [&](std::uint64_t bytes) {
        if (aligned)
            padding += pad(bytes);
        return bytes;
    };
    // Validated dimensions bound these products. Check every layout before allocation.
    const std::uint64_t h = c.hidden, f = c.intermediate, v = c.vocabulary;
    const auto group = o.int8.group_size;
    auto matrix = [&](std::uint64_t k, std::uint64_t n, Projection kind, int layer = 0) {
        const auto type = layout(o, kind, layer);
        if (type == WeightLayout::Panel64)
            return block(4 * k * n);
        const bool four = type == WeightLayout::Int4K4;
        if (four && (k % 4 || n % 64))
            throw std::invalid_argument("invalid MPFQ INT4 tile dimensions");
        return block(k * n / (four ? 2 : 1)) + block(4 * n * ((k + group - 1) / group));
    };
    auto bytes = matrix(h, v, Projection::Head);
    for (int i = 0; i < c.layers; ++i) {
        bytes += matrix(h, h, Projection::Query, i) + matrix(h, h, Projection::Output, i) +
                 matrix(h, c.kv_width(), Projection::Key, i) +
                 matrix(h, c.kv_width(), Projection::Value, i) + matrix(h, f, Projection::Up, i) +
                 matrix(h, f, Projection::Gate, i) + matrix(f, h, Projection::Down, i);
    }
    if (o.int4.max_packed_bytes && bytes > *o.int4.max_packed_bytes)
        throw std::length_error("INT4 plan exceeds packed weight budget");
    const auto header = block(magic_size + 12 * 4 + o.int4.int8_layers.size());
    block(4 * h * v);
    if (aligned)
        padding += (1 + 2 * c.layers) * pad(4 * h);
    return header + 4 * h * (v + 1 + 2 * c.layers) + bytes + padding + 8;
}

void check_floats(const float* data, std::size_t count, bool positive = false) {
    for (std::size_t i = 0; i < count; ++i)
        if (!std::isfinite(data[i]) || (positive && data[i] <= 0))
            throw std::runtime_error("invalid MPFQ float or scale");
}
} // namespace

void CheckedBlocks::check(std::size_t index) const {
    const auto& block = blocks.at(index);
    std::call_once(flags[index], [&] {
        const auto* p = block.data;
        const auto n = block.size;
        std::uint64_t digest = 14695981039346656037ULL;
        update(digest, p, n + pad(n));
        if (digest != block.checksum)
            throw std::runtime_error("MPFQ segment checksum mismatch at " + std::to_string(index));
        for (std::size_t i = n; i < n + pad(n); ++i)
            if (p[i])
                throw std::runtime_error("invalid MPFQ segment padding");
        if (block.type == BlockType::Float || block.type == BlockType::Scale)
            check_floats(reinterpret_cast<const float*>(p), n / 4, block.type == BlockType::Scale);
        else if (block.type == BlockType::Int4) {
            for (std::size_t i = 0; i < n; ++i)
                if (!(p[i] & 15) || !(p[i] >> 4))
                    throw std::runtime_error("invalid MPFQ nibble");
        } else if (std::find(p, p + n, 128) != p + n)
            throw std::runtime_error("invalid signed MPFQ weight");
    });
}

MpfxDecoder load_mpfx_decoder(const std::string& path, std::optional<std::int64_t> capacity) {
    std::ifstream file(path, std::ios::binary);
    char tag[magic_size];
    if (file.read(tag, sizeof(tag))) {
        const bool aligned = !std::memcmp(tag, aligned_magic, sizeof(tag));
        const bool k4 = aligned || !std::memcmp(tag, k4_magic, sizeof(tag));
        if (k4 || !std::memcmp(tag, magic, sizeof(tag)))
            return PackedCheckpoint(std::move(file), capacity, k4, aligned).load();
    }
    return load_mpfx_decoder(path, capacity, WeightLayout::RowMajor);
}

const unsigned char* PackedCheckpoint::take(std::size_t bytes) {
    if (bytes > size_ - offset_)
        throw std::runtime_error("truncated mapped MPFQ");
    const auto* p = mapping_.get() + offset_;
    offset_ += bytes;
    update(hash_, p, bytes);
    return p;
}

// Derive addresses from validated dimensions. Do not touch payload pages here.
const unsigned char* PackedCheckpoint::view(std::size_t bytes, BlockType type) {
    if (!segments)
        return take(bytes);
    if (bytes > size_ - offset_ || pad(bytes) > size_ - offset_ - bytes)
        throw std::runtime_error("truncated MPFQ segment");
    const auto* p = mapping_.get() + offset_;
    segments->blocks.push_back({p, bytes, type});
    offset_ += bytes + pad(bytes);
    return p;
}

void PackedCheckpoint::padding(std::size_t bytes) {
    if (!aligned_ || !pad(bytes))
        return;
    unsigned char zeros[64]{};
    read(zeros, pad(bytes));
    for (auto b : zeros)
        if (b)
            throw std::runtime_error("invalid MPFQ alignment padding");
}

void PackedCheckpoint::read(void* dst, std::size_t bytes) {
    if (mapping_) {
        std::memcpy(dst, take(bytes), bytes);
        return;
    }
    if (!file_.read(static_cast<char*>(dst), static_cast<std::streamsize>(bytes)))
        throw std::runtime_error("truncated MPFQ checkpoint");
    update(hash_, dst, bytes);
}

PackedCheckpoint::PackedCheckpoint(std::ifstream&& after_magic,
                                   std::optional<std::int64_t> capacity,
                                   bool k4,
                                   bool aligned)
    : aligned_(aligned), file_(std::move(after_magic)) {
    header(capacity, k4);
}

void PackedCheckpoint::header(std::optional<std::int64_t> capacity, bool k4) {
    check_platform();
    std::int32_t dims[8];
    read(dims, sizeof(dims));
    auto& c = config;
    c.layers = dims[0];
    c.hidden = dims[1];
    c.intermediate = dims[2];
    c.heads = dims[3];
    c.kv_heads = dims[4];
    c.vocabulary = dims[5];
    c.context = dims[6];
    c.eos = dims[7];
    read(&c.rms_epsilon, 4);
    read(&c.rope_theta, 4);
    std::uint32_t flags, group;
    read(&flags, 4);
    read(&group, 4);
    if ((flags & ~(k4 ? 7u : 3u)) || (flags & 6u) == 6u)
        throw std::runtime_error("invalid MPFQ flags");
    c.tied = (flags & 1) != 0;
    c.validate();
    options = {capacity.value_or(c.context),
               c.rms_epsilon,
               c.rope_theta,
               k4 ? WeightLayout::Int4K4 : WeightLayout::Int8Panel64,
               {group, (flags & 2) != 0}};
    if (k4) {
        options.int4.int8_head = (flags & 4) != 0;
        options.int4.int8_layers.resize(c.layers);
        for (auto& mask : options.int4.int8_layers) {
            std::uint8_t bits;
            read(&bits, 1);
            if (bits & 0x80)
                throw std::runtime_error("invalid MPFQ precision mask");
            for (std::size_t j = 0; j < mask.size(); ++j)
                mask[j] = (bits & (1u << j)) != 0;
        }
    }
    check_options(options.int8);
    if (options.capacity <= 0 || options.capacity > c.context)
        throw std::invalid_argument("decoder capacity outside MPFQ context range");
    auto expected = file_bytes(c, options, aligned_);
    if (segments) {
        const auto embeddings = (c.vocabulary + CheckedBlocks::rows - 1) / CheckedBlocks::rows;
        // One checksum per embedding chunk, norm, code array and scale array.
        expected += 8 * (embeddings + 1 + (options.int8.fp32_head ? 1 : 2) + 16 * c.layers);
    }
    padding(magic_size + 12 * 4 + options.int4.int8_layers.size());
    if (mapping_) {
        if (expected != size_)
            throw std::runtime_error("mapped MPFQ file length mismatch");
        return;
    }
    const auto payload = file_.tellg();
    file_.seekg(0, std::ios::end);
    if (expected > std::numeric_limits<std::size_t>::max() ||
        file_.tellg() != std::streampos(static_cast<std::streamoff>(expected)))
        throw std::runtime_error("MPFQ file length mismatch");
    file_.seekg(payload);
}

Tensor PackedCheckpoint::tensor(const Shape& shape) {
    if (mapping_) {
        TensorLayout layout(shape);
        const auto bytes = layout.size_bytes(DataType::Float32);
        const auto* p = mapping_.get() + offset_;
        if (segments && shape.size() == 2) {
            const auto chunk = CheckedBlocks::rows * config.hidden * sizeof(float);
            for (std::size_t pos = 0; pos < bytes; pos += chunk)
                view(std::min(chunk, bytes - pos), BlockType::Float);
            segments->boundaries.push_back(segments->blocks.size());
        } else {
            view(bytes, BlockType::Float);
        }
        auto owner = std::make_shared<Buffer>(std::shared_ptr<const void>(mapping_, p), bytes, 64);
        if (!segments) {
            check_floats(reinterpret_cast<const float*>(p), layout.numel());
            padding(bytes);
        }
        return Tensor::from_storage(shape, DataType::Float32, Storage(std::move(owner), 0, bytes));
    }
    Tensor t(shape);
    read(t.data<float>(), t.size_bytes());
    check_floats(t.data<float>(), t.numel());
    padding(t.size_bytes());
    return t;
}

PackedMatMulRhs
PackedCheckpoint::matrix(std::size_t k, std::size_t n, Projection kind, std::size_t layer) {
    PackedMatMulRhs w;
    w.inner_ = k;
    w.columns_ = n;
    w.layout_ = layout(options, kind, layer);
    auto block = [&](auto& owned, auto& target, std::size_t count, BlockType type) {
        using T = typename std::decay_t<decltype(owned)>::value_type;
        const auto bytes = count * sizeof(T);
        if (mapping_) {
            const auto* p = view(bytes, type);
            if (reinterpret_cast<std::uintptr_t>(p) % 64)
                throw std::runtime_error("misaligned MPFQ matrix");
            target = std::shared_ptr<const T>(mapping_, reinterpret_cast<const T*>(p));
            w.mapped_bytes_ += bytes;
        } else {
            owned.resize(count);
            read(owned.data(), bytes);
        }
        if (!segments)
            padding(bytes);
    };
    if (w.layout_ == WeightLayout::Panel64) {
        w.layout_ = n % 64 ? WeightLayout::RowMajor : WeightLayout::Panel64;
        block(w.data_, w.mapped_fp32_, k * n, BlockType::Float);
        if (!segments)
            check_floats(w.data(), k * n);
    } else {
        w.group_size_ = options.int8.group_size;
        w.preinterleaved_ = options.layout == WeightLayout::Int4K4;
        if (w.layout_ == WeightLayout::Int4K4) {
            block(w.nibbles_, w.mapped_int4_, k * n / 2, BlockType::Int4);
            // Symmetric [-7,7] uses bias 8. Zero is reserved.
            const auto* codes = w.int4_data();
            for (std::size_t i = 0; !segments && i < k * n / 2; ++i)
                if (!(codes[i] & 15) || !(codes[i] >> 4))
                    throw std::runtime_error("invalid MPFQ nibble");
        } else {
            block(w.quantized_, w.mapped_int8_, k * n, BlockType::Int8);
            const auto* codes = w.int8_data();
            if (!segments && std::find(codes, codes + k * n, -128) != codes + k * n)
                throw std::runtime_error("invalid signed MPFQ weight");
        }
        const auto count = ((k - 1) / w.group_size_ + 1) * n;
        block(w.scales_, w.mapped_scales_, count, BlockType::Scale);
        if (!segments)
            check_floats(w.scales(), count, true);
    }
    return w;
}

void PackedCheckpoint::finish() {
    std::uint64_t stored;
    if (mapping_) {
        if (segments) {
            for (auto& b : segments->blocks)
                read(&b.checksum, sizeof(b.checksum));
        }
        if (size_ - offset_ != sizeof(stored))
            throw std::runtime_error("incomplete mapped MPFQ");
        std::memcpy(&stored, mapping_.get() + offset_, sizeof(stored));
        if (stored != hash_)
            throw std::runtime_error("invalid mapped MPFQ checksum");
        if (segments) {
            const auto& blocks = segments->blocks;
            segments->flags = std::make_unique<std::once_flag[]>(blocks.size());
            if (policy_ == WeightLoading::Eager) {
                for (std::size_t i = 0; i < blocks.size(); ++i)
                    segments->check(i);
            } else if (policy_ == WeightLoading::Prefetch) {
                const auto* start = blocks.at(segments->boundaries.front()).data;
                const auto& last = blocks.back();
                prefetch_weights(start, last.data + last.size - start);
            } else if (policy_ == WeightLoading::AsyncFixed ||
                       policy_ == WeightLoading::AsyncAdaptive ||
                       policy_ == WeightLoading::AsyncCost) {
                segments->start(mapping_, policy_);
            } else if (policy_ != WeightLoading::OnDemand) {
                throw std::invalid_argument("invalid weight loading policy");
            }
        }
        return;
    }
    if (!file_.read(reinterpret_cast<char*>(&stored), sizeof(stored)) || stored != hash_ ||
        file_.peek() != std::char_traits<char>::eof())
        throw std::runtime_error("invalid MPFQ checksum or trailing bytes");
}

static void export_packed(const std::string& source,
                          const std::string& destination,
                          LlamaOptions o,
                          bool aligned = false,
                          bool segmented = false) {
    check_platform();
    check_options(o.int8);
    mpfx::ModelReader reader(source);
    if (reader.config().qkv_bias)
        throw std::invalid_argument("MPFQ cannot store QKV bias; use online MPFX packing");
    const auto model = reader.load();
    const auto& c = model->config;
    const bool k4 = o.layout == WeightLayout::Int4K4;
    if (k4) {
        auto& masks = o.int4.int8_layers;
        if (masks.empty())
            masks.resize(c.layers);
        if (masks.size() != static_cast<std::size_t>(c.layers) ||
            (o.int4.int8_head && o.int8.fp32_head))
            throw std::invalid_argument("inconsistent INT4 plan");
        if (o.int4.int8_attention)
            for (auto& mask : masks)
                std::fill_n(mask.begin(), static_cast<std::size_t>(Projection::Up), true);
    }
    auto expected = file_bytes(c, o, aligned);
    // Exclusive creation protects both existing exports and the source itself.
    auto* file = std::fopen(destination.c_str(), "wbx");
    if (!file)
        throw std::runtime_error("cannot create new MPFQ file: " + destination);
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
        auto padding = [&](std::size_t bytes) {
            static constexpr unsigned char zeros[64]{};
            if (aligned && pad(bytes))
                write(zeros, pad(bytes));
        };
        std::vector<std::uint64_t> checksums;
        auto block = [&](const void* ptr, std::size_t bytes) {
            if (segmented) {
                const auto header_hash = hash;
                hash = 14695981039346656037ULL;
                write(ptr, bytes);
                padding(bytes);
                checksums.push_back(hash);
                hash = header_hash;
                return;
            }
            write(ptr, bytes);
            padding(bytes);
        };
        raw(segmented ? "MPFQ0004" : aligned ? aligned_magic : k4 ? k4_magic : magic, magic_size);
        const std::int32_t dims[] = {c.layers,
                                     c.hidden,
                                     c.intermediate,
                                     c.heads,
                                     c.kv_heads,
                                     c.vocabulary,
                                     c.context,
                                     c.eos};
        const std::uint32_t flags =
            (c.tied ? 1u : 0u) | (o.int8.fp32_head ? 2u : 0u) | (o.int4.int8_head ? 4u : 0u);
        const auto group = static_cast<std::uint32_t>(o.int8.group_size);
        write(dims, sizeof(dims));
        write(&c.rms_epsilon, 4);
        write(&c.rope_theta, 4);
        write(&flags, 4);
        write(&group, 4);
        for (const auto& mask : o.int4.int8_layers) {
            std::uint8_t bits = 0;
            for (std::size_t j = 0; j < mask.size(); ++j)
                if (mask[j])
                    bits |= static_cast<std::uint8_t>(1u << j);
            write(&bits, 1);
        }
        padding(magic_size + 12 * 4 + o.int4.int8_layers.size());
        auto tensor = [&](const std::string& name) {
            const auto& t = model->get(name);
            const auto chunk = segmented && t.rank() == 2
                                   ? CheckedBlocks::rows * c.hidden * sizeof(float)
                                   : t.size_bytes();
            for (std::size_t pos = 0; pos < t.size_bytes(); pos += chunk)
                block(t.data<float>() + pos / 4, std::min(chunk, t.size_bytes() - pos));
        };
        auto matrix = [&](const std::string& name, Projection kind, int layer = 0) {
            const auto type = layout(o, kind, layer);
            PackedMatMulRhs w(
                model->get(name), kind == Projection::Head && c.tied, type, o.int8.group_size);
            if (type == WeightLayout::Panel64) {
                block(w.data(), w.size_bytes());
                return;
            }
            const bool four = type == WeightLayout::Int4K4;
            const auto bytes = w.inner() * w.columns() / (four ? 2 : 1);
            if (four)
                block(w.int4_data(), bytes);
            else {
                if (k4)
                    w.preinterleave_w8a8();
                block(w.int8_data(), bytes);
            }
            block(w.scales(), w.size_bytes() - bytes);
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
        if (segmented) {
            const auto bytes = checksums.size() * sizeof(std::uint64_t);
            write(checksums.data(), bytes);
            expected += bytes;
        }
        raw(&hash, sizeof(hash));
        const int status = std::fclose(file);
        file = nullptr;
        if (status || std::filesystem::file_size(destination) != expected)
            throw std::runtime_error("incomplete MPFQ export");
    } catch (...) {
        if (file)
            std::fclose(file);
        std::remove(destination.c_str());
        throw;
    }
}

void export_int8_mpfx(const std::string& source,
                      const std::string& destination,
                      Int8Options options) {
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

void export_mapped_mpfx(const std::string& source, const std::string& destination, Int4Plan plan) {
    LlamaOptions o;
    o.layout = WeightLayout::Int4K4;
    o.int8 = plan.quantization;
    o.int4 = std::move(plan.overrides);
    export_packed(source, destination, std::move(o), true);
}

void export_segmented_mpfx(const std::string& source,
                           const std::string& destination,
                           Int4Plan plan) {
    LlamaOptions o;
    o.layout = WeightLayout::Int4K4;
    o.int8 = plan.quantization;
    o.int4 = std::move(plan.overrides);
    export_packed(source, destination, std::move(o), true, true);
}
} // namespace tinyinfer::cpu
