#include "../src/backend/cpu/paged_decoder_kv.h"
#include "tinyinfer/backend/cpu/mpfx_decoder.h"

#include <algorithm>
#include <chrono>
#include <cstring>
#include <fstream>
#include <iostream>
#include <sstream>

using namespace miniprefix;
using namespace tinyinfer;
using namespace tinyinfer::cpu;

namespace {
using Clock = std::chrono::steady_clock;
using Tokens = std::vector<TokenId>;
constexpr int capacity = 512, steps = 16;

class CountingAllocator final : public Allocator {
public:
    std::size_t live = 0, peak = 0;
    std::string_view name() const noexcept override {
        return "attention-bench";
    }
    void* allocate(std::size_t bytes, std::size_t alignment) override {
        auto* data = default_allocator()->allocate(bytes, alignment);
        live += bytes;
        peak = std::max(live, peak);
        return data;
    }
    void deallocate(void* data, std::size_t bytes, std::size_t alignment) noexcept override {
        live -= bytes;
        default_allocator()->deallocate(data, bytes, alignment);
    }
};

struct Variant {
    const char* name;
    int page;
    PagedAttentionMode mode;
};
const Variant modes[] = {{"dense", 0, PagedAttentionMode::Segmented},
                         {"gather", 8, PagedAttentionMode::Gather},
                         {"native", 8, PagedAttentionMode::Segmented},
                         {"gather", 32, PagedAttentionMode::Gather},
                         {"native", 32, PagedAttentionMode::Segmented}};

Tokens read_tokens(const char* path) {
    std::ifstream file(path);
    Tokens tokens;
    for (std::string line; tokens.size() < capacity && std::getline(file, line);) {
        std::istringstream in(line);
        std::string kind, name;
        in >> kind >> name;
        if (kind != "text")
            continue;
        for (TokenId id; in >> id;)
            tokens.push_back(id);
    }
    if (tokens.size() < capacity)
        throw std::runtime_error("expected 512 text tokens");
    tokens.resize(capacity);
    return tokens;
}

struct Session {
    std::shared_ptr<CountingAllocator> alloc = std::make_shared<CountingAllocator>();
    std::unique_ptr<PagedDecoderPool> pool;
    std::unique_ptr<DecodeContext> ctx;
    std::size_t payload = 0, gather = 0, descriptors = 0;

    Session(const DecoderPlan& plan,
            const std::shared_ptr<ProjectionScheduler>& scheduler,
            Variant v,
            int limit) {
        if (v.page) {
            const KvCacheConfig config{v.page, (limit + v.page - 1) / v.page, 0};
            pool = std::make_unique<PagedDecoderPool>(
                config, plan.kv_layout(), static_cast<int>(plan.vocabulary_size()), alloc, v.mode);
            payload = pool->manager.reserved_bytes();
            gather = alloc->live - payload;
            descriptors = pool->segment_bytes();
            if (v.mode == PagedAttentionMode::Segmented && gather)
                throw std::runtime_error("unexpected native KV scratch");
            ctx.reset(new DecodeContext(plan.create_context_with_kv(pool->create("bench"), alloc)));
        } else {
            payload = plan.dense_kv_bytes();
            ctx.reset(new DecodeContext(plan.create_context(alloc)));
        }
        ctx->set_thread_pool(scheduler->pool());
        ctx->enable_joint_decode();
        ctx->set_projection_scheduler(scheduler);
    }
};

void compare(const Tensor& row, const Tensor& ref, int position) {
    if (row.shape() != ref.shape() || std::memcmp(row.data(), ref.data(), ref.size_bytes()))
        throw std::runtime_error("logits mismatch at position " + std::to_string(position));
}

double ms(Clock::duration elapsed) {
    return std::chrono::duration<double, std::milli>(elapsed).count();
}
} // namespace

int main(int argc, char** argv) try {
    if (argc != 3)
        throw std::invalid_argument("usage: miniprefix_cpu_attention_bench model.mpf samples.txt");
    const auto ids = read_tokens(argv[2]);
    auto threads = std::make_shared<ThreadPool>(4);
    std::cout << "context,trial,path,page,prefill_ms,decode_ms_per_token,attention_ms_per_token,"
                 "pool_bytes,gather_bytes,descriptor_bytes,peak_tensor_bytes,checked\n";
    for (int length : {64, 256, capacity}) {
        auto model = load_mpfx_decoder(argv[1], length, WeightLayout::Int8Panel64, {64, false});
        auto& plan = model.plan;
        plan.preinterleave_w8a8();
        auto scheduler = std::make_shared<ProjectionScheduler>(threads);
        const int prompt = length - steps;
        const Tokens input(ids.begin(), ids.begin() + prompt);
        std::vector<Tensor> reference;
        {
            auto oracle = plan.create_context();
            reference.push_back(oracle.prefill({ids[0]}));
            for (int i = 1; i < length; ++i)
                reference.push_back(oracle.decode(ids[i]));
        }
        // Serial replay verifies every position including the prompt interior.
        // Timed runs below use chunked prefill and check outputs outside timing.
        for (auto v : modes) {
            Session s(plan, scheduler, v, length);
            compare(s.ctx->prefill({ids[0]}), reference[0], 1);
            for (int i = 1; i < length; ++i)
                compare(s.ctx->decode(ids[i]), reference[i], i + 1);
        }
        for (int trial = 0; trial < 3; ++trial) {
            for (int index = 0; index < 5; ++index) {
                const auto v = modes[(index + 2 * trial) % 5];
                Session s(plan, scheduler, v, length);
                DecodeProfile profile;
                auto start = Clock::now();
                auto last = s.ctx->prefill(input, &profile);
                const double prefill = ms(Clock::now() - start);
                compare(last, reference[prompt - 1], prompt);
                double elapsed = 0, attention = 0;
                for (int i = prompt; i < length; ++i) {
                    start = Clock::now();
                    auto row = s.ctx->decode(ids[i], &profile);
                    elapsed += ms(Clock::now() - start);
                    attention += profile.attention_ns / 1e6;
                    compare(row, reference[i], i + 1);
                }
                std::cout << length << ',' << trial << ',' << v.name << ',' << v.page << ','
                          << prefill << ',' << elapsed / steps << ',' << attention / steps << ','
                          << s.payload << ',' << s.gather << ',' << s.descriptors << ','
                          << s.alloc->peak << ',' << steps + 1 << std::endl;
            }
        }
    }
    return 0;
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
