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
using Tokens = std::vector<TokenId>;
constexpr int steps = 16, capacity = 512 + steps;

struct Session {
    PagedDecoderPool pages;
    std::vector<std::unique_ptr<DecodeContext>> contexts;
    std::vector<DecodeBatchRow> rows;
    DecodeBatchWorkspace scratch;

    Session(const DecoderPlan& plan,
            const std::shared_ptr<ProjectionScheduler>& scheduler,
            int batch,
            bool parallel)
        : pages({16, batch * ((capacity + 15) / 16), 0},
                plan.kv_layout(),
                static_cast<int>(plan.vocabulary_size()),
                default_allocator()) {
        for (int i = 0; i < batch; ++i) {
            contexts.emplace_back(
                new DecodeContext(plan.create_context_with_kv(pages.create(std::to_string(i)))));
            auto& ctx = *contexts.back();
            ctx.set_thread_pool(scheduler->pool());
            ctx.set_projection_scheduler(scheduler);
            ctx.enable_joint_decode();
            ctx.enable_parallel_attention(parallel);
            rows.push_back({&ctx, 0});
        }
    }
};
} // namespace

int main(int argc, char** argv) try {
    if (argc != 3)
        throw std::invalid_argument("usage: miniprefix_batch_attention model.mpf samples.txt");
    std::ifstream file(argv[2]);
    Tokens ids;
    for (std::string line; std::getline(file, line);) {
        std::istringstream in(line);
        std::string kind, name;
        if (in >> kind >> name && kind == "text")
            for (TokenId id; in >> id;)
                ids.push_back(id);
    }
    if (ids.size() < capacity + 16)
        throw std::invalid_argument("short samples");
    auto model = load_mpfx_decoder(argv[1], capacity, WeightLayout::Int8Panel64, {64, false});
    auto& plan = model.plan;
    plan.preinterleave_w8a8();
    auto scheduler = std::make_shared<ProjectionScheduler>(std::make_shared<ThreadPool>(4));
    std::cout << "history,batch,step,parallel,profiled,elapsed_ns,attention_ns,threads,identical\n";
    using Clock = std::chrono::steady_clock;
    for (int batch : {1, 2, 4, 8, 16}) {
        Session serial(plan, scheduler, batch, false), parallel(plan, scheduler, batch, true);
        Session* paths[] = {&serial, &parallel};
        int length = 0;
        for (int history : {16, 128, 512}) {
            // Continue the same teacher-forced sequence between measured windows.
            for (int i = 0; i < batch; ++i) {
                Tokens prompt(ids.begin() + i + length, ids.begin() + i + history);
                for (auto* path : paths)
                    path->contexts[i]->append(prompt, AppendMode::Prefill);
            }
            for (int step = 0; step < steps; ++step) {
                const bool profiled = step % 3 == 0;
                const float* result[2]{};
                std::int64_t elapsed[2]{};
                DecodeBatchProfile trace[2];
                for (int pass = 0; pass < 2; ++pass) {
                    const int p = (step + pass) % 2;
                    auto& path = *paths[p];
                    for (int i = 0; i < batch; ++i)
                        path.rows[i].token = ids[i + history + step];
                    if (batch > 1) {
                        std::vector<DecodeInput> inputs;
                        for (int i = 0; i < batch; ++i)
                            inputs.push_back({std::to_string(i), path.rows[i].token});
                        auto& pending = path.pages.prepared;
                        pending = path.pages.manager.prepare_decode_batch(inputs);
                        if (pending.empty())
                            throw std::runtime_error("batch declined");
                        std::reverse(pending.begin(), pending.end());
                    }
                    const auto start = Clock::now();
                    result[p] = path.scratch.decode(path.rows, profiled ? &trace[p] : nullptr);
                    elapsed[p] =
                        std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - start)
                            .count();
                }
                if (std::memcmp(
                        result[0], result[1], batch * plan.vocabulary_size() * sizeof(float)))
                    throw std::runtime_error(
                        "different logits at history " + std::to_string(history) + " batch " +
                        std::to_string(batch) + " step " + std::to_string(step));
                for (int p = 0; p < 2; ++p) {
                    std::uint64_t ns = 0;
                    std::size_t team = 0;
                    for (const auto& layer : trace[p].layers) {
                        ns += layer.attention_ns;
                        team = std::max(team, layer.attention_threads);
                    }
                    std::cout << history << ',' << batch << ',' << step << ',' << p << ','
                              << profiled << ',' << elapsed[p] << ',' << ns << ',' << team
                              << ",1\n";
                }
            }
            length = history + steps;
            std::cout.flush();
        }
    }
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
