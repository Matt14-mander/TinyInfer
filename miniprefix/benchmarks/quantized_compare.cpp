#include "miniprefix/quantized_cpu_runner.h"

#include <cstring>
#include <fstream>
#include <iostream>
#include <sstream>

using namespace miniprefix;
using namespace tinyinfer::cpu;

int main(int argc, char** argv) try {
    const bool paged = argc == 4 && std::string(argv[3]) == "paged";
    const bool prefix = argc == 4 && std::string(argv[3]) == "prefix";
    if (argc != 3 && !paged && !prefix)
        throw std::invalid_argument("usage: miniprefix_quantized_compare model.mpf samples.txt [paged|prefix]");
    constexpr int length = 96;
    auto model = load_mpfx_decoder(argv[1],length,WeightLayout::Int8Panel64,{64,false});
    model.plan.preinterleave_w8a8();
    auto pool = std::make_shared<ThreadPool>(4);
    auto scheduler = std::make_shared<ProjectionScheduler>(pool);
    auto runner = prefix ? make_paged_quantized_cpu_runner(model,scheduler,{7,64,16})
                  : paged ? make_paged_quantized_cpu_runner(model,scheduler,{7,28,0})
                        : make_quantized_cpu_runner(model,scheduler);
    auto oracle = model.plan.create_context(); // single-thread, no joint projection
    std::ifstream file(argv[2]);
    int texts = 0;
    std::cout << "text,position,phase,vocab,identical,chunk_checked"
              << (prefix ? ",full_checked,partial_checked" : "") << '\n';
    for (std::string line; texts < 3 && std::getline(file,line);) {
        std::istringstream in(line);
        std::string kind, name;
        in >> kind >> name;
        if (kind != "text") continue;
        std::vector<TokenId> ids(length);
        for (auto& id : ids) if (!(in >> id)) throw std::invalid_argument("short text");
        ++texts;
        oracle.reset();
        runner->create("single");
        runner->create("chunked");
        int begin = 0;
        for (int i = 0; i < length; ++i) {
            const auto expected = i ? oracle.decode(ids[i]) : oracle.prefill({ids[i]});
            const auto phase = i < 48 ? SchedulePhase::Prefill : SchedulePhase::Decode;
            auto check = [&](const RequestId& id, int start) {
                const auto result = runner->append_scheduled(id, {ids.begin()+start,ids.begin()+i+1}, phase);
                const auto& row = std::get<std::vector<float>>(result);
                if (row.size() != expected.numel() ||
                    std::memcmp(row.data(),expected.data(),expected.size_bytes()))
                    throw std::runtime_error(name+" "+id+" mismatch at "+std::to_string(i+1));
            };
            check("single",i);
            if (prefix) {
                if (i==41 || i==46) {
                    runner->cache_prefix("single");
                    const auto branch = i==41 ? "full" : "partial";
                    runner->create(branch);
                    if (runner->reuse_prefix(branch,ids)!=std::size_t(i+1))
                        throw std::runtime_error("unexpected prefix length");
                }
                if (i>=42) check("full",i);
                if (i>=47) check("partial",i);
            }
            // Initial chunk, 33-token continuation across a workspace boundary,
            // one-token prefill tail, then 48 Decode calls.
            const bool chunk = i == 13 || i >= 46;
            if (chunk) {
                check("chunked",begin);
                begin = i+1;
            }
            std::cout << name << ',' << i+1 << ',' << (i < 48 ? "prefill" : "decode")
                      << ',' << expected.numel() << ",1," << chunk;
            if (prefix) std::cout << ',' << (i>=42) << ',' << (i>=47);
            std::cout << '\n';
        }
        runner->release("chunked");
        runner->release("single");
        if (prefix) {
            runner->release("full");
            runner->release("partial");
            runner->clear_prefix_cache();
        }
    }
    const auto stats = runner->stats();
    if (texts != 3 || stats.live_sequences || stats.live_kv_bytes || stats.forward_tokens != 6*length + (prefix ? 3*(54+49) : 0))
        throw std::runtime_error("missing inputs or wrong lifecycle counters");
    if (paged && (stats.kv_live_blocks || stats.kv_peak_blocks != 28))
        throw std::runtime_error("unexpected page use");
    if (prefix && (stats.prefix_hits!=6 || stats.prefix_reused_tokens!=3*(42+47) ||
                   runner->cost_stats().cow_pages!=6))
        throw std::runtime_error("unexpected prefix/COW counters");
    return 0;
} catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
}
