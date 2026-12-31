#include "miniprefix/engine.h"
#include "miniprefix/quantized_cpu_runner.h"

#include <algorithm>
#include <array>
#include <cstring>
#include <fstream>
#include <iostream>
#include <map>
#include <sstream>

using namespace miniprefix;
using namespace tinyinfer::cpu;

namespace {
// Diagnostic only: retain the row used by Engine for each emitted token.
// Reference computation runs between steps so it cannot train the cost model.
class CaptureRunner final : public ModelRunner {
    using Tokens = std::vector<TokenId>;
    std::unique_ptr<ModelRunner> inner;

public:
    std::map<RequestId, std::vector<float>> last;
    explicit CaptureRunner(std::unique_ptr<ModelRunner> runner) : inner(std::move(runner)) {}
    const ModelConfig& config() const override {
        return inner->config();
    }
    int context_limit() const override {
        return inner->context_limit();
    }
    KvAdmission reserve_request(const RequestId& id, std::size_t n, const Tokens& p) override {
        return inner->reserve_request(id, n, p);
    }
    void release_reservation(const RequestId& id) noexcept override {
        inner->release_reservation(id);
    }
    void create(const RequestId& id) override {
        inner->create(id);
    }
    void release(const RequestId& id) override {
        inner->release(id);
    }
    void clear() override {
        inner->clear();
    }
    RunnerStats stats() const override {
        return inner->stats();
    }
    bool supports_packed_prefill() const override {
        return inner->supports_packed_prefill();
    }
    std::size_t batch_prefix_size(const std::vector<BatchInput>& rows) override {
        return inner->batch_prefix_size(rows);
    }
    std::size_t reuse_prefix(const RequestId& id, const Tokens& p) override {
        return inner->reuse_prefix(id, p);
    }
    std::optional<std::size_t> try_stage_prefix(const RequestId& id,
                                                const Tokens& p,
                                                const std::vector<BatchInput>& prior) override {
        return inner->try_stage_prefix(id, p, prior);
    }
    void finish_staged_prefix(const RequestId& id, const Tokens& p) override {
        inner->finish_staged_prefix(id, p);
    }
    void cache_prefix(const RequestId& id) override {
        inner->cache_prefix(id);
    }
    std::vector<float> append(const RequestId& id, const Tokens& t) override {
        return inner->append(id, t);
    }
    GenerationResult append_scheduled(const RequestId& id,
                                      const Tokens& t,
                                      SchedulePhase phase,
                                      bool require_logits) override {
        auto result = inner->append_scheduled(id, t, phase, require_logits);
        last[id] = std::get<std::vector<float>>(result);
        return result;
    }
    std::optional<std::vector<std::vector<float>>>
    append_batch(const std::vector<BatchInput>& rows) override {
        auto result = inner->append_batch(rows);
        if (result)
            for (std::size_t i = 0; i < rows.size(); ++i)
                last[rows[i].id] = result->at(i);
        return result;
    }
};

void compare_budget(const MpfxDecoder& model,
                    std::shared_ptr<ProjectionScheduler> pool,
                    const char* path,
                    bool joint,
                    bool policies) {
    using Tokens = std::vector<TokenId>;
    std::ifstream file(path);
    std::vector<Tokens> prompts;
    for (std::string line; prompts.size() < 6 && std::getline(file, line);) {
        std::istringstream in(line);
        std::string kind, name;
        if (!(in >> kind >> name) || kind != "text")
            continue;
        Tokens ids(std::array<int, 3>{24, 64, 128}[prompts.size() % 3]);
        for (auto& id : ids)
            if (!(in >> id))
                break;
        if (in.fail())
            continue; // Use the next complete sample for this length.
        prompts.push_back(std::move(ids));
    }
    if (prompts.size() != 6)
        throw std::runtime_error("missing prompts");
    if (policies)
        std::cout << "policy,";
    if (joint)
        std::cout << "joint,";
    std::cout << "target_us,shared,step,id,position,token,vocab,identical\n";
    const std::array<const char*, 4> names{"fixed", "dynamic", "joint", "auto"};
    for (int shared : {0, 17})
        for (int mode = 0; mode < (policies ? 4 : 2); ++mode) {
            const int policy = joint ? mode + 1 : mode;
            const unsigned target = policy ? 65000u : 0u;
            auto runner = std::make_unique<CaptureRunner>(
                make_paged_quantized_cpu_runner(model, pool, {16, 256, shared ? 128 : 0}));
            auto* capture = runner.get();
            auto oracle = make_quantized_cpu_runner(model, pool);
            auto texts = prompts;
            if (shared) {
                Tokens seed(texts.front().begin(), texts.front().begin() + shared);
                for (auto& text : texts)
                    std::copy(seed.begin(), seed.end(), text.begin());
                capture->create("seed");
                capture->append("seed", seed);
                capture->cache_prefix("seed");
                capture->release("seed");
            }
            EngineConfig config{8, 256, 96, 160};
            config.decode_target_us = target;
            config.joint_latency = policy == 2;
            config.auto_latency = policy == 3;
            Engine engine(std::move(runner), config);
            std::map<RequestId, int> emitted;
            std::map<RequestId, TokenId> previous;
            auto submit = [&](std::size_t i) {
                const auto id = std::to_string(i);
                engine.submit({id, texts[i], {12}});
                oracle->create(id);
            };
            submit(0); // Start a generation before the mixed-length burst.
            for (int step = 0; step < 256; ++step) {
                if (step == 1)
                    for (std::size_t i = 1; i < texts.size(); ++i)
                        submit(i);
                if (!engine.step() || engine.failed())
                    throw std::runtime_error("budget engine failed");
                for (const auto& event : engine.poll_events()) {
                    const auto& id = event.request_id;
                    const auto pos = emitted[id]++;
                    auto expected = oracle->append_scheduled(
                        id,
                        pos ? Tokens{previous.at(id)} : texts.at(std::stoi(id)),
                        pos ? SchedulePhase::Decode : SchedulePhase::Prefill);
                    const auto& gold = std::get<std::vector<float>>(expected);
                    const auto& row = capture->last.at(id);
                    if (!event.token_id || gold.size() != row.size() ||
                        std::memcmp(gold.data(), row.data(), gold.size() * sizeof(float)) ||
                        *event.token_id !=
                            std::max_element(gold.begin(), gold.end()) - gold.begin())
                        throw std::runtime_error("budget logits mismatch");
                    previous[id] = *event.token_id;
                    if (policies)
                        std::cout << names[policy] << ',';
                    if (joint)
                        std::cout << mode << ',';
                    std::cout << target << ',' << shared << ',' << step << ',' << id << ',' << pos
                              << ',' << previous[id] << ',' << row.size() << ",1\n";
                }
                if (engine.idle())
                    break;
            }
            if (!engine.idle() || emitted.size() != texts.size() ||
                capture->stats().live_sequences ||
                capture->stats().prefix_reused_tokens < shared * texts.size())
                throw std::runtime_error("budget drain");
            for (auto& entry : emitted)
                if (entry.second != 12)
                    throw std::runtime_error("incomplete budget sequence");
        }
}

void compare_batches(const MpfxDecoder& model,
                     std::shared_ptr<ProjectionScheduler> scheduler,
                     const char* path,
                     bool sweep) {
    using Tokens = std::vector<TokenId>;
    std::ifstream file(path);
    std::vector<Tokens> texts;
    for (std::string line; texts.size() < 3 && std::getline(file, line);) {
        std::istringstream in(line);
        std::string kind, name;
        in >> kind >> name;
        if (kind != "text")
            continue;
        Tokens ids(96);
        for (auto& id : ids)
            if (!(in >> id))
                throw std::invalid_argument("short text");
        texts.push_back(std::move(ids));
    }
    if (texts.size() != 3)
        throw std::invalid_argument("missing batch samples");
    // Use a shared partial tail followed by three different continuations.
    const Tokens seed(texts[0].begin(), texts[0].begin() + 17);
    for (auto& ids : texts)
        std::copy(seed.begin(), seed.end(), ids.begin());
    std::cout << "backend,step,batch_size,id,position,vocab,identical\n";
    for (bool paged : {false, true}) {
        auto runner = paged ? make_paged_quantized_cpu_runner(model, scheduler, {7, 96, 32})
                            : make_quantized_cpu_runner(model, scheduler);
        auto serial = make_quantized_cpu_runner(model, scheduler);
        if (paged) {
            runner->create("seed");
            runner->append("seed", seed);
            runner->cache_prefix("seed");
            runner->release("seed");
        }
        const int starts[]{19, 24, 31};
        for (int i = 0; i < 3; ++i) {
            auto id = std::to_string(i);
            Tokens prompt(texts[i].begin(), texts[i].begin() + starts[i]);
            runner->create(id);
            serial->create(id);
            auto hit = runner->reuse_prefix(id, prompt);
            if (hit != (paged ? seed.size() : 0))
                throw std::runtime_error("wrong restored length");
            auto actual = runner->append(id, {prompt.begin() + hit, prompt.end()});
            auto expected = serial->append(id, prompt);
            if (std::memcmp(actual.data(), expected.data(), actual.size() * sizeof(float)))
                throw std::runtime_error("batch prompt mismatch");
        }
        std::size_t checked = 0;
        for (int step = 0; step < 72; ++step) {
            std::vector<DecodeInput> inputs;
            for (int j = 0; j < 3; ++j) {
                const auto i = (j + step) % 3;
                if (starts[i] + step < 96)
                    inputs.push_back({std::to_string(i), texts[i][starts[i] + step]});
            }
            auto outputs = runner->append_decode_batch(inputs);
            if (!outputs || outputs->size() != inputs.size())
                throw std::runtime_error("batch declined");
            for (std::size_t j = 0; j < inputs.size(); ++j) {
                const auto& item = inputs[j];
                const auto ref = serial->append(item.id, {item.token});
                const auto& row = outputs->at(j);
                if (row.size() != ref.size() ||
                    std::memcmp(row.data(), ref.data(), ref.size() * sizeof(float)))
                    throw std::runtime_error("batch mismatch at " + item.id + " step " +
                                             std::to_string(step));
                runner->cache_prefix(item.id);
                std::cout << (paged ? "paged" : "dense") << ',' << step << ',' << inputs.size()
                          << ',' << item.id << ',' << starts[std::stoi(item.id)] + step + 1 << ','
                          << row.size() << ",1\n";
                ++checked;
            }
        }
        const auto stats = runner->decode_batch_stats();
        if (stats.batches != 72 || stats.rows != checked || stats.fallbacks ||
            (paged &&
             (runner->stats().prefix_reused_tokens != 51 || !runner->cost_stats().cow_pages)))
            throw std::runtime_error("batch counters");
        runner->clear();
        if (runner->stats().live_sequences || runner->stats().live_kv_bytes)
            throw std::runtime_error("batch cleanup");
        if (!sweep)
            continue;
        // Direct runner creation reserves the entire context per live request.
        if (paged)
            runner = make_paged_quantized_cpu_runner(model, scheduler, {7, 256, 0});
        serial->clear();
        std::vector<int> positions;
        for (int i = 0; i < 16; ++i) {
            positions.push_back(17 + i);
            const auto id = std::to_string(i);
            const auto& ids = texts[i % 3];
            Tokens prompt(ids.begin(), ids.begin() + positions.back());
            runner->create(id);
            serial->create(id);
            runner->append(id, prompt);
            serial->append(id, prompt);
        }
        int step = 72;
        for (int size : {1, 2, 4, 8, 16, 8, 4, 2, 16}) {
            std::vector<DecodeInput> inputs;
            for (int j = 0; j < size; ++j) {
                int i = (step + j) % 16;
                inputs.push_back({std::to_string(i), texts[i % 3][positions[i]++]});
            }
            auto outputs = runner->append_decode_batch(inputs);
            if ((size == 1 && outputs) ||
                (size > 1 && (!outputs || outputs->size() != inputs.size())))
                throw std::runtime_error("unexpected batch selection");
            for (int j = 0; j < size; ++j) {
                const auto& item = inputs[j];
                const auto ref = serial->append(item.id, {item.token});
                const auto row =
                    outputs ? std::move(outputs->at(j)) : runner->append(item.id, {item.token});
                if (row.size() != ref.size() ||
                    std::memcmp(row.data(), ref.data(), ref.size() * sizeof(float)))
                    throw std::runtime_error("sweep mismatch at " + item.id);
                std::cout << (paged ? "paged" : "dense") << ',' << step << ',' << size << ','
                          << item.id << ',' << positions[std::stoi(item.id)] << ',' << row.size()
                          << ",1\n";
            }
            ++step;
        }
        runner->clear();
    }
}

// Exercise the exact lookahead protocol used by Engine, including a decode
// publisher before new admissions. Check every final vocabulary row against
// a fresh, independent Dense context, then validate subsequent KV reads.
void compare_staged(const MpfxDecoder& model,
                    std::shared_ptr<ProjectionScheduler> scheduler,
                    const char* path) {
    using Tokens = std::vector<TokenId>;
    std::ifstream file(path);
    std::vector<Tokens> prompts;
    for (std::string line; prompts.size() < 4 && std::getline(file, line);) {
        std::istringstream in(line);
        std::string kind, name;
        if (!(in >> kind >> name) || kind != "text")
            continue;
        Tokens ids(32);
        for (auto& id : ids)
            if (!(in >> id))
                throw std::runtime_error("short sample");
        prompts.push_back(std::move(ids));
    }
    if (prompts.size() != 4)
        throw std::runtime_error("missing samples");
    std::cout << "page,hit,mixed,step,row,vocab,identical\n";
    for (int page : {7, 16})
        for (int hit : {0, 16, 17, 31})
            for (bool mixed : {false, true}) {
                auto runner = make_paged_quantized_cpu_runner(model, scheduler, {page, 128, 64});
                auto ref = make_quantized_cpu_runner(model, scheduler);
                if (hit)
                    for (auto& prompt : prompts) {
                        runner->create("seed");
                        runner->append("seed", Tokens(prompt.begin(), prompt.begin() + hit));
                        runner->cache_prefix("seed");
                        runner->release("seed");
                    }
                std::vector<BatchInput> inputs;
                for (int i = 0; i < 4; ++i) {
                    const auto id = std::to_string(i);
                    const auto& prompt = prompts[i];
                    ref->create(id);
                    if ((mixed && !i
                             ? runner->reserve_request(id, 40)
                             : runner->reserve_request(id, 40, prompt)) != KvAdmission::Ready)
                        throw std::runtime_error("unexpected admission failure");
                    if (!i) {
                        runner->create(id);
                        if (mixed) {
                            Tokens history(prompt.begin(), prompt.end() - 1);
                            runner->append(id, history);
                            ref->append(id, history);
                            runner->cache_prefix(id);
                            inputs.push_back({id, {prompt.back()}, true});
                            continue;
                        }
                        if (runner->reuse_prefix(id, prompt) != std::size_t(hit))
                            throw std::runtime_error("first row restore");
                    } else if (runner->try_stage_prefix(id, prompt, inputs) != std::size_t(hit))
                        throw std::runtime_error("unexpected restore barrier");
                    inputs.push_back({id, Tokens(prompt.begin() + hit, prompt.end())});
                }
                for (int step = 0; step < 5; ++step) {
                    auto rows = runner->append_batch(inputs);
                    if (!rows || rows->size() != 4)
                        throw std::runtime_error("staged fallback");
                    for (int i = 0; i < 4; ++i) {
                        const auto id = std::to_string(i);
                        if (!step && i)
                            runner->finish_staged_prefix(id, prompts[i]);
                        const bool decode = inputs[i].decode;
                        auto result = ref->append_scheduled(id,
                                                            decode ? inputs[i].tokens : prompts[i],
                                                            decode ? SchedulePhase::Decode
                                                                   : SchedulePhase::Prefill);
                        const auto& expected = std::get<std::vector<float>>(result);
                        const auto& row = rows->at(i);
                        if (row.size() != expected.size() ||
                            std::memcmp(row.data(), expected.data(), row.size() * sizeof(float)))
                            throw std::runtime_error("staged logits mismatch");
                        runner->cache_prefix(id);
                        inputs[i] = {
                            id,
                            {TokenId(std::max_element(row.begin(), row.end()) - row.begin())},
                            true};
                        std::cout << page << ',' << hit << ',' << mixed << ',' << step << ',' << i
                                  << ',' << row.size() << ",1\n";
                    }
                }
                if (runner->stats().prefix_reused_tokens != std::size_t(hit * (mixed ? 3 : 4)) ||
                    runner->prefill_batch_stats().fallbacks ||
                    runner->decode_batch_stats().fallbacks)
                    throw std::runtime_error("staged accounting");
                runner->clear();
                if (runner->stats().kv_live_blocks)
                    throw std::runtime_error("leaked staged KV");
            }
}

void compare_prefill(const MpfxDecoder& model,
                     std::shared_ptr<ProjectionScheduler> scheduler,
                     const char* path,
                     std::ostream* dump) {
    using Tokens = std::vector<TokenId>;
    std::ifstream file(path);
    std::vector<Tokens> texts;
    for (std::string line; texts.size() < 8 && std::getline(file, line);) {
        std::istringstream in(line);
        std::string kind, name;
        if (!(in >> kind >> name) || kind != "text")
            continue;
        Tokens ids(96);
        for (auto& id : ids)
            if (!(in >> id))
                throw std::runtime_error("short sample");
        texts.push_back(std::move(ids));
    }
    if (texts.size() != 8)
        throw std::runtime_error("missing samples");
    const Tokens prefix(texts[0].begin(), texts[0].begin() + 17);
    const int sizes[]{1, 2, 4, 7, 8, 13, 17, 33};
    std::cout << "backend,step,id,phase,history,count,end,vocab,identical\n";
    for (int page : {0, 7, 16}) {
        auto runner = page ? make_paged_quantized_cpu_runner(model, scheduler, {page, 160, 32})
                           : make_quantized_cpu_runner(model, scheduler);
        auto serial = make_quantized_cpu_runner(model, scheduler);
        if (page) {
            runner->create("seed");
            runner->append("seed", prefix);
            runner->cache_prefix("seed");
            runner->release("seed");
        }
        int positions[8]{};
        for (int i = 0; i < 8; ++i) {
            auto id = std::to_string(i);
            runner->create(id);
            serial->create(id);
            if (i % 2 == 0) {
                std::copy(prefix.begin(), prefix.end(), texts[i].begin());
                if (page) {
                    if (runner->reuse_prefix(id, texts[i]) != prefix.size())
                        throw std::runtime_error("missing partial-page hit");
                } else
                    runner->append(id, prefix);
                serial->append(id, prefix);
                positions[i] = 17;
            }
        }
        for (int step = 0; step < 10; ++step) {
            std::vector<BatchInput> inputs;
            for (int j = 0; j < 8; ++j) {
                const int i = (step + 3 * j) % 8;
                const bool decode = step == 9 || (step >= 5 && i % 3 == 0);
                const int count = decode ? 1 : step ? 1 + (i + step) % 5 : sizes[i];
                auto first = texts[i].begin() + positions[i];
                inputs.push_back({std::to_string(i), Tokens(first, first + count), decode});
            }
            const auto results = runner->append_batch(inputs);
            if (!results || results->size() != 8)
                throw std::runtime_error("batch declined");
            for (std::size_t j = 0; j < inputs.size(); ++j) {
                const auto& item = inputs[j];
                const int i = std::stoi(item.id);
                const auto phase = item.decode ? SchedulePhase::Decode : SchedulePhase::Prefill;
                auto expected = serial->append_scheduled(item.id, item.tokens, phase);
                const auto& ref = std::get<std::vector<float>>(expected);
                const auto& row = results->at(j);
                if (row.size() != ref.size() ||
                    std::memcmp(row.data(), ref.data(), ref.size() * sizeof(float)))
                    throw std::runtime_error("ragged mismatch at " + item.id + " step " +
                                             std::to_string(step));
                if (dump)
                    dump->write(reinterpret_cast<const char*>(row.data()),
                                row.size() * sizeof(float));
                std::cout << (page ? "page" + std::to_string(page) : "dense") << ',' << step << ','
                          << i << ',' << (item.decode ? "decode" : "prefill") << ',' << positions[i]
                          << ',' << item.tokens.size() << ',' << positions[i] + item.tokens.size()
                          << ',' << row.size() << ",1\n";
                positions[i] += static_cast<int>(item.tokens.size());
            }
        }
        const auto stats = runner->prefill_batch_stats();
        if (stats.prefill_batches != 5 || stats.mixed_batches != 4 || stats.decode_tokens != 12 ||
            stats.fallbacks || runner->decode_batch_stats().batches != 1 ||
            (page &&
             (runner->stats().prefix_reused_tokens != 68 || runner->cost_stats().cow_pages != 4)))
            throw std::runtime_error("ragged accounting");
        runner->clear();
        if (runner->stats().live_sequences || runner->stats().kv_live_blocks)
            throw std::runtime_error("leaked ragged sequence");
    }
}
} // namespace

int main(int argc, char** argv) try {
    const bool joint = argc == 4 && std::string(argv[3]) == "joint";
    const bool policies = argc == 4 && std::string(argv[3]) == "policies";
    const bool budget = policies || joint || (argc == 4 && std::string(argv[3]) == "budget");
    const bool staged = argc == 4 && std::string(argv[3]) == "staged";
    const bool paged = argc == 4 && std::string(argv[3]) == "paged";
    const bool prefix = argc == 4 && std::string(argv[3]) == "prefix";
    const bool prefill = (argc == 4 || argc == 5) && std::string(argv[3]) == "prefill";
    const bool adaptive = argc == 4 && std::string(argv[3]) == "adaptive";
    const bool sweep = adaptive || (argc == 4 && std::string(argv[3]) == "sweep");
    const bool batch = sweep || (argc == 4 && std::string(argv[3]) == "batch");
    if (argc != 3 && !paged && !prefix && !batch && !prefill && !staged && !budget)
        throw std::invalid_argument("usage: miniprefix_quantized_compare model.mpf samples.txt "
                                    "[paged|prefix|batch|sweep|adaptive|staged|budget|joint|"
                                    "policies|prefill [logits.bin]]");
    const int length = budget ? 160 : 96;
    auto model = load_mpfx_decoder(argv[1], length, WeightLayout::Int8Panel64, {64, false});
    model.plan.preinterleave_w8a8();
    auto pool = adaptive
                    ? std::make_shared<ThreadPool>(
                          4, ThreadPolicy::Fixed, CoreAffinity::Unbound, 8, SpinPolicy::LoadAware)
                    : std::make_shared<ThreadPool>(4);
    auto scheduler = std::make_shared<ProjectionScheduler>(pool);
    if (budget) {
        compare_budget(model, scheduler, argv[2], joint, policies);
        return 0;
    }
    if (staged) {
        compare_staged(model, scheduler, argv[2]);
        return 0;
    }
    if (prefill) {
        // Optional row-major FP32 stream for byte comparisons across revisions.
        std::ofstream dump;
        if (argc == 5) {
            dump.exceptions(std::ios::failbit | std::ios::badbit);
            dump.open(argv[4], std::ios::binary);
        }
        compare_prefill(model, scheduler, argv[2], argc == 5 ? &dump : nullptr);
        if (argc == 5)
            dump.close();
        return 0;
    }
    if (batch) {
        std::cerr << "packed_weight_bytes=" << model.plan.packed_weight_bytes() << '\n';
        compare_batches(model, scheduler, argv[2], sweep);
        if (adaptive) {
            model = load_mpfx_decoder(argv[1], 296, WeightLayout::Int8Panel64, {64, false});
            model.plan.preinterleave_w8a8();
            auto baseline = std::make_shared<ProjectionScheduler>(std::make_shared<ThreadPool>(4));
            auto serial = make_quantized_cpu_runner(model, baseline);
            auto runner = make_paged_quantized_cpu_runner(model, scheduler, {16, 160, 0});
            std::ifstream input(argv[2]);
            std::vector<TokenId> corpus;
            for (std::string line; std::getline(input, line);) {
                std::istringstream in(line);
                std::string kind, name;
                if (in >> kind >> name && kind == "text")
                    for (TokenId id; in >> id;)
                        corpus.push_back(id);
            }
            if (corpus.size() < 304)
                throw std::runtime_error("short corpus");
            for (int i = 0; i < 8; ++i) {
                auto id = std::to_string(i);
                std::vector<TokenId> prompt(corpus.begin() + i, corpus.begin() + i + 256);
                for (auto* r : {serial.get(), runner.get()}) {
                    r->create(id);
                    r->append(id, prompt);
                }
            }
            for (int step = 0; step < 40; ++step) {
                std::vector<DecodeInput> items;
                for (int i = 0; i < 8; ++i)
                    items.push_back({std::to_string(i), corpus[256 + i + step]});
                const auto outputs = runner->append_decode_batch(items);
                if (!outputs || outputs->size() != 8)
                    throw std::runtime_error("missing long batch");
                for (int i = 0; i < 8; ++i) {
                    auto ref = serial->append(items[i].id, {items[i].token});
                    const auto& row = outputs->at(i);
                    if (row.size() != ref.size() ||
                        std::memcmp(row.data(), ref.data(), ref.size() * sizeof(float)))
                        throw std::runtime_error("long adaptive mismatch");
                    std::cout << "long," << step << ",8," << i << ',' << 256 + step << ','
                              << row.size() << ",1\n";
                }
            }
        }
        return 0;
    }
    auto runner = prefix  ? make_paged_quantized_cpu_runner(model, scheduler, {7, 64, 16})
                  : paged ? make_paged_quantized_cpu_runner(model, scheduler, {7, 28, 0})
                          : make_quantized_cpu_runner(model, scheduler);
    auto oracle = model.plan.create_context(); // single-thread, no joint projection
    std::ifstream file(argv[2]);
    int texts = 0;
    std::cout << "text,position,phase,vocab,identical,chunk_checked"
              << (prefix ? ",full_checked,partial_checked" : "") << '\n';
    for (std::string line; texts < 3 && std::getline(file, line);) {
        std::istringstream in(line);
        std::string kind, name;
        in >> kind >> name;
        if (kind != "text")
            continue;
        std::vector<TokenId> ids(length);
        for (auto& id : ids)
            if (!(in >> id))
                throw std::invalid_argument("short text");
        ++texts;
        oracle.reset();
        runner->create("single");
        runner->create("chunked");
        int begin = 0;
        for (int i = 0; i < length; ++i) {
            const auto expected = i ? oracle.decode(ids[i]) : oracle.prefill({ids[i]});
            const auto phase = i < 48 ? SchedulePhase::Prefill : SchedulePhase::Decode;
            auto check = [&](const RequestId& id, int start) {
                const auto result =
                    runner->append_scheduled(id, {ids.begin() + start, ids.begin() + i + 1}, phase);
                const auto& row = std::get<std::vector<float>>(result);
                if (row.size() != expected.numel() ||
                    std::memcmp(row.data(), expected.data(), expected.size_bytes()))
                    throw std::runtime_error(name + " " + id + " mismatch at " +
                                             std::to_string(i + 1));
            };
            check("single", i);
            if (prefix) {
                if (i == 41 || i == 46) {
                    runner->cache_prefix("single");
                    const auto branch = i == 41 ? "full" : "partial";
                    runner->create(branch);
                    if (runner->reuse_prefix(branch, ids) != std::size_t(i + 1))
                        throw std::runtime_error("unexpected prefix length");
                }
                if (i >= 42)
                    check("full", i);
                if (i >= 47)
                    check("partial", i);
            }
            // Initial chunk, 33-token continuation across a workspace boundary,
            // one-token prefill tail, then 48 Decode calls.
            const bool chunk = i == 13 || i >= 46;
            if (chunk) {
                check("chunked", begin);
                begin = i + 1;
            }
            std::cout << name << ',' << i + 1 << ',' << (i < 48 ? "prefill" : "decode") << ','
                      << expected.numel() << ",1," << chunk;
            if (prefix)
                std::cout << ',' << (i >= 42) << ',' << (i >= 47);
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
    if (texts != 3 || stats.live_sequences || stats.live_kv_bytes ||
        stats.forward_tokens != 6 * std::size_t(length) + (prefix ? 3 * (54 + 49) : 0))
        throw std::runtime_error("missing inputs or wrong lifecycle counters");
    if (paged && (stats.kv_live_blocks || stats.kv_peak_blocks != 28))
        throw std::runtime_error("unexpected page use");
    if (prefix && (stats.prefix_hits != 6 || stats.prefix_reused_tokens != 3 * (42 + 47) ||
                   runner->cost_stats().cow_pages != 6))
        throw std::runtime_error("unexpected prefix/COW counters");
    return 0;
} catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
}
