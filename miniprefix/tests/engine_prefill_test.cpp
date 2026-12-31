#include "../src/engine/sampling.h"
#include "miniprefix/engine.h"
#include <cassert>
#include <cstddef>
#include <iostream>
#include <limits>
#include <type_traits>

using namespace miniprefix;
namespace {
static_assert(std::is_standard_layout<RunnerStats>::value, "RunnerStats keeps its field layout");
static_assert(sizeof(RunnerStats) == 25 * sizeof(std::size_t), "STATS remains 25 fields");
static_assert(offsetof(RunnerStats, device_weight_bytes) == 4 * sizeof(std::size_t),
              "preserve device field offset");
static_assert(offsetof(RunnerStats, kv_block_tokens) == 11 * sizeof(std::size_t),
              "preserve KV field offset");
void sampling_probabilities() {
    // A grid of fixed draws avoids flaky distribution tests. The large offset
    // also checks that temperature scaling does not overflow the softmax.
    const std::vector<float> logits{1000, 999, 998};
    auto counts = [&](double temperature, double top_p) {
        GenerationOptions options{1, std::nullopt, temperature, top_p};
        std::vector<int> bins(3);
        for (int i = 0; i < 1000; ++i)
            ++bins.at(sampling::select(logits, options, (i + 0.5) / 1000));
        return bins;
    };
    assert(counts(0, 1)[0] == 1000 && counts(1, 0)[0] == 1000);
    assert(counts(1, 1) == std::vector<int>({665, 245, 90}));
    assert(counts(0.5, 1)[0] == 867);
    assert(counts(1, 0.8) == std::vector<int>({731, 269, 0}));
    assert(counts(1, 0.6)[0] == 1000);
}
void stats_mapping() {
    RunnerStats stats;
    stats.device_weight_bytes = 123;
    stats.token_uploaded_bytes = 456;
    stats.block_table_uploaded_bytes = 789;
    stats.block_table_device_bytes = 12;
    KvStats common;
    common.live_sequences = 2;
    common.forward_tokens = 20;
    common.kv_live_blocks = 3;
    common.kv_reserved_bytes = 100;
    common.prefix_hits = 4;
    common.prefix_reused_tokens = 16;
    stats.update_kv_stats(common);
    assert(stats.live_sequences == 2 && stats.forward_tokens == 20 && stats.kv_live_blocks == 3);
    assert(stats.kv_reserved_bytes == 100 && stats.prefix_hits == 4 &&
           stats.prefix_reused_tokens == 16);
    assert(stats.device_weight_bytes == 123 && stats.token_uploaded_bytes == 456);
    assert(stats.block_table_uploaded_bytes == 789 && stats.block_table_device_bytes == 12);
}
struct Call {
    RequestId id;
    std::size_t position;
    std::vector<TokenId> input;
};
class RecordingRunner final : public ModelRunner {
    ModelConfig config_;

public:
    std::map<RequestId, std::size_t> hits, positions, restores, publishes;
    std::vector<Call> calls;
    std::vector<SchedulePhase> phases;
    GenerationResult append_scheduled(const RequestId& id,
                                      const std::vector<TokenId>& tokens,
                                      SchedulePhase phase,
                                      bool) override {
        phases.push_back(phase);
        return append_generation(id, tokens);
    }
    bool invalid_logits = false;
    RequestId failing_request;
    int cleanup_failure = 0, clear_calls = 0, release_calls = 0;
    int runtime_context = 128;
    bool reuse_published_prefix = false;
    RecordingRunner() {
        config_.context = 128;
        config_.vocabulary = 128;
    }
    const ModelConfig& config() const override {
        return config_;
    }
    int context_limit() const override {
        return runtime_context;
    }
    void create(const RequestId& id) override {
        assert(!positions.count(id));
        positions[id] = 0;
    }
    std::size_t reuse_prefix(const RequestId& id, const std::vector<TokenId>& prompt) override {
        if (reuse_published_prefix && !publishes.empty() && prompt.size() > 4)
            hits[id] = 4;
        ++restores[id];
        return positions[id] = hits[id];
    }
    void cache_prefix(const RequestId& id) override {
        ++publishes[id];
    }
    std::vector<float> append(const RequestId& id, const std::vector<TokenId>& tokens) override {
        assert(!tokens.empty());
        calls.push_back({id, positions.at(id), tokens});
        positions[id] += tokens.size();
        if (id == failing_request)
            throw std::runtime_error("forward failed");
        std::vector<float> logits(128, 0);
        logits[(tokens.back() + 1) % 128] = 1;
        if (invalid_logits)
            logits[0] = std::numeric_limits<float>::quiet_NaN();
        return logits;
    }
    void release(const RequestId& id) override {
        ++release_calls;
        assert(positions.erase(id) == 1);
    }
    void clear() override {
        ++clear_calls;
        if (cleanup_failure == 1)
            throw std::runtime_error("stream synchronization failed");
        if (cleanup_failure == 2)
            throw 42;
        positions.clear();
    }
    RunnerStats stats() const override {
        RunnerStats s;
        s.kv_block_tokens = 4;
        s.live_sequences = positions.size();
        return s;
    }
};
Request request(std::string id, int length, int output = 2) {
    Request r;
    r.id = std::move(id);
    for (int i = 0; i < length; ++i)
        r.prompt_token_ids.push_back(i + 1);
    r.generation.max_new_tokens = output;
    return r;
}
class BoundedRunner final : public ModelRunner {
    ModelConfig config_;

public:
    KVManager kv{{2, 2, 2}, 1, 1, 128, 128};
    bool inject_capacity = false, sharing = false, inject_fatal = false;
    BoundedRunner(int pages = 2, bool shared = false)
        : kv({2, pages, pages}, 1, 1, 128, 128), sharing(shared) {
        config_.context = 128;
        config_.vocabulary = 128;
    }
    const ModelConfig& config() const override {
        return config_;
    }
    int context_limit() const override {
        return 128;
    }
    KvAdmission reserve_request(const RequestId& id, std::size_t n) override {
        return kv.reserve_request(id, n);
    }
    KvAdmission
    reserve_request(const RequestId& id, std::size_t n, const std::vector<TokenId>& p) override {
        return sharing ? kv.reserve_request(id, n, p) : kv.reserve_request(id, n);
    }
    void release_reservation(const RequestId& id) noexcept override {
        kv.release_reservation(id);
    }
    void create(const RequestId& id) override {
        kv.create(id);
    }
    std::size_t reuse_prefix(const RequestId& id, const std::vector<TokenId>& p) override {
        return kv.reuse_prefix(id, p);
    }
    void cache_prefix(const RequestId& id) override {
        kv.cache_prefix(id);
    }
    void clear_prefix_cache() override {
        kv.clear_prefix_cache();
    }
    std::vector<float> append(const RequestId& id, const std::vector<TokenId>& t) override {
        if (inject_fatal)
            throw std::runtime_error("injected backend failure");
        if (inject_capacity) {
            inject_capacity = false;
            throw KvCapacityError("injected capacity");
        }
        auto transaction = kv.prepare_append(id, t);
        transaction.copy_shared_tail([](std::size_t, std::size_t, std::size_t) {});
        transaction.commit();
        std::vector<float> result(128, 0);
        result[1] = 1;
        return result;
    }
    void release(const RequestId& id) override {
        kv.release(id);
    }
    void clear() override {
        kv.clear();
    }
    RunnerStats stats() const override {
        RunnerStats result;
        result.update_kv_stats(kv.stats());
        return result;
    }
};
void shared_admission_lifecycle() {
    auto runner = std::make_unique<BoundedRunner>(3, true);
    auto* raw = runner.get();
    raw->create("seed");
    raw->append("seed", {1, 2});
    raw->cache_prefix("seed");
    raw->release("seed");
    EngineConfig config;
    config.context = 32;
    config.max_batch_size = 2;
    config.token_budget = 1;
    config.prefill_chunk = 1;
    Engine engine(std::move(runner), config);
    engine.submit(request("a", 3, 2));
    engine.submit(request("b", 3, 2));
    engine.step();
    assert(raw->kv.capacity_ledger().committed_blocks == 3);
    assert(!raw->kv.contains("b")); // Admitted with a pinned prefix, not yet resident.
    engine.cancel("b");
    assert(raw->kv.capacity_ledger().committed_blocks == 2);
    raw->clear_prefix_cache();
    engine.submit(request("c", 3, 2));
    for (int i = 0; i < 30 && !engine.idle(); ++i)
        engine.step();
    assert(engine.idle());
    auto events = engine.poll_events();
    std::size_t cancelled = 0, finished = 0;
    for (const auto& event : events) {
        assert(event.finish_reason != FinishReason::Error);
        cancelled += event.finish_reason == FinishReason::Cancelled;
        finished += event.finish_reason == FinishReason::Length;
    }
    assert(cancelled == 1 && finished == 2);
    raw->clear_prefix_cache();
    assert(raw->kv.capacity_ledger().committed_blocks == 0 && raw->stats().kv_live_blocks == 0);
    raw->create("seed");
    raw->append("seed", {1, 2});
    raw->cache_prefix("seed");
    raw->release("seed");
    engine.submit(request("fail", 3, 2));
    engine.submit(request("after", 3, 2));
    raw->inject_capacity = true;
    for (int i = 0; i < 30 && !engine.idle(); ++i)
        engine.step();
    assert(engine.idle() && !engine.failed());
    events = engine.poll_events();
    std::size_t errors = 0;
    finished = 0;
    for (const auto& event : events) {
        errors += event.finish_reason == FinishReason::Error;
        finished += event.finish_reason == FinishReason::Length;
    }
    assert(errors == 1 && finished == 1);
    engine.shutdown();
    assert(raw->kv.capacity_ledger().committed_blocks == 0 && raw->stats().kv_live_blocks == 0);
    // EOS releases future quota; shutdown also releases an unexecuted prefix lease.
    raw->create("seed");
    raw->append("seed", {1, 2});
    raw->cache_prefix("seed");
    raw->release("seed");
    auto eos = request("eos", 3, 2);
    eos.generation.eos_token_id = 1;
    engine.submit(eos);
    engine.submit(request("shutdown-pending", 3, 2));
    engine.step();
    events = engine.poll_events();
    assert(events.size() == 1 && events[0].finish_reason == FinishReason::Eos);
    assert(!raw->kv.contains("shutdown-pending"));
    engine.shutdown();
    engine.poll_events();
    assert(raw->kv.capacity_ledger().committed_blocks == 0 && raw->stats().kv_live_blocks == 0);
    raw->create("seed");
    raw->append("seed", {1, 2});
    raw->cache_prefix("seed");
    raw->release("seed");
    engine.submit(request("fatal", 3, 2));
    engine.submit(request("fatal-pending", 3, 2));
    raw->inject_fatal = true;
    engine.step();
    assert(engine.failed());
    events = engine.poll_events();
    assert(events.size() == 2);
    for (const auto& event : events)
        assert(event.finish_reason == FinishReason::Error);
    assert(raw->kv.capacity_ledger().committed_blocks == 0 && raw->stats().kv_live_blocks == 0);
}

void capacity_admission() {
    {
        auto runner = std::make_unique<BoundedRunner>();
        auto* trace = runner.get();
        Engine engine(std::move(runner), {2, 1, 1, 128});
        engine.submit(request("first", 1, 1));
        engine.submit(request("reserved-only", 1, 1));
        engine.step();
        assert(!trace->kv.contains("reserved-only"));
        engine.cancel("reserved-only");
        engine.poll_events();
        engine.submit(request("full-pool", 4, 1));
        for (int i = 0; !engine.idle() && i < 8; ++i)
            engine.step();
        auto events = engine.poll_events();
        assert(engine.idle() && !engine.failed());
        assert(events.size() == 1 && events[0].finish_reason == FinishReason::Length);
    }
    auto runner = std::make_unique<BoundedRunner>();
    auto* trace = runner.get();
    Engine engine(std::move(runner), {2, 2, 1, 128});
    engine.submit(request("large", 5, 1));
    engine.submit(request("a", 2, 3));
    engine.submit(request("b", 2, 3));
    std::map<std::string, int> tokens, finished;
    for (int step = 0; !engine.idle() && step < 20; ++step) {
        engine.step();
        for (const auto& e : engine.poll_events()) {
            if (e.request_id == "large")
                assert(e.finish_reason == FinishReason::Error && !e.token_id);
            else {
                assert(e.finish_reason != FinishReason::Error);
                if (e.token_id)
                    ++tokens[e.request_id];
            }
            if (e.finish_reason)
                ++finished[e.request_id];
        }
        assert(!engine.failed() && trace->kv.stats().live_sequences <= 1);
    }
    assert(engine.idle() && tokens["a"] == 3 && tokens["b"] == 3 && finished["large"] == 1 &&
           finished["a"] == 1 && finished["b"] == 1);
    // A reservation exists even before this candidate gets compute budget.
    engine.submit(request("cancel", 2, 3));
    engine.step();
    engine.cancel("cancel");
    engine.poll_events();
    engine.submit(request("retry", 4, 1));
    while (!engine.idle())
        engine.step();
    auto events = engine.poll_events();
    assert(events.size() == 1 && events[0].finish_reason == FinishReason::Length);
    // A direct diagnostic owner cannot make an empty Engine wait forever.
    trace->kv.create("external");
    {
        auto a = trace->kv.prepare_append("external", {1, 2, 3, 4});
        a.commit();
    }
    engine.submit(request("blocked", 1, 1));
    engine.step();
    events = engine.poll_events();
    assert(events.size() == 1 && events[0].finish_reason == FinishReason::Error && engine.idle() &&
           !engine.failed());
    trace->kv.release("external");
    trace->inject_capacity = true;
    engine.submit(request("capacity-error", 1, 1));
    engine.step();
    events = engine.poll_events();
    assert(events.size() == 1 && events[0].finish_reason == FinishReason::Error &&
           !engine.failed());
    engine.submit(request("healthy", 1, 1));
    engine.step();
    events = engine.poll_events();
    assert(events.size() == 1 && events[0].finish_reason == FinishReason::Length && engine.idle());
}
void runner_context_validation() {
    // A larger model context must not hide a smaller runtime limit.
    for (int limit : {-1, 0, 4}) {
        auto runner = std::make_unique<RecordingRunner>();
        runner->runtime_context = limit;
        bool rejected = false;
        try {
            Engine engine(std::move(runner), {1, 8, 8, 5});
        } catch (const std::invalid_argument&) {
            rejected = true;
        }
        assert(rejected);
    }
    // Keep validating the model maximum even if a runner overstates its limit.
    auto oversized = std::make_unique<RecordingRunner>();
    oversized->runtime_context = 256;
    bool rejected = false;
    try {
        Engine engine(std::move(oversized), {1, 8, 8, 129});
    } catch (const std::invalid_argument&) {
        rejected = true;
    }
    assert(rejected);
    for (int context : {3, 4}) {
        auto runner = std::make_unique<RecordingRunner>();
        auto* trace = runner.get();
        runner->runtime_context = 4;
        Engine engine(std::move(runner), {1, 8, 8, context});
        // Admission still uses prompt + max_new_tokens; rejection is nonfatal.
        rejected = false;
        try {
            engine.submit(request("too-long", context, 1));
        } catch (const std::invalid_argument&) {
            rejected = true;
        }
        assert(rejected && trace->calls.empty() && trace->positions.empty());
        assert(engine.idle() && engine.poll_events().empty());
        engine.submit(request("boundary", context - 1, 1));
        assert(engine.step() && engine.idle());
        auto events = engine.poll_events();
        assert(events.size() == 1 && events[0].token_id &&
               events[0].finish_reason == FinishReason::Length);
    }
    // Exercise the actual CPU runner's KV-backed limit, not just the test double.
    auto weights = std::make_shared<ModelWeights>();
    auto& c = weights->config;
    c.layers = 1;
    c.hidden = 2;
    c.heads = 1;
    c.kv_heads = 1;
    c.intermediate = 2;
    c.vocabulary = 8;
    c.context = 128;
    c.eos = 0;
    c.rms_epsilon = 1e-5F;
    c.rope_theta = 10000;
    c.validate();
    auto cpu = make_cpu_runner(weights, 5, {4, 2, 0});
    assert(cpu->config().context == 128 && cpu->context_limit() == 5);
    rejected = false;
    try {
        Engine engine(std::move(cpu), {1, 8, 8, 6});
    } catch (const std::invalid_argument&) {
        rejected = true;
    }
    assert(rejected);
    Engine boundary(make_cpu_runner(weights, 5, {4, 2, 0}), {1, 8, 8, 5});
    assert(boundary.idle());
}
void interleaved_suffix() {
    auto runner = std::make_unique<RecordingRunner>();
    auto* trace = runner.get();
    trace->hits["suffix"] = 8;
    Engine engine(std::move(runner), {2, 5, 3, 128});
    engine.submit(request("decoder", 1, 6));
    engine.step();
    engine.poll_events();
    auto suffix = request("suffix", 19);
    engine.submit(suffix);
    std::vector<TokenId> received;
    for (int step = 0; step < 4; ++step) {
        engine.step();
        auto stats = engine.last_step_stats();
        assert(stats.prefix_reused_tokens == (step == 0 ? 8 : 0));
        assert(stats.prefill_tokens == (step == 3 ? 2 : 3) && stats.decode_tokens == 1);
        assert(stats.prefill_tokens + stats.decode_tokens <= 5);
        for (const auto& e : engine.poll_events())
            if (e.request_id == "suffix") {
                assert(step == 3 && e.token_id && *e.token_id == 20);
                received.push_back(*e.token_id);
            }
    }
    assert(trace->restores["suffix"] == 1 && trace->publishes["suffix"] == 1);
    std::size_t cursor = 8;
    for (const auto& call : trace->calls)
        if (call.id == "suffix") {
            assert(call.position == cursor && call.input.size() <= 3);
            assert(std::vector<TokenId>(suffix.prompt_token_ids.begin() + cursor,
                                        suffix.prompt_token_ids.begin() + cursor +
                                            call.input.size()) == call.input);
            cursor += call.input.size();
        }
    assert(cursor == 19);
    while (!engine.idle()) {
        engine.step();
        for (const auto& e : engine.poll_events())
            if (e.request_id == "suffix") {
                assert(e.token_id && *e.token_id == 21 && e.finish_reason == FinishReason::Length);
                received.push_back(*e.token_id);
            }
    }
    assert((received == std::vector<TokenId>{20, 21}));
    engine.step();
    assert(engine.last_step_stats().prefill_tokens == 0 &&
           engine.last_step_stats().decode_tokens == 0);
}
void small_budget_and_cancel() {
    auto runner = std::make_unique<RecordingRunner>();
    auto* trace = runner.get();
    trace->hits["suffix"] = 4;
    Engine engine(std::move(runner), {1, 2, 5, 128});
    engine.submit(request("suffix", 13));
    engine.step();
    assert(engine.poll_events().empty());
    assert(trace->calls.back().position == 4 && trace->calls.back().input.size() == 2);
    assert(engine.last_step_stats().prefix_reused_tokens == 4 &&
           engine.last_step_stats().prefill_tokens == 2);
    engine.step();
    assert(engine.poll_events().empty() && engine.last_step_stats().prefill_tokens == 2);
    engine.cancel("suffix");
    auto events = engine.poll_events();
    assert(events.size() == 1 && !events[0].token_id &&
           events[0].finish_reason == FinishReason::Cancelled);
    assert(trace->publishes.empty() && trace->positions.empty() && trace->restores["suffix"] == 1);
}
void invalid_hit_and_logits() {
    {
        auto runner = std::make_unique<RecordingRunner>();
        auto* trace = runner.get();
        trace->hits["partial"] = 3;
        Engine engine(std::move(runner), {1, 4, 4, 128});
        engine.submit(request("partial", 8, 1));
        engine.step();
        assert(engine.poll_events().empty() && engine.last_step_stats().prefix_reused_tokens == 3);
        assert(trace->calls[0].position == 3 &&
               trace->calls[0].input == std::vector<TokenId>({4, 5, 6, 7}));
        engine.step();
        auto events = engine.poll_events();
        assert(events.size() == 1 && events[0].finish_reason == FinishReason::Length);
        assert(trace->calls[1].position == 7 && trace->calls[1].input == std::vector<TokenId>({8}));
    }

    for (std::size_t hit : {std::size_t(8), std::size_t(100)}) {
        auto runner = std::make_unique<RecordingRunner>();
        auto* trace = runner.get();
        trace->hits["bad"] = hit;
        Engine engine(std::move(runner), {1, 4, 4, 128});
        engine.submit(request("bad", 8));
        engine.step();
        auto events = engine.poll_events();
        assert(events.size() == 1 && events[0].finish_reason == FinishReason::Error);
        assert(trace->calls.empty() && trace->positions.empty());
    }
    auto runner = std::make_unique<RecordingRunner>();
    auto* trace = runner.get();
    trace->invalid_logits = true;
    Engine engine(std::move(runner), {1, 4, 4, 128});
    engine.submit(request("nan", 3));
    engine.step();
    auto events = engine.poll_events();
    assert(events.size() == 1 && events[0].finish_reason == FinishReason::Error);
    assert(trace->publishes.empty() && trace->positions.empty());
}
void cleanup_failure_still_finishes_requests() {
    for (int failure : {0, 1, 2}) {
        auto runner = std::make_unique<RecordingRunner>();
        auto* trace = runner.get();
        trace->failing_request = "broken";
        trace->cleanup_failure = failure;
        Engine engine(std::move(runner), {3, 8, 4, 128});
        engine.submit(request("finished", 1, 1));
        engine.submit(request("broken", 1));
        engine.submit(request("active", 1));
        engine.submit(request("waiting", 1));
        assert(engine.step());
        auto events = engine.poll_events();
        assert(events.size() == 4 && engine.idle() && trace->clear_calls == 1);
        assert(events[0].request_id == "finished" && events[0].token_id);
        assert(events[0].finish_reason == FinishReason::Length);
        std::string expected = "forward failed";
        if (failure == 1)
            expected += "; cleanup failed: stream synchronization failed";
        if (failure == 2)
            expected += "; cleanup failed: unknown exception";
        const std::vector<RequestId> failed_ids = {"broken", "active", "waiting"};
        for (std::size_t i = 0; i < failed_ids.size(); ++i) {
            const auto& event = events[i + 1];
            assert(event.request_id == failed_ids[i] && !event.token_id);
            assert(event.finish_reason == FinishReason::Error && event.error_message == expected);
        }
        // Cleanup failure must not cause per-sequence release or a forward retry.
        assert(trace->release_calls == 1 && trace->calls.size() == 2);
        assert(trace->positions.size() == (failure ? 1 : 0));
        bool rejected = false;
        try {
            engine.step();
        } catch (const std::runtime_error&) {
            rejected = true;
        }
        assert(rejected);
        rejected = false;
        try {
            engine.submit(request("new", 1));
        } catch (const std::runtime_error&) {
            rejected = true;
        }
        assert(rejected && engine.poll_events().empty());
        assert(trace->calls.size() == 2 && trace->clear_calls == 1);
        // Retrying shutdown cleanup cannot create duplicate terminal events.
        trace->cleanup_failure = 0;
        engine.shutdown();
        engine.shutdown();
        assert(engine.poll_events().empty() && trace->positions.empty());
    }
}
void lazy_prefix_and_boundary_refill() {
    auto runner = std::make_unique<RecordingRunner>();
    auto* trace = runner.get();
    trace->reuse_published_prefix = true;
    Engine engine(std::move(runner), {2, 8, 8, 128});
    engine.submit(request("seed", 5, 1));
    engine.submit(request("follower", 9, 2));
    engine.submit(request("waiting", 1, 1));
    assert(engine.step());
    auto events = engine.poll_events();
    assert(events.size() == 1 && events[0].request_id == "seed" &&
           events[0].finish_reason == FinishReason::Length);
    assert(trace->calls.size() == 2 && trace->calls[0].input.size() == 5);
    assert(trace->calls[1].id == "follower" && trace->calls[1].position == 4 &&
           trace->calls[1].input.size() == 3);
    assert(trace->restores.count("waiting") == 0);
    assert(engine.last_step_stats().prefix_reused_tokens == 4 &&
           engine.last_step_stats().prefill_tokens == 8);
    assert(engine.step());
    events = engine.poll_events();
    assert(events.size() == 2 && events[0].request_id == "follower" &&
           events[1].request_id == "waiting");
    assert(!events[0].finish_reason && events[1].finish_reason == FinishReason::Length);
    assert(trace->calls[2].position == 7 && trace->calls[2].input.size() == 2);
    assert(trace->calls[3].id == "waiting" && engine.last_step_stats().prefill_tokens == 3);
    assert(engine.last_step_stats().prefix_reused_tokens == 0);
    assert(engine.step());
    events = engine.poll_events();
    assert(events.size() == 1 && events[0].request_id == "follower" && *events[0].token_id == 11);
    assert(events[0].finish_reason == FinishReason::Length &&
           engine.last_step_stats().decode_tokens == 1);
    assert(engine.idle() && !engine.step() && engine.last_step_stats().decode_tokens == 0);
}
void stable_decode_priority_and_cancel() {
    auto runner = std::make_unique<RecordingRunner>();
    auto* trace = runner.get();
    Engine engine(std::move(runner), {3, 2, 1, 128});
    engine.submit(request("a", 1, 3));
    engine.submit(request("b", 1, 3));
    engine.submit(request("prefill", 4, 1));
    engine.submit(request("cancel-waiting", 1, 1));
    engine.submit(request("next", 1, 1));
    engine.step();
    auto events = engine.poll_events();
    assert(events.size() == 2);
    assert(trace->restores.count("prefill") == 0);
    engine.step();
    events = engine.poll_events();
    assert(events.size() == 2);
    assert(trace->calls[2].id == "a" && trace->calls[3].id == "b");
    assert(engine.last_step_stats().decode_tokens == 2 && trace->restores.count("prefill") == 0);
    engine.cancel("a");
    engine.cancel("cancel-waiting");
    events = engine.poll_events();
    assert(events.size() == 2 && events[0].finish_reason == FinishReason::Cancelled &&
           events[1].finish_reason == FinishReason::Cancelled);
    engine.step();
    events = engine.poll_events();
    assert(events.size() == 1 && events[0].request_id == "b" &&
           events[0].finish_reason == FinishReason::Length);
    assert(trace->calls[4].id == "b" && trace->calls[5].id == "prefill");
    assert(trace->restores.count("next") == 0); // admitted, but budget exhausted
    engine.cancel("prefill");
    engine.poll_events();
    engine.step();
    events = engine.poll_events();
    assert(events.size() == 1 && events[0].request_id == "next" &&
           events[0].finish_reason == FinishReason::Length);
    assert(engine.idle() && trace->positions.empty());
}
} // namespace
void explicit_phases() {
    auto runner = std::make_unique<RecordingRunner>();
    auto* trace = runner.get();
    Engine engine(std::move(runner), {2, 4, 2, 128});
    engine.submit(request("a", 3, 2));
    engine.submit(request("b", 3, 2));
    while (!engine.idle())
        engine.step();
    // Both one-token prompt tails precede a declined two-row decode batch.
    using P = SchedulePhase;
    assert(
        !engine.failed() &&
        trace->phases ==
            std::vector<P>({P::Prefill, P::Prefill, P::Prefill, P::Prefill, P::Decode, P::Decode}));
    assert(trace->calls.at(2).input.size() == 1 && trace->calls.at(3).input.size() == 1);
}
void dynamic_suffix_budget() {
    auto runner = std::make_unique<RecordingRunner>();
    auto* trace = runner.get();
    EngineConfig config{3, 20, 16, 128};
    config.decode_target_us = 1;
    Engine engine(std::move(runner), config);
    engine.submit(request("stream", 1, 3));
    assert(engine.step());
    trace->hits["hit"] = 11;
    engine.submit(request("hit", 12, 1));
    engine.submit(request("long", 32, 2));
    assert(engine.step());
    auto stats = engine.last_step_stats();
    assert(stats.prefix_reused_tokens == 11 && stats.prefill_tokens == 2 &&
           stats.decode_tokens == 1);
    assert(trace->calls[1].id == "stream" && trace->calls[2].position == 11 &&
           trace->calls[3].input.size() == 1);
    assert(engine.step() && engine.last_step_stats().prefill_tokens == 1);
    assert(engine.step() && engine.last_step_stats().prefill_tokens == 16);
    for (int i = 0; !engine.idle() && i < 8; ++i)
        assert(engine.step());
    assert(engine.idle() && !engine.failed() && trace->positions.empty());
    assert(engine.poll_events().size() == 6);
}
void joint_timeout_and_rollback() {
    auto runner = std::make_unique<BoundedRunner>(3, true);
    auto* raw = runner.get();
    raw->create("seed");
    raw->append("seed", {1, 2});
    raw->cache_prefix("seed");
    raw->release("seed");
    EngineConfig config{2, 1, 1, 32};
    config.decode_target_us = 1000;
    config.joint_latency = true;
    Engine::Clock::time_point now{};
    Engine e(std::move(runner), config, [&] { return now; });
    auto expiring = request("expire", 3, 2);
    expiring.timeout_ms = 4;
    e.submit(request("a", 3, 2));
    e.submit(expiring);
    assert(e.step() && !raw->kv.contains("expire"));
    now += std::chrono::milliseconds(4);
    assert(e.step() && e.idle());
    int timeouts = 0;
    for (const auto& ev : e.poll_events())
        timeouts += ev.finish_reason == FinishReason::Timeout;
    assert(timeouts == 1);
    e.submit(request("b", 3, 2));
    e.submit(request("c", 3, 2));
    raw->inject_capacity = true;
    for (int i = 0; i < 10 && !e.idle(); ++i)
        e.step();
    int errors = 0, completed = 0;
    for (const auto& ev : e.poll_events()) {
        errors += ev.finish_reason == FinishReason::Error;
        completed += ev.finish_reason == FinishReason::Length;
    }
    raw->clear_prefix_cache();
    assert(e.idle() && !e.failed() && errors == 1 && completed == 1);
    assert(!raw->kv.capacity_ledger().committed_blocks && !raw->stats().kv_live_blocks);
}
void waiting_age_and_service() {
    auto runner = std::make_unique<RecordingRunner>();
    auto* trace = runner.get();
    EngineConfig config{2, 1, 1, 128};
    config.decode_target_us = 1000;
    config.joint_latency = true;
    Engine::Clock::time_point now{};
    Engine e(std::move(runner), config, [&] { return now; });
    e.submit(request("stream", 1, 12));
    e.submit(request("blocker", 1, 1));
    e.submit(request("old", 6, 1));
    trace->hits["old"] = 5;
    for (int i = 0; i < 3; ++i)
        assert(e.step());
    now += std::chrono::milliseconds(5);
    e.cancel("blocker");
    assert(e.step()); // The newly admitted prompt already aged in the queue.
    assert(trace->calls.back().id == "old" && trace->calls.back().position == 5);
    assert(e.last_step_stats().prefix_reused_tokens == 5 && e.last_step_stats().decode_tokens == 0);
    for (int i = 0; i < 20 && !e.idle(); ++i)
        assert(e.step());
    assert(e.idle() && trace->positions.empty() && !e.failed());
    assert(e.poll_events().size() == 14);
}
int main() {
    sampling_probabilities();
    joint_timeout_and_rollback();
    waiting_age_and_service();
    dynamic_suffix_budget();
    explicit_phases();
    shared_admission_lifecycle();
    capacity_admission();
    stats_mapping();
    runner_context_validation();
    interleaved_suffix();
    small_budget_and_cancel();
    invalid_hit_and_logits();
    cleanup_failure_still_finishes_requests();
    lazy_prefix_and_boundary_refill();
    stable_decode_priority_and_cancel();
    std::cout << "incremental suffix prefill positions, budgets, interleaving, events and cleanup "
                 "passed\n";
}
