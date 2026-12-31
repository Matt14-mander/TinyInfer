#include "protocol/command.h"
#include "protocol/response.h"
#include "protocol/session.h"
#include <cassert>
#include <iostream>
#include <sstream>
using namespace miniprefix;
namespace {
void parsing() {
    auto timed = protocol::parse("SUBMIT_TIMEOUT 1 2 -1 10 1 3");
    assert(timed.request.timeout_ms == 10);
    auto sampled = protocol::parse("SUBMIT_SAMPLE 1 2 -1 10 0.75 0.9 1 3");
    assert(sampled.request.timeout_ms == 10 && sampled.request.generation.temperature == 0.75 &&
           sampled.request.generation.top_p == 0.9 && sampled.request.prompt_token_ids[0] == 3);
    bool rejected = false;
    try {
        protocol::parse("SUBMIT_TIMEOUT 1 2 -1 -1 1 3");
    } catch (const std::invalid_argument&) {
        rejected = true;
    }
    assert(rejected);
    const std::vector<std::pair<std::string, std::string>> errors = {
        {"COST_TIMING 2", "invalid timing flag"},
        {"COST_TIMING", "missing integer"},
        {"", "unknown command"},
        {"step", "unknown command"},
        {"UNKNOWN 1", "unknown command"},
        {"CANCEL", "missing integer"},
        {"CANCEL 2147483648", "missing integer"},
        {"SUBMIT 0 0 -2 0", "invalid request"},
        {"SUBMIT 0 0 -2", "missing integer"},
        {"SUBMIT 1 1 -2 0", "invalid token count"},
        {"SUBMIT 1 1 -2 1", "missing integer"},
        {"SUBMIT 1 1 -2 1 0", "invalid EOS"},
        {"SUBMIT_SAMPLE 1 1 -1 0 0.5", "missing temperature or top_p"},
        {"FORWARD 0 0", "invalid token count"},
        {"REUSE 0 1", "missing integer"},
        {"REUSE 0 1 0", "invalid diagnostic sequence"},
        {"FORWARD 1 131073", "invalid token count"},
        {"FORWARD 1 -1", "invalid token count"}};
    for (const auto& item : errors) {
        bool caught = false;
        try {
            protocol::parse(item.first);
        } catch (const std::invalid_argument& e) {
            caught = true;
            assert(e.what() == item.second);
        }
        assert(caught);
    }
    assert(protocol::parse("COST_STATS").kind == protocol::Kind::CostStats);
    assert(protocol::parse("DECODE_STATS").kind == protocol::Kind::DecodeStats);
    assert(protocol::parse("PREFILL_STATS").kind == protocol::Kind::PrefillStats);
    assert(protocol::parse("COST_TIMING 1").id == 1);
    auto c = protocol::parse(" \tSUBMIT +1 2 -1 2 0 3 trailing ignored\r");
    assert(c.kind == protocol::Kind::Submit && c.request.id == "1" &&
           c.request.generation.max_new_tokens == 2);
    assert(!c.request.generation.eos_token_id &&
           (c.request.prompt_token_ids == std::vector<TokenId>{0, 3}));
    assert(protocol::parse("CACHE -2").id == -2 && protocol::parse("RELEASE 0").id == 0);
    assert(protocol::parse("STEP junk").kind == protocol::Kind::Step);
    assert(protocol::parse("CANCEL 1x").id ==
           1); // formatted integer extraction, not strict token parsing
}
void encoding() {
    std::ostringstream lifecycle;
    protocol::lifecycle_stats(lifecycle, {1, 2, 3, 4, 5, 6});
    assert(lifecycle.str() == "OK 1 2 3 4 5 6\n");
    assert(protocol::parse("LIFECYCLE_STATS").kind == protocol::Kind::LifecycleStats);
    std::ostringstream timeout;
    protocol::events(timeout, {{"1", std::nullopt, FinishReason::Timeout, {}}});
    assert(timeout.str() == "OK 1 1 -1 4\n");
    std::ostringstream batch;
    protocol::decode_stats(batch, {2, 7, 1});
    assert(batch.str() == "OK 2 7 1\n");
    std::ostringstream packed;
    protocol::prefill_stats(packed, {1, 2, 3, 4, 5});
    assert(packed.str() == "OK 1 2 3 4 5\n");
    std::ostringstream out;
    protocol::ready(out, 8, 2, 16, "cuda");
    protocol::ok(out);
    protocol::count(out, 4);
    protocol::logits(out, {0.125F, 1.23456789F, -0.0F});
    protocol::events(
        out, {{"1", 3, std::nullopt, {}}, {"2", std::nullopt, FinishReason::Error, "not on wire"}});
    protocol::events(out, {});
    protocol::step_stats(out, {4, 3, 2});
    protocol::stats(out, RunnerStats{1,  2,  3,  4,  5,  6,  7,  8,  9,  10, 11, 12, 13,
                                     14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25});
    protocol::cost_stats(out, CostStats{1, 2, 3, 4, 5, 6, 7, 8});
    protocol::error(out, "bad input");
    assert(out.str() == "READY MINIPREFIX 3 8 2 16 cuda\nOK\nOK 4\nOK 0.125 1.23456788 -0\n"
                        "OK 2 1 3 -1 2 -1 3\nOK 0\nOK 4 3 2\n"
                        "OK 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20 21 22 23 24 25\nOK "
                        "1 2 3 4 5 6 7 8\nERROR bad input\n");
}
class Runner final : public ModelRunner {
    ModelConfig config_;

public:
    std::map<RequestId, int> positions, creates;
    int clears = 0, flushes = 0;
    bool fail_forward = false, fail_cleanup = false;
    explicit Runner(bool two_eos = false) {
        config_.context = 16;
        config_.vocabulary = 8;
        if (two_eos) {
            config_.eos = 1;
            config_.secondary_eos = 2;
        }
    }
    const ModelConfig& config() const override {
        return config_;
    }
    int context_limit() const override {
        return config_.context;
    }
    void create(const RequestId& id) override {
        if (positions.count(id))
            throw std::runtime_error("duplicate sequence");
        positions[id] = 0;
        ++creates[id];
    }
    std::vector<float> append(const RequestId& id, const std::vector<TokenId>& tokens) override {
        if (fail_forward)
            throw std::runtime_error("forward failed");
        if (!positions.count(id))
            throw std::runtime_error("unknown sequence");
        for (auto token : tokens)
            if (token < 0 || token >= 8)
                throw std::runtime_error("invalid token");
        positions[id] += int(tokens.size());
        std::vector<float> result(8, 0);
        result[2] = 1;
        return result;
    }
    std::size_t reuse_prefix(const RequestId& id, const std::vector<TokenId>&) override {
        if (positions.at(id))
            throw std::runtime_error("nonempty sequence");
        return 0;
    }
    void cache_prefix(const RequestId& id) override {
        if (!positions.count(id))
            throw std::runtime_error("unknown sequence");
    }
    void clear_prefix_cache() override {
        ++flushes;
    }
    void release(const RequestId& id) override {
        if (!positions.erase(id))
            throw std::runtime_error("unknown sequence");
    }
    void clear() override {
        ++clears;
        if (fail_cleanup)
            throw std::runtime_error("cleanup failed");
        positions.clear();
    }
    RunnerStats stats() const override {
        RunnerStats s;
        s.live_sequences = positions.size();
        s.kv_block_tokens = 4;
        return s;
    }
};
struct Buffer : std::stringbuf {
    int flushes = 0;
    int sync() override {
        ++flushes;
        return 0;
    }
};
void transcript() {
    auto runner = std::make_unique<Runner>();
    auto* trace = runner.get();
    Engine engine(std::move(runner), {1, 2, 2, 16});
    std::istringstream in(
        "FORWARD 1 1 1\nSUBMIT 1 1 -1 1 1\nCACHE 1\nREUSE 2 2 1 1\nSTEP\nSTEP_STATS\n"
        "FORWARD 1 1 8\nFORWARD 1 1 1\nRELEASE 1\nRELEASE 1\nCACHE -2\nCANCEL "
        "0\nCLEAR_PREFIX\nQUIT\nUNKNOWN\n");
    Buffer buffer;
    std::ostream out(&buffer);
    assert(protocol::serve(engine, in, out) == 0);
    assert(buffer.str() == "OK 0 0 1 0 0 0 0 0\nOK\nOK\nOK 0\nOK 1 1 2 1\nOK 0 1 0\n"
                           "ERROR invalid token\nOK 0 0 1 0 0 0 0 0\nOK\nERROR unknown "
                           "sequence\nERROR unknown sequence\n"
                           "ERROR request is unknown or already terminal\nOK\nOK\n");
    assert(buffer.flushes == 14 && trace->creates["reference/1"] == 1 && trace->creates["1"] == 1);
    assert(trace->creates["reference/2"] == 1 && trace->flushes == 1 && trace->clears == 1);
    std::string remaining;
    std::getline(in, remaining);
    assert(remaining == "UNKNOWN");
    std::istringstream query(
        "DECODE_STATS\nGRAPH_STATS\nEXEC_TIMING 1\nEXEC_STATS\nEXEC_TIMING 0\nEXEC_TIMING 2\n");
    std::ostringstream reply;
    protocol::serve(engine, query, reply);
    assert(reply.str() == "OK 0 0 0\nOK 0 0\nOK\nOK 0 0 0 0 0\nOK\nERROR invalid timing flag\n");
}
void sampling_wire() {
    Engine engine(std::make_unique<Runner>(), {2, 4, 4, 16});
    std::istringstream in("SUBMIT_SAMPLE 1 2 -1 0 2.1 1 1 3\n"
                          "SUBMIT_SAMPLE 1 2 -1 0 1 -0.1 1 3\n"
                          "SUBMIT_SAMPLE 1 2 2 0 1 0.1 1 3\nSTEP\n");
    std::ostringstream out;
    protocol::serve(engine, in, out);
    assert(out.str() == "ERROR invalid temperature or top_p\nERROR invalid temperature or top_p\n"
                        "OK\nOK 1 1 2 0\n");
    assert(engine.idle() && !engine.failed());
}
void alternative_eos() {
    Engine engine(std::make_unique<Runner>(true), {1, 4, 4, 16});
    std::istringstream in("SUBMIT 1 2 1 1 3\nSTEP\nSUBMIT 2 1 -1 1 3\nSTEP\n"
                          "SUBMIT 3 1 4 1 3\nSTEP\n");
    std::ostringstream out;
    protocol::serve(engine, in, out);
    assert(out.str() == "OK\nOK 1 1 2 0\nOK\nOK 1 2 2 1\nOK\nOK 1 3 2 1\n");
}
void scheduling_stats_wire() {
    EngineConfig cfg{8, 8, 8, 16};
    cfg.auto_latency = true;
    cfg.decode_target_us = 65000;
    Engine engine(std::make_unique<Runner>(), cfg);
    std::istringstream in("SUBMIT 1 2 -1 1 1\nSTEP\nSUBMIT 2 1 -1 1 1\nSTEP\nSCHEDULING_STATS\n");
    std::ostringstream out;
    protocol::serve(engine, in, out);
    auto stats = engine.scheduling_stats();
    assert(stats.fixed == 1 && stats.dynamic == 0 && stats.joint == 1 && stats.used == 3);
    assert(stats.last_policy == SchedulePolicy::Joint &&
           stats.last_reason == ScheduleReason::Light);
    assert(stats.mixed_ns == stats.last_execution_ns && stats.last_budget == 8);
    std::istringstream result(out.str());
    std::string line;
    for (int i = 0; i < 5; ++i)
        assert(std::getline(result, line));
    std::istringstream fields(line);
    std::string tag;
    fields >> tag;
    assert(tag == "OK");
    std::uint64_t data[18];
    for (auto& n : data)
        assert(fields >> n);
    assert(!(fields >> tag) && data[0] == 1 && data[2] == 1 && data[11] == 3 && data[13] == 2 &&
           data[14] == 2 && data[15] == 8 && data[17] == stats.mixed_ns);
}
void recovery_and_eof() {
    auto runner = std::make_unique<Runner>();
    auto* trace = runner.get();
    Engine engine(std::move(runner), {1, 1, 1, 16});
    std::istringstream in("\nSUBMIT 1 2 -1 2 1\nSUBMIT 1 2 -1 2 1 1\nSUBMIT 2 1 -1 1 "
                          "1\nSTEP\nCANCEL 2\nCANCEL 1\nSTEP\n"
                          "FORWARD 7 1 8\nFORWARD 7 1 1\nREUSE 7 1 1\nRELEASE 7\nFORWARD 7 1 1");
    std::ostringstream out;
    protocol::serve(engine, in, out);
    assert(out.str() == "ERROR unknown command\nERROR missing integer\nOK\nOK\nOK 0\nOK 1 2 -1 "
                        "2\nOK 1 1 -1 2\nOK 0\n"
                        "ERROR invalid token\nOK 0 0 1 0 0 0 0 0\nERROR nonempty sequence\nOK\nOK "
                        "0 0 1 0 0 0 0 0\n");
    assert(trace->creates["reference/7"] == 2 && trace->positions.count("reference/7"));
    assert(trace->clears == 0); // EOF itself does not perform QUIT; Engine destructor owns cleanup.
}
void diagnostics_reject_failed_engine() {
    for (bool cleanup_failure : {false, true}) {
        auto runner = std::make_unique<Runner>();
        auto* trace = runner.get();
        trace->fail_forward = true;
        trace->fail_cleanup = cleanup_failure;
        Engine engine(std::move(runner), {1, 1, 1, 16});
        std::istringstream in("SUBMIT 1 1 -1 1 1\nSTEP\nFORWARD 2 1 1\nREUSE 2 1 1\nCACHE "
                              "1\nRELEASE 1\nCLEAR_PREFIX\nSTEP_STATS\n");
        std::ostringstream out;
        protocol::serve(engine, in, out);
        std::string expected = "OK\nOK 1 1 -1 3\n";
        for (int i = 0; i < 5; ++i)
            expected += "ERROR engine failed; create a new engine\n";
        expected += "OK 0 0 0\n";
        assert(out.str() == expected && engine.failed() && engine.idle());
        assert(trace->creates.size() == 1 && trace->clears == 1 && trace->flushes == 0);
        assert(trace->positions.size() == (cleanup_failure ? 1 : 0));
        trace->fail_cleanup = false;
        engine.shutdown();
        assert(trace->positions.empty());
    }
}
} // namespace
int main() {
    alternative_eos();
    sampling_wire();
    scheduling_stats_wire();
    parsing();
    encoding();
    transcript();
    recovery_and_eof();
    diagnostics_reject_failed_engine();
    std::cout << "worker protocol parsing, encoding and state traces passed\n";
}
