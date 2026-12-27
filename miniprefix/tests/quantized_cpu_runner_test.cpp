#include "miniprefix/engine.h"
#include "miniprefix/quantized_cpu_runner.h"
#include "../../tests/mpfx_fixture.h"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <iostream>

namespace {
using namespace miniprefix;
using namespace tinyinfer::cpu;
constexpr char path[] = "miniprefix_quantized_fixture.mpf";

void check(bool ok) {
    if (!ok) throw std::runtime_error("quantized runner invariant failed");
}

template<class Error, class F>
void rejects(F call) {
    try { call(); } catch (const Error&) { return; }
    throw std::runtime_error("expected runner rejection");
}

void equal(const std::vector<float>& row, const tinyinfer::Tensor& ref) {
    check(row.size() == ref.numel() && !std::memcmp(row.data(),ref.data(),ref.size_bytes()));
}

void run() {
    mpfx_test::fixture(path,true,1.f,true,true);
    auto model = load_mpfx_decoder(path,3,WeightLayout::Int8Panel64,{64,false});
    auto pool = std::make_shared<ThreadPool>(3);
    auto schedule = std::make_shared<ProjectionScheduler>(pool);
    rejects<std::invalid_argument>([&]{ make_quantized_cpu_runner(model,schedule); });
    model.plan.preinterleave_w8a8();
    rejects<std::invalid_argument>([&]{ make_quantized_cpu_runner(model,nullptr); });
    auto bad = model;
    ++bad.config.vocabulary;
    rejects<std::invalid_argument>([&]{ make_quantized_cpu_runner(bad,schedule); });
    const auto kv = model.plan.dense_kv_bytes();
    auto runner = make_quantized_cpu_runner(model,schedule);
    auto a = model.plan.create_context();
    auto b = model.plan.create_context();
    check(runner->context_limit()==3 && runner->config().context==4);
    rejects<std::invalid_argument>([&]{ runner->create(""); });
    pool->begin_dispatch_profile();
    runner->create("a");
    runner->create("b");
    check(!pool->end_dispatch_profile().submissions); // no recalibration
    rejects<std::invalid_argument>([&]{ runner->create("a"); });
    rejects<std::invalid_argument>([&]{ runner->append("x",{1}); });
    check(runner->stats().live_sequences==2 && runner->stats().live_kv_bytes==2*kv);
    check(!runner->supports_packed_prefill() && !runner->reuse_prefix("a",{1,2}));
    rejects<std::logic_error>([&]{ runner->fork_sequence("a","b"); });
    using P = SchedulePhase;
    rejects<std::logic_error>([&]{ runner->append_scheduled("a",{1},P::Decode); });
    equal(runner->append("a",{1}),a.prefill({1}));
    equal(runner->append("b",{8,9}),b.prefill({8,9}));
    check(!runner->append_generation_batch({{"a",{5},true},{"b",{1},true}}));
    rejects<std::invalid_argument>([&]{ runner->append_scheduled("a",{2,3},P::Decode); });
    rejects<std::invalid_argument>([&]{ runner->append("a",{2,128}); });
    rejects<std::length_error>([&]{ runner->append("b",{2,3}); });
    check(runner->stats().forward_tokens==3);
    equal(std::get<std::vector<float>>(runner->append_scheduled("a",{2,3},P::Prefill)),a.append({2,3}));
    equal(std::get<std::vector<float>>(runner->append_scheduled("b",{4},P::Decode)),b.decode(4));
    runner->release("b");
    rejects<std::invalid_argument>([&]{ runner->release("b"); });
    check(runner->stats().kv_reserved_bytes==kv);
    runner->create("b");
    b.reset();
    equal(runner->append("b",{7}),b.prefill({7}));
    runner->clear();
    runner->clear();
    auto stats = runner->stats();
    check(!stats.live_sequences && !stats.live_kv_bytes && !stats.kv_reserved_bytes &&
          stats.forward_tokens==7 && stats.peak_kv_bytes==2*kv);
    rejects<std::invalid_argument>([&]{ runner->append("a",{1}); });
    rejects<std::invalid_argument>([&]{
        Engine invalid(make_quantized_cpu_runner(model,schedule),{2,2,1,4});
    });
    Engine engine(std::move(runner),{2,2,1,3});
    engine.submit({"first",{1,2},{1}});
    engine.submit({"cancel",{3},{2}});
    engine.step();
    engine.cancel("cancel");
    while (!engine.idle()) engine.step();
    check(!engine.failed() && !engine.runner().stats().live_sequences);
    const auto events = engine.poll_events();
    a.reset();
    const auto expected = a.prefill({1,2});
    const float* p = expected.data<float>();
    check(std::any_of(events.begin(),events.end(),[&](const auto& e){
        return e.request_id=="first" && e.finish_reason==FinishReason::Length &&
               e.token_id==std::max_element(p,p+expected.numel())-p;
    }));
    check(std::any_of(events.begin(),events.end(),[](const auto& e){
        return e.request_id=="cancel" && e.finish_reason==FinishReason::Cancelled;
    }));
}
} // namespace

int main() try {
    run();
    std::remove(path);
    return 0;
} catch (const std::exception& e) {
    std::remove(path);
    std::cerr << e.what() << '\n';
    return 1;
}
