#include "miniprefix/engine.h"
#include "miniprefix/quantized_cpu_runner.h"
#include "../../tests/mpfx_fixture.h"
#include "../src/backend/cpu/paged_decoder_kv.h"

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

class FailOnce final : public tinyinfer::Allocator {
public:
    int countdown = -1;
    std::string_view name() const noexcept override { return "dense-test"; }
    void* allocate(std::size_t bytes, std::size_t alignment) override {
        if (countdown >= 0 && countdown-- == 0) throw std::bad_alloc();
        return tinyinfer::default_allocator()->allocate(bytes,alignment);
    }
    void deallocate(void* ptr, std::size_t bytes, std::size_t alignment) noexcept override {
        tinyinfer::default_allocator()->deallocate(ptr,bytes,alignment);
    }
};

void capacity(const MpfxDecoder& model, const std::shared_ptr<ProjectionScheduler>& schedule) {
    const auto kv = model.plan.dense_kv_bytes();
    auto alloc = std::make_shared<FailOnce>();
    auto make = [&](std::size_t bytes) {
        return make_quantized_cpu_runner(model,schedule,{bytes,alloc});
    };
    auto r = make(2*kv-1);
    check(r->reserve_request("a",1)==KvAdmission::Ready);
    check(!r->stats().live_sequences && r->stats().kv_reserved_bytes==kv);
    rejects<std::invalid_argument>([&]{r->reserve_request("a",1);});
    rejects<std::invalid_argument>([&]{r->append("a",{1});});
    rejects<KvCapacityError>([&]{r->create("diagnostic");});
    check(r->reserve_request("b",3)==KvAdmission::Wait);
    r->release_reservation("a");
    r->release_reservation("a");
    check(r->reserve_request("b",3)==KvAdmission::Ready);
    alloc->countdown=3;
    rejects<KvCapacityError>([&]{r->create("b");});
    check(!r->stats().kv_reserved_bytes && !r->stats().live_sequences);
    r->create("a");
    r->release_reservation("a");
    check(r->stats().kv_reserved_bytes==kv && r->reserve_request("b",1)==KvAdmission::Wait);
    r->append("a",{1});
    alloc->countdown=0;
    rejects<std::bad_alloc>([&]{r->append("a",{2,3});});
    check(r->stats().forward_tokens==1 && r->stats().kv_reserved_bytes==kv);
    equal(r->append("a",{3,4}),model.plan.create_context().prefill({1,3,4}));
    r->release("a");
    check(!r->stats().kv_reserved_bytes);
    for (auto budget : {std::size_t(0),kv-1}) {
        Engine engine(make(budget),{2,1,1,3});
        engine.submit({"no",{1},{1}});
        check(engine.step() && engine.idle() && !engine.failed());
        check(engine.poll_events().at(0).finish_reason==FinishReason::Error);
        check(!engine.runner().stats().kv_reserved_bytes);
    }

    Engine::Clock::time_point now{};
    Engine e(make(2*kv),{4,1,1,3},[&]{return now;});
    for (auto reason : {FinishReason::Cancelled,FinishReason::Timeout}) {
        const std::string prefix = reason==FinishReason::Cancelled ? "c" : "t";
        for (int i=0;i<3;++i) e.submit({prefix+std::to_string(i),{1,2},{1},5});
        e.step();
        auto stats=e.runner().stats();
        check(stats.live_sequences==1 && stats.kv_reserved_bytes==2*kv &&
              e.lifecycle_stats().waiting==1);
        if(reason==FinishReason::Cancelled) {
            for(int i=2;i>=0;--i)e.cancel(prefix+std::to_string(i));
        } else {
            now+=std::chrono::milliseconds(5);
            e.step();
        }
        auto events=e.poll_events();
        check(events.size()==3 && e.idle() && !e.runner().stats().kv_reserved_bytes);
        for(auto& event:events)check(event.finish_reason==reason);
    }
    alloc->countdown=1;
    e.submit({"failed",{1},{1}});
    e.submit({"ok",{2},{1}});
    while(!e.idle())check(e.step());
    auto results=e.poll_events();
    check(!e.failed() && results.size()==2 && results[0].finish_reason==FinishReason::Error &&
          results[1].finish_reason==FinishReason::Length && !e.runner().stats().kv_reserved_bytes);

    for(int i=0;i<128;++i)e.submit({"stress"+std::to_string(i),{1,2},{1}});
    std::size_t completed=0;
    for(int step=0;step<300 && !e.idle();++step) {
        check(e.step() && !e.failed());
        auto stats=e.runner().stats();
        check(stats.live_kv_bytes<=stats.kv_reserved_bytes && stats.kv_reserved_bytes<=2*kv);
        for(auto& event:e.poll_events()){
            check(event.finish_reason==FinishReason::Length);
            ++completed;
        }
    }
    check(completed==128 && e.idle() && !e.runner().stats().kv_reserved_bytes);
    e.submit({"live",{1,2},{1}});
    e.submit({"reserved",{2},{1}});
    e.step();
    e.shutdown();
    check(!e.runner().stats().kv_reserved_bytes && !e.runner().stats().live_sequences);

    Engine failure(make(kv),{2,1,1,3});
    failure.submit({"forward",{1,2},{1}});
    failure.submit({"waiting",{1},{1}});
    failure.step();
    alloc->countdown=0;
    failure.step();
    check(failure.failed() && failure.idle() && failure.poll_events().size()==2 &&
          !failure.runner().stats().kv_reserved_bytes);
}

void paged(const MpfxDecoder& model, const std::shared_ptr<ProjectionScheduler>& schedule) {
    auto allocator = std::make_shared<FailOnce>();
    const auto layout = model.plan.kv_layout();
    PagedDecoderPool pool({1,6,0},layout,model.config.vocabulary,allocator);
    auto& manager = pool.manager;
    {
        auto a = model.plan.create_context_with_kv(pool.create("a"),allocator);
        auto b = model.plan.create_context_with_kv(pool.create("b"),allocator);
        auto ref = model.plan.create_context();
        a.prefill({1});
        b.prefill({8,9});
        const auto original = manager.sequence("a");
        allocator->countdown = 0; // final logits, after both new pages have been written
        DecodeProfile profile;
        profile.chunks = 123;
        rejects<std::bad_alloc>([&]{ a.append({2,3},&profile); });
        check(profile.chunks==123 && a.length()==1 && a.projected_rows()==3*layout.layers);
        check(manager.sequence("a").blocks==original.blocks && manager.sequence("a").tokens==original.tokens);
        check(manager.stats().kv_live_blocks==3 && manager.stats().kv_peak_blocks==5);
        const auto actual = a.append({5,6},&profile);
        const auto expected = ref.prefill({1,5,6});
        check(!std::memcmp(actual.data(),expected.data(),actual.size_bytes()));
        const auto& seq = manager.sequence("a");
        check(profile.chunks==2 && seq.used==3 && seq.tokens==std::vector<TokenId>({1,5,6}));
        check(seq.blocks.size()==3 && seq.blocks[1]!=seq.blocks[0]+1);
        a.reset();
        check(!manager.sequence("a").used && manager.stats().kv_live_blocks==2);
        ref.reset();
        const auto next = b.decode(7);
        check(!std::memcmp(next.data(),ref.prefill({8,9,7}).data(),next.size_bytes()));
    }
    check(!manager.stats().kv_live_blocks && !manager.stats().live_sequences);

    {
        auto store = pool.create("bounded");
        const TokenId token = 1;
        store->begin_append(0,&token,1);
        rejects<std::logic_error>([&]{ store->writable(0,1,1); });
        rejects<std::logic_error>([&]{ store->prefix(0,1); });
        // Destruction rolls back an uncommitted transaction before release.
    }
    check(!manager.stats().kv_live_blocks && !manager.stats().live_sequences);

    PagedDecoderPool small({1,2,0},layout,model.config.vocabulary,allocator);
    auto ctx = model.plan.create_context_with_kv(small.create("short"));
    ctx.prefill({1});
    rejects<KvCapacityError>([&]{ ctx.append({2,3}); });
    check(ctx.length()==1 && ctx.projected_rows()==layout.layers && small.manager.stats().kv_live_blocks==1);
    ctx.decode(2);

    rejects<std::invalid_argument>([&]{ make_paged_quantized_cpu_runner(model,schedule,{2,2,1}); });
    auto runner = make_paged_quantized_cpu_runner(model,schedule,{2,2,0},allocator);
    check(runner->reserve_request("a",3)==KvAdmission::Ready);
    check(runner->reserve_request("b",1)==KvAdmission::Wait && !runner->stats().kv_live_blocks);
    allocator->countdown=0;
    rejects<KvCapacityError>([&]{ runner->create("a"); });
    runner->create("b");
    auto dense = model.plan.create_context();
    equal(runner->append("b",{1}),dense.prefill({1}));
    equal(runner->append("b",{2,3}),dense.append({2,3}));
    check(runner->stats().kv_live_blocks==2 && runner->stats().forward_tokens==3);
    runner->release("b");
    check(runner->reserve_request("c",1)==KvAdmission::Ready);
    runner->create("c");
    runner->release_reservation("c");
    rejects<KvCapacityError>([&]{ runner->append("c",{1,2,3}); });
    check(!runner->stats().kv_live_blocks);
    runner->clear();
    runner->create("d");
    dense.reset();
    equal(runner->append("d",{3,4,5}),dense.prefill({3,4,5}));
    runner->clear();

    runner = make_paged_quantized_cpu_runner(model,schedule,{1,2,0});
    check(runner->reserve_request("too-long",3)==KvAdmission::Impossible);
    Engine engine(std::move(runner),{2,1,1,3});
    engine.submit({"cancel",{1,2},{1}});
    engine.submit({"wait",{2,3},{1}});
    engine.step();
    check(engine.lifecycle_stats().waiting==1 && engine.runner().stats().kv_live_blocks==1);
    engine.cancel("cancel");
    while(!engine.idle()) check(engine.step() && !engine.failed());
    auto events=engine.poll_events();
    check(events.size()==2 && events[0].finish_reason==FinishReason::Cancelled &&
          events[1].finish_reason==FinishReason::Length && !engine.runner().stats().kv_live_blocks);
}

void segmented_attention() {
    mpfx_test::fixture(path,true,1.f,true,true,128,19);
    auto model = load_mpfx_decoder(path,19,WeightLayout::Int8Panel64,{64,false});
    model.plan.preinterleave_w8a8();
    const std::vector<TokenId> ids{4,16,7,8,2,10,11,3,0,24,25,18,15,6,41,23,21,29,1};
    auto dense = model.plan.create_context();
    std::vector<tinyinfer::Tensor> expected;
    expected.push_back(dense.prefill({ids[0]}));
    for (std::size_t i=1;i<ids.size();++i) expected.push_back(dense.decode(ids[i]));
    for (int page : {1,3,8,32}) {
        for (auto mode : {PagedAttentionMode::Gather, PagedAttentionMode::Segmented}) {
            auto allocator = std::make_shared<FailOnce>();
            if (mode == PagedAttentionMode::Segmented) allocator->countdown = 2;
            PagedDecoderPool pool({page,24,0}, model.plan.kv_layout(), model.config.vocabulary,
                                  allocator,mode);
            if (mode == PagedAttentionMode::Segmented)
                check(allocator->countdown==0 && pool.segment_bytes()>0);
            allocator->countdown = -1;
            auto ctx = model.plan.create_context_with_kv(pool.create("test"),allocator,5);
            auto other = model.plan.create_context_with_kv(pool.create("other"));
            const auto verify = [&](const tinyinfer::Tensor& row, std::size_t n) {
                check(ctx.length()==n && row.shape()==expected[n-1].shape() &&
                      !std::memcmp(row.data(),expected[n-1].data(),row.size_bytes()));
            };
            verify(ctx.prefill({ids[0]}),1);
            other.prefill({12,13,14}); // force a gap between logical pages
            for (std::size_t i=1;i<ids.size();++i) verify(ctx.decode(ids[i]),i+1);
            ctx.reset();
            // Different offsets exercise the causal mask inside a multi-row chunk.
            for (int offset=1;offset<=5;++offset) {
                ctx.reset();
                verify(ctx.prefill({ids.begin(),ids.begin()+offset}),offset);
                for (int start=offset;start<19;start+=5) {
                    const int end = std::min(start+5,19);
                    verify(ctx.append({ids.begin()+start,ids.begin()+end}),end);
                }
            }
        }
    }
}

void run() {
    mpfx_test::fixture(path,true,1.f,true,true);
    auto model = load_mpfx_decoder(path,3,WeightLayout::Int8Panel64,{64,false});
    auto pool = std::make_shared<ThreadPool>(3);
    auto schedule = std::make_shared<ProjectionScheduler>(pool);
    rejects<std::invalid_argument>([&]{ make_quantized_cpu_runner(model,schedule); });
    model.plan.preinterleave_w8a8();
    capacity(model,schedule);
    paged(model,schedule);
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
    segmented_attention();
    std::remove(path);
    return 0;
} catch (const std::exception& e) {
    std::remove(path);
    std::cerr << e.what() << '\n';
    return 1;
}
