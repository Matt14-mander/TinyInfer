#include "../../tests/mpfx_fixture.h"
#include "../src/backend/cpu/paged_decoder_kv.h"
#include "miniprefix/engine.h"
#include "miniprefix/quantized_cpu_runner.h"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <iostream>

namespace {
using namespace miniprefix;
using namespace tinyinfer::cpu;
constexpr char path[] = "miniprefix_quantized_fixture.mpf";

void check(bool ok) {
    if (!ok)
        throw std::runtime_error("quantized runner invariant failed");
}

template <class Error, class F> void rejects(F call) {
    try {
        call();
    } catch (const Error&) {
        return;
    }
    throw std::runtime_error("expected runner rejection");
}

void equal(const std::vector<float>& row, const tinyinfer::Tensor& ref) {
    if (row.size() != ref.numel() || std::memcmp(row.data(), ref.data(), ref.size_bytes()))
        throw std::runtime_error("W8A8 runner logits differ from the reference decoder");
}

class FailOnce final : public tinyinfer::Allocator {
public:
    int countdown = -1;
    std::string_view name() const noexcept override {
        return "dense-test";
    }
    void* allocate(std::size_t bytes, std::size_t alignment) override {
        if (countdown >= 0 && countdown-- == 0)
            throw std::bad_alloc();
        return tinyinfer::default_allocator()->allocate(bytes, alignment);
    }
    void deallocate(void* ptr, std::size_t bytes, std::size_t alignment) noexcept override {
        tinyinfer::default_allocator()->deallocate(ptr, bytes, alignment);
    }
};

void capacity(const MpfxDecoder& model, const std::shared_ptr<ProjectionScheduler>& schedule) {
    const auto kv = model.plan.dense_kv_bytes();
    auto alloc = std::make_shared<FailOnce>();
    auto make = [&](std::size_t bytes) {
        return make_quantized_cpu_runner(model, schedule, {bytes, alloc});
    };
    auto r = make(2 * kv - 1);
    check(r->reserve_request("a", 1) == KvAdmission::Ready);
    check(!r->stats().live_sequences && r->stats().kv_reserved_bytes == kv);
    rejects<std::invalid_argument>([&] { r->reserve_request("a", 1); });
    rejects<std::invalid_argument>([&] { r->append("a", {1}); });
    rejects<KvCapacityError>([&] { r->create("diagnostic"); });
    check(r->reserve_request("b", 3) == KvAdmission::Wait);
    r->release_reservation("a");
    r->release_reservation("a");
    check(r->reserve_request("b", 3) == KvAdmission::Ready);
    alloc->countdown = 3;
    rejects<KvCapacityError>([&] { r->create("b"); });
    check(!r->stats().kv_reserved_bytes && !r->stats().live_sequences);
    r->create("a");
    r->release_reservation("a");
    check(r->stats().kv_reserved_bytes == kv && r->reserve_request("b", 1) == KvAdmission::Wait);
    r->append("a", {1});
    alloc->countdown = 0;
    rejects<std::bad_alloc>([&] { r->append("a", {2, 3}); });
    check(r->stats().forward_tokens == 1 && r->stats().kv_reserved_bytes == kv);
    equal(r->append("a", {3, 4}), model.plan.create_context().prefill({1, 3, 4}));
    r->release("a");
    check(!r->stats().kv_reserved_bytes);
    for (auto budget : {std::size_t(0), kv - 1}) {
        Engine engine(make(budget), {2, 1, 1, 3});
        engine.submit({"no", {1}, {1}});
        check(engine.step() && engine.idle() && !engine.failed());
        check(engine.poll_events().at(0).finish_reason == FinishReason::Error);
        check(!engine.runner().stats().kv_reserved_bytes);
    }

    Engine::Clock::time_point now{};
    Engine e(make(2 * kv), {4, 1, 1, 3}, [&] { return now; });
    for (auto reason : {FinishReason::Cancelled, FinishReason::Timeout}) {
        const std::string prefix = reason == FinishReason::Cancelled ? "c" : "t";
        for (int i = 0; i < 3; ++i)
            e.submit({prefix + std::to_string(i), {1, 2}, {1}, 5});
        e.step();
        auto stats = e.runner().stats();
        check(stats.live_sequences == 1 && stats.kv_reserved_bytes == 2 * kv &&
              e.lifecycle_stats().waiting == 1);
        if (reason == FinishReason::Cancelled) {
            for (int i = 2; i >= 0; --i)
                e.cancel(prefix + std::to_string(i));
        } else {
            now += std::chrono::milliseconds(5);
            e.step();
        }
        auto events = e.poll_events();
        check(events.size() == 3 && e.idle() && !e.runner().stats().kv_reserved_bytes);
        for (auto& event : events)
            check(event.finish_reason == reason);
    }
    alloc->countdown = 1;
    e.submit({"failed", {1}, {1}});
    e.submit({"ok", {2}, {1}});
    while (!e.idle())
        check(e.step());
    auto results = e.poll_events();
    check(!e.failed() && results.size() == 2 && results[0].finish_reason == FinishReason::Error &&
          results[1].finish_reason == FinishReason::Length &&
          !e.runner().stats().kv_reserved_bytes);

    for (int i = 0; i < 128; ++i)
        e.submit({"stress" + std::to_string(i), {1, 2}, {1}});
    std::size_t completed = 0;
    for (int step = 0; step < 300 && !e.idle(); ++step) {
        check(e.step() && !e.failed());
        auto stats = e.runner().stats();
        check(stats.live_kv_bytes <= stats.kv_reserved_bytes && stats.kv_reserved_bytes <= 2 * kv);
        for (auto& event : e.poll_events()) {
            check(event.finish_reason == FinishReason::Length);
            ++completed;
        }
    }
    check(completed == 128 && e.idle() && !e.runner().stats().kv_reserved_bytes);
    e.submit({"live", {1, 2}, {1}});
    e.submit({"reserved", {2}, {1}});
    e.step();
    e.shutdown();
    check(!e.runner().stats().kv_reserved_bytes && !e.runner().stats().live_sequences);

    Engine failure(make(kv), {2, 1, 1, 3});
    failure.submit({"forward", {1, 2}, {1}});
    failure.submit({"waiting", {1}, {1}});
    failure.step();
    alloc->countdown = 0;
    failure.step();
    check(failure.failed() && failure.idle() && failure.poll_events().size() == 2 &&
          !failure.runner().stats().kv_reserved_bytes);
}

void paged(const MpfxDecoder& model, const std::shared_ptr<ProjectionScheduler>& schedule) {
    auto allocator = std::make_shared<FailOnce>();
    const auto layout = model.plan.kv_layout();
    PagedDecoderPool pool({1, 6, 0}, layout, model.config.vocabulary, allocator);
    auto& manager = pool.manager;
    {
        auto a = model.plan.create_context_with_kv(pool.create("a"), allocator);
        auto b = model.plan.create_context_with_kv(pool.create("b"), allocator);
        auto ref = model.plan.create_context();
        a.prefill({1});
        b.prefill({8, 9});
        const auto original = manager.sequence("a");
        allocator->countdown = 0; // final logits, after both new pages have been written
        DecodeProfile profile;
        profile.chunks = 123;
        rejects<std::bad_alloc>([&] { a.append({2, 3}, &profile); });
        check(profile.chunks == 123 && a.length() == 1 && a.projected_rows() == 3 * layout.layers);
        check(manager.sequence("a").blocks == original.blocks &&
              manager.sequence("a").tokens == original.tokens);
        check(manager.stats().kv_live_blocks == 3 && manager.stats().kv_peak_blocks == 5);
        const auto actual = a.append({5, 6}, &profile);
        const auto expected = ref.prefill({1, 5, 6});
        check(!std::memcmp(actual.data(), expected.data(), actual.size_bytes()));
        const auto& seq = manager.sequence("a");
        check(profile.chunks == 2 && seq.used == 3 &&
              seq.tokens == std::vector<TokenId>({1, 5, 6}));
        check(seq.blocks.size() == 3 && seq.blocks[1] != seq.blocks[0] + 1);
        a.reset();
        check(!manager.sequence("a").used && manager.stats().kv_live_blocks == 2);
        ref.reset();
        const auto next = b.decode(7);
        check(!std::memcmp(next.data(), ref.prefill({8, 9, 7}).data(), next.size_bytes()));
    }
    check(!manager.stats().kv_live_blocks && !manager.stats().live_sequences);

    {
        auto store = pool.create("bounded");
        const TokenId token = 1;
        store->begin_append(0, &token, 1);
        rejects<std::logic_error>([&] { store->writable(0, 1, 1); });
        rejects<std::logic_error>([&] { store->prefix(0, 1); });
        // Destruction rolls back an uncommitted transaction before release.
    }
    check(!manager.stats().kv_live_blocks && !manager.stats().live_sequences);

    PagedDecoderPool small({1, 2, 0}, layout, model.config.vocabulary, allocator);
    auto ctx = model.plan.create_context_with_kv(small.create("short"));
    ctx.prefill({1});
    rejects<KvCapacityError>([&] { ctx.append({2, 3}); });
    check(ctx.length() == 1 && ctx.projected_rows() == layout.layers &&
          small.manager.stats().kv_live_blocks == 1);
    ctx.decode(2);

    rejects<std::invalid_argument>(
        [&] { make_paged_quantized_cpu_runner(model, schedule, {2, 2, 3}); });
    auto runner = make_paged_quantized_cpu_runner(model, schedule, {2, 2, 0}, allocator);
    check(runner->reserve_request("a", 3) == KvAdmission::Ready);
    check(runner->reserve_request("b", 1) == KvAdmission::Wait && !runner->stats().kv_live_blocks);
    allocator->countdown = 0;
    rejects<KvCapacityError>([&] { runner->create("a"); });
    runner->create("b");
    auto dense = model.plan.create_context();
    equal(runner->append("b", {1}), dense.prefill({1}));
    equal(runner->append("b", {2, 3}), dense.append({2, 3}));
    check(runner->stats().kv_live_blocks == 2 && runner->stats().forward_tokens == 3);
    runner->release("b");
    check(runner->reserve_request("c", 1) == KvAdmission::Ready);
    runner->create("c");
    runner->release_reservation("c");
    rejects<KvCapacityError>([&] { runner->append("c", {1, 2, 3}); });
    check(!runner->stats().kv_live_blocks);
    runner->clear();
    runner->create("d");
    dense.reset();
    equal(runner->append("d", {3, 4, 5}), dense.prefill({3, 4, 5}));
    runner->clear();

    runner = make_paged_quantized_cpu_runner(model, schedule, {1, 2, 0});
    check(runner->reserve_request("too-long", 3) == KvAdmission::Impossible);
    Engine engine(std::move(runner), {2, 1, 1, 3});
    engine.submit({"cancel", {1, 2}, {1}});
    engine.submit({"wait", {2, 3}, {1}});
    engine.step();
    check(engine.lifecycle_stats().waiting == 1 && engine.runner().stats().kv_live_blocks == 1);
    engine.cancel("cancel");
    while (!engine.idle())
        check(engine.step() && !engine.failed());
    auto events = engine.poll_events();
    check(events.size() == 2 && events[0].finish_reason == FinishReason::Cancelled &&
          events[1].finish_reason == FinishReason::Length &&
          !engine.runner().stats().kv_live_blocks);
}

void batch_pressure(const MpfxDecoder& model, std::shared_ptr<ProjectionScheduler> schedule) {
    // Two aliases need two private COW pages concurrently, but only one
    // free page exists. A serial retry can drop the last cache reference.
    auto r = make_paged_quantized_cpu_runner(model, schedule, {4, 2, 1});
    check(r->reserve_request("source", 3) == KvAdmission::Ready);
    r->create("source");
    r->append("source", {1, 2, 3});
    r->cache_prefix("source");
    r->release("source");
    for (auto id : {"a", "b"}) {
        check(r->reserve_request(id, 4, {1, 2, 3, 4}) == KvAdmission::Ready);
        r->create(id);
        check(r->reuse_prefix(id, {1, 2, 3, 4}) == 3);
    }
    const auto before = r->stats();
    check(!r->append_decode_batch({{"a", 4}, {"b", 5}}));
    check(r->stats().kv_live_blocks == 1 &&
          r->stats().prefix_evictions == before.prefix_evictions &&
          r->stats().forward_tokens == before.forward_tokens &&
          r->decode_batch_stats().fallbacks == 1 && r->batch_space_stats().rejected_batches == 1);
    check(!r->append_batch({{"a", {4}}, {"b", {5}}}));
    check(r->prefill_batch_stats().fallbacks == 1 && r->stats().kv_live_blocks == 1 &&
          r->stats().prefix_evictions == before.prefix_evictions &&
          r->stats().forward_tokens == before.forward_tokens);
    equal(r->append("a", {4}), model.plan.create_context().prefill({1, 2, 3, 4}));
    equal(r->append("b", {5}), model.plan.create_context().prefill({1, 2, 3, 5}));
    check(r->stats().kv_live_blocks == 2 && r->cost_stats().cow_pages == 1);
    r->clear();
}

void decode_batches(const MpfxDecoder& model) {
    auto schedule = std::make_shared<ProjectionScheduler>(std::make_shared<ThreadPool>(3));
    batch_pressure(model, schedule);
    for (bool paged : {false, true}) {
        auto alloc = std::make_shared<FailOnce>();
        auto trace = std::make_shared<DecodeBatchProfile>();
        trace->outer.chunks = 99;
        auto runner =
            paged ? make_paged_quantized_cpu_runner(model, schedule, {4, 24, 12}, alloc, trace)
                  : make_quantized_cpu_runner(model, schedule, {SIZE_MAX, alloc});
        auto& r = *runner;
        auto a = model.plan.create_context();
        auto b = model.plan.create_context();
        r.create("a");
        r.create("b");
        equal(r.append("a", {1, 2, 3}), a.prefill({1, 2, 3}));
        r.cache_prefix("a");
        if (paged) {
            check(r.reuse_prefix("b", {1, 2, 3, 4}) == 3);
            b.prefill({1, 2, 3});
        }
        equal(r.append("b", {4}), paged ? b.decode(4) : b.prefill({4}));
        r.cache_prefix("b");
        check(!r.append_decode_batch({{"a", 5}}));
        check(!r.append_decode_batch({{"a", 5}, {"a", 6}}));
        check(!r.append_decode_batch({{"a", 5}, {"missing", 6}}));
        check(!r.append_decode_batch({{"a", 5}, {"b", -1}}));
        const auto before = r.stats();
        alloc->countdown = 1; // second workspace tensor, after physical batch preparation
        rejects<std::bad_alloc>([&] { r.append_decode_batch({{"a", 5}, {"b", 6}}); });
        check(r.stats().kv_live_blocks == before.kv_live_blocks &&
              r.stats().forward_tokens == before.forward_tokens && !r.decode_batch_stats().batches);
        check(trace->outer.chunks == 99 && trace->layers.empty());
        const auto first = r.append_decode_batch({{"b", 7}, {"a", 8}});
        check(first && first->size() == 2);
        if (paged) {
            check(trace->outer.chunks == 1 &&
                  trace->layers.size() == model.plan.kv_layout().layers);
            check(trace->layers.front().activation_quantizations == 4);
        }
        const auto b1 = b.decode(7);
        equal(first->at(0), b1);
        equal(first->at(1), a.decode(8));
        alloc->countdown = 0; // same shape needs no new Tensor storage
        const auto second = r.append_generation_batch({{"a", {9}, true}, {"b", {10}, true}});
        check(second && second->size() == 2 && alloc->countdown == 0);
        alloc->countdown = -1;
        equal(std::get<std::vector<float>>(second->at(0)), a.decode(9));
        equal(std::get<std::vector<float>>(second->at(1)), b.decode(10));
        equal(first->at(0), b1);
        check(r.decode_batch_stats().batches == 2 && r.decode_batch_stats().rows == 4 &&
              r.stats().forward_tokens == before.forward_tokens + 4);
        if (paged)
            check(r.batch_space_stats().prepared_batches == 3 && r.cost_stats().cow_pages >= 2);
        r.clear();
        check(!r.stats().kv_live_blocks && !r.stats().live_sequences);
        Engine engine(std::move(runner), {3, 12, 4, 19});
        for (auto id : {"x", "y", "z"})
            engine.submit({id, {1, 2, 3}, {4}});
        while (!engine.idle())
            check(engine.step() && !engine.failed());
        const auto events = engine.poll_events();
        check(events.size() == 12 && engine.runner().decode_batch_stats().rows == 13);
        for (int i = 0; i < 12; i += 3)
            check(events[i].token_id == events[i + 1].token_id &&
                  events[i].token_id == events[i + 2].token_id);
        engine.shutdown();
        check(!engine.runner().stats().kv_live_blocks);
    }
}

void prefix_sharing(const MpfxDecoder& model) {
    auto scheduler = std::make_shared<ProjectionScheduler>(std::make_shared<ThreadPool>(3));
    auto alloc = std::make_shared<FailOnce>();
    auto r = make_paged_quantized_cpu_runner(model, scheduler, {4, 20, 12}, alloc);
    r->set_cost_timing(true);
    const std::vector<TokenId> seed{1, 2, 3, 4, 5, 6, 7};
    auto oracle = model.plan.create_context();
    r->create("seed");
    equal(r->append("seed", seed), oracle.prefill(seed));
    r->cache_prefix("seed");
    r->create("branch");
    r->fork_sequence("seed", "branch");
    check(r->stats().kv_live_blocks == 2);
    alloc->countdown = 0;
    rejects<std::bad_alloc>([&] { r->append("branch", {9, 10}); });
    check(r->stats().kv_live_blocks == 2 && r->stats().forward_tokens == 7);
    check(r->cost_stats().cow_pages == 1 &&
          r->cost_stats().cow_bytes == 3 * model.plan.dense_kv_bytes() / 19);
    equal(r->append("branch", {11, 12}), oracle.append({11, 12}));
    r->release("branch");
    r->create("hit");
    check(r->reuse_prefix("hit", seed) == 6); // recompute one token for logits
    rejects<std::invalid_argument>([&] { r->reuse_prefix("hit", seed); });
    oracle.reset();
    equal(r->append("hit", {7}), oracle.prefill(seed));
    r->release("hit");
    equal(r->append("seed", {8}), oracle.decode(8));
    check(r->cost_stats().cow_pages == 4 && r->cost_stats().cow_timed_copies == 4);
    r->cache_prefix("seed");
    r->release("seed");
    r->clear_prefix_cache();
    check(!r->stats().kv_live_blocks);

    // Two three-page promises fit four pages only with two shared full pages.
    auto small = make_paged_quantized_cpu_runner(model, scheduler, {4, 4, 3});
    const std::vector<TokenId> prompt{1, 2, 3, 4, 5, 6, 7, 8, 9};
    check(small->reserve_request("seed", 8) == KvAdmission::Ready);
    small->create("seed");
    small->append("seed", {1, 2, 3, 4, 5, 6, 7, 8});
    small->cache_prefix("seed");
    small->release("seed");
    for (auto id : {"a", "b"})
        check(small->reserve_request(id, 9, prompt) == KvAdmission::Ready);
    check(small->capacity_ledger().committed_blocks == 4);
    check(small->reserve_request("wait", 9, prompt) == KvAdmission::Wait);
    small->clear_prefix_cache(); // pending leases survive LRU/cache eviction
    small->release_reservation("b");
    check(small->capacity_ledger().committed_blocks == 3);
    small->create("a");
    check(small->reuse_prefix("a", prompt) == 8);
    equal(small->append("a", {9}), oracle.decode(9));
    small->release("a");
    check(!small->capacity_ledger().committed_blocks && !small->stats().kv_live_blocks);

    // Publish only committed history. The last sampled token has no KV yet.
    Engine engine(std::move(r), {2, 8, 4, 19});
    engine.submit({"first", seed, {4}});
    while (!engine.idle())
        check(engine.step() && !engine.failed());
    auto next = seed;
    for (const auto& event : engine.poll_events())
        next.push_back(event.token_id.value());
    check(next.size() == 11);
    next.push_back(42);
    const auto before = engine.runner().stats();
    engine.submit({"next", next, {1}});
    while (!engine.idle())
        check(engine.step() && !engine.failed());
    const auto after = engine.runner().stats();
    check(after.prefix_reused_tokens - before.prefix_reused_tokens == 10 &&
          after.forward_tokens - before.forward_tokens == 2);
    const auto events = engine.poll_events();
    oracle.reset();
    auto logits = oracle.prefill(next);
    const auto* p = logits.data_f32();
    check(events.size() == 1 &&
          events.front().token_id == std::max_element(p, p + logits.numel()) - p);
    engine.shutdown();
    check(!engine.runner().stats().kv_live_blocks);
}

void ordered_prefill(const MpfxDecoder& model) {
    auto scheduler = std::make_shared<ProjectionScheduler>(std::make_shared<ThreadPool>(3));
    for (int cache : {1, 12}) {
        Engine engine(make_paged_quantized_cpu_runner(model, scheduler, {4, 32, cache}),
                      {4, 48, 12, 19});
        auto& r = engine.runner();
        engine.submit({"a", {1, 2, 3, 4, 5}, {1}});
        engine.submit({"b", {10, 11, 12, 13, 14}, {1}});
        engine.submit({"c", {1, 2, 3, 4, 5, 6}, {1}});
        check(engine.step() && engine.idle() && !engine.failed());
        auto events = engine.poll_events();
        check(events.size() == 3 && events[0].request_id == "a" && events[1].request_id == "b" &&
              events[2].request_id == "c");
        // C observes A's newly published tail, unless B has evicted it.
        check(engine.last_step_stats().prefix_reused_tokens == (cache == 1 ? 0u : 5u));
        check(r.prefill_batch_stats().prefill_batches == (cache == 1 ? 0u : 1u));
        check(r.cost_stats().cow_pages == (cache == 1 ? 0u : 1u));
        if (cache == 12) {
            const auto before = r.prefill_batch_stats();
            engine.submit({"d", {1, 2, 3, 4, 5, 6}, {2}});
            engine.submit({"e", {10, 11, 12, 13, 14}, {2}});
            check(engine.step() && !engine.failed());
            check(r.prefill_batch_stats().prefill_batches == before.prefill_batches + 1 &&
                  engine.last_step_stats().prefix_reused_tokens == 9);
            engine.submit({"f", {30, 31, 32}, {1}});
            check(engine.step() && engine.idle() && !engine.failed());
            check(r.prefill_batch_stats().mixed_batches == before.mixed_batches + 1);
            check(!r.prefill_batch_stats().fallbacks && !r.stats().live_sequences);
        }
        engine.shutdown();
        check(!r.stats().kv_live_blocks && !r.capacity_ledger().committed_blocks);
    }
    // A Decode row can extend a partial prefix. Its follower must wait for
    // publication before deciding how many prompt tokens to append.
    Engine e(make_paged_quantized_cpu_runner(model, scheduler, {4, 24, 8}), {2, 12, 8, 19});
    e.submit({"source", {1, 2, 3}, {2}});
    check(e.step() && !e.failed());
    auto token = e.poll_events().at(0).token_id.value();
    e.submit({"follow", {1, 2, 3, token, 11}, {1}});
    check(e.step() && !e.failed() && e.idle());
    check(e.last_step_stats().prefix_reused_tokens == 4 &&
          !e.runner().prefill_batch_stats().mixed_batches);
}

void ragged_prefill(const MpfxDecoder& model) {
    auto scheduler = std::make_shared<ProjectionScheduler>(std::make_shared<ThreadPool>(3));
    auto alloc = std::make_shared<FailOnce>();
    auto trace = std::make_shared<DecodeBatchProfile>();
    auto single = std::make_shared<DecodeProfile>();
    auto runner =
        make_paged_quantized_cpu_runner(model, scheduler, {4, 24, 8}, alloc, trace, single);
    auto& r = *runner;
    const std::vector<TokenId> seed{1, 2, 3};
    r.create("seed");
    r.append("seed", seed);
    r.cache_prefix("seed");
    r.release("seed");
    for (auto id : {"a", "b", "c"})
        r.create(id);
    for (auto id : {"a", "b"})
        check(r.reuse_prefix(id, {1, 2, 3, 4, 5}) == 3);
    const auto before = r.stats();
    check(single->chunks == 1 && trace->layers.empty());
    single->chunks = 99;
    check(!r.append_batch({{"a", {4}}, {"b", {}}}));
    check(!r.append_batch({{"a", {4}}, {"a", {5}}}));
    check(!r.append_batch({{"a", {4}}, {"b", {128}}}));
    check(!r.append_batch({{"a", {4}}, {"c", {6}, true}}));
    check(!r.append_batch({{"a", {4}}, {"b", std::vector<TokenId>(17, 3)}}));
    check(!r.append_batch({{"a", {4}}, {"missing", {7}}}));
    const std::vector<BatchInput> first{{"b", {9, 10, 11, 12, 13, 14}}, {"c", {7}}, {"a", {4, 5}}};
    alloc->countdown = 1;
    rejects<std::bad_alloc>([&] { r.append_batch(first); });
    check(r.stats().forward_tokens == before.forward_tokens &&
          r.stats().kv_live_blocks == before.kv_live_blocks &&
          !r.prefill_batch_stats().prefill_batches && trace->offsets.empty());
    auto result = r.append_batch(first);
    check(result && result->size() == 3 &&
          trace->offsets == std::vector<std::size_t>({0, 6, 7, 9}));
    check(r.stats().forward_tokens == before.forward_tokens + 9 && r.cost_stats().cow_pages == 2);
    check(single->chunks == 99 && trace->outer.chunks == 1);
    for (const auto& layer : trace->layers)
        check(layer.softmax_ns <= layer.attention_ns);
    auto a = model.plan.create_context(), b = model.plan.create_context(),
         c = model.plan.create_context();
    equal(result->at(0), b.prefill({1, 2, 3, 9, 10, 11, 12, 13, 14}));
    equal(result->at(1), c.prefill({7}));
    equal(result->at(2), a.prefill({1, 2, 3, 4, 5}));
    alloc->countdown = 0;
    auto mixed = r.append_batch({{"c", {6, 5, 4, 3, 2}}, {"a", {7}, true}, {"b", {15}}});
    check(mixed && alloc->countdown == 0 &&
          trace->offsets == std::vector<std::size_t>({0, 5, 6, 7}));
    equal(mixed->at(0), c.append({6, 5, 4, 3, 2}));
    equal(mixed->at(1), a.decode(7));
    equal(mixed->at(2), b.append({15}, AppendMode::Prefill));
    auto decoded = r.append_decode_batch({{"a", 1}, {"c", 2}});
    check(decoded && alloc->countdown == 0 && trace->offsets.empty());
    equal(decoded->at(0), a.decode(1));
    equal(decoded->at(1), c.decode(2));
    alloc->countdown = -1;
    const auto stats = r.prefill_batch_stats();
    check(stats.prefill_batches == 1 && stats.mixed_batches == 1 && stats.prefill_tokens == 15 &&
          stats.decode_tokens == 1 && stats.fallbacks == 6);
    r.create("verify");
    check(r.reuse_prefix("verify", {1, 2, 3, 6}) == 3);
    rejects<std::invalid_argument>([&] { r.append("verify", {-1}); });
    check(single->chunks == 99);
    equal(r.append("verify", {6}), model.plan.create_context().prefill({1, 2, 3, 6}));
    check(single->chunks == 1 && trace->layers.size() == model.plan.kv_layout().layers);
    r.clear();
    check(!r.stats().kv_live_blocks && !r.stats().live_sequences);

    // A prepared transaction must match the entire suffix, including tokens
    // on later pages. Force a mismatch after the first shared tail was copied.
    {
        PagedDecoderPool pool({4, 16, 4}, model.plan.kv_layout(), 128, alloc);
        auto x = model.plan.create_context_with_kv(pool.create("x"));
        auto y = model.plan.create_context_with_kv(pool.create("y"));
        x.prefill(seed);
        pool.manager.fork_sequence("x", "y");
        check(y.restore_prefix() == 3);
        const auto blocks = pool.manager.sequence("x").blocks;
        pool.prepared = pool.manager.prepare_batch({{"x", {4, 5}}, {"y", {6, 7}}});
        check(pool.prepared.size() == 2);
        std::reverse(pool.prepared.begin(), pool.prepared.end());
        DecodeBatchWorkspace work;
        const TokenId suffix[]{4, 5, 6, 8};
        rejects<std::logic_error>([&] { work.prefill({{&x, suffix, 2}, {&y, suffix + 2, 2}}); });
        pool.prepared.clear();
        check(x.length() == 3 && y.length() == 3 && pool.manager.stats().kv_live_blocks == 1 &&
              pool.manager.sequence("x").blocks == blocks &&
              pool.manager.sequence("y").blocks == blocks && pool.cost_stats().cow_pages == 1);
    }

    // Cache lookup stays ordered. Once both branches are resident their
    // remaining suffixes can share a Prefill execution.
    Engine engine(std::move(runner), {2, 6, 3, 19});
    engine.submit({"base", seed, {1}});
    while (!engine.idle())
        check(engine.step() && !engine.failed());
    engine.poll_events();
    const auto hits = engine.runner().stats().prefix_reused_tokens;
    const std::vector<TokenId> left{1, 2, 3, 4, 5, 6, 7, 8}, right{1, 2, 3, 11, 12, 13, 14};
    engine.submit({"left", left, {1}});
    engine.submit({"right", right, {1}});
    while (!engine.idle())
        check(engine.step() && !engine.failed());
    auto events = engine.poll_events();
    check(events.size() == 2 && engine.runner().stats().prefix_reused_tokens == hits + 6 &&
          engine.runner().prefill_batch_stats().prefill_batches == stats.prefill_batches + 1);
    for (auto& event : events) {
        auto ref = model.plan.create_context().prefill(event.request_id == "left" ? left : right);
        auto* p = ref.data_f32();
        check(event.token_id == std::max_element(p, p + ref.numel()) - p);
    }
    engine.shutdown();
    check(!engine.runner().stats().kv_live_blocks);
}

void variable_batches(const MpfxDecoder& model) {
    auto scheduler = std::make_shared<ProjectionScheduler>(std::make_shared<ThreadPool>(4));
    auto alloc = std::make_shared<FailOnce>();
    auto runner = make_paged_quantized_cpu_runner(model, scheduler, {3, 128, 0}, alloc);
    auto serial = make_quantized_cpu_runner(model, scheduler);
    for (int i = 0; i < 16; ++i) {
        const auto id = std::to_string(i);
        std::vector<TokenId> prompt(1 + i % 9, i + 1);
        runner->create(id);
        serial->create(id);
        check(runner->append(id, prompt) == serial->append(id, prompt));
    }
    int step = 0;
    for (int size : {2, 4, 8, 16, 3, 7, 16}) {
        std::vector<DecodeInput> inputs;
        for (int j = 0; j < size; ++j)
            inputs.push_back({std::to_string((step + 15 - j) % 16), j + step});
        if (size == 8) {
            const auto before = runner->stats();
            alloc->countdown = 6;
            rejects<std::bad_alloc>([&] { runner->append_decode_batch(inputs); });
            check(before.kv_live_blocks == runner->stats().kv_live_blocks &&
                  before.forward_tokens == runner->stats().forward_tokens);
        }
        alloc->countdown = step >= 4 ? 0 : -1;
        auto rows = runner->append_decode_batch(inputs);
        check(rows && rows->size() == inputs.size());
        for (std::size_t j = 0; j < inputs.size(); ++j) {
            const auto ref = serial->append(inputs[j].id, {inputs[j].token});
            const auto& row = rows->at(j);
            check(row.size() == ref.size() &&
                  !std::memcmp(row.data(), ref.data(), row.size() * sizeof(float)));
        }
        ++step;
    }
    runner->clear();
    check(!runner->stats().kv_live_blocks && !runner->decode_batch_stats().fallbacks);
}

void parallel_prefill(const MpfxDecoder& model) {
    auto threads = std::make_shared<ThreadPool>(4);
    std::vector<TokenId> seed(191), left(40), right(9);
    for (std::size_t i = 0; i < seed.size(); ++i)
        seed[i] = (i * 17) % 101;
    for (std::size_t i = 0; i < left.size(); ++i)
        left[i] = static_cast<TokenId>(i) + 1;
    for (std::size_t i = 0; i < right.size(); ++i)
        right[i] = 91 - static_cast<TokenId>(i);
    // Compare one large Dense append against token-by-token evaluation.
    // A future key leaking into any earlier query changes the second layer.
    {
        auto a = model.plan.create_context();
        auto b = model.plan.create_context();
        auto x = model.plan.create_context();
        auto y = model.plan.create_context();
        a.set_thread_pool(threads);
        b.set_thread_pool(threads);
        DecodeBatchWorkspace work;
        DecodeBatchProfile trace;
        for (std::size_t n : {2u, 40u}) {
            const auto* out =
                work.prefill({{&a, left.data(), n}, {&b, right.data(), right.size()}}, &trace);
            check(trace.layers.front().attention_threads == (n == 2 ? 1u : 4u));
            for (const auto& layer : trace.layers)
                check(layer.joint_groups == 2);
            for (std::size_t i = 0; i < n; ++i) {
                auto row = x.append({left[i]}, AppendMode::Prefill);
                if (i + 1 == n)
                    check(!std::memcmp(out, row.data(), row.size_bytes()));
            }
            auto ref = y.append(right, AppendMode::Prefill);
            check(!std::memcmp(out + 128, ref.data(), ref.size_bytes()));
        }
    }
    for (auto mode : {PagedAttentionMode::Segmented, PagedAttentionMode::Gather}) {
        auto alloc = std::make_shared<FailOnce>();
        PagedDecoderPool pages({16, 96, 24}, model.plan.kv_layout(), 128, alloc, mode);
        auto& manager = pages.manager;
        auto a = model.plan.create_context_with_kv(pages.create("a"), alloc);
        auto b = model.plan.create_context_with_kv(pages.create("b"), alloc);
        auto x = model.plan.create_context();
        auto y = model.plan.create_context();
        a.set_thread_pool(threads);
        b.set_thread_pool(threads);
        DecodeBatchWorkspace work;
        DecodeBatchProfile trace;
        auto run =
            [&](const std::vector<TokenId>& l, const std::vector<TokenId>& r, bool parallel) {
                pages.prepared = manager.prepare_batch({{"b", r}, {"a", l}});
                check(pages.prepared.size() == 2);
                std::reverse(pages.prepared.begin(), pages.prepared.end());
                return work.prefill(
                    {{&b, r.data(), r.size()}, {&a, l.data(), l.size()}}, &trace, parallel);
            };
        // Warm the packed tensors without allocating the parallel score lanes.
        run(left, right, false);
        check(trace.layers.size() == 2 && trace.layers.front().attention_threads == 1);
        a.reset();
        b.reset();
        a.prefill(seed);
        x.prefill(seed);
        y.prefill(seed);
        manager.cache_prefix("a");
        manager.fork_sequence("a", "b");
        check(b.restore_prefix() == seed.size());
        const bool native = mode == PagedAttentionMode::Segmented;
        if (native) {
            const auto blocks = manager.sequence("a").blocks;
            const auto live = manager.stats().kv_live_blocks;
            trace.outer.chunks = 99;
            alloc->countdown = 0;
            rejects<std::bad_alloc>([&] { run(left, right, true); });
            check(a.length() == seed.size() && b.length() == seed.size() &&
                  trace.outer.chunks == 99 && manager.sequence("a").blocks == blocks &&
                  manager.sequence("b").blocks == blocks && pages.prepared.empty() &&
                  pages.cost_stats().cow_pages == 2 && manager.stats().kv_live_blocks == live);
        }
        auto verify =
            [&](const std::vector<TokenId>& l, const std::vector<TokenId>& r, bool threaded) {
                const auto* out = run(l, r, true);
                const auto ar = x.append(l, AppendMode::Prefill);
                const auto br = y.append(r, AppendMode::Prefill);
                check(!std::memcmp(out, br.data(), br.size_bytes()) &&
                      !std::memcmp(out + 128, ar.data(), ar.size_bytes()));
                for (const auto& layer : trace.layers)
                    check(layer.attention_threads == (threaded ? 4u : 1u) &&
                          layer.softmax_ns <= layer.attention_ns);
            };
        // First claim whole GQA groups across page boundaries. Then split
        // three queries across four workers with different absolute positions.
        verify(left, right, native);
        if (native)
            alloc->countdown = 0;
        verify({7}, {8, 9}, native);
        alloc->countdown = -1;
        a.enable_parallel_attention(false);
        verify({13, 14}, {12}, false);
        auto next = a.decode(23);
        auto ref = x.decode(23);
        check(!std::memcmp(next.data(), ref.data(), ref.size_bytes()));
        a.reset();
        b.reset();
        manager.clear_prefix_cache();
        check(!manager.stats().kv_live_blocks);
    }
}

void prefill_operator_equivalence(const MpfxDecoder& model) {
    auto pool = std::make_shared<ThreadPool>(4);
    auto scheduler = std::make_shared<ProjectionScheduler>(pool);
    // create() reserves ceil(320/7) pages per request, plus cache capacity.
    const KvCacheConfig config{7, 192, 32};
    auto base = make_paged_quantized_cpu_runner(
        model, scheduler, config, tinyinfer::default_allocator(), {}, {}, true, false);
    auto fast = make_paged_quantized_cpu_runner(
        model, scheduler, config, tinyinfer::default_allocator(), {}, {}, true, true);
    std::vector<TokenId> seed(137);
    for (int i = 0; i < 137; ++i)
        seed[i] = (i * 5 + 1) % 113;
    for (auto* runner : {base.get(), fast.get()}) {
        runner->create("seed");
        runner->append("seed", seed);
        runner->cache_prefix("seed");
        runner->release("seed");
        auto prompt = seed;
        prompt.push_back(43);
        for (const auto* id : {"long", "fork"}) {
            runner->create(id);
            check(runner->reuse_prefix(id, prompt) == seed.size());
        }
        runner->create("short");
    }
    auto compare = [&](const std::vector<BatchInput>& inputs) {
        auto old = base->append_batch(inputs);
        auto now = fast->append_batch(inputs);
        check(old && now && now->size() == inputs.size() && old->size() == now->size());
        for (std::size_t i = 0; i < now->size(); ++i)
            check(old->at(i).size() == 128 &&
                  !std::memcmp(old->at(i).data(), now->at(i).data(), 128 * sizeof(float)));
    };
    // Share absolute positions, then switch to sparse histories with both
    // COW and page splits. Reorder the rows and reuse scratch after Decode.
    compare({{"fork", {1, 2, 3, 4, 5}}, {"long", {43, 44, 45, 46, 47, 48, 49, 50}}});
    check(fast->cost_stats().cow_pages == 2);
    compare({{"short", {9, 8, 7, 6, 5, 4, 3, 2, 1}}, {"long", {33}, true}, {"fork", {55, 54}}});
    for (auto* runner : {base.get(), fast.get()})
        check(bool(runner->append_decode_batch({{"short", 1}, {"fork", 2}, {"long", 3}})));
    compare({{"long", {6, 7}}, {"short", {11, 12, 13}}, {"fork", {27}, true}});
    for (auto* runner : {base.get(), fast.get()}) {
        runner->clear();
        check(!runner->stats().kv_live_blocks);
    }
}

void parallel_attention() {
    // Two query heads share one KV head. A 255-token prefix ends on a
    // partial page and exposes enough work to parallelize even one row.
    mpfx_test::fixture(path, true, 1.f, true, true, 128, 320);
    auto model = load_mpfx_decoder(path, 320, WeightLayout::Int8Panel64, {64, false});
    model.plan.preinterleave_w8a8();
    auto threads = std::make_shared<ThreadPool>(4);
    auto alloc = std::make_shared<FailOnce>();
    parallel_prefill(model);
    prefill_operator_equivalence(model);
    std::vector<TokenId> prompt(255);
    for (int i = 0; i < 255; ++i)
        prompt[i] = (i * 11) % 107;
    for (auto mode : {PagedAttentionMode::Segmented, PagedAttentionMode::Gather}) {
        PagedDecoderPool pages({16, 96, 24}, model.plan.kv_layout(), 128, alloc, mode);
        auto& manager = pages.manager;
        auto a = model.plan.create_context_with_kv(pages.create("a"), alloc);
        auto b = model.plan.create_context_with_kv(pages.create("b"), alloc);
        auto x = model.plan.create_context();
        auto y = model.plan.create_context();
        a.set_thread_pool(threads);
        b.set_thread_pool(threads);
        DecodeBatchWorkspace work;
        DecodeBatchProfile trace;
        a.prefill({1});
        b.prefill({2});
        auto prepare = [&](const std::vector<DecodeInput>& inputs) {
            pages.prepared = manager.prepare_decode_batch(inputs);
            check(pages.prepared.size() == inputs.size());
            std::reverse(pages.prepared.begin(), pages.prepared.end());
        };
        prepare({{"a", 3}, {"b", 4}});
        work.decode({{&a, 3}, {&b, 4}}, &trace);
        check(trace.layers.size() == 2 && trace.layers[0].attention_threads == 1);
        prepare({{"b", 6}, {"a", 5}});
        alloc->countdown = 0;
        work.decode({{&b, 6}, {&a, 5}}, &trace);
        check(alloc->countdown == 0 && trace.layers[0].attention_threads == 1);
        alloc->countdown = -1;
        a.reset();
        b.reset();
        a.prefill(prompt);
        x.prefill(prompt);
        y.prefill(prompt);
        manager.cache_prefix("a");
        manager.fork_sequence("a", "b");
        check(b.restore_prefix() == 255);
        b.enable_parallel_attention(false);
        rejects<std::invalid_argument>([&] { work.decode({{&a, 1}, {&b, 2}}); });
        b.enable_parallel_attention();
        const bool native = mode == PagedAttentionMode::Segmented;
        if (native) {
            // The batch tensors are warm, lane scratch has not yet been allocated.
            // Both tail copies have been staged when that allocation fails.
            const auto before = manager.sequence("a").blocks;
            const auto live = manager.stats().kv_live_blocks;
            prepare({{"a", 5}, {"b", 7}});
            trace.outer.chunks = 99;
            alloc->countdown = 0;
            rejects<std::bad_alloc>([&] { work.decode({{&a, 5}, {&b, 7}}, &trace); });
            check(a.length() == 255 && b.length() == 255 && trace.outer.chunks == 99 &&
                  manager.sequence("a").blocks == before &&
                  manager.sequence("b").blocks == before &&
                  manager.stats().kv_live_blocks == live && pages.cost_stats().cow_pages == 2);
        }
        prepare({{"b", 11}, {"a", 8}});
        const auto* out = work.decode({{&b, 11}, {&a, 8}}, &trace);
        auto expected_b = y.decode(11);
        auto expected_a = x.decode(8);
        check(!std::memcmp(out, expected_b.data(), expected_b.size_bytes()) &&
              !std::memcmp(out + 128, expected_a.data(), expected_a.size_bytes()));
        for (const auto& layer : trace.layers)
            check(layer.attention_threads == (native ? 4u : 1u) &&
                  layer.softmax_ns <= layer.attention_ns);
        DecodeProfile single;
        auto next = a.decode(17, &single);
        const auto ref = x.decode(17);
        check(single.attention_threads == (native ? 2u : 1u) &&
              !std::memcmp(next.data(), ref.data(), ref.size_bytes()));
        // Different lengths and page offsets, then reuse the larger scratch.
        for (int step = 0; step < 3; ++step) {
            if (step)
                alloc->countdown = 0;
            prepare({{"a", 20 + step}, {"b", 31 + step}});
            out = work.decode({{&a, 20 + step}, {&b, 31 + step}}, &trace);
            alloc->countdown = -1;
            auto ar = x.decode(20 + step);
            auto br = y.decode(31 + step);
            check(!std::memcmp(out, ar.data(), ar.size_bytes()) &&
                  !std::memcmp(out + 128, br.data(), br.size_bytes()));
        }
        a.reset();
        b.reset();
        manager.clear_prefix_cache();
        check(!manager.stats().kv_live_blocks);
    }

    // Eight rows x two query heads exercise whole-head work sharing. Start
    // from the same partial tail and then cross a page boundary independently.
    auto pool = std::make_shared<ThreadPool>(
        4, ThreadPolicy::Fixed, CoreAffinity::Unbound, 8, SpinPolicy::LoadAware);
    auto trace = std::make_shared<DecodeBatchProfile>();
    auto runner = make_paged_quantized_cpu_runner(
        model, std::make_shared<ProjectionScheduler>(pool), {16, 192, 24}, alloc, trace);
    runner->create("seed");
    runner->append("seed", prompt);
    runner->cache_prefix("seed");
    runner->release("seed");
    std::vector<DecodeInput> items;
    std::vector<std::unique_ptr<DecodeContext>> refs;
    for (int i = 0; i < 8; ++i) {
        const auto id = std::to_string(i);
        runner->create(id);
        auto full = prompt;
        full.push_back(i);
        check(runner->reuse_prefix(id, full) == 255);
        refs.emplace_back(new DecodeContext(model.plan.create_context()));
        refs.back()->prefill(prompt);
        items.push_back({id, i});
    }
    for (int step = 0; step < 3; ++step) {
        auto logits = runner->append_decode_batch(items);
        check(logits && logits->size() == 8 && trace->layers.front().attention_threads == 4);
        for (int i = 0; i < 8; ++i) {
            auto ref = refs[i]->decode(items[i].token++);
            check(!std::memcmp(logits->at(i).data(), ref.data(), ref.size_bytes()));
        }
    }
    check(runner->cost_stats().cow_pages > 0);
    runner->clear();
    check(!runner->stats().kv_live_blocks);
}

void segmented_attention() {
    mpfx_test::fixture(path, true, 1.f, true, true, 128, 19);
    auto model = load_mpfx_decoder(path, 19, WeightLayout::Int8Panel64, {64, false});
    model.plan.preinterleave_w8a8();
    decode_batches(model);
    variable_batches(model);
    ordered_prefill(model);
    ragged_prefill(model);
    prefix_sharing(model);
    const std::vector<TokenId> ids{
        4, 16, 7, 8, 2, 10, 11, 3, 0, 24, 25, 18, 15, 6, 41, 23, 21, 29, 1};
    auto dense = model.plan.create_context();
    std::vector<tinyinfer::Tensor> expected;
    expected.push_back(dense.prefill({ids[0]}));
    for (std::size_t i = 1; i < ids.size(); ++i)
        expected.push_back(dense.decode(ids[i]));
    for (int page : {1, 3, 8, 32}) {
        for (auto mode : {PagedAttentionMode::Gather, PagedAttentionMode::Segmented}) {
            auto allocator = std::make_shared<FailOnce>();
            if (mode == PagedAttentionMode::Segmented)
                allocator->countdown = 2;
            PagedDecoderPool pool(
                {page, 24, 0}, model.plan.kv_layout(), model.config.vocabulary, allocator, mode);
            if (mode == PagedAttentionMode::Segmented)
                check(allocator->countdown == 0 && pool.segment_bytes() > 0);
            allocator->countdown = -1;
            auto ctx = model.plan.create_context_with_kv(pool.create("test"), allocator, 5);
            auto other = model.plan.create_context_with_kv(pool.create("other"));
            const auto verify = [&](const tinyinfer::Tensor& row, std::size_t n) {
                check(ctx.length() == n && row.shape() == expected[n - 1].shape() &&
                      !std::memcmp(row.data(), expected[n - 1].data(), row.size_bytes()));
            };
            verify(ctx.prefill({ids[0]}), 1);
            other.prefill({12, 13, 14}); // force a gap between logical pages
            for (std::size_t i = 1; i < ids.size(); ++i)
                verify(ctx.decode(ids[i]), i + 1);
            ctx.reset();
            // Different offsets exercise the causal mask inside a multi-row chunk.
            for (int offset = 1; offset <= 5; ++offset) {
                ctx.reset();
                verify(ctx.prefill({ids.begin(), ids.begin() + offset}), offset);
                for (int start = offset; start < 19; start += 5) {
                    const int end = std::min(start + 5, 19);
                    verify(ctx.append({ids.begin() + start, ids.begin() + end}), end);
                }
            }
        }
    }
}

void run() {
    mpfx_test::fixture(path, true, 1.f, true, true);
    auto model = load_mpfx_decoder(path, 3, WeightLayout::Int8Panel64, {64, false});
    auto pool = std::make_shared<ThreadPool>(3);
    auto schedule = std::make_shared<ProjectionScheduler>(pool);
    rejects<std::invalid_argument>([&] { make_quantized_cpu_runner(model, schedule); });
    model.plan.preinterleave_w8a8();
    capacity(model, schedule);
    paged(model, schedule);
    rejects<std::invalid_argument>([&] { make_quantized_cpu_runner(model, nullptr); });
    auto bad = model;
    ++bad.config.vocabulary;
    rejects<std::invalid_argument>([&] { make_quantized_cpu_runner(bad, schedule); });
    const auto kv = model.plan.dense_kv_bytes();
    auto runner = make_quantized_cpu_runner(model, schedule);
    auto a = model.plan.create_context();
    auto b = model.plan.create_context();
    check(runner->context_limit() == 3 && runner->config().context == 4);
    rejects<std::invalid_argument>([&] { runner->create(""); });
    pool->begin_dispatch_profile();
    runner->create("a");
    runner->create("b");
    check(!pool->end_dispatch_profile().submissions); // no recalibration
    rejects<std::invalid_argument>([&] { runner->create("a"); });
    rejects<std::invalid_argument>([&] { runner->append("x", {1}); });
    check(runner->stats().live_sequences == 2 && runner->stats().live_kv_bytes == 2 * kv);
    check(runner->supports_packed_prefill() && !runner->reuse_prefix("a", {1, 2}));
    rejects<std::logic_error>([&] { runner->fork_sequence("a", "b"); });
    using P = SchedulePhase;
    rejects<std::logic_error>([&] { runner->append_scheduled("a", {1}, P::Decode); });
    equal(runner->append("a", {1}), a.prefill({1}));
    equal(runner->append("b", {8, 9}), b.prefill({8, 9}));
    check(!runner->append_generation_batch({{"a", {5, 6}, true}, {"b", {1}, false}}));
    rejects<std::invalid_argument>([&] { runner->append_scheduled("a", {2, 3}, P::Decode); });
    rejects<std::invalid_argument>([&] { runner->append("a", {2, 128}); });
    rejects<std::length_error>([&] { runner->append("b", {2, 3}); });
    check(runner->stats().forward_tokens == 3);
    equal(std::get<std::vector<float>>(runner->append_scheduled("a", {2, 3}, P::Prefill)),
          a.append({2, 3}));
    equal(std::get<std::vector<float>>(runner->append_scheduled("b", {4}, P::Decode)), b.decode(4));
    runner->release("b");
    rejects<std::invalid_argument>([&] { runner->release("b"); });
    check(runner->stats().kv_reserved_bytes == kv);
    runner->create("b");
    b.reset();
    equal(runner->append("b", {7}), b.prefill({7}));
    runner->clear();
    runner->clear();
    auto stats = runner->stats();
    check(!stats.live_sequences && !stats.live_kv_bytes && !stats.kv_reserved_bytes &&
          stats.forward_tokens == 7 && stats.peak_kv_bytes == 2 * kv);
    rejects<std::invalid_argument>([&] { runner->append("a", {1}); });
    rejects<std::invalid_argument>(
        [&] { Engine invalid(make_quantized_cpu_runner(model, schedule), {2, 2, 1, 4}); });
    Engine engine(std::move(runner), {2, 2, 1, 3});
    engine.submit({"first", {1, 2}, {1}});
    engine.submit({"cancel", {3}, {2}});
    engine.step();
    engine.cancel("cancel");
    while (!engine.idle())
        engine.step();
    check(!engine.failed() && !engine.runner().stats().live_sequences);
    const auto events = engine.poll_events();
    a.reset();
    const auto expected = a.prefill({1, 2});
    const float* p = expected.data<float>();
    check(std::any_of(events.begin(), events.end(), [&](const auto& e) {
        return e.request_id == "first" && e.finish_reason == FinishReason::Length &&
               e.token_id == std::max_element(p, p + expected.numel()) - p;
    }));
    check(std::any_of(events.begin(), events.end(), [](const auto& e) {
        return e.request_id == "cancel" && e.finish_reason == FinishReason::Cancelled;
    }));
}
} // namespace

int main() try {
    run();
    segmented_attention();
    parallel_attention();
    std::remove(path);
    return 0;
} catch (const std::exception& e) {
    std::remove(path);
    std::cerr << e.what() << '\n';
    return 1;
}
