#include "miniprefix/scheduler.h"
#include <cassert>
#include <iostream>
#include <stdexcept>
using namespace miniprefix;
namespace {
void policy_traces() {
    Scheduler scheduler({4, 5, 3});
    assert(scheduler.admission_count(0, 8) == 4);
    assert(scheduler.admission_count(3, 8) == 1);
    assert(scheduler.admission_count(4, 8) == 0);
    assert(scheduler.admission_count(5, 8) == 0);
    assert(scheduler.admission_count(1, 0) == 0);
    auto plan = scheduler.plan({SchedulePhase::Prefill,
                                SchedulePhase::Decode,
                                SchedulePhase::Prefill,
                                SchedulePhase::Decode});
    const std::vector<std::size_t> indices = {1, 3, 0, 2};
    const std::vector<std::size_t> counts = {1, 1, 3, 0};
    for (std::size_t i = 0; i < indices.size(); ++i) {
        assert(plan.order()[i].active_index == indices[i]);
        assert(plan.take_input(plan.order()[i].phase, 10) == counts[i]);
    }
    assert(!plan.has_budget());
    auto fresh = scheduler.plan({SchedulePhase::Prefill, SchedulePhase::Prefill});
    assert(fresh.take_input(SchedulePhase::Prefill, 1) == 1);
    assert(fresh.take_input(SchedulePhase::Prefill, 9) == 3);
    assert(fresh.has_budget()); // unused budget does not revisit a candidate
    assert(scheduler.plan({}).order().empty());
    bool rejected = false;
    try {
        fresh.take_input(SchedulePhase::Prefill, 0);
    } catch (const std::invalid_argument&) {
        rejected = true;
    }
    assert(rejected);
}
void adaptive_budget() {
    using P = SchedulePhase;
    Scheduler s({4, 96, 64, 35000});
    const std::vector<P> mixed{P::Prefill, P::Decode, P::Prefill};
    auto plan = s.plan(mixed);
    assert(plan.take_input(P::Decode, 0) == 1);
    auto probe = plan;
    // Short restored suffix returns nine of its ten rows to the next prompt.
    assert(probe.take_input(P::Prefill, 1) == 1 && probe.take_input(P::Prefill, 70) == 19);
    assert(!probe.has_budget());
    assert(plan.take_input(P::Prefill, 70) == 10 && plan.take_input(P::Prefill, 70) == 10);
    const auto decode = s.costs().decode_us(1);
    assert(s.costs().decode_us(0) == 0 && s.costs().decode_us(4) > decode);
    s.observe(0, 0, 200);
    s.observe(1, 0, -100);
    s.observe(1, 1, 1e9);
    assert(s.costs().decode_us(1) == decode && s.costs().prefill_token_us() == 1000);
    s.observe(1, 0, 35000);
    assert(s.costs().decode_us(1) == 20000);
    s.observe(1, 10, 40000);
    assert(s.costs().prefill_token_us() == 1250);
    auto next = s.plan(mixed);
    assert(next.take_input(P::Decode, 0) == 1);
    assert(next.take_input(P::Prefill, 20) == 6);
    s.observe(0, 10, 1e25);
    assert(s.costs().prefill_token_us() < 2500);
    Scheduler overloaded({4, 8, 8, 1});
    auto floor = overloaded.plan(mixed);
    assert(floor.take_input(P::Decode, 0) == 1);
    assert(floor.take_input(P::Prefill, 8) == 1 && floor.take_input(P::Prefill, 8) == 1);
    assert(!floor.has_budget());
    auto pure = overloaded.plan({P::Prefill, P::Prefill});
    assert(pure.take_input(P::Prefill, 8) == 4 && pure.take_input(P::Prefill, 8) == 4);
    Scheduler tight({4, 2, 8, 1});
    for (std::size_t turn = 0; turn < 3; ++turn) {
        auto p = tight.plan({P::Decode, P::Prefill, P::Prefill, P::Prefill}, turn);
        assert(p.order()[1].active_index == 1 + turn);
        assert(p.take_input(P::Decode, 0) == 1 && p.take_input(P::Prefill, 8) == 1 &&
               !p.has_budget());
        auto d = tight.plan({P::Decode, P::Decode, P::Decode}, turn);
        assert(d.order().front().active_index == turn);
    }
}
void joint_latency() {
    using P = SchedulePhase;
    const std::vector<P> mixed{P::Prefill, P::Decode, P::Prefill};
    Scheduler s({3, 128, 100, 40000, true});
    auto grants = [&](double wait) {
        auto plan = s.plan(mixed, 0, {wait, 0, 0});
        assert(plan.order()[0].active_index == 1 && plan.order()[1].active_index == 0);
        assert(plan.take_input(P::Decode, 0) == 1);
        auto copy = plan;
        const auto a = plan.take_input(P::Prefill, 100);
        const auto b = plan.take_input(P::Prefill, 100);
        assert(copy.take_input(P::Prefill, 1) == 1);
        assert(copy.take_input(P::Prefill, 100) == a + b - 1);
        return std::make_pair(a, b);
    };
    auto fresh = grants(0), aged = grants(160000);
    assert(fresh.first + fresh.second == 25 && aged.first > 2 * aged.second);
    assert(aged.first + aged.second > 25 && grants(1e9) == aged);
    // A short mixed sample only changes pressure, not the cost estimates.
    s.observe(1, 2, 80000);
    auto slow = grants(0);
    assert(slow.first + slow.second < 25);
    for (int i = 0; i < 12; ++i)
        s.observe(1, 2, 10000);
    auto recovered = grants(0);
    assert(recovered.first + recovered.second > slow.first + slow.second);
    bool invalid = false;
    try {
        s.plan(mixed, 0, {1});
    } catch (const std::invalid_argument&) {
        invalid = true;
    }
    assert(invalid);
    invalid = false;
    try {
        Scheduler bad({2, 2, 2, 0, true});
    } catch (const std::invalid_argument&) {
        invalid = true;
    }
    assert(invalid);
    // At a hard cap of one, both prompts and both streams must progress.
    Scheduler tiny({4, 1, 1, 100, true});
    int calls[4] = {};
    for (int i = 0; i < 16; ++i) {
        auto plan = tiny.plan({P::Decode, P::Prefill, P::Decode, P::Prefill}, i, {0, 400, 0, 400});
        auto row = plan.order().front();
        ++calls[row.active_index];
        assert(plan.take_input(row.phase, 10) == 1 && !plan.has_budget());
    }
    assert(calls[0] == 6 && calls[2] == 6 && calls[1] == 2 && calls[3] == 2);
}
void load_partitions() {
    using P = SchedulePhase;
    using R = ScheduleReason;
    using M = SchedulePolicy;
    const std::vector<P> mixed{P::Decode, P::Prefill};
    Scheduler defaults({});
    assert(defaults.plan(mixed).policy() == M::Fixed);
    Scheduler s({8, 128, 96, 40000, false, true});
    assert(s.plan({P::Prefill}).policy() == M::Fixed);
    assert(s.plan(mixed).policy() == M::Joint);
    assert(s.plan(mixed, 0, {}, 1).policy() == M::Dynamic);
    assert(s.plan({P::Decode, P::Decode}).reason() == R::Busy);
    assert(s.plan(std::vector<P>(6, P::Prefill)).reason() == R::Busy);
    s.observe(1, 2, 60000);
    for (int step = 0; step < 4; ++step) {
        assert(s.plan(mixed).reason() == R::Pressure);
        s.observe(1, 2, 10000);
    }
    for (int i = 0; i < 4; ++i)
        s.observe(1, 2, 10000);
    assert(s.plan(mixed).reason() == R::Light);
    Scheduler tiny({8, 1, 1, 40000, false, true});
    tiny.observe(1, 2, 100000);
    auto reserved = tiny.plan(mixed, 3, {0, 200000}, 1);
    assert(reserved.reason() == R::Service && reserved.order().front().phase == P::Prefill);
    bool rejected = false;
    try {
        Scheduler invalid({8, 1, 1, 40000, true, true});
    } catch (const std::invalid_argument&) {
        rejected = true;
    }
    assert(rejected);
    // All three prompts exceed the old clipping threshold. A common
    // queue delay should not change their allocation.
    Scheduler joint({8, 96, 96, 40000, true});
    auto shares = [&](double base) {
        auto p = joint.plan(
            {P::Prefill, P::Prefill, P::Prefill}, 0, {base + 2000000, base + 1000000, base});
        std::vector<std::size_t> result;
        for (int i = 0; i < 3; ++i)
            result.push_back(p.take_input(P::Prefill, 96));
        return result;
    };
    auto counts = shares(1000000);
    assert(counts == shares(5000000) && counts[0] > counts[1] && counts[1] > counts[2]);
    assert(counts[0] + counts[1] + counts[2] == 96);
}
void joint_budget_bounds() {
    using P = SchedulePhase;
    for (int d = 0; d <= 4; ++d)
        for (int n = 1; n <= 4; ++n) {
            std::vector<P> phases(d, P::Decode);
            phases.insert(phases.end(), n, P::Prefill);
            std::vector<double> waits(d + n);
            for (int j = 0; j < n; ++j)
                waits[d + j] = j * 50000;
            for (bool automatic : {false, true})
                for (int cap = 1; cap <= 12; ++cap)
                    for (int turn = 0; turn < 8; ++turn) {
                        Scheduler s({8, cap, 3, 30000, !automatic, automatic});
                        auto plan = s.plan(phases, turn, waits);
                        auto probe = plan;
                        std::vector<int> seen(d + n);
                        std::size_t used = 0;
                        for (auto row : plan.order()) {
                            if (!plan.has_budget())
                                break;
                            assert(++seen.at(row.active_index) == 1);
                            auto suffix = row.active_index % 2 ? 1u : 10u;
                            auto count = plan.take_input(row.phase, suffix);
                            assert(count == probe.take_input(row.phase, suffix));
                            assert(count && count <= suffix && count <= 3);
                            if (row.phase == P::Decode)
                                assert(count == 1);
                            used += count;
                        }
                        assert(used && used <= std::size_t(cap));
                        if (cap >= d + n)
                            for (int visits : seen)
                                assert(visits == 1);
                    }
        }
}
void legacy_policy_equivalence() {
    // Independent reference: original Engine's two passes and budget arithmetic.
    // Enumerate phase mixtures, including budgets smaller than decoder count.
    for (int size = 0; size <= 5; ++size)
        for (int mask = 0; mask < (1 << size); ++mask)
            for (int budget : {1, 2, 5, 12})
                for (int chunk : {1, 3, 8}) {
                    Scheduler scheduler({5, budget, chunk});
                    std::vector<SchedulePhase> phases;
                    for (int i = 0; i < size; ++i)
                        phases.push_back(mask & (1 << i) ? SchedulePhase::Decode
                                                         : SchedulePhase::Prefill);
                    std::vector<std::size_t> expected;
                    for (int i = 0; i < size; ++i)
                        if (mask & (1 << i))
                            expected.push_back(i);
                    for (int i = 0; i < size; ++i)
                        if (!(mask & (1 << i)))
                            expected.push_back(i);
                    auto plan = scheduler.plan(phases);
                    int remaining = budget;
                    assert(plan.order().size() == expected.size());
                    for (std::size_t j = 0; j < expected.size(); ++j) {
                        const auto index = expected[j];
                        const auto work = plan.order()[j];
                        assert(work.active_index == index && work.phase == phases[index]);
                        assert(plan.has_budget() == (remaining > 0));
                        if (!remaining)
                            break;
                        const int suffix = int(index) * 2 + 1;
                        int count = 1;
                        if (phases[index] == SchedulePhase::Prefill) {
                            count = suffix;
                            if (count > chunk)
                                count = chunk;
                            if (count > remaining)
                                count = remaining;
                        }
                        assert(plan.take_input(work.phase, suffix) == std::size_t(count));
                        remaining -= count;
                    }
                }
    for (auto config :
         {SchedulerConfig{0, 1, 1}, SchedulerConfig{1, 0, 1}, SchedulerConfig{1, 1, 0}}) {
        bool rejected = false;
        try {
            Scheduler scheduler(config);
        } catch (const std::invalid_argument&) {
            rejected = true;
        }
        assert(rejected);
    }
}
} // namespace
int main() {
    load_partitions();
    joint_budget_bounds();
    joint_latency();
    adaptive_budget();
    policy_traces();
    legacy_policy_equivalence();
    std::cout << "scheduler policy traces passed\n";
}
