#include "miniprefix/engine.h"
#include "sampling.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <exception>

namespace miniprefix {
namespace {
SchedulerConfig scheduler_config(const EngineConfig& config) {
    if (config.max_batch_size < 1 || config.token_budget < 1 || config.prefill_chunk < 1)
        throw std::invalid_argument("invalid engine configuration");
    return {config.max_batch_size,
            config.token_budget,
            config.prefill_chunk,
            config.decode_target_us,
            config.joint_latency,
            config.auto_latency};
}
} // namespace
Engine::Engine(std::unique_ptr<ModelRunner> runner, EngineConfig config, Now now)
    : runner_(std::move(runner)), config_(config), scheduler_(scheduler_config(config)),
      now_(std::move(now)) {
    if (!runner_ || !now_ || !config.max_waiting_requests || !config.max_event_slots ||
        config.max_batch_size < 1 || config.token_budget < 1 || config.prefill_chunk < 1 ||
        config.context < 1 || config.context > runner_->config().context ||
        config.context > runner_->context_limit())
        throw std::invalid_argument("invalid engine configuration");
}
Engine::~Engine() {
    try {
        shutdown();
    } catch (...) {
    }
}
void Engine::submit(Request request) {
    if (failed_)
        throw std::runtime_error("engine failed; create a new engine");
    const auto now = now_();
    prune_history(now);
    const auto& options = request.generation;
    if (!(options.temperature >= 0 && options.temperature <= 2 && options.top_p >= 0 &&
          options.top_p <= 1))
        throw std::invalid_argument("invalid temperature or top_p");
    if (request.id.empty() || seen_.count(request.id) || request.prompt_token_ids.empty() ||
        request.generation.max_new_tokens < 1 ||
        request.prompt_token_ids.size() + std::uint64_t(request.generation.max_new_tokens) >
            std::uint64_t(config_.context))
        throw std::invalid_argument("invalid request, duplicate ID or context overflow");
    for (auto t : request.prompt_token_ids)
        if (t < 0 || t >= runner_->config().vocabulary)
            throw std::invalid_argument("invalid prompt token");
    if (request.generation.eos_token_id &&
        (*request.generation.eos_token_id < 0 ||
         *request.generation.eos_token_id >= runner_->config().vocabulary))
        throw std::invalid_argument("invalid EOS");
    const auto slots = std::size_t(request.generation.max_new_tokens) + 1;
    if (waiting_.size() >= config_.max_waiting_requests)
        throw QueueFullError("waiting queue full");
    if (slots > config_.max_event_slots - event_slots_)
        throw QueueFullError("event capacity exhausted; poll events or reduce output budget");
    State state;
    state.submitted = now;
    if (request.timeout_ms)
        state.deadline = now + std::chrono::milliseconds(request.timeout_ms);
    state.request = std::move(request);
    const auto inserted = seen_.insert(state.request.id);
    try {
        waiting_.push_back(std::move(state));
    } catch (...) {
        seen_.erase(inserted.first);
        throw;
    }
    event_slots_ += slots;
}
void Engine::terminal(State& state,
                      FinishReason reason,
                      std::optional<TokenId> token,
                      const std::string& error,
                      TerminalCleanup cleanup) {
    if (state.finished)
        return;
    // Normal completion/cancellation releases its lease first. Fatal failure
    // delegates cleanup to the runner, even if clear failed; never force per-ID release.
    if (state.resident && cleanup == TerminalCleanup::ReleaseSequence)
        runner_->release(state.request.id);
    runner_->release_reservation(state.request.id);
    state.resident = false;
    events_.push_back({state.request.id, token, reason, error});
    ++state.emitted_events;
    event_slots_ -= std::size_t(state.request.generation.max_new_tokens) + 1 - state.emitted_events;
    state.finished = true;
}
void Engine::remove_finished(bool include_waiting) {
    const auto finished = [](const State& state) { return state.finished; };
    active_.erase(std::remove_if(active_.begin(), active_.end(), finished), active_.end());
    if (include_waiting)
        waiting_.erase(std::remove_if(waiting_.begin(), waiting_.end(), finished), waiting_.end());
}
void Engine::restore_prefix(State& state) {
    auto& request = state.request;
    runner_->create(request.id);
    state.resident = true;
    const auto reused = runner_->reuse_prefix(request.id, request.prompt_token_ids);
    // No cached logits are returned by ModelRunner: at least one prompt token
    // must remain. Reject a broken runner contract before forming a suffix or
    // executing an empty append. A reusable prefix may end inside a page.
    const auto stats = runner_->stats();
    prefix_cache_enabled_ = stats.prefix_cache_capacity != 0;
    const auto block_tokens = stats.kv_block_tokens;
    if (reused >= request.prompt_token_ids.size() || (reused && !block_tokens))
        throw std::runtime_error("invalid reusable prefix range");
    state.kv_block_tokens = block_tokens;
    state.prefilled = reused;
    step_stats_.prefix_reused_tokens += reused;
}
void Engine::set_execution_timing(bool enabled) {
    runner_->set_execution_timing(enabled);
    execution_timing_ = enabled;
}
ExecutionStats Engine::execution_stats() const {
    auto stats = runner_->execution_stats();
    stats.admission_plan_ns = admission_plan_ns_;
    return stats;
}
bool Engine::step() {
    step_stats_ = {};
    if (failed_)
        throw std::runtime_error("engine failed");
    bool progressed = false;
    try {
        using Clock = std::chrono::steady_clock;
        const auto begin = Clock::now();
        // One clock snapshot for the entire step: a running batch is never interrupted.
        const auto now = now_();
        prune_history(now);
        for (auto& state : active_)
            if (state.deadline && now >= *state.deadline) {
                terminal(state, FinishReason::Timeout);
                progressed = true;
            }
        for (auto& state : waiting_)
            if (state.deadline && now >= *state.deadline) {
                terminal(state, FinishReason::Timeout);
                progressed = true;
            }
        remove_finished(true);
        auto slots = scheduler_.admission_count(active_.size(), waiting_.size());
        while (slots && !waiting_.empty()) {
            auto& state = waiting_.front();
            const auto& request = state.request;
            // The final sampled token is delivered, never appended to KV.
            const auto tokens = request.prompt_token_ids.size() +
                                std::size_t(request.generation.max_new_tokens) - 1;
            const auto admission =
                runner_->reserve_request(request.id, tokens, request.prompt_token_ids);
            if (admission == KvAdmission::Wait && !active_.empty())
                break;
            if (admission != KvAdmission::Ready) {
                terminal(state,
                         FinishReason::Error,
                         std::nullopt,
                         admission == KvAdmission::Impossible
                             ? "request exceeds total KV capacity"
                             : "KV capacity unavailable without active requests to make progress");
                waiting_.pop_front();
                progressed = true;
                continue;
            }
            active_.push_back(std::move(state));
            waiting_.pop_front();
            --slots;
            progressed = true;
        }
        if (active_.empty())
            return progressed;
        std::vector<SchedulePhase> phases;
        std::vector<double> waits;
        for (const auto& state : active_) {
            phases.push_back(state.output.empty() ? SchedulePhase::Prefill : SchedulePhase::Decode);
            if (config_.joint_latency || config_.auto_latency)
                waits.push_back(
                    std::chrono::duration<double, std::micro>(now - state.submitted).count());
        }
        auto plan = scheduler_.plan(phases, scheduling_turn_++, waits, waiting_.size());
        const auto granted = plan.remaining();
        const auto start = Clock::now();
        const auto planning =
            std::chrono::duration_cast<std::chrono::nanoseconds>(start - begin).count();
        if (execution_timing_)
            admission_plan_ns_ += planning;
        using Results = std::vector<GenerationResult>;
        std::optional<Results> results;
        std::size_t group_begin = 0, group_end = 0;
        std::exception_ptr restore_failure;
        std::size_t failed_restore_at = 0;
        const auto& order = plan.order();
        auto input_for = [](const State& state, SchedulePhase phase, std::size_t count) {
            if (phase == SchedulePhase::Decode)
                return std::vector<TokenId>{state.output.back()};
            auto begin = state.request.prompt_token_ids.begin() + state.prefilled;
            return std::vector<TokenId>(begin, begin + count);
        };
        auto needs_logits = [](const State& state, std::size_t count) {
            return state.request.generation.samples() &&
                   state.prefilled + count >= state.request.prompt_token_ids.size();
        };
        for (std::size_t i = 0; i < order.size() && plan.has_budget(); ++i) {
            const auto& work = order[i];
            auto& s = active_[work.active_index];
            auto& r = s.request;
            try {
                if (restore_failure && i == failed_restore_at)
                    std::rethrow_exception(restore_failure);
                if (s.staged) {
                    // The preceding row has now published in scheduler order.
                    // Use the original lookup metadata even if COW already committed.
                    runner_->finish_staged_prefix(r.id, r.prompt_token_ids);
                    step_stats_.prefix_reused_tokens += s.prefilled;
                    s.staged = false;
                } else if (!s.resident)
                    restore_prefix(s);
                if (i >= group_end) {
                    results.reset();
                    group_begin = i;
                    group_end = i + 1;
                    const bool packed = runner_->supports_packed_prefill();
                    if (i + 1 < order.size() && (packed || work.phase == SchedulePhase::Decode)) {
                        auto probe = plan;
                        std::vector<BatchInput> chunks;
                        std::size_t first_sample = order.size();
                        bool staged = false;
                        for (std::size_t j = i; j < order.size() && probe.has_budget(); ++j) {
                            // A shortened group must not probe/execute across an
                            // already recorded restore failure on the next group.
                            if (restore_failure && j == failed_restore_at)
                                break;
                            const auto phase = order[j].phase;
                            auto& candidate = active_[order[j].active_index];
                            if (!packed && phase != SchedulePhase::Decode)
                                break;
                            // Only extend a staged group through another proven
                            // restore. An unchecked resident could force eviction.
                            if (staged && candidate.resident)
                                break;
                            if (!candidate.resident) {
                                if (!packed)
                                    break;
                                try {
                                    if (prefix_cache_enabled_) {
                                        auto& request = candidate.request;
                                        const auto reused = runner_->try_stage_prefix(
                                            request.id, request.prompt_token_ids, chunks);
                                        if (!reused)
                                            break;
                                        candidate.resident = true;
                                        if (*reused >= request.prompt_token_ids.size())
                                            throw std::runtime_error("invalid staged prefix range");
                                        candidate.prefilled = *reused;
                                        candidate.staged = staged = true;
                                    } else
                                        restore_prefix(candidate);
                                } catch (...) {
                                    restore_failure = std::current_exception();
                                    failed_restore_at = j;
                                    break;
                                }
                            }
                            const auto count = probe.take_input(
                                phase,
                                candidate.request.prompt_token_ids.size() - candidate.prefilled);
                            if (needs_logits(candidate, count))
                                first_sample = std::min(first_sample, j);
                            chunks.push_back({candidate.request.id,
                                              input_for(candidate, phase, count),
                                              phase == SchedulePhase::Decode});
                        }
                        if (chunks.size() > 1) {
                            const auto selected = runner_->batch_prefix_size(chunks);
                            if (!selected || selected > chunks.size())
                                throw std::runtime_error("invalid batch prefix size");
                            chunks.resize(selected);
                            group_end = i + selected;
                            if (selected > 1)
                                results = runner_->append_generation_batch(
                                    chunks, first_sample < group_end);
                            if (results && results->size() != chunks.size())
                                throw std::runtime_error("invalid batch arity");
                        }
                    }
                }
                const bool prefilling = work.phase == SchedulePhase::Prefill;
                const auto count =
                    plan.take_input(work.phase, r.prompt_token_ids.size() - s.prefilled);
                auto result = results ? std::move((*results)[i - group_begin])
                                      : runner_->append_scheduled(r.id,
                                                                  input_for(s, work.phase, count),
                                                                  work.phase,
                                                                  needs_logits(s, count));
                if (prefilling) {
                    s.prefilled += count;
                    step_stats_.prefill_tokens += count;
                } else
                    step_stats_.decode_tokens += count;
                if (s.prefilled < r.prompt_token_ids.size())
                    continue;
                TokenId token;
                if (auto* logits = std::get_if<std::vector<float>>(&result)) {
                    if (logits->size() != std::size_t(runner_->config().vocabulary))
                        throw std::runtime_error("invalid logits arity");
                    for (float v : *logits)
                        if (!std::isfinite(v))
                            throw std::runtime_error("nonfinite model result");
                    token = sampling::select(
                        *logits, r.generation, r.generation.samples() ? sampling::uniform() : 0);
                } else {
                    if (r.generation.samples())
                        throw std::runtime_error("sampling requires logits");
                    token = std::get<TokenId>(result);
                    if (token < 0 || token >= runner_->config().vocabulary)
                        throw std::runtime_error("invalid sampled token");
                }
                // append committed the prompt or the PREVIOUS sampled token.
                // Publish committed history before delivering the selected token.
                runner_->cache_prefix(r.id);
                s.output.push_back(token);
                std::optional<FinishReason> finish;
                const auto& config = runner_->config();
                const auto eos = r.generation.eos_token_id;
                if (eos && (token == *eos || (*eos == config.eos && token == config.secondary_eos)))
                    finish = FinishReason::Eos;
                else if (s.output.size() == r.generation.max_new_tokens)
                    finish = FinishReason::Length;
                if (finish)
                    terminal(s, *finish, token);
                else {
                    events_.push_back({r.id, token, std::nullopt, {}});
                    ++s.emitted_events;
                }
            } catch (const KvCapacityError& error) {
                // Defensive isolation for bounded runners/direct diagnostic interference.
                // A failed release still reaches the fatal backend handler below.
                terminal(s, FinishReason::Error, std::nullopt, error.what());
            }
        }
        const auto elapsed =
            std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - start).count();
        const auto d = step_stats_.decode_tokens, p = step_stats_.prefill_tokens;
        scheduler_.observe(d, p, elapsed / 1000.0);
        auto& stats = scheduling_;
        stats.fixed += plan.policy() == SchedulePolicy::Fixed;
        stats.dynamic += plan.policy() == SchedulePolicy::Dynamic;
        stats.joint += plan.policy() == SchedulePolicy::Joint;
        stats.busy += plan.reason() == ScheduleReason::Busy;
        stats.pressure += plan.reason() == ScheduleReason::Pressure;
        stats.service += plan.reason() == ScheduleReason::Service;
        stats.plan_ns += planning;
        if (d && p)
            stats.mixed_ns += elapsed;
        else if (d)
            stats.decode_ns += elapsed;
        else if (p)
            stats.prefill_ns += elapsed;
        stats.budget += granted;
        stats.used += d + p;
        stats.overruns +=
            d && config_.decode_target_us && elapsed / 1000.0 > config_.decode_target_us;
        stats.last_policy = plan.policy();
        stats.last_reason = plan.reason();
        stats.last_budget = granted;
        stats.last_target_us = std::uint64_t(plan.target_us());
        stats.last_execution_ns = elapsed;
        remove_finished();
    } catch (const std::exception& error) {
        // Cleanup may itself fail (for example, CUDA stream synchronization).
        // Poison the engine first; backend ownership must survive failed cleanup.
        failed_ = true;
        std::string message = error.what();
        try {
            runner_->clear();
        } catch (const std::exception& cleanup) {
            message += "; cleanup failed: ";
            message += cleanup.what();
        } catch (...) {
            message += "; cleanup failed: unknown exception";
        }
        for (auto& s : active_)
            terminal(s, FinishReason::Error, std::nullopt, message, TerminalCleanup::RunnerManaged);
        for (auto& s : waiting_)
            terminal(s, FinishReason::Error, std::nullopt, message, TerminalCleanup::RunnerManaged);
        remove_finished(true);
    }
    return true;
}
void Engine::prune_history(Clock::time_point now) {
    while (!history_.empty() &&
           (history_.size() > config_.history_capacity || now >= history_.front().second)) {
        seen_.erase(history_.front().first);
        history_.pop_front();
    }
}
LifecycleStats Engine::lifecycle_stats() const {
    return {waiting_.size(),
            active_.size(),
            events_.size(),
            event_slots_,
            seen_.size(),
            history_.size()};
}
std::vector<GenerationEvent> Engine::poll_events() {
    const auto now = now_();
    prune_history(now);
    const auto original = history_.size();
    try {
        for (const auto& event : events_)
            if (event.finish_reason)
                history_.emplace_back(event.request_id,
                                      now + std::chrono::milliseconds(config_.history_ttl_ms));
    } catch (...) {
        while (history_.size() > original)
            history_.pop_back();
        throw;
    }
    prune_history(now);
    auto result = std::move(events_);
    events_.clear();
    event_slots_ -= result.size();
    return result;
}
void Engine::cancel(const RequestId& id) {
    for (auto& state : waiting_)
        if (state.request.id == id && !state.finished) {
            terminal(state, FinishReason::Cancelled);
            remove_finished(true);
            return;
        }
    for (auto& state : active_)
        if (state.request.id == id && !state.finished) {
            terminal(state, FinishReason::Cancelled);
            remove_finished();
            return;
        }
    throw std::invalid_argument("request is unknown or already terminal");
}
void Engine::shutdown() {
    try {
        for (auto& s : active_)
            terminal(s, FinishReason::Cancelled);
        for (auto& s : waiting_)
            terminal(s, FinishReason::Cancelled);
    } catch (...) {
        remove_finished(true);
        throw;
    }
    remove_finished(true);
    runner_->clear();
}
bool Engine::idle() const {
    return active_.empty() && waiting_.empty();
}
bool Engine::failed() const {
    return failed_;
}
} // namespace miniprefix
