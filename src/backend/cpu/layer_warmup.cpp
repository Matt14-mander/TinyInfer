#include "packed_checkpoint.h"
#include "warmup_window.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <condition_variable>
#include <exception>
#include <thread>

namespace tinyinfer::cpu {

// Jobs follow computation order: layers 1..N, then final norm and head (group 0).
// Only the furthest progressing context advances the shared window.
class LayerWarmup {
public:
    LayerWarmup(const CheckedBlocks& blocks,
                std::shared_ptr<const unsigned char> mapping,
                WeightLoading policy)
        : blocks_(blocks), mapping_(std::move(mapping)),
          window_(policy == WeightLoading::AsyncAdaptive),
          completed_(blocks.boundaries.size() - 1, 0),
          checks_(policy == WeightLoading::AsyncCost ? completed_.size() : 0) {
        stats_.window = stats_.peak_window = std::min<std::size_t>(2, completed_.size());
        limit_ = stats_.window;
        try {
            for (auto& worker : workers_)
                worker = std::thread([this] { run(); });
        } catch (...) {
            stop();
            throw;
        }
    }

    ~LayerWarmup() {
        stop();
    }

    WarmupStats stats() {
        std::lock_guard<std::mutex> lock(mutex_);
        return stats_;
    }

    bool require(std::size_t group) {
        const auto job = group ? group - 1 : completed_.size() - 1;
        std::unique_lock<std::mutex> lock(mutex_);
        if (job >= limit_)
            throw std::logic_error("out-of-order warmup request");
        const bool late = completed_[job] != 2;
        const auto start = Clock::now();
        if (late)
            changed_.wait(lock, [&] { return completed_[job] == 2 || error_; });
        if (error_)
            std::rethrow_exception(error_);
        if (job < consumed_)
            return false;
        if (late) {
            ++stats_.waits;
            stats_.wait_ns +=
                std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - start).count();
        }
        consumed_ = job + 1;
        if (consumed_ == completed_.size())
            return false;
        window_.observe(late, stats_);
        advance();
        return !checks_.empty();
    }

    void computed(std::size_t group, std::uint64_t ns) {
        std::lock_guard<std::mutex> lock(mutex_);
        cost_.observe(ns, checks_.at(group - 1), stats_);
        advance();
    }

private:
    void advance() {
        // Shrinking never revokes outstanding jobs.
        limit_ = std::max(limit_, std::min(completed_.size(), consumed_ + stats_.window));
        changed_.notify_all();
    }

    using Clock = std::chrono::steady_clock;

    void stop() {
        {
            std::lock_guard<std::mutex> lock(mutex_);
            stopping_ = true;
        }
        changed_.notify_all();
        for (auto& worker : workers_)
            if (worker.joinable())
                worker.join();
    }

    void run() noexcept {
        try {
            for (;;) {
                std::unique_lock<std::mutex> lock(mutex_);
                changed_.wait(lock, [&] {
                    return stopping_ || next_ < limit_ || next_ == completed_.size();
                });
                if (stopping_ || next_ == completed_.size())
                    return;
                // Issue hints for the entire newly admitted range, even when
                // both workers are about to spend time hashing earlier layers.
                const bool hint = hinted_ < limit_;
                const auto job = hint ? hinted_++ : next_++;
                const auto group = (job + 1) % completed_.size();
                const auto first = blocks_.boundaries[group];
                const auto end = blocks_.boundaries[group + 1];
                lock.unlock();
                const bool measure = !hint && !checks_.empty();
                const auto begin_check = measure ? Clock::now() : Clock::time_point{};
                if (hint) {
                    const auto* begin = blocks_.blocks[first].data;
                    const auto& last = blocks_.blocks[end - 1];
                    prefetch_weights(begin, last.data + last.size - begin);
                } else {
                    for (auto i = first; i < end; ++i)
                        blocks_.check(i);
                }
                const auto elapsed = measure ? Clock::now() - begin_check : Clock::duration::zero();
                lock.lock();
                if (measure)
                    checks_[job] =
                        std::chrono::duration_cast<std::chrono::nanoseconds>(elapsed).count();
                // The hint may still be in flight on the other worker. Never
                // publish a group while either operation could still fail.
                if (++completed_[job] == 2) {
                    ++stats_.validated;
                    changed_.notify_all();
                }
            }
        } catch (...) {
            std::lock_guard<std::mutex> lock(mutex_);
            if (!error_)
                error_ = std::current_exception();
            stopping_ = true;
            changed_.notify_all();
        }
    }

    const CheckedBlocks& blocks_;
    // The owning DecoderWeights destroys matrix views before CheckedBlocks.
    std::shared_ptr<const unsigned char> mapping_;
    detail::WarmupWindow window_;
    std::mutex mutex_;
    std::condition_variable changed_;
    detail::CostWindow cost_;
    std::vector<unsigned char> completed_;
    std::vector<std::uint64_t> checks_;
    std::size_t next_ = 0, hinted_ = 0, consumed_ = 0, limit_ = 0;
    bool stopping_ = false;
    std::exception_ptr error_;
    WarmupStats stats_;
    std::array<std::thread, 2> workers_;
};

void CheckedBlocks::start(std::shared_ptr<const unsigned char> mapping, WeightLoading policy) {
    warmup = std::make_shared<LayerWarmup>(*this, std::move(mapping), policy);
}

WarmupStats CheckedBlocks::stats() const {
    return warmup ? warmup->stats() : WarmupStats{};
}

bool CheckedBlocks::group(std::size_t index) const {
    if (warmup)
        return warmup->require(index);
    for (auto i = boundaries.at(index); i < boundaries.at(index + 1); ++i)
        check(i);
    return false;
}

void CheckedBlocks::computed(std::size_t index, std::uint64_t ns) const {
    warmup->computed(index, ns);
}
} // namespace tinyinfer::cpu
