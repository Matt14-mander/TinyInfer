#pragma once

#include "tinyinfer/backend/cpu/thread_pool.h"

namespace tinyinfer::cpu::detail {

// Scope a placement request to the current thread. Keeping platform state out
// of the public header also avoids a fixed CPU_SETSIZE limit on Linux.
class ThreadBinding {
public:
    static std::unique_ptr<ThreadBinding> bind(CoreAffinity, unsigned slot, bool worker = false);
    ~ThreadBinding();
    ThreadBinding(const ThreadBinding&) = delete;
    ThreadBinding& operator=(const ThreadBinding&) = delete;

private:
    ThreadBinding() = default;
    unsigned previous_slot_ = 0;
#if defined(_WIN32)
    std::uintptr_t mask_ = 0;
#elif defined(__linux__)
    std::vector<unsigned long> mask_;
#elif defined(__APPLE__)
    unsigned qos_ = 0;
    int priority_ = 0;
#endif
};

} // namespace tinyinfer::cpu::detail
