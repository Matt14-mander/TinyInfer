#include "thread_affinity.h"

#include <algorithm>
#include <cerrno>
#include <limits>
#include <stdexcept>
#include <system_error>
#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#elif defined(__linux__)
#include <fstream>
#include <sched.h>
#include <set>
#include <sstream>
#elif defined(__APPLE__)
#include <numeric>
#include <pthread.h>
#include <pthread/qos.h>
#include <sys/sysctl.h>
#endif

namespace tinyinfer::cpu {
namespace {
constexpr unsigned unbound = std::numeric_limits<unsigned>::max();
thread_local unsigned bound_slot = unbound;

#if defined(__linux__)
using Mask = std::vector<unsigned long>;
std::size_t bytes(const Mask& mask) {
    return mask.size() * sizeof(unsigned long);
}

Mask current_mask() {
    Mask mask(CPU_ALLOC_SIZE(CPU_SETSIZE) / sizeof(unsigned long));
    while (sched_getaffinity(0, bytes(mask), reinterpret_cast<cpu_set_t*>(mask.data()))) {
        if (errno != EINVAL)
            throw std::system_error(errno, std::generic_category(), "sched_getaffinity");
        mask.resize(mask.size() * 2);
    }
    return mask;
}

std::string read_field(const std::string& path) {
    std::ifstream file(path);
    std::string value;
    file >> value;
    return value;
}

// Intel hybrid PMUs describe complete CPU lists, including SMT siblings.
bool includes_cpu(const std::string& list, unsigned cpu) {
    std::istringstream input(list);
    unsigned first;
    while (input >> first) {
        unsigned last = first;
        if (input.peek() == '-') {
            input.get();
            if (!(input >> last))
                return false;
        }
        if (first <= cpu && cpu <= last)
            return true;
        if (input.get() != ',')
            break;
    }
    return false;
}

std::vector<unsigned> linux_cores(CoreAffinity affinity) {
    auto allowed = current_mask();
    const auto big = read_field("/sys/bus/event_source/devices/cpu_core/cpus");
    const auto small = read_field("/sys/bus/event_source/devices/cpu_atom/cpus");
    const bool hybrid = !big.empty() && !small.empty();
    std::set<std::string> seen;
    std::vector<std::pair<unsigned, unsigned>> cores;
    unsigned highest = 0, lowest = unbound;
    for (unsigned cpu = 0; cpu < bytes(allowed) * 8; ++cpu) {
        if (!CPU_ISSET_S(cpu, bytes(allowed), reinterpret_cast<cpu_set_t*>(allowed.data())))
            continue;
        const auto dir = "/sys/devices/system/cpu/cpu" + std::to_string(cpu) + "/";
        auto siblings = read_field(dir + "topology/core_cpus_list");
        if (siblings.empty())
            siblings = read_field(dir + "topology/thread_siblings_list");
        // Filter by affinity before deduplication: a cpuset can exclude sibling zero.
        if (!siblings.empty() && !seen.insert(siblings).second)
            continue;
        unsigned rank = 0;
        if (hybrid) {
            if (includes_cpu(big, cpu))
                rank = 2;
            else if (includes_cpu(small, cpu))
                rank = 1;
        } else {
            std::ifstream(dir + "cpu_capacity") >> rank;
        }
        highest = std::max(highest, rank);
        lowest = std::min(lowest, rank);
        cores.emplace_back(cpu, rank);
    }
    // Missing capacity data does not imply an efficiency core. With no class
    // information, honor physical placement without guessing from CPU numbers.
    const bool classified = lowest != 0 && (hybrid || lowest < highest);
    std::vector<unsigned> performance, efficiency;
    for (auto [cpu, rank] : cores) {
        if (!classified || rank == (hybrid ? 2u : highest))
            performance.push_back(cpu);
        else
            efficiency.push_back(cpu);
    }
    if (affinity == CoreAffinity::Efficiency && classified)
        return efficiency;
    if (affinity == CoreAffinity::PerformanceFirst)
        performance.insert(performance.end(), efficiency.begin(), efficiency.end());
    return performance;
}
#elif defined(__APPLE__)
unsigned physical_cores(const char* name) {
    int value = 0;
    std::size_t size = sizeof(value);
    return sysctlbyname(name, &value, &size, nullptr, 0) == 0 && value > 0
               ? static_cast<unsigned>(value)
               : 0;
}

unsigned performance_cores() {
    static const unsigned count = physical_cores("hw.perflevel0.physicalcpu");
    return count;
}

qos_class_t slot_qos(CoreAffinity affinity, unsigned slot) {
    const bool efficiency = affinity == CoreAffinity::Efficiency ||
                            (affinity == CoreAffinity::PerformanceFirst && performance_cores() &&
                             slot >= performance_cores());
    return efficiency ? QOS_CLASS_UTILITY : QOS_CLASS_USER_INITIATED;
}
#endif
} // namespace

std::vector<unsigned> core_cpus(CoreAffinity affinity) {
    if (affinity == CoreAffinity::Unbound)
        return {};
#if defined(_WIN32)
    DWORD_PTR allowed = 0, system = 0;
    if (GetActiveProcessorGroupCount() != 1 ||
        !GetProcessAffinityMask(GetCurrentProcess(), &allowed, &system))
        return {};
    DWORD bytes = 0;
    GetLogicalProcessorInformationEx(RelationProcessorCore, nullptr, &bytes);
    if (!bytes)
        return {};
    std::vector<unsigned char> data(bytes);
    using Info = SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX;
    if (!GetLogicalProcessorInformationEx(
            RelationProcessorCore, reinterpret_cast<Info*>(data.data()), &bytes))
        return {};
    std::vector<std::pair<unsigned, DWORD_PTR>> cores;
    unsigned lowest = 255, highest = 0;
    for (DWORD offset = 0; offset < bytes;) {
        const auto* info = reinterpret_cast<const Info*>(data.data() + offset);
        if (!info->Size || info->Size > bytes - offset)
            return {};
        const auto& core = info->Processor;
        const unsigned rank = core.EfficiencyClass;
        lowest = std::min(lowest, rank);
        highest = std::max(highest, rank);
        cores.emplace_back(rank, core.GroupMask[0].Mask & allowed);
        offset += info->Size;
    }
    if (lowest >= highest)
        return {};
    std::vector<unsigned> result;
    for (auto rank : {highest, lowest}) {
        if ((affinity == CoreAffinity::Performance && rank != highest) ||
            (affinity == CoreAffinity::Efficiency && rank != lowest))
            continue;
        for (auto [level, mask] : cores) {
            if (level != rank || !mask)
                continue;
            unsigned bit = 0;
            while (!(mask & 1)) {
                mask >>= 1;
                ++bit;
            }
            result.push_back(bit);
        }
    }
    return result;
#elif defined(__linux__)
    return linux_cores(affinity);
#elif defined(__APPLE__)
    const auto total = physical_cores("hw.physicalcpu");
    const auto fast = performance_cores();
    const bool hybrid = fast && fast < total;
    const unsigned first = hybrid && affinity == CoreAffinity::Efficiency ? fast : 0;
    const unsigned end = hybrid && affinity == CoreAffinity::Performance ? fast : total;
    std::vector<unsigned> slots(end - first);
    std::iota(slots.begin(), slots.end(), first);
    return slots;
#else
    return {};
#endif
}

namespace detail {
std::unique_ptr<ThreadBinding>
ThreadBinding::bind(CoreAffinity affinity, unsigned slot, bool worker) {
    if (affinity == CoreAffinity::Unbound)
        return {};
#if defined(__APPLE__)
    const auto qos = slot_qos(affinity, slot);
    slot = static_cast<unsigned>(qos);
#else
    (void)worker;
#endif
    if (slot == bound_slot)
        return {};
    std::unique_ptr<ThreadBinding> binding(new ThreadBinding);
    binding->previous_slot_ = bound_slot;
#if defined(_WIN32)
    binding->mask_ = SetThreadAffinityMask(GetCurrentThread(), DWORD_PTR{1} << slot);
    if (!binding->mask_)
        throw std::system_error(GetLastError(), std::system_category(), "CPU affinity");
#elif defined(__linux__)
    auto previous = current_mask();
    Mask mask(previous.size());
    CPU_SET_S(slot, bytes(mask), reinterpret_cast<cpu_set_t*>(mask.data()));
    if (sched_setaffinity(0, bytes(mask), reinterpret_cast<cpu_set_t*>(mask.data())))
        throw std::system_error(errno, std::generic_category(), "sched_setaffinity");
    binding->mask_ = std::move(previous);
#elif defined(__APPLE__)
    qos_class_t previous = QOS_CLASS_UNSPECIFIED;
    const auto status = pthread_get_qos_class_np(pthread_self(), &previous, &binding->priority_);
    if (status)
        throw std::system_error(status, std::generic_category(), "read thread QoS");
    // An unspecified QoS cannot be restored with pthread_set_qos_class_self_np.
    // Leave such an external caller untouched. Pool workers exit with the pool.
    if (!worker && previous == QOS_CLASS_UNSPECIFIED)
        return {};
    if (const int error = pthread_set_qos_class_self_np(qos, 0))
        throw std::system_error(error, std::generic_category(), "set thread QoS");
    binding->qos_ = static_cast<unsigned>(previous);
#endif
    bound_slot = slot;
    return binding;
}

ThreadBinding::~ThreadBinding() {
#if defined(_WIN32)
    if (mask_)
        SetThreadAffinityMask(GetCurrentThread(), mask_);
#elif defined(__linux__)
    if (!mask_.empty())
        sched_setaffinity(0, bytes(mask_), reinterpret_cast<cpu_set_t*>(mask_.data()));
#elif defined(__APPLE__)
    if (qos_)
        pthread_set_qos_class_self_np(static_cast<qos_class_t>(qos_), priority_);
#endif
    bound_slot = previous_slot_;
}
} // namespace detail
} // namespace tinyinfer::cpu
