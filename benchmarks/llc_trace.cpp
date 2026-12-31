#define NOMINMAX
#include <windows.h>

// The ETW consumer header depends on the trace definitions and Win32 types.
#include <evntrace.h>

#include <evntcons.h>

#include <algorithm>
#include <cstring>
#include <fstream>
#include <iostream>
#include <set>
#include <sstream>
#include <string>
#include <vector>

namespace {
using Tick = long long;
struct Window {
    std::string policy;
    Tick begin, end, ticks = 0;
    unsigned long long references = 0, misses = 0, intervals = 0, skipped = 0;
};
struct Switch {
    DWORD tid = 0;
    Tick time = 0;
    unsigned long long counts[2]{};
    bool valid = false;
};
std::vector<Switch> cpus;
std::set<DWORD> tids;
Window windows[2]{};
int miss_index = -1;

void WINAPI record(EVENT_RECORD* ev) {
    constexpr GUID thread = {
        0x3d6fa8d1, 0xfe05, 0x11d0, {0x9d, 0xda, 0, 0xc0, 0x4f, 0xd7, 0xba, 0x7c}};
    const auto& h = ev->EventHeader;
    // PerfInfo PMCCounterConfig can arrive after the samples. WPR may reorder the XML list.
    if (h.EventDescriptor.Opcode == 48 && ev->UserDataLength == 50) {
        constexpr wchar_t first[] = L"LLCMisses\0LLCReference";
        constexpr wchar_t second[] = L"LLCReference\0LLCMisses";
        auto names = static_cast<const char*>(ev->UserData) + sizeof(DWORD);
        if (!std::memcmp(names, first, sizeof(first)))
            miss_index = 0;
        if (!std::memcmp(names, second, sizeof(second)))
            miss_index = 1;
    }
    if (h.EventDescriptor.Opcode != 36 || h.ProviderId != thread || ev->UserDataLength < 8)
        return;
    DWORD ids[2];
    std::memcpy(ids, ev->UserData, sizeof(ids));
    Switch cur{ids[0], h.TimeStamp.QuadPart};
    for (int i = 0; i < ev->ExtendedDataCount; ++i) {
        auto& item = ev->ExtendedData[i];
        if (item.ExtType == EVENT_HEADER_EXT_TYPE_PMC_COUNTERS &&
            item.DataSize == sizeof(cur.counts)) {
            std::memcpy(cur.counts, reinterpret_cast<void*>(item.DataPtr), sizeof(cur.counts));
            cur.valid = true;
        }
    }
    const auto cpu = ev->BufferContext.ProcessorIndex;
    if (cpu >= cpus.size())
        cpus.resize(cpu + 1);
    auto& prev = cpus[cpu];
    // Counters are processor-local. Attribute only complete slices of the outgoing thread.
    if (tids.count(ids[1])) {
        for (auto& w : windows) {
            if (cur.time < w.begin || cur.time > w.end)
                continue;
            if (prev.time < w.begin || prev.time > cur.time || prev.tid != ids[1] || !prev.valid ||
                !cur.valid || cur.counts[0] < prev.counts[0] || cur.counts[1] < prev.counts[1]) {
                ++w.skipped;
                continue;
            }
            w.references += cur.counts[0] - prev.counts[0];
            w.misses += cur.counts[1] - prev.counts[1];
            w.ticks += cur.time - prev.time;
            ++w.intervals;
        }
    }
    prev = cur;
}
} // namespace

int wmain(int argc, wchar_t** argv) try {
    if (argc != 3)
        throw std::runtime_error("expected trace.etl windows.txt");
    std::ifstream input(argv[2]);
    auto row = [&] {
        std::string line;
        std::getline(input, line);
        std::replace(line.begin(), line.end(), ',', ' ');
        return std::istringstream(line);
    };
    auto threads = row();
    std::string label;
    threads >> label;
    for (DWORD id; threads >> id;)
        tids.insert(id);
    if (label != "threads" || tids.size() != 16)
        throw std::runtime_error("invalid thread list");
    for (auto& w : windows)
        if (!(row() >> w.policy >> w.begin >> w.end) || w.begin >= w.end)
            throw std::runtime_error("invalid QPC range");
    EVENT_TRACE_LOGFILEW log{};
    log.LogFileName = argv[1];
    log.ProcessTraceMode = PROCESS_TRACE_MODE_EVENT_RECORD | PROCESS_TRACE_MODE_RAW_TIMESTAMP;
    log.EventRecordCallback = record;
    auto handle = OpenTraceW(&log);
    if (handle == INVALID_PROCESSTRACE_HANDLE)
        throw std::runtime_error("cannot open ETL");
    const auto status = ProcessTrace(&handle, 1, nullptr, nullptr);
    CloseTrace(handle);
    if (status || log.LogfileHeader.EventsLost || log.EventsLost || log.LogfileHeader.BuffersLost)
        throw std::runtime_error("failed or incomplete trace");
    if (miss_index < 0)
        throw std::runtime_error("unrecognized counter order");
    std::cout << "policy,wall_ms,cpu_ms,intervals,skipped,references,misses,miss_pct\n";
    const double ms = 1000.0 / log.LogfileHeader.PerfFreq.QuadPart;
    for (auto& w : windows) {
        if (!miss_index)
            std::swap(w.misses, w.references);
        if (!w.references)
            throw std::runtime_error("no LLC references in window");
        std::cout << w.policy << ',' << ms * (w.end - w.begin) << ',' << ms * w.ticks << ','
                  << w.intervals << ',' << w.skipped << ',' << w.references << ',' << w.misses
                  << ',' << 100.0 * w.misses / w.references << '\n';
    }
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
