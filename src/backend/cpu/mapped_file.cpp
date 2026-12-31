#include "packed_checkpoint.h"

#include <algorithm>
#include <cstring>
#include <limits>
#include <stdexcept>
#ifdef _WIN32
#define NOMINMAX
#include <filesystem>
#include <windows.h>
#else
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace tinyinfer::cpu {
namespace {
// The view owns its lifetime independently of the file/section handles.
std::shared_ptr<const unsigned char> map_file(const std::string& path, std::size_t& size) {
#ifdef _WIN32
    struct Handle {
        HANDLE h;
        ~Handle() {
            if (h && h != INVALID_HANDLE_VALUE)
                CloseHandle(h);
        }
    };
    Handle file{CreateFileW(std::filesystem::path(path).c_str(),
                            GENERIC_READ,
                            FILE_SHARE_READ | FILE_SHARE_DELETE,
                            nullptr,
                            OPEN_EXISTING,
                            FILE_ATTRIBUTE_NORMAL,
                            nullptr)};
    LARGE_INTEGER length{};
    if (file.h == INVALID_HANDLE_VALUE || !GetFileSizeEx(file.h, &length) || length.QuadPart < 8 ||
        static_cast<std::uint64_t>(length.QuadPart) > SIZE_MAX)
        throw std::runtime_error("cannot open or size mapped checkpoint");
    size = static_cast<std::size_t>(length.QuadPart);
    Handle section{CreateFileMappingW(file.h, nullptr, PAGE_READONLY, 0, 0, nullptr)};
    if (!section.h)
        throw std::runtime_error("cannot create read-only checkpoint mapping");
    auto* data =
        static_cast<const unsigned char*>(MapViewOfFile(section.h, FILE_MAP_READ, 0, 0, size));
    if (!data)
        throw std::runtime_error("cannot map checkpoint");
    return {data, [](const unsigned char* p) { UnmapViewOfFile(p); }};
#else
    struct File {
        int fd;
        ~File() {
            if (fd >= 0)
                close(fd);
        }
    } file{open(path.c_str(), O_RDONLY | O_CLOEXEC)};
    struct stat st {};
    if (file.fd < 0 || fstat(file.fd, &st) || !S_ISREG(st.st_mode) || st.st_size < 8 ||
        static_cast<std::uint64_t>(st.st_size) > SIZE_MAX)
        throw std::runtime_error("cannot open or size mapped checkpoint");
    size = static_cast<std::size_t>(st.st_size);
    void* data = mmap(nullptr, size, PROT_READ, MAP_PRIVATE, file.fd, 0);
    if (data == MAP_FAILED)
        throw std::runtime_error("cannot map checkpoint");
    return {static_cast<const unsigned char*>(data),
            [data, size](const unsigned char*) { munmap(data, size); }};
#endif
}
} // namespace

void prefetch_weights(const unsigned char* begin, std::size_t bytes) {
#ifdef _WIN32
    WIN32_MEMORY_RANGE_ENTRY range{const_cast<unsigned char*>(begin), bytes};
    if (!PrefetchVirtualMemory(GetCurrentProcess(), 1, &range, 0))
        throw std::runtime_error("PrefetchVirtualMemory failed");
#else
    const long page = sysconf(_SC_PAGESIZE);
    if (page <= 0)
        throw std::runtime_error("invalid page size");
    const auto extra = reinterpret_cast<std::uintptr_t>(begin) % page;
    // Linux bounds individual readahead requests. Cover the complete range.
    auto* address = const_cast<unsigned char*>(begin - extra);
    bytes += extra;
    while (bytes) {
        const auto chunk = std::min(bytes, static_cast<std::size_t>(page) * 256);
        if (madvise(address, chunk, MADV_WILLNEED))
            throw std::runtime_error("madvise(MADV_WILLNEED) failed");
        address += chunk;
        bytes -= chunk;
    }
#endif
}

PackedCheckpoint::PackedCheckpoint(const std::string& path,
                                   std::optional<std::int64_t> capacity,
                                   std::optional<WeightLoading> policy)
    : aligned_(true) {
    mapping_ = map_file(path, size_);
    if (policy) {
        if (std::memcmp(mapping_.get(), "MPFQ0004", 8))
            throw std::invalid_argument("segmented loading requires MPFQ0004");
        policy_ = *policy;
        segments = std::make_shared<CheckedBlocks>();
    } else if (std::memcmp(mapping_.get(), "MPFQ0003", 8))
        throw std::invalid_argument("mapping requires aligned MPFQ0003, re-export the FP32 source");
    offset_ = 8;
    header(capacity, true);
}

MpfxDecoder map_mpfx_decoder(const std::string& path, std::optional<std::int64_t> capacity) {
    return PackedCheckpoint(path, capacity).load();
}

MpfxDecoder map_segmented_mpfx(const std::string& path,
                               std::optional<std::int64_t> capacity,
                               WeightLoading policy) {
    return PackedCheckpoint(path, capacity, policy).load();
}
} // namespace tinyinfer::cpu
