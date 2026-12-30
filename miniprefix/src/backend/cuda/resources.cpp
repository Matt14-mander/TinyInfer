#include "resources.h"
#include "miniprefix/model.h"
#include <algorithm>

namespace miniprefix {
namespace cuda_detail {
void check(cudaError_t status, const char* what) {
    if (status != cudaSuccess)
        throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(status));
}
void blas(cublasStatus_t status) {
    if (status != CUBLAS_STATUS_SUCCESS)
        throw std::runtime_error("MiniPrefix cuBLAS failure " + std::to_string(int(status)));
}
Allocation::~Allocation() {
    if (data)
        cudaFree(data);
}
void Allocation::ensure(std::size_t size, RunnerStats& stats) {
    if (size <= bytes)
        return;
    float* next = nullptr;
    check(cudaMalloc(reinterpret_cast<void**>(&next), size), "allocate");
    if (data) {
        auto status = cudaFree(data);
        if (status != cudaSuccess) {
            cudaFree(next);
            check(status, "free old workspace");
        }
    }
    data = next;
    bytes = size;
    ++stats.device_allocations;
}
StreamBlas::~StreamBlas() {
    reset();
}
void StreamBlas::initialize(cublasMath_t math) {
    if (stream_ || handle_)
        throw std::logic_error("CUDA execution resources already initialized");
    check(cudaStreamCreateWithFlags(&stream_, cudaStreamNonBlocking), "create model stream");
    try {
        blas(cublasCreate(&handle_));
        blas(cublasSetStream(handle_, stream_));
        blas(cublasSetMathMode(handle_, math));
        blas(cublasSetAtomicsMode(handle_, CUBLAS_ATOMICS_NOT_ALLOWED));
    } catch (...) {
        reset();
        throw;
    }
}
cudaStream_t StreamBlas::stream() const {
    return stream_;
}
cublasHandle_t StreamBlas::handle() const {
    return handle_;
}
void StreamBlas::synchronize(const char* what) const {
    check(cudaStreamSynchronize(stream_), what);
}
void StreamBlas::synchronize_noexcept() const noexcept {
    if (stream_)
        cudaStreamSynchronize(stream_);
}
void StreamBlas::reset() noexcept {
    if (handle_) {
        cublasDestroy(handle_);
        handle_ = nullptr;
    }
    if (stream_) {
        cudaStreamSynchronize(stream_);
        cudaStreamDestroy(stream_);
        stream_ = nullptr;
    }
}
void Workspace::ensure(
    int rows, const ModelConfig& c, RunnerStats& stats, bool batch, int output_rows, bool mixed) {
    const auto hidden = std::size_t(rows) * c.hidden * 4, kv = std::size_t(rows) * c.kv_width() * 4,
               ff = std::size_t(rows) * c.intermediate * 4;
    x.ensure(hidden, stats);
    // After Gate and Up consume the normalized rows, the down projection
    // reuses this allocation for its 16-bit SwiGLU input.
    norm.ensure(mixed ? std::max(hidden, ff) / 2 : hidden, stats);
    q.ensure(hidden, stats);
    k.ensure(kv, stats);
    v.ensure(kv, stats);
    attention.ensure(mixed ? hidden / 2 : hidden, stats);
    projection.ensure(hidden, stats);
    gate.ensure(ff, stats);
    up.ensure(ff, stats);
    if (!output_rows)
        output_rows = batch ? rows : 1;
    logits.ensure(std::size_t(output_rows) * c.vocabulary * 4, stats);
    tokens.ensure(std::size_t(rows) * sizeof(int), stats);
    if (batch) {
        positions.ensure(std::size_t(rows) * sizeof(int), stats);
        tables.ensure(std::size_t(rows) * sizeof(const int*), stats);
    }
    if (batch && output_rows != rows)
        last_rows.ensure(std::size_t(output_rows) * sizeof(int), stats);
}
std::size_t Workspace::bytes() const {
    return x.bytes + norm.bytes + q.bytes + k.bytes + v.bytes + attention.bytes + projection.bytes +
           gate.bytes + up.bytes + logits.bytes + tokens.bytes + positions.bytes + tables.bytes +
           last_rows.bytes;
}

DecodeGraphs::~DecodeGraphs() {
    reset();
}

void DecodeGraphs::reset() noexcept {
    for (auto& slot : slots_) {
        if (slot.exec)
            cudaGraphExecDestroy(slot.exec);
        slot = {};
    }
}

void DecodeGraphs::run(cudaStream_t stream,
                       int rows,
                       const Workspace& workspace,
                       ExecutionStats& stats,
                       const std::function<void()>& forward) {
    // Workspace allocations only grow. Any pointer replacement strictly
    // increases this total, even if a previous ensure() failed partway.
    if (captured_bytes_ != workspace.bytes()) {
        reset();
        captured_bytes_ = workspace.bytes();
    }
    auto& slot = slots_.at(rows - 1);
    if (!slot.warm) {
        // Resolve lazy cuBLAS and kernel initialization outside capture.
        forward();
        slot.warm = true;
        return;
    }
    if (!slot.exec) {
        cudaGraph_t graph = nullptr;
        check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal),
              "begin decode graph capture");
        try {
            forward();
        } catch (...) {
            // Even an invalidated capture must be ended before KV rollback
            // synchronizes this stream. Preserve the original exception.
            cudaStreamEndCapture(stream, &graph);
            if (graph)
                cudaGraphDestroy(graph);
            throw;
        }
        check(cudaStreamEndCapture(stream, &graph), "end decode graph capture");
        cudaGraphExec_t exec = nullptr;
        const auto status = cudaGraphInstantiate(&exec, graph, 0);
        cudaGraphDestroy(graph);
        check(status, "instantiate decode graph");
        slot.exec = exec;
        ++stats.graph_captures;
    }
    check(cudaGraphLaunch(slot.exec, stream), "launch decode graph");
    ++stats.graph_launches;
}
} // namespace cuda_detail
} // namespace miniprefix
