#include "llama_forward.h"
#include "miniprefix/model.h"
#include "resources.h"
#include "tinyinfer/model/mpfx_reader.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <limits>
#include <map>
#include <optional>
#include <type_traits>
#include <vector>

namespace miniprefix {
namespace {
using cuda_detail::Allocation;
using cuda_detail::check;
template <class Scalar> class CudaRunner final : public ModelRunner {
    using Forward = cuda_detail::LlamaForward<Scalar>;
    using Kv = typename Forward::Kv;
    static constexpr bool mixed = Forward::mixed;
    const ModelConfig config_;
    RunnerStats stats_;
    KVManager kv_;
    CostStats costs_;
    bool cost_timing_ = false;
    DecodeBatchStats decode_stats_;
    PrefillBatchStats prefill_stats_;
    struct TimingEvents {
        cudaEvent_t begin = nullptr, end = nullptr;
        TimingEvents() {
            check(cudaEventCreate(&begin), "create timing start event");
            try {
                check(cudaEventCreate(&end), "create timing end event");
            } catch (...) {
                cudaEventDestroy(begin);
                throw;
            }
        }
        ~TimingEvents() {
            cudaEventDestroy(begin);
            cudaEventDestroy(end);
        }
    };
    std::unique_ptr<TimingEvents> copy_events_, forward_events_;
    ExecutionStats execution_stats_;
    std::size_t sampled_bytes_ = 0;
    cuda_detail::ForwardBuffers buffers_;
    Forward forward_;
    struct BlockTable : Allocation {
        bool dirty = false;
    };
    std::map<RequestId, std::unique_ptr<BlockTable>> block_tables_;
    std::unique_ptr<cuda_detail::DecodeGraphs> graphs_;
    // CUDA events bound the forward stream interval. Host submission overlaps
    // it. The outer wall timer includes pageable logits D2H and completion.
    template <class T>
    void forward_download(int rows,
                          int start,
                          const int* table,
                          bool batch,
                          int outputs,
                          bool decode,
                          std::vector<T>& host) {
        using Clock = std::chrono::steady_clock;
        Clock::time_point begin, submitted;
        if (forward_events_) {
            begin = Clock::now();
            check(cudaEventRecord(forward_events_->begin, buffers_.execution.stream()),
                  "forward timer begin");
        }
        if (graphs_ && decode && rows <= cuda_detail::DecodeGraphs::max_rows) {
            // Never capture a host position or a particular request's block table.
            graphs_->run(
                buffers_.execution.stream(), rows, buffers_.workspace, execution_stats_, [&] {
                    forward_.run(rows, 0, nullptr, true, rows);
                });
        } else {
            forward_.run(rows, start, table, batch, outputs);
        }
        if (forward_events_) {
            submitted = Clock::now();
            check(cudaEventRecord(forward_events_->end, buffers_.execution.stream()),
                  "forward timer end");
        }
        const void* source = buffers_.workspace.logits.data;
        if constexpr (std::is_same_v<T, TokenId>) {
            // Embedding consumed the input IDs earlier on this stream. There are
            // at least as many input rows as output rows, even for packed prefill.
            auto* ids = reinterpret_cast<TokenId*>(buffers_.workspace.tokens.data);
            cuda_detail::launch_greedy(buffers_.workspace.logits.data,
                                       config().vocabulary,
                                       ids,
                                       outputs,
                                       buffers_.execution.stream());
            source = ids;
        }
        check(cudaMemcpyAsync(host.data(),
                              source,
                              host.size() * sizeof(T),
                              cudaMemcpyDeviceToHost,
                              buffers_.execution.stream()),
              "download forward result");
        buffers_.execution.synchronize("model completion");
        if constexpr (std::is_same_v<T, TokenId>)
            sampled_bytes_ += host.size() * sizeof(T);
        if (forward_events_) {
            const auto end = Clock::now();
            float elapsed = 0;
            check(cudaEventElapsedTime(&elapsed, forward_events_->begin, forward_events_->end),
                  "forward elapsed");
            ++execution_stats_.forwards;
            execution_stats_.host_forward_ns +=
                std::chrono::duration_cast<std::chrono::nanoseconds>(submitted - begin).count();
            execution_stats_.forward_download_ns +=
                std::chrono::duration_cast<std::chrono::nanoseconds>(end - begin).count();
            execution_stats_.stream_forward_ns += static_cast<std::uint64_t>(elapsed * 1e6);
        }
    }
    void copy_tail(const KVManager::TailCopyRegion& region) {
        const auto pitch = region.pitch * sizeof(Kv);
        const auto width = region.width * sizeof(Kv);
        for (auto* pool : {buffers_.keys.as<Kv>(), buffers_.values.as<Kv>()}) {
            check(cudaMemcpy2DAsync(pool + region.destination,
                                    pitch,
                                    pool + region.source,
                                    pitch,
                                    width,
                                    region.rows,
                                    cudaMemcpyDeviceToDevice,
                                    buffers_.execution.stream()),
                  "COW KV");
        }
        costs_.cow_bytes += 2 * width * region.rows;
    }

public:
    template <class Source>
    CudaRunner(const ModelConfig& config,
               Source& weights,
               int context,
               KvCacheConfig kv,
               CudaDecodeMode decode)
        : config_(config),
          kv_(kv, config_.layers, config_.kv_width(), context, config_.vocabulary, sizeof(Kv)),
          forward_(config_, buffers_, kv_.config().block_tokens) {
        if (context < 1 || context > config_.context)
            throw std::invalid_argument("invalid runner context");
        if (decode == CudaDecodeMode::Graph)
            graphs_ = std::make_unique<cuda_detail::DecodeGraphs>();
        buffers_.execution.initialize(mixed ? CUBLAS_DEFAULT_MATH : CUBLAS_PEDANTIC_MATH);
        forward_.upload_weights(weights, stats_);
        buffers_.keys.ensure(kv_.reserved_bytes() / 2, stats_);
        buffers_.values.ensure(kv_.reserved_bytes() / 2, stats_);
    }
    ~CudaRunner() override {
        buffers_.execution.synchronize_noexcept();
    }
    const ModelConfig& config() const override {
        return config_;
    }
    DecodeBatchStats decode_batch_stats() const override {
        return decode_stats_;
    }
    bool supports_packed_prefill() const override {
        return true;
    }
    PrefillBatchStats prefill_batch_stats() const override {
        return prefill_stats_;
    }
    std::size_t sampled_id_downloaded_bytes() const override {
        return sampled_bytes_;
    }
    ExecutionStats execution_stats() const override {
        return execution_stats_;
    }
    void set_execution_timing(bool on) override {
        if (on && !forward_events_)
            forward_events_ = std::make_unique<TimingEvents>();
        if (!on)
            forward_events_.reset();
    }
    CostStats cost_stats() const override {
        auto result = kv_.cost_stats();
        result.cow_pages = costs_.cow_pages;
        result.cow_bytes = costs_.cow_bytes;
        result.cow_copy_ns = costs_.cow_copy_ns;
        result.cow_timed_copies = costs_.cow_timed_copies;
        return result;
    }
    void set_cost_timing(bool enabled) override {
        if (enabled && !copy_events_)
            copy_events_ = std::make_unique<TimingEvents>();
        cost_timing_ = enabled;
        kv_.set_cost_timing(enabled);
    }
    std::size_t batch_prefix_size(const std::vector<BatchInput>& inputs) override {
        return kv_.batch_prefix_size(inputs);
    }
    void set_batch_policy(BatchPolicy policy) override {
        kv_.set_batch_policy(policy);
    }
    BatchSpaceStats batch_space_stats() const override {
        return kv_.batch_space_stats();
    }
    KvCapacityLedger capacity_ledger() const override {
        return kv_.capacity_ledger();
    }
    int context_limit() const override {
        return kv_.context_limit();
    }
    KvAdmission reserve_request(const RequestId& id, std::size_t tokens) override {
        return kv_.reserve_request(id, tokens);
    }
    KvAdmission reserve_request(const RequestId& id,
                                std::size_t tokens,
                                const std::vector<TokenId>& prompt) override {
        return kv_.reserve_request(id, tokens, prompt);
    }
    void release_reservation(const RequestId& id) noexcept override {
        kv_.release_reservation(id);
    }
    void create(const RequestId& id) override {
        if (kv_.contains(id))
            throw std::invalid_argument("sequence already exists");
        auto table = std::make_unique<BlockTable>();
        table->ensure(kv_.max_sequence_blocks() * sizeof(int), stats_);
        kv_.create(id);
        try {
            block_tables_.emplace(id, std::move(table));
        } catch (...) {
            kv_.release(id);
            throw;
        }
    }
    void fork_sequence(const RequestId& source, const RequestId& target) override {
        buffers_.execution.synchronize("fork completion");
        kv_.fork_sequence(source, target);
        block_tables_.at(target)->dirty = true; // Publish on the next append, not during fork.
    }
    std::size_t reuse_prefix(const RequestId& id, const std::vector<TokenId>& prompt) override {
        const auto used = kv_.reuse_prefix(id, prompt);
        const auto& state = kv_.sequence(id);
        if (used) {
            const auto bytes = state.blocks.size() * sizeof(int);
            try {
                check(cudaMemcpyAsync(block_tables_.at(id)->data,
                                      state.blocks.data(),
                                      bytes,
                                      cudaMemcpyHostToDevice,
                                      buffers_.execution.stream()),
                      "upload reused block table");
                buffers_.execution.synchronize("prefix table completion");
                stats_.block_table_uploaded_bytes += bytes;
            } catch (...) {
                buffers_.execution.synchronize_noexcept();
                kv_.reset_sequence(id);
                throw;
            }
        }
        return used;
    }
    void cache_prefix(const RequestId& id) override {
        kv_.cache_prefix(id);
    }
    void clear_prefix_cache() override {
        buffers_.execution.synchronize("clear prefix completion");
        kv_.clear_prefix_cache();
    }
    std::vector<float> append(const RequestId& id, const std::vector<TokenId>& tokens) override {
        return append_one<float>(id, tokens);
    }
    GenerationResult append_generation(const RequestId& id,
                                       const std::vector<TokenId>& tokens) override {
        return append_one<TokenId>(id, tokens).front();
    }
    template <class T> bool valid_result(const std::vector<T>& host) const {
        if constexpr (std::is_same_v<T, TokenId>)
            return std::all_of(host.begin(), host.end(), [](TokenId id) { return id >= 0; });
        else
            return std::all_of(
                host.begin(), host.end(), [](float value) { return std::isfinite(value); });
    }
    template <class T>
    std::vector<T> append_one(const RequestId& id, const std::vector<TokenId>& tokens) {
        auto append = kv_.prepare_append(id, tokens);
        const auto& state = append.sequence();
        const auto& c = config();
        const int n = static_cast<int>(tokens.size());
        std::vector<T> result(std::is_same_v<T, TokenId> ? 1 : c.vocabulary);
        const auto original_blocks = append.original_blocks();
        auto& table_state = *block_tables_.at(id);
        const auto* table = reinterpret_cast<const int*>(table_state.data);
        const bool indirect = graphs_ && n == 1;
        const bool timed = cost_timing_ && bool(append.tail_copy());
        if (append.tail_copy())
            ++costs_.cow_pages;
        try {
            if (timed)
                check(cudaEventRecord(copy_events_->begin, buffers_.execution.stream()),
                      "COW timing begin");
            append.copy_shared_tail_region(
                [&](const KVManager::TailCopyRegion& region) { copy_tail(region); });
            if (timed)
                check(cudaEventRecord(copy_events_->end, buffers_.execution.stream()),
                      "COW timing end");
            const auto first = table_state.dirty
                                   ? std::size_t(0)
                                   : (append.tail_copy() ? original_blocks - 1 : original_blocks);
            if (state.blocks.size() != first) {
                const auto bytes = (state.blocks.size() - first) * sizeof(int);
                check(cudaMemcpyAsync(reinterpret_cast<int*>(table_state.data) + first,
                                      state.blocks.data() + first,
                                      bytes,
                                      cudaMemcpyHostToDevice,
                                      buffers_.execution.stream()),
                      "upload block table entries");
                stats_.block_table_uploaded_bytes += bytes;
            }
            buffers_.workspace.ensure(n, c, stats_, indirect, 1, mixed);
            if (indirect) {
                check(cudaMemcpyAsync(buffers_.workspace.positions.data,
                                      &state.used,
                                      sizeof(int),
                                      cudaMemcpyHostToDevice,
                                      buffers_.execution.stream()),
                      "upload decode position");
                check(cudaMemcpyAsync(buffers_.workspace.tables.data,
                                      &table,
                                      sizeof(table),
                                      cudaMemcpyHostToDevice,
                                      buffers_.execution.stream()),
                      "upload decode table pointer");
            }
            check(cudaMemcpyAsync(buffers_.workspace.tokens.data,
                                  tokens.data(),
                                  tokens.size() * sizeof(TokenId),
                                  cudaMemcpyHostToDevice,
                                  buffers_.execution.stream()),
                  "upload input tokens");
            stats_.token_uploaded_bytes += tokens.size() * sizeof(TokenId);
            forward_download(n, state.used, table, false, 1, indirect, result);
            if (timed) {
                float milliseconds = 0;
                check(cudaEventElapsedTime(&milliseconds, copy_events_->begin, copy_events_->end),
                      "COW elapsed");
                costs_.cow_copy_ns += static_cast<std::uint64_t>(milliseconds * 1e6);
                ++costs_.cow_timed_copies;
            }
            if (!valid_result(result))
                throw std::runtime_error("nonfinite CUDA logits");
        } catch (...) {
            buffers_.execution.synchronize_noexcept();
            table_state.dirty = true;
            append.rollback();
            throw;
        }
        append.commit();
        table_state.dirty = false;
        if constexpr (std::is_same_v<T, float>)
            stats_.logits_downloaded_bytes += result.size() * sizeof(float);
        return result;
    }
    std::optional<std::vector<std::vector<float>>>
    append_decode_batch(const std::vector<DecodeInput>& inputs) override {
        std::vector<BatchInput> chunks;
        for (const auto& input : inputs)
            chunks.push_back({input.id, {input.token}, true});
        return append_batch(chunks);
    }
    std::optional<std::vector<std::vector<float>>>
    append_batch(const std::vector<BatchInput>& inputs) override {
        return append_group<float, std::vector<float>>(inputs);
    }
    std::optional<std::vector<GenerationResult>>
    append_generation_batch(const std::vector<BatchInput>& inputs, bool require_logits) override {
        if (require_logits)
            return ModelRunner::append_generation_batch(inputs, true);
        return append_group<TokenId, GenerationResult>(inputs);
    }
    template <class T, class Row>
    std::optional<std::vector<Row>> append_group(const std::vector<BatchInput>& inputs) {
        const auto& c = config();
        if (inputs.size() < 2)
            return std::nullopt;
        const auto decodes = std::count_if(
            inputs.begin(), inputs.end(), [](const BatchInput& input) { return input.decode; });
        const bool pure_decode = std::size_t(decodes) == inputs.size();
        auto& fallbacks = pure_decode ? decode_stats_.fallbacks : prefill_stats_.fallbacks;
        const auto limit = std::size_t((std::numeric_limits<int>::max() - 255) /
                                       std::max({c.hidden, c.intermediate, c.vocabulary}));
        std::size_t rows = 0;
        for (const auto& input : inputs) {
            if (input.tokens.empty() || (input.decode && input.tokens.size() != 1) ||
                input.tokens.size() > limit - rows) {
                ++fallbacks;
                return std::nullopt;
            }
            rows += input.tokens.size();
        }
        const int n = static_cast<int>(inputs.size());
        auto transactions = kv_.prepare_batch(inputs);
        if (transactions.empty()) {
            ++fallbacks;
            return std::nullopt;
        }
        std::vector<Row> result;
        result.reserve(n);
        std::vector<T> flat(std::size_t(n) * (std::is_same_v<T, TokenId> ? 1 : c.vocabulary));
        std::vector<int> tokens, positions, last_rows;
        std::vector<const int*> tables;
        tokens.reserve(rows);
        positions.reserve(rows);
        tables.reserve(rows);
        last_rows.reserve(n);
        std::vector<std::unique_ptr<TimingEvents>> timing(n);
        auto rollback = [&] {
            for (int row = n - 1; row >= 0; --row) {
                block_tables_.at(inputs[row].id)->dirty = true;
                transactions[row]->rollback();
            }
        };
        try {
            buffers_.workspace.ensure(static_cast<int>(rows), c, stats_, true, n, mixed);
            for (int row = 0; row < n; ++row) {
                auto& tx = *transactions[row];
                const auto& state = tx.sequence();
                auto& table = *block_tables_.at(inputs[row].id);
                int position = state.used;
                for (auto token : inputs[row].tokens) {
                    tokens.push_back(token);
                    positions.push_back(position++);
                    tables.push_back(reinterpret_cast<const int*>(table.data));
                }
                last_rows.push_back(static_cast<int>(tokens.size() - 1));
                if (tx.tail_copy()) {
                    ++costs_.cow_pages;
                    if (cost_timing_) {
                        timing[row] = std::make_unique<TimingEvents>();
                        check(cudaEventRecord(timing[row]->begin, buffers_.execution.stream()),
                              "batch COW begin");
                    }
                }
                tx.copy_shared_tail_region(
                    [&](const KVManager::TailCopyRegion& region) { copy_tail(region); });
                if (timing[row])
                    check(cudaEventRecord(timing[row]->end, buffers_.execution.stream()),
                          "batch COW end");
                const auto first = table.dirty ? std::size_t(0)
                                               : (tx.tail_copy() ? tx.original_blocks() - 1
                                                                 : tx.original_blocks());
                if (state.blocks.size() != first) {
                    const auto bytes = (state.blocks.size() - first) * sizeof(int);
                    check(cudaMemcpyAsync(reinterpret_cast<int*>(table.data) + first,
                                          state.blocks.data() + first,
                                          bytes,
                                          cudaMemcpyHostToDevice,
                                          buffers_.execution.stream()),
                          "batch table entries");
                    stats_.block_table_uploaded_bytes += bytes;
                }
            }
            check(cudaMemcpyAsync(buffers_.workspace.tokens.data,
                                  tokens.data(),
                                  rows * sizeof(int),
                                  cudaMemcpyHostToDevice,
                                  buffers_.execution.stream()),
                  "batch tokens");
            check(cudaMemcpyAsync(buffers_.workspace.positions.data,
                                  positions.data(),
                                  rows * sizeof(int),
                                  cudaMemcpyHostToDevice,
                                  buffers_.execution.stream()),
                  "batch positions");
            check(cudaMemcpyAsync(buffers_.workspace.tables.data,
                                  tables.data(),
                                  rows * sizeof(const int*),
                                  cudaMemcpyHostToDevice,
                                  buffers_.execution.stream()),
                  "batch tables");
            if (rows != inputs.size())
                check(cudaMemcpyAsync(buffers_.workspace.last_rows.data,
                                      last_rows.data(),
                                      n * sizeof(int),
                                      cudaMemcpyHostToDevice,
                                      buffers_.execution.stream()),
                      "batch output indices");
            stats_.token_uploaded_bytes += rows * sizeof(int);
            forward_download(static_cast<int>(rows), 0, nullptr, true, n, pure_decode, flat);
            for (const auto& t : timing)
                if (t) {
                    float ms = 0;
                    check(cudaEventElapsedTime(&ms, t->begin, t->end), "batch COW elapsed");
                    costs_.cow_copy_ns += static_cast<std::uint64_t>(ms * 1e6);
                    ++costs_.cow_timed_copies;
                }
            // Replay row-specific numerical failures through ordinary append,
            // preserving successful earlier events and the original error order.
            if (!valid_result(flat)) {
                rollback();
                ++fallbacks;
                return std::nullopt;
            }
            for (int row = 0; row < n; ++row) {
                if constexpr (std::is_same_v<T, TokenId>)
                    result.emplace_back(flat[row]);
                else {
                    auto begin = flat.begin() + std::size_t(row) * c.vocabulary;
                    result.emplace_back(begin, begin + c.vocabulary);
                }
            }
        } catch (...) {
            buffers_.execution.synchronize_noexcept();
            rollback();
            throw;
        }
        for (int row = 0; row < n; ++row) {
            transactions[row]->commit();
            block_tables_.at(inputs[row].id)->dirty = false;
        }
        if constexpr (std::is_same_v<T, float>)
            stats_.logits_downloaded_bytes += flat.size() * sizeof(float);
        if (pure_decode) {
            ++decode_stats_.batches;
            decode_stats_.rows += n;
        } else {
            if (decodes)
                ++prefill_stats_.mixed_batches;
            else
                ++prefill_stats_.prefill_batches;
            prefill_stats_.decode_tokens += decodes;
            prefill_stats_.prefill_tokens += rows - decodes;
        }
        return result;
    }
    void release(const RequestId& id) override {
        buffers_.execution.synchronize("release completion");
        kv_.release(id);
        block_tables_.erase(id);
    }
    void clear() override {
        buffers_.execution.synchronize("clear completion");
        kv_.clear();
        block_tables_.clear();
    }
    RunnerStats stats() const override {
        auto result = stats_;
        result.update_kv_stats(kv_.stats());
        for (const auto& item : block_tables_)
            result.block_table_device_bytes += item.second->bytes;
        result.device_workspace_bytes = buffers_.workspace.bytes();
        return result;
    }
};
template <class Source>
std::unique_ptr<ModelRunner> create_runner(const ModelConfig& config,
                                           Source& weights,
                                           int context,
                                           KvCacheConfig kv,
                                           CudaPrecision precision,
                                           CudaDecodeMode decode) {
    if (precision == CudaPrecision::FP32)
        return std::make_unique<CudaRunner<float>>(config, weights, context, kv, decode);
    int device = 0, major = 0;
    check(cudaGetDevice(&device), "get CUDA device");
    check(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device),
          "get CUDA compute capability");
    if (precision == CudaPrecision::FP16) {
        if (major < 7)
            throw std::invalid_argument("cuda-fp16 requires compute capability 7.0 or higher");
        return std::make_unique<CudaRunner<__half>>(config, weights, context, kv, decode);
    }
    if (precision == CudaPrecision::BF16) {
        if (major < 8)
            throw std::invalid_argument("cuda-bf16 requires compute capability 8.0 or higher");
        return std::make_unique<CudaRunner<__nv_bfloat16>>(config, weights, context, kv, decode);
    }
    throw std::invalid_argument("unknown CUDA precision");
}
} // namespace
std::unique_ptr<ModelRunner> make_cuda_runner(std::shared_ptr<ModelWeights> weights,
                                              int context,
                                              KvCacheConfig kv,
                                              CudaPrecision precision,
                                              CudaDecodeMode decode) {
    if (!weights)
        throw std::invalid_argument("missing CUDA model weights");
    return create_runner(weights->config, *weights, context, kv, precision, decode);
}
std::unique_ptr<ModelRunner> load_cuda_runner(const std::string& path,
                                              int context,
                                              KvCacheConfig kv,
                                              CudaPrecision precision,
                                              CudaDecodeMode decode) {
    tinyinfer::mpfx::ModelReader reader(path);
    return create_runner(reader.config(), reader, context, kv, precision, decode);
}
} // namespace miniprefix
