#include "tinyinfer/backend/cpu/incremental_decode.h"
#include "decode_timer.h"
#include "decoder_weights.h"
#include "packed_checkpoint.h"
#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <unordered_set>

namespace tinyinfer::cpu {

using decode_detail::StageTimer;

DecodeContext::DecodeContext(std::shared_ptr<const DecoderWeights> weights,
                             std::shared_ptr<Allocator> allocator,
                             std::int64_t chunk_size,
                             std::unique_ptr<DecoderKvStorage> storage)
    : weights_(std::move(weights)), kv_(std::move(storage)),
      input_({chunk_size, weights_->hidden_width()}, DataType::Float32, allocator),
      normalized_(input_.shape(), DataType::Float32, allocator),
      projection_(input_.shape(), DataType::Float32, allocator),
      residual_(input_.shape(), DataType::Float32, allocator),
      scores_({weights_->capacity}, DataType::Float32, allocator),
      probabilities_(scores_.shape(), DataType::Float32, allocator),
      up_({chunk_size, static_cast<std::int64_t>(weights_->layers.front().up.columns())},
          DataType::Float32,
          allocator),
      activated_(up_.shape(), DataType::Float32, allocator) {
    // Preserve the original allocation order: scratch, KV, then A8 workspace.
    if (!kv_) {
        const DecoderKvLayout layout{
            weights_->layers.size(), weights_->capacity, weights_->kv_width};
        kv_ = make_dense_decoder_kv(layout, allocator);
    }
    if (weights_->layers.front().query.preinterleaved())
        enable_w8a8();
}

void DecodeContext::set_thread_pool(std::shared_ptr<ThreadPool> pool) noexcept {
    if (pool == pool_)
        return;
    pool_ = std::move(pool);
    scheduler_.reset();
    resolve_teams();
}

void DecodeContext::set_projection_scheduler(std::shared_ptr<const ProjectionScheduler> scheduler) {
    if (scheduler == scheduler_)
        return;
    if (scheduler && scheduler->pool() != pool_)
        throw std::invalid_argument("scheduler calibrated for a different pool");
    scheduler_ = std::move(scheduler);
    if (scheduler_) {
        // The immutable plan fixes K, N, layout and scales. Cache the mean
        // per-layer cost of mixed weights, not the entire stack's size.
        const auto& layer = weights_->layers.front();
        const PackedMatMulRhs* matrices[] = {&layer.query,
                                             &layer.key,
                                             &layer.value,
                                             &layer.output,
                                             &layer.up,
                                             layer.gate ? &*layer.gate : nullptr,
                                             &layer.down,
                                             &weights_->head};
        auto bytes = weights_->projection_bytes();
        DecodeTeams tiles{};
        for (std::size_t i = 0; i < bytes.size(); ++i) {
            if (i != static_cast<std::size_t>(Projection::Head))
                bytes[i] /= weights_->layers.size();
            if (matrices[i])
                tiles[i] = (matrices[i]->columns() + 63) / 64;
        }
        decisions_ = scheduler_->plan(bytes, tiles);
    }
    resolve_teams();
}

DecodeTeams DecodeContext::batch_teams(std::size_t rows) const noexcept {
    if (!scheduler_ || rows <= 1)
        return decode_teams_;
    const auto& layer = weights_->layers.front();
    const PackedMatMulRhs* matrices[] = {&layer.query,
                                         &layer.key,
                                         &layer.value,
                                         &layer.output,
                                         &layer.up,
                                         &*layer.gate,
                                         &layer.down,
                                         &weights_->head};
    DecodeTeams macs{}, tiles{};
    for (std::size_t i = 0; i < macs.size(); ++i) {
        macs[i] = matrices[i]->columns() * matrices[i]->inner();
        tiles[i] = (matrices[i]->columns() + 63) / 64;
    }
    return decisions_.resolve_batch(manual_, joint_decode_, rows, pool_->size(), macs, tiles);
}

void DecodeContext::set_decode_teams(DecodeTeams teams) noexcept {
    manual_ = teams;
    resolve_teams();
}

void DecodeContext::enable_joint_decode(bool enabled) noexcept {
    joint_decode_ = enabled;
    resolve_teams();
}

void DecodeContext::resolve_teams() noexcept {
    decode_teams_ = scheduler_ ? decisions_.resolve(manual_, joint_decode_) : manual_;
}

void DecodeContext::enable_w8a8(bool enabled, W8A8Kernel kernel) {
    if (!enabled && !w8a8_)
        return;
    if (kernel == W8A8Kernel::Auto)
        kernel = default_w8a8_kernel();
    if (enabled && w8a8_ && kernel == w8a8_->kernel())
        return;
    if (length_)
        throw std::logic_error("reset context before changing activation precision");
    if (!enabled) {
        if (weights_->layers.front().query.preinterleaved())
            throw std::logic_error("preinterleaved weights require INT8 activations");
        w8a8_.reset();
        return;
    }
    if (!weights_->llama || (weights_->llama->layout != WeightLayout::Int8Panel64 &&
                             weights_->llama->layout != WeightLayout::Int4K4))
        throw std::invalid_argument("INT8 activations require quantized decoder weights");
    w8a8_ = W8A8Workspace(input_.shape()[0],
                          std::max(input_.shape()[1], up_.shape()[1]),
                          weights_->llama->int8.group_size,
                          input_.allocator(),
                          kernel);
}

Tensor DecodeContext::append(const std::vector<std::int32_t>& tokens, DecodeProfile* profile) {
    const auto mode = length_ && tokens.size() == 1 ? AppendMode::Decode : AppendMode::Prefill;
    return append(tokens, mode, profile);
}

Tensor DecodeContext::append(const std::vector<std::int32_t>& tokens,
                             AppendMode mode,
                             DecodeProfile* profile) {
    return append_impl(tokens.data(), tokens.size(), mode, profile);
}

std::size_t DecodeContext::restore_prefix() {
    if (length_)
        throw std::logic_error("prefix restoration requires an empty context");
    const auto rows = kv_->restored_rows();
    if (rows > static_cast<std::size_t>(weights_->capacity))
        throw std::length_error("restored prefix exceeds decoder capacity");
    length_ = rows;
    return rows;
}

Tensor DecodeContext::prefill(const std::vector<std::int32_t>& tokens, DecodeProfile* profile) {
    if (length_)
        throw std::logic_error("prefill requires an empty context");
    return append(tokens, AppendMode::Prefill, profile);
}

Tensor DecodeContext::decode(std::int32_t token, DecodeProfile* profile) {
    return append_impl(&token, 1, AppendMode::Decode, profile);
}

Tensor DecodeContext::append_impl(const std::int32_t* tokens,
                                  std::size_t count,
                                  AppendMode mode,
                                  DecodeProfile* profile) {
    if (mode == AppendMode::Decode) {
        if (count != 1)
            throw std::invalid_argument("decode requires one token");
        if (!length_)
            throw std::logic_error("decode requires a committed prefix");
    } else if (mode != AppendMode::Prefill) {
        throw std::invalid_argument("invalid decoder append mode");
    }
    if (!count)
        throw std::invalid_argument("empty decoder input");
    if (count > static_cast<std::size_t>(weights_->capacity) - length_)
        throw std::length_error("decoder context capacity exceeded");
    for (std::size_t i = 0; i < count; ++i)
        if (tokens[i] < 0 || tokens[i] >= weights_->embedding.shape()[0])
            throw std::invalid_argument("invalid decoder token");

    ThreadPool::CallerBinding caller(pool_.get());
    DecodeProfile measured;
    auto* active = profile ? &measured : nullptr;
    const auto limit = static_cast<std::size_t>(input_.shape()[0]);
    kv_->begin_append(length_, tokens, count);
    struct Rollback {
        DecoderKvStorage* storage;
        ~Rollback() {
            if (storage)
                storage->rollback();
        }
    } guard{kv_.get()};
    std::size_t rows = 0;
    for (std::size_t start = 0; start < count; start += rows) {
        const auto requested = std::min(limit, count - start);
        rows = kv_->write_limit(length_ + start, requested);
        if (!rows || rows > requested)
            throw std::logic_error("invalid KV write limit");
        forward_chunk(*this,
                      tokens + start,
                      static_cast<std::int64_t>(length_ + start),
                      static_cast<std::int64_t>(rows),
                      mode,
                      active);
    }
    StageTimer timer(active);
    auto last = normalized_.narrow(0, 0, 1);
    if (weights_->segments && !length_)
        weights_->segments->group(0);
    weights_->normalize(
        last, input_.narrow(0, static_cast<std::int64_t>(rows - 1), 1), weights_->norm);
    timer.finish(&DecodeProfile::norm_ns);
    Tensor row({1, weights_->embedding.shape()[0]}, DataType::Float32, input_.allocator());
    timer.finish(&DecodeProfile::logits_alloc_ns);
    project_logits(last, row, mode, active);
    auto logits = row.view({row.shape()[1]});
    kv_->commit();
    guard.storage = nullptr;
    if (profile)
        *profile = measured;
    length_ += count; // All throwing work precedes publication.
    return logits;
}

void DecodeContext::project_logits(
    const Tensor& last, Tensor& row, AppendMode mode, DecodeProfile* active, Batch* batch) {
    auto* a8 = batch ? &*batch->scratch.activations_ : (w8a8_ ? &*w8a8_ : nullptr);
    StageTimer timer(active);
    if (a8 && (weights_->head.layout() == WeightLayout::Int8Panel64 ||
               weights_->head.layout() == WeightLayout::Int4K4)) {
        StageTimer quantization(active);
        a8->quantize(last);
        quantization.finish(&DecodeProfile::quantize_ns);
        if (active)
            ++active->activation_quantizations;
        const auto& teams = batch ? batch->teams : decode_teams_;
        const auto team =
            mode == AppendMode::Decode ? teams[static_cast<std::size_t>(Projection::Head)] : 0;
        project_w8a8(*a8, Projection::Head, weights_->head, row, team, active);
    } else if (use_gemv_)
        gemv_packed_simd(last, weights_->head, row, pool_.get());
    else
        matmul_packed_simd(last, weights_->head, row, {}, pool_.get());
    timer.finish(&DecodeProfile::head_ns);
    // The projection writes a contiguous [batch, vocabulary] slice. Avoid
    // repeating Tensor indexing and dtype checks for every vocabulary entry.
    const auto* logits = row.data_f32();
    const auto count = row.numel();
    for (std::size_t i = 0; i < count; ++i)
        if (!std::isfinite(logits[i]))
            throw std::runtime_error("nonfinite decoder logits");
    timer.finish(&DecodeProfile::validate_ns);
}

void DecodeBatchWorkspace::ensure(DecodeContext& executor,
                                  std::size_t tokens,
                                  std::size_t requests,
                                  bool gemm) {
    const auto& plan = *executor.weights_;
    const auto vocab = plan.embedding.shape()[0];
    const auto width = plan.hidden_width();
    const auto& allocator = executor.input_.allocator();
    const bool compatible =
        plan_.lock() == executor.weights_ && hidden_.allocator() == allocator &&
        (!gemm || (activations_ && activations_->kernel() == executor.w8a8_->kernel()));
    const auto outputs = static_cast<std::int64_t>(requests);
    // Token scratch and request logits have separate high-water marks. Growing
    // the next Decode batch need not rebuild a large Prefill workspace.
    if (compatible && capacity_ >= tokens) {
        if (logits_.shape()[0] < outputs)
            logits_ = Tensor({outputs, vocab}, DataType::Float32, allocator);
        return;
    }
    const auto n = static_cast<std::int64_t>(tokens);
    DecodeBatchWorkspace next;
    next.hidden_ = Tensor({n, width}, DataType::Float32, allocator);
    if (compatible && logits_.shape()[0] >= outputs)
        next.logits_ = logits_;
    else
        next.logits_ = Tensor({outputs, vocab}, DataType::Float32, allocator);
    if (gemm) {
        const auto f = static_cast<std::int64_t>(plan.layers.front().up.columns());
        auto matrix = [&](std::int64_t cols) {
            return Tensor({n, cols}, DataType::Float32, allocator);
        };
        next.input_ = matrix(width);
        next.projection_ = matrix(width);
        next.residual_ = matrix(width);
        next.up_ = matrix(f);
        next.activated_ = matrix(f);
        next.keys_ = matrix(plan.kv_width);
        next.values_ = matrix(plan.kv_width);
        next.activations_.emplace(n,
                                  std::max(width, f),
                                  plan.llama->int8.group_size,
                                  allocator,
                                  executor.w8a8_->kernel());
    }
    next.capacity_ = tokens;
    next.plan_ = executor.weights_;
    *this = std::move(next);
}

const float* DecodeBatchWorkspace::prefill(const std::vector<PrefillBatchChunk>& chunks,
                                           DecodeBatchProfile* trace,
                                           bool parallel_attention,
                                           bool optimize_prefill,
                                           W8A8Tile ffn_tile,
                                           PrefillDispatch dispatch) {
    if (chunks.empty() || !chunks.front().context)
        throw std::invalid_argument("empty prefill batch");
    auto& executor = *chunks.front().context;
    const auto& plan = *executor.weights_;
    if (!executor.w8a8_ || !plan.llama || plan.llama->layout != WeightLayout::Int8Panel64 ||
        plan.head.layout() != WeightLayout::Int8Panel64)
        throw std::invalid_argument("packed prefill requires W8A8 projections");
    std::unordered_set<DecodeContext*> seen;
    std::size_t total = 0;
    bool initial = false;
    for (const auto& chunk : chunks) {
        auto* ctx = chunk.context;
        if (!ctx || !seen.insert(ctx).second || !chunk.tokens || !chunk.count ||
            ctx->weights_ != executor.weights_ || ctx->pool_ != executor.pool_ ||
            ctx->w8a8_kernel() != executor.w8a8_kernel())
            throw std::invalid_argument("invalid prefill chunk");
        if (chunk.count > static_cast<std::size_t>(plan.capacity) - ctx->length_ ||
            chunk.count > std::size_t(std::numeric_limits<std::int64_t>::max()) - total)
            throw std::length_error("prefill capacity exceeded");
        for (std::size_t j = 0; j < chunk.count; ++j)
            if (chunk.tokens[j] < 0 || chunk.tokens[j] >= plan.embedding.shape()[0])
                throw std::invalid_argument("invalid prefill token");
        total += chunk.count;
        initial |= !ctx->length_;
    }
    ensure(executor, total, chunks.size(), true);
    offsets_.resize(chunks.size() + 1);
    offsets_[0] = 0;
    tokens_.resize(total);
    for (std::size_t j = 0; j < chunks.size(); ++j) {
        offsets_[j + 1] = offsets_[j] + chunks[j].count;
        std::copy_n(chunks[j].tokens, chunks[j].count, tokens_.data() + offsets_[j]);
    }
    DecodeBatchProfile measured;
    if (trace) {
        measured.layers.resize(plan.layers.size());
        measured.offsets = offsets_;
    }
    auto* outer = trace ? &measured.outer : nullptr;
    const float* result = logits_.data_f32();
    ThreadPool::CallerBinding caller(executor.pool_.get());
    std::size_t staged = 0;
    try {
        for (const auto& chunk : chunks) {
            auto& ctx = *chunk.context;
            ctx.kv_->begin_append(ctx.length_, chunk.tokens, chunk.count);
            ++staged;
        }
        DecodeContext::Batch batch{*this,
                                   nullptr,
                                   {},
                                   chunks.data(),
                                   {parallel_attention, optimize_prefill, ffn_tile, dispatch}};
        executor.forward_chunk(executor,
                               tokens_.data(),
                               initial ? 0 : executor.length_,
                               total,
                               AppendMode::Prefill,
                               outer,
                               &batch,
                               trace ? &measured : nullptr);
        StageTimer norm(outer);
        if (initial && plan.segments)
            plan.segments->group(0);
        // Compact final hidden rows in place. Each source is at or after its
        // destination and no later source can be overwritten.
        const auto width = plan.hidden_width();
        auto* data = input_.data_f32();
        for (std::size_t j = 0; j < chunks.size(); ++j) {
            const auto src = offsets_[j + 1] - 1;
            if (src != j)
                std::copy_n(data + src * width, width, data + j * width);
        }
        auto last = hidden_.narrow(0, 0, chunks.size());
        plan.normalize(last, input_.narrow(0, 0, chunks.size()), plan.norm);
        norm.finish(&DecodeProfile::norm_ns);
        auto output = logits_.narrow(0, 0, chunks.size());
        executor.project_logits(last, output, AppendMode::Prefill, outer, &batch);
    } catch (...) {
        while (staged)
            chunks[--staged].context->kv_->rollback();
        throw;
    }
    for (const auto& chunk : chunks) {
        chunk.context->kv_->commit();
        chunk.context->length_ += chunk.count;
    }
    if (trace)
        *trace = std::move(measured);
    return result;
}

const float* DecodeBatchWorkspace::decode(const std::vector<DecodeBatchRow>& rows,
                                          DecodeBatchProfile* trace) {
    if (rows.empty() || !rows.front().context)
        throw std::invalid_argument("empty decode batch");
    auto& executor = *rows.front().context;
    const auto& plan = *executor.weights_;
    const auto vocab = plan.embedding.shape()[0];
    std::unordered_set<DecodeContext*> seen;
    for (const auto& row : rows) {
        auto* ctx = row.context;
        if (!ctx || !seen.insert(ctx).second || !ctx->length_ ||
            ctx->length_ >= static_cast<std::size_t>(plan.capacity) || row.token < 0 ||
            row.token >= vocab)
            throw std::invalid_argument("invalid decode row");
        if (ctx->weights_ != executor.weights_ || ctx->pool_ != executor.pool_ ||
            ctx->w8a8_kernel() != executor.w8a8_kernel() ||
            ctx->decode_teams_ != executor.decode_teams_ ||
            ctx->parallel_attention_ != executor.parallel_attention_ ||
            ctx->joint_decode_ != executor.joint_decode_ || ctx->use_gemv_ != executor.use_gemv_)
            throw std::invalid_argument("incompatible decode contexts");
    }

    const auto n = static_cast<std::int64_t>(rows.size());
    const bool gemm = n > 1 && executor.w8a8_ && plan.llama->layout == WeightLayout::Int8Panel64 &&
                      plan.head.layout() == WeightLayout::Int8Panel64;
    ensure(executor, rows.size(), rows.size(), gemm);
    const auto teams = gemm ? executor.batch_teams(rows.size()) : executor.decode_teams_;
    if (gemm) {
        for (const auto& row : rows)
            if (row.context->batch_teams(rows.size()) != teams)
                throw std::invalid_argument("incompatible batch thread settings");
    }
    DecodeBatchProfile measured;
    if (trace) {
        measured.layers.resize(plan.layers.size());
        measured.teams = teams;
    }
    auto* outer = trace ? &measured.outer : nullptr;
    auto* active = trace ? &measured : nullptr;
    const float* result = logits_.data_f32();
    ThreadPool::CallerBinding caller(executor.pool_.get());
    std::size_t staged = 0;
    try {
        // Claim prepared transactions in scheduler order before any batched projection.
        for (const auto& item : rows) {
            auto& ctx = *item.context;
            ctx.kv_->begin_append(ctx.length_, &item.token, 1);
            ++staged;
            if (ctx.kv_->write_limit(ctx.length_, 1) != 1)
                throw std::logic_error("invalid decode write limit");
            if (gemm)
                continue;
            executor.forward_chunk(ctx,
                                   &item.token,
                                   static_cast<std::int64_t>(ctx.length_),
                                   1,
                                   AppendMode::Decode,
                                   outer,
                                   nullptr,
                                   active);
            StageTimer norm(outer);
            auto last = hidden_.narrow(0, static_cast<std::int64_t>(staged - 1), 1);
            plan.normalize(last, executor.input_.narrow(0, 0, 1), plan.norm);
            norm.finish(&DecodeProfile::norm_ns);
        }
        if (gemm) {
            DecodeContext::Batch batch{*this, rows.data(), teams};
            executor.forward_chunk(executor,
                                   nullptr,
                                   static_cast<std::int64_t>(executor.length_),
                                   n,
                                   AppendMode::Decode,
                                   outer,
                                   &batch,
                                   active);
            StageTimer norm(outer);
            auto last = hidden_.narrow(0, 0, n);
            auto output = logits_.narrow(0, 0, n);
            plan.normalize(last, input_.narrow(0, 0, n), plan.norm);
            norm.finish(&DecodeProfile::norm_ns);
            executor.project_logits(last, output, AppendMode::Decode, outer, &batch);
        } else {
            for (std::int64_t i = 0; i < n; ++i) {
                auto output = logits_.narrow(0, i, 1);
                executor.project_logits(hidden_.narrow(0, i, 1), output, AppendMode::Decode, outer);
            }
        }
    } catch (...) {
        while (staged)
            rows[--staged].context->kv_->rollback();
        throw;
    }
    for (const auto& row : rows) {
        row.context->kv_->commit();
        ++row.context->length_;
    }
    if (trace)
        *trace = std::move(measured);
    return result;
}

} // namespace tinyinfer::cpu
