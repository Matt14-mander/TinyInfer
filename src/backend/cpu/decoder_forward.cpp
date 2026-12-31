#include "decode_timer.h"
#include "decoder_attention.h"
#include "packed_checkpoint.h"
#include "tinyinfer/ops/basic_ops.h"
#include "tinyinfer/ops/rms_norm.h"
#include "tinyinfer/ops/rope.h"
#include "tinyinfer/ops/swiglu.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <limits>
#include <stdexcept>

#if defined(__AVX2__)
#include <immintrin.h>
#endif

namespace tinyinfer::cpu {

using decode_detail::attend_head;
using decode_detail::normalize_scores;
using decode_detail::StageTimer;

namespace {
// Rotate one contiguous row with the split-half convention used by rope_out.
void rotate_heads(float* data, std::size_t width, const float* cs, std::size_t dim) {
    const auto half = dim / 2;
    for (std::size_t h = 0; h < width; h += dim) {
        float* lo = data + h;
        float* hi = lo + half;
        std::size_t j = 0;
#if defined(__AVX2__)
        for (; j + 8 <= half; j += 8) {
            const auto a = _mm256_loadu_ps(lo + j);
            const auto b = _mm256_loadu_ps(hi + j);
            const auto c = _mm256_loadu_ps(cs + j);
            const auto s = _mm256_loadu_ps(cs + half + j);
#if defined(__FMA__) && defined(__GNUC__)
            // Native GCC evaluates the sine product first in rope_out.
            // Intrinsics alone can otherwise contract the opposite product.
            _mm256_storeu_ps(lo + j, _mm256_fmsub_ps(a, c, _mm256_mul_ps(b, s)));
            _mm256_storeu_ps(hi + j, _mm256_fmadd_ps(b, c, _mm256_mul_ps(a, s)));
#else
            _mm256_storeu_ps(lo + j, _mm256_sub_ps(_mm256_mul_ps(a, c), _mm256_mul_ps(b, s)));
            _mm256_storeu_ps(hi + j, _mm256_add_ps(_mm256_mul_ps(b, c), _mm256_mul_ps(a, s)));
#endif
        }
#endif
        for (; j < half; ++j) {
            const float a = lo[j], b = hi[j], c = cs[j], s = cs[half + j];
#if defined(__FMA__) && defined(__GNUC__)
            lo[j] = std::fma(a, c, -(b * s));
            hi[j] = std::fma(b, c, a * s);
#else
            lo[j] = a * c - b * s;
            hi[j] = b * c + a * s;
#endif
        }
    }
}
} // namespace

void DecodeContext::project_w8a8(W8A8Workspace& activations,
                                 Projection projection,
                                 const PackedMatMulRhs& weights,
                                 Tensor& output,
                                 std::size_t team,
                                 DecodeProfile* profile,
                                 W8A8Tile tile,
                                 bool balance) {
    const auto index = static_cast<std::size_t>(projection);
    using Clock = std::chrono::steady_clock;
    const auto start = profile ? Clock::now() : Clock::time_point{};
    if (balance)
        activations.project_joint({{weights, output, team}}, *pool_, tile, true);
    else
        activations.project(weights, output, pool_.get(), team, tile);
    if (profile)
        profile->projection_ns[index] +=
            std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - start).count();
}

void DecodeContext::forward_chunk(DecodeContext& sequence,
                                  const std::int32_t* tokens,
                                  std::int64_t pos,
                                  std::int64_t rows,
                                  AppendMode mode,
                                  DecodeProfile* profile,
                                  Batch* batch,
                                  DecodeBatchProfile* trace) {
    auto& a8 = batch ? batch->scratch.activations_ : w8a8_;
    StageTimer timer(profile);
    if (profile) {
        ++profile->chunks;
        profile->layer_batches += weights_->layers.size();
    }
    const auto& w = *weights_;
    const auto d = w.head_width;
    auto& scratch = batch ? batch->scratch.attention_ : attention_;
    std::size_t attention_team = 0;
    const bool prefill =
        mode == AppendMode::Prefill && batch && batch->chunks && batch->policy.parallel_attention;
    const bool bulk =
        mode == AppendMode::Prefill && batch && batch->chunks && batch->policy.optimize_operators;
    const bool decode = mode == AppendMode::Decode && (batch || rows == 1);
    if ((prefill || decode) && parallel_attention_ && pool_ && pool_->size() > 1 && a8 &&
        w.llama->layout == WeightLayout::Int8Panel64) {
        const auto requests = prefill ? batch->scratch.offsets_.size() - 1 : std::size_t(rows);
        const auto heads = static_cast<std::size_t>(w.hidden_width() / d);
        const auto lanes = std::min({pool_->size(), std::size_t{8}, heads * std::size_t(rows)});
        std::size_t work = 0, longest = 0;
        bool stable = true;
        for (std::size_t j = 0; j < requests; ++j) {
            auto& ctx = prefill ? *batch->chunks[j].context
                        : batch ? *batch->items[j].context
                                : sequence;
            if (!ctx.parallel_attention_ || !ctx.kv_->stable_attention_data()) {
                stable = false;
                break;
            }
            const auto count = prefill ? batch->chunks[j].count : 1;
            longest = std::max(longest, ctx.length_ + count);
            // Saturate the triangular work estimate once even a congested
            // pool would use all lanes. Avoid overflow for very long histories.
            const auto cap = lanes * 1024;
            const auto n = std::min(count, cap);
            const auto visible = n * std::min(ctx.length_, cap) + n * (n + 1) / 2;
            work = std::min(cap, work + std::min(visible, cap) * std::min(heads, cap));
        }
        if (stable) {
            attention_team = pool_->attention_threads(
                std::min(lanes, std::max<std::size_t>(1, work / 256)), work);
            // Retain the original per-chunk path for tiny Prefills. The
            // single-lane Decode fast path assumes exactly one token per row.
            if (prefill && attention_team == 1)
                attention_team = 0;
            if (attention_team > 1) {
                if (scratch.rows.size() < requests)
                    scratch.rows.resize(requests);
                if (scratch.softmax_ns.size() < attention_team)
                    scratch.softmax_ns.resize(attention_team);
                const auto pitch = static_cast<std::int64_t>((longest + 63) / 64 * 64);
                if (scratch.scores.shape().empty() ||
                    scratch.scores.shape()[0] < std::int64_t(attention_team) ||
                    scratch.scores.shape()[1] < pitch) {
                    scratch.scores = Tensor({static_cast<std::int64_t>(lanes), pitch},
                                            DataType::Float32,
                                            input_.allocator());
                }
                if (prefill) {
                    scratch.queries.clear();
                    scratch.queries.reserve(rows);
                    for (std::size_t j = 0; j < requests; ++j) {
                        const auto& chunk = batch->chunks[j];
                        for (std::size_t k = 0; k < chunk.count; ++k)
                            scratch.queries.push_back(
                                {j,
                                 batch->scratch.offsets_[j] + k,
                                 static_cast<std::int64_t>(chunk.context->length_ + k + 1)});
                    }
                    std::sort(scratch.queries.begin(),
                              scratch.queries.end(),
                              [](const auto& a, const auto& b) { return a.visible > b.visible; });
                }
            }
        }
    }
    auto input = (batch ? batch->scratch.input_ : input_).narrow(0, 0, rows);
    auto normalized = (batch ? batch->scratch.hidden_ : normalized_).narrow(0, 0, rows);
    auto projection = (batch ? batch->scratch.projection_ : projection_).narrow(0, 0, rows);
    auto residual = (batch ? batch->scratch.residual_ : residual_).narrow(0, 0, rows);
    auto up = (batch ? batch->scratch.up_ : up_).narrow(0, 0, rows);
    auto activated = (batch ? batch->scratch.activated_ : activated_).narrow(0, 0, rows);
    for (std::int64_t r = 0; r < rows; ++r) {
        const auto token = batch && batch->items ? batch->items[r].token : tokens[r];
        if (w.segments)
            w.segments->check(token / CheckedBlocks::rows);
        const auto embedding = w.embedding.narrow(0, token, 1);
        auto dst = input.narrow(0, r, 1);
        if (w.position)
            ops::add_out(dst, embedding, w.position->narrow(0, pos + r, 1));
        else
            std::copy_n(embedding.data<float>(), dst.numel(), dst.data<float>());
    }
    timer.finish(&DecodeProfile::embedding_ns);
    // Share one row per absolute position across requests when the window
    // is compact. Sparse histories instead use packed token offsets, so a
    // single long prefix never forces a context-sized allocation.
    std::size_t origin = 0;
    bool packed_angles = false;
    if (bulk) {
        const auto& offsets = batch->scratch.offsets_;
        origin = batch->chunks[0].context->length_;
        std::size_t end = 0;
        for (std::size_t j = 0; j + 1 < offsets.size(); ++j) {
            const auto& chunk = batch->chunks[j];
            origin = std::min(origin, chunk.context->length_);
            end = std::max(end, chunk.context->length_ + chunk.count);
        }
        packed_angles = end - origin > std::size_t(rows);
        const auto size = packed_angles ? std::size_t(rows) : end - origin;
        scratch.rotary.resize(size * d);
        const auto half = d / 2;
        for (std::int64_t k = 0; k < half; ++k) {
            const float divisor = std::pow(w.llama->rope_theta, float(k) / float(half));
            auto fill = [&](std::size_t r, std::size_t position) {
                const float angle = float(position) / divisor;
                auto* cs = scratch.rotary.data() + r * d;
                cs[k] = std::cos(angle);
                cs[k + half] = std::sin(angle);
            };
            if (!packed_angles) {
                for (std::size_t r = 0; r < size; ++r)
                    fill(r, origin + r);
            } else {
                for (std::size_t j = 0; j + 1 < offsets.size(); ++j)
                    for (auto r = offsets[j]; r < offsets[j + 1]; ++r)
                        fill(r, batch->chunks[j].context->length_ + (r - offsets[j]));
            }
        }
        timer.finish(&DecodeProfile::rope_ns);
    }
    auto prepare = [&](const Tensor& x) {
        if (!a8)
            return;
        StageTimer quantization(profile);
        a8->quantize(x, bulk ? pool_.get() : nullptr);
        quantization.finish(&DecodeProfile::quantize_ns);
        if (profile)
            ++profile->activation_quantizations;
    };
    auto team = [&](Projection kind) {
        const auto& teams = batch ? batch->teams : decode_teams_;
        return mode == AppendMode::Decode ? teams[static_cast<std::size_t>(kind)] : 0;
    };
    const bool joint_prefill =
        bulk && pool_ && pool_->size() > 1 && batch->policy.dispatch != PrefillDispatch::Separate;
    const bool balance = joint_prefill && batch->policy.dispatch == PrefillDispatch::Balanced;
    auto project =
        [&](Projection kind, const Tensor& x, const PackedMatMulRhs& weights, Tensor& out) {
            if (a8)
                project_w8a8(*a8,
                             kind,
                             weights,
                             out,
                             team(kind),
                             profile,
                             W8A8Tile::Baseline,
                             balance && kind == Projection::Output);
            else if (rows == 1 && use_gemv_ && weights.layout() != WeightLayout::RowMajor)
                gemv_packed_simd(x, weights, out, pool_.get());
            else if (rows > 1 && use_prefill_gemm_)
                prefill_packed_simd(x, weights, out, use_short_prefill_, pool_.get());
            else
                matmul_packed_simd(x, weights, out, {}, pool_.get());
        };
    const bool joint = joint_prefill || (joint_decode_ && mode == AppendMode::Decode && a8 &&
                                         pool_ && pool_->size() > 1);
    auto project_ffn =
        [&](Projection kind, const Tensor& x, const PackedMatMulRhs& weights, Tensor& out) {
            if (bulk)
                project_w8a8(
                    *a8, kind, weights, out, team(kind), profile, batch->policy.ffn_tile, balance);
            else if (!a8 && use_gemv_ && rows == 1)
                gemv_packed_simd(x, weights, out, pool_.get());
            else
                project(kind, x, weights, out);
        };
    for (std::size_t i = 0; i < w.layers.size(); ++i) {
        if (trace) {
            profile = &trace->layers[i];
            timer.redirect(profile);
        }
        // Dense weights are covered by the first successful chunk of this context.
        const bool sample = pos == 0 && w.segments && w.segments->group(i + 1);
        using Clock = std::chrono::steady_clock;
        const auto begin = sample ? Clock::now() : Clock::time_point{};
        const auto& layer = w.layers[i];
        // Consume the previous Down projection before Q overwrites it.
        // Keep the next layer's weight access behind its validation barrier.
        if (bulk && i && layer.attention_norm.is_contiguous())
            ops::add_rms_norm_out(input,
                                  normalized,
                                  residual,
                                  projection,
                                  layer.attention_norm,
                                  w.llama->rms_epsilon);
        else
            w.normalize(normalized, input, layer.attention_norm);
        timer.finish(&DecodeProfile::norm_ns);
        prepare(normalized); // Shared by Q, K and V.
        if (!batch && mode == AppendMode::Prefill)
            timer.finish(&DecodeProfile::qkv_ns);
        auto [key_rows, value_rows] = batch
                                          ? DecoderKvRows{batch->scratch.keys_.narrow(0, 0, rows),
                                                          batch->scratch.values_.narrow(0, 0, rows)}
                                          : sequence.kv_->writable(i, pos, rows);
        if (!batch && mode == AppendMode::Prefill)
            timer.finish(&DecodeProfile::kv_write_ns);
        if (joint) {
            StageTimer dispatch(profile);
            a8->project_joint({{layer.query, projection, team(Projection::Query)},
                               {layer.key, key_rows, team(Projection::Key)},
                               {layer.value, value_rows, team(Projection::Value)}},
                              *pool_,
                              W8A8Tile::Baseline,
                              balance);
            dispatch.finish(&DecodeProfile::joint_qkv_ns);
            if (profile)
                ++profile->joint_groups;
        } else {
            project(Projection::Query, normalized, layer.query, projection);
            project(Projection::Key, normalized, layer.key, key_rows);
            project(Projection::Value, normalized, layer.value, value_rows);
        }
        if (layer.bias) {
            ops::add_out(projection, projection, layer.bias->query);
            ops::add_out(key_rows, key_rows, layer.bias->key);
            ops::add_out(value_rows, value_rows, layer.bias->value);
        }
        timer.finish(&DecodeProfile::qkv_ns);
        auto attend_chunk = [&](DecodeContext& ctx,
                                std::int64_t position,
                                std::int64_t count,
                                Tensor& queries,
                                Tensor& keys,
                                Tensor& output,
                                std::size_t row) {
            ctx.projected_rows_ += count;
            if (w.llama) {
                // Rotate only the incoming keys. Cached rows already encode their positions.
                if (mode == AppendMode::Decode && count == 1) {
                    if (!keys.is_contiguous() || keys.numel() != std::size_t(w.kv_width))
                        throw std::logic_error("invalid decode key row");
                    // Rebuild on every forward, including retries and reordered batches.
                    if (i == 0 && row == 0)
                        scratch.rotary.resize(std::size_t(rows) * d);
                    auto* cs = scratch.rotary.data() + row * d;
                    if (i == 0) {
                        const auto half = d / 2;
                        for (std::int64_t j = 0; j < half; ++j) {
                            const float divisor =
                                std::pow(w.llama->rope_theta, float(j) / float(half));
                            const float angle = float(position) / divisor;
                            cs[j] = std::cos(angle);
                            cs[half + j] = std::sin(angle);
                        }
                    }
                    rotate_heads(queries.data_f32(), queries.numel(), cs, d);
                    rotate_heads(keys.data_f32(), keys.numel(), cs, d);
                } else if (bulk && keys.is_contiguous()) {
                    const auto base = packed_angles ? batch->scratch.offsets_[row] +
                                                          (std::size_t(position) - ctx.length_)
                                                    : std::size_t(position) - origin;
                    for (std::int64_t t = 0; t < count; ++t) {
                        const auto* cs = scratch.rotary.data() + (base + t) * d;
                        rotate_heads(
                            queries.data_f32() + t * w.hidden_width(), w.hidden_width(), cs, d);
                        rotate_heads(keys.data_f32() + t * w.kv_width, w.kv_width, cs, d);
                    }
                } else {
                    ops::rope_out(
                        queries, queries, w.hidden_width() / d, position, w.llama->rope_theta);
                    ops::rope_out(keys, keys, w.kv_width / d, position, w.llama->rope_theta);
                }
                timer.finish(&DecodeProfile::rope_ns);
            }

            // Earlier page slices have completed RoPE. Snapshot the entire
            // request only at its final slice, before another store can reuse
            // the borrowed descriptor array. Each query carries its causal end.
            if (prefill && attention_team > 1 &&
                std::size_t(position + count) < ctx.length_ + batch->chunks[row].count)
                return;
            const auto spans = ctx.kv_->segments(i, position + count);
            if (spans.count) {
                if (!spans.data)
                    throw std::logic_error("missing KV segments");
                auto remaining = position + count;
                for (std::size_t s = 0; s < spans.count; ++s) {
                    const auto& span = spans.data[s];
                    if (!span.keys || !span.values || span.rows <= 0 || span.rows > remaining)
                        throw std::logic_error("invalid KV segment");
                    remaining -= span.rows;
                }
                if (remaining)
                    throw std::logic_error("incomplete KV segments");
            }
            if (attention_team == 1) {
                // With no dispatch, borrowed descriptors are valid until the
                // next row. Reuse sequence scratch and skip the snapshot.
                const auto visible = position + 1;
                auto segments = spans;
                DecoderKvSegment dense{};
                if (!segments.count) {
                    const auto prefix = ctx.kv_->prefix(i, visible);
                    dense = {prefix.keys.data_f32(), prefix.values.data_f32(), visible};
                    segments = {&dense, 1};
                }
                auto* logits = scores_.data_f32();
                auto* out = output.data_f32();
                const auto* input_row = queries.data_f32();
                for (std::int64_t offset = 0; offset < w.hidden_width(); offset += d) {
                    attend_head(w,
                                segments,
                                visible,
                                offset / d,
                                input_row + offset,
                                out + offset,
                                logits,
                                [&] {
                                    StageTimer softmax(profile);
                                    normalize_scores(logits, visible);
                                    softmax.finish(&DecodeProfile::softmax_ns);
                                    return logits;
                                });
                }
                timer.finish(&DecodeProfile::attention_ns);
                return;
            }
            if (attention_team > 1) {
                // Snapshot descriptors on the submitting thread. Workers never
                // access the KV manager, the mutable page table or transaction.
                auto& dst = scratch.rows[row];
                dst.visible = position + count;
                if (spans.count)
                    dst.spans.assign(spans.data, spans.data + spans.count);
                else {
                    const auto prefix = ctx.kv_->prefix(i, dst.visible);
                    dst.spans.assign(
                        1, {prefix.keys.data_f32(), prefix.values.data_f32(), dst.visible});
                }
                timer.finish(&DecodeProfile::attention_ns);
                return;
            }
            // Q/K/V are projected for the entire chunk, but a query cannot see future rows.
            for (std::int64_t r = 0; r < count; ++r) {
                auto mixed = output.narrow(0, r, 1).view({w.hidden_width()});
                const auto visible = position + r + 1;
                auto query = queries.narrow(0, r, 1);
                if (spans.count)
                    attend_segments(spans, query, mixed, visible, profile);
                else
                    attend(ctx.kv_->prefix(i, visible), query, mixed, visible, profile);
            }
            timer.finish(&DecodeProfile::attention_ns);
        };
        if (batch && batch->chunks) {
            // GEMM rows are compact. Only the KV scatter needs to split at page
            // boundaries. Each query sees its own committed history and causal
            // prefix, independent of the other requests in the flat matrix.
            const auto& offsets = batch->scratch.offsets_;
            for (std::size_t j = 0; j + 1 < offsets.size(); ++j) {
                auto& ctx = *batch->chunks[j].context;
                for (auto r = offsets[j]; r < offsets[j + 1];) {
                    const auto position = ctx.length_ + (r - offsets[j]);
                    const auto remaining = offsets[j + 1] - r;
                    const auto count = ctx.kv_->write_limit(position, remaining);
                    if (!count || count > remaining)
                        throw std::logic_error("invalid prefill write limit");
                    auto dst = ctx.kv_->writable(i, position, count);
                    std::copy_n(key_rows.data_f32() + r * w.kv_width,
                                count * w.kv_width,
                                dst.keys.data_f32());
                    std::copy_n(value_rows.data_f32() + r * w.kv_width,
                                count * w.kv_width,
                                dst.values.data_f32());
                    auto query = projection.narrow(0, r, count);
                    auto mixed = normalized.narrow(0, r, count);
                    timer.finish(&DecodeProfile::kv_write_ns);
                    attend_chunk(ctx, position, count, query, dst.keys, mixed, j);
                    r += count;
                }
            }
        } else if (batch) {
            // Scatter only this layer's new K/V. Each row has its own RoPE
            // offset and page table. Consume borrowed spans before the next write.
            for (std::int64_t r = 0; r < rows; ++r) {
                auto& ctx = *batch->items[r].context;
                const auto position = static_cast<std::int64_t>(ctx.length_);
                auto dst = ctx.kv_->writable(i, position, 1);
                std::copy_n(
                    key_rows.data<float>() + r * w.kv_width, w.kv_width, dst.keys.data<float>());
                std::copy_n(value_rows.data<float>() + r * w.kv_width,
                            w.kv_width,
                            dst.values.data<float>());
                auto query = projection.narrow(0, r, 1);
                auto mixed = normalized.narrow(0, r, 1);
                attend_chunk(ctx, position, 1, query, dst.keys, mixed, r);
            }
        } else {
            attend_chunk(sequence, pos, rows, projection, key_rows, normalized, 0);
        }
        if (attention_team > 1) {
            attend_parallel(scratch, projection, normalized, attention_team, profile, prefill);
            timer.finish(&DecodeProfile::attention_ns);
        }
        prepare(normalized); // Attention overwrote the normalized input.
        project(Projection::Output, normalized, layer.output, projection);
        timer.finish(&DecodeProfile::output_ns);
        if (w.llama && layer.ffn_norm.is_contiguous()) {
            // Attribute the fused stage to norm_ns. Compare norm + residual
            // across versions to include the same operations.
            ops::add_rms_norm_out(
                residual, normalized, input, projection, layer.ffn_norm, w.llama->rms_epsilon);
        } else {
            ops::add_out(residual, input, projection);
            timer.finish(&DecodeProfile::residual_ns);
            w.normalize(normalized, residual, layer.ffn_norm);
        }
        timer.finish(&DecodeProfile::norm_ns);
        prepare(normalized); // Shared by Up and Gate.
        if (joint && layer.gate) {
            StageTimer dispatch(profile);
            a8->project_joint({{layer.up, up, team(Projection::Up)},
                               {*layer.gate, activated, team(Projection::Gate)}},
                              *pool_,
                              joint_prefill ? batch->policy.ffn_tile : W8A8Tile::Baseline,
                              balance);
            dispatch.finish(&DecodeProfile::joint_up_gate_ns);
            if (profile)
                ++profile->joint_groups;
        } else {
            project_ffn(Projection::Up, normalized, layer.up, up);
            if (layer.gate)
                project_ffn(Projection::Gate, normalized, *layer.gate, activated);
        }
        timer.finish(&DecodeProfile::up_gate_ns);
        if (bulk && layer.gate) {
            auto activate = [&](std::size_t first, std::size_t last) {
                auto gate = activated.narrow(0, first, last - first);
                ops::swiglu_batch_out(gate, up.narrow(0, first, last - first));
            };
            if (pool_ && pool_->size() > 1 && rows > 1 && activated.numel() >= 16384)
                pool_->parallel_for(
                    rows, activate, std::min<std::size_t>(8, activated.numel() / 8192));
            else
                activate(0, rows);
        } else if (layer.gate) {
            ops::swiglu_out(activated, activated, up);
        } else {
            ops::relu_out(activated, up);
        }
        timer.finish(&DecodeProfile::activation_ns);
        prepare(activated);
        project_ffn(Projection::Down, activated, layer.down, projection);
        timer.finish(&DecodeProfile::down_ns);
        if (!bulk || i + 1 == w.layers.size() || !w.layers[i + 1].attention_norm.is_contiguous()) {
            ops::add_out(input, residual, projection);
            timer.finish(&DecodeProfile::residual_ns);
        }
        if (sample)
            w.segments->computed(
                i + 1,
                std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - begin).count());
    }
}

} // namespace tinyinfer::cpu
