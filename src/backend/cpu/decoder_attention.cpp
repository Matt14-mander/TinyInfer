#include "decoder_attention.h"
#include "decode_timer.h"
#include "tinyinfer/ops/basic_ops.h"
#include <atomic>
#include <stdexcept>

namespace tinyinfer::cpu {

using decode_detail::attend_head;
using decode_detail::normalize_scores;
using decode_detail::StageTimer;

void DecodeContext::attend(const DecoderKvRows& prefix,
                           const Tensor& query,
                           Tensor& mixed,
                           std::int64_t visible,
                           DecodeProfile* profile) {
    const auto& w = *weights_;
    const auto d = w.head_width;
    auto scores = scores_.narrow(0, 0, visible).view({1, visible});
    auto probabilities = probabilities_.narrow(0, 0, visible).view({1, visible});
    const auto& keys = prefix.keys;
    const auto& values = prefix.values;
    // One strided K/V view per group. Only Q and the output advance per head.
    std::int64_t offset = 0;
    for (std::int64_t kv = 0; kv < w.kv_width; kv += d) {
        auto k = keys.narrow(1, kv, d);
        k.transpose(0, 1);
        auto v = values.narrow(1, kv, d);
        for (std::int64_t q = 0; q < w.group_size; ++q, offset += d) {
            matmul_strided(query.narrow(1, offset, d), k, scores);
            for (std::size_t j = 0; j < scores.numel(); ++j)
                scores.at(j) *= w.attention_scale;
            StageTimer softmax(profile);
            ops::softmax_out(probabilities, scores);
            softmax.finish(&DecodeProfile::softmax_ns);
            auto out = mixed.narrow(0, offset, d).view({1, d});
            matmul_strided(probabilities, v, out);
        }
    }
}

void DecodeContext::attend_segments(DecoderKvSegments spans,
                                    const Tensor& query,
                                    Tensor& mixed,
                                    std::int64_t visible,
                                    DecodeProfile* profile) {
    const auto& w = *weights_;
    const auto d = w.head_width;
    auto scores = scores_.narrow(0, 0, visible).view({1, visible});
    auto probabilities = probabilities_.narrow(0, 0, visible).view({1, visible});
    auto* logits = scores.data_f32();
    for (std::int64_t offset = 0; offset < w.hidden_width(); offset += d) {
        attend_head(w,
                    spans,
                    visible,
                    offset / d,
                    query.data_f32() + offset,
                    mixed.data_f32() + offset,
                    logits,
                    [&] {
                        StageTimer softmax(profile);
                        ops::softmax_out(probabilities, scores);
                        softmax.finish(&DecodeProfile::softmax_ns);
                        return probabilities.data_f32();
                    });
    }
}

void DecodeContext::attend_parallel(AttentionWorkspace& scratch,
                                    const Tensor& queries,
                                    Tensor& output,
                                    std::size_t team,
                                    DecodeProfile* profile,
                                    bool prefill) {
    const auto& w = *weights_;
    const auto heads = static_cast<std::size_t>(w.hidden_width() / w.head_width);
    const auto count = static_cast<std::size_t>(queries.shape()[0]) * heads;
    const auto* input = queries.data_f32();
    auto* mixed = output.data_f32();
    auto* scores = scratch.scores.data_f32();
    const auto stride = scratch.scores.shape()[1];
    // Prefill traverses expensive queries first. Claim a whole GQA group
    // when enough groups remain to keep the team busy. Each head retains
    // its own output and logical KV reduction order.
    const bool balance =
        prefill || (pool_->load_aware() && count >= team * 4 &&
                    std::any_of(scratch.rows.begin(),
                                scratch.rows.begin() + queries.shape()[0],
                                [](const auto& row) { return row.visible >= 256; }));
    const std::size_t group = prefill && count / w.group_size >= team * 4 ? w.group_size : 1;
    std::atomic<std::size_t> next{0};
    auto run = [&](std::size_t first, std::size_t last) {
        for (auto lane = first; lane < last; ++lane) {
            auto* logits = scores + lane * stride;
            DecodeProfile local;
            auto claim = [&] { return next.fetch_add(group, std::memory_order_relaxed); };
            for (auto task = balance ? claim() : lane; task < count;
                 task = balance ? claim() : task + team) {
                const auto token = task / heads;
                const auto& row = scratch.rows[prefill ? scratch.queries[token].request : token];
                const auto visible = prefill ? scratch.queries[token].visible : row.visible;
                const auto index = prefill ? scratch.queries[token].row : token;
                const DecoderKvSegments spans{row.spans.data(), row.spans.size()};
                const auto first_head = task % heads;
                for (auto h = first_head; h < first_head + group; ++h) {
                    const auto offset = (index * heads + h) * w.head_width;
                    attend_head(w, spans, visible, h, input + offset, mixed + offset, logits, [&] {
                        StageTimer softmax(profile ? &local : nullptr);
                        normalize_scores(logits, visible);
                        softmax.finish(&DecodeProfile::softmax_ns);
                        return logits;
                    });
                }
            }
            if (profile)
                scratch.softmax_ns[lane] = local.softmax_ns;
        }
    };
    pool_->parallel_for(team, run, team);
    if (profile) {
        profile->attention_threads = std::max(profile->attention_threads, team);
        // Concurrent lane times overlap. Report the largest lane subtotal.
        profile->softmax_ns +=
            *std::max_element(scratch.softmax_ns.begin(), scratch.softmax_ns.begin() + team);
    }
}

} // namespace tinyinfer::cpu
