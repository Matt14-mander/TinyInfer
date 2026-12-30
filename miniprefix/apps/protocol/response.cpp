#include "response.h"
#include <iomanip>
namespace miniprefix::protocol {
void ready(std::ostream& out, int vocabulary, int eos, int context, const std::string& backend) {
    out << "READY MINIPREFIX 3 " << vocabulary << ' ' << eos << ' ' << context << ' ' << backend
        << '\n'
        << std::flush;
}
void ok(std::ostream& out) {
    out << "OK\n";
}
void count(std::ostream& out, std::size_t value) {
    out << "OK " << value << '\n';
}
void logits(std::ostream& out, const std::vector<float>& values) {
    out << "OK" << std::setprecision(9);
    for (float v : values)
        out << ' ' << v;
    out << '\n';
}
void events(std::ostream& out, const std::vector<GenerationEvent>& batch) {
    out << "OK " << batch.size();
    for (const auto& e : batch)
        out << ' ' << e.request_id << ' ' << (e.token_id ? *e.token_id : -1) << ' '
            << (e.finish_reason ? static_cast<int>(*e.finish_reason) : -1);
    out << '\n';
}
void lifecycle_stats(std::ostream& out, const LifecycleStats& s) {
    out << "OK " << s.waiting << ' ' << s.active << ' ' << s.buffered_events << ' ' << s.event_slots
        << ' ' << s.tracked_ids << ' ' << s.history_ids << '\n';
}
void stats(std::ostream& out, const RunnerStats& s) {
    out << "OK " << s.live_sequences << ' ' << s.live_kv_bytes << ' ' << s.peak_kv_bytes << ' '
        << s.forward_tokens << ' ' << s.device_weight_bytes << ' ' << s.weight_uploaded_bytes << ' '
        << s.token_uploaded_bytes << ' ' << s.kv_uploaded_bytes << ' ' << s.logits_downloaded_bytes
        << ' ' << s.device_allocations << ' ' << s.device_workspace_bytes << ' '
        << s.kv_block_tokens << ' ' << s.kv_total_blocks << ' ' << s.kv_live_blocks << ' '
        << s.kv_peak_blocks << ' ' << s.kv_reserved_bytes << ' ' << s.block_table_uploaded_bytes
        << ' ' << s.block_table_device_bytes << ' ' << s.prefix_cache_capacity << ' '
        << s.kv_cached_blocks << ' ' << s.kv_cache_only_blocks << ' ' << s.prefix_hits << ' '
        << s.prefix_misses << ' ' << s.prefix_reused_tokens << ' ' << s.prefix_evictions << '\n';
}
void graph_stats(std::ostream& out, const ExecutionStats& s) {
    out << "OK " << s.graph_captures << ' ' << s.graph_launches << '\n';
}
void execution_stats(std::ostream& out, const ExecutionStats& s) {
    out << "OK " << s.forwards << ' ' << s.forward_download_ns << ' ' << s.host_forward_ns << ' '
        << s.stream_forward_ns << ' ' << s.admission_plan_ns << '\n';
}
void cost_stats(std::ostream& out, const CostStats& s) {
    out << "OK " << s.lookup_calls << ' ' << s.lookup_ns << ' ' << s.publish_calls << ' '
        << s.publish_ns << ' ' << s.cow_pages << ' ' << s.cow_bytes << ' ' << s.cow_copy_ns << ' '
        << s.cow_timed_copies << '\n';
}
void scheduling_stats(std::ostream& out, const SchedulingStats& s) {
    out << "OK " << s.fixed << ' ' << s.dynamic << ' ' << s.joint << ' ' << s.busy << ' '
        << s.pressure << ' ' << s.service << ' ' << s.plan_ns << ' ' << s.prefill_ns << ' '
        << s.decode_ns << ' ' << s.mixed_ns << ' ' << s.budget << ' ' << s.used << ' ' << s.overruns
        << ' ' << int(s.last_policy) << ' ' << int(s.last_reason) << ' ' << s.last_budget << ' '
        << s.last_target_us << ' ' << s.last_execution_ns << '\n';
}
void step_stats(std::ostream& out, const EngineStepStats& s) {
    out << "OK " << s.prefix_reused_tokens << ' ' << s.prefill_tokens << ' ' << s.decode_tokens
        << '\n';
}
void prefill_stats(std::ostream& out, const PrefillBatchStats& s) {
    out << "OK " << s.prefill_batches << ' ' << s.mixed_batches << ' ' << s.prefill_tokens << ' '
        << s.decode_tokens << ' ' << s.fallbacks << '\n';
}
void decode_stats(std::ostream& out, const DecodeBatchStats& s) {
    out << "OK " << s.batches << ' ' << s.rows << ' ' << s.fallbacks << '\n';
}
void error(std::ostream& out, const std::string& message) {
    out << "ERROR " << message << '\n';
}
} // namespace miniprefix::protocol
