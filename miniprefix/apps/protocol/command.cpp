#include "command.h"
#include <sstream>
#include <stdexcept>
namespace miniprefix::protocol {
namespace {
int integer(std::istringstream& in) {
    int n;
    if (!(in >> n))
        throw std::invalid_argument("missing integer");
    return n;
}
std::vector<TokenId> tokens(std::istringstream& in, int count) {
    if (count < 1 || count > 131072)
        throw std::invalid_argument("invalid token count");
    std::vector<TokenId> result;
    for (int i = 0; i < count; ++i)
        result.push_back(integer(in));
    return result;
}
} // namespace
Command parse(const std::string& line) {
    std::istringstream in(line);
    std::string op;
    in >> op;
    if (op == "SUBMIT" || op == "SUBMIT_TIMEOUT" || op == "SUBMIT_SAMPLE") {
        int id = integer(in), limit = integer(in), eos = integer(in);
        int timeout = op == "SUBMIT" ? 0 : integer(in);
        if (timeout < 0)
            throw std::invalid_argument("invalid timeout");
        Command c{Kind::Submit};
        auto& generation = c.request.generation;
        if (op == "SUBMIT_SAMPLE" && !(in >> generation.temperature >> generation.top_p))
            throw std::invalid_argument("missing temperature or top_p");
        int count = integer(in);
        if (id < 1 || limit < 1)
            throw std::invalid_argument("invalid request");
        c.request.id = std::to_string(id);
        c.request.prompt_token_ids = tokens(in, count);
        generation.max_new_tokens = limit;
        c.request.timeout_ms = timeout;
        if (eos >= 0)
            generation.eos_token_id = eos;
        else if (eos != -1)
            throw std::invalid_argument("invalid EOS");
        return c;
    }
    if (op == "FORWARD" || op == "REUSE") {
        Command c{op == "FORWARD" ? Kind::Forward : Kind::Reuse};
        c.id = integer(in);
        int count = integer(in);
        c.input = tokens(in, count);
        if (c.id < 1)
            throw std::invalid_argument("invalid diagnostic sequence");
        return c;
    }
    if (op == "CANCEL" || op == "CACHE" || op == "RELEASE") {
        Command c{op == "CANCEL" ? Kind::Cancel : (op == "CACHE" ? Kind::Cache : Kind::Release)};
        c.id = integer(in);
        return c;
    }
    if (op == "LIFECYCLE_STATS")
        return {Kind::LifecycleStats};
    if (op == "STEP")
        return {Kind::Step};
    if (op == "SCHEDULING_STATS")
        return {Kind::SchedulingStats};
    if (op == "STEP_STATS")
        return {Kind::StepStats};
    if (op == "CLEAR_PREFIX")
        return {Kind::ClearPrefix};
    if (op == "COST_STATS")
        return {Kind::CostStats};
    if (op == "PREFILL_STATS")
        return {Kind::PrefillStats};
    if (op == "DECODE_STATS")
        return {Kind::DecodeStats};
    if (op == "EXEC_STATS")
        return {Kind::ExecutionStats};
    if (op == "GRAPH_STATS")
        return {Kind::GraphStats};
    if (op == "COST_TIMING" || op == "EXEC_TIMING") {
        Command c{op == "COST_TIMING" ? Kind::CostTiming : Kind::ExecutionTiming};
        c.id = integer(in);
        if (c.id != 0 && c.id != 1)
            throw std::invalid_argument("invalid timing flag");
        return c;
    }
    if (op == "SAMPLE_BYTES")
        return {Kind::SampleBytes};
    if (op == "STATS")
        return {Kind::Stats};
    if (op == "QUIT")
        return {Kind::Quit};
    throw std::invalid_argument("unknown command");
}
} // namespace miniprefix::protocol
