#pragma once

#include <cstddef>
#include <limits>
#include <memory>
#include <string>
#include <vector>

#include "tinyinfer/backend/cpu/gemm_epilogue.h"
#include "tinyinfer/model/model.h"

namespace tinyinfer {

class ExecutionContext;
namespace detail {
struct CpuExecutionPlanState;
}

// Explicit alternatives support semantic/performance comparisons on the same plan.
enum class CpuGemmEpilogueMode { Legacy, Specialized, Fused, Auto };
struct CpuExecutionPlanOptions {
    CpuGemmEpilogueMode gemm_epilogue{CpuGemmEpilogueMode::Auto};
    bool enable_contiguous_add{true};
    bool enable_width4_layer_norm{true};
};

enum class CpuExecutionPath { PackedConstantRhs, ExistingKernel, ContiguousAdd, Width4LayerNorm };

struct CpuExecutionStep {
    NodeId node{kInvalidNodeId};
    OpType op{OpType::Add};
    CpuExecutionPath path{CpuExecutionPath::ExistingKernel};
    std::size_t packed_weight_index{std::numeric_limits<std::size_t>::max()};
    std::string fallback_reason;
    bool transpose_a{false};
    bool relu{false};
    float alpha{1.0F};
    float beta{1.0F};
    cpu::GemmEpilogue epilogue;
    CpuGemmEpilogueMode epilogue_mode{CpuGemmEpilogueMode::Legacy};
    bool automatic_epilogue{false};
    // Auto is resolved at preparation; runtime bias strides may still fall back.
    std::string epilogue_selection_reason;
    std::size_t add_elements{0};
    std::size_t norm_rows{0};
    float norm_epsilon{1e-5F};
};

// Owns a model snapshot, order, memory plan, and immutable packed CPU weights.
// No Graph/Tensor accessor is exposed: even a const Tensor's Buffer can be mutable.
class CpuExecutionContext;
class CpuExecutionPlan {
public:
    explicit CpuExecutionPlan(const Model& model, CpuExecutionPlanOptions options = {});
    CpuExecutionPlan(const CpuExecutionPlan&) = default;
    CpuExecutionPlan& operator=(const CpuExecutionPlan&) = default;

    CpuExecutionContext create_context() const;
    ValueId input_id(const std::string& name) const;
    ValueId output_id(const std::string& name) const;
    const std::vector<Model::NamedValue>& inputs() const;
    const std::vector<Model::NamedValue>& outputs() const;
    TensorSpec input_spec(ValueId id) const;
    const std::vector<CpuExecutionStep>& steps() const;
    std::size_t pack_count() const;
    std::size_t packed_weight_bytes() const;
    std::size_t activation_bytes() const;

private:
    std::shared_ptr<const detail::CpuExecutionPlanState> state_;
};

// A movable, non-copyable session with private mutable activation storage.
// It keeps its plan alive; output() returns an independent Tensor copy.
class CpuExecutionContext {
public:
    ~CpuExecutionContext();
    CpuExecutionContext(CpuExecutionContext&&) noexcept;
    CpuExecutionContext& operator=(CpuExecutionContext&&) noexcept;
    CpuExecutionContext(const CpuExecutionContext&) = delete;
    CpuExecutionContext& operator=(const CpuExecutionContext&) = delete;

    void bind_input(ValueId id, Tensor value);
    void bind_input(const std::string& name, Tensor value);
    void run();
    // Execute once, overwriting one duration in microseconds per plan step.
    void run_profiled(std::vector<double>& step_us);
    Tensor output(ValueId id) const;
    Tensor output(const std::string& name) const;
    std::size_t run_count() const noexcept {
        return runs_;
    }
    std::size_t fused_gemm_count() const noexcept {
        return fused_gemms_;
    }
    std::size_t specialized_gemm_count() const noexcept {
        return specialized_gemms_;
    }
    std::size_t contiguous_add_count() const noexcept {
        return contiguous_adds_;
    }
    std::size_t width4_layer_norm_count() const noexcept {
        return width4_norms_;
    }
    std::size_t runtime_pack_count() const noexcept {
        return runtime_packs_;
    }

private:
    friend class CpuExecutionPlan;
    explicit CpuExecutionContext(std::shared_ptr<const detail::CpuExecutionPlanState> state);
    void require_live() const;
    template <bool Profile> void run_impl(double* step_us);

    // Keep state before context so destruction releases graph references first.
    std::shared_ptr<const detail::CpuExecutionPlanState> state_;
    std::unique_ptr<ExecutionContext> context_;
    std::size_t runs_{0};
    std::size_t runtime_packs_{0};
    std::size_t fused_gemms_{0};
    std::size_t specialized_gemms_{0};
    std::size_t contiguous_adds_{0};
    std::size_t width4_norms_{0};
};

} // namespace tinyinfer
