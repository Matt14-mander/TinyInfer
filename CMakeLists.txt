cmake_minimum_required(VERSION 3.20)
project(TinyInfer VERSION 0.5.0 LANGUAGES CXX)

option(TINYINFER_BUILD_EXAMPLES "Build TinyInfer examples" ON)
option(TINYINFER_BUILD_TESTS "Build TinyInfer tests" ON)
option(TINYINFER_BUILD_BENCHMARKS "Build TinyInfer and MiniPrefix benchmarks and profiling tools" OFF)
option(TINYINFER_BUILD_MINIPREFIX "Build the MiniPrefix Llama engine and worker" OFF)
option(TINYINFER_BUILD_LEGACY_SERVING "Build the historical scheduler prototype and its regression tests" OFF)
option(TINYINFER_ENABLE_METAL "Build optional macOS Metal backend" OFF)
option(TINYINFER_METAL_REQUIRE_DEVICE "Fail Metal tests if no GPU is visible" OFF)
option(TINYINFER_ENABLE_NATIVE_ARCH "Enable host-specific CPU instructions" OFF)
option(TINYINFER_MSVC_INT8_FMA "Use fused W8A32 dot products on MSVC AVX2 (changes rounding)" OFF)
option(TINYINFER_ENABLE_CUDA "Build native CUDA resources and toolchain probe" OFF)
option(TINYINFER_CUDA_REQUIRE_DEVICE "Fail native CUDA tests without a device" OFF)

# Link privately so project warnings and host CPU requirements stay out of
# downstream targets. C++ flags must not be passed to the CUDA compiler.
add_library(tinyinfer_build_options INTERFACE)
if(MSVC)
    target_compile_options(tinyinfer_build_options INTERFACE
        "$<$<COMPILE_LANGUAGE:CXX>:/W4>"
        "$<$<AND:$<COMPILE_LANGUAGE:CXX>,$<BOOL:${TINYINFER_ENABLE_NATIVE_ARCH}>>:/arch:AVX2>")
else()
    target_compile_options(tinyinfer_build_options INTERFACE
        "$<$<COMPILE_LANGUAGE:CXX>:-Wall;-Wextra;-Wpedantic>"
        "$<$<AND:$<COMPILE_LANGUAGE:CXX>,$<BOOL:${TINYINFER_ENABLE_NATIVE_ARCH}>>:-march=native>")
endif()

# Keep all decoder and projection translation units on the same FP contract.
set(tinyinfer_decoder_sources
    src/backend/cpu/decoder_plan.cpp
    src/backend/cpu/decoder_attention.cpp
    src/backend/cpu/decoder_forward.cpp
    src/backend/cpu/incremental_decode.cpp
    src/backend/cpu/matmul_kernel.cpp
    src/backend/cpu/matmul_panel.cpp
    src/backend/cpu/w8a8_kernel.cpp
)

add_library(tinyinfer
    src/core/memory/allocator.cpp
    src/core/memory/arena_allocator.cpp
    src/core/memory/buffer.cpp
    src/core/memory/storage.cpp
    src/core/tensor_layout.cpp
    src/core/tensor_iterator.cpp
    src/core/reduction_iterator.cpp
    src/core/tensor.cpp
    src/ops/basic_ops.cpp
    src/ops/rms_norm.cpp
    src/ops/rope.cpp
    src/ops/silu.cpp
    src/ops/swiglu.cpp
    src/ops/conv2d.cpp
    src/ops/gemm.cpp
    src/ops/matmul.cpp
    src/ops/operator_schema.cpp
    src/graph/graph.cpp
    src/graph/graph_analysis.cpp
    src/graph/optimizer/optimization_result.cpp
    src/graph/optimizer/graph_rewriter.cpp
    src/graph/optimizer/gemm_activation_fusion_pass.cpp
    src/graph/optimizer/matmul_add_canonicalization_pass.cpp
    src/graph/optimizer/constant_folding_pass.cpp
    src/graph/optimizer/dead_code_elimination_pass.cpp
    src/graph/optimizer/no_op_pass.cpp
    src/graph/optimizer/pass_manager.cpp
    src/model/model.cpp
    src/model/mpfx.cpp
    src/backend/cpu/mpfx_decoder.cpp
    src/backend/cpu/packed_checkpoint.cpp
    src/backend/cpu/mapped_file.cpp
    src/backend/cpu/layer_warmup.cpp
    src/model/onnx/import_diagnostic.cpp
    src/model/onnx/operator_registry.cpp
    src/model/onnx/onnx_importer.cpp
    src/model/onnx/protobuf_model_parser.cpp
    src/runtime/memory_plan.cpp
    src/runtime/execution_context.cpp
    src/runtime/executor.cpp
    src/runtime/device/device_runtime.cpp
    src/backend/capability.cpp
    src/backend/cpu/cpu_backend.cpp
    src/backend/cpu/execution_plan.cpp
    src/backend/cpu/decoder_kv.cpp
    ${tinyinfer_decoder_sources}
    src/backend/cpu/projection_scheduler.cpp
    src/backend/cpu/gemm_epilogue.cpp
    src/backend/cpu/operator_registry.cpp
    src/backend/cpu/thread_pool.cpp
    src/backend/cpu/thread_affinity.cpp
)
find_package(Threads REQUIRED)
target_link_libraries(tinyinfer PUBLIC Threads::Threads PRIVATE tinyinfer_build_options)
add_library(TinyInfer::tinyinfer ALIAS tinyinfer)
target_compile_features(tinyinfer PUBLIC cxx_std_17)
target_include_directories(tinyinfer PUBLIC $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include> $<INSTALL_INTERFACE:include>)
target_include_directories(tinyinfer PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)

if(MSVC AND TINYINFER_ENABLE_NATIVE_ARCH)
    # VS 2019 can contract multiply/add under /fp:precise. Preserve the
    # same rounding in scalar, SIMD, single-request and batched decoders.
    if(MSVC_VERSION LESS 1930)
        set_source_files_properties(${tinyinfer_decoder_sources} PROPERTIES COMPILE_OPTIONS "/fp:strict")
    endif()
    if(TINYINFER_MSVC_INT8_FMA)
        target_compile_definitions(tinyinfer PRIVATE TINYINFER_MSVC_INT8_FMA)
    endif()
endif()

# SDK-free preparation metadata; this is not an executable CUDA backend.
add_library(tinyinfer_cuda_contract src/backend/cuda/operator_contract.cpp)
add_library(TinyInfer::cuda_contract ALIAS tinyinfer_cuda_contract)
target_link_libraries(tinyinfer_cuda_contract PUBLIC TinyInfer::tinyinfer PRIVATE tinyinfer_build_options)
target_compile_features(tinyinfer_cuda_contract PUBLIC cxx_std_17)

if(TINYINFER_ENABLE_CUDA)
    enable_language(CUDA)
    find_package(CUDAToolkit 12.0 REQUIRED)
    add_library(tinyinfer_cuda src/backend/cuda/cuda_runtime.cpp src/backend/cuda/kernels.cu
        src/backend/cuda/execution_plan.cpp)
    add_library(TinyInfer::cuda ALIAS tinyinfer_cuda)
    target_link_libraries(tinyinfer_cuda PUBLIC TinyInfer::tinyinfer PRIVATE tinyinfer_build_options tinyinfer_cuda_contract CUDA::cudart CUDA::cublas)
    set_target_properties(tinyinfer_cuda PROPERTIES CUDA_STANDARD 17 CUDA_STANDARD_REQUIRED YES CUDA_RUNTIME_LIBRARY Shared)
    target_compile_options(tinyinfer_cuda PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:--fmad=false>)
    target_compile_features(tinyinfer_cuda PUBLIC cxx_std_17)
endif()

if(TINYINFER_ENABLE_METAL)
    if(NOT APPLE OR NOT CMAKE_SYSTEM_NAME STREQUAL "Darwin")
        message(FATAL_ERROR "TINYINFER_ENABLE_METAL requires macOS")
    endif()
    enable_language(OBJCXX)
    add_library(tinyinfer_metal src/backend/metal/metal_runtime.mm src/backend/metal/execution_plan.cpp)
    add_library(TinyInfer::metal ALIAS tinyinfer_metal)
    target_link_libraries(tinyinfer_metal PUBLIC TinyInfer::tinyinfer PRIVATE "-framework Foundation" "-framework Metal")
    target_compile_features(tinyinfer_metal PUBLIC cxx_std_17)
    set_target_properties(tinyinfer_metal PROPERTIES OBJCXX_STANDARD 17 OBJCXX_STANDARD_REQUIRED YES)
    target_compile_options(tinyinfer_metal PRIVATE $<$<COMPILE_LANGUAGE:OBJCXX>:-fobjc-arc> -Wall -Wextra -Wpedantic)
endif()

if(TINYINFER_BUILD_MINIPREFIX)
    add_subdirectory(miniprefix)
endif()

if(TINYINFER_BUILD_EXAMPLES)
    add_subdirectory(examples)
endif()
if(TINYINFER_BUILD_TESTS)
    include(CTest)
    enable_testing()
    add_subdirectory(tests)
endif()
if(TINYINFER_BUILD_LEGACY_SERVING)
    add_subdirectory(legacy/serving_scheduler)
endif()
if(TINYINFER_BUILD_BENCHMARKS)
    add_subdirectory(benchmarks)
endif()
