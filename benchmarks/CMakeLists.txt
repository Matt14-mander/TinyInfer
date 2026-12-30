add_executable(tinyinfer_matmul_benchmark matmul_benchmark.cpp)
target_link_libraries(tinyinfer_matmul_benchmark PRIVATE TinyInfer::tinyinfer)

add_executable(tinyinfer_model_benchmark model_benchmark.cpp)
target_link_libraries(tinyinfer_model_benchmark PRIVATE TinyInfer::tinyinfer)
target_compile_definitions(tinyinfer_model_benchmark PRIVATE
    TINYINFER_PROJECT_SOURCE_DIR="${PROJECT_SOURCE_DIR}"
    TINYINFER_BUILD_TYPE="$<CONFIG>")

add_executable(tinyinfer_graph_optimization_benchmark graph_optimization_benchmark.cpp)
target_link_libraries(tinyinfer_graph_optimization_benchmark PRIVATE TinyInfer::tinyinfer)
target_compile_definitions(tinyinfer_graph_optimization_benchmark PRIVATE
    TINYINFER_PROJECT_SOURCE_DIR="${PROJECT_SOURCE_DIR}"
    TINYINFER_BUILD_TYPE="$<CONFIG>")

add_executable(tinyinfer_gemm_activation_fusion_benchmark
    gemm_activation_fusion_benchmark.cpp)
target_link_libraries(tinyinfer_gemm_activation_fusion_benchmark
    PRIVATE TinyInfer::tinyinfer)
target_compile_definitions(tinyinfer_gemm_activation_fusion_benchmark PRIVATE
    TINYINFER_BUILD_TYPE="$<CONFIG>")

add_executable(tinyinfer_cpu_execution_plan_benchmark cpu_execution_plan_benchmark.cpp)
target_link_libraries(tinyinfer_cpu_execution_plan_benchmark PRIVATE TinyInfer::tinyinfer)
target_compile_definitions(tinyinfer_cpu_execution_plan_benchmark PRIVATE
    TINYINFER_BUILD_TYPE="$<CONFIG>"
    TINYINFER_NATIVE_ARCH=$<BOOL:${TINYINFER_ENABLE_NATIVE_ARCH}>)

add_executable(tinyinfer_cpu_performance_analysis_benchmark cpu_performance_analysis_benchmark.cpp)
target_link_libraries(tinyinfer_cpu_performance_analysis_benchmark PRIVATE TinyInfer::tinyinfer)
target_include_directories(tinyinfer_cpu_performance_analysis_benchmark PRIVATE ${PROJECT_SOURCE_DIR}/src)
target_compile_definitions(tinyinfer_cpu_performance_analysis_benchmark PRIVATE
    TINYINFER_BUILD_TYPE="$<CONFIG>"
    TINYINFER_NATIVE_ARCH=$<BOOL:${TINYINFER_ENABLE_NATIVE_ARCH}>
    TINYINFER_COMPILER_VERSION="${CMAKE_CXX_COMPILER_VERSION}")

if(TINYINFER_ENABLE_METAL)
    add_executable(tinyinfer_metal_model_benchmark metal_model_benchmark.cpp)
    target_link_libraries(tinyinfer_metal_model_benchmark PRIVATE TinyInfer::metal)
    target_compile_definitions(tinyinfer_metal_model_benchmark PRIVATE
        TINYINFER_PROJECT_SOURCE_DIR="${PROJECT_SOURCE_DIR}"
        TINYINFER_BUILD_TYPE="$<CONFIG>"
        TINYINFER_NATIVE_ARCH=$<BOOL:${TINYINFER_ENABLE_NATIVE_ARCH}>)
endif()

if(TINYINFER_ENABLE_CUDA AND WIN32)
    add_executable(tinyinfer_cuda_model_benchmark cuda_model_benchmark.cpp)
    target_link_libraries(tinyinfer_cuda_model_benchmark PRIVATE TinyInfer::cuda CUDA::cudart Psapi)
    target_compile_definitions(tinyinfer_cuda_model_benchmark PRIVATE
        TINYINFER_PROJECT_SOURCE_DIR="${PROJECT_SOURCE_DIR}"
        TINYINFER_BUILD_TYPE="$<CONFIG>"
        TINYINFER_NATIVE_ARCH=$<BOOL:${TINYINFER_ENABLE_NATIVE_ARCH}>)
endif()

add_executable(tinyinfer_projection_bench projection_bench.cpp)
add_executable(tinyinfer_thread_bench thread_bench.cpp)
add_executable(tinyinfer_int4_scaling int4_scaling.cpp)
target_link_libraries(tinyinfer_int4_scaling PRIVATE TinyInfer::tinyinfer)

add_executable(tinyinfer_decode_scaling decode_scaling.cpp)
target_link_libraries(tinyinfer_decode_scaling PRIVATE TinyInfer::tinyinfer)
add_executable(tinyinfer_int4_bench int4_bench.cpp)
target_link_libraries(tinyinfer_int4_bench PRIVATE TinyInfer::tinyinfer)
if(WIN32)
    target_link_libraries(tinyinfer_int4_bench PRIVATE Psapi)
endif()
target_link_libraries(tinyinfer_thread_bench PRIVATE TinyInfer::tinyinfer)
add_executable(tinyinfer_shared_decode_bench shared_decode.cpp)
target_link_libraries(tinyinfer_shared_decode_bench PRIVATE TinyInfer::tinyinfer tinyinfer_build_options)
add_executable(tinyinfer_packing_bench packing_bench.cpp)
target_link_libraries(tinyinfer_packing_bench PRIVATE TinyInfer::tinyinfer)
add_executable(tinyinfer_quality_bench quality_bench.cpp)
add_executable(tinyinfer_activation_bench activation_bench.cpp)
target_link_libraries(tinyinfer_activation_bench PRIVATE TinyInfer::tinyinfer)
target_link_libraries(tinyinfer_quality_bench PRIVATE TinyInfer::tinyinfer)
add_executable(tinyinfer_checkpoint_bench checkpoint_bench.cpp)
target_link_libraries(tinyinfer_checkpoint_bench PRIVATE TinyInfer::tinyinfer)
if(WIN32)
    add_executable(tinyinfer_llc_trace llc_trace.cpp)
    target_compile_features(tinyinfer_llc_trace PRIVATE cxx_std_17)
    target_link_libraries(tinyinfer_llc_trace PRIVATE advapi32)
    target_link_libraries(tinyinfer_checkpoint_bench PRIVATE Psapi)
endif()
target_link_libraries(tinyinfer_projection_bench PRIVATE TinyInfer::tinyinfer)

add_executable(tinyinfer_mpfx_profile mpfx_profile.cpp)
target_link_libraries(tinyinfer_mpfx_profile PRIVATE TinyInfer::tinyinfer)

add_executable(tinyinfer_incremental_bench incremental_decode.cpp)
target_link_libraries(tinyinfer_incremental_bench PRIVATE TinyInfer::tinyinfer)

add_executable(tinyinfer_transformer_bottleneck transformer_bottleneck.cpp)
target_link_libraries(tinyinfer_transformer_bottleneck PRIVATE TinyInfer::tinyinfer)
target_compile_definitions(tinyinfer_transformer_bottleneck PRIVATE
    TINYINFER_PROJECT_SOURCE_DIR="${PROJECT_SOURCE_DIR}")

add_executable(tinyinfer_int4_probe int4_probe.cpp)
target_link_libraries(tinyinfer_int4_probe PRIVATE TinyInfer::tinyinfer)
