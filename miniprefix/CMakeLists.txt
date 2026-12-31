# Public value contracts remain usable without CUDA or Python dependencies.
add_library(miniprefix_contracts INTERFACE)
add_library(MiniPrefix::contracts ALIAS miniprefix_contracts)
target_compile_features(miniprefix_contracts INTERFACE cxx_std_17)
target_include_directories(miniprefix_contracts INTERFACE
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>)

add_library(miniprefix_kv src/kv/paged_kv.cpp src/kv/prefix_cache.cpp src/kv/kv_manager.cpp)
add_library(MiniPrefix::kv ALIAS miniprefix_kv)
target_link_libraries(miniprefix_kv PUBLIC MiniPrefix::contracts PRIVATE tinyinfer_build_options)

add_library(miniprefix_scheduler src/scheduler/scheduler.cpp)
add_library(MiniPrefix::scheduler ALIAS miniprefix_scheduler)
target_link_libraries(miniprefix_scheduler PUBLIC MiniPrefix::contracts PRIVATE tinyinfer_build_options)

add_library(miniprefix_engine src/model/model.cpp src/backend/cpu/llama_runner.cpp
    src/backend/cpu/paged_decoder_kv.cpp src/backend/cpu/quantized_cpu_runner.cpp src/engine/engine.cpp)
add_library(MiniPrefix::engine ALIAS miniprefix_engine)
target_link_libraries(miniprefix_engine PUBLIC MiniPrefix::kv MiniPrefix::scheduler TinyInfer::tinyinfer PRIVATE tinyinfer_build_options)
add_library(miniprefix_worker_config STATIC apps/worker_config.cpp)
target_link_libraries(miniprefix_worker_config PUBLIC MiniPrefix::engine PRIVATE tinyinfer_build_options)
target_include_directories(miniprefix_worker_config PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/apps)
add_executable(miniprefix_worker apps/worker.cpp)
add_library(miniprefix_worker_protocol apps/protocol/command.cpp apps/protocol/response.cpp
    apps/protocol/diagnostics.cpp apps/protocol/session.cpp)
target_link_libraries(miniprefix_worker_protocol PUBLIC MiniPrefix::engine PRIVATE tinyinfer_build_options)
target_include_directories(miniprefix_worker_protocol PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/apps)
target_link_libraries(miniprefix_worker PRIVATE miniprefix_worker_config miniprefix_worker_protocol tinyinfer_build_options)

if(TINYINFER_ENABLE_CUDA)
    add_library(miniprefix_cuda
        src/backend/cuda/llama_runner.cu
        src/backend/cuda/llama_forward.cu
        src/backend/cuda/resources.cpp)
    target_compile_definitions(miniprefix_cuda PUBLIC MINIPREFIX_ENABLE_CUDA=1)
    target_link_libraries(miniprefix_cuda PUBLIC MiniPrefix::engine PRIVATE tinyinfer_build_options CUDA::cudart CUDA::cublas)
    set_target_properties(miniprefix_cuda PROPERTIES CUDA_STANDARD 17 CUDA_STANDARD_REQUIRED YES CUDA_RUNTIME_LIBRARY Shared)
    target_compile_options(miniprefix_cuda PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:--fmad=false>)
    add_executable(miniprefix_cuda_worker apps/worker.cpp)
    target_link_libraries(miniprefix_cuda_worker PRIVATE miniprefix_cuda miniprefix_worker_config miniprefix_worker_protocol tinyinfer_build_options)
    set(MINIPREFIX_CUPTI_ROOT "" CACHE PATH "Optional CUDA 12.5 CUPTI root for the kernel timeline benchmark")
endif()

if(TINYINFER_BUILD_BENCHMARKS)
    function(add_miniprefix_benchmark target source)
        add_executable(${target} benchmarks/${source})
        target_link_libraries(${target} PRIVATE tinyinfer_build_options ${ARGN})
    endfunction()

    add_miniprefix_benchmark(miniprefix_cpu_attention_bench attention_bench.cpp MiniPrefix::engine)
    add_miniprefix_benchmark(miniprefix_decode_stability decode_stability.cpp MiniPrefix::engine)
    add_miniprefix_benchmark(miniprefix_batch_attention batch_attention.cpp MiniPrefix::engine)
    add_miniprefix_benchmark(miniprefix_decode_profile decode_profile.cpp MiniPrefix::engine)
    add_miniprefix_benchmark(miniprefix_prefill_bench prefill_bench.cpp MiniPrefix::engine)
    add_miniprefix_benchmark(miniprefix_prefill_gemm prefill_gemm.cpp MiniPrefix::engine)
    add_miniprefix_benchmark(miniprefix_quantized_compare quantized_compare.cpp MiniPrefix::engine)
    add_miniprefix_benchmark(tinyinfer_mpfx_compare mpfx_compare.cpp MiniPrefix::engine)
    add_miniprefix_benchmark(miniprefix_stress stress.cpp MiniPrefix::engine)
    add_miniprefix_benchmark(miniprefix_prefix_index_bench prefix_index.cpp MiniPrefix::kv)
    add_miniprefix_benchmark(miniprefix_prefix_publication_bench prefix_publication.cpp MiniPrefix::kv)
    add_miniprefix_benchmark(miniprefix_capacity_bench capacity.cpp MiniPrefix::engine)
    if(WIN32)
        target_link_libraries(miniprefix_decode_stability PRIVATE pdh powrprof)
        target_link_libraries(miniprefix_stress PRIVATE Psapi)
    endif()

    if(TINYINFER_ENABLE_CUDA)
        target_link_libraries(miniprefix_stress PRIVATE miniprefix_cuda)
        target_link_libraries(miniprefix_capacity_bench PRIVATE miniprefix_cuda)
        add_miniprefix_benchmark(miniprefix_attention_bench attention.cu CUDA::cudart)
        set_target_properties(miniprefix_attention_bench PROPERTIES
            CUDA_STANDARD 17 CUDA_STANDARD_REQUIRED YES CUDA_RUNTIME_LIBRARY Shared)
        target_compile_options(miniprefix_attention_bench PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:--fmad=false>)

        if(MINIPREFIX_CUPTI_ROOT)
            find_library(MINIPREFIX_CUPTI_LIBRARY cupti REQUIRED
                PATHS "${MINIPREFIX_CUPTI_ROOT}/lib" "${MINIPREFIX_CUPTI_ROOT}/lib64" NO_DEFAULT_PATH)
            add_miniprefix_benchmark(miniprefix_launch_trace launch_trace.cpp
                miniprefix_cuda CUDA::cudart "${MINIPREFIX_CUPTI_LIBRARY}")
            target_include_directories(miniprefix_launch_trace SYSTEM PRIVATE "${MINIPREFIX_CUPTI_ROOT}/include")
        endif()
    endif()
endif()
