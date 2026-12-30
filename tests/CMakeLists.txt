add_test(NAME tinyinfer_project_version
    COMMAND "${CMAKE_COMMAND}" "-DEXPECTED_VERSION=${PROJECT_VERSION}"
            -P "${CMAKE_CURRENT_SOURCE_DIR}/project_version_test.cmake")

add_executable(tinyinfer_tests scaffold_test.cpp)
target_link_libraries(tinyinfer_tests PRIVATE TinyInfer::tinyinfer)
add_test(NAME tinyinfer_tests COMMAND tinyinfer_tests)

add_executable(tinyinfer_phase0_tests phase0_test.cpp)
target_link_libraries(tinyinfer_phase0_tests PRIVATE TinyInfer::tinyinfer)
add_test(NAME tinyinfer_phase0_tests COMMAND tinyinfer_phase0_tests)

add_executable(tinyinfer_tensor_index_tests tensor_index_test.cpp)
target_link_libraries(tinyinfer_tensor_index_tests PRIVATE TinyInfer::tinyinfer)
add_test(NAME tinyinfer_tensor_index_tests COMMAND tinyinfer_tensor_index_tests)

add_executable(tinyinfer_tensor_value_tests tensor_value_test.cpp)
target_link_libraries(tinyinfer_tensor_value_tests PRIVATE TinyInfer::tinyinfer)
if(MSVC)
    target_compile_options(tinyinfer_tensor_value_tests PRIVATE /UNDEBUG)
else()
    target_compile_options(tinyinfer_tensor_value_tests PRIVATE -UNDEBUG)
endif()
add_test(NAME tinyinfer_tensor_value_tests COMMAND tinyinfer_tensor_value_tests)

add_executable(tinyinfer_tensor_reshape_tests tensor_reshape_test.cpp)
target_link_libraries(tinyinfer_tensor_reshape_tests PRIVATE TinyInfer::tinyinfer)
add_test(NAME tinyinfer_tensor_reshape_tests COMMAND tinyinfer_tensor_reshape_tests)

add_executable(tinyinfer_tensor_transpose_tests tensor_transpose_test.cpp)
target_link_libraries(tinyinfer_tensor_transpose_tests PRIVATE TinyInfer::tinyinfer)
add_test(NAME tinyinfer_tensor_transpose_tests COMMAND tinyinfer_tensor_transpose_tests)

add_executable(tinyinfer_tensor_contiguous_tests tensor_contiguous_test.cpp)
target_link_libraries(tinyinfer_tensor_contiguous_tests PRIVATE TinyInfer::tinyinfer)
add_test(NAME tinyinfer_tensor_contiguous_tests COMMAND tinyinfer_tensor_contiguous_tests)

add_executable(tinyinfer_tensor_dtype_tests tensor_dtype_test.cpp)
target_link_libraries(tinyinfer_tensor_dtype_tests PRIVATE TinyInfer::tinyinfer)
add_test(NAME tinyinfer_tensor_dtype_tests COMMAND tinyinfer_tensor_dtype_tests)

add_executable(tinyinfer_allocator_tests allocator_test.cpp)
target_link_libraries(tinyinfer_allocator_tests PRIVATE TinyInfer::tinyinfer)
add_test(NAME tinyinfer_allocator_tests COMMAND tinyinfer_allocator_tests)

add_executable(tinyinfer_arena_allocator_tests arena_allocator_test.cpp)
target_link_libraries(tinyinfer_arena_allocator_tests PRIVATE TinyInfer::tinyinfer)
add_test(NAME tinyinfer_arena_allocator_tests COMMAND tinyinfer_arena_allocator_tests)

add_executable(tinyinfer_buffer_storage_tests buffer_storage_test.cpp)
target_link_libraries(tinyinfer_buffer_storage_tests PRIVATE TinyInfer::tinyinfer)
add_test(NAME tinyinfer_buffer_storage_tests COMMAND tinyinfer_buffer_storage_tests)

add_executable(tinyinfer_tensor_view_tests tensor_view_test.cpp)
target_link_libraries(tinyinfer_tensor_view_tests PRIVATE TinyInfer::tinyinfer)
add_test(NAME tinyinfer_tensor_view_tests COMMAND tinyinfer_tensor_view_tests)

add_executable(tinyinfer_tensor_slice_tests tensor_slice_test.cpp)
target_link_libraries(tinyinfer_tensor_slice_tests PRIVATE TinyInfer::tinyinfer)
add_test(NAME tinyinfer_tensor_slice_tests COMMAND tinyinfer_tensor_slice_tests)

add_executable(tinyinfer_tensor_layout_tests tensor_layout_test.cpp)
target_link_libraries(tinyinfer_tensor_layout_tests PRIVATE TinyInfer::tinyinfer)
add_test(NAME tinyinfer_tensor_layout_tests COMMAND tinyinfer_tensor_layout_tests)

add_executable(tinyinfer_tensor_iterator_tests tensor_iterator_test.cpp)
target_link_libraries(tinyinfer_tensor_iterator_tests PRIVATE TinyInfer::tinyinfer)
add_test(NAME tinyinfer_tensor_iterator_tests COMMAND tinyinfer_tensor_iterator_tests)

add_executable(tinyinfer_kernel_runner_tests kernel_runner_test.cpp)
target_link_libraries(tinyinfer_kernel_runner_tests PRIVATE TinyInfer::tinyinfer)
add_test(NAME tinyinfer_kernel_runner_tests COMMAND tinyinfer_kernel_runner_tests)

add_executable(tinyinfer_elementwise_ops_tests elementwise_ops_test.cpp)
target_link_libraries(tinyinfer_elementwise_ops_tests PRIVATE TinyInfer::tinyinfer)
add_test(NAME tinyinfer_elementwise_ops_tests COMMAND tinyinfer_elementwise_ops_tests)

add_executable(tinyinfer_reduction_normalization_tests reduction_normalization_test.cpp)
target_link_libraries(tinyinfer_reduction_normalization_tests PRIVATE TinyInfer::tinyinfer)
add_test(NAME tinyinfer_reduction_normalization_tests COMMAND tinyinfer_reduction_normalization_tests)

add_executable(tinyinfer_matmul_kernel_tests matmul_kernel_test.cpp)
target_link_libraries(tinyinfer_matmul_kernel_tests PRIVATE TinyInfer::tinyinfer)
add_test(NAME tinyinfer_matmul_kernel_tests COMMAND tinyinfer_matmul_kernel_tests)

add_executable(tinyinfer_graph_data_model_tests graph_data_model_test.cpp)
target_link_libraries(tinyinfer_graph_data_model_tests PRIVATE TinyInfer::tinyinfer)
add_test(NAME tinyinfer_graph_data_model_tests COMMAND tinyinfer_graph_data_model_tests)

add_executable(tinyinfer_graph_analysis_tests graph_analysis_test.cpp)
target_link_libraries(tinyinfer_graph_analysis_tests PRIVATE TinyInfer::tinyinfer)
add_test(NAME tinyinfer_graph_analysis_tests COMMAND tinyinfer_graph_analysis_tests)

add_executable(tinyinfer_operator_schema_tests operator_schema_test.cpp)
target_link_libraries(tinyinfer_operator_schema_tests PRIVATE TinyInfer::tinyinfer)
add_test(NAME tinyinfer_operator_schema_tests COMMAND tinyinfer_operator_schema_tests)

add_executable(tinyinfer_operator_coverage_tests operator_coverage_test.cpp)
target_link_libraries(tinyinfer_operator_coverage_tests PRIVATE TinyInfer::tinyinfer)
add_test(NAME tinyinfer_operator_coverage_tests COMMAND tinyinfer_operator_coverage_tests)

add_executable(tinyinfer_graph_validation_tests graph_validation_test.cpp)
target_link_libraries(tinyinfer_graph_validation_tests PRIVATE TinyInfer::tinyinfer)
add_test(NAME tinyinfer_graph_validation_tests COMMAND tinyinfer_graph_validation_tests)

add_executable(tinyinfer_graph_optimizer_tests graph_optimizer_test.cpp)
target_link_libraries(tinyinfer_graph_optimizer_tests PRIVATE TinyInfer::tinyinfer)
add_test(NAME tinyinfer_graph_optimizer_tests COMMAND tinyinfer_graph_optimizer_tests)

add_executable(tinyinfer_graph_optimization_passes_tests graph_optimization_passes_test.cpp)
target_link_libraries(tinyinfer_graph_optimization_passes_tests PRIVATE TinyInfer::tinyinfer)
add_test(NAME tinyinfer_graph_optimization_passes_tests COMMAND tinyinfer_graph_optimization_passes_tests)

add_executable(tinyinfer_matmul_add_canonicalization_tests matmul_add_canonicalization_test.cpp)
target_link_libraries(tinyinfer_matmul_add_canonicalization_tests PRIVATE TinyInfer::tinyinfer)
add_test(NAME tinyinfer_matmul_add_canonicalization_tests COMMAND tinyinfer_matmul_add_canonicalization_tests)

add_executable(tinyinfer_gemm_activation_fusion_tests gemm_activation_fusion_test.cpp)
target_link_libraries(tinyinfer_gemm_activation_fusion_tests PRIVATE TinyInfer::tinyinfer)
add_test(NAME tinyinfer_gemm_activation_fusion_tests COMMAND tinyinfer_gemm_activation_fusion_tests)

add_executable(tinyinfer_execution_context_tests execution_context_test.cpp)
target_link_libraries(tinyinfer_execution_context_tests PRIVATE TinyInfer::tinyinfer)
add_test(NAME tinyinfer_execution_context_tests COMMAND tinyinfer_execution_context_tests)

add_executable(tinyinfer_memory_plan_tests memory_plan_test.cpp)
target_link_libraries(tinyinfer_memory_plan_tests PRIVATE TinyInfer::tinyinfer)
add_test(NAME tinyinfer_memory_plan_tests COMMAND tinyinfer_memory_plan_tests)

add_executable(tinyinfer_cpu_operator_registry_tests cpu_operator_registry_test.cpp)
target_link_libraries(tinyinfer_cpu_operator_registry_tests PRIVATE TinyInfer::tinyinfer)
add_test(NAME tinyinfer_cpu_operator_registry_tests COMMAND tinyinfer_cpu_operator_registry_tests)

add_executable(tinyinfer_mpfx_decoder_tests mpfx_decoder_test.cpp)
target_link_libraries(tinyinfer_mpfx_decoder_tests PRIVATE TinyInfer::tinyinfer)
add_test(NAME tinyinfer_mpfx_decoder_tests COMMAND tinyinfer_mpfx_decoder_tests)

add_executable(tinyinfer_incremental_decode_tests incremental_decode_test.cpp)
target_link_libraries(tinyinfer_incremental_decode_tests PRIVATE TinyInfer::tinyinfer)
target_compile_definitions(tinyinfer_incremental_decode_tests PRIVATE TINYINFER_TEST_SOURCE_DIR="${CMAKE_CURRENT_SOURCE_DIR}")
add_test(NAME tinyinfer_incremental_decode_tests COMMAND tinyinfer_incremental_decode_tests)

add_executable(tinyinfer_thread_pool_tests thread_pool_test.cpp)
target_link_libraries(tinyinfer_thread_pool_tests PRIVATE TinyInfer::tinyinfer tinyinfer_build_options)
add_test(NAME tinyinfer_thread_pool_tests COMMAND tinyinfer_thread_pool_tests)
set_tests_properties(tinyinfer_thread_pool_tests PROPERTIES TIMEOUT 90)

add_executable(tinyinfer_graph_transformer_tests graph_transformer_test.cpp)
target_link_libraries(tinyinfer_graph_transformer_tests PRIVATE TinyInfer::tinyinfer)
target_compile_definitions(tinyinfer_graph_transformer_tests PRIVATE TINYINFER_TEST_SOURCE_DIR="${CMAKE_CURRENT_SOURCE_DIR}")
add_test(NAME tinyinfer_graph_transformer_tests COMMAND tinyinfer_graph_transformer_tests)

add_executable(tinyinfer_graph_mlp_tests graph_mlp_test.cpp)
target_link_libraries(tinyinfer_graph_mlp_tests PRIVATE TinyInfer::tinyinfer)
add_test(NAME tinyinfer_graph_mlp_tests COMMAND tinyinfer_graph_mlp_tests)

add_executable(tinyinfer_onnx_importer_tests onnx_importer_test.cpp)
target_link_libraries(tinyinfer_onnx_importer_tests PRIVATE TinyInfer::tinyinfer)
add_test(NAME tinyinfer_onnx_importer_tests COMMAND tinyinfer_onnx_importer_tests)

add_executable(tinyinfer_onnx_compatibility_tests onnx_compatibility_test.cpp)
target_link_libraries(tinyinfer_onnx_compatibility_tests PRIVATE TinyInfer::tinyinfer)
add_test(NAME tinyinfer_onnx_compatibility_tests COMMAND tinyinfer_onnx_compatibility_tests)

add_executable(tinyinfer_onnx_operator_registry_tests onnx_operator_registry_test.cpp)
target_link_libraries(tinyinfer_onnx_operator_registry_tests PRIVATE TinyInfer::tinyinfer)
add_test(NAME tinyinfer_onnx_operator_registry_tests COMMAND tinyinfer_onnx_operator_registry_tests)

add_executable(tinyinfer_protobuf_model_parser_tests protobuf_model_parser_test.cpp)
target_link_libraries(tinyinfer_protobuf_model_parser_tests PRIVATE TinyInfer::tinyinfer)
add_test(NAME tinyinfer_protobuf_model_parser_tests COMMAND tinyinfer_protobuf_model_parser_tests)
if(UNIX)
    # Keep the parser's fixed-name ONNX fixtures local to this build, even with read-only /tmp.
    set_tests_properties(tinyinfer_protobuf_model_parser_tests PROPERTIES
        ENVIRONMENT "TMPDIR=${CMAKE_CURRENT_BINARY_DIR}")
endif()

add_executable(tinyinfer_onnx_gemm_fixture_tests onnx_gemm_fixture_test.cpp)
target_link_libraries(tinyinfer_onnx_gemm_fixture_tests PRIVATE TinyInfer::tinyinfer)
target_compile_definitions(tinyinfer_onnx_gemm_fixture_tests PRIVATE
    TINYINFER_TEST_SOURCE_DIR="${CMAKE_CURRENT_SOURCE_DIR}")
add_test(NAME tinyinfer_onnx_gemm_fixture_tests COMMAND tinyinfer_onnx_gemm_fixture_tests)

add_executable(tinyinfer_onnx_conv_fixture_tests onnx_conv_fixture_test.cpp)
target_link_libraries(tinyinfer_onnx_conv_fixture_tests PRIVATE TinyInfer::tinyinfer)
target_compile_definitions(tinyinfer_onnx_conv_fixture_tests PRIVATE
    TINYINFER_TEST_SOURCE_DIR="${CMAKE_CURRENT_SOURCE_DIR}")
add_test(NAME tinyinfer_onnx_conv_fixture_tests COMMAND tinyinfer_onnx_conv_fixture_tests)

add_executable(tinyinfer_onnx_rl_mlp_fixture_tests onnx_rl_mlp_fixture_test.cpp)
target_link_libraries(tinyinfer_onnx_rl_mlp_fixture_tests PRIVATE TinyInfer::tinyinfer)
target_compile_definitions(tinyinfer_onnx_rl_mlp_fixture_tests PRIVATE
    TINYINFER_TEST_SOURCE_DIR="${CMAKE_CURRENT_SOURCE_DIR}")
add_test(NAME tinyinfer_onnx_rl_mlp_fixture_tests COMMAND tinyinfer_onnx_rl_mlp_fixture_tests)

add_executable(tinyinfer_decoder_ops_tests decoder_ops_test.cpp)
target_link_libraries(tinyinfer_decoder_ops_tests PRIVATE TinyInfer::tinyinfer)
add_test(NAME tinyinfer_decoder_ops_tests COMMAND tinyinfer_decoder_ops_tests)

add_executable(tinyinfer_conv2d_tests conv2d_test.cpp)
target_link_libraries(tinyinfer_conv2d_tests PRIVATE TinyInfer::tinyinfer)
add_test(NAME tinyinfer_conv2d_tests COMMAND tinyinfer_conv2d_tests)

add_executable(tinyinfer_gemm_tests gemm_test.cpp)
target_link_libraries(tinyinfer_gemm_tests PRIVATE TinyInfer::tinyinfer)
add_test(NAME tinyinfer_gemm_tests COMMAND tinyinfer_gemm_tests)

add_executable(tinyinfer_cpu_execution_plan_tests cpu_execution_plan_test.cpp)
target_link_libraries(tinyinfer_cpu_execution_plan_tests PRIVATE TinyInfer::tinyinfer)
target_compile_definitions(tinyinfer_cpu_execution_plan_tests PRIVATE
    TINYINFER_TEST_SOURCE_DIR="${CMAKE_CURRENT_SOURCE_DIR}")
add_test(NAME tinyinfer_cpu_execution_plan_tests COMMAND tinyinfer_cpu_execution_plan_tests)

add_executable(tinyinfer_gemm_kernel_fusion_tests gemm_kernel_fusion_test.cpp)
target_link_libraries(tinyinfer_gemm_kernel_fusion_tests PRIVATE TinyInfer::tinyinfer)
target_include_directories(tinyinfer_gemm_kernel_fusion_tests PRIVATE ${PROJECT_SOURCE_DIR}/src)
add_test(NAME tinyinfer_gemm_kernel_fusion_tests COMMAND tinyinfer_gemm_kernel_fusion_tests)

add_executable(tinyinfer_device_runtime_tests device_runtime_test.cpp)
target_link_libraries(tinyinfer_device_runtime_tests PRIVATE TinyInfer::tinyinfer)
add_test(NAME tinyinfer_device_runtime_tests COMMAND tinyinfer_device_runtime_tests)

add_executable(tinyinfer_backend_capability_tests backend_capability_test.cpp)
target_link_libraries(tinyinfer_backend_capability_tests PRIVATE TinyInfer::tinyinfer)
target_compile_definitions(tinyinfer_backend_capability_tests PRIVATE
    TINYINFER_TEST_SOURCE_DIR="${CMAKE_CURRENT_SOURCE_DIR}")
add_test(NAME tinyinfer_backend_capability_tests COMMAND tinyinfer_backend_capability_tests)

add_executable(tinyinfer_cuda_contract_tests cuda_contract_test.cpp)
target_link_libraries(tinyinfer_cuda_contract_tests PRIVATE TinyInfer::cuda_contract)
target_compile_definitions(tinyinfer_cuda_contract_tests PRIVATE TINYINFER_TEST_SOURCE_DIR="${CMAKE_CURRENT_SOURCE_DIR}")
add_test(NAME tinyinfer_cuda_contract_tests COMMAND tinyinfer_cuda_contract_tests)

if(TINYINFER_ENABLE_METAL)
    foreach(kind runtime kernel execution_plan)
        add_executable(tinyinfer_metal_${kind}_tests metal_${kind}_test.cpp)
        target_link_libraries(tinyinfer_metal_${kind}_tests PRIVATE TinyInfer::metal)
        target_compile_definitions(tinyinfer_metal_${kind}_tests PRIVATE
            TINYINFER_TEST_SOURCE_DIR="${CMAKE_CURRENT_SOURCE_DIR}")
        if(TINYINFER_METAL_REQUIRE_DEVICE)
            add_test(NAME tinyinfer_metal_${kind}_tests COMMAND tinyinfer_metal_${kind}_tests --require-device)
        else()
            add_test(NAME tinyinfer_metal_${kind}_tests COMMAND tinyinfer_metal_${kind}_tests)
        endif()
        set_tests_properties(tinyinfer_metal_${kind}_tests PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 180)
    endforeach()
endif()

if(TARGET miniprefix_engine)
    function(add_miniprefix_test_executable target source)
        add_executable(${target} ${PROJECT_SOURCE_DIR}/miniprefix/tests/${source})
        target_link_libraries(${target} PRIVATE tinyinfer_build_options ${ARGN})
        # Keep assertions active in Release tests.
        if(MSVC)
            target_compile_options(${target} PRIVATE /UNDEBUG)
        else()
            target_compile_options(${target} PRIVATE -UNDEBUG)
        endif()
    endfunction()

    add_miniprefix_test_executable(miniprefix_quantized_tests quantized_cpu_runner_test.cpp MiniPrefix::engine)
    add_test(NAME miniprefix_quantized_tests COMMAND miniprefix_quantized_tests)
    add_miniprefix_test_executable(miniprefix_cow_tests cow_test.cpp MiniPrefix::engine)
    add_test(NAME miniprefix_cow_cpu_tests COMMAND miniprefix_cow_tests)
    if(TARGET miniprefix_cuda)
        target_link_libraries(miniprefix_cow_tests PRIVATE miniprefix_cuda CUDA::cudart)
        if(TINYINFER_CUDA_REQUIRE_DEVICE)
            add_test(NAME miniprefix_cow_cuda_tests COMMAND miniprefix_cow_tests --cuda --require-device)
        else()
            add_test(NAME miniprefix_cow_cuda_tests COMMAND miniprefix_cow_tests --cuda)
        endif()
        set_tests_properties(miniprefix_cow_cuda_tests PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 180)
    endif()
    add_miniprefix_test_executable(miniprefix_engine_history_tests engine_history_test.cpp MiniPrefix::engine)
    add_test(NAME miniprefix_engine_history_tests COMMAND miniprefix_engine_history_tests)
    add_miniprefix_test_executable(miniprefix_scheduler_tests scheduler_test.cpp MiniPrefix::scheduler)
    add_test(NAME miniprefix_scheduler_tests COMMAND miniprefix_scheduler_tests)
    add_miniprefix_test_executable(miniprefix_engine_terminal_tests engine_terminal_test.cpp MiniPrefix::engine)
    add_test(NAME miniprefix_engine_terminal_tests COMMAND miniprefix_engine_terminal_tests)
    if(TARGET miniprefix_cuda)
        add_miniprefix_test_executable(miniprefix_cuda_resources_tests cuda_resources_test.cpp miniprefix_cuda CUDA::cudart CUDA::cublas)
        target_include_directories(miniprefix_cuda_resources_tests PRIVATE ${PROJECT_SOURCE_DIR}/miniprefix/src/backend/cuda)
        if(TINYINFER_CUDA_REQUIRE_DEVICE)
            add_test(NAME miniprefix_cuda_resources_tests COMMAND miniprefix_cuda_resources_tests --require-device)
        else()
            add_test(NAME miniprefix_cuda_resources_tests COMMAND miniprefix_cuda_resources_tests)
        endif()
        set_tests_properties(miniprefix_cuda_resources_tests PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 180)
    endif()
    add_miniprefix_test_executable(miniprefix_worker_protocol_tests worker_protocol_test.cpp miniprefix_worker_protocol)
    add_test(NAME miniprefix_worker_protocol_tests COMMAND miniprefix_worker_protocol_tests)
    add_miniprefix_test_executable(miniprefix_worker_config_tests worker_config_test.cpp miniprefix_worker_config)
    add_test(NAME miniprefix_worker_config_tests COMMAND miniprefix_worker_config_tests)
    add_miniprefix_test_executable(miniprefix_kv_manager_tests kv_manager_test.cpp MiniPrefix::kv)
    add_test(NAME miniprefix_kv_manager_tests COMMAND miniprefix_kv_manager_tests)
    add_miniprefix_test_executable(miniprefix_paged_kv_tests paged_kv_test.cpp MiniPrefix::kv)
    add_test(NAME miniprefix_paged_kv_tests COMMAND miniprefix_paged_kv_tests)
    add_miniprefix_test_executable(miniprefix_prefix_cache_tests prefix_cache_test.cpp MiniPrefix::kv)
    add_test(NAME miniprefix_prefix_cache_tests COMMAND miniprefix_prefix_cache_tests)
    add_miniprefix_test_executable(miniprefix_engine_prefill_tests engine_prefill_test.cpp MiniPrefix::engine)
    add_test(NAME miniprefix_engine_prefill_tests COMMAND miniprefix_engine_prefill_tests)
    find_package(Python3 3.7 COMPONENTS Interpreter QUIET)
    if(Python3_Interpreter_FOUND)
        add_test(NAME miniprefix_baseline_metrics_tests
            COMMAND ${Python3_EXECUTABLE} -m unittest discover
                -s ${PROJECT_SOURCE_DIR}/miniprefix/tests -v)
        set_tests_properties(miniprefix_baseline_metrics_tests PROPERTIES
            WORKING_DIRECTORY ${PROJECT_SOURCE_DIR}
            ENVIRONMENT "PYTHONDONTWRITEBYTECODE=1" TIMEOUT 60)
    endif()
endif()

if(TINYINFER_ENABLE_CUDA)
    add_executable(tinyinfer_cuda_runtime_tests cuda_runtime_test.cpp)
    target_link_libraries(tinyinfer_cuda_runtime_tests PRIVATE TinyInfer::cuda)
    add_executable(tinyinfer_cuda_kernel_tests cuda_kernel_test.cpp)
    target_link_libraries(tinyinfer_cuda_kernel_tests PRIVATE TinyInfer::cuda)
    target_compile_definitions(tinyinfer_cuda_kernel_tests PRIVATE TINYINFER_TEST_SOURCE_DIR="${CMAKE_CURRENT_SOURCE_DIR}")
    add_executable(tinyinfer_cuda_execution_plan_tests cuda_execution_plan_test.cpp)
    target_link_libraries(tinyinfer_cuda_execution_plan_tests PRIVATE TinyInfer::cuda)
    target_compile_definitions(tinyinfer_cuda_execution_plan_tests PRIVATE TINYINFER_TEST_SOURCE_DIR="${CMAKE_CURRENT_SOURCE_DIR}")
    add_executable(tinyinfer_cuda_toolchain_tests cuda_toolchain_test.cu)
    target_link_libraries(tinyinfer_cuda_toolchain_tests PRIVATE CUDA::cudart CUDA::cublas)
    set_target_properties(tinyinfer_cuda_toolchain_tests PROPERTIES
        CUDA_STANDARD 17 CUDA_STANDARD_REQUIRED YES CUDA_RUNTIME_LIBRARY Shared)
    add_executable(tinyinfer_cuda_static_fallback_tests cuda_static_fallback_test.cpp)
    target_link_libraries(tinyinfer_cuda_static_fallback_tests PRIVATE TinyInfer::cuda CUDA::cuda_driver)
    add_test(NAME tinyinfer_cuda_static_fallback_hidden_tests COMMAND tinyinfer_cuda_static_fallback_tests)
    set_tests_properties(tinyinfer_cuda_static_fallback_hidden_tests PROPERTIES ENVIRONMENT "CUDA_VISIBLE_DEVICES=-1" TIMEOUT 180)
    if(TINYINFER_CUDA_REQUIRE_DEVICE)
        add_test(NAME tinyinfer_cuda_static_fallback_context_tests COMMAND tinyinfer_cuda_static_fallback_tests --probe-context --require-device)
    else()
        add_test(NAME tinyinfer_cuda_static_fallback_context_tests COMMAND tinyinfer_cuda_static_fallback_tests --probe-context)
    endif()
    set_tests_properties(tinyinfer_cuda_static_fallback_context_tests PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 180)
    foreach(kind runtime toolchain kernel execution_plan)
        if(TINYINFER_CUDA_REQUIRE_DEVICE)
            add_test(NAME tinyinfer_cuda_${kind}_tests COMMAND tinyinfer_cuda_${kind}_tests --require-device)
        else()
            add_test(NAME tinyinfer_cuda_${kind}_tests COMMAND tinyinfer_cuda_${kind}_tests)
        endif()
        set_tests_properties(tinyinfer_cuda_${kind}_tests PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 180)
    endforeach()
endif()

# Existing tests also use assert(). Keep those checks active in Release gates.
get_property(TINYINFER_TEST_TARGETS DIRECTORY PROPERTY BUILDSYSTEM_TARGETS)
foreach(TINYINFER_TEST_TARGET IN LISTS TINYINFER_TEST_TARGETS)
    if(MSVC)
        target_compile_options(${TINYINFER_TEST_TARGET} PRIVATE
            $<$<COMPILE_LANGUAGE:CXX>:/UNDEBUG>
            $<$<COMPILE_LANGUAGE:CUDA>:-UNDEBUG>)
    else()
        target_compile_options(${TINYINFER_TEST_TARGET} PRIVATE -UNDEBUG)
    endif()
endforeach()

# Optional Python example integration; no Python dependency for core-only builds.
if(TARGET tinyinfer_serving_worker)
    add_executable(tinyinfer_paged_attention_tests paged_attention_test.cpp)
    target_link_libraries(tinyinfer_paged_attention_tests PRIVATE TinyInfer::tinyinfer)
    add_test(NAME tinyinfer_paged_attention_tests COMMAND tinyinfer_paged_attention_tests)
    if(TARGET tinyinfer_serving_paged_cuda)
        add_executable(tinyinfer_cuda_paged_attention_tests paged_attention_test.cpp)
        target_compile_definitions(tinyinfer_cuda_paged_attention_tests PRIVATE TINYINFER_SERVING_CUDA=1)
        target_link_libraries(tinyinfer_cuda_paged_attention_tests PRIVATE tinyinfer_serving_paged_cuda CUDA::cudart)
        if(TINYINFER_CUDA_REQUIRE_DEVICE)
            add_test(NAME tinyinfer_cuda_paged_attention_tests COMMAND tinyinfer_cuda_paged_attention_tests --require-device)
        else()
            add_test(NAME tinyinfer_cuda_paged_attention_tests COMMAND tinyinfer_cuda_paged_attention_tests)
        endif()
        set_tests_properties(tinyinfer_cuda_paged_attention_tests PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 180)
    endif()
    find_package(Python3 3.7 COMPONENTS Interpreter QUIET)
    if(Python3_Interpreter_FOUND)
        set(TINYINFER_SERVING_CUDA_ENV)
        if(TARGET tinyinfer_serving_cuda_worker)
            list(APPEND TINYINFER_SERVING_CUDA_ENV "TINYINFER_SERVING_CUDA_WORKER=$<TARGET_FILE:tinyinfer_serving_cuda_worker>")
        endif()
        add_test(NAME tinyinfer_serving_scheduler_tests
            COMMAND ${CMAKE_COMMAND} -E env PYTHONDONTWRITEBYTECODE=1
                "TINYINFER_SERVING_WORKER=$<TARGET_FILE:tinyinfer_serving_worker>"
                ${TINYINFER_SERVING_CUDA_ENV}
                ${Python3_EXECUTABLE} -m unittest discover
                -s ${PROJECT_SOURCE_DIR}/examples/serving_scheduler -v)
        set_tests_properties(tinyinfer_serving_scheduler_tests PROPERTIES TIMEOUT 180)
    endif()
endif()

if(TARGET miniprefix_cuda)
    add_executable(miniprefix_cuda_attention_tests ${PROJECT_SOURCE_DIR}/miniprefix/tests/attention_test.cu)
    target_link_libraries(miniprefix_cuda_attention_tests PRIVATE CUDA::cudart)
    set_target_properties(miniprefix_cuda_attention_tests PROPERTIES
        CUDA_STANDARD 17 CUDA_STANDARD_REQUIRED YES CUDA_RUNTIME_LIBRARY Shared)
    target_compile_options(miniprefix_cuda_attention_tests PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:--fmad=false>)
    if(TINYINFER_CUDA_REQUIRE_DEVICE)
        add_test(NAME miniprefix_cuda_attention_tests COMMAND miniprefix_cuda_attention_tests --require-device)
    else()
        add_test(NAME miniprefix_cuda_attention_tests COMMAND miniprefix_cuda_attention_tests)
    endif()
    set_tests_properties(miniprefix_cuda_attention_tests PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 180)
endif()

add_executable(tinyinfer_graph_conv2d_tests graph_conv2d_test.cpp)
target_link_libraries(tinyinfer_graph_conv2d_tests PRIVATE TinyInfer::tinyinfer)
add_test(NAME tinyinfer_graph_conv2d_tests COMMAND tinyinfer_graph_conv2d_tests)
