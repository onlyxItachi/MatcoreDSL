# The production variant has no candidate injection exports. Compile tests that
# require fault injection against a separate variant rather than exposing an
# arbitrary callback in the trusted runtime interface.
foreach(target IN ITEMS matcore_closed_host_v1 matcore_closed_host_test_v1)
  add_library(${target} STATIC ../../lib/runtime/closed_host_v1.cpp
    ../../lib/platform/closed_fp_environment_v1.cpp)
  target_compile_features(${target} PUBLIC cxx_std_20)
  target_include_directories(${target} PUBLIC
    "${CMAKE_CURRENT_SOURCE_DIR}/../../lib/runtime"
    "${CMAKE_CURRENT_SOURCE_DIR}/../../include")
  target_compile_options(${target} PRIVATE
    -frounding-math -ftrapping-math -ffp-contract=off)
  target_link_libraries(${target} PRIVATE m)
  mdslc_target_enable_warnings(${target} WERROR)
endforeach()
target_compile_definitions(matcore_closed_host_test_v1 PRIVATE
  MDSLC_CLOSED_HOST_TESTING=1)

function(mdslc_closed_host_test target source library name)
  add_executable(${target} ${source})
  target_link_libraries(${target} PRIVATE ${library})
  target_compile_options(${target} PRIVATE
    -frounding-math -ftrapping-math -ffp-contract=off)
  if(library STREQUAL "matcore_closed_host_test_v1")
    target_compile_definitions(${target} PRIVATE MDSLC_CLOSED_HOST_TESTING=1)
  endif()
  mdslc_target_enable_warnings(${target} WERROR)
  add_test(NAME ${name} COMMAND ${target})
endfunction()

mdslc_closed_host_test(matcore_closed_host_tests closed_host_v1_test.cpp
  matcore_closed_host_test_v1 runtime.closed_host.contract_v1)
mdslc_closed_host_test(matcore_closed_host_forwarded_independent_tests
  forwarded_read_independent_test.cpp matcore_closed_host_test_v1
  runtime.closed_host.forwarded_read_independent_v1)
mdslc_closed_host_test(matcore_ranked_resource_tests ranked_gemv_adapter_test.cpp
  matcore_closed_host_test_v1 runtime.closed_host.ranked_resources_v1)
if(MDSLC_CLOSED_CPU_X86)
  mdslc_closed_host_test(matcore_general_unavailable_tests general_adapter_test.cpp
    matcore_closed_host_test_v1 runtime.closed_host.general_unavailable_v1)
  add_executable(matcore_general_adapter_tests general_adapter_test.cpp
    ../../lib/runtime/closed_host_v1.cpp ../../lib/platform/closed_fp_environment_v1.cpp)
  target_compile_features(matcore_general_adapter_tests PRIVATE cxx_std_20)
  target_compile_definitions(matcore_general_adapter_tests PRIVATE MDSLC_CLOSED_HOST_TESTING
    MDSLC_CLOSED_HOST_GENERATED_STRICT MDSLC_CLOSED_HOST_SOURCE_GEMV
    MDSLC_CLOSED_HOST_SOURCE_SCALAR MDSLC_CLOSED_HOST_SOURCE_GENERAL)
  target_include_directories(matcore_general_adapter_tests PRIVATE ../../lib/runtime ../../include)
  target_compile_options(matcore_general_adapter_tests PRIVATE -frounding-math -ftrapping-math -ffp-contract=off)
  target_link_libraries(matcore_general_adapter_tests PRIVATE m)
  target_link_options(matcore_general_adapter_tests PRIVATE "LINKER:--wrap=fegetenv")
  mdslc_target_enable_warnings(matcore_general_adapter_tests WERROR)
  add_test(NAME runtime.closed_host.general_strong_slot_test_doubles_v1 COMMAND matcore_general_adapter_tests)
  mdslc_closed_host_test(matcore_matrix_unavailable_tests matrix_adapter_test.cpp
    matcore_closed_host_test_v1 runtime.closed_host.matrix_unavailable_v1)
  add_executable(matcore_matrix_adapter_tests matrix_adapter_test.cpp
    ../../lib/runtime/closed_host_v1.cpp ../../lib/platform/closed_fp_environment_v1.cpp)
  target_compile_features(matcore_matrix_adapter_tests PRIVATE cxx_std_20)
  target_compile_definitions(matcore_matrix_adapter_tests PRIVATE MDSLC_CLOSED_HOST_TESTING
    MDSLC_CLOSED_HOST_SOURCE_SCALAR MDSLC_CLOSED_HOST_SOURCE_VECTOR MDSLC_CLOSED_HOST_SOURCE_RANK3
    MDSLC_CLOSED_HOST_SOURCE_MATRIX MDSLC_TEST_MATRIX_SLOTS)
  target_include_directories(matcore_matrix_adapter_tests PRIVATE ../../lib/runtime ../../include)
  target_compile_options(matcore_matrix_adapter_tests PRIVATE -frounding-math -ftrapping-math -ffp-contract=off)
  target_link_libraries(matcore_matrix_adapter_tests PRIVATE m)
  mdslc_target_enable_warnings(matcore_matrix_adapter_tests WERROR)
  add_test(NAME runtime.closed_host.matrix_strong_slot_test_doubles_v1 COMMAND matcore_matrix_adapter_tests)
  mdslc_closed_host_test(matcore_dense_unavailable_tests dense_adapter_test.cpp
    matcore_closed_host_test_v1 runtime.closed_host.dense_unavailable_v1)
  add_executable(matcore_dense_adapter_tests dense_adapter_test.cpp
    ../../lib/runtime/closed_host_v1.cpp ../../lib/platform/closed_fp_environment_v1.cpp)
  target_compile_features(matcore_dense_adapter_tests PRIVATE cxx_std_20)
  target_compile_definitions(matcore_dense_adapter_tests PRIVATE MDSLC_CLOSED_HOST_TESTING
    MDSLC_CLOSED_HOST_SOURCE_SCALAR MDSLC_CLOSED_HOST_SOURCE_VECTOR MDSLC_CLOSED_HOST_SOURCE_RANK3
    MDSLC_CLOSED_HOST_SOURCE_MATRIX MDSLC_CLOSED_HOST_SOURCE_DENSE MDSLC_TEST_DENSE_SLOTS)
  target_include_directories(matcore_dense_adapter_tests PRIVATE ../../lib/runtime ../../include)
  target_compile_options(matcore_dense_adapter_tests PRIVATE -frounding-math -ftrapping-math -ffp-contract=off)
  target_link_libraries(matcore_dense_adapter_tests PRIVATE m)
  mdslc_target_enable_warnings(matcore_dense_adapter_tests WERROR)
  add_test(NAME runtime.closed_host.dense_strong_slot_test_doubles_v1 COMMAND matcore_dense_adapter_tests)
  mdslc_closed_host_test(matcore_rank3_unavailable_tests rank3_adapter_test.cpp
    matcore_closed_host_test_v1 runtime.closed_host.rank3_unavailable_v1)
  add_executable(matcore_rank3_adapter_tests rank3_adapter_test.cpp
    ../../lib/runtime/closed_host_v1.cpp ../../lib/platform/closed_fp_environment_v1.cpp)
  target_compile_features(matcore_rank3_adapter_tests PRIVATE cxx_std_20)
  target_compile_definitions(matcore_rank3_adapter_tests PRIVATE MDSLC_CLOSED_HOST_TESTING
    MDSLC_CLOSED_HOST_SOURCE_SCALAR MDSLC_CLOSED_HOST_SOURCE_VECTOR MDSLC_CLOSED_HOST_SOURCE_RANK3 MDSLC_TEST_RANK3_SLOTS)
  target_include_directories(matcore_rank3_adapter_tests PRIVATE ../../lib/runtime ../../include)
  target_compile_options(matcore_rank3_adapter_tests PRIVATE -frounding-math -ftrapping-math -ffp-contract=off)
  target_link_libraries(matcore_rank3_adapter_tests PRIVATE m)
  mdslc_target_enable_warnings(matcore_rank3_adapter_tests WERROR)
  add_test(NAME runtime.closed_host.rank3_strong_slot_test_doubles_v1 COMMAND matcore_rank3_adapter_tests)
  mdslc_closed_host_test(matcore_vector_unavailable_tests vector_map_adapter_test.cpp
    matcore_closed_host_test_v1 runtime.closed_host.vector_unavailable_v1)
  add_executable(matcore_vector_map_adapter_tests vector_map_adapter_test.cpp
    ../../lib/runtime/closed_host_v1.cpp ../../lib/platform/closed_fp_environment_v1.cpp)
  target_compile_features(matcore_vector_map_adapter_tests PRIVATE cxx_std_20)
  target_compile_definitions(matcore_vector_map_adapter_tests PRIVATE
    MDSLC_CLOSED_HOST_TESTING MDSLC_CLOSED_HOST_SOURCE_SCALAR MDSLC_CLOSED_HOST_SOURCE_VECTOR MDSLC_TEST_VECTOR_SLOTS)
  target_include_directories(matcore_vector_map_adapter_tests PRIVATE ../../lib/runtime ../../include)
  target_compile_options(matcore_vector_map_adapter_tests PRIVATE -frounding-math -ftrapping-math -ffp-contract=off)
  target_link_libraries(matcore_vector_map_adapter_tests PRIVATE m)
  mdslc_target_enable_warnings(matcore_vector_map_adapter_tests WERROR)
  add_test(NAME runtime.closed_host.vector_strong_slot_test_doubles_v1 COMMAND matcore_vector_map_adapter_tests)
  mdslc_closed_host_test(matcore_scalar_unavailable_tests scalar_expression_adapter_test.cpp
    matcore_closed_host_test_v1 runtime.closed_host.scalar_unavailable_v1)
  add_executable(matcore_scalar_expression_adapter_tests scalar_expression_adapter_test.cpp
    ../../lib/runtime/closed_host_v1.cpp ../../lib/platform/closed_fp_environment_v1.cpp)
  target_compile_features(matcore_scalar_expression_adapter_tests PRIVATE cxx_std_20)
  target_compile_definitions(matcore_scalar_expression_adapter_tests PRIVATE
    MDSLC_CLOSED_HOST_TESTING MDSLC_CLOSED_HOST_SOURCE_SCALAR MDSLC_TEST_SCALAR_SLOTS)
  target_include_directories(matcore_scalar_expression_adapter_tests PRIVATE ../../lib/runtime ../../include)
  target_compile_options(matcore_scalar_expression_adapter_tests PRIVATE
    -frounding-math -ftrapping-math -ffp-contract=off)
  target_link_libraries(matcore_scalar_expression_adapter_tests PRIVATE m)
  mdslc_target_enable_warnings(matcore_scalar_expression_adapter_tests WERROR)
  add_test(NAME runtime.closed_host.scalar_strong_slot_test_doubles_v1
    COMMAND matcore_scalar_expression_adapter_tests)
  # Test doubles supply both strong GEMV leaf symbols directly. Not a
  # source/compiler/target qualification and never an installed component.
  add_executable(matcore_ranked_gemv_adapter_tests ranked_gemv_adapter_test.cpp
    ../../lib/runtime/closed_host_v1.cpp ../../lib/platform/closed_fp_environment_v1.cpp)
  target_compile_features(matcore_ranked_gemv_adapter_tests PRIVATE cxx_std_20)
  target_compile_definitions(matcore_ranked_gemv_adapter_tests PRIVATE
    MDSLC_CLOSED_HOST_TESTING MDSLC_CLOSED_HOST_SOURCE_GEMV MDSLC_TEST_GEMV_SLOTS)
  target_include_directories(matcore_ranked_gemv_adapter_tests PRIVATE
    ../../lib/runtime ../../include)
  target_compile_options(matcore_ranked_gemv_adapter_tests PRIVATE
    -frounding-math -ftrapping-math -ffp-contract=off)
  target_link_libraries(matcore_ranked_gemv_adapter_tests PRIVATE m)
  mdslc_target_enable_warnings(matcore_ranked_gemv_adapter_tests WERROR)
  add_test(NAME runtime.closed_host.gemv_strong_slot_test_doubles_v1
    COMMAND matcore_ranked_gemv_adapter_tests)
  # Preserve native-only test baselines above. This matched registry contains
  # both genuine single-GEMM and pair leaves; injection cannot replace the pair.
  mdslc_add_closed_candidate_runtime(matcore_closed_fused_pair_test_v1 TESTING)
  mdslc_closed_host_test(matcore_closed_host_strict_fused_pair_independent_tests
    strict_fused_pair_independent_test.cpp matcore_closed_fused_pair_test_v1
    runtime.closed_host.strict_fused_pair_independent_v1)
  set_tests_properties(runtime.closed_host.strict_fused_pair_independent_v1
    PROPERTIES TIMEOUT 60)
endif()
mdslc_closed_host_test(matcore_experimental_region_result_tests
  ../experimental_region/result_test.cpp matcore_closed_host_v1
  runtime.experimental_region.owning_result)
mdslc_closed_host_test(matcore_experimental_region_result_reverse_tests
  ../experimental_region/result_test.cpp matcore_closed_host_v1
  runtime.experimental_region.header_order)
target_compile_definitions(matcore_experimental_region_result_reverse_tests PRIVATE
  MDSLC_RESULT_REVERSE_HEADERS=1)
add_library(matcore_experimental_region_result_producer OBJECT
  ../experimental_region/mixed_configuration_producer.cpp)
target_link_libraries(matcore_experimental_region_result_producer PRIVATE matcore_closed_host_v1)
mdslc_target_enable_warnings(matcore_experimental_region_result_producer WERROR)
find_package(Threads REQUIRED)
add_executable(matcore_experimental_region_mixed_consumer
  ../experimental_region/mixed_configuration_consumer.cpp
  $<TARGET_OBJECTS:matcore_experimental_region_result_producer>)
target_link_libraries(matcore_experimental_region_mixed_consumer PRIVATE matcore_closed_host_v1 Threads::Threads)
target_compile_definitions(matcore_experimental_region_mixed_consumer PRIVATE
  _GLIBCXX_DEBUG=1 _GLIBCXX_USE_CXX11_ABI=0)
mdslc_target_enable_warnings(matcore_experimental_region_mixed_consumer WERROR)
add_test(NAME runtime.experimental_region.mixed_configuration_ownership
  COMMAND matcore_experimental_region_mixed_consumer)
mdslc_closed_host_test(matcore_experimental_region_independent_retirement
  ../experimental_region/independent_retirement_test.cpp matcore_closed_host_test_v1
  runtime.experimental_region.independent_retirement)
# Deliberately tests a self-move expression, not an accidental implementation move.
target_compile_options(matcore_experimental_region_independent_retirement PRIVATE -Wno-self-move)
add_library(matcore_experimental_region_independent_producer OBJECT
  ../experimental_region/independent_result_producer.cpp)
target_link_libraries(matcore_experimental_region_independent_producer PRIVATE matcore_closed_host_v1)
mdslc_target_enable_warnings(matcore_experimental_region_independent_producer WERROR)
add_executable(matcore_experimental_region_independent_consumer
  ../experimental_region/independent_result_consumer.cpp
  $<TARGET_OBJECTS:matcore_experimental_region_independent_producer>)
target_link_libraries(matcore_experimental_region_independent_consumer PRIVATE matcore_closed_host_v1 Threads::Threads)
target_compile_definitions(matcore_experimental_region_independent_consumer PRIVATE
  _GLIBCXX_DEBUG=1 _GLIBCXX_USE_CXX11_ABI=0)
mdslc_target_enable_warnings(matcore_experimental_region_independent_consumer WERROR)
add_test(NAME runtime.experimental_region.independent_mixed_configuration
  COMMAND matcore_experimental_region_independent_consumer)
add_test(NAME frontend.experimental_region.ordinary_link_rejected
  COMMAND "${CMAKE_COMMAND}"
    "-DCXX=${CMAKE_CXX_COMPILER}"
    "-DCXX_FLAGS=${CMAKE_CXX_FLAGS}"
    "-DLINK_FLAGS=${CMAKE_EXE_LINKER_FLAGS}"
    "-DINCLUDE_DIR=${CMAKE_CURRENT_SOURCE_DIR}/../../include"
    "-DRUNTIME=$<TARGET_FILE:matcore_closed_host_v1>"
    "-DOUTPUT_DIR=${CMAKE_CURRENT_BINARY_DIR}/experimental-ordinary"
    -P "${CMAKE_CURRENT_SOURCE_DIR}/../experimental_region/ordinary_link_fails.cmake")
mdslc_closed_host_test(matcore_closed_host_production_tests
  closed_host_production_test.cpp matcore_closed_host_v1
  runtime.closed_host.production_v1)
mdslc_closed_host_test(matcore_closed_host_independent_tests
  closed_host_independent_test.cpp matcore_closed_host_test_v1
  runtime.closed_host.independent_v1)
mdslc_closed_host_test(matcore_closed_host_allocation_tests
  closed_host_allocation_test.cpp matcore_closed_host_v1
  runtime.closed_host.allocation_v1)
mdslc_closed_host_test(matcore_closed_private_value_tests private_value_test.cpp
  matcore_closed_host_v1 runtime.closed_host.private_value_v2)
target_link_libraries(matcore_closed_private_value_tests PRIVATE Threads::Threads)
target_compile_options(matcore_closed_private_value_tests PRIVATE -Wno-self-assign-overloaded -Wno-self-move)
mdslc_closed_host_test(matcore_closed_private_value_independent_tests
  private_value_independent_test.cpp matcore_closed_host_v1
  runtime.closed_host.private_value_independent_v2)
target_link_libraries(matcore_closed_private_value_independent_tests PRIVATE Threads::Threads)
add_library(matcore_closed_private_value_producer OBJECT private_value_producer.cpp)
target_link_libraries(matcore_closed_private_value_producer PRIVATE matcore_closed_host_v1)
mdslc_target_enable_warnings(matcore_closed_private_value_producer WERROR)
add_executable(matcore_closed_private_value_consumer private_value_consumer.cpp
  $<TARGET_OBJECTS:matcore_closed_private_value_producer>)
target_link_libraries(matcore_closed_private_value_consumer PRIVATE matcore_closed_host_v1 Threads::Threads)
target_compile_definitions(matcore_closed_private_value_consumer PRIVATE
  _GLIBCXX_DEBUG=1 _GLIBCXX_USE_CXX11_ABI=0)
mdslc_target_enable_warnings(matcore_closed_private_value_consumer WERROR)
add_test(NAME runtime.closed_host.private_value_mixed_configuration_v2
  COMMAND matcore_closed_private_value_consumer)
add_test(NAME runtime.closed_host.private_value_abi_v2
  COMMAND "${CMAKE_COMMAND}"
    "-DCXX=${CMAKE_CXX_COMPILER}" "-DNM=${CMAKE_NM}" "-DOBJCOPY=${CMAKE_OBJCOPY}"
    "-DSOURCE_DIR=${CMAKE_CURRENT_SOURCE_DIR}"
    "-DINCLUDE_DIR=${CMAKE_CURRENT_SOURCE_DIR}/../../lib/runtime"
    "-DPUBLIC_INCLUDE_DIR=${CMAKE_CURRENT_SOURCE_DIR}/../../include"
    "-DRUNTIME=$<TARGET_FILE:matcore_closed_host_v1>"
    "-DOUTPUT_DIR=${CMAKE_CURRENT_BINARY_DIR}/private-value-abi"
    "-DCXX_FLAGS=${CMAKE_CXX_FLAGS}" "-DLINK_FLAGS=${CMAKE_EXE_LINKER_FLAGS}"
    -P "${CMAKE_CURRENT_SOURCE_DIR}/check_private_value_abi.cmake")
add_test(NAME runtime.closed_host.authority_v1
  COMMAND "${CMAKE_COMMAND}"
    "-DCXX=${CMAKE_CXX_COMPILER}"
    "-DNM=${CMAKE_NM}"
    "-DSOURCE_DIR=${CMAKE_CURRENT_SOURCE_DIR}"
    "-DINCLUDE_DIR=${CMAKE_CURRENT_SOURCE_DIR}/../../lib/runtime"
    "-DPUBLIC_INCLUDE_DIR=${CMAKE_CURRENT_SOURCE_DIR}/../../include"
    "-DPRODUCTION_LIBRARY=$<TARGET_FILE:matcore_closed_host_v1>"
    "-DOUTPUT_DIR=${CMAKE_CURRENT_BINARY_DIR}/authority"
    "-DCXX_FLAGS=${CMAKE_CXX_FLAGS}"
    "-DLINK_FLAGS=${CMAKE_EXE_LINKER_FLAGS}"
    -P "${CMAKE_CURRENT_SOURCE_DIR}/check_closed_host_authority.cmake")
