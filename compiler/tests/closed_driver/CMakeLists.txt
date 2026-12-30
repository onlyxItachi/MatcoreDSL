# Tests consume the production compiler components from lib/regions.
if(NOT TARGET matcore_experimental_region_compiler)
  return()
endif()
add_executable(matcore_frozen_host_codegen_test frozen_host_test.cpp)
target_include_directories(matcore_frozen_host_codegen_test SYSTEM PRIVATE
  ${LLVM_INCLUDE_DIRS} ${CLANG_INCLUDE_DIRS})
target_link_libraries(matcore_frozen_host_codegen_test PRIVATE
  matcore_frozen_host_codegen MatcoreDSL::PlatformSupportV1)
mdslc_target_match_llvm_rtti(matcore_frozen_host_codegen_test)
execute_process(COMMAND "${MDSLC_CLANGXX_EXECUTABLE}" -print-resource-dir
  OUTPUT_VARIABLE closed_driver_resource_dir
  OUTPUT_STRIP_TRAILING_WHITESPACE COMMAND_ERROR_IS_FATAL ANY)
add_test(NAME frontend.frozen_host_codegen
  COMMAND matcore_frozen_host_codegen_test
  "${MDSLC_CLANGXX_EXECUTABLE}" "${closed_driver_resource_dir}")

add_executable(matcore_frozen_host_independent_test frozen_host_independent_test.cpp)
target_include_directories(matcore_frozen_host_independent_test SYSTEM PRIVATE
  ${LLVM_INCLUDE_DIRS} ${CLANG_INCLUDE_DIRS})
target_link_libraries(matcore_frozen_host_independent_test PRIVATE
  matcore_frozen_host_codegen MatcoreDSL::PlatformSupportV1)
mdslc_target_match_llvm_rtti(matcore_frozen_host_independent_test)
add_test(NAME frontend.frozen_host_independent
  COMMAND matcore_frozen_host_independent_test
  "${MDSLC_CLANGXX_EXECUTABLE}" "${closed_driver_resource_dir}")

add_executable(matcore_experimental_compile_test experimental_compile_test.cpp)
target_link_libraries(matcore_experimental_compile_test PRIVATE
  matcore_experimental_region_compiler MatcoreDSL::PlatformSupportV1)
mdslc_target_enable_warnings(matcore_experimental_compile_test WERROR)
mdslc_target_match_llvm_rtti(matcore_experimental_compile_test)
add_dependencies(matcore_experimental_compile_test matcore_closed_candidates_isolated_v1)
set(experimental_compiler_test_flags)
if(MDSLC_CLOSED_REGION_CXX_FLAGS MATCHES "fsanitize=.*address")
  list(APPEND experimental_compiler_test_flags --asan)
endif()
add_test(NAME frontend.experimental_source_generated_execution
  COMMAND matcore_experimental_compile_test
  "${MDSLC_CLANGXX_EXECUTABLE}" "${closed_driver_resource_dir}"
  "${CMAKE_CURRENT_SOURCE_DIR}/../.."
  "$<TARGET_FILE:matcore_closed_candidates_isolated_v1>"
  "$<TARGET_FILE:matcore_runtime>" ${experimental_compiler_test_flags})
set_tests_properties(frontend.experimental_source_generated_execution PROPERTIES TIMEOUT 180)

if(TARGET mdslc-region)
  if(MDSLC_CLOSED_CPU_X86 AND MDSLC_EXPERIMENTAL_CPU_GEMM_SCHEDULE STREQUAL "scalar")
    add_executable(matcore_mlir_native_proposal_test ../mlir_native/proposal_test.cpp)
    target_link_libraries(matcore_mlir_native_proposal_test PRIVATE
      matcore_region_driver_support matcore_experimental_region_compiler)
    mdslc_target_enable_warnings(matcore_mlir_native_proposal_test WERROR)
    mdslc_target_match_llvm_rtti(matcore_mlir_native_proposal_test)
    add_test(NAME frontend.mlir_native_proposal
      COMMAND matcore_mlir_native_proposal_test
        "${CMAKE_CURRENT_SOURCE_DIR}/../../examples/experimental/two_gemm.mdsl"
        "${CMAKE_CURRENT_SOURCE_DIR}/../mlir_native/forward.mdsl")
    set_tests_properties(frontend.mlir_native_proposal PROPERTIES TIMEOUT 180)
    add_executable(matcore_scalar_proposal_test ../typed_math/scalar_proposal_test.cpp)
    target_link_libraries(matcore_scalar_proposal_test PRIVATE
      matcore_region_driver_support matcore_experimental_region_compiler)
    mdslc_target_enable_warnings(matcore_scalar_proposal_test WERROR)
    mdslc_target_match_llvm_rtti(matcore_scalar_proposal_test)
    add_test(NAME frontend.mlir_native_scalar_proposal
      COMMAND matcore_scalar_proposal_test "${CMAKE_CURRENT_SOURCE_DIR}/../typed_math/scalar_only.mdsl")
    set_tests_properties(frontend.mlir_native_scalar_proposal PROPERTIES TIMEOUT 180)
    add_test(NAME frontend.mlir_native_vector_proposal
      COMMAND matcore_scalar_proposal_test "${CMAKE_CURRENT_SOURCE_DIR}/../typed_math/vector_alias.mdsl" --vector)
    set_tests_properties(frontend.mlir_native_vector_proposal PROPERTIES TIMEOUT 180)
    add_test(NAME frontend.mlir_native_rank3_proposal
      COMMAND matcore_scalar_proposal_test "${CMAKE_CURRENT_SOURCE_DIR}/../typed_math/rank3.mdsl" --rank3)
    set_tests_properties(frontend.mlir_native_rank3_proposal PROPERTIES TIMEOUT 180)
    add_test(NAME frontend.mlir_native_matrix_proposal
      COMMAND matcore_scalar_proposal_test "${CMAKE_CURRENT_SOURCE_DIR}/../typed_math/matrix_chain.mdsl" --matrix)
    set_tests_properties(frontend.mlir_native_matrix_proposal PROPERTIES TIMEOUT 180)
    add_test(NAME frontend.mlir_native_dense_proposal
      COMMAND matcore_scalar_proposal_test "${CMAKE_CURRENT_SOURCE_DIR}/../typed_math/dense_chain.mdsl" --dense)
    set_tests_properties(frontend.mlir_native_dense_proposal PROPERTIES TIMEOUT 180)
    add_test(NAME frontend.mlir_native_snapshot_proposal
      COMMAND matcore_scalar_proposal_test "${CMAKE_CURRENT_SOURCE_DIR}/../typed_math/snapshot.mdsl" --snapshot)
    set_tests_properties(frontend.mlir_native_snapshot_proposal PROPERTIES TIMEOUT 180)
    add_test(NAME frontend.mlir_native_view2_proposal
      COMMAND matcore_scalar_proposal_test "${CMAKE_CURRENT_SOURCE_DIR}/../typed_math/view2.mdsl" --view2)
    set_tests_properties(frontend.mlir_native_view2_proposal PROPERTIES TIMEOUT 180)
    add_test(NAME frontend.mlir_native_general_proposal
      COMMAND matcore_scalar_proposal_test "${CMAKE_CURRENT_SOURCE_DIR}/../typed_math/general_unseen_energy.mdsl" --general)
    set_tests_properties(frontend.mlir_native_general_proposal PROPERTIES TIMEOUT 180)
    add_test(NAME frontend.mlir_native_reuse_proposal
      COMMAND matcore_scalar_proposal_test "${CMAKE_CURRENT_SOURCE_DIR}/../typed_math/general_bound.mdsl" --reuse)
    set_tests_properties(frontend.mlir_native_reuse_proposal PROPERTIES TIMEOUT 180)
    add_test(NAME frontend.mlir_native_map_sum_proposal
      COMMAND matcore_scalar_proposal_test "${CMAKE_CURRENT_SOURCE_DIR}/../typed_math/map_sum.mdsl" --map-sum)
    set_tests_properties(frontend.mlir_native_map_sum_proposal PROPERTIES TIMEOUT 180)
    add_test(NAME frontend.mlir_native_map_pair_proposal
      COMMAND matcore_scalar_proposal_test "${CMAKE_CURRENT_SOURCE_DIR}/../typed_math/map_pair.mdsl" --map-pair)
    set_tests_properties(frontend.mlir_native_map_pair_proposal PROPERTIES TIMEOUT 180)
    add_test(NAME frontend.mlir_native_map_chain_proposal
      COMMAND matcore_scalar_proposal_test "${CMAKE_CURRENT_SOURCE_DIR}/../typed_math/map_chain.mdsl" --map-chain)
    set_tests_properties(frontend.mlir_native_map_chain_proposal PROPERTIES TIMEOUT 180)
    add_test(NAME frontend.mlir_native_root_maps_proposal
      COMMAND matcore_scalar_proposal_test "${CMAKE_CURRENT_SOURCE_DIR}/../typed_math/root_maps.mdsl" --root-maps)
    set_tests_properties(frontend.mlir_native_root_maps_proposal PROPERTIES TIMEOUT 180)
    add_test(NAME frontend.mlir_native_scalar_chain_proposal
      COMMAND matcore_scalar_proposal_test "${CMAKE_CURRENT_SOURCE_DIR}/../typed_math/scalar_chain.mdsl" --scalar-chain)
    set_tests_properties(frontend.mlir_native_scalar_chain_proposal PROPERTIES TIMEOUT 180)
    add_test(NAME frontend.mlir_native_project_chain_proposal
      COMMAND matcore_scalar_proposal_test "${CMAKE_CURRENT_SOURCE_DIR}/../typed_math/project_chain.mdsl" --project-chain)
    set_tests_properties(frontend.mlir_native_project_chain_proposal PROPERTIES TIMEOUT 180)
    add_test(NAME frontend.mlir_native_retirement_proposal
      COMMAND matcore_scalar_proposal_test "${CMAKE_CURRENT_SOURCE_DIR}/../typed_math/map_sum.mdsl" --retire)
    set_tests_properties(frontend.mlir_native_retirement_proposal PROPERTIES TIMEOUT 180)
    add_executable(matcore_carry_proposal_test ../typed_math/carry_proposal_test.cpp)
    target_link_libraries(matcore_carry_proposal_test PRIVATE
      matcore_region_driver_support matcore_experimental_region_compiler)
    mdslc_target_enable_warnings(matcore_carry_proposal_test WERROR)
    mdslc_target_match_llvm_rtti(matcore_carry_proposal_test)
    add_test(NAME frontend.mlir_native_carry_reductions_proposal
      COMMAND matcore_carry_proposal_test "${CMAKE_CURRENT_SOURCE_DIR}/../typed_math/carry_reductions.mdsl")
    set_tests_properties(frontend.mlir_native_carry_reductions_proposal PROPERTIES TIMEOUT 180)
    add_executable(matcore_iterate_proposal_test ../typed_math/iterate_proposal_test.cpp)
    target_link_libraries(matcore_iterate_proposal_test PRIVATE
      matcore_region_driver_support matcore_experimental_region_compiler)
    mdslc_target_enable_warnings(matcore_iterate_proposal_test WERROR)
    mdslc_target_match_llvm_rtti(matcore_iterate_proposal_test)
    add_test(NAME frontend.mlir_native_iterate_proposal
      COMMAND matcore_iterate_proposal_test "${CMAKE_CURRENT_SOURCE_DIR}/../typed_math/iterate.mdsl")
    set_tests_properties(frontend.mlir_native_iterate_proposal PROPERTIES TIMEOUT 180)
    add_test(NAME frontend.mlir_native_borrow_inputs_proposal
      COMMAND matcore_scalar_proposal_test "${CMAKE_CURRENT_SOURCE_DIR}/../typed_math/borrow_masks.mdsl" --borrow)
    set_tests_properties(frontend.mlir_native_borrow_inputs_proposal PROPERTIES TIMEOUT 180)
    add_test(NAME frontend.mlir_native_bridge_proposal
      COMMAND matcore_scalar_proposal_test "${CMAKE_CURRENT_SOURCE_DIR}/../typed_math/bridge.mdsl" --bridge)
    set_tests_properties(frontend.mlir_native_bridge_proposal PROPERTIES TIMEOUT 180)
    add_executable(matcore_mlir_native_fused_proposal_test ../mlir_native/fused_proposal_test.cpp)
    target_link_libraries(matcore_mlir_native_fused_proposal_test PRIVATE
      matcore_region_driver_support matcore_experimental_region_compiler)
    mdslc_target_enable_warnings(matcore_mlir_native_fused_proposal_test WERROR)
    mdslc_target_match_llvm_rtti(matcore_mlir_native_fused_proposal_test)
    add_test(NAME frontend.mlir_native_fused_proposal
      COMMAND matcore_mlir_native_fused_proposal_test
        "${CMAKE_CURRENT_SOURCE_DIR}/strict_fused_pair.mdsl"
        "${CMAKE_CURRENT_SOURCE_DIR}/../../examples/experimental/two_gemm.mdsl")
    set_tests_properties(frontend.mlir_native_fused_proposal PROPERTIES TIMEOUT 180)
    add_executable(matcore_mlir_native_fault_test ../mlir_native/fault_test.cpp)
    target_link_libraries(matcore_mlir_native_fault_test PRIVATE
      matcore_region_driver_support matcore_experimental_region_compiler)
    add_dependencies(matcore_mlir_native_fault_test matcore_closed_candidates_testing_v1)
    mdslc_target_enable_warnings(matcore_mlir_native_fault_test WERROR)
    mdslc_target_match_llvm_rtti(matcore_mlir_native_fault_test)
    set(mlir_native_fault_flags)
    if(MDSLC_CLOSED_REGION_CXX_FLAGS MATCHES "fsanitize=.*address")
      list(APPEND mlir_native_fault_flags --sanitized)
    endif()
    add_test(NAME frontend.mlir_native_faults
      COMMAND matcore_mlir_native_fault_test "${CMAKE_CURRENT_SOURCE_DIR}/../.."
        "$<TARGET_FILE:matcore_closed_candidates_testing_v1>" ${mlir_native_fault_flags})
    set_tests_properties(frontend.mlir_native_faults PROPERTIES TIMEOUT 240)
    add_test(NAME frontend.mlir_native_fused_faults
      COMMAND matcore_mlir_native_fault_test "${CMAKE_CURRENT_SOURCE_DIR}/../.."
        "$<TARGET_FILE:matcore_closed_candidates_testing_v1>" --fused-pair ${mlir_native_fault_flags})
    set_tests_properties(frontend.mlir_native_fused_faults PROPERTIES TIMEOUT 240)
    add_executable(matcore_mlir_native_avx2_report ../mlir_native/avx2_report_test.cpp
      ../../lib/platform/closed_cpu_isa_v1.cpp)
    target_link_libraries(matcore_mlir_native_avx2_report PRIVATE
      matcore_region_driver_support matcore_experimental_region_compiler)
    mdslc_target_enable_warnings(matcore_mlir_native_avx2_report WERROR)
    mdslc_target_match_llvm_rtti(matcore_mlir_native_avx2_report)
    add_test(NAME frontend.mlir_native_avx2_report COMMAND matcore_mlir_native_avx2_report
      "${CMAKE_CURRENT_SOURCE_DIR}/../.." ${mlir_native_fault_flags})
    set_tests_properties(frontend.mlir_native_avx2_report PROPERTIES TIMEOUT 240 SKIP_RETURN_CODE 77)
    find_package(Python3 COMPONENTS Interpreter REQUIRED)
    add_test(NAME driver.mlir_native_execution
      COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/../mlir_native/run.py"
        --driver "$<TARGET_FILE:mdslc-region>"
        --compiler-source "${CMAKE_CURRENT_SOURCE_DIR}/../.."
        --stock-llvm "${CMAKE_BINARY_DIR}/lib/regions/strict-normal.ll"
        --stock-object "${CMAKE_BINARY_DIR}/lib/regions/strict-normal.o")
    set_tests_properties(driver.mlir_native_execution PROPERTIES TIMEOUT 600)
    add_test(NAME driver.mlir_native_graph
      COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/../mlir_native/graph.py"
        --driver "$<TARGET_FILE:mdslc-region>"
        --stock-llvm "${CMAKE_BINARY_DIR}/lib/regions/strict-normal.ll"
        --stock-object "${CMAKE_BINARY_DIR}/lib/regions/strict-normal.o")
    set_tests_properties(driver.mlir_native_graph PROPERTIES TIMEOUT 600
      LABELS "mlir_native" ENVIRONMENT "PYTHONDONTWRITEBYTECODE=1")
    add_test(NAME driver.mlir_native_schedules
      COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/../mlir_native/schedules.py"
        --driver "$<TARGET_FILE:mdslc-region>")
    set_tests_properties(driver.mlir_native_schedules PROPERTIES TIMEOUT 600
      ENVIRONMENT "PYTHONDONTWRITEBYTECODE=1")
    add_test(NAME driver.mlir_native_shims
      COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/../mlir_native/shims.py"
        --driver "$<TARGET_FILE:mdslc-region>")
    set_tests_properties(driver.mlir_native_shims PROPERTIES TIMEOUT 600
      ENVIRONMENT "PYTHONDONTWRITEBYTECODE=1")
    add_test(NAME driver.mlir_native_fused
      COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/../mlir_native/fused.py"
        --driver "$<TARGET_FILE:mdslc-region>"
        --stock-llvm "${CMAKE_BINARY_DIR}/lib/regions/strict-fused-pair-normal.ll"
        --stock-object "${CMAKE_BINARY_DIR}/lib/regions/strict-fused-pair-normal.o")
    set_tests_properties(driver.mlir_native_fused PROPERTIES TIMEOUT 600
      ENVIRONMENT "PYTHONDONTWRITEBYTECODE=1")
    add_test(NAME driver.mlir_native_avx2
      COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/../mlir_native/avx2.py"
        --driver "$<TARGET_FILE:mdslc-region>" --probe "$<TARGET_FILE:matcore_strict_avx2_normal_execution_test>"
        --stock-llvm "${CMAKE_BINARY_DIR}/lib/regions/strict-avx2-normal.ll"
        --stock-object "${CMAKE_BINARY_DIR}/lib/regions/strict-avx2-normal.o")
    set_tests_properties(driver.mlir_native_avx2 PROPERTIES TIMEOUT 600 SKIP_RETURN_CODE 77
      ENVIRONMENT "PYTHONDONTWRITEBYTECODE=1")
    add_test(NAME driver.typed_math_vector
      COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/../typed_math/vector.py"
        --driver "$<TARGET_FILE:mdslc-region>")
    set_tests_properties(driver.typed_math_vector PROPERTIES TIMEOUT 600
      ENVIRONMENT "PYTHONDONTWRITEBYTECODE=1")
    add_test(NAME driver.typed_math_vector_installed_relocated
      COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/../typed_math/vector.py"
        --install-build "${CMAKE_BINARY_DIR}" --cmake "${CMAKE_COMMAND}" --bindir "${CMAKE_INSTALL_BINDIR}")
    set_tests_properties(driver.typed_math_vector_installed_relocated PROPERTIES RUN_SERIAL TRUE TIMEOUT 240
      ENVIRONMENT "PYTHONDONTWRITEBYTECODE=1")
    add_test(NAME driver.typed_math_rank3
      COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/../typed_math/rank3.py"
        --driver "$<TARGET_FILE:mdslc-region>")
    set_tests_properties(driver.typed_math_rank3 PROPERTIES TIMEOUT 600
      ENVIRONMENT "PYTHONDONTWRITEBYTECODE=1")
    add_test(NAME driver.typed_math_rank3_installed_relocated
      COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/../typed_math/rank3.py"
        --install-build "${CMAKE_BINARY_DIR}" --cmake "${CMAKE_COMMAND}" --bindir "${CMAKE_INSTALL_BINDIR}")
    set_tests_properties(driver.typed_math_rank3_installed_relocated PROPERTIES RUN_SERIAL TRUE TIMEOUT 240
      ENVIRONMENT "PYTHONDONTWRITEBYTECODE=1")
    add_test(NAME driver.typed_math_matrix
      COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/../typed_math/matrix.py"
        --driver "$<TARGET_FILE:mdslc-region>")
    set_tests_properties(driver.typed_math_matrix PROPERTIES TIMEOUT 600
      ENVIRONMENT "PYTHONDONTWRITEBYTECODE=1")
    add_test(NAME driver.typed_math_matrix_installed_relocated
      COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/../typed_math/matrix.py"
        --install-build "${CMAKE_BINARY_DIR}" --cmake "${CMAKE_COMMAND}" --bindir "${CMAKE_INSTALL_BINDIR}")
    set_tests_properties(driver.typed_math_matrix_installed_relocated PROPERTIES RUN_SERIAL TRUE TIMEOUT 240
      ENVIRONMENT "PYTHONDONTWRITEBYTECODE=1")
    add_test(NAME driver.typed_math_dense
      COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/../typed_math/dense.py"
        --driver "$<TARGET_FILE:mdslc-region>")
    set_tests_properties(driver.typed_math_dense PROPERTIES TIMEOUT 600
      ENVIRONMENT "PYTHONDONTWRITEBYTECODE=1")
    add_test(NAME driver.typed_math_dense_installed_relocated
      COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/../typed_math/dense.py"
        --install-build "${CMAKE_BINARY_DIR}" --cmake "${CMAKE_COMMAND}" --bindir "${CMAKE_INSTALL_BINDIR}")
    set_tests_properties(driver.typed_math_dense_installed_relocated PROPERTIES RUN_SERIAL TRUE TIMEOUT 240
      ENVIRONMENT "PYTHONDONTWRITEBYTECODE=1")
    add_test(NAME driver.typed_math_snapshot
      COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/../typed_math/snapshot.py"
        --driver "$<TARGET_FILE:mdslc-region>")
    set_tests_properties(driver.typed_math_snapshot PROPERTIES TIMEOUT 600
      ENVIRONMENT "PYTHONDONTWRITEBYTECODE=1")
    add_test(NAME driver.typed_math_snapshot_installed_relocated
      COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/../typed_math/snapshot.py"
        --install-build "${CMAKE_BINARY_DIR}" --cmake "${CMAKE_COMMAND}" --bindir "${CMAKE_INSTALL_BINDIR}")
    set_tests_properties(driver.typed_math_snapshot_installed_relocated PROPERTIES RUN_SERIAL TRUE TIMEOUT 240
      ENVIRONMENT "PYTHONDONTWRITEBYTECODE=1")
    add_test(NAME driver.typed_math_view2
      COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/../typed_math/view2.py"
        --driver "$<TARGET_FILE:mdslc-region>")
    set_tests_properties(driver.typed_math_view2 PROPERTIES TIMEOUT 600
      ENVIRONMENT "PYTHONDONTWRITEBYTECODE=1")
    add_test(NAME driver.typed_math_view2_installed_relocated
      COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/../typed_math/view2.py"
        --install-build "${CMAKE_BINARY_DIR}" --cmake "${CMAKE_COMMAND}" --bindir "${CMAKE_INSTALL_BINDIR}")
    set_tests_properties(driver.typed_math_view2_installed_relocated PROPERTIES RUN_SERIAL TRUE TIMEOUT 240
      ENVIRONMENT "PYTHONDONTWRITEBYTECODE=1")
    add_test(NAME driver.typed_math_axis
      COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/../typed_math/axis.py"
        --driver "$<TARGET_FILE:mdslc-region>")
    set_tests_properties(driver.typed_math_axis PROPERTIES TIMEOUT 600
      ENVIRONMENT "PYTHONDONTWRITEBYTECODE=1")
    add_test(NAME driver.typed_math_axis_installed_relocated
      COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/../typed_math/axis.py"
        --install-build "${CMAKE_BINARY_DIR}" --cmake "${CMAKE_COMMAND}" --bindir "${CMAKE_INSTALL_BINDIR}")
    set_tests_properties(driver.typed_math_axis_installed_relocated PROPERTIES RUN_SERIAL TRUE TIMEOUT 240
      ENVIRONMENT "PYTHONDONTWRITEBYTECODE=1")
    add_test(NAME driver.typed_math_closure
      COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/../typed_math/closure.py"
        --driver "$<TARGET_FILE:mdslc-region>")
    set_tests_properties(driver.typed_math_closure PROPERTIES TIMEOUT 600
      ENVIRONMENT "PYTHONDONTWRITEBYTECODE=1")
    add_test(NAME driver.typed_math_closure_installed_relocated
      COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/../typed_math/closure.py"
        --install-build "${CMAKE_BINARY_DIR}" --cmake "${CMAKE_COMMAND}" --bindir "${CMAKE_INSTALL_BINDIR}")
    set_tests_properties(driver.typed_math_closure_installed_relocated PROPERTIES RUN_SERIAL TRUE TIMEOUT 240
      ENVIRONMENT "PYTHONDONTWRITEBYTECODE=1")
    add_test(NAME driver.typed_math_general
      COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/../typed_math/general.py"
        --driver "$<TARGET_FILE:mdslc-region>")
    set_tests_properties(driver.typed_math_general PROPERTIES TIMEOUT 600
      ENVIRONMENT "PYTHONDONTWRITEBYTECODE=1")
    add_test(NAME driver.typed_math_general_installed_relocated
      COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/../typed_math/general.py"
        --install-build "${CMAKE_BINARY_DIR}" --cmake "${CMAKE_COMMAND}" --bindir "${CMAKE_INSTALL_BINDIR}")
    set_tests_properties(driver.typed_math_general_installed_relocated PROPERTIES RUN_SERIAL TRUE TIMEOUT 240
      ENVIRONMENT "PYTHONDONTWRITEBYTECODE=1")
    if(NOT MDSLC_ENABLE_EXPERIMENTAL_NVVM AND NOT MDSLC_ENABLE_EXPERIMENTAL_ROCDL)
      add_test(NAME driver.typed_math_reuse
        COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/../typed_math/reuse.py"
          --driver "$<TARGET_FILE:mdslc-region>")
      add_test(NAME driver.typed_math_reuse_installed_relocated
        COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/../typed_math/reuse.py"
          --install-build "${CMAKE_BINARY_DIR}" --cmake "${CMAKE_COMMAND}" --bindir "${CMAKE_INSTALL_BINDIR}")
      add_test(NAME driver.typed_math_map_sum
        COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/../typed_math/map_sum.py"
          --driver "$<TARGET_FILE:mdslc-region>")
      add_test(NAME driver.typed_math_map_sum_installed_relocated
        COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/../typed_math/map_sum.py"
          --install-build "${CMAKE_BINARY_DIR}" --cmake "${CMAKE_COMMAND}" --bindir "${CMAKE_INSTALL_BINDIR}")
      add_test(NAME driver.typed_math_mapped_input
        COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/../typed_math/mapped_input.py"
          --driver "$<TARGET_FILE:mdslc-region>")
      add_test(NAME driver.typed_math_mapped_input_installed_relocated
        COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/../typed_math/mapped_input.py"
          --install-build "${CMAKE_BINARY_DIR}" --cmake "${CMAKE_COMMAND}" --bindir "${CMAKE_INSTALL_BINDIR}")
      add_test(NAME driver.typed_math_map_pair
        COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/../typed_math/map_pair.py"
          --driver "$<TARGET_FILE:mdslc-region>")
      add_test(NAME driver.typed_math_map_pair_installed_relocated
        COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/../typed_math/map_pair.py"
          --install-build "${CMAKE_BINARY_DIR}" --cmake "${CMAKE_COMMAND}" --bindir "${CMAKE_INSTALL_BINDIR}")
      add_test(NAME driver.typed_math_map_chain
        COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/../typed_math/map_chain.py"
          --driver "$<TARGET_FILE:mdslc-region>")
      add_test(NAME driver.typed_math_project_chain
        COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/../typed_math/project_chain.py"
          --driver "$<TARGET_FILE:mdslc-region>")
      add_test(NAME driver.typed_math_map_chain_installed_relocated
        COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/../typed_math/map_chain.py"
          --install-build "${CMAKE_BINARY_DIR}" --cmake "${CMAKE_COMMAND}" --bindir "${CMAKE_INSTALL_BINDIR}")
      add_test(NAME driver.typed_math_root_maps
        COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/../typed_math/root_maps.py"
          --driver "$<TARGET_FILE:mdslc-region>")
      add_test(NAME driver.typed_math_root_maps_installed_relocated
        COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/../typed_math/root_maps.py"
          --install-build "${CMAKE_BINARY_DIR}" --cmake "${CMAKE_COMMAND}" --bindir "${CMAKE_INSTALL_BINDIR}")
      add_test(NAME driver.typed_math_scalar_chain
        COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/../typed_math/scalar_chain.py"
          --driver "$<TARGET_FILE:mdslc-region>")
      add_test(NAME driver.typed_math_scalar_chain_installed_relocated
        COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/../typed_math/scalar_chain.py"
          --install-build "${CMAKE_BINARY_DIR}" --cmake "${CMAKE_COMMAND}" --bindir "${CMAKE_INSTALL_BINDIR}")
      add_test(NAME driver.typed_math_project_chain_installed_relocated
        COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/../typed_math/project_chain.py"
          --install-build "${CMAKE_BINARY_DIR}" --cmake "${CMAKE_COMMAND}" --bindir "${CMAKE_INSTALL_BINDIR}")
      add_test(NAME driver.typed_math_retirement
        COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/../typed_math/retirement.py"
          --driver "$<TARGET_FILE:mdslc-region>")
      add_test(NAME driver.typed_math_retirement_installed_relocated
        COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/../typed_math/retirement.py"
          --install-build "${CMAKE_BINARY_DIR}" --cmake "${CMAKE_COMMAND}" --bindir "${CMAKE_INSTALL_BINDIR}")
      add_test(NAME driver.typed_math_carry_reductions
        COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/../typed_math/carry_reductions.py"
          --driver "$<TARGET_FILE:mdslc-region>")
      add_test(NAME driver.typed_math_carry_reductions_installed_relocated
        COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/../typed_math/carry_reductions.py"
          --install-build "${CMAKE_BINARY_DIR}" --cmake "${CMAKE_COMMAND}" --bindir "${CMAKE_INSTALL_BINDIR}")
      add_test(NAME driver.typed_math_iterate
        COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/../typed_math/iterate.py"
          --driver "$<TARGET_FILE:mdslc-region>")
      add_test(NAME driver.typed_math_iterate_installed_relocated
        COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/../typed_math/iterate.py"
          --install-build "${CMAKE_BINARY_DIR}" --cmake "${CMAKE_COMMAND}" --bindir "${CMAKE_INSTALL_BINDIR}")
      add_test(NAME driver.typed_math_borrow_inputs
        COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/../typed_math/borrow_inputs.py"
          --driver "$<TARGET_FILE:mdslc-region>")
      add_test(NAME driver.typed_math_borrow_inputs_installed_relocated
        COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/../typed_math/borrow_inputs.py"
          --install-build "${CMAKE_BINARY_DIR}" --cmake "${CMAKE_COMMAND}" --bindir "${CMAKE_INSTALL_BINDIR}")
      add_test(NAME driver.typed_math_bridge
        COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/../typed_math/bridge.py"
          --driver "$<TARGET_FILE:mdslc-region>")
      add_test(NAME driver.typed_math_bridge_installed_relocated
        COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/../typed_math/bridge.py"
          --install-build "${CMAKE_BINARY_DIR}" --cmake "${CMAKE_COMMAND}" --bindir "${CMAKE_INSTALL_BINDIR}")
      set_tests_properties(driver.typed_math_reuse driver.typed_math_reuse_installed_relocated
        driver.typed_math_borrow_inputs driver.typed_math_borrow_inputs_installed_relocated
        driver.typed_math_bridge driver.typed_math_bridge_installed_relocated
        driver.typed_math_retirement driver.typed_math_retirement_installed_relocated
        driver.typed_math_carry_reductions driver.typed_math_carry_reductions_installed_relocated
        driver.typed_math_iterate driver.typed_math_iterate_installed_relocated
        driver.typed_math_map_sum driver.typed_math_map_sum_installed_relocated
        driver.typed_math_mapped_input driver.typed_math_mapped_input_installed_relocated
        driver.typed_math_map_pair driver.typed_math_map_pair_installed_relocated
        driver.typed_math_map_chain driver.typed_math_map_chain_installed_relocated
        driver.typed_math_root_maps driver.typed_math_root_maps_installed_relocated
        driver.typed_math_scalar_chain driver.typed_math_scalar_chain_installed_relocated
        driver.typed_math_project_chain driver.typed_math_project_chain_installed_relocated
        PROPERTIES RUN_SERIAL TRUE TIMEOUT 600
        ENVIRONMENT "PYTHONDONTWRITEBYTECODE=1;MDSLC_TEST_CXX=${MDSLC_CLANGXX_EXECUTABLE}")
      add_test(NAME driver.typed_math_shared_installed_relocated
        COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/../typed_math/shared.py"
          --install-build "${CMAKE_BINARY_DIR}" --cmake "${CMAKE_COMMAND}" --bindir "${CMAKE_INSTALL_BINDIR}")
      set_tests_properties(driver.typed_math_shared_installed_relocated PROPERTIES RUN_SERIAL TRUE TIMEOUT 360
        ENVIRONMENT "PYTHONDONTWRITEBYTECODE=1;MDSLC_TEST_CXX=${MDSLC_CLANGXX_EXECUTABLE}")
    endif()
    add_test(NAME driver.typed_math_scalar
      COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/../typed_math/scalar.py"
        --driver "$<TARGET_FILE:mdslc-region>")
    set_tests_properties(driver.typed_math_scalar PROPERTIES TIMEOUT 600
      ENVIRONMENT "PYTHONDONTWRITEBYTECODE=1")
    add_test(NAME driver.typed_math_scalar_installed_relocated
      COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/../typed_math/scalar.py"
        --install-build "${CMAKE_BINARY_DIR}" --cmake "${CMAKE_COMMAND}" --bindir "${CMAKE_INSTALL_BINDIR}")
    set_tests_properties(driver.typed_math_scalar_installed_relocated PROPERTIES RUN_SERIAL TRUE TIMEOUT 240
      ENVIRONMENT "PYTHONDONTWRITEBYTECODE=1")
    add_test(NAME driver.typed_math_gemv
      COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/../typed_math/gemv.py"
        --driver "$<TARGET_FILE:mdslc-region>")
    set_tests_properties(driver.typed_math_gemv PROPERTIES TIMEOUT 600
      ENVIRONMENT "PYTHONDONTWRITEBYTECODE=1")
    add_test(NAME driver.typed_math_gemv_installed_relocated
      COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/../typed_math/gemv.py"
        --cmake "${CMAKE_COMMAND}" --install-build "${CMAKE_BINARY_DIR}" --bindir "${CMAKE_INSTALL_BINDIR}")
    set_tests_properties(driver.typed_math_gemv_installed_relocated PROPERTIES RUN_SERIAL TRUE TIMEOUT 240
      ENVIRONMENT "PYTHONDONTWRITEBYTECODE=1")

    # CI-only on selected scalar builds. One CTest owns both
    # lanes. Each client stages its own SDK; cmake --install still writes
    # the producer's install_manifest.txt. Never overlap two installers.
    if(MDSLC_CI_PAIR_TYPED_CLIENTS)
      if(MDSLC_ENABLE_EXPERIMENTAL_NVVM OR MDSLC_ENABLE_EXPERIMENTAL_ROCDL)
        message(FATAL_ERROR "Paired SDK tests require the CPU-only runtime")
      endif()
      set(paired_clients gemv scalar vector rank3 matrix dense snapshot view2 axis closure general
                         reuse map_sum mapped_input map_pair map_chain project_chain root_maps scalar_chain)
      set(paired_sdk_clients ${paired_clients} retirement carry_reductions borrow_inputs)
      if(MDSLC_CI_PAIR_TYPED_CLIENTS STREQUAL "RELEASE")
        if(NOT CMAKE_BUILD_TYPE STREQUAL "Release" OR MDSLC_CLOSED_REGION_CXX_FLAGS MATCHES "fsanitize=")
          message(FATAL_ERROR "Release pairing requires an unsanitized Release build")
        endif()
        set(paired_clients ${paired_sdk_clients})
      elseif(NOT MDSLC_CI_PAIR_TYPED_CLIENTS STREQUAL "ON" OR
             NOT MDSLC_CLOSED_REGION_CXX_FLAGS MATCHES "fsanitize=.*address")
        message(FATAL_ERROR "ON pairing requires the ASan runtime")
      endif()
      # Only the shorter installed lane expands under ASan.
      foreach(client IN LISTS paired_clients)
        set(direct "driver.typed_math_${client}")
        set_property(TEST "${direct}" APPEND PROPERTY LABELS mdslc_ci_pair)
        set_tests_properties("${direct}" PROPERTIES RUN_SERIAL FALSE RESOURCE_LOCK mdslc_direct_client)
      endforeach()
      foreach(client IN LISTS paired_sdk_clients)
        set(installed "driver.typed_math_${client}_installed_relocated")
        set_property(TEST "${installed}" APPEND PROPERTY LABELS mdslc_ci_pair)
        set_tests_properties("${installed}" PROPERTIES RUN_SERIAL FALSE RESOURCE_LOCK mdslc_sdk_install)
      endforeach()
      unset(paired_sdk_clients)
      unset(direct)
      unset(installed)
      unset(paired_clients)
    endif()

    add_test(NAME driver.mlir_native_installed_relocated
      COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/../mlir_native/installed.py"
        --cmake "${CMAKE_COMMAND}" --build "${CMAKE_BINARY_DIR}"
        --avx2-probe "$<TARGET_FILE:matcore_strict_avx2_normal_execution_test>"
        --compiler-source "${CMAKE_CURRENT_SOURCE_DIR}/../.."
        --bindir "${CMAKE_INSTALL_BINDIR}" --libdir "${CMAKE_INSTALL_LIBDIR}"
        --includedir "${CMAKE_INSTALL_INCLUDEDIR}")
    # cmake --install also writes the producer's install manifest.
    set_tests_properties(driver.mlir_native_installed_relocated PROPERTIES RUN_SERIAL TRUE TIMEOUT 360)
    add_test(NAME benchmark.mlir_native.analysis
      COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/../../benchmarks/mlir_native/tests.py")
    set_tests_properties(benchmark.mlir_native.analysis PROPERTIES TIMEOUT 30
      ENVIRONMENT "PYTHONDONTWRITEBYTECODE=1")
  endif()
  if(MDSLC_CLOSED_CPU_X86)
    foreach(pair_mode IN ITEMS generated-strict program)
      set(program OFF)
      if(pair_mode STREQUAL "program")
        set(program ON)
      endif()
      add_test(NAME driver.strict_fused_pair.${pair_mode}
        COMMAND "${CMAKE_COMMAND}" "-DDRIVER=$<TARGET_FILE:mdslc-region>"
          "-DNM=${CMAKE_NM}" "-DPROGRAM=${program}"
          -P "${CMAKE_CURRENT_SOURCE_DIR}/strict_fused_pair.cmake")
      set_tests_properties(driver.strict_fused_pair.${pair_mode} PROPERTIES TIMEOUT 300)
    endforeach()
  endif()
  set(forwarding_policies native-strict generated-strict automatic)
  if(MDSLC_CLOSED_CPU_X86)
    list(APPEND forwarding_policies generated-strict-avx generated-strict-avx2
      generated-strict-avx512f generated-reassociate existing-native)
  endif()
  if(MDSLC_CLOSED_CANDIDATES_HAS_OPENBLAS)
    list(APPEND forwarding_policies openblas)
  endif()
  if(MDSLC_ENABLE_EXPERIMENTAL_NVVM)
    list(APPEND forwarding_policies generated-nvvm)
  endif()
  if(MDSLC_ENABLE_EXPERIMENTAL_ROCDL)
    list(APPEND forwarding_policies generated-rocdl)
  endif()
  foreach(policy IN LISTS forwarding_policies)
    set(require_execution OFF)
    if(policy MATCHES "^(native-strict|generated-strict|automatic)$")
      set(require_execution ON)
    endif()
    add_test(NAME driver.publication_read_forwarding.${policy}
      COMMAND "${CMAKE_COMMAND}" "-DDRIVER=$<TARGET_FILE:mdslc-region>"
        "-DPOLICY=${policy}" "-DREQUIRE_EXECUTION=${require_execution}" "-DNM=${CMAKE_NM}"
        -P "${CMAKE_CURRENT_SOURCE_DIR}/publication_read_forwarding.cmake")
    set_tests_properties(driver.publication_read_forwarding.${policy} PROPERTIES TIMEOUT 180)
  endforeach()
  add_test(NAME driver.publication_read_forwarding.program
    COMMAND "${CMAKE_COMMAND}" "-DDRIVER=$<TARGET_FILE:mdslc-region>" "-DNM=${CMAKE_NM}"
      -P "${CMAKE_CURRENT_SOURCE_DIR}/publication_read_forwarding_program.cmake")
  set_tests_properties(driver.publication_read_forwarding.program PROPERTIES TIMEOUT 240)
  foreach(library_case repeated_include escaped_address escaped_wrapper)
    add_test(NAME driver.source_library_${library_case}
      COMMAND "${CMAKE_COMMAND}"
        "-DDRIVER=$<TARGET_FILE:mdslc-region>"
        "-DCASE=${library_case}"
        -P "${CMAKE_CURRENT_SOURCE_DIR}/../experimental_region/library_adversary/run.cmake")
    set_tests_properties(driver.source_library_${library_case} PROPERTIES TIMEOUT 200)
  endforeach()
  foreach(library_case template_specialization template_macro_type template_macro_body
          template_hidden_effect template_escaped_specialization template_split_body)
    add_test(NAME driver.source_library_${library_case}
      COMMAND "${CMAKE_COMMAND}"
        "-DDRIVER=$<TARGET_FILE:mdslc-region>"
        "-DCASE=${library_case}"
        -P "${CMAKE_CURRENT_SOURCE_DIR}/../experimental_region/library_adversary/template_run.cmake")
    set_tests_properties(driver.source_library_${library_case} PROPERTIES TIMEOUT 200)
  endforeach()
  set(reassociate_policies generated-reassociate generated-strict native-strict automatic)
  if(MDSLC_CLOSED_CPU_X86)
    list(APPEND reassociate_policies existing-native)
  endif()
  if(MDSLC_CLOSED_CANDIDATES_HAS_OPENBLAS)
    list(APPEND reassociate_policies openblas)
  endif()
  foreach(policy IN LISTS reassociate_policies)
    add_test(NAME driver.generated_reassociate.${policy}
      COMMAND "${CMAKE_COMMAND}" "-DDRIVER=$<TARGET_FILE:mdslc-region>"
        "-DPOLICY=${policy}" -P "${CMAKE_CURRENT_SOURCE_DIR}/generated_reassociate.cmake")
    set_tests_properties(driver.generated_reassociate.${policy} PROPERTIES TIMEOUT 180)
  endforeach()
  get_target_property(driver_provider mdslc-region MDSLC_REGION_PROVIDER_PATH)
  add_test(NAME driver.experimental_region_contract
    COMMAND "${CMAKE_COMMAND}"
      "-DDRIVER=$<TARGET_FILE:mdslc-region>"
      "-DSOURCE=${CMAKE_CURRENT_SOURCE_DIR}/../../examples/experimental/two_gemm.mdsl"
      "-DOUTPUT_ROOT=${CMAKE_CURRENT_BINARY_DIR}"
      "-DSANITIZED=${experimental_compiler_test_flags}"
      "-DPROVIDER=${driver_provider}"
      -P "${CMAKE_CURRENT_SOURCE_DIR}/driver_contract.cmake")
  set_tests_properties(driver.experimental_region_contract PROPERTIES TIMEOUT 240)
  add_test(NAME driver.implementation_ownership
    COMMAND "${CMAKE_COMMAND}"
      "-DDRIVER=$<TARGET_FILE:mdslc-region>"
      "-DSOURCE=${CMAKE_CURRENT_SOURCE_DIR}/implementation_ownership.mdsl"
      "-DOUTPUT_ROOT=${CMAKE_CURRENT_BINARY_DIR}"
      -P "${CMAKE_CURRENT_SOURCE_DIR}/implementation_ownership.cmake")
  set_tests_properties(driver.implementation_ownership PROPERTIES TIMEOUT 240)
  find_package(Python3 COMPONENTS Interpreter REQUIRED)
  add_test(NAME driver.closed_clang_diagnostics
    COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/clang_diagnostics.py"
      "$<TARGET_FILE:mdslc-region>")
  set_tests_properties(driver.closed_clang_diagnostics PROPERTIES TIMEOUT 120
    ENVIRONMENT "TMPDIR=${CMAKE_CURRENT_BINARY_DIR}")
  set(storage_conformance_flags)
  if(experimental_compiler_test_flags)
    list(APPEND storage_conformance_flags --sanitized)
  endif()
  if(MDSLC_CLOSED_CANDIDATES_HAS_OPENBLAS)
    list(APPEND storage_conformance_flags --has-openblas)
  endif()
  add_test(NAME driver.storage_conformance
    COMMAND "${Python3_EXECUTABLE}"
      "${CMAKE_CURRENT_SOURCE_DIR}/../driver_storage_conformance/run.py"
      "$<TARGET_FILE:mdslc-region>"
      --clangxx "${MDSLC_CLANGXX_EXECUTABLE}"
      --library-directory "$<TARGET_FILE_DIR:matcore_runtime>"
      ${storage_conformance_flags})
  add_test(NAME driver.storage_conformance_runner
    COMMAND "${Python3_EXECUTABLE}"
      "${CMAKE_CURRENT_SOURCE_DIR}/../driver_storage_conformance/runner_test.py")
  set_tests_properties(driver.storage_conformance driver.storage_conformance_runner
    PROPERTIES TIMEOUT 240 ENVIRONMENT "TMPDIR=${CMAKE_CURRENT_BINARY_DIR}")

  # Independent public-source requests consume this build's actual driver.
  # Mathematics alone does not prove private instance selection: the runner
  # separately inspects exact NEEDED ownership, local leaves and bound bytes.
  set(source_pattern_flags)
  if(experimental_compiler_test_flags)
    list(APPEND source_pattern_flags --sanitized)
  endif()
  foreach(source_pattern_case IN ITEMS connected refusals)
    add_test(NAME driver.source_pattern.${source_pattern_case}
      COMMAND "${Python3_EXECUTABLE}"
        "${CMAKE_CURRENT_SOURCE_DIR}/../source_pattern/run.py"
        --driver "$<TARGET_FILE:mdslc-region>" --case "${source_pattern_case}"
        --cxx "${MDSLC_CLANGXX_EXECUTABLE}"
        --runtime "$<TARGET_FILE:matcore_runtime>" ${source_pattern_flags})
    set_tests_properties(driver.source_pattern.${source_pattern_case}
      PROPERTIES TIMEOUT 600 ENVIRONMENT "TMPDIR=${CMAKE_CURRENT_BINARY_DIR}")
  endforeach()
  add_test(NAME driver.source_pattern.runner
    COMMAND "${Python3_EXECUTABLE}"
      "${CMAKE_CURRENT_SOURCE_DIR}/../source_pattern/runner_test.py")
  set_tests_properties(driver.source_pattern.runner PROPERTIES TIMEOUT 60
    ENVIRONMENT "PYTHONDONTWRITEBYTECODE=1")
  if(TARGET matcore_region_driver_support)
    add_executable(matcore_source_pattern_mutation_test ../source_pattern/mutation_test.cpp)
    target_link_libraries(matcore_source_pattern_mutation_test PRIVATE matcore_region_driver_support)
    target_include_directories(matcore_source_pattern_mutation_test SYSTEM PRIVATE
      ${LLVM_INCLUDE_DIRS} ${CLANG_INCLUDE_DIRS} ${MLIR_INCLUDE_DIRS})
    mdslc_target_enable_warnings(matcore_source_pattern_mutation_test WERROR)
    mdslc_target_match_llvm_rtti(matcore_source_pattern_mutation_test)
    add_dependencies(matcore_source_pattern_mutation_test mdslc-region)
    add_test(NAME driver.source_pattern.phase_mutations COMMAND matcore_source_pattern_mutation_test)
    set_tests_properties(driver.source_pattern.phase_mutations PROPERTIES TIMEOUT 900)
  endif()

  # Separately requested full-N/tail realization. Do not broaden the retained
  # v1 classifiers or renumber their sanitizer qualification scope.
  foreach(source_peel_case IN ITEMS connected refusals)
    add_test(NAME driver.source_pattern_peel.${source_peel_case}
      COMMAND "${Python3_EXECUTABLE}"
        "${CMAKE_CURRENT_SOURCE_DIR}/../source_pattern_peel/run.py"
        --driver "$<TARGET_FILE:mdslc-region>" --case "${source_peel_case}"
        --cxx "${MDSLC_CLANGXX_EXECUTABLE}"
        --runtime "$<TARGET_FILE:matcore_runtime>" ${source_pattern_flags})
    set_tests_properties(driver.source_pattern_peel.${source_peel_case}
      PROPERTIES TIMEOUT 900 ENVIRONMENT "TMPDIR=${CMAKE_CURRENT_BINARY_DIR};PYTHONDONTWRITEBYTECODE=1")
  endforeach()
  add_test(NAME driver.source_pattern_peel.runner
    COMMAND "${Python3_EXECUTABLE}"
      "${CMAKE_CURRENT_SOURCE_DIR}/../source_pattern_peel/runner_test.py")
  set_tests_properties(driver.source_pattern_peel.runner PROPERTIES TIMEOUT 60
    ENVIRONMENT "PYTHONDONTWRITEBYTECODE=1")
  if(TARGET matcore_source_pattern_mutation_test)
    add_test(NAME driver.source_pattern_peel.phase_mutations
      COMMAND matcore_source_pattern_mutation_test --peel-n)
    set_tests_properties(driver.source_pattern_peel.phase_mutations PROPERTIES TIMEOUT 900)
  endif()
endif()
