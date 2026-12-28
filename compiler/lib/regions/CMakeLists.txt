# Shared production definitions. Tests consume these targets; BUILD_TESTING is
# not an execution capability switch. Installation is separately opt-in.
get_filename_component(region_compiler_dir "${CMAKE_CURRENT_SOURCE_DIR}/../.." ABSOLUTE)

add_library(matcore_closed_region_semantics STATIC ../mlir/MatcoreClosedRegion.cpp)
target_compile_features(matcore_closed_region_semantics PUBLIC cxx_std_20)
target_include_directories(matcore_closed_region_semantics PUBLIC ../mlir)
target_link_libraries(matcore_closed_region_semantics PUBLIC
  matcore_closed_region_program matcore_mlir_semantics PRIVATE MLIRParser MLIRArithDialect MLIRFuncDialect)
mdslc_target_enable_warnings(matcore_closed_region_semantics)
mdslc_target_match_llvm_rtti(matcore_closed_region_semantics)

add_library(matcore_closed_region_admission STATIC
  ../frontend/ClosedRegionAdmission.cpp
  ../frontend/ClosedRegionHostAdmission.cpp
  ../frontend/ClosedRegionHostInputs.cpp)
set(region_include "${region_compiler_dir}/include/matcore")
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS
  "${region_include}/region.h" "${region_include}/detail/region_storage.h")
file(READ "${region_include}/region.h" MDSLC_EXPERIMENTAL_REGION_SOURCE)
file(READ "${region_include}/detail/region_storage.h" MDSLC_EXPERIMENTAL_REGION_STORAGE_SOURCE)
configure_file(../frontend/ExperimentalRegionHeaders.inc.in
  "${CMAKE_CURRENT_BINARY_DIR}/ExperimentalRegionHeaders.inc" @ONLY)
target_compile_features(matcore_closed_region_admission PUBLIC cxx_std_20)
target_include_directories(matcore_closed_region_admission PUBLIC ../frontend
  PRIVATE "${CMAKE_CURRENT_BINARY_DIR}")
target_include_directories(matcore_closed_region_admission SYSTEM PRIVATE
  ${LLVM_INCLUDE_DIRS} ${CLANG_INCLUDE_DIRS})
execute_process(COMMAND "${MDSLC_CLANGXX_EXECUTABLE}" -print-resource-dir
  OUTPUT_VARIABLE MDSLC_CLOSED_REGION_HOST_RESOURCE_DIR
  OUTPUT_STRIP_TRAILING_WHITESPACE COMMAND_ERROR_IS_FATAL ANY)
set(MDSLC_CLOSED_REGION_HOST_RESOURCE_DIR
  "${MDSLC_CLOSED_REGION_HOST_RESOURCE_DIR}" PARENT_SCOPE)
set(region_clang_runtime "")
if(TARGET clang-cpp)
  set(region_clang_runtime "$<TARGET_FILE:clang-cpp>")
endif()
target_compile_definitions(matcore_closed_region_admission PRIVATE
  ${LLVM_DEFINITIONS}
  "MDSLC_HOST_CLANG_EXECUTABLE=\"${MDSLC_CLANGXX_EXECUTABLE}\""
  "MDSLC_HOST_CLANG_RESOURCE_DIRECTORY=\"${MDSLC_CLOSED_REGION_HOST_RESOURCE_DIR}\""
  "MDSLC_HOST_TOOLCHAIN_VERSION=\"${MDSLC_REQUIRED_TOOLCHAIN_VERSION}\""
  "MDSLC_HOST_CLANG_CPP_RUNTIME=\"${region_clang_runtime}\"")
target_link_libraries(matcore_closed_region_admission PUBLIC
  matcore_closed_region_semantics PRIVATE ${MDSLC_CLANG_TOOLING_LIBRARIES}
  matcore_frontend_runtime_identity MatcoreDSL::PlatformSupportV1)
mdslc_target_enable_warnings(matcore_closed_region_admission)
mdslc_target_match_llvm_rtti(matcore_closed_region_admission)

add_library(matcore_closed_host_emitter STATIC ../codegen/ClosedHostEmitter.cpp
  ../codegen/ClosedHostDerivedPlan.cpp)
target_compile_features(matcore_closed_host_emitter PUBLIC cxx_std_20)
target_include_directories(matcore_closed_host_emitter PUBLIC ../codegen)
target_link_libraries(matcore_closed_host_emitter PUBLIC matcore_closed_region_admission)
mdslc_target_enable_warnings(matcore_closed_host_emitter)
mdslc_target_match_llvm_rtti(matcore_closed_host_emitter)

# Existing compatibility experiments may build the semantic inspection surface
# on other tuples. This executable issuer is certified only on this native tuple.
if(NOT CMAKE_SYSTEM_NAME STREQUAL "Linux" OR
   NOT MDSLC_REQUIRED_TOOLCHAIN_VERSION STREQUAL "21.1.8" OR
   NOT CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|amd64|AMD64|aarch64|arm64)$")
  return()
endif()
set(MDSLC_CLOSED_CPU_X86 OFF)
if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|amd64|AMD64)$")
  set(MDSLC_CLOSED_CPU_X86 ON)
endif()
set(MDSLC_CLOSED_CPU_X86 "${MDSLC_CLOSED_CPU_X86}" PARENT_SCOPE)
add_library(matcore_cpu_gemm_candidate STATIC ../mlir/MatcoreCpuGemmCandidate.cpp
  ../mlir/MatcoreCpuGemvCandidate.cpp
  ../mlir/StrictReductionCarry.cpp
  ../mlir/MatcoreCpuScalarCandidate.cpp
  ../mlir/MatcoreGemmOutputPattern.cpp
  ../mlir/MatcoreCpuReassociateGemmCandidate.cpp)
target_include_directories(matcore_cpu_gemm_candidate PUBLIC ../mlir)
target_include_directories(matcore_cpu_gemm_candidate SYSTEM PRIVATE
  ${LLVM_INCLUDE_DIRS} ${MLIR_INCLUDE_DIRS})
target_link_libraries(matcore_cpu_gemm_candidate PUBLIC matcore_closed_region_semantics
  PRIVATE matcore_mlir_bufferized_handoff MLIRLinalgTransforms MLIRArithToLLVM
    MLIRAffineToStandard MLIRSCFDialect MLIRSCFToControlFlow MLIRMemRefToLLVM MLIRFuncToLLVM
    MLIRControlFlowToLLVM MLIRReconcileUnrealizedCasts MLIRBuiltinToLLVMIRTranslation
    MLIRLLVMToLLVMIRTranslation MLIRTargetLLVMIRExport MLIRLinalgTransformOps
    MLIRTransformDialect MLIRTransformDialectTransforms MLIRParser
    MLIRSCFTransformOps MLIRVectorTransformOps MLIRVectorToLLVM MLIRVectorToLLVMPass MLIRVectorToSCF
    MLIRMemRefTransforms MLIRUBToLLVM)
mdslc_target_enable_warnings(matcore_cpu_gemm_candidate)
mdslc_target_match_llvm_rtti(matcore_cpu_gemm_candidate)
add_executable(matcore-cpu-gemm-candidate
  ../../tools/matcore-cpu-gemm-candidate/main.cpp)
target_link_libraries(matcore-cpu-gemm-candidate PRIVATE matcore_cpu_gemm_candidate)
mdslc_target_match_llvm_rtti(matcore-cpu-gemm-candidate)

set(region_leaf_modes normal)
set(MDSLC_EXPERIMENTAL_CPU_GEMM_SCHEDULE "scalar" CACHE STRING
  "Internal strict generated GEMM realization; not runtime cost policy")
set_property(CACHE MDSLC_EXPERIMENTAL_CPU_GEMM_SCHEDULE PROPERTY STRINGS
  scalar row-contiguous output-tiled)
mark_as_advanced(MDSLC_EXPERIMENTAL_CPU_GEMM_SCHEDULE)
if(NOT MDSLC_EXPERIMENTAL_CPU_GEMM_SCHEDULE MATCHES "^(scalar|row-contiguous|output-tiled)$")
  message(FATAL_ERROR "Unknown MDSLC_EXPERIMENTAL_CPU_GEMM_SCHEDULE; expected scalar, row-contiguous or output-tiled")
endif()
set(MDSLC_EXPERIMENTAL_CPU_OUTPUT_TILE_M "4" CACHE STRING
  "Private output-tiled strict pattern M tile; qualification parameter, not cost policy")
set(MDSLC_EXPERIMENTAL_CPU_OUTPUT_TILE_N "16" CACHE STRING
  "Private output-tiled strict pattern N tile; qualification parameter, not cost policy")
mark_as_advanced(MDSLC_EXPERIMENTAL_CPU_OUTPUT_TILE_M MDSLC_EXPERIMENTAL_CPU_OUTPUT_TILE_N)
foreach(axis IN ITEMS M N)
  set(tile "${MDSLC_EXPERIMENTAL_CPU_OUTPUT_TILE_${axis}}")
  if(NOT tile MATCHES "^[1-9][0-9]?$" OR tile GREATER 64)
    message(FATAL_ERROR "MDSLC_EXPERIMENTAL_CPU_OUTPUT_TILE_${axis} must be an integer in [1,64]")
  endif()
endforeach()
if(BUILD_TESTING)
  list(APPEND region_leaf_modes asan)
endif()
foreach(mode IN LISTS region_leaf_modes)
  set(issuer_args)
  if(NOT MDSLC_CLOSED_CPU_X86)
    list(APPEND issuer_args --target=linux-aarch64)
  endif()
  if(MDSLC_EXPERIMENTAL_CPU_GEMM_SCHEDULE STREQUAL "row-contiguous")
    list(APPEND issuer_args --schedule=row-contiguous)
  elseif(MDSLC_EXPERIMENTAL_CPU_GEMM_SCHEDULE STREQUAL "output-tiled")
    list(APPEND issuer_args "--output-tiles=${MDSLC_EXPERIMENTAL_CPU_OUTPUT_TILE_M},${MDSLC_EXPERIMENTAL_CPU_OUTPUT_TILE_N}")
  endif()
  set(kernel_flags -O2)
  if(NOT MDSLC_CLOSED_CPU_X86)
    list(APPEND kernel_flags --target=aarch64-unknown-linux-gnu -march=armv8-a -ffp-contract=off)
  endif()
  # A sanitized compiler build also instruments its production leaf; linking a
  # sanitized wrapper alone is not instrumentation of the emitted computation.
  if(mode STREQUAL "asan" OR MDSLC_CLOSED_REGION_CXX_FLAGS MATCHES "fsanitize=.*address")
    list(APPEND issuer_args --asan)
    list(APPEND kernel_flags -fsanitize=address)
  endif()
  set(ir "${CMAKE_CURRENT_BINARY_DIR}/strict-${mode}.ll")
  set(object "${CMAKE_CURRENT_BINARY_DIR}/strict-${mode}.o")
  add_custom_command(OUTPUT "${ir}"
    BYPRODUCTS "${ir}.manifest" "${ir}.semantic.mlir" "${ir}.structured.mlir" "${ir}.bufferized.mlir"
      "${ir}.scheduled.mlir" "${ir}.transform.mlir"
    COMMAND matcore-cpu-gemm-candidate --output "${ir}" ${issuer_args}
    DEPENDS matcore-cpu-gemm-candidate VERBATIM)
  add_custom_command(OUTPUT "${object}"
    COMMAND "${MDSLC_CLANGXX_EXECUTABLE}" -c -x ir "${ir}" ${kernel_flags} -o "${object}"
    DEPENDS "${ir}" VERBATIM)
  set_source_files_properties("${object}" PROPERTIES GENERATED TRUE EXTERNAL_OBJECT TRUE)
  # Keep the rule owned here even when its only object consumers live in another
  # directory (notably the always-ASan negative-control executables).
  add_custom_target(matcore_generated_cpu_${mode}_object DEPENDS "${object}")
  string(TOUPPER "${mode}" mode_upper)
  set(MDSLC_CLOSED_GEMM_${mode_upper}_OBJECT "${object}" PARENT_SCOPE)
endforeach()
if(MDSLC_CLOSED_CPU_X86)
foreach(mode IN LISTS region_leaf_modes)
  set(issuer_args --candidate=reassociate-register)
  set(kernel_flags -O3 -march=x86-64 -mavx2 -mfma -ffp-contract=off)
  if(mode STREQUAL "asan" OR MDSLC_CLOSED_REGION_CXX_FLAGS MATCHES "fsanitize=.*address")
    list(APPEND issuer_args --asan)
    list(APPEND kernel_flags -O1 -g -fsanitize=address)
  endif()
  set(ir "${CMAKE_CURRENT_BINARY_DIR}/reassociate-${mode}.ll")
  set(object "${CMAKE_CURRENT_BINARY_DIR}/reassociate-${mode}.o")
  add_custom_command(OUTPUT "${ir}"
    BYPRODUCTS "${ir}.manifest" "${ir}.semantic.mlir" "${ir}.structured.mlir" "${ir}.bufferized.mlir"
      "${ir}.scheduled.mlir" "${ir}.transform.mlir"
    COMMAND matcore-cpu-gemm-candidate --output "${ir}" ${issuer_args}
    DEPENDS matcore-cpu-gemm-candidate VERBATIM)
  add_custom_command(OUTPUT "${object}"
    COMMAND "${MDSLC_CLANGXX_EXECUTABLE}" -c -x ir "${ir}" ${kernel_flags} -o "${object}"
    DEPENDS "${ir}" VERBATIM)
  set_source_files_properties("${object}" PROPERTIES GENERATED TRUE EXTERNAL_OBJECT TRUE)
  add_custom_target(matcore_generated_reassociate_${mode}_object DEPENDS "${object}")
  string(TOUPPER "${mode}" mode_upper)
  set(MDSLC_CLOSED_REASSOCIATE_${mode_upper}_OBJECT "${object}" PARENT_SCOPE)
endforeach()
endif()
set(MDSLC_CLOSED_GEMM_NORMAL_OBJECT "${CMAKE_CURRENT_BINARY_DIR}/strict-normal.o")
add_custom_target(matcore_closed_candidates_leaf)
add_dependencies(matcore_closed_candidates_leaf matcore_generated_cpu_normal_object)
include(StrictCpuIsa.cmake)
include(StrictCpuFusedPair.cmake)
if(MDSLC_CLOSED_CPU_X86)
  set(MDSLC_CLOSED_REASSOCIATE_NORMAL_OBJECT "${CMAKE_CURRENT_BINARY_DIR}/reassociate-normal.o")
  add_dependencies(matcore_closed_candidates_leaf matcore_generated_reassociate_normal_object)
endif()

get_target_property(backend_definitions matcore_cpu_backends_v1 INTERFACE_COMPILE_DEFINITIONS)
set(MDSLC_CLOSED_CANDIDATES_HAS_OPENBLAS OFF)
if(MDSLC_CLOSED_CPU_X86 AND "MATCORE_MDSLC_HAS_OPENBLAS=1" IN_LIST backend_definitions)
  set(MDSLC_CLOSED_CANDIDATES_HAS_OPENBLAS ON)
endif()
set(MDSLC_CLOSED_CANDIDATES_HAS_OPENBLAS "${MDSLC_CLOSED_CANDIDATES_HAS_OPENBLAS}" PARENT_SCOPE)

# Test variants use exactly this definition, with injection enabled only in the
# dedicated archive. The default invocation produces the installed candidate set.
include(GpuCandidates.cmake)
include(SpirvIssuer.cmake)
function(mdslc_add_closed_candidate_runtime target)
  cmake_parse_arguments(REGION "TESTING;NATIVE_ONLY;SHARED;SOURCE_PATTERN_KIT;SOURCE_PAIR_KIT;SOURCE_AVX2_KIT;SOURCE_MATH_KIT;SOURCE_SCALAR_KIT;SOURCE_VECTOR_KIT;SOURCE_RANK3_KIT;SOURCE_MATRIX_KIT;SOURCE_DENSE_KIT;SOURCE_GENERAL_KIT" "" "" ${ARGN})
  if(REGION_UNPARSED_ARGUMENTS)
    message(FATAL_ERROR "Unknown closed candidate runtime option: ${REGION_UNPARSED_ARGUMENTS}")
  endif()
  set(source_kit FALSE)
  foreach(kit IN ITEMS PATTERN PAIR AVX2 MATH SCALAR VECTOR RANK3 MATRIX DENSE GENERAL)
    if(REGION_SOURCE_${kit}_KIT)
      if(source_kit)
        message(FATAL_ERROR "Source relink kits cannot be combined")
      endif()
      set(source_kit TRUE)
    endif()
  endforeach()
  if(source_kit AND
     (REGION_TESTING OR REGION_NATIVE_ONLY OR REGION_SHARED))
    message(FATAL_ERROR "A source-pattern relink kit is a production-only PIC archive")
  endif()
  if(REGION_SOURCE_PAIR_KIT AND (REGION_SOURCE_PATTERN_KIT OR NOT MDSLC_CLOSED_CPU_X86))
    message(FATAL_ERROR "A source-pair relink kit requires its separate x64 pair slot")
  endif()
  if(REGION_SOURCE_AVX2_KIT AND (REGION_SOURCE_PATTERN_KIT OR REGION_SOURCE_PAIR_KIT OR NOT MDSLC_CLOSED_CPU_X86))
    message(FATAL_ERROR "A source AVX2 kit requires its single qualified x64 AVX2 slot")
  endif()
  if(REGION_SOURCE_MATH_KIT AND (REGION_SOURCE_PATTERN_KIT OR REGION_SOURCE_PAIR_KIT OR REGION_SOURCE_AVX2_KIT OR NOT MDSLC_CLOSED_CPU_X86))
    message(FATAL_ERROR "The source mathematics kit is a separate x64 GEMM and two-GEMV composition")
  endif()
  if((REGION_SOURCE_SCALAR_KIT OR REGION_SOURCE_VECTOR_KIT OR REGION_SOURCE_RANK3_KIT OR REGION_SOURCE_MATRIX_KIT OR REGION_SOURCE_DENSE_KIT OR REGION_SOURCE_GENERAL_KIT) AND NOT MDSLC_CLOSED_CPU_X86)
    message(FATAL_ERROR "The scalar expression kit is a separate x64 production composition")
  endif()
  set(compiler_dir "${CMAKE_CURRENT_FUNCTION_LIST_DIR}/../..")
  set(library_kind STATIC)
  if(REGION_SHARED)
    set(library_kind SHARED)
  endif()
  add_library(${target} ${library_kind} "${compiler_dir}/lib/runtime/closed_host_v1.cpp"
    "${compiler_dir}/lib/platform/closed_fp_environment_v1.cpp")
  target_include_directories(${target} PUBLIC
    "${compiler_dir}/lib/runtime" "${compiler_dir}/include")
  target_compile_features(${target} PUBLIC cxx_std_20)
  if(source_kit)
    set_property(TARGET ${target} PROPERTY POSITION_INDEPENDENT_CODE ON)
  endif()
  target_compile_options(${target} PRIVATE -fno-fast-math -ffp-contract=off -frounding-math)
  target_link_libraries(${target} PRIVATE m)
  mdslc_target_enable_warnings(${target})
  if(NOT REGION_NATIVE_ONLY)
    target_compile_definitions(${target} PRIVATE MDSLC_CLOSED_HOST_GENERATED_STRICT)
    set(source_vector_family FALSE)
    if(REGION_SOURCE_VECTOR_KIT OR REGION_SOURCE_RANK3_KIT OR REGION_SOURCE_MATRIX_KIT OR REGION_SOURCE_DENSE_KIT)
      set(source_vector_family TRUE)
    endif()
    if(REGION_SOURCE_MATH_KIT OR REGION_SOURCE_SCALAR_KIT OR REGION_SOURCE_GENERAL_KIT OR source_vector_family)
      # Strong references to both oriented GEMV leaves, never present in stock.
      target_compile_definitions(${target} PRIVATE MDSLC_CLOSED_HOST_SOURCE_GEMV)
    endif()
    if(REGION_SOURCE_SCALAR_KIT OR REGION_SOURCE_GENERAL_KIT OR source_vector_family)
      target_compile_definitions(${target} PRIVATE MDSLC_CLOSED_HOST_SOURCE_SCALAR)
    endif()
    if(REGION_SOURCE_GENERAL_KIT)
      target_compile_definitions(${target} PRIVATE MDSLC_CLOSED_HOST_SOURCE_GENERAL)
    endif()
    if(source_vector_family)
      target_compile_definitions(${target} PRIVATE MDSLC_CLOSED_HOST_SOURCE_VECTOR)
    endif()
    if(REGION_SOURCE_RANK3_KIT OR REGION_SOURCE_MATRIX_KIT OR REGION_SOURCE_DENSE_KIT)
      target_compile_definitions(${target} PRIVATE MDSLC_CLOSED_HOST_SOURCE_RANK3)
    endif()
    if(REGION_SOURCE_MATRIX_KIT OR REGION_SOURCE_DENSE_KIT)
      target_compile_definitions(${target} PRIVATE MDSLC_CLOSED_HOST_SOURCE_MATRIX)
    endif()
    if(REGION_SOURCE_DENSE_KIT)
      target_compile_definitions(${target} PRIVATE MDSLC_CLOSED_HOST_SOURCE_DENSE)
    endif()
    if(MDSLC_CLOSED_CPU_X86)
      target_compile_definitions(${target} PRIVATE MDSLC_CLOSED_HOST_LEGACY_CANDIDATES
        MDSLC_CLOSED_HOST_GENERATED_REASSOCIATE MDSLC_CLOSED_HOST_GENERATED_STRICT_ISA
        MDSLC_HAS_FUSED_PAIR_CPU_V1=1)
    endif()
    if(MDSLC_CLOSED_CANDIDATES_HAS_OPENBLAS)
      target_compile_definitions(${target} PRIVATE MDSLC_CLOSED_HOST_OPENBLAS)
    endif()
    set_source_files_properties("${MDSLC_CLOSED_GEMM_NORMAL_OBJECT}" PROPERTIES
      GENERATED TRUE EXTERNAL_OBJECT TRUE)
    # A source invocation replaces only this primitive. The kit retains the
    # same adapter/configuration and other already-DSO-qualified isolated leaf
    # objects; it never embeds the canonical Runtime/provider policy owner.
    if(NOT REGION_SOURCE_PATTERN_KIT AND NOT REGION_SOURCE_MATH_KIT AND NOT REGION_SOURCE_SCALAR_KIT AND NOT REGION_SOURCE_GENERAL_KIT AND NOT source_vector_family)
      target_sources(${target} PRIVATE "${MDSLC_CLOSED_GEMM_NORMAL_OBJECT}")
    endif()
    if(MDSLC_CLOSED_CPU_X86)
      set(pair_objects "${MDSLC_FUSED_PAIR_NORMAL_OBJECT}")
      if(REGION_SOURCE_PAIR_KIT)
        set(pair_objects)
      endif()
      set(avx2_objects "${MDSLC_CLOSED_STRICT_AVX2_NORMAL_OBJECT}")
      if(REGION_SOURCE_AVX2_KIT)
        set(avx2_objects)
      endif()
      target_sources(${target} PRIVATE "${MDSLC_CLOSED_REASSOCIATE_NORMAL_OBJECT}"
        ${pair_objects}
        "${MDSLC_CLOSED_STRICT_AVX_NORMAL_OBJECT}"
        ${avx2_objects}
        "${MDSLC_CLOSED_STRICT_AVX512F_NORMAL_OBJECT}"
        "${compiler_dir}/lib/platform/closed_cpu_isa_v1.cpp"
        "${compiler_dir}/lib/platform/cpu_capability_v2.cpp"
        "${compiler_dir}/lib/platform/platform.cpp")
      if(NOT REGION_SOURCE_PAIR_KIT)
        add_dependencies(${target} matcore_generated_fused_pair_normal_object)
      endif()
    endif()
    target_include_directories(${target} PRIVATE "${compiler_dir}/lib")
    add_dependencies(${target} matcore_closed_candidates_leaf)
    # The shared legacy runtime remains the sole OpenBLAS policy-state owner.
    # Never embed the private CPU backend archive into this archive.
    target_link_libraries(${target} PRIVATE MatcoreDSL::Runtime)
    mdslc_add_closed_gpu_runtime(${target})
  endif()
  if(REGION_TESTING)
    target_compile_definitions(${target} PUBLIC MDSLC_CLOSED_HOST_TESTING)
  endif()
endfunction()
mdslc_add_closed_candidate_runtime(matcore_closed_candidates_production_v1)
include(PrivateRuntime.cmake)
include(Driver.cmake)

if(MDSLC_ENABLE_EXPERIMENTAL_REGIONS)
  install(TARGETS matcore_closed_candidates_production_v1
    ARCHIVE DESTINATION "${MDSLC_EXPERIMENTAL_REGION_PRIVATE_LIBDIR}")
  install(FILES "${region_compiler_dir}/lib/runtime/closed_host_v1.h"
    DESTINATION "${MDSLC_EXPERIMENTAL_REGION_PRIVATE_INCLUDEDIR}")
endif()
