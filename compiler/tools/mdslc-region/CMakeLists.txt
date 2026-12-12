add_library(matcore_experimental_program_compiler STATIC
  ../../lib/frontend/ProgramHostInterface.cpp
  ../../lib/codegen/ExperimentalProgramCompiler.cpp)
target_compile_features(matcore_experimental_program_compiler PUBLIC cxx_std_20)
target_link_libraries(matcore_experimental_program_compiler PUBLIC
  matcore_experimental_region_compiler MatcoreDSL::PlatformSupportV1 LLVM)
target_include_directories(matcore_experimental_program_compiler SYSTEM PRIVATE
  ${LLVM_INCLUDE_DIRS} ${CLANG_INCLUDE_DIRS})
mdslc_target_enable_warnings(matcore_experimental_program_compiler WERROR)
mdslc_target_match_llvm_rtti(matcore_experimental_program_compiler)

add_library(matcore_region_driver_support STATIC DriverSupport.cpp SourcePattern.cpp)
target_compile_features(matcore_region_driver_support PUBLIC cxx_std_20)
target_include_directories(matcore_region_driver_support PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}"
  PRIVATE "${CMAKE_CURRENT_BINARY_DIR}")
target_include_directories(matcore_region_driver_support SYSTEM PRIVATE
  ${LLVM_INCLUDE_DIRS} ${CLANG_INCLUDE_DIRS} ${MLIR_INCLUDE_DIRS})
target_link_libraries(matcore_region_driver_support PUBLIC
  matcore_experimental_program_compiler MatcoreDSL::PlatformSupportV1 LLVM
  PRIVATE matcore_cpu_gemm_candidate)
mdslc_target_enable_warnings(matcore_region_driver_support WERROR)
mdslc_target_match_llvm_rtti(matcore_region_driver_support)

add_executable(mdslc-region main.cpp program_main.cpp)
target_compile_features(mdslc-region PRIVATE cxx_std_20)
target_link_libraries(mdslc-region PRIVATE matcore_region_driver_support)
target_include_directories(mdslc-region PRIVATE "${CMAKE_CURRENT_BINARY_DIR}")
mdslc_target_enable_warnings(mdslc-region WERROR)
mdslc_target_match_llvm_rtti(mdslc-region)
set(region_sanitized 0)
if(MDSLC_CLOSED_REGION_CXX_FLAGS MATCHES "fsanitize=.*address")
  set(region_sanitized 1)
endif()
# Canonical Runtime has no installed RPATH. The driver pins both its actual
# build bytes and the exact CMake-installed byte image, not an ELF-normalized
# digest or an editable hash manifest supplied by a consumer.
get_target_property(region_runtime_install_rpath matcore_runtime INSTALL_RPATH)
if(region_runtime_install_rpath)
  message(FATAL_ERROR "Experimental region driver requires the canonical empty Runtime INSTALL_RPATH")
endif()
get_target_property(region_candidates_install_rpath matcore_closed_candidates_isolated_v1 INSTALL_RPATH)
if(region_candidates_install_rpath)
  message(FATAL_ERROR "Experimental driver requires empty private candidate INSTALL_RPATH")
endif()
# No external configuration file or source option can choose the owning runtime.
# Do not let the invocation environment select a linker behind pinned Clang.
find_program(region_linker NAMES ld PATHS /usr/bin NO_DEFAULT_PATH REQUIRED)
file(REAL_PATH "${region_linker}" region_linker)
set(region_provider_path "")
get_target_property(region_provider_inputs matcore_cpu_backends_v1 MDSLC_PROVIDER_LINK_INPUTS)
if(region_provider_inputs)
  list(LENGTH region_provider_inputs region_provider_count)
  if(NOT region_provider_count EQUAL 1 OR NOT IS_ABSOLUTE "${region_provider_inputs}"
      OR NOT region_provider_inputs MATCHES "\\.so(\\.[0-9]+)*$")
    message(FATAL_ERROR "Experimental region driver requires one concrete ELF OpenBLAS shared library")
  endif()
  set(region_provider_path "${region_provider_inputs}")
endif()
set_property(TARGET mdslc-region PROPERTY MDSLC_REGION_PROVIDER_PATH "${region_provider_path}")
file(RELATIVE_PATH region_prefix_from_bin "/${CMAKE_INSTALL_BINDIR}" "/")
set(region_pair_kit_build "")
set(region_pair_kit_filename "")
set(region_pair_kit_dependency)
set(region_avx2_kit_build "")
set(region_avx2_kit_filename "")
set(region_avx2_inputs)
set(region_math_kit_build "")
set(region_math_kit_filename "")
set(region_math_kit_dependency)
foreach(kit IN ITEMS scalar vector rank3 matrix dense general)
  set(region_${kit}_kit_build "")
  set(region_${kit}_kit_filename "")
  set(region_${kit}_kit_dependency)
  if(TARGET matcore_closed_candidates_source_${kit}_v1)
    set(region_${kit}_kit_build "$<TARGET_FILE:matcore_closed_candidates_source_${kit}_v1>")
    set(region_${kit}_kit_filename "$<TARGET_FILE_NAME:matcore_closed_candidates_source_${kit}_v1>")
    set(region_${kit}_kit_dependency matcore_closed_candidates_source_${kit}_v1)
  endif()
endforeach()
if(TARGET matcore_closed_candidates_source_math_v1)
  set(region_math_kit_build "$<TARGET_FILE:matcore_closed_candidates_source_math_v1>")
  set(region_math_kit_filename "$<TARGET_FILE_NAME:matcore_closed_candidates_source_math_v1>")
  set(region_math_kit_dependency matcore_closed_candidates_source_math_v1)
endif()
if(TARGET matcore_closed_candidates_source_pair_v1)
  set(region_pair_kit_build "$<TARGET_FILE:matcore_closed_candidates_source_pair_v1>")
  set(region_pair_kit_filename "$<TARGET_FILE_NAME:matcore_closed_candidates_source_pair_v1>")
  set(region_pair_kit_dependency matcore_closed_candidates_source_pair_v1)
endif()
if(TARGET matcore_closed_candidates_source_avx2_v1)
  set(region_avx2_kit_build "$<TARGET_FILE:matcore_closed_candidates_source_avx2_v1>")
  set(region_avx2_kit_filename "$<TARGET_FILE_NAME:matcore_closed_candidates_source_avx2_v1>")
  set(region_avx2_object "${MDSLC_CLOSED_STRICT_AVX2_NORMAL_OBJECT}")
  string(REGEX REPLACE "\\.o$" ".ll" region_avx2_ir "${region_avx2_object}")
  set(region_avx2_inputs matcore_closed_candidates_source_avx2_v1 "${region_avx2_ir}" "${region_avx2_object}")
endif()
configure_file(config.h.in region_driver_paths.h.in @ONLY)
file(GENERATE OUTPUT "${CMAKE_CURRENT_BINARY_DIR}/region_driver_paths.h"
  INPUT "${CMAKE_CURRENT_BINARY_DIR}/region_driver_paths.h.in")
add_custom_command(OUTPUT "${CMAKE_CURRENT_BINARY_DIR}/region_driver_identity.h"
  BYPRODUCTS "${CMAKE_CURRENT_BINARY_DIR}/region_driver_identity.h.runtime-install-image"
    "${CMAKE_CURRENT_BINARY_DIR}/region_driver_identity.h.candidates-install-image"
  COMMAND "${CMAKE_COMMAND}"
    "-DCANDIDATES=$<TARGET_FILE:matcore_closed_candidates_isolated_v1>"
    "-DRELINK_KIT=$<TARGET_FILE:matcore_closed_candidates_source_pattern_v1>"
    "-DPAIR_KIT=${region_pair_kit_build}"
    "-DAVX2_KIT=${region_avx2_kit_build}"
    "-DMATH_KIT=${region_math_kit_build}"
    "-DSCALAR_KIT=${region_scalar_kit_build}"
    "-DVECTOR_KIT=${region_vector_kit_build}"
    "-DRANK3_KIT=${region_rank3_kit_build}"
    "-DMATRIX_KIT=${region_matrix_kit_build}"
    "-DDENSE_KIT=${region_dense_kit_build}"
    "-DGENERAL_KIT=${region_general_kit_build}"
    "-DAVX2_IR=${region_avx2_ir}" "-DAVX2_OBJECT=${region_avx2_object}"
    "-DEXPORTS=${region_compiler_dir}/lib/regions/private_runtime_v2.exports"
    "-DRUNTIME=$<TARGET_FILE:matcore_runtime>"
    "-DPROVIDER=${region_provider_path}"
    "-DCUDA_DRIVER=${MDSLC_CUDA_DRIVER_IDENTITY}"
    "-DHIP_RUNTIME=${MDSLC_HIP_RUNTIME_IDENTITY}"
    "-DCLANG=${MDSLC_CLANGXX_EXECUTABLE}"
    "-DLINKER=${region_linker}"
    "-DOUTPUT=${CMAKE_CURRENT_BINARY_DIR}/region_driver_identity.h"
    -P "${CMAKE_CURRENT_SOURCE_DIR}/installation_identity.cmake"
  DEPENDS matcore_closed_candidates_isolated_v1
    matcore_closed_candidates_source_pattern_v1 matcore_runtime
    ${region_pair_kit_dependency}
    ${region_math_kit_dependency}
    ${region_scalar_kit_dependency}
    ${region_vector_kit_dependency}
    ${region_rank3_kit_dependency}
    ${region_matrix_kit_dependency}
    ${region_dense_kit_dependency}
    ${region_general_kit_dependency}
    ${region_avx2_inputs}
    ${region_provider_path}
    ${MDSLC_CUDA_DRIVER_IDENTITY} ${MDSLC_HIP_RUNTIME_IDENTITY}
    "${MDSLC_CLANGXX_EXECUTABLE}" "${region_linker}"
    "${region_compiler_dir}/lib/regions/private_runtime_v2.exports"
    "${CMAKE_CURRENT_SOURCE_DIR}/installation_identity.cmake" VERBATIM)
target_sources(matcore_region_driver_support PRIVATE
  "${CMAKE_CURRENT_BINARY_DIR}/region_driver_identity.h")
install(TARGETS mdslc-region RUNTIME DESTINATION "${CMAKE_INSTALL_BINDIR}")
if(BUILD_TESTING)
  add_subdirectory("../../tests/program" "${CMAKE_CURRENT_BINARY_DIR}/program-tests")
endif()
