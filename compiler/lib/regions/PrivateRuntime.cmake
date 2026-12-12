# The experimental source driver uses this intrinsically bound implementation.
# The private archive remains a separate internal test/package contract; it does
# not establish the driver's protection against host implementation replacement.
mdslc_add_closed_candidate_runtime(matcore_closed_candidates_isolated_v1 SHARED)
set(region_private_exports "${CMAKE_CURRENT_LIST_DIR}/private_runtime_v2.exports")
set_property(TARGET matcore_closed_candidates_isolated_v1 APPEND PROPERTY
  LINK_DEPENDS "${region_private_exports}")
target_link_options(matcore_closed_candidates_isolated_v1 PRIVATE
  "LINKER:--version-script=${region_private_exports}"
  "LINKER:-Bsymbolic")
# Clang sanitizer runtimes are supplied by the final executable, not by each
# instrumented shared object. --no-undefined is valid only without that contract.
if(NOT MDSLC_CLOSED_REGION_CXX_FLAGS MATCHES "fsanitize=")
  target_link_options(matcore_closed_candidates_isolated_v1 PRIVATE "LINKER:--no-undefined")
endif()

if(BUILD_TESTING)
  add_subdirectory("${region_compiler_dir}/tests/private_runtime" "private_runtime_tests")
endif()
if(MDSLC_ENABLE_EXPERIMENTAL_REGIONS)
  # Private, pinned source-time relink material, not an exported consumer
  # target or source-selectable archive. The baseline generated strict leaf is
  # deliberately absent; a single closed issuer result completes this DSO.
  mdslc_add_closed_candidate_runtime(matcore_closed_candidates_source_pattern_v1
    SOURCE_PATTERN_KIT)
  install(TARGETS matcore_closed_candidates_source_pattern_v1
    ARCHIVE DESTINATION "${MDSLC_EXPERIMENTAL_REGION_PRIVATE_LIBDIR}")
  if(MDSLC_CLOSED_CPU_X86)
    # The pair is issued from the actual region's tensor SSA. Keep the stock
    # single leaves, but do not let a stock pair satisfy that source binding.
    mdslc_add_closed_candidate_runtime(matcore_closed_candidates_source_pair_v1 SOURCE_PAIR_KIT)
    mdslc_add_closed_candidate_runtime(matcore_closed_candidates_source_avx2_v1 SOURCE_AVX2_KIT)
    mdslc_add_closed_candidate_runtime(matcore_closed_candidates_source_math_v1 SOURCE_MATH_KIT)
    mdslc_add_closed_candidate_runtime(matcore_closed_candidates_source_scalar_v1 SOURCE_SCALAR_KIT)
    mdslc_add_closed_candidate_runtime(matcore_closed_candidates_source_vector_v1 SOURCE_VECTOR_KIT)
    mdslc_add_closed_candidate_runtime(matcore_closed_candidates_source_rank3_v1 SOURCE_RANK3_KIT)
    mdslc_add_closed_candidate_runtime(matcore_closed_candidates_source_matrix_v1 SOURCE_MATRIX_KIT)
    mdslc_add_closed_candidate_runtime(matcore_closed_candidates_source_dense_v1 SOURCE_DENSE_KIT)
    mdslc_add_closed_candidate_runtime(matcore_closed_candidates_source_general_v1 SOURCE_GENERAL_KIT)
    install(TARGETS matcore_closed_candidates_source_pair_v1 matcore_closed_candidates_source_avx2_v1
      matcore_closed_candidates_source_math_v1 matcore_closed_candidates_source_scalar_v1
      matcore_closed_candidates_source_vector_v1 matcore_closed_candidates_source_rank3_v1
      matcore_closed_candidates_source_matrix_v1
      matcore_closed_candidates_source_dense_v1
      matcore_closed_candidates_source_general_v1
      ARCHIVE DESTINATION "${MDSLC_EXPERIMENTAL_REGION_PRIVATE_LIBDIR}")
  endif()
  install(FILES "${region_private_exports}"
    DESTINATION "${MDSLC_EXPERIMENTAL_REGION_PRIVATE_LIBDIR}")
  install(TARGETS matcore_closed_candidates_isolated_v1
    LIBRARY DESTINATION "${MDSLC_EXPERIMENTAL_REGION_PRIVATE_LIBDIR}")
endif()
