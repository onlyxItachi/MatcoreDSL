cmake_minimum_required(VERSION 3.22)
project(RegionConsumer LANGUAGES CXX)

# This is a consumer example, not an installed CMake API. Use a matching
# Linux x86-64 Release SDK and keep it fixed throughout the build.
find_package(MatcoreDSL CONFIG REQUIRED)
if(NOT MatcoreDSL_EXPERIMENTAL_REGIONS_AVAILABLE)
  message(FATAL_ERROR "This SDK does not include experimental regions")
endif()
if(NOT CMAKE_SYSTEM_NAME STREQUAL "Linux" OR NOT CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|amd64|AMD64)$"
   OR NOT CMAKE_CXX_COMPILER_ID STREQUAL "Clang"
   OR NOT CMAKE_CXX_COMPILER_VERSION VERSION_EQUAL "21.1.8" OR CMAKE_CROSSCOMPILING)
  message(FATAL_ERROR "This example needs native Linux x86-64 Clang 21.1.8")
endif()
if(CMAKE_SOURCE_DIR STREQUAL CMAKE_BINARY_DIR)
  message(FATAL_ERROR "Use a separate build directory")
endif()

# The issuer never overwrites a library or its private evidence. Regenerate
# both libraries in a fresh generation on producer/interface edits. Host-only
# edits leave both issued artifacts untouched.
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS
  "${CMAKE_CURRENT_SOURCE_DIR}/api.h" "${CMAKE_CURRENT_SOURCE_DIR}/orient.mdsl"
  "${CMAKE_CURRENT_SOURCE_DIR}/choose.mdsl")
execute_process(COMMAND mktemp -d "${CMAKE_CURRENT_BINARY_DIR}/regions.XXXXXXXX"
  COMMAND_ERROR_IS_FATAL ANY OUTPUT_STRIP_TRAILING_WHITESPACE OUTPUT_VARIABLE gen)

# The linker depfile can split indirect SDK paths containing spaces.
# Keep CMake's explicit file and target edges to the two generated DSOs.
set(CMAKE_LINK_DEPENDS_USE_LINKER FALSE)
add_executable(detector main.cpp step.cpp)
target_compile_features(detector PRIVATE cxx_std_20)
target_compile_options(detector PRIVATE --no-default-config -fno-fast-math -ffp-contract=off)
target_link_options(detector PRIVATE --no-default-config)
target_include_directories(detector PRIVATE
  "$<TARGET_PROPERTY:MatcoreDSL::Runtime,INTERFACE_INCLUDE_DIRECTORIES>")

foreach(entry IN ITEMS orient choose)
  set(source "${CMAKE_CURRENT_SOURCE_DIR}/${entry}.mdsl")
  set(lib "${gen}/lib${entry}.so")
  add_custom_command(OUTPUT "${lib}"
    COMMAND "$<TARGET_FILE_DIR:MatcoreDSL::Compiler>/mdslc-region"
      "${source}" --region "${entry}" --pipeline mlir-native
      --candidate generated-strict --shared-region -o "${lib}"
    DEPENDS "${source}" "${CMAKE_CURRENT_SOURCE_DIR}/api.h"
    VERBATIM)
  add_custom_target(issue_${entry} DEPENDS "${lib}")
  add_library(${entry} SHARED IMPORTED)
  set_property(TARGET ${entry} PROPERTY IMPORTED_LOCATION "${lib}")
  add_dependencies(${entry} issue_${entry})
  target_link_libraries(detector PRIVATE ${entry})
endforeach()

enable_testing()
add_test(NAME detector COMMAND detector)
