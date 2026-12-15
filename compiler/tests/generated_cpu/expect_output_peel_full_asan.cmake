cmake_minimum_required(VERSION 3.20)
# Keep local symbolization. A network lookup can outlast the diagnostic
# timeout. Launch directly: a wrapper can turn a signal into an exit code.
set(ENV{DEBUGINFOD_URLS} "")
execute_process(COMMAND "${EXECUTABLE}" --oob-full RESULT_VARIABLE status
  OUTPUT_VARIABLE output ERROR_VARIABLE error TIMEOUT 60)
# CMake reports timeouts and signals as strings, even after partial stderr.
if(NOT status MATCHES "^[1-9][0-9]*$" OR NOT error MATCHES "AddressSanitizer: heap-buffer-overflow" OR
   NOT error MATCHES "__matcore_strict_gemm_f32_v1")
  message(FATAL_ERROR "Expected issued full-tile leaf ASan failure, not an arbitrary failure: ${status}\n${output}\n${error}")
endif()
