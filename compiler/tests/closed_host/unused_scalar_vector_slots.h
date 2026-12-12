// Stand-ins for the earlier strong slots. Calling any of these in a
// matrix/rank-three adapter test is an error, not an alternative realization.
#pragma once
#include <cstdlib>
struct M1;
extern "C" float _mlir_ciface___matcore_strict_dot_f32_v1(M1*,M1*) { std::abort(); }
extern "C" float __matcore_strict_scalar_add_f32_v1(float,float) { std::abort(); }
extern "C" float __matcore_strict_scalar_mul_f32_v1(float,float) { std::abort(); }
extern "C" void _mlir_ciface___matcore_strict_vector_add_vv_f32_v1(M1*,M1*,M1*) { std::abort(); }
extern "C" void _mlir_ciface___matcore_strict_vector_mul_vv_f32_v1(M1*,M1*,M1*) { std::abort(); }
extern "C" void _mlir_ciface___matcore_strict_vector_add_vs_f32_v1(M1*,float,M1*) { std::abort(); }
extern "C" void _mlir_ciface___matcore_strict_vector_mul_vs_f32_v1(M1*,float,M1*) { std::abort(); }
extern "C" float _mlir_ciface___matcore_strict_vector_sum_f32_v1(M1*) { std::abort(); }
