// src/prefill/e2m1_round.cuh - the E2M1 rounding of the FP4 convert, for a device without it.
#pragma once

#include <cuda_runtime.h>

#include <cmath>

namespace basalt::prefill {

// E2M1 to nearest, ties to the even code, saturating, the sign kept on a zero: the codes of cvt.rn.satfinite.e2m1x2.f32,
// which 8.9 lacks (kv_fp4.cuh's kv4_e2m1_code rounds the same way)
__device__ __forceinline__ unsigned e2m1_rn(float x) {
    const float a = fabsf(x);
    const unsigned c = a <= 0.25f ? 0 : a < 0.75f ? 1 : a <= 1.25f ? 2 : a < 1.75f ? 3 : a <= 2.5f ? 4 : a < 3.5f ? 5 : a <= 5.0f ? 6 : 7;
    return c | ((__float_as_uint(x) >> 31) << 3);
}

}  // namespace basalt::prefill
