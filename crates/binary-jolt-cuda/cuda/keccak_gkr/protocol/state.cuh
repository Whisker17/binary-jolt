#pragma once

#include <stddef.h>
#include "../kernels.cuh"

namespace bjk {

// Depth 12 has one segment bit, five lane bits and six word bits. Keep
// both committed openings independent of the scratch that is recycled.
struct State {
  F128 middle_point[32 + 12], input_point[32 + 12], output_point[32 + 11];
  F128 middle_value, input_value, output_value;

  F128 initial[6], first_scalar, middle_words[64], middle_weights[64];
  F128 mu[16], kappa, alpha[2], claim, pack_value;
  F128 coefficients[4], factor[2], prefix, rho, next[29], local[11], terminal[3];
  F128 powers[48], skip_bind[27], low[16], opening_value;
};
static_assert(offsetof(State, alpha) == 286 * sizeof(F128));
static_assert(offsetof(State, pack_value) == 289 * sizeof(F128));
static_assert(offsetof(State, terminal) == 338 * sizeof(F128));
static_assert(sizeof(State) <= 8192, "resident state reservation");

}  // namespace bjk
