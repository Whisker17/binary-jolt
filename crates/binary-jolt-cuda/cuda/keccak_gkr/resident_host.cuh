// Test-only driver. The transcript and per-round arithmetic are the same
// code that runs inside the resident CUDA graph.
#pragma once

#include "resident.cuh"

namespace bjk {

// Cross-check the device's aggregate dead-row weight against an explicit
// sum of the logical suffix. All other rows use ordinary equality weights.
inline void check_padding(Resident r, Groups g, uint32_t start) {
  if (!r.samples || g.first + g.second == g.blocks) return;
  const uint32_t stride = start == 4 ? 2 : 1;
  const auto* eq = r.eq + suffix_offset(r.y_vars, start);
  for (uint32_t segment = 0; segment < r.extent.segments; ++segment) {
    const uint32_t dead = (segment + 1) * g.stored - 1;
    for (uint32_t half = 0; half < stride; ++half) {
      const uint32_t i = stride * logical(g, dead) + half;
      local::check_sum(r, suffix_weight(r, start, i), group_weight(g, dead, eq, stride, half));
    }
  }
}

inline void host_layer(const Binding& b, Resident r, uint32_t layer) {
  const uint32_t pos = b.extent.depth - layer;
  const WalkLaunch walk{b.extent, layer == 0 ? 0 : pos + 1, pos};
  bjk_host_walk(&walk);
  if (layer < 2 && r.fault == 10 + layer) {
    *r.status = r.fault;
    return;
  }

  const EqLaunch eq{b.point, b.eq, b.y_vars, 4, b.y_vars, 0, b.extent.groups};
  bjk_host_eq(&eq);
  check_padding(r, b.extent.groups, 4);
  check_padding(r, b.extent.groups, 5);
  if (*r.status) return;
  const auto suffix = [&](uint32_t start) {
    return b.eq + sizeof(F128) * suffix_offset(b.y_vars, start);
  };
  const ProductsLaunch products{
      b.extent, b.embed, b.weights, b.point, suffix(5), b.out, b.ones, 0};
  for (uint32_t j = 0; j < PRODUCT_BITS; ++j) r.out[j] = zero();
  bjk_host_products(&products);
  product(r, layer);
  if (*r.status) return;
  const SkipLaunch skip{b.extent, b.embed, b.weights, b.powers, b.eq, b.out, b.ones, 0};
  for (uint32_t j = 0; j < POINTS; ++j) r.out[j] = zero();
  bjk_host_skip(&skip);
  skip_rounds(r, layer);
  if (*r.status) return;
  const BuildLaunch build{
      b.extent, b.nibbles, b.weights, b.constants, suffix(5), b.rows[0], b.sums};
  for (uint32_t j = 0; j < ROUND_SUMS; ++j) r.sums[j] = zero();
  bjk_host_build(&build);
  Groups source = b.extent.groups;
  uint32_t rows = 2 * source.blocks * b.extent.segments;
  table_begin(r, layer);
  for (uint32_t round = 4; round < b.y_vars; ++round) {
    table_round(r, layer, round);
    if (*r.status) return;
    const bool next = round + 1 < b.y_vars;
    const Groups target = folded_groups(source);
    if (next) check_padding(r, target, round + 2);
    if (*r.status) return;
    const F128 rho = r.state->rho;
    const FoldLaunch fold{
        b.rows[round % 2], b.rows[1 - round % 2], b.weights, b.constants,
        next ? suffix(round + 2) : 0, b.sums, rho.lo, rho.hi, source, target, rows, next};
    for (uint32_t j = 0; j < ROUND_SUMS; ++j) r.sums[j] = zero();
    bjk_host_fold(&fold);
    source = target;
    rows /= 2;
  }
  position(r, layer, r.status);
  if (*r.status) return;
  terminals(r, layer);
  if (!*r.status) beta(r, layer);
}

}  // namespace bjk

extern "C" void bjk_host_resident(const Binding* b) {
  const Resident r = bind_job(*b);
  begin_proof(r);
  if (*r.status) return;
  const EqLaunch middle_eq{
      b->instance, b->opening_eq, b->y_vars + 3, 6, 6, WORDS, b->extent.groups};
  bjk_host_eq(&middle_eq);
  const MiddleLaunch middle{b->extent, b->instance, b->opening_eq, b->opening};
  for (uint32_t j = 0; j < LANES * b->extent.segments; ++j) r.opening[j] = zero();
  bjk_host_middle(&middle);
  head(r);
  if (*r.status) return;
  for (uint32_t layer = 0; layer < b->extent.depth; ++layer) {
    host_layer(*b, r, layer);
    if (*r.status) return;
  }
  const WalkLaunch walk{b->extent, 1, 0};
  bjk_host_walk(&walk);
  middle_tail(r);
  if (*r.status) return;
  const EqLaunch input_eq{b->point, b->opening_eq, b->y_vars - 1, 5, 5, 1, b->extent.groups};
  bjk_host_eq(&input_eq);
  const InputsLaunch inputs{b->extent, b->point, b->opening_eq, b->opening};
  bjk_host_inputs(&inputs);
  local::input_weights(r, 0, 1);
  local::pack_inputs(r, 0, 1);
  const F128 scale = bind_low(r);
  if (*r.status) return;
  project_slots(r, 0, 1);
  input_tail(r, scale);
  finish_proof(r);
}
