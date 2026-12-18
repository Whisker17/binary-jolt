#pragma once

namespace bjc_sparse {

SPARSE_HD void comparison_histogram_add(F128* output, F128 value) {
#ifdef __CUDA_ARCH__
  atomicXor(reinterpret_cast<unsigned long long*>(&output->lo), value.lo);
  atomicXor(reinterpret_cast<unsigned long long*>(&output->hi), value.hi);
#else
  *output = f128_add(*output, value);
#endif
}

template <bool IsSigned>
SPARSE_HD F128 comparison_value_kind(const F128 (&masses)[3],
                                     const F128 (&coefficients)[4], const F128 (&values)[8]) {
  F128 output[1];
  if constexpr (IsSigned)
    bjc_recipe::comparison_signed(bjc_recipe::BinaryOps{}, masses, coefficients, values, output);
  else
    bjc_recipe::comparison_unsigned(bjc_recipe::BinaryOps{}, masses, coefficients, values, output);
  return output[0];
}

SPARSE_HD F128 comparison_value(unsigned kind, const F128 (&masses)[3],
                              const F128 (&coefficients)[4], const F128 (&values)[8]) {
  return kind == 1 ? comparison_value_kind<true>(masses, coefficients, values)
                   : comparison_value_kind<false>(masses, coefficients, values);
}

SPARSE_HD void comparison_scatter(const Args& a, const Member& m, uint64_t index, const F128* tau) {
  if (index > m.live) return;
  const auto row = raw(a, m, index);
  const F128 weight = index < m.live ? eq_at(tau, m.log_capacity, index)
      : f128_add(one(), eq_prefix_mass(tau, m.log_capacity, m.live));
  const unsigned position = unsigned(row.meta & 63);
  const unsigned flags = unsigned((row.meta >> 6) & 7);
  F128* histogram = history(a, m);
  comparison_histogram_add(histogram + 49152 + 8 * position + flags, weight);
  const unsigned cohort = flags & 1;
  const uint64_t words[2] = {row.left ^ row.right, row.right};
  for (unsigned word = 0; word < 2; ++word) {
    if (word == 1 && cohort == 0) continue;
    uint64_t bits = words[word];
    const unsigned bank = word == 0 ? cohort : 2;
    for (unsigned nibble = 0; bits != 0 && nibble < 16; ++nibble, bits >>= 4)
      comparison_histogram_add(histogram + (position * 3 + bank) * 256
          + nibble * 16 + unsigned(bits & 15), weight);
  }
}

SPARSE_HD F128 comparison_histogram_bit(const F128* histogram, unsigned bank,
                                      unsigned bit) {
  const F128* buckets = histogram + bank * 256 + (bit / 4) * 16;
  F128 value{};
  for (unsigned pattern = 1; pattern < 16; ++pattern)
    if ((pattern >> (bit & 3)) & 1) value = f128_add(value, buckets[pattern]);
  return value;
}

// Select Boolean vertices before interpolating either coordinate.
SPARSE_HD F128 comparison_weight(U bit, U position, unsigned factor, F128 weight) {
  return (factor == 0 ? bit < position : bit == position) ? weight : zero();
}

SPARSE_HD void comparison_bit_inputs_cached(const F128* cache, const F128* eq_w, unsigned bound,
                                           const F128* histogram, unsigned position, unsigned suffix,
                                           F128 (&pair)[2][4], F128 (&same)[2],
                                           F128 (&different)[2]) {
  const uint64_t width = uint64_t(1) << bound;
  for (unsigned side = 0; side < 2; ++side) {
    bjc::F128Accumulator c2, c3, s_acc, d_acc;
    for (uint64_t low = 0; low < width; ++low) {
      const uint64_t bit = (uint64_t(suffix) * 2 + side) * width + low;
      const F128 weight = eq_w[low];
      pair[side][0] = f128_add(pair[side][0], comparison_weight(bit, position, 0, weight));
      pair[side][1] = f128_add(pair[side][1], comparison_weight(bit, position, 1, weight));
      c2.add(weight, cache[bit]);
      c3.add(weight, cache[64 + bit]);
      s_acc.add(weight, comparison_histogram_bit(histogram, 0, bit));
      d_acc.add(weight, comparison_histogram_bit(histogram, 1, bit));
    }
    pair[side][2] = f128_add(pair[side][2], c2.reduce());
    pair[side][3] = f128_add(pair[side][3], c3.reduce());
    same[side] = f128_add(same[side], s_acc.reduce());
    different[side] = f128_add(different[side], d_acc.reduce());
  }
}

SPARSE_HD void comparison_bit_inputs(const Args& a, const Member& m, const F128* histogram,
                                   unsigned position, unsigned suffix, F128 (&pair)[2][4],
                                   F128 (&same)[2], F128 (&different)[2]) {
  const unsigned bound = unsigned(a.round);
  const uint64_t width = uint64_t(1) << bound;
  F128 eq_w[32];
  for (uint64_t low = 0; low < width; ++low) eq_w[low] = eq_at(bound_point(a), bound, low);
  comparison_bit_inputs_cached(fields(a) + m.log_capacity, eq_w, bound, histogram, position,
                               suffix, pair, same, different);
}

SPARSE_HD void comparison_position_coefficients(const Args& a, const Member& m,
                                               unsigned position, F128 (&pair)[2][4]) {
  const F128* cache = fields(a) + m.log_capacity;
  const unsigned bound = unsigned(a.round - 6);
  const uint64_t width = uint64_t(1) << bound;
  for (unsigned bit = 0; bit < 64; ++bit) {
    const F128 bit_weight = eq_at(bound_point(a), 6, bit);
    pair[0][2] = f128_add(pair[0][2], f128_mul(bit_weight, cache[bit]));
    pair[0][3] = f128_add(pair[0][3], f128_mul(bit_weight, cache[64 + bit]));
    for (unsigned side = 0; side < 2; ++side) {
      for (uint64_t low = 0; low < width; ++low) {
        const uint64_t k = (uint64_t(position >> (bound + 1)) * 2 + side) * width + low;
        const F128 weight = f128_mul(bit_weight, eq_at(bound_point(a) + 6, bound, low));
        for (unsigned i = 0; i < 2; ++i)
          pair[side][i] = f128_add(pair[side][i], comparison_weight(bit, k, i, weight));
      }
    }
  }
  pair[1][2] = pair[0][2];
  pair[1][3] = pair[0][3];
}

SPARSE_HD void comparison_position_zero(const Args& a, const Member& m,
                                       unsigned bound, F128 (&pair)[2]) {
  const F128* vertices = fields(a) + m.log_capacity + 128;
  const uint64_t width = uint64_t(1) << bound;
  for (unsigned side = 0; side < 2; ++side) {
    for (uint64_t low = 0; low < width; ++low) {
      pair[side] = f128_add(pair[side], f128_mul(eq_at(bound_point(a) + 6, bound, low),
          vertices[side * width + low]));
    }
  }
}

template <bool IsSigned>
SPARSE_HD F128 comparison_aggregate_kind(const F128 (&coefficients)[4],
                                         F128 same, F128 different, F128 different_mass,
                                         F128 right, F128 position_mass) {
  const F128 masses[3] = {one(), position_mass, zero()};
  F128 values[8]{};
  values[0] = same;
  F128 sum = comparison_value_kind<IsSigned>(masses, coefficients, values);
  F128 selected[4] = {coefficients[0], f128_mul(coefficients[1], different_mass),
                       coefficients[2], coefficients[3]};
  values[0] = different;
  values[2] = right;
  values[5] = one();
  return f128_add(sum, comparison_value_kind<IsSigned>(masses, selected, values));
}

SPARSE_HD F128 comparison_aggregate(unsigned kind, const F128 (&coefficients)[4],
                                  F128 same, F128 different, F128 different_mass,
                                  F128 right, F128 position_mass) {
  return kind == 1
      ? comparison_aggregate_kind<true>(coefficients, same, different, different_mass, right, position_mass)
      : comparison_aggregate_kind<false>(coefficients, same, different, different_mass, right, position_mass);
}

template <class Ops>
SPARSE_HD F128 comparison_target(const Ops& ops, bool is_signed, const F128* flags) {
  const unsigned mask = bjc_recipe::comparison_target_mask(is_signed);
  F128 target{};
  for (unsigned pattern = 0; pattern < 8; ++pattern)
    if ((mask >> pattern) & 1) target = ops.add(target, flags[pattern]);
  return target;
}

SPARSE_HD F128 comparison_different_mass(const F128* flags) {
  F128 different_mass{};
  for (unsigned pattern = 1; pattern < 8; pattern += 2)
    different_mass = f128_add(different_mass, flags[pattern]);
  return different_mass;
}

template <bool IsSigned>
SPARSE_HD void comparison_position_sum_kind(const Args& a, const Member& m, unsigned position,
                                            const F128* bit_weights, const F128* position_weights,
                                            const F128 (&pair)[2][4], const F128 (&zero_pair)[2],
                                            F128* sums) {
  const unsigned bound = unsigned(a.round - PositionRounds);
  const unsigned width = 1u << bound;
  const F128* histogram = history(a, m) + position * 768;
  const F128* flags = history(a, m) + 49152 + 8 * position;
  const F128 different_mass = comparison_different_mass(flags);
  const F128 target = comparison_target(bjc_recipe::BinaryOps{}, IsSigned, flags);
  bjc::F128Accumulator low, high;
  for (unsigned bit = 0; bit < 64; ++bit) {
    const F128 weight = bit_weights[bit];
    low.add(weight, comparison_histogram_bit(histogram, 0, bit));
    high.add(weight, comparison_histogram_bit(histogram, 1, bit));
  }
  const F128 same = low.reduce(), different = high.reduce();
  const F128 prefix = position_weights[position & (width - 1)];
  const unsigned first = (position >> (bound + 1)) * 2 * width;
  F128 right_pair[2];
  for (unsigned side = 0; side < 2; ++side) {
    bjc::F128Accumulator right;
    for (unsigned k = 0; k < width; ++k)
      right.add(position_weights[k], comparison_histogram_bit(histogram, 2, first + side * width + k));
    right_pair[side] = right.reduce();
  }
#pragma unroll 1
  for (unsigned node = 0; node < 3; ++node) {
    F128 coefficients[4];
    for (unsigned i = 0; i < 4; ++i) coefficients[i] = trial(pair[0][i], pair[1][i], node);
    const F128 mass = (position & width) == 0 ? trial(prefix, zero(), node) : trial(zero(), prefix, node);
    sums[node] = f128_add(sums[node], comparison_aggregate_kind<IsSigned>(coefficients,
        same, different, different_mass, trial(right_pair[0], right_pair[1], node), mass));
    sums[node] = f128_add(sums[node], f128_mul(f128_mul(coefficients[3],
        trial(zero_pair[0], zero_pair[1], node)), target));
  }
}

SPARSE_HD void comparison_position_sum(const Args& a, const Member& m, unsigned position,
                                      const F128* bit_weights, const F128* position_weights,
                                      const F128 (&pair)[2][4], const F128 (&zero_pair)[2],
                                      F128 (&sums)[Nodes]) {
  if (m.kind == 1)
    comparison_position_sum_kind<true>(a, m, position, bit_weights, position_weights, pair, zero_pair, sums);
  else
    comparison_position_sum_kind<false>(a, m, position, bit_weights, position_weights, pair, zero_pair, sums);
}

template <bool IsSigned>
SPARSE_HD void comparison_bit_prefix_cached(const Args& a, const Member& m, const F128* cache,
                                            const F128* eq_w, unsigned position, F128* sums,
                                            unsigned first_suffix, unsigned suffix_step) {
  if (position >= 64) return;
  const F128* histogram = history(a, m) + position * 768;
  const F128* flags = history(a, m) + 49152 + 8 * position;
  const F128 different_mass = comparison_different_mass(flags);
  const F128 target = comparison_target(bjc_recipe::BinaryOps{}, IsSigned, flags);
  const unsigned bound = unsigned(a.round);
  const F128 right = comparison_histogram_bit(histogram, 2, position);
  for (unsigned suffix = first_suffix; suffix < (64u >> (bound + 1)); suffix += suffix_step) {
    F128 pair[2][4]{}, left[2]{}, right_difference[2]{};
    comparison_bit_inputs_cached(cache, eq_w, bound, histogram, position, suffix,
                                 pair, left, right_difference);
#pragma unroll 1
    for (unsigned node = 0; node < 4; ++node) {
      F128 coefficients[4];
      for (unsigned i = 0; i < 4; ++i) coefficients[i] = trial(pair[0][i], pair[1][i], node);
      const F128 low = trial(left[0], left[1], node);
      const F128 high = trial(right_difference[0], right_difference[1], node);
      sums[node] = f128_add(sums[node], comparison_aggregate_kind<IsSigned>(coefficients,
          low, high, different_mass, right, one()));
      sums[node] = f128_add(sums[node], f128_mul(coefficients[3], target));
    }
  }
}

template <bool Position = true>
SPARSE_HD void comparison_prefix(const Args& a, const Member& m, unsigned position,
                                F128 (&sums)[8],
                                unsigned first_suffix = 0, unsigned suffix_step = 1) {
  if (position >= 64) return;
  const F128* histogram = history(a, m) + position * 768;
  const F128* flags = history(a, m) + 49152 + 8 * position;
  const F128 different_mass = comparison_different_mass(flags);
  const F128 target = comparison_target(bjc_recipe::BinaryOps{}, m.kind == 1, flags);
  if (a.round < 6) {
    const unsigned bound = unsigned(a.round);
    const F128 right = comparison_histogram_bit(histogram, 2, position);
    for (unsigned suffix = first_suffix; suffix < (64u >> (bound + 1)); suffix += suffix_step) {
      F128 pair[2][4]{}, left[2]{}, right_difference[2]{};
      comparison_bit_inputs(a, m, histogram, position, suffix, pair, left, right_difference);
      for (unsigned node = 0; node < 4; ++node) {
        F128 coefficients[4];
        for (unsigned i = 0; i < 4; ++i) coefficients[i] = trial(pair[0][i], pair[1][i], node);
        const F128 low = trial(left[0], left[1], node);
        const F128 high = trial(right_difference[0], right_difference[1], node);
        sums[node] = f128_add(sums[node], comparison_aggregate(unsigned(m.kind), coefficients,
            low, high, different_mass, right, one()));
        const F128 target_term = f128_mul(coefficients[3], target);
        sums[node] = f128_add(sums[node], target_term);
      }
    }
    return;
  }
  if constexpr (Position) {
    const unsigned bound = unsigned(a.round - PositionRounds);
    F128 bit_weights[64], position_weights[32];
    for (unsigned bit = 0; bit < 64; ++bit) bit_weights[bit] = eq_at(bound_point(a), PositionRounds, bit);
    for (unsigned low = 0; low < (1u << bound); ++low)
      position_weights[low] = eq_at(bound_point(a) + PositionRounds, bound, low);
    F128 zero_pair[2]{}, pair[2][4]{};
    comparison_position_zero(a, m, bound, zero_pair);
    comparison_position_coefficients(a, m, position, pair);
    comparison_position_sum(a, m, position, bit_weights, position_weights, pair, zero_pair, sums);
  }
}

SPARSE_HD void comparison_prepare_nibble(const Args& a, const Member& m, uint64_t index) {
  F128* prepared = history(a, m);
  const unsigned bank = unsigned(index / 256);
  const unsigned digit = unsigned((index % 256) / 16);
  const unsigned pattern = unsigned(index & 15);
  F128 value{};
  for (unsigned bit = 0; bit < 4; ++bit)
    if ((pattern >> bit) & 1)
      value = f128_add(value, eq_at(bound_point(a) + 6 * bank, 6, 4 * digit + bit));
  prepared[index] = value;
}

SPARSE_HD void comparison_prepare(const Args& a, const Member& m, uint64_t index) {
  F128* prepared = history(a, m);
  if (index < 512) {
    comparison_prepare_nibble(a, m, index);
  } else if (index < 516) {
    const F128* cache = fields(a) + m.log_capacity;
    const unsigned factor = unsigned(index - 512);
    F128 value{};
    for (unsigned bit = 0; bit < 64; ++bit) {
      const F128 bit_weight = eq_at(bound_point(a), 6, bit);
      if (factor >= 2) {
        value = f128_add(value, f128_mul(bit_weight, cache[64 * (factor - 2) + bit]));
      } else {
        for (unsigned position = 0; position < 64; ++position)
          value = f128_add(value, comparison_weight(bit, position, factor,
              f128_mul(bit_weight, eq_at(bound_point(a) + 6, 6, position))));
      }
    }
    prepared[index] = value;
  } else if (index < 532) {
    const unsigned bank = unsigned((index - 516) / 8);
    prepared[index] = eq_at(bound_point(a) + 6 + 3 * bank, 3, (index - 516) & 7);
  } else {
    F128 pair[2]{};
    comparison_position_zero(a, m, 5, pair);
    prepared[index] = bind(pair[0], pair[1], bound_point(a)[11]);
  }
}

SPARSE_HD Packed comparison_pack_from(const Args& a, const Member& m, uint64_t index,
                                      const F128* prepared) {
  const auto row = raw(a, m, index);
  Packed output{};
  uint64_t left = row.left, right = row.right;
  for (unsigned digit = 0; digit < 16; ++digit, left >>= 4, right >>= 4) {
    output.values[0] = f128_add(output.values[0], prepared[16 * digit + (left & 15)]);
    output.values[1] = f128_add(output.values[1], prepared[16 * digit + (right & 15)]);
    output.values[2] = f128_add(output.values[2], prepared[256 + 16 * digit + (right & 15)]);
  }
  output.values[3] = F128{row.meta, 0};
  return output;
}

SPARSE_HD Packed comparison_pack(const Args& a, const Member& m, uint64_t index) {
  return comparison_pack_from(a, m, index, history(a, m));
}

SPARSE_HD Endpoint comparison_expand_from(Packed packed, const F128* prepared) {
  const uint64_t meta = packed.values[3].lo;
  const unsigned position = unsigned(meta & 63);
  Endpoint output{};
  for (unsigned i = 0; i < 3; ++i) output.values[i] = packed.values[i];
  output.values[3] = prepared[516 + (position & 7)];
  output.values[4] = prepared[524 + (position >> 3)];
  for (unsigned i = 0; i < 3; ++i) output.values[5 + i] = F128{(meta >> (6 + i)) & 1, 0};
  return output;
}

SPARSE_HD Endpoint comparison_expand(const Args& a, const Member& m, Packed packed) {
  return comparison_expand_from(packed, history(a, m));
}

SPARSE_HD F128 comparison_record_prefix(const Args& a, const Member& m, uint64_t depth) {
  const F128* tau = fields(a);
  const F128* pt = bound_point(a) + record_start(m);
  F128 prefix = one();
  for (uint64_t i = 0; i < depth; ++i)
    prefix = f128_mul(prefix, f128_add(one(), f128_add(tau[i], pt[i])));
  return prefix;
}

// Evaluates pair_weight * (1 + tau_depth + node) for node in 0..5 via mul_x shifts.
SPARSE_HD F128 comparison_node_weight(F128 pair_weight, F128 w0, unsigned node) {
  F128 delta{};
  if (node & 1) delta = pair_weight;
  if (node & 2) delta = f128_add(delta, f128_mul_x(pair_weight));
  if (node & 4) delta = f128_add(delta, f128_mul_x(f128_mul_x(pair_weight)));
  return f128_add(w0, delta);
}

template <bool IsSigned>
SPARSE_HD void comparison_body_weighted(F128 pair_weight, F128 tau_depth,
                                        const F128 (&coefficients)[4], F128 position_zero,
                                        const Endpoint& low, const Endpoint& high, F128* sums) {
  const F128 w0 = f128_mul(pair_weight, f128_add(one(), tau_depth));
#pragma unroll 1
  for (unsigned node = 0; node < 6; ++node) {
    F128 values[8];
    for (unsigned i = 0; i < 8; ++i) values[i] = trial(low.values[i], high.values[i], node);
    const F128 masses[3] = {comparison_node_weight(pair_weight, w0, node),
                            f128_mul(values[3], values[4]), position_zero};
    sums[node] = f128_add(sums[node], comparison_value_kind<IsSigned>(masses, coefficients, values));
  }
}

SPARSE_HD void comparison_body(const Args& a, const Member& m, uint64_t pair,
                              Endpoint low, Endpoint high, F128 (&sums)[8]) {
  const uint64_t depth = a.round - record_start(m);
  const F128* tau = fields(a);
  const F128 pair_weight = f128_mul(comparison_record_prefix(a, m, depth),
      eq_at(tau + depth + 1, m.log_capacity - depth - 1, pair));
  const F128* prepared = history(a, m);
  F128 coefficients[4];
  for (unsigned i = 0; i < 4; ++i) coefficients[i] = prepared[512 + i];
  const F128 position_zero = prepared[532];
  if (m.kind == 1)
    comparison_body_weighted<true>(pair_weight, tau[depth], coefficients, position_zero, low, high, sums);
  else
    comparison_body_weighted<false>(pair_weight, tau[depth], coefficients, position_zero, low, high, sums);
}

template <bool IsSigned>
SPARSE_HD void comparison_tail_kind(const Args& a, const Member& m, uint64_t active_pairs,
                                    F128 prefix, const F128* prepared, F128* sums) {
  const uint64_t depth = a.round - record_start(m);
  const F128* tau = fields(a);
  const F128 tail = f128_add(one(), eq_prefix_mass(tau + depth + 1,
      m.log_capacity - depth - 1, active_pairs));
  const F128 tail_weight = f128_mul(prefix, tail);
  const F128 w0 = f128_mul(tail_weight, f128_add(one(), tau[depth]));
  const Endpoint dummy = comparison_expand_from(comparison_pack_from(a, m, m.live, prepared), prepared);
  F128 values[8], coefficients[4];
  for (unsigned i = 0; i < 8; ++i) values[i] = dummy.values[i];
  for (unsigned i = 0; i < 4; ++i) coefficients[i] = prepared[512 + i];
  const F128 pos_mass = f128_mul(values[3], values[4]);
  const F128 position_zero = prepared[532];
#pragma unroll 1
  for (unsigned node = 0; node < 6; ++node) {
    const F128 masses[3] = {comparison_node_weight(tail_weight, w0, node), pos_mass, position_zero};
    sums[node] = f128_add(sums[node], comparison_value_kind<IsSigned>(masses, coefficients, values));
  }
}

SPARSE_HD void comparison_tail(const Args& a, const Member& m, uint64_t active_pairs,
                              F128 (&sums)[8]) {
  const uint64_t depth = a.round - record_start(m);
  const F128 prefix = comparison_record_prefix(a, m, depth);
  const F128* prepared = history(a, m);
  if (m.kind == 1)
    comparison_tail_kind<true>(a, m, active_pairs, prefix, prepared, sums);
  else
    comparison_tail_kind<false>(a, m, active_pairs, prefix, prepared, sums);
}

}  // namespace bjc_sparse
