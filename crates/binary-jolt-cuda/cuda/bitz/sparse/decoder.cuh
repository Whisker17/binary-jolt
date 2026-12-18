#pragma once

namespace bjc_sparse {

struct DecoderRecordSupport {
  U start, low_log, point_log, point_offset;
};
static_assert(sizeof(DecoderRecordSupport) == 4 * sizeof(U));

SPARSE_HD F128 decoder_aligned_mass(const Member& m, const DecoderRecordSupport& support,
                                  const F128* point, const F128* record_point, U index,
                                  U depth, F128 coefficient) {
  const U support_log = support.low_log + support.point_log;
  for (U bit = support_log; bit < m.log_capacity; ++bit) {
    const bool selected = ((support.start >> bit) & 1) != 0;
    if (bit < depth) {
      const F128 factor = record_point[bit];
      coefficient = f128_mul(coefficient, selected ? factor : f128_add(one(), factor));
    } else if ((((index >> (bit - depth)) & 1) != 0) != selected) {
      return zero();
    }
  }
  for (U bit = support.low_log; bit < support_log; ++bit) {
    F128 factor = point[bit - support.low_log];
    if (bit < depth) {
      factor = f128_add(one(), f128_add(factor, record_point[bit]));
    } else if (((index >> (bit - depth)) & 1) == 0) {
      factor = f128_add(one(), factor);
    }
    coefficient = f128_mul(coefficient, factor);
  }
  return coefficient;
}

template <typename Visit>
SPARSE_HD void decoder_sources(const Args& a, const Member& m, U index, U depth, Visit visit) {
  const uint64_t* plan = shape(a, m);
  const F128* table = fields(a);
  const F128* record_point = bound_point(a) + (depth == 0 ? 0 : record_start(m));
  const auto* supports = reinterpret_cast<const DecoderRecordSupport*>(plan + 3);
  const uint64_t* groups = reinterpret_cast<const uint64_t*>(supports + plan[1]);
  for (uint64_t group = 0; group < plan[2]; ++group) {
    const uint64_t* descriptor = groups + 4 * group;
    const auto& support = supports[descriptor[0]];
    const uint64_t low_log = support.low_log;
    const F128* point = table + support.point_offset;
    F128 mass = table[descriptor[2]];
    mass = decoder_aligned_mass(m, support, point, record_point, index, depth, mass);
    if ((mass.lo | mass.hi) == 0) continue;
    const uint64_t bound = depth < low_log ? depth : low_log;
    const uint64_t fixed = (index << depth) & ((uint64_t(1) << low_log) - 1);
    for (uint64_t row = 0; row < (uint64_t(1) << bound); ++row) {
      const F128 weight = f128_mul(mass, eq_at(record_point, bound, row));
      const F128* source = table + descriptor[3] + 64 * (fixed | row);
      visit(weight, source, descriptor[1]);
    }
  }
}

template <unsigned Split>
SPARSE_HD F128 decoder_block_mass_d0(const Member& m, const DecoderRecordSupport& support,
                                     const F128* point, U block_base, F128 coefficient) {
  const U support_log = support.low_log + support.point_log;
  const U check_start = support_log > Split ? support_log : U(Split);
  for (U bit = check_start; bit < m.log_capacity; ++bit) {
    if ((((block_base >> bit) & 1) != 0) != (((support.start >> bit) & 1) != 0)) return zero();
  }
  const U pt_start = support.low_log > Split ? support.low_log : U(Split);
  for (U bit = pt_start; bit < support_log; ++bit) {
    F128 factor = point[bit - support.low_log];
    if (((block_base >> bit) & 1) == 0) factor = f128_add(one(), factor);
    coefficient = f128_mul(coefficient, factor);
  }
  return coefficient;
}

template <unsigned Split>
SPARSE_HD F128 decoder_thread_mass_d0(const Member& m, const DecoderRecordSupport& support,
                                      const F128* point, U local, F128 mass) {
  if ((mass.lo | mass.hi) == 0) return zero();
  const U support_log = support.low_log + support.point_log;
  const U check_end = m.log_capacity < Split ? m.log_capacity : U(Split);
  for (U bit = support_log; bit < check_end; ++bit) {
    if ((((local >> bit) & 1) != 0) != (((support.start >> bit) & 1) != 0)) return zero();
  }
  const U pt_end = support_log < Split ? support_log : U(Split);
  for (U bit = support.low_log; bit < pt_end; ++bit) {
    F128 factor = point[bit - support.low_log];
    if (((local >> bit) & 1) == 0) factor = f128_add(one(), factor);
    mass = f128_mul(mass, factor);
  }
  return mass;
}

SPARSE_HD F128 decoder_word_cached(uint64_t width, uint64_t advice, const F128* bit_eq) {
  F128 value = zero();
  for (uint64_t bit = 0; bit < width; ++bit) {
    if (((advice >> bit) & 1) != 0) value = f128_add(value, bit_eq[bit]);
  }
  return value;
}

SPARSE_HD F128 decoder_word(const Args& a, const Member& m, uint64_t width, uint64_t advice) {
  F128 value = zero();
  for (uint64_t bit = 0; bit < width; ++bit) {
    if (((advice >> bit) & 1) != 0)
      value = f128_add(value, eq_at(bound_point(a), m.bit_rounds, bit));
  }
  return value;
}

SPARSE_HD void decoder_prepare(const Args& a, const Member& m, uint64_t index) {
  const U bound = a.round - m.bit_rounds;
  const U suffix = index / DecoderSources;
  if (suffix >= (U(1) << (PositionRounds - bound))) return;
  const U source = 1 + index % DecoderSources;
  const U width = shape(a, m)[0];
  const U start = suffix << bound, span = U(1) << bound;
  F128 value = zero();
  for (U low = 0; low < span && start + low < width; ++low) {
    F128 bits = zero();
    for (U bit = 0; bit < width; ++bit) {
      if (decoder_map(width, start + low, bit) == source)
        bits = f128_add(bits, eq_at(bound_point(a), m.bit_rounds, bit));
    }
    value = f128_add(value, f128_mul(bits, eq_at(bound_point(a) + m.bit_rounds, bound, low)));
  }
  history(a, m)[index] = value;
}

template <unsigned Count>
SPARSE_HD void decoder_project_dot(F128 weight, const F128* source, U group,
                                   const F128* projection, F128 (&values)[Count]) {
  for (unsigned side = 0; side < Count; ++side) {
    const F128* coefficients = projection + side * DecoderSources + group * 64;
    bjc::F128Accumulator dot;
    for (unsigned bit = 0; bit < 64; ++bit) dot.add(coefficients[bit], source[bit]);
    values[side] = f128_add(values[side], f128_mul(weight, dot.reduce()));
  }
}

template <unsigned Count>
SPARSE_HD void decoder_project(const Args& a, const Member& m, U record, U depth,
                             U suffix, F128 (&values)[Count]) {
  // The projection is linear in each group, so no per-record q or g table is needed.
  const F128* projection = history(a, m) + suffix * DecoderSources;
  decoder_sources(a, m, record, depth, [&](F128 weight, const F128* source, U group) {
    decoder_project_dot<Count>(weight, source, group, projection, values);
  });
}

constexpr U DecoderBitTilePairs = 8;

SPARSE_HD F128 decoder_bit_contract(U width, U position, U bit_base, U prefix, U bound,
                                    const F128* eq_w, const F128* source, U group, bool& any) {
  if (bound == 0) {
    if (bit_base < width) {
      const unsigned index = decoder_map(width, position, bit_base) - 1u;
      if ((index >> 6) == group) {
        any = true;
        return source[index & 63];
      }
    }
    return zero();
  }
  bjc::F128Accumulator acc;
  for (U low = 0; low < prefix; ++low) {
    const U bit = bit_base + low;
    if (bit < width) {
      const unsigned index = decoder_map(width, position, bit) - 1u;
      if ((index >> 6) == group) {
        acc.add(eq_w[low], source[index & 63]);
        any = true;
      }
    }
  }
  return any ? acc.reduce() : zero();
}

SPARSE_HD void decoder_bit_accumulate_pair(U width, uint64_t left_word, U pair_base, U prefix,
                                           const F128* eq_w, F128 c0, F128 c1, F128* sums) {
  F128 words[2]{};
  for (unsigned side = 0; side < 2; ++side) {
    const U bit_base = (pair_base + side) * prefix;
    for (U low = 0; low < prefix; ++low) {
      const U bit = bit_base + low;
      if (bit < width && ((left_word >> bit) & 1) != 0)
        words[side] = f128_add(words[side], eq_w[low]);
    }
  }
  sums[0] = f128_add(sums[0], f128_mul(words[0], c0));
  sums[1] = f128_add(sums[1], f128_mul(words[1], c1));
  sums[2] = f128_add(sums[2], f128_mul(trial(words[0], words[1], 2), trial(c0, c1, 2)));
}

SPARSE_HD void decoder_bit_prefix(const Args& a, const Member& m, U record, Row row,
                               F128 (&sums)[8]) {
  const U width = shape(a, m)[0], position = row.meta & 63;
  const U bound = a.round;
  const U prefix = U(1) << bound;
  const U total_pairs = U(1) << (m.bit_rounds - bound);
  F128 eq_w[32];
  for (U low = 0; low < prefix; ++low) eq_w[low] = eq_at(bound_point(a), bound, low);
  const U block_base = record & ~U(255);
  const U local = record & U(255);
  const uint64_t* plan = shape(a, m);
  const F128* table = fields(a);
  const auto* supports = reinterpret_cast<const DecoderRecordSupport*>(plan + 3);
  const uint64_t* groups = reinterpret_cast<const uint64_t*>(supports + plan[1]);
  for (U pair_base = 0; pair_base < total_pairs; pair_base += DecoderBitTilePairs) {
    const U tile_len = total_pairs - pair_base < DecoderBitTilePairs
        ? total_pairs - pair_base
        : DecoderBitTilePairs;
    F128 tile[DecoderBitTilePairs]{};
    for (U g = 0; g < plan[2]; ++g) {
      const uint64_t* descriptor = groups + 4 * g;
      const auto& support = supports[descriptor[0]];
      const F128* point = table + support.point_offset;
      const F128 bm = decoder_block_mass_d0<8>(m, support, point, block_base, table[descriptor[2]]);
      const F128 weight = decoder_thread_mass_d0<8>(m, support, point, local, bm);
      if ((weight.lo | weight.hi) == 0) continue;
      const uint64_t fixed = record & ((uint64_t(1) << support.low_log) - 1);
      const F128* source = table + descriptor[3] + 64 * fixed;
      const U group = descriptor[1];
      for (U p = 0; p < tile_len; ++p) {
        bool any = false;
        const F128 dot =
            decoder_bit_contract(width, position, (pair_base + p) * prefix, prefix, bound, eq_w,
                                 source, group, any);
        if (any) tile[p] = f128_add(tile[p], f128_mul(weight, dot));
      }
    }
    for (U s = 0; s < tile_len; s += 2) {
      decoder_bit_accumulate_pair(width, row.left, pair_base + s, prefix, eq_w,
                                  tile[s], tile[s + 1], sums);
    }
  }
}

SPARSE_HD void decoder_pos_accumulate(F128 weight, bool selected, const F128 (&coefficients)[2],
                                      F128* sums) {
  if (selected)
    sums[1] = f128_add(sums[1], f128_mul(weight, coefficients[1]));
  else
    sums[0] = f128_add(sums[0], f128_mul(weight, coefficients[0]));
  const F128 c2 = trial(coefficients[0], coefficients[1], 2);
  const F128 scaled = selected ? f128_mul_x(c2) : f128_add(c2, f128_mul_x(c2));
  sums[2] = f128_add(sums[2], f128_mul(weight, scaled));
}

SPARSE_HD void decoder_prefix(const Args& a, const Member& m, U record, F128 (&sums)[8]) {
  const auto row = raw(a, m, record);
  if (row.left == 0) return;
  if (a.round < m.bit_rounds) {
    decoder_bit_prefix(a, m, record, row, sums);
    return;
  }
  const U width = shape(a, m)[0], position = row.meta & 63;
  const U bound = a.round - m.bit_rounds;
  const U prefix = U(1) << bound;
  const U suffix = position >> (bound + 1);
  F128 coefficients[2]{};
  decoder_project(a, m, record, 0, 2 * suffix, coefficients);
  const F128 weight = f128_mul(decoder_word(a, m, width, row.left),
      eq_at(bound_point(a) + m.bit_rounds, bound, position & (prefix - 1)));
  const bool selected = ((position >> bound) & 1) != 0;
  decoder_pos_accumulate(weight, selected, coefficients, sums);
}

SPARSE_HD Packed decoder_pack(const Args& a, const Member& m, U record) {
  const auto row = raw(a, m, record);
  const U width = shape(a, m)[0], position = row.meta & 63;
  F128 projected[1]{};
  decoder_project(a, m, record, 0, 0, projected);
  return Packed{{projected[0], decoder_word(a, m, width, row.left),
                 eq_at(bound_point(a) + m.bit_rounds, 3, position & 7),
                 eq_at(bound_point(a) + m.bit_rounds + 3, 3, position >> 3)}};
}

SPARSE_HD Endpoint decoder_dummy(const Args& a, const Member& m, uint64_t index, uint64_t depth) {
  F128 projected[1]{};
  decoder_project(a, m, index, depth, 0, projected);
  Endpoint out{};
  out.values[0] = projected[0];
  out.values[2] = eq_at(bound_point(a) + m.bit_rounds, 3, 0);
  out.values[3] = eq_at(bound_point(a) + m.bit_rounds + 3, 3, 0);
  return out;
}

SPARSE_HD void decoder_body_nodes(const Endpoint& low, const Endpoint& high, F128* sums) {
  if ((low.values[1].lo | low.values[1].hi | high.values[1].lo | high.values[1].hi) == 0)
    return;
#pragma unroll 1
  for (unsigned node = 0; node < 5; ++node) {
    F128 product = trial(low.values[0], high.values[0], node);
    for (unsigned factor = 1; factor < 4; ++factor)
      product = f128_mul(product, trial(low.values[factor], high.values[factor], node));
    sums[node] = f128_add(sums[node], product);
  }
}

SPARSE_HD void decoder_body(const Args& a, const Member& m, Endpoint low, Endpoint high,
                          F128 (&sums)[8]) {
  (void)a;
  (void)m;
  decoder_body_nodes(low, high, sums);
}

}
