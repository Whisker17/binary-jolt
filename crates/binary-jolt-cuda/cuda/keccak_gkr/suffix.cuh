#pragma once

namespace bjk {

// The final coordinate selects the segment. Before the last block fold,
// the preceding coordinate selects the prefix within that segment.
BJK_LOCAL F128 suffix_weight(Resident r, uint32_t k, uint32_t i) {
  const uint32_t len = r.y_vars - k;
  const uint32_t low = k == 4 ? 1 : 0;
  if (len >= low + 2) {
    const Groups g = r.extent.groups;
    const uint32_t bits = len - low - 2, half = 1u << bits;
    const uint32_t scale = g.blocks >> (bits + 1);
    const uint32_t a = (g.first + scale - 1) / scale;
    const uint32_t b = (g.second + scale - 1) / scale;
    const uint32_t block = (i >> low) & (2 * half - 1);
    if (a + b < 2 * half && block == (a < half ? a : half + b)) {
      const auto* p = r.point + k + low;
      const F128 dead = fold_pair(tail_weight(p, bits, a), tail_weight(p, bits, b), p[bits]);
      const F128 segment = eq_entry(p, bits + 1, 1, i >> (len - 1));
      const F128 total = bjc::f128_mul(dead, segment);
      return low ? bjc::f128_mul(total, eq_entry(r.point, k, 1, i)) : total;
    }
  }
  return eq_entry(r.point, k, len, i);
}

}  // namespace bjk
