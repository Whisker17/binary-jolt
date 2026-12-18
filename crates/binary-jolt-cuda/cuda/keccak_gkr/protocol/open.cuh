#pragma once

namespace bjk {
namespace local {

struct OpeningPair {
  F128* a;
  F128* b;
};

// Each bind halves the row count, retaining all columns within a row.
// The slot proof carries the final low-instance weight as a fixed scale.
BJK_LOCAL OpeningPair opening_rounds(Resident r, OpeningPair src, OpeningPair dst, uint32_t stride,
                                    uint32_t rounds, F128 scale, F128* point) {
  State& s = *r.state;
  for (uint32_t round = 0; round < rounds; ++round) {
    const uint32_t count = stride << (rounds - round - 1);
    F128Accumulator lo, inf;
    for (uint32_t j = tid(); j < count; j += width()) {
      const uint32_t index = 2 * (j / stride) * stride + j % stride;
      const F128 a = src.a[index], b = src.b[index];
      lo.add(a, b);
      inf.add(f128_add(a, src.a[index + stride]), f128_add(b, src.b[index + stride]));
    }
    F128 terms[] = {lo.reduce(), inf.reduce()};
    sum_many(terms);
    const F128 a0 = f128_mul(scale, terms[0]);
    const F128 a2 = f128_mul(scale, terms[1]);
    if (!tid()) {
      // Keep status and fields loads inside this guard. Otherwise nvcc
      // can hoist a shared 64-bit load while thread zero advances fields.
      send<volatile Cursor>(r, a0);
      send<volatile Cursor>(r, a2);
    }
    sync();
    draw(r, &s.rho, 1);
    sync();
    if (*r.status) return src;
    if (!tid()) {
      const F128 a1 = f128_add(s.opening_value, a2);
      s.opening_value = f128_add(a0, f128_mul(s.rho, f128_add(a1, f128_mul(s.rho, a2))));
      point[round] = s.rho;
    }
    for (uint32_t j = tid(); j < count; j += width()) {
      const uint32_t index = 2 * (j / stride) * stride + j % stride;
      dst.a[j] = fold_pair(src.a[index], src.a[index + stride], s.rho);
      dst.b[j] = fold_pair(src.b[index], src.b[index + stride], s.rho);
    }
    sync();
    const OpeningPair tmp = src;
    src = dst;
    dst = tmp;
  }
  return src;
}

// Slot indices include seven unused lanes in each of the two segments.
// The preceding input reduction stored only the 50 occupied lanes.
BJK_LOCAL uint32_t compact_slot(uint32_t slot) {
  return LANES * (slot / 32) + slot % 32;
}

// The input stripes are dead before the two slot buffers reuse them.
BJK_LOCAL OpeningPair input_slots(Resident r) {
  return {r.partials, r.partials + 4096};
}

BJK_LOCAL OpeningPair input_temp(Resident r) {
  return {r.partials + 8192, r.partials + 10240};
}

BJK_LOCAL void input_weights(Resident r, unsigned start, unsigned step) {
  const F128 segment = r.point[r.y_vars - 1];
  F128* weights = input_slots(r).b;
  for (uint32_t j = start; j < 4096; j += step) {
    const uint32_t k = j % 2048;
    const F128 w = j < 2048 ? f128_add(one(), segment) : segment;
    weights[j] = k < BITS ? f128_mul(w, r.weights[k]) : zero();
  }
}

// One block per low coordinate sums all 50 occupied lanes and 64 bits.
BJK_LOCAL void pack_inputs(Resident r, unsigned block, unsigned blocks) {
  const F128* weights = input_slots(r).b;
  for (unsigned i = block; i < 16; i += blocks) {
    F128Accumulator total;
    for (unsigned j = tid(); j < 2 * BITS; j += width()) {
      const unsigned lane = j / 64, z = j % 64;
      const unsigned slot = lane < LANES ? lane : lane + 32 - LANES;
      total.add(r.opening[64 * (i + 16 * lane) + z], weights[64 * slot + z]);
    }
    const F128 value = sum(total.reduce());
    if (!tid()) r.state->low[i] = value;
  }
}

}  // namespace local

BJK_LOCAL void middle_tail(Resident r) {
  State& s = *r.state;
  if (!tid()) s.opening_value = s.first_scalar;
  sync();
  const auto words = local::opening_rounds(
      r, {s.middle_words, s.middle_weights}, {r.opening, r.opening + 64}, 1, 6,
      local::one(), s.middle_point + r.y_vars + 3);
  if (block_failed(r.status)) return;
  if (!tid()) {
    s.middle_value = local::word_scale(words.a[0]);
    send<volatile Cursor>(r, words.a[0]);
    // The last squeeze flushed the frame and reset absorb_pos to zero.
    // This one field fits before the rate boundary. Let the sender alone
    // overwrite the three words and advance the cursor before publication.
    auto& c = *r.cursor;
    if (!c.status) {
      for (unsigned i = 0; i < 3; ++i) r.duplex->lanes[i] = c.frame[i];
      r.duplex->absorb_pos = 3 * sizeof(uint64_t);
      r.duplex->squeeze_pos = 128;
      c.flushed = c.fields;
    }
  }
}

BJK_LOCAL F128 bind_low(Resident r) {
  State& s = *r.state;
  const uint32_t n = r.y_vars + 3;
  if (!tid()) s.opening_value = s.claim;
  for (uint32_t j = tid(); j < n - 4; j += width()) s.input_point[4 + j] = r.point[j];
  sync();
  const auto low = local::opening_rounds(
      r, {s.low, s.mu}, local::input_temp(r), 1, 4, local::one(), s.input_point);
  if (*r.status) return zero();
  const F128 scale = low.b[0];
  for (uint32_t i = tid(); i < 16; i += width()) s.low[i] = eq_entry(s.input_point, 0, 4, i);
  sync();
  return scale;
}

BJK_LOCAL void project_slots(Resident r, unsigned start, unsigned step) {
  const State& s = *r.state;
  F128* slots = local::input_slots(r).a;
  for (uint32_t j = start; j < 4096; j += step) {
    const uint32_t slot = j / 64;
    F128Accumulator total;
    if (slot % 32 < LANES) {
      const uint32_t base = 16 * local::compact_slot(slot);
      for (uint32_t i = 0; i < 16; ++i)
        total.add(s.low[i], r.opening[64 * (base + i) + j % 64]);
    }
    slots[j] = total.reduce();
  }
}

BJK_LOCAL void input_tail(Resident r, F128 scale) {
  State& s = *r.state;
  const uint32_t n = r.y_vars + 3;
  const auto slices = local::opening_rounds(
      r, local::input_slots(r), local::input_temp(r), 64, 6, scale, s.input_point + n);
  if (block_failed(r.status)) return;
  send_span<64>(r, slices.a);
  draw(r, s.input_point + n + 6, 6);
  sync();
  if (*r.status) return;
  F128Accumulator total;
  for (uint32_t z = tid(); z < 64; z += width())
    total.add(eq_entry(s.input_point, n + 6, 6, z), slices.a[z]);
  const F128 value = local::sum(total.reduce());
  if (!tid()) s.input_value = value;
}

}  // namespace bjk
