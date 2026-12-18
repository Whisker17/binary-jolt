#pragma once

#include "f128.cuh"

#ifdef __CUDACC__
#define BJC_PACKED_FN __host__ __device__ __forceinline__
#else
#define BJC_PACKED_FN inline
#endif

namespace bjc_projection {
using bjc::F128;

namespace packed {
using bjc::f128_add;
using bjc::f128_mul;
using U = uint64_t;

// One byte table per position of a lifted limb. Each stored digit has
// at most eight nibbles with three simultaneous projections per mask.
constexpr unsigned Digits = 8 * 256;
constexpr unsigned Padding = Digits + 12 * 8 * 16 * 3;
constexpr unsigned Public = Padding + 12;
static_assert(Public + 2 <= 7168);

BJC_PACKED_FN const U* chunks(const U* r) {
  return r + 4 + (r[0] ? 4 : 2) * 4;
}

BJC_PACKED_FN unsigned pointer_output(const U* r) { return r[0] ? 10 : 8; }

BJC_PACKED_FN unsigned padding_output(const U* r) {
  return pointer_output(r) + (r[0] ? 3 : 2) * unsigned(r[1]);
}

BJC_PACKED_FN F128 masked(F128 x, U bit) {
  const U mask = U(0) - (bit & 1);
  return {x.lo & mask, x.hi & mask};
}

BJC_PACKED_FN F128 pair(unsigned mask, F128 x) {
  return f128_add(F128{mask & 1u, 0}, masked(x, mask ^ (mask >> 1)));
}

BJC_PACKED_FN F128 nibble(unsigned mask, F128 x, F128 y) {
  const F128 low = pair(mask, x);
  return f128_add(low, f128_mul(y, f128_add(low, pair(mask >> 2, x))));
}

BJC_PACKED_FN F128 byte(unsigned mask, unsigned slot, const F128* point) {
  const F128 low = nibble(mask, point[0], point[1]);
  const F128 high = nibble(mask >> 4, point[0], point[1]);
  F128 value = f128_add(low, f128_mul(point[2], f128_add(low, high)));
#pragma unroll
  for (unsigned bit = 0; bit < 3; ++bit)
    value = f128_mul(value, f128_add(point[bit + 3], F128{1 ^ ((slot >> bit) & 1), 0}));
  return value;
}

// Mirroring flips each low-first coordinate, even on a noncanonical mask.
BJC_PACKED_FN F128 digit(unsigned mask, unsigned slot, const F128* point,
                         unsigned bits, unsigned flip) {
  const F128 x = f128_add(point[0], F128{flip, 0});
  if (bits == 1) return pair(mask, x);
  F128 value = nibble(mask, x, f128_add(point[1], F128{flip, 0}));
  for (unsigned bit = 2; bit < bits; ++bit) {
    const U invert = flip ^ 1 ^ ((slot >> (bit - 2)) & 1);
    value = f128_mul(value, f128_add(point[bit], F128{invert, 0}));
  }
  return value;
}

BJC_PACKED_FN unsigned entry(unsigned digit, unsigned slot, unsigned mask) {
  return Digits + ((digit * 8 + slot) * 16 + mask) * 3;
}

BJC_PACKED_FN F128 lift(const F128* lut, U word) {
  F128 sum{};
#pragma unroll
  for (unsigned byte = 0; byte < 8; ++byte)
    sum = f128_add(sum, lut[byte * 256 + ((word >> (8 * byte)) & 255)]);
  return sum;
}

// A local bit index is [record | column]. Narrow rectangles can split
// one limb across several committed rows. Most limbs are a single load.
BJC_PACKED_FN U limb(const U* rect, const U* bits, U row, unsigned index) {
  if (!bits) return 0; // Inactive lanes still join the warp shuffles.
  const U cols = U(1) << rect[2];
  U local = (row << rect[3]) + 64 * index;
  if (rect[2] >= 6 && rect[3] >= 6 && !(rect[1] & 63)) {
    const U word = (rect[1] + (local & (cols - 1))) >> 6;
    return bits[4 * (rect[0] + (local >> rect[2])) + word];
  }
  const unsigned width = rect[3] < 6 ? 1u << rect[3] : 64;
  unsigned done = 0;
  U result = 0;
  while (done < width) {
    const U offset = local & (cols - 1);
    const U col = rect[1] + offset;
    const U raw = bits[4 * (rect[0] + (local >> rect[2])) + col / 64];
    const unsigned shift = unsigned(col & 63);
    unsigned take = width - done;
    if (take > cols - offset) take = unsigned(cols - offset);
    if (take > 64 - shift) take = 64 - shift;
    result |= ((raw >> shift) & (~U(0) >> (64 - take))) << done;
    done += take;
    local += take;
  }
  return result;
}
}  // namespace packed

BJC_PACKED_FN void setup(const uint64_t* r, const F128* draws, F128* lut,
                         unsigned thread, unsigned threads) {
  using namespace packed;
  const unsigned d = unsigned(r[1]), t = unsigned(r[2]);
  const F128* r3 = draws + 6;
  const F128* beta = r3 + 2 * t + 6;
  for (unsigned i = thread; i < Digits; i += threads)
    lut[i] = packed::byte(i & 255, i >> 8, draws);
  for (unsigned i = thread; i < d * 128; i += threads) {
    const unsigned j = i / 128, slot = (i / 16) & 7, mask = i & 15;
    const auto* chunk = chunks(r) + 3 * j;
    const unsigned bits = unsigned(chunk[1]);
    if (slot * 4 >= (1u << bits)) continue;
    F128* out = lut + entry(j, slot, mask);
    const F128* point = r3 + chunk[0];
    out[0] = digit(mask, slot, point, bits, 0);
    out[1] = digit(mask, slot, point, bits, 1);
    if (r[0]) out[2] = digit(mask, slot, point + t, bits, 0);
  }
  if (thread == 0) {
    F128 mirrors{}, dead{};
    for (unsigned j = 0; j < d; ++j) {
      const auto* c = chunks(r) + 3 * j;
      F128 target = beta[2 * j];
      for (unsigned b = 0; b < c[1]; ++b) {
        const F128 x = r3[c[0] + b];
        target = f128_mul(target, f128_add(x, f128_mul(x, x)));
      }
      mirrors = f128_add(mirrors, target);
      lut[Padding + j] = beta[2 * j + 1];
      dead = f128_add(dead, beta[2 * j + 1]);
    }
    lut[Public] = mirrors;
    lut[Public + 1] = dead;
  }
}

BJC_PACKED_FN F128 mirror_constant(const uint64_t*, const F128* lut) {
  return lut[packed::Public];
}

BJC_PACKED_FN F128 constant(const uint64_t* r, const F128* lut, unsigned output) {
  return output == packed::padding_output(r) ? lut[packed::Public + 1] : F128{};
}

template <typename Output>
BJC_PACKED_FN void decode(const uint64_t* r, const F128* lut, const uint64_t* bits,
                          uint64_t row, Output output) {
  using namespace packed;
  const bool gf = r[0] != 0;
  const unsigned d = unsigned(r[1]), base = pointer_output(r), pad = padding_output(r);
  const auto* words = r + 4;
  const U a = limb(words, bits, row, 0), b = limb(words, bits, row, 1);
  const U c = limb(words, bits, row, 2), e = limb(words, bits, row, 3);
  output[3] = lift(lut, a);
  if (gf) {
    const U p = limb(words + 4, bits, row, 0), q = limb(words + 4, bits, row, 1);
    output[4] = lift(lut, c);
    output[5] = lift(lut, p);
    output[6] = lift(lut, b);
    output[7] = lift(lut, e);
    output[8] = lift(lut, limb(words + 8, bits, row, 0));
    output[9] = lift(lut, q);
    output[pad + 1] = F128{a, b};
    output[pad + 2] = F128{c, e};
    output[pad + 3] = F128{p, q};
  } else {
    output[4] = lift(lut, b);
    output[5] = lift(lut, c);
    output[6] = lift(lut, e);
    output[7] = lift(lut, (c >> 63) | (e << 1));
    output[pad + 1] = F128{a, 0};
    output[pad + 2] = F128{b, 0};
    output[pad + 3] = F128{c, 0};
    output[pad + 4] = F128{e, 0};
  }
  const auto* aux = words + (gf ? 12 : 4);
  const U lo = limb(aux, bits, row, 0);
  const U mid = r[3] > 1 ? limb(aux, bits, row, 1) : 0;
  const U hi = r[3] > 2 ? limb(aux, bits, row, 2) : 0;
  const U top = r[3] > 3 ? limb(aux, bits, row, 3) : 0;
#pragma unroll
  for (unsigned j = 0; j < 3; ++j) output[j] = F128{(lo >> j) & 1, 0};
  F128 dead{};
  for (unsigned j = 0; j < d; ++j) {
    const auto* chunk = chunks(r) + 3 * j;
    const unsigned start = unsigned(chunk[2]), radix = 1u << chunk[1];
    const U word = start < 128 ? (start < 64 ? lo : mid) : (start < 192 ? hi : top);
    const unsigned mask = unsigned(word >> (start & 63)) & (0xffffffffu >> (32 - radix));
    F128 direct{}, mirror{}, secondary{};
    for (unsigned bit = 0; bit < radix; bit += 4) {
      const auto* cell = lut + entry(j, bit / 4, (mask >> bit) & 15);
      direct = f128_add(direct, cell[0]);
      mirror = f128_add(mirror, cell[1]);
      if (gf) secondary = f128_add(secondary, cell[2]);
    }
    output[base + j] = direct;
    if (gf) output[base + d + j] = secondary;
    output[pad - d + j] = mirror;
    dead = f128_add(dead, masked(lut[Padding + j], mask ^ 1));
  }
  output[pad] = dead;
}

BJC_PACKED_FN bool reads_tile(const uint64_t* r, unsigned output, unsigned tile) {
  return packed::chunks(r)[3 * r[1] + output] == tile;
}

// F uses the same lookup entries as Q on singleton masks. Only the
// digit-zero padding functional contributes a public affine constant.
BJC_PACKED_FN F128 weight(const uint64_t* r, const F128* lut, unsigned output,
                          unsigned tile, unsigned column) {
  using namespace packed;
  if (!reads_tile(r, output, tile)) return {};
  if (output < 3) return F128{uint64_t(output == column), 0};
  const bool gf = r[0] != 0;
  const unsigned d = unsigned(r[1]), base = pointer_output(r), pad = padding_output(r);
  if (output < base) {
    const unsigned start = gf ? (output == 4 ? 128 : output == 7 ? 192 :
        output == 6 || output == 9 ? 64 : 0) : (output == 7 ? 191 : 64 * (output - 3));
    const unsigned bit = column - start;
    if (bit >= 64) return {};
    return lut[(bit / 8) * 256 + (1u << (bit & 7))];
  }
  if (output < pad) {
    const unsigned j = (output - base) % d;
    const auto* chunk = chunks(r) + 3 * j;
    const unsigned bit = column - unsigned(chunk[2]);
    if (bit >= (1u << chunk[1])) return {};
    const unsigned table = output >= pad - d ? 1 : output >= base + d ? 2 : 0;
    return lut[entry(j, bit / 4, 1u << (bit & 3)) + table];
  }
  if (output == pad) {
    for (unsigned j = 0; j < d; ++j)
      if (column == chunks(r)[3 * j + 2]) return lut[Padding + j];
    return {};
  }
  const unsigned index = output - pad - 1;
  const unsigned bit = column - (gf ? (index == 1 ? 128 : 0) : 64 * index);
  if (bit >= (gf ? 128u : 64u)) return {};
  return bit < 64 ? F128{U(1) << bit, 0} : F128{0, U(1) << (bit - 64)};
}

}  // namespace bjc_projection
#undef BJC_PACKED_FN
