#include "launch.cuh"

namespace bjg {

// AdviceRound in src/device/ffi.rs.
struct AdviceRound {
  const uint64_t* packed;
  const F128* factors;
  const F128* source;
  F128* target;
  const F128* challenge;
  F128* first;
  uint64_t words, full_words, mask;
  uint32_t split, low_bits;
};
static_assert(sizeof(AdviceRound) == 80);

struct Polynomials {
  F128 weight, word, partial_weight, partial_word;
};

template <bool Partial>
__device__ Polynomials packed_at(const AdviceRound& a, uint64_t index, F128Mul mul) {
  Polynomials values = {};
  const uint64_t low = 1ull << a.split;
  const auto* extra = a.factors + low + (1ull << (a.low_bits - a.split));
  const auto* lift = extra + 1;
  if (index < a.full_words) {
    values.weight = mul(a.factors[index & (low - 1)], a.factors[low + (index >> a.split)]);
  }
  const uint64_t word = a.packed[index];
#pragma unroll
  for (unsigned byte = 0; byte < 8; ++byte) {
    const unsigned value = (word >> (8 * byte)) & 255;
    values.word = f128_add(values.word, lift[256 * byte + value]);
    if constexpr (Partial) {
      const unsigned masked = value & ((a.mask >> (8 * byte)) & 255);
      values.partial_word = f128_add(values.partial_word, lift[256 * byte + masked]);
    }
  }
  if constexpr (Partial) {
    if (index == a.full_words) values.partial_weight = *extra;
  }
  return values;
}

template <bool Partial>
__device__ Polynomials dense_at(const AdviceRound& a, uint64_t index) {
  if constexpr (Partial) {
    const auto* p = a.source + 4 * index;
    return {p[0], p[1], p[2], p[3]};
  } else {
    const auto* p = a.source + 2 * index;
    return {p[0], p[1], {}, {}};
  }
}

template <bool Partial>
__device__ void store(const AdviceRound& a, uint64_t i, Polynomials p) {
  constexpr unsigned width = Partial ? 4 : 2;
  auto* at = a.target + width * i;
  at[0] = p.weight;
  at[1] = p.word;
  if constexpr (Partial) {
    at[2] = p.partial_weight;
    at[3] = p.partial_word;
  }
}

__device__ F128 bind(F128 a, F128 b, F128 r, F128Mul mul) {
  return f128_add(a, mul(r, f128_add(a, b)));
}

template <bool Partial>
__device__ Polynomials bind(Polynomials a, Polynomials b, F128 r, F128Mul mul) {
  Polynomials result = {bind(a.weight, b.weight, r, mul), bind(a.word, b.word, r, mul), {}, {}};
  if constexpr (Partial) {
    result.partial_weight = bind(a.partial_weight, b.partial_weight, r, mul);
    result.partial_word = bind(a.partial_word, b.partial_word, r, mul);
  }
  return result;
}

__device__ void product(F128Accumulator (&terms)[3], F128 a, F128 b, F128 c, F128 d,
                        F128Mul mul) {
  terms[0].add(a, c, mul.zero);
  terms[1].add(b, d, mul.zero);
  terms[2].add(f128_add(a, b), f128_add(c, d), mul.zero);
}

template <bool Partial, bool Packed, bool Bind>
__global__ void advice_round(AdviceRound a, F128* out, Scratch scratch, F128Mul mul) {
  F128Accumulator terms[3];
  if constexpr (Bind) {
    const F128 r = *a.challenge;
    for (uint64_t i = global_thread(); i < a.words / 4; i += grid_stride()) {
      Polynomials x[4];
#pragma unroll
      for (unsigned k = 0; k < 4; ++k) {
        if constexpr (Packed) x[k] = packed_at<Partial>(a, 4 * i + k, mul);
        else x[k] = dense_at<Partial>(a, 4 * i + k);
      }
      const Polynomials low = bind<Partial>(x[0], x[1], r, mul);
      const Polynomials high = bind<Partial>(x[2], x[3], r, mul);
      store<Partial>(a, 2 * i, low);
      store<Partial>(a, 2 * i + 1, high);
      product(terms, low.weight, high.weight, low.word, high.word, mul);
      if constexpr (Partial) {
        product(terms, low.partial_weight, high.partial_weight, low.partial_word, high.partial_word, mul);
      }
    }
  } else {
    for (uint64_t i = global_thread(); i < a.words / 2; i += grid_stride()) {
      const Polynomials low = packed_at<Partial>(a, 2 * i, mul);
      const Polynomials high = packed_at<Partial>(a, 2 * i + 1, mul);
      product(terms, low.weight, high.weight, low.word, high.word, mul);
      if constexpr (Partial) {
        product(terms, low.partial_weight, high.partial_weight, low.partial_word, high.partial_word, mul);
      }
    }
  }
  F128 sums[3] = {terms[0].reduce(), terms[1].reduce(), terms[2].reduce()};
  if (!grid_xor(sums, scratch)) return;
  F128* wire = out;
  const F128 endpoints = f128_add(sums[0], sums[1]);
  if constexpr (!Bind) {
    *out = endpoints;
    wire = a.first;
  }
  wire[0] = sums[0];
  wire[1] = sums[2];
  wire[2] = f128_add(endpoints, sums[2]);
}

template <bool Partial>
void launch_advice(AdviceRound a, F128* out, Scratch scratch, uint64_t partials, cudaStream_t s) {
  if (a.challenge == nullptr) {
    advice_round<Partial, true, false><<<reduction_grid(a.words / 2, partials, 3), kBlockThreads, 0, s>>>(
        a, out, scratch, multiplier());
  } else {
    const unsigned blocks = reduction_grid(a.words / 4, partials, 3);
    if (a.source == nullptr) {
      advice_round<Partial, true, true><<<blocks, kBlockThreads, 0, s>>>(a, out, scratch, multiplier());
    } else {
      advice_round<Partial, false, true><<<blocks, kBlockThreads, 0, s>>>(a, out, scratch, multiplier());
    }
  }
}

struct AdviceFactorArgs {
  const F128* address;
  const F128* bit;
  F128* out;
  uint64_t start_word;
  uint64_t full_words;
  uint32_t address_bits;
  uint32_t low_bits;
  uint32_t split;
  uint32_t has_partial;
};
static_assert(sizeof(AdviceFactorArgs) == 56);

__device__ F128 eq_at_index(const F128* point, uint32_t vars, uint64_t index, F128Mul mul) {
  F128 acc = {1, 0};
  for (uint32_t i = 0; i < vars; ++i) {
    const F128 c = point[i];
    const F128 factor = ((index >> i) & 1ull) ? c : f128_add(F128{1, 0}, c);
    acc = mul(acc, factor);
  }
  return acc;
}

__global__ void advice_factors(AdviceFactorArgs a, F128Mul mul) {
  const uint64_t left_len = 1ull << a.split;
  const uint64_t right_len = 1ull << (a.low_bits - a.split);
  const uint64_t total = left_len + right_len + 1 + 8 * 256;
  const uint32_t high_vars = a.address_bits - a.low_bits;
  const F128 high = eq_at_index(a.address + a.low_bits, high_vars, a.start_word >> a.low_bits, mul);
  for (uint64_t idx = global_thread(); idx < total; idx += grid_stride()) {
    if (idx < left_len) {
      a.out[idx] = eq_at_index(a.address, a.split, idx, mul);
    } else if (idx < left_len + right_len) {
      const uint64_t r = idx - left_len;
      a.out[idx] = mul(eq_at_index(a.address + a.split, a.low_bits - a.split, r, mul), high);
    } else if (idx == left_len + right_len) {
      a.out[idx] = a.has_partial
                       ? eq_at_index(a.address, a.address_bits, a.start_word + a.full_words, mul)
                       : F128{0, 0};
    } else {
      const uint64_t lift_idx = idx - (left_len + right_len + 1);
      const unsigned byte = unsigned(lift_idx >> 8);
      const unsigned value = unsigned(lift_idx & 255u);
      F128 sum = {0, 0};
#pragma unroll
      for (unsigned b = 0; b < 8; ++b) {
        if ((value >> b) & 1u) {
          sum = f128_add(sum, eq_at_index(a.bit, 6, 8 * byte + b, mul));
        }
      }
      a.out[idx] = sum;
    }
  }
}

__global__ void advice_first(const F128* first, F128* out) {
  out[0] = first[0];
  out[1] = first[1];
  out[2] = first[2];
}

}  // namespace bjg

using namespace bjg;

extern "C" int bjg_advice_factors(const AdviceFactorArgs* args, void* stream) {
  if (args == nullptr) return cudaErrorInvalidValue;
  const AdviceFactorArgs a = *args;
  if (a.address == nullptr || a.bit == nullptr || a.out == nullptr ||
      a.address_bits > 64 || a.low_bits > a.address_bits || a.split > a.low_bits ||
      a.low_bits > 22) {
    return cudaErrorInvalidValue;
  }
  const uint64_t total = (1ull << a.split) + (1ull << (a.low_bits - a.split)) + 1 + 8 * 256;
  advice_factors<<<grid_for(total), kBlockThreads, 0, cudaStream_t(stream)>>>(a, multiplier());
  return cudaGetLastError();
}

extern "C" int bjg_advice_round(const AdviceRound* args, void* out, void* base, uint64_t partials,
                                void* stream) {
  const AdviceRound a = *args;
  const Scratch scratch = scratch_at(base, partials);
  auto* result = static_cast<F128*>(out);
  const auto s = cudaStream_t(stream);
  if (a.mask != 0) launch_advice<true>(a, result, scratch, partials, s);
  else launch_advice<false>(a, result, scratch, partials, s);
  return cudaGetLastError();
}

extern "C" int bjg_advice_first(const void* first, void* out, void* stream) {
  advice_first<<<1, 1, 0, cudaStream_t(stream)>>>(static_cast<const F128*>(first), static_cast<F128*>(out));
  return cudaGetLastError();
}
