// Included inside namespace bjk. Each tile covers 256 instances of one segment.
#pragma once

#ifdef __CUDACC__
#define BJK_WALK __device__ __forceinline__
#else
#define BJK_WALK inline
#endif

// Four neighboring threads own one aligned 32-byte sector. Both halves
// of a 512-instance group are consecutive CTAs and never share a word.
constexpr uint32_t WALK_WORDS = 4;
constexpr uint32_t WALK_THREADS = 64 * WALK_WORDS;
constexpr uint32_t WALK_TILES = WORDS / WALK_WORDS;
static_assert(WORDS % WALK_WORDS == 0);

// Single inverse steps gather rho/pi straight into registers. Longer
// traversals exchange lanes 1..24 between rounds. Lane zero stays put.
template <bool SingleInverse>
struct WalkTile {
  uint64_t plane[SingleInverse ? 10 : LANES - 1][WALK_THREADS];
};
static_assert(sizeof(WalkTile<false>) == 48 * 1024);
static_assert(sizeof(WalkTile<true>) == 20 * 1024);

// A thread keeps the 25 lanes at one bit position across parity exchanges.
// The host driver runs the same phases in lockstep over all positions.
struct WalkSlices {
#ifdef __CUDACC__
  uint64_t lanes[LANES];
#else
  uint64_t lanes[WALK_THREADS][LANES];
#endif

  template <typename Work>
  BJK_WALK void each(Work work) {
#ifdef __CUDACC__
    work(threadIdx.x, lanes);
    __syncthreads();
#else
    for (uint32_t t = 0; t < WALK_THREADS; ++t) work(t, lanes[t]);
#endif
  }
};

template <bool Reverse>
BJK_WALK void sliced_chi_iota(uint64_t* a, uint32_t z, uint32_t round) {
  const uint64_t iota = uint64_t(0) - ((round_constant(round) >> z) & 1);
  if (Reverse) a[0] ^= iota;
#pragma unroll
  for (uint32_t row = 0; row < LANES; row += 5) {
    uint64_t b[5];
#pragma unroll
    for (uint32_t x = 0; x < 5; ++x) b[x] = a[row + x];
#pragma unroll
    for (uint32_t x = 0; x < 5; ++x) {
      uint64_t c = b[(x + 2) % 5];
      if (Reverse) c ^= ~b[(x + 3) % 5] & b[(x + 4) % 5];
      a[row + x] ^= ~b[(x + 1) % 5] & c;
    }
  }
  if (!Reverse) a[0] ^= iota;
}

BJK_WALK uint64_t column_parity(const uint64_t* a, uint32_t x) {
  return a[x] ^ a[x + 5] ^ a[x + 10] ^ a[x + 15] ^ a[x + 20];
}

// Theta maps column parities by T = 1 + L + ZR (L, R shift columns, Z rotates
// one bit). In characteristic two T^(2^k) just scales the shifts. Since Z^64 = 1
// and L^5 = 1, T^64 T^128 = (1 + L + R)(1 + L^2 + R^2) = 1. Compute T^63
// here and apply the final T^128 locally at each bit position.
template <bool SingleInverse>
BJK_WALK void inverse_parities(WalkSlices& slices, WalkTile<SingleInverse>& tile) {
#ifdef __CUDACC__
#pragma unroll
#endif
  for (uint32_t k = 0; k < 6; ++k) {
    const uint32_t d = 1u << k;
    slices.each([&](uint32_t t, uint64_t*) {
      const auto* p = tile.plane + 5 * (k % 2);
      auto* q = tile.plane + 5 * (1 - k % 2);
      const uint32_t prev = (t + WALK_THREADS - d * WALK_WORDS) % WALK_THREADS;
#pragma unroll
      for (uint32_t x = 0; x < 5; ++x)
        q[x][t] = p[x][t] ^ p[(x + 5 - d % 5) % 5][t] ^ p[(x + d) % 5][prev];
    });
  }
}

BJK_WALK uint32_t rotated_thread(uint32_t t, uint32_t lane) {
  return (t + WALK_WORDS * rho_offset(lane)) % WALK_THREADS;
}

template <bool Reverse, bool SingleInverse>
BJK_WALK void walk_steps(const WalkLaunch& l, WalkTile<SingleInverse>& tile, uint32_t block) {
  static_assert(!SingleInverse || Reverse);
  const uint32_t task = block / WALK_TILES;
  const uint32_t base = (task / l.extent.groups.stored) * l.extent.depth;
  auto* words = slice(l.extent, task) + (block % WALK_TILES) * WALK_WORDS;
  WalkSlices slices;
  // The first parity barrier retires every input read before in-place writes.
  const uint32_t steps = SingleInverse ? 1 : (Reverse ? l.from - l.to : l.to - l.from);
  for (uint32_t step = 0; step < steps; ++step) {
    const uint32_t round = Reverse ? l.from - 1 - step : l.from + step;
    slices.each([&](uint32_t t, uint64_t* a) {
      const uint32_t z = t / WALK_WORDS;
      if (step == 0) {
#pragma unroll
        for (uint32_t lane = 0; lane < LANES; ++lane) {
          const uint32_t src = Reverse ? pi_lane(lane) : lane;
          const uint32_t bit = Reverse ? (z + rho_offset(lane)) % 64 : z;
          a[lane] = words[(64 * src + bit) * WORDS + t % WALK_WORDS];
        }
      }
      if (!Reverse && round != 0) sliced_chi_iota<false>(a, z, base + round);
#pragma unroll
      for (uint32_t x = 0; x < 5; ++x) tile.plane[x][t] = column_parity(a, x);
    });
    if constexpr (Reverse) inverse_parities(slices, tile);
    slices.each([&](uint32_t t, uint64_t* a) {
      const auto& p = tile.plane;
      const uint32_t prev = (t + WALK_THREADS - WALK_WORDS) % WALK_THREADS;
#pragma unroll
      for (uint32_t x = 0; x < 5; ++x) {
        const uint64_t delta = Reverse
            ? column_parity(a, x) ^ p[x][t] ^ p[(x + 2) % 5][t] ^ p[(x + 3) % 5][t]
            : p[(x + 4) % 5][t] ^ p[(x + 1) % 5][prev];
#pragma unroll
        for (uint32_t y = 0; y < 5; ++y) a[x + 5 * y] ^= delta;
      }
      // Position zero is the committed input, before the first linear map.
      if (Reverse && round != 0) sliced_chi_iota<true>(a, t / WALK_WORDS, base + round);
    });
    if constexpr (!SingleInverse) {
      if (step + 1 == steps) break;
      slices.each([&](uint32_t t, uint64_t* a) {
#pragma unroll
        for (uint32_t lane = 1; lane < LANES; ++lane)
          tile.plane[lane - 1][t] = Reverse ? a[pi_lane(lane)] : a[lane];
      });
      slices.each([&](uint32_t t, uint64_t* a) {
#pragma unroll
        for (uint32_t lane = 1; lane < LANES; ++lane) {
          const uint32_t src = Reverse ? rotated_thread(t, lane)
                                       : (t + WALK_THREADS - WALK_WORDS * rho_offset(lane)) % WALK_THREADS;
          a[Reverse ? lane : pi_lane(lane)] = tile.plane[lane - 1][src];
        }
      });
    }
  }
  slices.each([&](uint32_t t, uint64_t* a) {
#pragma unroll
    for (uint32_t lane = 0; lane < LANES; ++lane) {
      const uint32_t dst = Reverse ? lane : pi_lane(lane);
      const uint32_t bit = (Reverse ? t : rotated_thread(t, lane)) / WALK_WORDS;
      words[(64 * dst + bit) * WORDS + t % WALK_WORDS] = a[lane];
    }
  });
}

template <bool SingleInverse>
BJK_WALK void walk_tile(const WalkLaunch& l, WalkTile<SingleInverse>& tile, uint32_t block) {
  if constexpr (SingleInverse) {
    walk_steps<true>(l, tile, block);
  } else if (l.from < l.to) {
    walk_steps<false>(l, tile, block);
  } else if (l.from > l.to) {
    walk_steps<true>(l, tile, block);
  }
}

#ifdef __CUDACC__
template <bool SingleInverse>
__global__ void __launch_bounds__(WALK_THREADS, 2) walk_kernel(WalkLaunch l, const uint32_t* error) {
  if (error && *error) return;
  __shared__ WalkTile<SingleInverse> tile;
  walk_tile(l, tile, blockIdx.x);
}

inline cudaError_t launch_walk_tiles(const WalkLaunch& l, const uint32_t* error, cudaStream_t s) {
  const uint32_t blocks = l.extent.groups.stored * l.extent.segments * WALK_TILES;
  if (l.from == l.to + 1)
    walk_kernel<true><<<blocks, WALK_THREADS, 0, s>>>(l, error);
  else
    walk_kernel<false><<<blocks, WALK_THREADS, 0, s>>>(l, error);
  return cudaGetLastError();
}
#else
inline void host_walk(const WalkLaunch& l) {
  WalkTile<false> multi;
  WalkTile<true> single;
  for (uint32_t b = 0; b < l.extent.groups.stored * l.extent.segments * WALK_TILES; ++b) {
    if (l.from == l.to + 1) walk_tile(l, single, b);
    else walk_tile(l, multi, b);
  }
}
#endif

#undef BJK_WALK
