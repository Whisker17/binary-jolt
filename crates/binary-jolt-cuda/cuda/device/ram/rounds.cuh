struct PortProject {
  PortHistory history;
  const uint32_t *rules, *occurrences, *writers;
  const F128 *reads, *deltas, *q;
  F128* address;
};

struct PortRound {
  PortHistory history;
  const uint32_t* rules;
  F128* shares;
  const F128 *challenge, *coefficient, *point, *scratch, *params, *values;
  F128* out;
  const F128* suffix;
  uint64_t low_offset, high_offset;
  uint32_t low_bits, high_bits;
  uint32_t round, log_t, families, value;
};

static_assert(sizeof(PortProject) == 88);
static_assert(sizeof(PortRound) == 152);

// One group per occupied cycle. All reads observe the pre-cycle value.
__device__ void project_groups(const PortProject& a, const RamPointArgs& point, const F128Mul& mul) {
  if (a.history.failed()) {
    for (uint64_t i=global_thread();i<=5*a.history.count;i+=grid_stride()) a.history.groups[i]={};
    return;
  }
  for (uint64_t i = global_thread(); i < a.history.count; i += grid_stride()) {
    const auto* d = a.history.directory + 4 * i;
    F128 read{}, write{};
    for (unsigned j = d[1]; j < d[5]; ++j) {
      const unsigned address = a.occurrences[2ull * j + 1];
      read = add(read, mul(a.reads[j], point_weight(mul, point.table, point.lo_bits, point.bits, address)));
    }
    for (unsigned j = d[2]; j < d[6]; ++j) {
      const unsigned address = a.occurrences[2ull * a.writers[j] + 1];
      write = add(write, mul(a.deltas[j], point_weight(mul, point.table, point.lo_bits, point.bits, address)));
    }
    F128* g = a.history.groups + 5 * i;
    g[0] = read;
    g[1] = write;
    if (!i) {
      F128 protect{};
      if (a.q) {
        protect = *point.pw;
        for (unsigned k = 0; k < point.bits; ++k)
          protect = mul(protect, add(F128{1, 0}, add(*point.draws[k], a.q[k])));
      }
      a.history.groups[5 * a.history.count] = protect;
    }
  }
}

__global__ void port_project(PortProject a, RamPointArgs point, F128Mul mul) {
  project_groups(a, point, mul);
}

// A single nonzero row contributes v (1+X) or v X. The other factor
// has endpoints low and high. No dense port column is needed after binding.
__device__ void port_product(const F128Mul& mul, F128 (&sums)[3], bool upper,
                             F128 v, F128 low, F128 high) {
  const F128 lo = mul(v, low), hi = mul(v, high);
  if (!upper) sums[0] = add(sums[0], lo);
  sums[1] = add(sums[1], upper ? lo : hi);
  sums[2] = add(sums[2], add(lo, hi));
}

__device__ void port_terms(const PortRound& a, const F128Mul& mul, F128 (&sums)[3]) {
  const bool terminal = a.round == a.log_t;
  for (uint64_t i = global_thread(); i < a.history.count; i += grid_stride()) {
    const auto* d = a.history.directory + 4 * i;
    if (a.value && d[2] == d[6]) continue;
    const uint64_t cycle = d[0];
    F128* g = a.history.groups + 5 * i;
    F128 prefix{1, 0};
    if (a.round) {
      const auto previous = (cycle >> (a.round - 1)) & 1;
      prefix = mul(g[2], add(*a.challenge, F128{1 ^ previous, 0}));
    }
    g[2] = prefix;
    const F128 w = mul(g[1], prefix);
    if (terminal) {
      const unsigned slot = a.rules[8ull * d[3] + 1];
      if (slot >= a.families) __trap();
      if (!a.value) port_add(a.shares + slot, mul(g[0], prefix));
      port_add(a.shares + a.families + slot, w);
      continue;
    }
    const bool upper = (cycle >> a.round) & 1;
    const auto* state = a.scratch + kState;
    const F128 tau = a.point[a.round];
    const uint64_t key = cycle >> (a.round + 1);
    const uint64_t lo = a.low_offset + (key & ((1ull << a.low_bits) - 1));
    const uint64_t hi = a.high_offset + (key >> a.low_bits);
    const F128 e_hi = a.suffix[hi];
    const F128 eq = mul(e_hi, a.suffix[lo]);
    if (a.value) {
      const F128 lt = add(a.suffix[hi + (1ull << a.high_bits)],
                          mul(e_hi, a.suffix[lo + (1ull << a.low_bits)]));
      const F128 scale = mul(a.params[0], eq);
      const F128 constant = add(a.params[1], mul(a.params[0], lt));
      const F128 alpha = state[kAlpha];
      const F128 low = add(constant, mul(scale, add(tau, mul(alpha, add(F128{1, 0}, tau)))));
      const F128 high = add(constant, mul(scale, mul(alpha, tau)));
      port_product(mul, sums, upper, w, low, high);
    } else {
      const auto* z = a.round ? a.values + 2 * (cycle >> (a.round + 1)) : g + 3;
      port_product(mul, sums, upper, mul(g[0], prefix), z[0], z[1]);
      const F128 protect = a.history.groups[5 * a.history.count];
      const F128 scale = mul(mul(w, protect), mul(state[kScalar], eq));
      port_product(mul, sums, upper, scale, add(F128{1, 0}, tau), tau);
    }
  }
}

__global__ void port_round(PortRound a, F128Mul mul) {
  if (a.history.failed()) return;
  F128 sums[3] = {};
  port_terms(a, mul, sums);
  if (a.round == a.log_t) return;
  block_reduce<3>(sums);
  if (threadIdx.x == 0) {
    const F128 c = *a.coefficient;
    port_add(a.out, mul(c, sums[0]));
    port_add(a.out + 1, mul(c, sums[2]));
    port_add(a.out + (a.value ? 4 : 3), mul(c, sums[1]));
  }
}

extern "C" int bjg_ram_ports_project(const PortProject* a, const RamPointArgs* point, void* stream) {
  port_project<<<grid_for(a->history.count), kBlockThreads, 0, cudaStream_t(stream)>>>(*a, *point, multiplier());
  return cudaGetLastError();
}

extern "C" int bjg_ram_ports_round(const PortRound* a, void* stream) {
  const auto s = cudaStream_t(stream);
  if (a->round == a->log_t) {
    const auto err = cudaMemsetAsync(a->shares, 0, 2 * a->families * sizeof(F128), s);
    if (err != cudaSuccess) return err;
  }
  port_round<<<grid_for(a->history.count), kBlockThreads, 0, s>>>(*a, multiplier());
  return cudaGetLastError();
}

struct ValueHalf {
  uint32_t offset, start, bits;
};

struct ValueSetupArgs {
  const F128 *cycle, *address;
  F128 *suffix, *register_lt, *weights;
  ValueHalf halves[kMaxPointBits + 1][2];
  uint32_t rounds, address_bits;
};
static_assert(sizeof(ValueSetupArgs) == 840);

struct ReadTerminal {
  const uint64_t* stamp;
  uint64_t invocation, cursor;
  __device__ bool ready() const {
    return stamp && stamp[0]==invocation && stamp[1]==cursor;
  }
};

// One block owns both children of every entry in its half. The barrier
// publishes each level before its entries become the next level's parents.
__device__ void expand_eq(const F128Mul& mul, const F128* point, unsigned bits, F128* eq, F128* lt) {
  if (!threadIdx.x) {
    eq[0] = {1, 0};
    if (lt) lt[0] = {};
  }
  __syncthreads();
  for (unsigned bit = 0; bit < bits; ++bit) {
    const unsigned width = 1u << bit;
    const F128 r = point[bit];
    for (unsigned i = threadIdx.x; i < width; i += blockDim.x) {
      const F128 parent = eq[i], hi = mul(parent, r);
      eq[i] = add(parent, hi);
      eq[width + i] = hi;
      if (lt) {
        const F128 less = lt[i], upper = mul(less, r);
        lt[i] = add(r, add(less, upper));
        lt[width + i] = upper;
      }
    }
    __syncthreads();
  }
}

__global__ void ram_value_setup(const __grid_constant__ ValueSetupArgs a, F128Mul mul,
                                const unsigned* fault, ReadTerminal read) {
  if (fault && (*fault || !read.ready())) return;
  const unsigned round = blockIdx.x >> 1;
  const bool cycle = round < a.rounds;
  const ValueHalf half = a.halves[round][blockIdx.x & 1];
  const F128* point = (cycle ? a.cycle : a.address) + half.start;
  F128* eq = (cycle ? a.suffix : a.weights) + half.offset;
  const unsigned entries = 1u << half.bits;
  F128* lt = cycle ? eq + entries : nullptr;
  expand_eq(mul, point, half.bits, eq, lt);
  if (cycle) {
    for (unsigned i = threadIdx.x; i < entries; i += blockDim.x) {
      a.register_lt[half.offset + 2 * i] = lt[i];
      a.register_lt[half.offset + 2 * i + 1] = eq[i];
    }
  }
}

static int launch_value_setup(const ValueSetupArgs* a, void* stream, const unsigned* fault, ReadTerminal read) {
  if (!a || !a->cycle || !a->address || !a->suffix || !a->register_lt || !a->weights ||
      !a->rounds || a->rounds > kMaxPointBits || !a->address_bits || a->address_bits > kMaxPointBits)
    return cudaErrorInvalidValue;
  ram_value_setup<<<2 * (a->rounds + 1), kBlockThreads, 0, cudaStream_t(stream)>>>(*a, multiplier(), fault, read);
  return cudaGetLastError();
}

extern "C" int bjg_ram_value_setup(const ValueSetupArgs* a, void* stream) {
  return launch_value_setup(a,stream,nullptr,{});
}
