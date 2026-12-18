// Cooperative forms of the hosted RAM producers. The interpreter supplies
// the only draws and applies the member weights after the block reductions.
namespace memory_joint {

struct Window {
  uint32_t lo, a, hi, b;
};

struct FoldPlan {
  Window cycle[26], output[25];
  uint32_t bank_a;
  ValueHalf halves[kMaxPointBits + 1][2];
  uint32_t cycle_fields, output_fields, value_fields, point_fields;

  __device__ bool writes_a(unsigned round) const { return (bank_a >> round) & 1; }
  __device__ Window value(unsigned round) const {
    const auto& h = halves[round];
    return {h[0].offset, h[0].bits, h[1].offset, h[1].bits};
  }
  static __host__ __device__ bool covers(const Window* windows, unsigned rounds, unsigned fields) {
    unsigned next = 0;
    for (unsigned j = 0; j < rounds; ++j) {
      const auto& w = windows[j];
      if (w.a > 13 || w.b > 13 || w.a + w.b != rounds - j - 1 ||
          w.lo != next || w.hi != next + (1u << w.a)) return false;
      next = w.hi + (1u << w.b);
    }
    return next == fields;
  }
  __host__ __device__ bool valid(unsigned bits, unsigned log_t) const {
    if (!bits || bits > 25 || !log_t || log_t > 26 ||
        !covers(cycle, log_t, cycle_fields) || !covers(output, bits, output_fields)) return false;
    unsigned next = 0;
    for (unsigned j = 0; j <= log_t; ++j) {
      const bool point = j == log_t;
      if (point) {
        if (next != value_fields) return false;
        next = 0;
      }
      unsigned start = point ? 0 : j + 1;
      for (const auto& half : halves[j]) {
        if (half.start != start || half.offset != next || half.bits > 13) return false;
        start += half.bits;
        next += (point ? 1u : 2u) << half.bits;
      }
      if (start != (point ? bits : log_t)) return false;
    }
    return next == point_fields;
  }
};
static_assert(sizeof(FoldPlan) == 1628);

__device__ void pair_suffix(F128* fields, const F128* point, unsigned rounds,
                            const Window* windows, const F128Mul& mul) {
  for (unsigned part = blockIdx.x; part < 2 * rounds; part += gridDim.x) {
    const unsigned round = part / 2;
    const auto& w = windows[round];
    const bool high = part & 1;
    F128* eq = fields + (high ? w.hi : w.lo);
    const unsigned start = round + 1 + (high ? w.a : 0);
    const unsigned bits = high ? w.b : w.a;
    expand_eq(mul, point + start, bits, eq, nullptr);
  }
}

template<class Args>
__device__ void select_bank(Args& args, unsigned round, unsigned rounds, bool writes_a) {
  args.pairs = 1ull << (rounds - round - 1);
  args.round = round;
  args.mode = round < 2 ? round : kFused;
  args.write = round == 1 || rounds == 1;
  if (round > 2 && writes_a) {
    for (unsigned i = 0; i < sizeof(args.a) / sizeof(*args.a); ++i) {
      auto* temp = args.a[i];
      args.a[i] = args.b[i];
      args.b[i] = temp;
    }
  }
}

template<class Args>
__device__ F128 final_column(const Args& args, unsigned column, bool writes_a,
                             const F128Mul& mul) {
  const auto* bank = writes_a ? args.a[column] : args.b[column];
  return bjg::bind(mul, bank[0], bank[1], args.scratch[kPartials]);
}

struct RamProviders {
  FoldPlan folds;
  uint64_t generation, invocation;
  uint64_t* progress;
  RamPairArgs cycle, output;
  RamValueArgs value;
  PortProject project;
  F128 *shares, *outputs;
  unsigned bits, log_t, families;
  const F128 *initial, *lift, *ranges, *gamma;
  uint64_t initial_count;
  unsigned dense, range_count;
  F128 *address_table, *cycle_suffix, *output_suffix, *value_suffix, *register_lt, *weights;
  F128Mul mul;

  template<class Grid, class Interpreter>
  __device__ bool ready(Grid grid, Interpreter& schedule) const {
    if (!global_thread() && project.history.failed()) schedule.reject();
    grid.sync();
    return schedule.ok();
  }

  // One partial per block in the existing scratch span, then one CTA
  // publishes the initial value or the Output correction.
  template<class Grid>
  __device__ void words(Grid grid, F128* scratch, bool io, bool active) const {
    if (active) {
      RamWordsArgs args{};
      args.words = io ? output.source.extra : initial;
      args.weights = lift;
      args.table = address_table;
      args.count = io ? output.source.end - output.source.start : initial_count;
      args.start = io ? output.source.start : 0;
      args.dense = io || dense;
      args.point_lo = folds.halves[log_t][0].bits;
      args.point_bits = bits;
      F128 v[1] = {word_sum(args, mul)};
      block_reduce<1>(v);
      if (!threadIdx.x) scratch[blockIdx.x] = v[0];
    }
    grid.sync();
    if (active && !blockIdx.x) {
      F128 v[1] = {};
      for (unsigned i = threadIdx.x; i < gridDim.x; i += blockDim.x)
        v[0] = add(v[0], scratch[i]);
      block_reduce<1>(v);
      if (!threadIdx.x) scratch[kState + kBase] = v[0];
    }
    grid.sync();
  }

  template<class Grid, class Interpreter>
  __device__ void cycles(Grid grid, Interpreter& schedule) const {
    const bool active = ready(grid, schedule);
    RamPointArgs point{};
    point.bits = bits;
    point.lo_bits = folds.halves[log_t][0].bits;
    point.table = address_table;
    point.ranges = ranges;
    point.range_count = range_count;
    point.gamma = gamma;
    point.pw = cycle.scratch + kState + kPw;
    for (unsigned j = 0; j < bits; ++j) point.draws[j] = project.address + j;
    if (active) {
      prepare_point(point, mul);
      pair_suffix(cycle_suffix, cycle.point, log_t, folds.cycle, mul);
    }
    grid.sync();
    if (active && project.history.count) project_groups(project, point, mul);
    grid.sync();
    words(grid, cycle.scratch, false, active);
    RamChunkArgs chunks{};
    chunks.source = cycle.source;
    chunks.source.weights = address_table;
    chunks.source.ports = project.history;
    chunks.chunks = (cycle.source.entries + kChunk - 1) / kChunk;
    chunks.scratch = cycle.scratch;
    if (active) chunk_sums(chunks, mul);
    grid.sync();
    if (active && !blockIdx.x) chunk_scan(chunks);
    grid.sync();
  }

  __device__ PortRound correction(unsigned round) const {
    PortRound a{};
    a.history = project.history;
    a.rules = project.rules;
    a.shares = shares;
    a.families = families;
    a.round = round;
    a.log_t = log_t;
    a.value = value.trace != nullptr;
    a.scratch = a.value ? value.scratch : cycle.scratch;
    a.challenge = a.scratch + kPartials;
    a.point = a.value ? value.point : cycle.point;
    a.suffix = a.value ? value_suffix : cycle_suffix;
    a.params = value.params;
    return a;
  }

  template<class Grid, class Interpreter>
  __device__ void scan(Grid grid, unsigned provider, unsigned local, F128* partials,
                       Interpreter& schedule) const {
    const bool active = ready(grid, schedule);
    const bool io = provider == 3, val = value.trace != nullptr;
    const unsigned round = io || val ? local : local - bits;
    const unsigned rounds = io ? bits : log_t;
    const Window w = io ? folds.output[round] : val ? folds.value(round) : folds.cycle[round];
    auto* scratch = io ? output.scratch : val ? value.scratch : cycle.scratch;
    auto* state = scratch + kState;
    if (!round) {
      if (active && !global_thread()) {
        state[kScalar] = state[kBeta] = {1, 0};
        state[kAlpha] = {};
        scratch[kPartials] = {};
      }
      if (active && io) pair_suffix(output_suffix, output.point, bits, folds.output, mul);
      grid.sync();
    }
    F128 wire[5] = {};
    const F128* values = nullptr;
    if (active) {
      const F128 previous = scratch[kPartials];
      if (val) {
        auto args = value;
        select_bank(args, round, rounds, folds.writes_a(round));
        args.ea = w.lo;
        args.eb = w.hi;
        args.la = w.a;
        args.lb = w.b;
        F128 sums[5] = {};
        value_terms(args, mul, previous, state[kAlpha], state[kBeta], sums);
        bjg::wire::stage(wire, sums, 4);
      } else {
        auto args = io ? output : cycle;
        select_bank(args, round, rounds, folds.writes_a(round));
        args.lo_offset = w.lo;
        args.hi_offset = w.hi;
        args.lo_bits = w.a;
        if (io) {
          args.source.weights = lift;
        } else {
          args.source.weights = address_table;
          args.source.ports = project.history;
        }
        F128 v[3];
        pair_terms(args, mul, previous, v);
        pair_wire(mul, v, state[kScalar], args.point[round], wire);
        values = args.mode == kFused ? args.b[1] : args.a[1];
      }
    }
    // The sparse correction reads the newborn Val bank and the two
    // unbound endpoints left on each occupied cycle in the decode round.
    if (!io && project.history.count) {
      grid.sync();
      if (active) {
        auto a = correction(round);
        a.values = values;
        a.low_offset = w.lo;
        a.high_offset = w.hi;
        a.low_bits = w.a;
        a.high_bits = w.b;
        F128 sums[3] = {};
        port_terms(a, mul, sums);
        wire[0] = add(wire[0], sums[0]);
        wire[1] = add(wire[1], sums[2]);
        wire[val ? 4 : 3] = add(wire[val ? 4 : 3], sums[1]);
      }
    }
    block_reduce<5>(wire);
    if (!threadIdx.x)
      for (unsigned k = 0; k < 5; ++k) partials[5 * blockIdx.x + k] = wire[k];
  }

  template<class Grid, class Interpreter>
  __device__ void bind(Grid, unsigned provider, unsigned local, unsigned draw,
                       Interpreter& schedule) const {
    if (global_thread()) return;
    const bool io = provider == 3;
    if (!io && !value.trace && local < bits) {
      // Value setup is already queued, even for a rejected generation.
      project.address[local] = schedule.ok() ? schedule.draw(draw) : F128{};
      return;
    }
    if (!schedule.ok()) return;
    const F128 r = schedule.draw(draw);
    auto* scratch = io ? output.scratch : value.trace ? value.scratch : cycle.scratch;
    auto* state = scratch + kState;
    scratch[kPartials] = r;
    const F128 tau = io ? output.point[local] : value.trace ? value.point[local]
                                                           : cycle.point[local - bits];
    if (value.trace) value_prefix(mul, r, tau, state[kAlpha], state[kBeta]);
    else state[kScalar] = mul(add(add(F128{1, 0}, tau), r), state[kScalar]);
  }

  template<class Grid, class Interpreter>
  __device__ void terminal(Grid grid, const Member& member, const unsigned*,
                           Interpreter& schedule) const {
    const bool active = ready(grid, schedule);
    auto* dest = outputs + member.output_start;
    if (member.provider == 3) {
      // Output terminates after the same address point as the cycle setup.
      words(grid, output.scratch, true, active);
      if (active && !global_thread())
        *dest = add(final_column(output, 1, folds.writes_a(bits - 1), mul), output.scratch[kState + kBase]);
      return;
    }
    if (active && !global_thread()) {
      if (value.trace) {
        *dest = final_column(value, 0, folds.writes_a(log_t - 1), mul);
      } else {
        dest[0] = final_column(cycle, 0, folds.writes_a(log_t - 1), mul);
        dest[1] = final_column(cycle, 1, folds.writes_a(log_t - 1), mul);
      }
    }
    if (families) {
      if (active && global_thread() < 2 * families) shares[global_thread()] = {};
      grid.sync();
      if (active && project.history.count) {
        F128 unused[3] = {};
        port_terms(correction(log_t), mul, unused);
      }
    }
  }
};

inline ValueSetupArgs value_setup(RamProviders& p, const F128* point, const F128* params) {
  p.value.trace = p.cycle.source.words;
  p.value.inc = p.cycle.source.extra;
  p.value.point = point;
  p.value.params = params;
  ValueSetupArgs a{point, p.project.address, p.value_suffix, p.register_lt, p.weights,
                   {}, p.log_t, p.bits};
  for (unsigned j = 0; j <= p.log_t; ++j)
    for (unsigned i = 0; i < 2; ++i) a.halves[j][i] = p.folds.halves[j][i];
  return a;
}
} // namespace memory_joint
