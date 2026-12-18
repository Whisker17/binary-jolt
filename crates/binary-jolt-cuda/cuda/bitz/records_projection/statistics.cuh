#pragma once

// A cooperative launch seals the projection output after the last CTA finishes.
// The wire node consumes that receipt once.
#ifdef BJC_TREE_HOST
extern "C" void binary_jolt_bitz_query_host(const BitzQueryArgs*);
#endif

#ifndef BJC_TREE_HOST
__device__ __forceinline__ bjc::PrimeWord warp_reduce_prime(bjc::PrimeWord v,
                                                            const bjc::PrimeConstants& p) {
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    bjc::PrimeWord o;
    o.lo = __shfl_down_sync(0xffffffffu, static_cast<unsigned long long>(v.lo), offset);
    o.hi = __shfl_down_sync(0xffffffffu, static_cast<unsigned long long>(v.hi), offset);
    v = bjc::prime_add(v, o, p);
  }
  return v;
}

__device__ __forceinline__ void block_reduce_prime2(
    bjc::PrimeWord (&sum)[2],
    bjc::PrimeWord (&warp_sums)[bjc::REDUCE_WARPS][2],
    const bjc::PrimeConstants& p,
    bjc::PrimeWord* dst) {
  sum[0] = warp_reduce_prime(sum[0], p);
  sum[1] = warp_reduce_prime(sum[1], p);
  const unsigned lane = threadIdx.x & 31;
  const unsigned warp = threadIdx.x >> 5;
  if (!lane) {
    warp_sums[warp][0] = sum[0];
    warp_sums[warp][1] = sum[1];
  }
  __syncthreads();
  if (!warp) {
    bjc::PrimeWord v0 = lane < bjc::REDUCE_WARPS ? warp_sums[lane][0] : bjc::PrimeWord{};
    bjc::PrimeWord v1 = lane < bjc::REDUCE_WARPS ? warp_sums[lane][1] : bjc::PrimeWord{};
    v0 = warp_reduce_prime(v0, p);
    v1 = warp_reduce_prime(v1, p);
    if (!lane) {
      dst[0] = v0;
      dst[1] = v1;
    }
  }
  __syncthreads();
}

struct QueryRectOffsets {
  uint64_t state, cache, column;
};
constexpr unsigned QUERY_RECT_CACHE_CAP = 128;

__device__ __forceinline__ bjc_query::QueryPiece cached_query_piece(
    const BitzQueryArgs& a, uint64_t k, const QueryRectOffsets* cache, unsigned cached_count) {
  if (k < cached_count) {
    const auto* r = bjc_query::rectangle(a, k);
    return {k, r, bjc_query::cls(a, r[0]), cache[k].state, cache[k].cache, cache[k].column};
  }
  return bjc_query::piece(a, k);
}

__device__ __forceinline__ void fill_query_rect_cache(const BitzQueryArgs& a,
                                                      QueryRectOffsets* cache,
                                                      unsigned& cached_count) {
  const unsigned n = a.rectangles < QUERY_RECT_CACHE_CAP
      ? unsigned(a.rectangles) : QUERY_RECT_CACHE_CAP;
  if (!threadIdx.x) {
    uint64_t state_off = 0, col_off = 0;
    for (unsigned k = 0; k < n; ++k) {
      const auto* r = bjc_query::rectangle(a, k);
      const auto* c = bjc_query::cls(a, r[0]);
      const uint64_t width = uint64_t(1) << r[2];
      uint64_t size = 0;
      bjc_recipe::query_bank_words(bjc_query::QueryIndexOps{}, &width, c + 2, &size);
      cache[k] = {state_off, bjc_query::cache_offset(a, r[0]), col_off};
      state_off += size;
      col_off += width;
    }
  }
  cached_count = n;
  __syncthreads();
}
#endif

struct StatisticsSource {
  using U = uint64_t;
  using Word = bjc::PrimeWord;
  BitzCompactArgs outer;
  BitzQueryArgs inner;

  BJC_BATCH bool valid(const bjc_bitz::Arithmetic& front, const bjc_bitz::FqTiles& t) const {
    const auto& p = front.selected.prime;
    const auto& bits = front.input.bits;
    const auto& shape = front.input.shape;
    const auto classes = front.input.catalogue.classes;
    if (!classes || classes > bits.rectangles) return false;
    const auto& w = front.input.workspace;
    const auto& jobs = front.prime_receipt.descriptors;
    const bool first = t.phase == bjc_bitz::Phase::Outer;
    const auto& constants = first ? outer.constants : inner.constants;
    if (!bjc::prime_zero(prime_sub_raw(constants.q,p.q)) ||
        !bjc::prime_zero(prime_sub_raw(constants.r,p.r)) ||
        !bjc::prime_zero(prime_sub_raw(constants.r2,p.r2)) ||
        constants.neg_q_inv != p.neg_q_inv) return false;
    if (!first)
      return inner.p[0] == bits.p[0] && inner.p[10] == bits.p[3] &&
          inner.p[5] == w.rho && inner.p[6] && inner.p[6] == w.weights &&
          inner.p[7] == w.state && inner.p[11] == w.metadata && (!shape.wide || w.metadata) &&
          inner.p[2] == U(jobs.equations) && inner.p[3] == U(jobs.terms) &&
          inner.classes == classes && inner.operation == 5 && bjc_query::slot_valid(inner) && inner.bound == t.index &&
          inner.log_bits == shape.bits && inner.log_slots == shape.slots &&
          inner.p[1] == bits.p[1] && inner.p[4] == bits.p[2] && inner.p[5] && inner.p[7] &&
          inner.p[8] && inner.p[8] == w.query_base && inner.columns == w.columns &&
          inner.max_width && inner.max_width == w.width && inner.max_width <= (U(1) << shape.bits) &&
          bjc_query::scratch(inner) == t.pairs &&
          inner.rectangles == bits.rectangles && inner.tiles && inner.tiles <= 32 &&
          inner.rectangles <= 4095 / inner.tiles && t.count == inner.rectangles*inner.tiles+1;
    const auto* n = outer.n;
    if (outer.p[4] != w.tau || outer.p[7] != w.equality ||
        (t.index ? outer.p[5] != (t.index%2 ? w.odd : w.even) : outer.p[11] != w.forms) ||
        outer.operation != (t.index ? CompactOperation::Round : CompactOperation::FirstRound) ||
        !bjc_compact::slot_valid(outer) || !t.tau || outer.endpoint_one != unsigned(bjc::prime_zero(*t.tau)) ||
        outer.p[0] != bits.p[0] || outer.p[1] != bits.p[1] || outer.p[2] != U(jobs.equations) ||
        outer.p[3] != U(jobs.terms) || !outer.p[4] || !outer.p[7] ||
        outer.p[t.count == 1 ? 9 : 8] != U(t.pairs) ||
        (t.index ? !outer.p[5] : shape.wide && !outer.p[11]) ||
        n[1] != classes || n[2] > jobs.equation_words/15 ||
        n[3] != shape.equations || n[4] != t.index || n[5] != shape.slots ||
        t.index >= shape.slots || n[6] != (U(1) << ((shape.slots-t.index-1)/2)) || n[7] != t.count) return false;
    U tasks;
    return outer_tasks(tasks) && n[0] == tasks;
  }

  BJC_BATCH bool outer_tasks(U& tasks) const {
    const auto* n = outer.n;
    tasks = n[1]*n[3];
    for (U i = 0; i < n[1]; ++i) {
      const auto* c = bjc_compact::cls(outer,i);
      if (c[7] > n[2] || c[8] > n[2]-c[7] || c[8] > n[3]) return false;
      if (bjc_compact::capacity(c,n[4]) > 1)
        tasks += c[8]*bjc_compact::next_prefix(c,n[4]);
    }
    return true;
  }

  BJC_BATCH bjc_bitz::Status columns(bjc_bitz::Arithmetic& front, const bjc_bitz::FqTiles& t) const {
    using namespace bjc_bitz;
    const auto status = front.check(Step::Fq);
    if (status != Status::Ok) return status;
    if (t.phase != Phase::Inner || t.index || front.query_columns.owner ||
        front.statistics.prepared.owner) return Status::Order;
    if (!front.current_tiles(t) || !front.placed_tiles(t) || !valid(front,t)) return Status::BadPlan;
    ResidentBlock grid;
    if (!front.check_coordinates(grid,true)) return Status::Stale;
    auto a = inner;
    const U lane = grid.rank(), stride = grid.size();
    if (a.p[11]) {
      a.operation = 3;
      a.reserved = 1;
      for (U i = lane; i < bjc_query::prepare_tasks(a); i += stride) bjc_query::prepare_task(a,i);
      grid.sync();
      a.reserved = 0;
    }
#ifdef BJC_TREE_HOST
    a.operation = 0;
    binary_jolt_bitz_query_host(&a);
    a.operation = 1;
    binary_jolt_bitz_query_host(&a);
#else
    bjc_query::column_weights(a);
    grid.sync();
    bjc_query::column_sums<bjc::REDUCE_THREADS>(a);
#endif
    grid.sync();
    const auto complete = front.check(Step::Fq);
    if (complete != Status::Ok) return complete;
    if (!front.check_coordinates(grid,false)) return Status::Stale;
    if (!lane) front.query_columns = {&front,t.generation,front.rounds.claims.sequence,
                                      a.tiles*a.columns,bjc_query::scratch(a)};
    grid.sync();
    return Status::Ok;
  }

  BJC_BATCH static void query_state(BitzQueryArgs a, U index, Word previous, U lane, U stride) {
    if (index) {
      a.bound = index-1;
      a.challenge = previous;
      a.operation = 3;
      if (a.bound < 64 && (U(1)<<a.bound) < a.max_width) {
        for (U i = lane; i < bjc_query::prepare_tasks(a); i += stride) bjc_query::prepare_task(a,i);
        if (stride > 1) forest_sync();
      }
    }
    a.operation = index ? 4 : 2;
    for (U k = 0; k < a.rectangles; ++k) {
      const auto piece = bjc_query::piece(a,k);
      const U tasks = bjc_query::piece_tasks(a,piece);
      for (U i = lane; i < tasks; i += stride) bjc_query::piece_task(a,piece,i);
    }
  }

#ifndef BJC_TREE_HOST
  __device__ __forceinline__ static void query_state_cached(
      BitzQueryArgs a, U index, Word previous, U lane, U stride,
      const QueryRectOffsets* cache, unsigned cached_count) {
    if (index) {
      a.bound = index-1;
      a.challenge = previous;
      a.operation = 3;
      if (a.bound < 64 && (U(1)<<a.bound) < a.max_width) {
        for (U i = lane; i < bjc_query::prepare_tasks(a); i += stride) bjc_query::prepare_task(a,i);
        if (stride > 1) forest_sync();
      }
    }
    a.operation = index ? 4 : 2;
    for (U k = 0; k < a.rectangles; ++k) {
      const auto piece = cached_query_piece(a,k,cache,cached_count);
      const U tasks = bjc_query::piece_tasks(a,piece);
      for (U i = lane; i < tasks; i += stride) bjc_query::piece_task(a,piece,i);
    }
  }
#endif

  // Execute the final projection write here so an enqueued or omitted bind cannot
  // certify a reused bank. The grid barrier precedes publication by lane zero.
  BJC_BATCH bjc_bitz::Status prepare(bjc_bitz::Arithmetic& front, const bjc_bitz::FqTiles& t) const {
    using namespace bjc_bitz;
    const auto status = front.check(Step::Fq);
    if (status != Status::Ok) return status;
    if (front.statistics.prepared.owner) return Status::Order;
    if (!front.current_tiles(t) || !front.placed_tiles(t) || !valid(front,t)) return Status::BadPlan;
    ResidentBlock block;
    if (t.phase == Phase::Inner && !t.index &&
        !front.query_columns.matches(&front,t.generation,front.rounds.claims.sequence,
                                     inner.tiles*inner.columns,t.pairs)) return Status::Stale;
    if (!front.check_coordinates(block,t.phase == Phase::Outer && !t.index)) return Status::Stale;
    const auto& w = front.input.workspace;
    const U lane = forest_rank(), stride = forest_size();
    const Word previous = t.previous ? *t.previous : Word{}, tau = t.tau ? *t.tau : Word{};
    if (prime_ge(previous,front.selected.prime.q) || prime_ge(tau,front.selected.prime.q)) return Status::BadPlan;
    if (t.phase == Phase::Outer) {
      auto a = outer;
      const U inner_size = a.n[6], size = U(1) << (a.n[5]-t.index-1);
      a.operation = CompactOperation::Equality;
      for (U i = lane; i < inner_size+size/inner_size; i += stride) bjc_compact::task(a,i);
      a.operation = t.index ? CompactOperation::Bind : CompactOperation::WideForms;
      a.endpoint_one = 0;
      a.p[10] = front.input.bits.p[3];
      a.p[11] = w.forms;
      if (t.index) {
        --a.n[4];
        a.p[6] = outer.p[5];
        a.p[5] = t.index%2 ? w.even : w.odd;
        a.challenge = previous;
      }
      U tasks = 0;
      for (U i = 0; i < a.n[1]; ++i) {
        const auto* c = bjc_compact::cls(a,i);
        if (t.index || bjc_bigint::wide(c))
          tasks += c[8]*(1+(t.index ? bjc_compact::next_prefix(c,a.n[4]) : c[2]));
      }
      for (U i = lane; i < tasks; i += stride) bjc_compact::task(a,i);
    } else {
      query_state(inner,t.index,previous,lane,stride);
    }
    forest_sync();
    const auto complete = front.check(Step::Fq);
    if (complete != Status::Ok) return complete;
    if (!lane) {
      front.statistics = {{&front,t.generation,t.index,t.count,t.pairs},{},
          previous,tau,t.phase,t.encoding,front.prime_receipt};
      if (t.phase == Phase::Inner) front.query_columns = {};
    }
    forest_sync();
    return Status::Ok;
  }

  BJC_BATCH void accumulate(Word (&sum)[2], const Word (&value)[2],
                             const bjc::PrimeConstants& p) const {
    for (unsigned j = 0; j < 2; ++j) sum[j] = prime_add(sum[j],value[j],p);
  }

  BJC_BATCH bjc_bitz::Status produce(bjc_bitz::Arithmetic& front, const bjc_bitz::FqTiles& t) const {
    using namespace bjc_bitz;
    const auto status = front.check(Step::Fq);
    if (status != Status::Ok) return status;
    if (front.statistics.produced.owner) return Status::Order;
    if (!front.current_tiles(t) || !front.placed_tiles(t) || !valid(front,t)) return Status::BadPlan;
    ResidentBlock grid;
    if (!front.prepared(t) || !front.check_coordinates(grid,false)) return Status::Stale;
    const auto& p = front.selected.prime;
    const U lane = batch_lane(), width = batch_width();
    const U block = forest_rank()/width, blocks = forest_size()/width;
#ifdef BJC_TREE_HOST
    for (U packet = block; packet < t.count; packet += blocks) {
      Word sum[2]{};
      if (t.phase == Phase::Outer) {
        for (U i = packet*width+lane; i < outer.n[0]; i += t.count*width) {
          Word value[2];
          bjc_compact::round_task(outer,i,value);
          accumulate(sum,value,p);
        }
      } else {
        bjc_query::round_packet(inner,packet,lane,width,sum);
      }
      for (unsigned j = 0; j < 2; ++j)
        t.pairs[2*packet+j] = t.encoding == Statistics::Final ? prime_decode(sum[j],p) : sum[j];
    }
#else
    __shared__ Word warp_sums[bjc::REDUCE_WARPS][2];
    for (U packet = block; packet < t.count; packet += blocks) {
      if (t.phase == Phase::Outer) {
        if (packet*width >= outer.n[0]) {
          if (!lane) t.pairs[2*packet] = t.pairs[2*packet+1] = {};
          continue;
        }
      } else if (packet < inner.rectangles*inner.tiles) {
        const auto* r = bjc_query::rectangle(inner,packet/inner.tiles);
        if (bjc_query::phase(r,inner.bound) == bjc_query::QueryPhase::Point) {
          if (!lane) t.pairs[2*packet] = t.pairs[2*packet+1] = {};
          continue;
        }
      }
      Word sum[2]{};
      if (t.phase == Phase::Outer) {
        for (U i = packet*width+lane; i < outer.n[0]; i += t.count*width) {
          Word value[2];
          bjc_compact::round_task(outer,i,value);
          accumulate(sum,value,p);
        }
      } else {
        bjc_query::round_packet(inner,packet,lane,width,sum);
      }
      Word out[2]{};
      block_reduce_prime2(sum,warp_sums,p,out);
      if (!lane)
        for (unsigned j = 0; j < 2; ++j)
          t.pairs[2*packet+j] = t.encoding == Statistics::Final ? prime_decode(out[j],p) : out[j];
    }
#endif
    forest_sync();
    const auto complete = front.check(Step::Fq);
    if (complete != Status::Ok) return complete;
    if (!forest_rank())
      front.statistics.produced = front.statistics.prepared;
    forest_sync();
    return Status::Ok;
  }
};
