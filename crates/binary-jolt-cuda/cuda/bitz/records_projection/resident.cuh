#pragma once
#include "bitz/schedule.cuh"
#ifdef __CUDACC__
#include "bitz/tape.cuh"
#endif
#include "bitz/query.cuh"
#include "bitz/partials.cuh"
#include "projection.cuh"
#include "intervals.cuh"

#ifdef __CUDACC__
#define BJC_FRONT __device__ inline
#else
#define BJC_FRONT inline
#endif

namespace bjc_bitz {
using U = uint64_t;

// The replay owner records one identity at scatter completion. Allocation
// addresses alone are insufficient because the arena reuses them on replay.
struct Identity {
  U proof, generation, source, slab, wide, trace, rows, placement, active, fault;

  BJC_FRONT bool same(const Identity& b) const {
    return proof == b.proof && generation == b.generation && source == b.source &&
        slab == b.slab && wide == b.wide && trace == b.trace && rows == b.rows &&
        placement == b.placement && active == b.active && fault == b.fault;
  }
};

struct SplitWindow {
  U piece, destination, rectangle, read, shift, mask, logical, source, width, step;
};
static_assert(sizeof(SplitWindow) == 10*sizeof(U));

struct SplitCatalogue {
  const SplitWindow* data;
  U count, classes;
};

struct StatisticsWorkspace {
  PrimeWord *final_pair, *outer, *inner;
  U outer_pairs, inner_pairs;
  // Addresses pinned by the replay owner, in projection producer order.
  U forms, even, odd, equality, tau, rho, weights, state, metadata, point;
  U query_base, width, columns;
  PrimeWord *wire, *reduction;
  U wire_words, reduction_words;
  U* auxiliary;
  U auxiliary_words;

  BJC_FRONT static bool disjoint(const PrimeWord* a, U n, const PrimeWord* b, U m) {
    if (!a || !b || U(a)%alignof(PrimeWord) || U(b)%alignof(PrimeWord) ||
        n > (UINT64_MAX-U(a))/sizeof(PrimeWord) || m > (UINT64_MAX-U(b))/sizeof(PrimeWord)) return false;
    return U(a)+n*sizeof(PrimeWord) <= U(b) || U(b)+m*sizeof(PrimeWord) <= U(a);
  }

  BJC_FRONT bool same(const StatisticsWorkspace& other) const {
    return final_pair == other.final_pair && outer == other.outer && inner == other.inner &&
        outer_pairs == other.outer_pairs && inner_pairs == other.inner_pairs &&
        forms == other.forms && even == other.even && odd == other.odd && equality == other.equality &&
        tau == other.tau && rho == other.rho && weights == other.weights && state == other.state &&
        metadata == other.metadata && point == other.point &&
        query_base == other.query_base && width == other.width && columns == other.columns &&
        wire == other.wire && reduction == other.reduction &&
        wire_words == other.wire_words && reduction_words == other.reduction_words &&
        auxiliary == other.auxiliary && auxiliary_words == other.auxiliary_words;
  }
};

struct Scatter {
  Identity id;
  BitzBitViewArgs bits;
  bjc_records::PlacedM m;
  unsigned* fault;
  const unsigned* retired;
  bool complete;
  SplitCatalogue catalogue{};
  StatisticsWorkspace workspace{};
};

struct ArithmeticShape {
  unsigned slots, bits, equations, levels;
  U native, wide;
  unsigned row_log[8];
  U wide_words;
  unsigned dimensions[8];
};

struct Borrowed {
  const Scatter* receipt;
  Identity expected;
  ArithmeticShape shape;
  BitzBitViewArgs bits;
  bjc_records::PlacedM placed;
  const unsigned *fault, *retired;
  SplitCatalogue catalogue{};
  StatisticsWorkspace workspace{};

  BJC_FRONT Status check() const {
    if (!receipt || !receipt->complete || !receipt->id.same(expected) ||
        !expected.generation || !fault || *fault ||
        !retired || *retired) return Status::Stale;
    const auto& view = receipt->bits;
    const auto& m = receipt->m;
    if (receipt->fault != fault || receipt->retired != retired || !workspace.same(receipt->workspace) ||
        receipt->catalogue.data != catalogue.data || receipt->catalogue.count != catalogue.count ||
        receipt->catalogue.classes != catalogue.classes ||
        view.rectangles != bits.rectangles || view.bit_offset != bits.bit_offset ||
        view.compact != bits.compact || placed.rows != m.rows || placed.slab != m.slab ||
        placed.advice != m.advice || placed.active != m.active || placed.fault != m.fault)
      return Status::Stale;
    for (unsigned i = 0; i < 4; ++i)
      if (view.p[i] != bits.p[i] || m.trace[i] != placed.trace[i]) return Status::Stale;
    for (unsigned i = 0; i < 5; ++i)
      if (m.columns[i] != placed.columns[i]) return Status::Stale;
    if (!shape.native && !shape.wide)
      return shape.levels || shape.equations || view.rectangles ? Status::BadPlan : Status::Ok;
    if (!shape.levels || !shape.equations || shape.equations > AbsorbedClaims::MaxEquations ||
        shape.bits > 48 || shape.slots > shape.bits ||
        !view.compact || view.bit_offset || !view.p[0] || !view.p[1] || !view.p[2] ||
        !view.rectangles || bool(view.p[3]) != bool(shape.native && shape.wide) ||
        bool(m.slab) != bool(shape.native)) return Status::BadPlan;
    if (shape.levels > 8 || (shape.wide && !shape.wide_words)) return Status::BadPlan;
    if (shape.dimensions[0] != shape.bits) return Status::BadPlan;
    for (unsigned i = 0; i < shape.levels; ++i) {
      const auto n = shape.dimensions[i], r = shape.row_log[i];
      if (!r || r > 12 || r > n || (i && n >= shape.dimensions[i-1]) ||
          (i+1 == shape.levels && n-r > 13)) return Status::BadPlan;
    }
    if (shape.native && (m.slab != view.p[0] || m.active != expected.active ||
        m.active < shape.native || m.active > (U(1) << 32) ||
        !m.trace[0] || !m.trace[1] || !m.trace[2] || !m.trace[3] || !m.rows || !m.advice || m.fault != U(receipt->fault)))
      return Status::Stale;
    return Status::Ok;
  }
};

// The compiler keeps weights in catalogue order. Each normalized endpoint
// refers to that immutable array by piece index, including deferred decoders.
enum class Destination : unsigned { Native, Advice, WideAdvice, WideNative, Auxiliary, Decoder };
enum class Weight : unsigned { Original, Offsets, Auxiliary };

struct Piece {
  Destination destination;
  Weight weight;
  U catalogue = 0;
  BJC_FRONT bool same(const Piece& b) const {
    return destination == b.destination && weight == b.weight && catalogue == b.catalogue;
  }
};

struct Endpoint {
  unsigned piece;
  bjc::F128 value;
};

struct Projected {
  Piece piece;
  bjc::F128 result;
};

struct Compiled {
  const Piece* pieces;
  unsigned count;
  bjc::F128 value, constant;
  Endpoint* endpoints;
  Projected* checked;
  unsigned capacity;
};

struct TensorTerm {
  unsigned table, row_log, column_log;
  const bjc::F128 *rows, *columns;

  BJC_FRONT bjc::F128 column_weight(U col) const {
    bjc::F128 value{1, 0};
    for (unsigned i = 0; i < column_log; ++i)
      value = bjc::f128_mul(value,bjc::f128_add(columns[i],{1^((col >> i)&1),0}));
    return value;
  }

  BJC_FRONT bjc::F128 weight(U bit) const {
    return bjc::f128_mul(rows[bit & ((U(1) << row_log)-1)],column_weight(bit >> row_log));
  }
};

struct PartialTable {
  const PrimeWord* data;
  U count, generation;
};

// Completion is written by lane zero after the workers' final barrier. A reused
// address is not evidence that the current replay ran the previous operation.
struct Completion {
  const void* owner;
  U generation, ordinal, count;
  const void* output;

  BJC_FRONT bool matches(const void* a, U epoch, U index, U n, const void* p) const {
    return owner == a && generation == epoch && ordinal == index && count == n && output == p;
  }
};

#ifndef __CUDACC__
struct SerialGroup {
  U rank() const { return 0; }
  U size() const { return 1; }
  void sync() const {}
};
#endif

// The projection canonicalizes the final pair, including its single-block fast path.
enum class Statistics { Final, BlockSums };

struct CoefficientJobs {
  U* equations;
  U* terms;
  const U* recipe;
  U equation_words, term_words, recipe_words, jobs;

  BJC_FRONT bool valid() const {
    if (!equations || !terms || !recipe || !jobs || jobs > recipe_words / 4 ||
        equations == terms || equations == recipe || terms == recipe) return false;
    U next[2]{};
    for (U i = 0; i < jobs; ++i) {
      const U* job = recipe+4*i;
      const U side = job[1]&1, bound = side ? equation_words : term_words;
      const U digits = recipe_words - 4*jobs;
      if (job[1] > 3 || job[0] < next[side] || job[0] >= bound || bound-job[0] < 2 ||
          job[2] > digits || !job[3] || job[3] > (digits-job[2])/2) return false;
      next[side] = job[0]+2;
    }
    return true;
  }
};

struct PrimeReceipt {
  const void* cursor;
  U generation, position;
  PrimeWord q;
  CoefficientJobs descriptors;

  BJC_FRONT bool same(const PrimeReceipt& other) const {
    const auto& a = descriptors;
    const auto& b = other.descriptors;
    return cursor && cursor == other.cursor && generation == other.generation &&
        position == other.position && prime_zero(prime_sub_raw(q,other.q)) &&
        a.equations == b.equations && a.terms == b.terms && a.recipe == b.recipe &&
        a.equation_words == b.equation_words && a.term_words == b.term_words &&
        a.recipe_words == b.recipe_words && a.jobs == b.jobs;
  }
};
struct FqTiles {
  U generation;
  Phase phase;
  unsigned index;
  const PrimeWord *previous, *tau;
  PrimeWord* pairs;
  U count;
  PrimeWord *scratch, *wire;
  Statistics encoding;
  const PrimeReceipt* receipt;
};

struct StatisticsReceipt {
  Completion prepared, produced;
  PrimeWord previous, tau;
  Phase phase;
  Statistics encoding;
  PrimeReceipt prime;
};

enum class Step { Fresh, Fq, Columns, Forest, Splits, Complete, Failed };

// Only the writer lane advances the cursor. Column and projection workers
// borrow the resulting immutable packets between the graph's dependencies.
struct Arithmetic {
  Borrowed input;
  Selection selected;
  PrimeReceipt prime_receipt, selected_receipt;
  QueryLedger ledger;
  Status single_cause, worker_status;
  PrimeWord query[48];
  PartialTable aux[8];
  bjc_intervals::Map occupancy[8];
  BitzTensorSubsetArgs subset_packet;
  BitzResidentColumnArgs column_packet;
  bjc_projection::Args split_packet;
  const Compiled* compiled;
  Projected* projected;
  static constexpr unsigned SplitTerms = 64;
  alignas(bjc_projection::SplitTerm) U descriptors[SplitTerms*19];
  struct Window { U first, stride, source, step; } windows[SplitTerms];
  const TensorTerm* tensors;
  PartialTable sealed[8];
  Completion done;
  // Published by the projection columns producer after the metadata and weights passes.
  Completion query_columns;
  StatisticsReceipt statistics;
  PrimeWord coordinates[48 + 3*AbsorbedClaims::MaxEquations];
  unsigned split_table;
  U split_scratch_fields;
  Rounds rounds;
  PrimeWord target, factors[96];
  unsigned dimensions, level;
  Step step;
  const PrimeWord* terminal;
  U terminal_count;
  unsigned pending_rows;
  const U* pending;
  const PrimeWord* previous;
  bjc::F128* splits;
  U expected_jobs, split_capacity, issued, completed;
  const bjc::F128* packet;

  BJC_FRONT Status check(Step at) const {
    if (step != at) return Status::Order;
    if (!prime_receipt.same(selected_receipt) || prime_receipt.generation != input.expected.generation ||
        rounds.generation != prime_receipt.generation ||
        !prime_zero(prime_sub_raw(selected.prime.q,prime_receipt.q)) ||
        !prime_zero(prime_sub_raw(rounds.p.q,prime_receipt.q))) return Status::Stale;
    return input.check();
  }

  BJC_FRONT Status prepare_begin(Borrowed rows, CoefficientJobs jobs, bool& empty) {
    empty = false;
    if (step != Step::Fresh) return Status::Order;
    input = rows;
    step = Step::Failed;
    const auto valid = input.check();
    if (valid != Status::Ok) return valid;
    if (!rows.shape.levels) { step = Step::Complete; empty = true; return Status::Ok; }
    if (!jobs.valid()) return Status::BadPlan;
    return Status::Ok;
  }

  template<class Cursor>
  BJC_FRONT Status finish_begin(Cursor& cursor, CoefficientJobs jobs) {
    // Lower the q-independent projection recipe before publishing the transcript receipt.
    BitzCompactArgs args{};
    args.constants = selected.prime;
    args.p[1] = input.bits.p[1];
    args.p[2] = U(jobs.equations);
    args.p[3] = U(jobs.terms);
    args.p[4] = U(jobs.recipe);
    args.n[0] = jobs.jobs;
    args.operation = CompactOperation::WideForms;
    args.endpoint_one = 1;
    if (!bjc_compact::slot_valid(args)) return Status::BadPlan;
    for (U i = 0; i < jobs.jobs; ++i) bjc_compact::lower_coefficient(args,i);
    const auto complete = input.check();
    if (complete != Status::Ok) return complete;
    selected_receipt = prime_receipt = {&cursor,input.expected.generation,cursor.position(),selected.prime.q,jobs};
    rounds = {selected.prime,input.expected.generation,Phase::Outer,0,input.shape.slots,{},input.shape.equations};
    rounds.lambda = selected.lambda;
    step = Step::Fq;
    return Status::Ok;
  }

  template<class Cursor, class Search>
  BJC_FRONT Status begin(Borrowed rows, Cursor& cursor, PrimeMeter& meter, Search& search,
                         const PrimePlan& plan, CoefficientJobs jobs) {
    bool empty = false;
    auto status = prepare_begin(rows,jobs,empty);
    if (status != Status::Ok || empty) return status;
    status = select_prime(cursor,meter,search,plan,ledger,selected,single_cause);
    if (status != Status::Ok) return status;
    return finish_begin(cursor,jobs);
  }

  BJC_FRONT bool placed_tiles(const FqTiles& tiles) const {
    const auto& workspace = input.workspace;
    return tiles.phase == Phase::Inner
        ? tiles.pairs == workspace.inner && tiles.count == workspace.inner_pairs
        : tiles.count == 1 ? tiles.pairs == workspace.final_pair
                           : tiles.pairs == workspace.outer && tiles.count <= workspace.outer_pairs;
  }

  BJC_FRONT bool current_tiles(const FqTiles& tiles) const {
    const auto& w = input.workspace;
    const bool outer = tiles.phase == Phase::Outer;
    const auto* draws = reinterpret_cast<const PrimeWord*>(outer ? w.rho : w.point);
    if (tiles.index >= 48 || (tiles.index && !draws)) return false;
    if (tiles.previous != (tiles.index ? draws+tiles.index-1 : nullptr) ||
        tiles.tau != (outer && w.tau ? reinterpret_cast<const PrimeWord*>(w.tau)+tiles.index : nullptr) ||
        (outer && !w.tau)) return false;
    return tiles.pairs && tiles.receipt == &prime_receipt && tiles.count && tiles.count <= 4096 &&
        tiles.generation == rounds.generation && tiles.phase == rounds.phase &&
        tiles.index == rounds.index && rounds.index < rounds.count &&
        (tiles.phase == Phase::Outer || tiles.phase == Phase::Inner) &&
        tiles.encoding == (tiles.count == 1 ? Statistics::Final : Statistics::BlockSums);
  }

  template<class Group>
  BJC_FRONT bool check_coordinates(Group& group, bool initialize) {
    // Bind the entire phase vector, including future equality coordinates.
    if (!group.rank()) {
      const auto& w = input.workspace;
      const bool outer = rounds.phase == Phase::Outer;
      const auto* draws = reinterpret_cast<const PrimeWord*>(outer ? w.tau : w.rho);
      const unsigned n = input.shape.slots + (outer ? 1 : 3)*input.shape.equations;
      worker_status = Status::Ok;
      for (unsigned i = 0; i < n; ++i) {
        if (initialize) coordinates[i] = draws[i];
        if (prime_ge(draws[i],selected.prime.q) || !prime_zero(prime_sub_raw(coordinates[i],draws[i])))
          worker_status = Status::Stale;
      }
    }
    group.sync();
    const bool valid = worker_status == Status::Ok;
    group.sync();
    return valid;
  }

  BJC_FRONT bool prepared(const FqTiles& t) const {
    const auto& s = statistics;
    return s.prepared.matches(this,t.generation,t.index,t.count,t.pairs) &&
        t.phase == s.phase && t.encoding == s.encoding && s.prime.same(prime_receipt) &&
        (!t.previous || prime_zero(prime_sub_raw(*t.previous,s.previous))) &&
        (!t.tau || prime_zero(prime_sub_raw(*t.tau,s.tau)));
  }

  template<class Group>
  BJC_FRONT Status fold_statistics(const FqTiles& tiles, Group& workers) {
    const auto valid = check(Step::Fq);
    if (valid != Status::Ok) return valid;
    const U lane = workers.rank(), size = workers.size();
    const auto& w = input.workspace;
    const U ordinal = tiles.index + (tiles.phase == Phase::Inner ? input.shape.slots : 0);
    if (!size || size > 256 || (size & (size-1)) || !current_tiles(tiles) ||
        w.wire_words < 3*(ordinal+1) || !w.disjoint(w.wire,w.wire_words,tiles.pairs,2*tiles.count) ||
        tiles.wire != w.wire+3*ordinal || tiles.scratch != (tiles.count > 1 ? w.reduction : nullptr) ||
        (tiles.count > 1 && (w.reduction_words < 2*size ||
          !w.disjoint(w.reduction,w.reduction_words,tiles.pairs,2*tiles.count) ||
          !w.disjoint(w.reduction,w.reduction_words,w.wire,w.wire_words)))) return Status::BadPlan;
    if (!placed_tiles(tiles) ||
        !statistics.produced.matches(this,tiles.generation,tiles.index,tiles.count,tiles.pairs) ||
        !prepared(tiles) || !check_coordinates(workers,false)) return Status::Stale;
    const auto& p = selected.prime;
    auto* wire = w.wire+3*ordinal;
    workers.sync();
    if (!lane) statistics = {};
    workers.sync();
    if (tiles.encoding == Statistics::Final) {
      if (!lane)
        worker_status = rounds.round(tiles.generation,tiles.phase,tiles.index,tiles.previous,
                                     tiles.tau,tiles.pairs,wire);
      workers.sync();
      return worker_status;
    }
#ifdef __CUDACC__
    if (gridDim.x == 1 && blockDim.x == 256) {
      __shared__ PrimeWord warp_sums[8][2];
      PrimeWord s0{}, s1{};
      for (U i = threadIdx.x; i < tiles.count; i += 256) {
        s0 = prime_add(s0,tiles.pairs[2*i],p);
        s1 = prime_add(s1,tiles.pairs[2*i+1],p);
      }
#pragma unroll
      for (int offset = 16; offset > 0; offset >>= 1) {
        PrimeWord o0, o1;
        o0.lo = __shfl_down_sync(0xffffffffu,static_cast<unsigned long long>(s0.lo),offset);
        o0.hi = __shfl_down_sync(0xffffffffu,static_cast<unsigned long long>(s0.hi),offset);
        o1.lo = __shfl_down_sync(0xffffffffu,static_cast<unsigned long long>(s1.lo),offset);
        o1.hi = __shfl_down_sync(0xffffffffu,static_cast<unsigned long long>(s1.hi),offset);
        s0 = prime_add(s0,o0,p);
        s1 = prime_add(s1,o1,p);
      }
      const unsigned wlane = threadIdx.x&31, warp = threadIdx.x>>5;
      if (!wlane) { warp_sums[warp][0] = s0; warp_sums[warp][1] = s1; }
      __syncthreads();
      if (!warp) {
        PrimeWord v0 = wlane < 8 ? warp_sums[wlane][0] : PrimeWord{};
        PrimeWord v1 = wlane < 8 ? warp_sums[wlane][1] : PrimeWord{};
#pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
          PrimeWord o0, o1;
          o0.lo = __shfl_down_sync(0xffffffffu,static_cast<unsigned long long>(v0.lo),offset);
          o0.hi = __shfl_down_sync(0xffffffffu,static_cast<unsigned long long>(v0.hi),offset);
          o1.lo = __shfl_down_sync(0xffffffffu,static_cast<unsigned long long>(v1.lo),offset);
          o1.hi = __shfl_down_sync(0xffffffffu,static_cast<unsigned long long>(v1.hi),offset);
          v0 = prime_add(v0,o0,p);
          v1 = prime_add(v1,o1,p);
        }
        if (!wlane) {
          const PrimeWord stats[] = {prime_decode(v0,p),prime_decode(v1,p)};
          worker_status = rounds.round(tiles.generation,tiles.phase,tiles.index,tiles.previous,
                                       tiles.tau,stats,wire);
        }
      }
      __syncthreads();
      return worker_status;
    }
#endif
    auto* row = w.reduction+2*lane;
    row[0] = row[1] = {};
    for (U i = lane; i < tiles.count; i += size)
      for (U j = 0; j < 2; ++j) row[j] = prime_add(row[j],tiles.pairs[2*i+j],p);
    workers.sync();
    for (U width = size/2; width; width /= 2) {
      if (lane < width)
        for (U j = 0; j < 2; ++j) row[j] = prime_add(row[j],row[j+2*width],p);
      workers.sync();
    }
    if (!lane) {
      const PrimeWord stats[] = {prime_decode(row[0],p),prime_decode(row[1],p)};
      worker_status = rounds.round(tiles.generation,tiles.phase,tiles.index,tiles.previous,
                                   tiles.tau,stats,wire);
    }
    workers.sync();
    return worker_status;
  }

  BJC_FRONT Status tensor(const PrimeWord* point, unsigned bits, PrimeWord weight, PrimeWord value) {
    const auto valid = check(Step::Fq);
    if (valid != Status::Ok) return valid;
    if (rounds.phase != Phase::Inner || rounds.index != bits || bits != input.shape.bits ||
        bits != rounds.count || (bits && !point))
      return Status::BadPlan;
    const auto& p = selected.prime;
    for (unsigned i = 0; i < bits; ++i) {
      if (prime_ge(point[i],p.q)) return Status::BadPlan;
      if (i + 1 < bits && !prime_zero(prime_sub_raw(point[i],rounds.inner_point[i])))
        return Status::Stale;
      query[i] = point[i];
      factors[2*i] = prime_sub(p.r,point[i],p);
      factors[2*i+1] = point[i];
    }
    const auto status = rounds.inner(input.expected.generation,bits ? point+bits-1 : nullptr,
                                     weight,value);
    if (status != Status::Ok) return status;
    target = prime_encode(value,p);
    dimensions = bits;
    level = 0;
    step = Step::Columns;
    return Status::Ok;
  }

  BJC_FRONT Status partials(unsigned row_log, BitzBitViewArgs view, PrimeWord* subsets,
                           U* output, U offset, BitzTensorSubsetArgs& table,
                           BitzResidentColumnArgs& columns) {
    const auto valid = check(Step::Columns);
    if (valid != Status::Ok) return valid;
    if (pending || !subsets || !output || level >= input.shape.levels ||
        row_log != input.shape.row_log[level] || row_log > dimensions ||
        width(selected.prime.q) + row_log > 128 || (level && (view.compact || !view.p[0] ||
        view.bit_offset % 64 || view.bit_offset / 8 > UINT64_MAX - view.p[0] ||
        view.p[0] + view.bit_offset / 8 != U(previous))))
      return Status::BadPlan;
    if (!level) view = input.receipt->bits;
    const U rows = U(1) << row_log;
    const unsigned group = rows < 8 ? unsigned(rows) : 8;
    const U n = U(1) << (dimensions-row_log);
    if (offset > UINT64_MAX/64 || n > (UINT64_MAX-offset)/2 ||
        U(subsets) == U(output) || subsets == factors || view.compact > 1 ||
        (level && (view.p[1] || view.p[2] || view.p[3] || view.rectangles ||
         rows*n != aux[level-1].count*(8*sizeof(PrimeWord)) || view.bit_offset > UINT64_MAX - rows*n ||
         (view.p[0] == U(output) && view.bit_offset + rows*n > offset*64))))
      return Status::BadPlan;
    for (unsigned i = 0; i < 4; ++i)
      if (view.p[i] == U(subsets) || (view.compact && view.p[i] == U(output)))
        return Status::BadPlan;
    const auto& w = input.workspace;
    if (level+1 < input.shape.levels &&
        (output != w.auxiliary || offset > w.auxiliary_words || 2*n > w.auxiliary_words-offset ||
         w.auxiliary_words > (UINT64_MAX-U(output))/sizeof(U) ||
         (level ? U(output+offset) != U(previous+aux[level-1].count) : offset != 0)))
      return Status::BadPlan;
    const auto grid = [](U blocks) { return unsigned(blocks < 4096 ? blocks : 4096); };
    pending_rows = row_log;
    pending = output + offset;
    done = {};
    table = subset_packet = {selected.prime,factors,subsets,rows,row_log,group,grid(rows/group),0};
    columns = column_packet = {view,subsets,output,offset,rows,n,group,grid((n+255)/256)};
    return Status::Ok;
  }

  template<class Group>
  BJC_FRONT Status run_partials(const BitzTensorSubsetArgs& t, const BitzResidentColumnArgs& c,
                                const bjc_intervals::Map& map, Group& workers) {
    const auto valid = check(Step::Columns);
    if (valid != Status::Ok) return valid;
    const auto& table = subset_packet;
    const auto& columns = column_packet;
    if (!pending || done.owner || !workers.size() || !t.blocks || !c.blocks ||
        t.blocks != table.blocks || c.blocks != columns.blocks || t.tables != table.tables ||
        t.factors != factors || t.rows != table.rows || t.width != table.width ||
        t.row_log != pending_rows || t.reserved || c.output != columns.output ||
        c.output_word != columns.output_word || c.tables != t.tables || c.rows != t.rows ||
        c.width != t.width || c.columns != columns.columns) return Status::BadPlan;
    if (!map.spans || !map.length || map.length > map.capacity) return Status::BadPlan;
    U work = 0, reps = 0, end = 0;
    for (U i = 0; i < map.length; ++i) {
      const auto& run = map.spans[i];
      if (run.first != end || run.end <= end || run.end > c.columns || run.base != work)
        return Status::BadPlan;
      work += run.jobs();
      reps += run.recipe > 1;
      end = run.end;
    }
    if (end != c.columns || work != map.work || reps != map.representatives)
      return Status::BadPlan;
    // Consume the sealed packets. External views cannot redirect the worker.
    for (U i = workers.rank(); i < table.rows/table.width; i += workers.size())
      bjc::bitz_tensor_subsets(table,i);
    workers.sync();
    const uint64_t* staged_runs = nullptr;
#ifdef __CUDACC__
    __shared__ uint64_t runs[128*bjc::BITZ_RUN_WORDS];
    if (columns.view.compact == 1 && columns.view.rectangles <= 128) {
      for (U i = threadIdx.x; i < columns.view.rectangles; i += blockDim.x)
        bjc::bitz_run(columns.view,i,runs+i*bjc::BITZ_RUN_WORDS);
      __syncthreads();
      staged_runs = runs;
    }
#endif
    for (U i = workers.rank(); i < work; i += workers.size()) {
      const auto& run = map.find<true>(i);
      bjc::bitz_store_partial(columns,run.first+i-run.base,staged_runs);
    }
    workers.sync();
    // Only the canonical auxiliary payload needs the skipped columns.
    for (U i = 0; i < map.length; ++i) {
      const auto& run = map.spans[i];
      if (run.recipe == 1) continue;
      auto* words = columns.output+columns.output_word;
      for (U j = run.first+U(run.recipe != 0)+workers.rank(); j < run.end; j += workers.size()) {
        words[2*j] = run.recipe ? words[2*run.first] : 0;
        words[2*j+1] = run.recipe ? words[2*run.first+1] : 0;
      }
    }
    // WHIR commits the entire power-of-two lease, including its final padding.
    if (level+2 == input.shape.levels)
      for (U i = columns.output_word+2*columns.columns+workers.rank();
           i < input.workspace.auxiliary_words; i += workers.size()) columns.output[i] = 0;
    workers.sync();
    if (!workers.rank()) {
      occupancy[level] = map;
      done = {this,input.expected.generation,level,columns.columns,pending};
    }
    workers.sync();
    return input.check();
  }

  BJC_FRONT Status advance(unsigned row_log, const PrimeWord* partial, U count) {
    const auto valid = check(Step::Columns);
    if (valid != Status::Ok) return valid;
    if (!partial || pending_rows != row_log || U(pending) != U(partial) || row_log > dimensions || count != (U(1) << (dimensions-row_log)))
      return Status::BadPlan;
    if (!done.matches(this,input.expected.generation,level,count,partial)) return Status::Order;
    done = {};
    aux[level] = sealed[level] = {partial,count,input.expected.generation};
    const auto& p = selected.prime;
    if (level + 1 < input.shape.levels) {
      const unsigned next = input.shape.dimensions[level+1];
      for (unsigned i = 14; i < next*2; ++i)
        factors[i] = factors[i+2*(dimensions-next)];
      dimensions = next;
      auto power = prime_add(p.r,p.r,p);
      for (unsigned i = 0; i < 7; ++i) {
        factors[2*i] = p.r;
        factors[2*i+1] = power;
        power = prime_mul(power,power,p);
      }
      pending = nullptr;
      previous = partial;
      ++level;
      return Status::Ok;
    }
    PrimeWord sum{};
    for (U column = 0; column < count; ++column) {
      auto term = prime_encode(partial[column],p);
      for (unsigned i = row_log; i < dimensions; ++i)
        term = prime_mul(term,factors[2*i+((column >> (i-row_log)) & 1)],p);
      sum = prime_add(sum,term,p);
    }
    if (!prime_zero(prime_sub_raw(sum,target))) return Status::Residual;
    terminal = partial;
    terminal_count = count;
    pending = nullptr;
    step = Step::Forest;
    return Status::Ok;
  }

#include "catalogue.cuh"

  BJC_FRONT static void accumulate_tensor_word(const TensorTerm& term, U base, U bits,
                                               bool& has_col, U& cur_col, bjc::F128& cur_cw,
                                               bjc::F128& sum) {
    const U row_mask = (U(1) << term.row_log) - 1;
    bjc::F128 row_acc{};
    while (bits) {
#ifdef __CUDACC__
      const unsigned tz = unsigned(__ffsll(static_cast<long long>(bits)) - 1);
#else
      const unsigned tz = unsigned(__builtin_ctzll(bits));
#endif
      bits &= bits - 1;
      const U j = base + tz;
      const U col = j >> term.row_log;
      if (!has_col || col != cur_col) {
        if (row_acc.lo | row_acc.hi) {
          sum = bjc::f128_add(sum,bjc::f128_mul(row_acc,cur_cw));
          row_acc = {};
        }
        cur_col = col;
        cur_cw = term.column_weight(col);
        has_col = true;
      }
      row_acc = bjc::f128_add(row_acc,term.rows[j & row_mask]);
    }
    if (row_acc.lo | row_acc.hi)
      sum = bjc::f128_add(sum,bjc::f128_mul(row_acc,cur_cw));
  }

  BJC_FRONT bjc::F128 weighted_range(const bjc_projection::Args& a, U index, U lane, U stride) const {
    using namespace bjc_projection;
    const auto& t = reinterpret_cast<const SplitTerm*>(a.p[Descriptors])[index];
    const auto& window = windows[index];
    bjc::F128 sum{};
    bool has_col[2]{false,false};
    U cur_col[2]{0,0};
    bjc::F128 cur_cw[2]{};
    const U mask = UINT64_MAX >> (64-t.width);
    for (U i = lane; i < t.count; i += stride) {
      U bits = bjc_projection::selected(a,t,i+t.start) >> window.source;
      if (!window.step) bits = U(0) - (bits&1);
      bits &= mask;
      if (!bits) continue;
      const U base = window.first+i*window.stride;
      if (!split_table) {
        accumulate_tensor_word(tensors[0],base,bits,has_col[0],cur_col[0],cur_cw[0],sum);
      } else {
        accumulate_tensor_word(tensors[2*split_table-1],base,bits,
                               has_col[0],cur_col[0],cur_cw[0],sum);
        accumulate_tensor_word(tensors[2*split_table],base,bits,
                               has_col[1],cur_col[1],cur_cw[1],sum);
      }
    }
    return sum;
  }

  BJC_FRONT bool split_space() const {
    return splits && expected_jobs && expected_jobs <= split_capacity &&
        completed <= issued && issued <= expected_jobs && compiled &&
        compiled->count == expected_jobs && compiled->capacity >= expected_jobs &&
        projected && projected == compiled->checked;
  }

  BJC_FRONT Status split(bjc_projection::Args& a, U words, U scratch, unsigned table = 0) {
    const auto valid = check(Step::Splits);
    if (valid != Status::Ok) return valid;
    using namespace bjc_projection;
    if (!split_space() || packet || issued != completed || !a.jobs || a.jobs > SplitTerms || !a.tiles ||
        a.tiles > 64 || a.jobs > expected_jobs-issued ||
        a.p[Reply] != U(splits + issued) || !a.p[Scratch] ||
        !tensors || !compiled->pieces ||
        table >= input.shape.levels) return Status::BadPlan;
    U packed = input.shape.wide ? input.bits.p[input.shape.native ? 3 : 0] : 0;
    if (table) {
      const auto& source = aux[table-1];
      if (source.generation != input.expected.generation || !source.data || !source.count ||
          source.generation != sealed[table-1].generation ||
          source.count != sealed[table-1].count || source.data != sealed[table-1].data)
        return Status::Stale;
      packed = U(source.data);
    }
    for (U i = issued; i < issued+a.jobs; ++i) {
      if (!projected[i].piece.same(compiled->pieces[i])) return Status::Stale;
      const bool auxiliary = compiled->pieces[i].destination == Destination::Auxiliary;
      if (auxiliary != bool(table) || (auxiliary &&
          i + input.shape.levels != expected_jobs + table)) return Status::BadPlan;
    }
    if (!compile_split(a,words,table) || scratch < a.tiles*a.count) return Status::BadPlan;
    packet = splits + issued;
    issued += a.jobs;
    a.source = Source::Placed;
    a.placed = input.receipt->m;
    a.placed.fault = U(input.receipt->fault);
    a.p[Slab] = a.placed.slab;
    a.p[Packed] = packed;
    split_table = table;
    split_scratch_fields = scratch;
    split_packet = a;
    split_packet.p[Descriptors] = U(descriptors);
    done = {};
    return Status::Ok;
  }

  template<class Group>
  BJC_FRONT Status run_split(Group& workers) {
    const auto valid = check(Step::Splits);
    if (valid != Status::Ok) return valid;
    if (!packet || done.owner || !workers.size() || !tensors) return Status::Order;
    using namespace bjc_projection;
    const auto& a = split_packet;
    if (!split_space() || packet != splits+completed || a.p[Reply] != U(packet) ||
        a.jobs != issued-completed || !a.jobs || a.jobs > SplitTerms || !a.count || a.count > SplitTerms)
      return Status::BadPlan;
    if (a.p[Descriptors] != U(descriptors)) return Status::Stale;
    if (split_table >= input.shape.levels) return Status::BadPlan;
    if (split_table && (aux[split_table-1].generation != input.expected.generation ||
        sealed[split_table-1].generation != input.expected.generation ||
        aux[split_table-1].data != sealed[split_table-1].data ||
        aux[split_table-1].count != sealed[split_table-1].count ||
        U(aux[split_table-1].data) != a.p[Packed])) return Status::Stale;
    // A bad placed cycle can latch a fault on the first read.
    workers.sync();
#ifdef __CUDACC__
    if (blockDim.x == bjc::REDUCE_THREADS && gridDim.x <= split_scratch_fields) {
      const auto* ends = a.words(Descriptors) + a.count*(sizeof(SplitTerm)/sizeof(U));
      const U lane = workers.rank(), stride = workers.size();
      const U capacity = split_scratch_fields/gridDim.x;
      for (U first = 0; first < a.jobs;) {
        const U count = a.jobs-first < capacity ? a.jobs-first : capacity;
        for (U j = 0; j < count; ++j) {
          const U job = first+j;
          const U begin = job ? ends[job-1] : 0;
          bjc::F128 local[1]{};
          for (U i = begin; i < ends[job]; ++i)
            local[0] = bjc::f128_add(local[0],weighted_range(a,i,lane,stride));
          bjc::block_reduce(local,a.scratch()+j*gridDim.x+blockIdx.x);
          __syncthreads();
        }
        workers.sync();
        const auto complete = input.check();
        if (complete != Status::Ok) return complete;
        for (U j = blockIdx.x; j < count; j += gridDim.x) {
          bjc::F128 total[1]{};
          for (U b = threadIdx.x; b < gridDim.x; b += blockDim.x)
            total[0] = bjc::f128_add(total[0],a.scratch()[j*gridDim.x+b]);
          bjc::F128 out{};
          bjc::block_reduce(total,&out);
          if (!threadIdx.x) {
            projected[completed+first+j].result = out;
            a.replies()[first+j] = out;
          }
          __syncthreads();
        }
        workers.sync();
        first += count;
      }
      if (!workers.rank()) done = {this,input.expected.generation,completed,a.jobs,packet};
      workers.sync();
      return input.check();
    }
#endif
    for (U i = workers.rank(); i < a.count*a.tiles; i += workers.size())
      a.scratch()[i] = weighted_range(a,i/a.tiles,i%a.tiles,a.tiles);
    workers.sync();
    const auto complete = input.check();
    if (complete != Status::Ok) return complete;
    for (U i = workers.rank(); i < a.jobs; i += workers.size()) {
      const auto value = split_reply(a,i,0,1);
      projected[completed+i].result = value;
      a.replies()[i] = value;
    }
    workers.sync();
    if (!workers.rank()) done = {this,input.expected.generation,completed,a.jobs,packet};
    workers.sync();
    return input.check();
  }

  BJC_FRONT Status reduced(const bjc::F128* reply, U jobs) {
    const auto valid = check(Step::Splits);
    if (valid != Status::Ok) return valid;
    if (!split_space() || !packet || packet != reply || jobs != issued-completed) return Status::Order;
    if (!done.matches(this,input.expected.generation,completed,jobs,reply)) return Status::Order;
    done = {};
    completed = issued;
    packet = nullptr;
    return Status::Ok;
  }
  // The writer absorbs all multi-piece splits before checking the sum.
  // Publish no endpoint, even an implicit singleton, until all types agree.
  BJC_FRONT Status normalize(const Compiled& claim) const {
    const auto valid = check(Step::Splits);
    if (valid != Status::Ok) return valid;
    if (!split_space() || packet || completed != expected_jobs ||
        compiled != &claim || expected_jobs != claim.count) return Status::Order;
    if (!catalogue_pieces(claim) || !claim.endpoints)
      return Status::BadPlan;
    const auto target = bjc::f128_add(claim.value,claim.constant);
    bjc::F128 sum{};
    unsigned lengths[6]{};
    for (unsigned i = 0; i < claim.count; ++i) {
      const auto& item = claim.pieces[i];
      if (!projected || projected != claim.checked || !projected[i].piece.same(item) ||
          projected[i].result.lo != splits[i].lo || projected[i].result.hi != splits[i].hi)
        return Status::Stale;
      const auto dest = item.destination;
      const bool wide = dest == Destination::WideAdvice || dest == Destination::WideNative;
      const auto weight = dest == Destination::WideNative ? Weight::Offsets :
                          dest == Destination::Auxiliary ? Weight::Auxiliary : Weight::Original;
      if (dest > Destination::Decoder || item.weight != weight ||
          (wide && !input.shape.wide) ||
          (dest == Destination::Auxiliary && input.shape.levels < 2) ||
          (!wide && dest != Destination::Auxiliary && !input.shape.native))
        return Status::BadPlan;
      ++lengths[unsigned(dest)];
      sum = bjc::f128_add(sum,splits[i]);
    }
    if (sum.lo != target.lo || sum.hi != target.hi) return Status::Residual;
    unsigned next[6]{};
    for (unsigned i = 1; i < 6; ++i) next[i] = next[i-1] + lengths[i-1];
    for (unsigned i = 0; i < claim.count; ++i) {
      const auto dest = unsigned(claim.pieces[i].destination);
      claim.endpoints[next[dest]++] = {i,splits[i]};
    }
    return Status::Ok;
  }

};
} // namespace bjc_bitz
#undef BJC_FRONT
