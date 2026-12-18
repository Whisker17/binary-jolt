#pragma once
#include "bitz/tree/folded_batch.cuh"
#include "bitz/aux_reduce/aux.cuh"

namespace bjc_tree {

inline bool auxiliary_open(const bjc_bitz::PartialTable& table, const BatchTerm& t, unsigned live) {
  using namespace bjc_aux;
  F128 factors[261]{BatchOne}, scratch[256]{};
  Pair rows[256]{};
  const U width = U(1) << t.row_log, columns = U(1) << t.column_log;
  if (columns > 4 || width > 256 || table.count*128 != columns*width) return false;
  for (U i = 0; i < columns; ++i) factors[1+i] = batch_weight(t.columns,t.column_log,i);
  for (U i = 0; i < width; ++i) factors[5+i] = t.rows[i];
  bjc_aux::Args a{};
  a.p[0] = U(table.data);
  a.p[2] = U(factors);
  a.p[4] = U(rows);
  a.p[5] = U(scratch);
  a.projection = {0,width,columns,0,0,1};
  a.tiles = 1;
  a.row_weight_base = 5;
  a.challenge = BatchOne;
  for (U task = 0; task < width/8; ++task) {
    F128 marginals[8]{};
    project_byte(a,task,0,1,marginals);
    for (U k = 0; k < 8; ++k) scratch[8*task+k] = marginals[k];
  }
  F128 expected{}, opening{}, point[8];
  for (U k = 0; k < 8; ++k) point[k] = {k+9,0};
  for (U i = 0; i < width; ++i) {
    assemble(a,i);
    const auto eq = batch_weight(point,t.row_log,i);
    if (i < 2) expected = f128_add(expected,f128_mul(eq,factors[1+live]));
    opening = f128_add(opening,f128_mul(eq,t.rows[i]));
  }
  for (U k = 0; k < t.row_log; ++k) {
    const U n = width >> (k+1);
    F128 poly[2]{}, linear_sum{}, direct{};
    for (U i = 0; i < n; ++i) {
      const auto lo = rows[2*i], hi = rows[2*i+1];
      evaluate(lo,hi,poly);
      linear_sum = f128_add(linear_sum, f128_add(
          f128_mul(lo.weight, f128_add(lo.value, hi.value)),
          f128_mul(lo.value, f128_add(lo.weight, hi.weight))));
      rows[i] = {bind_value(lo.weight,hi.weight,point[k]),bind_value(lo.value,hi.value,point[k])};
      direct = f128_add(direct,f128_mul(rows[i].weight,rows[i].value));
    }
    if (!batch_equal(direct,f128_add(poly[0],f128_mul(point[k],
        f128_add(linear_sum,f128_mul(point[k],poly[1])))))) return false;
  }
  return batch_equal(rows[0].weight,opening) && batch_equal(rows[0].value,expected);
}

// keep: (c) the last packed bind reads compressed stripes across both mixed edges.
inline bool forest_stripes(unsigned table_log) {
  using U = uint64_t;
  U words[2048]{}, data[48];
  for (unsigned j = 0; j < 96; ++j) words[j] = 0xa916c379381364d5ull ^ (j < 3 ? 7*j : 0);
  words[2047] = ~U(0);
  bjc_intervals::Span runs[2][4]{};
  ForestGeneration plan[12]{};
  plan[4] = {3,1,4,0};
  ForestBank bank{};
  bank.plan = plan;
  bank.levels = 12;
  bank.row_log = 6;
  bank.table_log = table_log;
  bank.column_log = 11;
  bank.initial = {runs[0],4,0,0,0};
  bank.tiles = {runs[1],4,0,0,0};
  if (!bank.initial.append(3,1) || !bank.initial.append(96,2) ||
      !bank.initial.append(2047,0) || !bank.initial.append(2048,1)) return false;
  bank.bits.p[0] = U(words);
  bank.stripes = data;
  bank.stripe_words = 47;
  if (bank.make_stripes()) return false;
  bank.stripe_words = 48;
  if (!bank.make_stripes()) return false;
  F128 bases[64], even[64*16], odd[64*256];
  for (unsigned i = 0; i < 64; ++i) bases[i] = {3*i+7,2*i+1};
  bank.bases = bases;
  bank.patterns[0] = even;
  bank.patterns[1] = odd;
  bank.pattern_capacity[0] = 64*16;
  bank.pattern_capacity[1] = 64*256;
  if (!bank.subsets(0)) return false;
  const F128 draws[] = {{3,0},{7,1},{11,0},{19,2}};
  for (unsigned k = 1; k <= 4; ++k) {
    if (k < 4 && !bank.pattern_bind(0,k,draws[k-1])) return false;
    for (unsigned j = 0; j < 2048; j += 1u<<k) {
      for (unsigned group = 0; group < 16; ++group) {
        F128 actual[4], hi[4];
        if (k < 4) bank.packed_read<4>(group,j>>k,1,k,actual);
        else {
          bank.packed_read<4>(group,j>>3,1,3,actual);
          bank.packed_read<4>(group,(j>>3)+1,1,3,hi);
          for (unsigned h = 0; h < 4; ++h) actual[h] = fold(actual[h],hi[h],draws[3]);
        }
        for (unsigned h = 0; h < 4; ++h) {
          F128 dense[16];
          const unsigned row = group*4+h;
          for (unsigned i = 0; i < (1u<<k); ++i)
            dense[i] = (words[j+i]>>row)&1 ? bases[row] : BatchOne;
          for (unsigned t = 0; t < k; ++t)
            for (unsigned i = 0; i < (1u<<(k-t-1)); ++i)
              dense[i] = fold(dense[2*i],dense[2*i+1],draws[t]);
          if (!batch_equal(actual[h],dense[0])) return false;
        }
      }
    }
  }
  return true;
}

// keep: (c) The bound binary forest compresses odd edges and repeated, nonidentity dummies.
inline bool forest_edges(BatchCursor b, ForestBank bank, const BatchPlan& schedule,
                         bjc_intervals::Span* runs, const uint64_t (*sizes)[3], F128 poison) {
  auto front = *b.front;
  auto source = *front.input.receipt;
  uint64_t words[64]{}, classes[10]{0,0,32,0,128}, rectangle[5]{0,0,7,12};
  source.bits = front.input.bits = bank.bits = {{uint64_t(words),uint64_t(classes),uint64_t(rectangle),0},1,0,1};
  front.input.receipt = &source;
  front.input.shape.bits = front.input.shape.dimensions[0] = 12;
  front.input.shape.wide_words = 64;
  bjc::PrimeWord terminal[32]{};
  front.aux[0] = front.sealed[0] = {terminal,32,b.generation};
  b.sources[0] = terminal;
  b.partials = front.terminal = terminal;
  b.partial_count = front.terminal_count = 32;
  b.front = bank.owner = &front;
  static_cast<BatchPlan&>(b) = schedule;
  ForestGeneration plan[6];
  for (unsigned k = 0; k < 6; ++k) plan[k] = {sizes[k][0],sizes[k][1],sizes[k][2],0};
  bank.plan = plan;
  bank.column_log = 5;
  bank.levels = 6;
  bank.initial = {runs,5,5,plan[0].work,plan[0].representatives};
  bjc_intervals::Span maps[2][16];
  for (unsigned j = 0; j < 2; ++j) bank.maps[j] = {maps[j],16,0,0,0};
  F128 bases[128], point[5], bound[5], reply[4];
  bank.bases = bases;
  for (auto& x : bases) x = BatchOne;
  bases[0] = {7,0};
  bases[64] = {11,0};
  b.point = point;
  b.bound_source = b.bound = bound;
  b.stage = BatchStage::Rounds;
  for (unsigned z : {0,1,23}) {
    F128 dense[32][2];
    for (unsigned j = 0; j < 32; ++j) {
      const auto recipe = bank.initial.find<false>(j).recipe;
      const auto mask = recipe == 1 ? j+1 : recipe;
      for (unsigned h = 0; h < 2; ++h) {
        words[32*h+j] = (mask>>h)&1;
        dense[j][h] = words[32*h+j] ? bases[64*h] : BatchOne;
      }
    }
    for (unsigned j = 0; j < 5; ++j) { point[j] = {z,0}; bound[j] = {21-j,0}; }
    bank.produced = {};
    for (unsigned k = 0; k <= 5; ++k) {
      b.next = k;
      if (k) b.leaf_point[k-1] = bound[k-1];
      auto* dst = bank.bank[k%2];
      const auto end = 2*plan[k].work;
      dst[end] = poison;
      if (k < 5) {
        ++plan[k+1].representatives;
        reply[0] = poison;
        auto rejected = bank;
        bjc_intervals::Span scratch[16];
        auto& next = rejected.maps[k%2];
        for (unsigned j = 0; j < next.length; ++j) scratch[j] = next.spans[j];
        next.spans = scratch;
        if (rejected.round<2>(b,reply) != BatchStatus::Geometry || !batch_equal(reply[0],poison)) return false;
        --plan[k+1].representatives;
      }
      if (bank.round<2>(b,reply) != BatchStatus::Ok || !batch_equal(dst[end],poison)) return false;
      const auto& map = k ? bank.maps[(k-1)%2] : bank.initial;
      for (unsigned j = 0; j < (32u>>k); ++j) {
        F128 actual[2];
        bjc_intervals::Bank<2>{map,dst}.read(0,j,actual);
        for (unsigned h = 0; h < 2; ++h) if (!batch_equal(actual[h],dense[j][h])) return false;
      }
      if (k == 5) break;
      for (unsigned node : {0,1}) {
        F128 sum{};
        const F128 x{node ? 2u : unsigned(!z),0};
        for (unsigned j = 0; j < (16u>>k); ++j) {
          auto value = batch_weight(point+k+1,4-k,j);
          for (unsigned h = 0; h < 2; ++h)
            value = f128_mul(value,fold(dense[2*j][h],dense[2*j+1][h],x));
          sum = f128_add(sum,value);
        }
        if (!batch_equal(sum,reply[node])) return false;
      }
      for (unsigned j = 0; j < (16u>>k); ++j)
        for (unsigned h = 0; h < 2; ++h)
          dense[j][h] = fold(dense[2*j][h],dense[2*j+1][h],bound[k]);
    }
  }
  return true;
}

template<class Tape>
unsigned invoke(ForestWriter& writer, Tape& tape, unsigned* fault) {
  auto run = [&](ResidentOp op, uint64_t index) {
    if (*fault) return;
    unsigned status = writer.prepare(tape,op,index);
    if (!status && writer.node.admit(fault,unsigned(op))) {
      status = writer.node.run();
      if (!status && op == ResidentOp::Round) status = unsigned(writer.reduce());
      if (!status) status = writer.publish(tape);
    }
    if (status) bjc_records::latch(fault,status);
  };
  const auto& b = writer.b;
  run(ResidentOp::Roots,0);
  for (unsigned l = 0; !*fault && l < b.layers; ++l)
    for (unsigned j = 0; !*fault && j <= b.axes[l]+b.slot_log; ++j)
      run(ResidentOp::Round,(uint64_t(l)<<32)|j);
  run(ResidentOp::Compile,0);
  for (unsigned i = 0; !*fault && i < b.arithmetic_count; ++i) run(ResidentOp::Project,i);
  run(ResidentOp::Normalize,0);
  return *fault;
}

extern "C" unsigned binary_jolt_bitz_forest_host(const F128* matrices, const F128* basis,
                                                  const BatchPlan* schedules,
                                                  bjc_intervals::Span* runs, const uint64_t (*sizes)[3]) {
  // keep: (c) Reconstruct device matrices at zero and at nontrivial coordinates.
  for (unsigned j = 0; j < 28; ++j) {
    const F128 x{j < 2 ? 0 : 4+j/2,0};
    F128 out[25];
    forest_matrix(out,basis,j%2 ? 4 : 2,x,forest_inverse(x));
    for (unsigned i = 0; i < 25; ++i)
      if (!batch_equal(out[i],matrices[25*j+i])) return 91;
  }
  if (!forest_stripes(schedules->table_log)) return 75;
  if (!bjc_bitz::split_packets()) return 77;
  const F128 poison{~uint64_t(0), ~uint64_t(0)};
  for (unsigned route = 0; route <= 12; ++route) {
    const bool singleton = route == 12;
    const unsigned mixed = route%2, levels = 1+(route%6)/2;
    bjc_bitz::Fixture fixture;
    if (const auto error = fixture.run(mixed,levels>1,levels>2,nullptr,singleton)) return 100+error;
    auto& front = fixture.a;
    F128 point[13], bound[11], selector[2]{{5,0},{5,0}}, global[6]{}, slots[20]{}, values[20];
    F128 roots[5], local[125], equality[4];
    const bool varied = route >= 6;
    for (unsigned j = 0; j < 13; ++j) point[j] = {varied ? 5+j : 5,0};
    for (unsigned j = 0; j < 11; ++j) bound[j] = {varied ? 5+j : 5,0};
    if (varied) { selector[0] = {16,0}; selector[1] = {17,0}; }
    if (!route) point[0] = {};
    BatchForestState states[5]{};
    for (auto& state : states) for (auto& x : state.children) x = poison;
    for (auto& x : slots) x = poison;
    BatchCursor b{};
    b.generation = 17;
    b.point = point;
    b.point_capacity = 13;
    b.bound = bound;
    b.bound_capacity = 11;
    b.selector = selector;
    b.global = global;
    b.slots = slots;
    b.states = states;
    b.writer = &fixture;
    b.partials = front.terminal;
    b.partial_count = unsigned(front.terminal_count);
    b.arithmetic_count = levels;
    b.arithmetic_capacity = 20;
    b.arithmetic = values;
    static_cast<BatchPlan&>(b) = schedules[singleton ? 3 : levels-1];
    if (batch_live(b)) return 81;
    const unsigned count = b.forests;
    ForestBank banks[5]{};
    ForestLease leases[5]{};
    F128 subsets[5][8192], patterns[5][512], partials[5][4], coords[5][16], halves[5][64];
    ForestGeneration plans[5][3]{};
    bjc_intervals::Span spans[5][3][4]{};
    alignas(32) F128 storage[5][2][1026];
    F128 bases[5][256], products[5][4];
    unsigned live[5]{};
    for (unsigned f = 0; f < count; ++f) {
      const unsigned cols = 1u << b.shapes[f].columns;
      live[f] = mixed*cols/2;
      auto& bank = banks[f];
      bank.initial = {spans[f][0],4,0,0,0};
      if (!bank.initial.append(live[f],0) || !bank.initial.append(live[f]+1,1) ||
          !bank.initial.append(cols,0)) return 33;
      bank.levels = b.shapes[f].columns+1;
      bank.plan = plans[f];
      for (unsigned k = 0; k < bank.levels; ++k) {
        const unsigned col = live[f] >> k;
        plans[f][k] = {1,0,1u+unsigned(col != 0)+unsigned(col+1 < (cols>>k)),0};
      }
      for (unsigned j = 0; j < 2; ++j) {
        bank.bank[j] = storage[f][j];
        bank.capacity[j] = 256;
        for (auto& value : storage[f][j]) value = poison;
        bank.maps[j] = {spans[f][j+1],4,0,0,0};
      }
      bank.bases = bases[f];
      bank.base_capacity = 256;
      bank.roots = products[f];
      bank.root_capacity = 1;
      using U = uint64_t;
      leases[f] = {{U(storage[f][0]),U(storage[f][1]),U(subsets[f]),U(patterns[f]),
                  U(bases[f]),U(products[f]),U(partials[f]),U(coords[f]),U(halves[f]),
                  U(products[f]+1),U(spans[f][1]),U(spans[f][2]),U(spans[f][0]),U(plans[f]),
                  U(products[f]+2)},
                  {256,256,8192,512,256,1,4,16,64,0,8,8,2*bank.initial.length,2*bank.levels,0}};
    }
    auto step = [&]() { return BatchStep{&b,b.generation,b.layer,b.next}; };
    auto receipt = [&](unsigned offset, BatchSite site, const void* data, unsigned n) {
      return BatchReceipt{step(),b.writer,data,b.sequence+offset,site,n,true};
    };
    ResidentNode worker{};
    worker.front = &front;
    worker.cursor = &b;
    worker.banks = banks;
    worker.leases = leases;
    worker.lease_count = count;
    worker.generation = 17;
    worker.op = ResidentOp::Roots;
    worker.output = roots;
    worker.capacity = count;
    if (levels > 1) {
      bjc::PrimeWord recycled[4]{};
      const auto saved = front.aux[0];
      front.aux[0].data = recycled;
      if (worker.run() != unsigned(BatchStatus::Stale) || b.native_roots) return 71;
      front.aux[0] = saved;
      ++front.sealed[0].generation;
      if (worker.run() != unsigned(BatchStatus::Stale) || b.native_roots) return 72;
      front.sealed[0] = saved;
    }
    if (worker.run()) return 34;
    if (!route && !forest_edges(b,banks[0],schedules[4],runs,sizes,poison)) return 86;
    for (unsigned f = 0; f < count; ++f) {
      const auto mass = batch_weight(point,b.shapes[f].columns,live[f]);
      if (!batch_equal(roots[f],f128_add(BatchOne,f128_mul(mass,{9,0})))) return 35;
    }
    if (b.native_roots != roots ||
        (levels == 3 && (batch_equal(b.roots[0],b.roots[1]) ||
                         !batch_equal(b.roots[1],roots[2])))) return 36;
    BatchReceipt head[] = {receipt(0,BatchSite::Partials,b.partials,b.partial_count),
        receipt(1,BatchSite::Columns,point,b.columns),
        receipt(2,BatchSite::Roots,b.roots,count/2),
        receipt(3,BatchSite::Slots,point+b.columns,b.slot_log)};
    auto recycled = front;
    if (batch_resident_head(b,recycled,roots,head) != BatchStatus::Stale) return 76;
    b.forests = count == 1 ? 3 : 1;
    if (batch_resident_head(b,front,roots,head) != BatchStatus::Geometry) return 21;
    b.forests = count;
    ++b.shapes[0].rows;
    if (batch_resident_head(b,front,roots,head) != BatchStatus::Geometry) return 22;
    --b.shapes[0].rows;
    roots[count-1].lo ^= 1;
    if (batch_resident_head(b,front,roots,head) != BatchStatus::Root) return 23;
    roots[count-1].lo ^= 1;
    --head[3].step.generation;
    if (batch_resident_head(b,front,roots,head) != BatchStatus::Receipt) return 1;
    ++head[3].step.generation;
    if (batch_resident_head(b,front,roots,head) != BatchStatus::Ok ||
        batch_resident_head(b,front,roots,head) != BatchStatus::Order) return 24;
    F128 dense[5][256][4]{};
    while (b.layer < b.layers) {
      if (batch_begin_layer(b,step()) != BatchStatus::Ok) return 25;
      const unsigned axes = b.columns+2*b.layer, rounds = axes+b.slot_log;
      const unsigned span = 1u << (6-2*b.layer);
      unsigned lengths[5]{};
      for (unsigned f = 0; f < count; ++f) {
        const unsigned arity = batch_arity(b,f);
        lengths[f] = (1u << (b.shapes[f].columns+b.shapes[f].rows))/span/arity;
        for (unsigned j = 0; j < lengths[f]; ++j)
          for (unsigned h = 0; h < arity; ++h) {
            F128 value = BatchOne;
            if (j == live[f]) {
              if (!f) value = h == 1/span ? F128{8,0} : BatchOne;
              else if (span > 1) value = h ? BatchOne : F128{8,0};
              else if (h < 2) value = {2u << h,0};
            }
            dense[f][j][h] = value;
          }
      }
      for (unsigned i = 0; i <= rounds; ++i) {
        BatchForestRound metadata[5]{};
        FoldedBatchRound a{};
        a.forests = count;
        a.metadata = uint64_t(metadata);
        a.endpoint_one = unsigned(!point[i].lo);
        const auto* axis = matrices + 50 * (a.endpoint_one ? 0 : point[i].lo-4);
        a.matrix = uint64_t(axis+25);
        a.forest_matrices = uint64_t(local);
        a.replies = uint64_t(values);
        a.states = uint64_t(states);
        a.global = uint64_t(global);
        a.slots = uint64_t(slots);
        a.equality = uint64_t(equality);
        a.phase = i == rounds ? BatchRoundFinish : i < axes ? BatchRoundForest : BatchRoundSlot;
        if (i) a.challenge = uint64_t(bound+i-1);
        if (i > axes) a.active_slots = ((count-1) >> (i-axes-1))+1;
        if (i >= axes && i < rounds)
          for (unsigned k = 0; k < (1u << (rounds-i-1)); ++k)
            equality[k] = batch_weight(point+i+1,rounds-i-1,k);
        for (auto& value : values) value = poison;
        BatchReplies replies{step(),values,0};
        if (batch_reduce_checked(b,step(),a,replies) != BatchStatus::Receipt) return 54;
        worker.op = ResidentOp::Round;
        worker.index = (uint64_t(b.layer) << 32) | i;
        worker.output = values;
        worker.capacity = 20;
        worker.front = &recycled;
        if (worker.run() != unsigned(BatchStatus::Stale)) return 77;
        worker.front = &front;
        if (worker.run()) return 37;
        replies = worker.replies;
        if (i > axes && (replies.written || worker.run() != unsigned(BatchStatus::Order)))
          return 73;
        if (i == axes && levels > 1) {
          ++front.aux[0].count;
          if (batch_live(b)) return 74;
          --front.aux[0].count;
        }
        for (unsigned f = 0; f < count; ++f) {
          const unsigned cols = b.shapes[f].columns, arity = batch_arity(b,f);
          const unsigned stop = axes-unsigned(b.layer && b.shapes[f].rows == 7);
          const bool native = i < cols || (i >= b.columns && i < stop);
          auto weight = batch_weight(point+axes,b.slot_log,f);
          if (stop < axes && i < stop) weight = f128_mul(weight,f128_add(BatchOne,point[stop]));
          metadata[f] = {weight,native ? BatchForestNative :
              i < stop ? BatchForestClaim : BatchForestChildren,
              !i ? BatchPreviousNone : i > stop ? BatchPreviousPadding :
              i <= cols || i > b.columns ? BatchPreviousNative : BatchPreviousNone,
              arity,unsigned(i == stop)};
          if (!native && i != stop) continue;
          const auto* source = axis+(arity == 2 ? 0 : 25);
          for (unsigned j = 0; j < 25; ++j) local[25*f+j] = source[j];
          auto& n = lengths[f];
          if (!native) {
            if (n != 1) return 38;
            for (unsigned h = 0; h < arity; ++h)
              if (!batch_equal(values[4*f+h],dense[f][0][h])) return 39;
          } else {
            n /= 2;
            unsigned vars = 0;
            while ((1u << vars) < n) ++vars;
            for (unsigned node = 0; node < arity; ++node) {
              F128 expected{};
              for (unsigned j = 0; j < n; ++j) {
                // A shorter forest has no variables in the padded column gap.
                const unsigned remaining = i < cols ? cols-i-1 : 0;
                const unsigned row = i < b.columns ? b.columns : i+1;
                auto product = f128_mul(batch_weight(point+i+1,remaining,j),
                    batch_weight(point+row,vars-remaining,j>>remaining));
                for (unsigned h = 0; h < arity; ++h)
                  product = f128_mul(product,fold(dense[f][2*j][h],dense[f][2*j+1][h],
                                                  {node ? node+1 : a.endpoint_one,0}));
                expected = f128_add(expected,product);
              }
              if (!batch_equal(expected,values[4*f+node])) return 40;
            }
            for (unsigned j = 0; j < n; ++j)
              for (unsigned h = 0; h < arity; ++h)
                dense[f][j][h] = fold(dense[f][2*j][h],dense[f][2*j+1][h],bound[i]);
          }
        }
        RawQuartic pending{};
        if (batch_round(b,step(),pending) == BatchStatus::Ok) return 3;
        if (!b.layer && i == b.columns) {
          BatchExit early{};
          BatchChildren unbound{};
          metadata[0].capture_children = 0;
          if (batch_last_bind(b,step(),early) == BatchStatus::Ok ||
              batch_children(b,early,unbound) == BatchStatus::Ok ||
              batch_reduce_checked(b,step(),a,replies) != BatchStatus::Geometry ||
              !batch_equal(states[0].children[0],poison) || !batch_equal(slots[0],poison)) return 5;
          metadata[0].capture_children = 1;
          metadata[0].arity = 1;
          if (batch_reduce_checked(b,step(),a,replies) != BatchStatus::Geometry) return 6;
          metadata[0].arity = batch_arity(b,0);
          auto missing = replies;
          missing.written = 0;
          if (batch_reduce_checked(b,step(),a,missing) != BatchStatus::Receipt) return 7;
        }
        // keep: (e) A draw cannot change between production, reduction and publication.
        if (i) {
          bound[i-1].lo ^= 1;
          if (batch_reduce_checked(b,step(),a,replies) != BatchStatus::Stale ||
              b.next != i || b.stage != BatchStage::Rounds) return 83;
          bound[i-1].lo ^= 1;
        }
        if (batch_reduce_checked(b,step(),a,replies) != BatchStatus::Ok ||
            batch_reduce_checked(b,step(),a,replies) != BatchStatus::Order) return 26;
        if (i == rounds && batch_round(b,step(),pending) == BatchStatus::Ok) return 8;
        if (i != rounds) {
          RawQuartic q{nullptr,poison,poison};
          // keep: (e) A reduced quartic cannot outlive the prime or arithmetic phase.
          const auto receipt_before = front.prime_receipt;
          const auto next = b.next;
          const auto prefix = b.prefix;
          F128 prior[6];
          for (unsigned j = 0; j < 6; ++j) prior[j] = global[j];
          auto refused = [&] {
            if (batch_round(b,step(),q) != BatchStatus::Stale || q.coefficients ||
                !batch_equal(q.local_claim,poison) || !batch_equal(q.prefix,poison) ||
                !batch_equal(b.prefix,prefix) || b.next != next || b.stage != BatchStage::Reduced) return false;
            for (unsigned j = 0; j < 6; ++j)
              if (!batch_equal(prior[j],global[j])) return false;
            return true;
          };
          if (i) {
            bound[i-1].hi ^= 1;
            if (!refused()) return 84;
            bound[i-1].hi ^= 1;
          }
          front.prime_receipt.cursor = nullptr;
          if (!refused()) return 78;
          front.prime_receipt = receipt_before;
          ++front.prime_receipt.position;
          if (!refused()) return 79;
          front.prime_receipt = receipt_before;
          front.step = bjc_bitz::Step::Splits;
          if (!refused()) return 80;
          front.step = bjc_bitz::Step::Forest;
          fixture.retired = 1;
          if (batch_round(b,step(),q) != BatchStatus::Stale) return 41;
          fixture.retired = 0;
          if (batch_round(b,step(),q) != BatchStatus::Ok) return 27;
          const auto zero = q.coefficients[0], one = batch_polynomial(q.coefficients,BatchOne);
          if (!batch_equal(fold(zero,one,point[i]),q.local_claim)) return 42;
          if (!b.layer && rounds == 1) {
            if (!batch_equal(q.local_claim,roots[0]) || !batch_equal(q.prefix,BatchOne)) return 2;
            for (unsigned x = 0; x <= 5; ++x) {
              const auto child = fold(mixed ? BatchOne : F128{8,0},
                                      mixed ? F128{8,0} : BatchOne,{x,0});
              if (!batch_equal(batch_polynomial(q.coefficients,{x,0}),child)) return 4;
            }
          }
        }
      }
      BatchExit exit{};
      BatchChildren children{};
      if (rounds) {
        bound[0].lo ^= 1;
        if (batch_last_bind(b,step(),exit) != BatchStatus::Stale || exit.step.owner) return 85;
        bound[0].lo ^= 1;
      }
      ++b.generation;
      if (batch_last_bind(b,step(),exit) != BatchStatus::Stale) return 9;
      --b.generation;
      if (batch_last_bind(b,step(),exit) != BatchStatus::Ok ||
          batch_last_bind(b,step(),exit) != BatchStatus::Order ||
          batch_children(b,exit,children) != BatchStatus::Ok) return 28;
      if (!b.layer && levels == 1) for (unsigned h = 0; h < 4; ++h) {
        const auto expected = h < batch_arity(b,0) ? dense[0][0][h] : BatchOne;
        if (!batch_equal(children.native->children[h],expected) ||
            !batch_equal(children.combined[h],expected)) return 11;
      }
      BatchReceipt checked[] = {receipt(0,BatchSite::Children,slots,4),
          receipt(1,BatchSite::Joint,bound,rounds),receipt(2,BatchSite::Selector,selector,2)};
      fixture.fault = 1;
      if (batch_apply_selector(b,children,checked) != BatchStatus::Stale) return 43;
      fixture.fault = 0;
      checked[1].complete = false;
      if (batch_apply_selector(b,children,checked) != BatchStatus::Receipt) return 12;
      checked[1].complete = true;
      if (batch_apply_selector(b,children,checked) != BatchStatus::Ok ||
          batch_apply_selector(b,children,checked) != BatchStatus::Stale) return 29;
    }
    if (batch_finish_leaves(b,step()) != BatchStatus::Ok) return 30;
    for (unsigned f = 0; f < count; ++f) {
      const auto expected = batch_combine(dense[f][0],4,selector);
      if (!batch_equal(b.leaves[f],expected) ||
          !batch_equal(storage[f][0][256],poison) || !batch_equal(storage[f][1][256],poison))
        return 31;
    }
    using namespace bjc_bitz;
    using namespace bjc_projection;
    Piece pieces[3] = {{Destination::WideNative,Weight::Offsets,0},
                       {Destination::Auxiliary,Weight::Auxiliary,1},
                       {Destination::Auxiliary,Weight::Auxiliary,2}};
    const SplitWindow reads[] = {{0,3,mixed,6,0,UINT64_MAX,0,0,64,1},
                                 {1,4,1,6,0,UINT64_MAX,0,0,64,1},
                                 {2,4,2,6,0,UINT64_MAX,0,0,64,1}};
    front.input.catalogue = fixture.source.catalogue = {reads,levels,2};
    Endpoint endpoints[3] = {{19,poison},{19,poison},{19,poison}};
    Projected checked[3]{}, scratch_pieces[2]{};
    Compiled claim{pieces,levels,poison,poison,endpoints,checked,3};
    F128 rows[1024], coefficients[8];
    for (unsigned i = 0; i < b.equations; ++i) {
      coefficients[i] = {11+i,7};
      if (b.identities[2*i].lo != i/3 ||
          b.identities[2*i+1].lo != (i+1 == b.equations ? 2 : i%3)) return 44;
    }
    BatchReceipt opened[] = {receipt(0,BatchSite::Leaves,b.leaves,count),
        receipt(1,BatchSite::Combination,coefficients,b.equations)};
    b.arithmetic_capacity = levels-1;
    if (batch_start_splits(b,front,rows,1024,opened,claim) != BatchStatus::Geometry) return 76;
    b.arithmetic_capacity = 20;
    --opened[1].count;
    if (batch_start_splits(b,front,rows,1024,opened,claim) != BatchStatus::Receipt) return 45;
    ++opened[1].count;
    worker.op = ResidentOp::Compile;
    worker.index = b.sequence;
    worker.output = rows;
    worker.capacity = 1024;
    worker.compiled = &claim;
    worker.receipts[0] = opened[0];
    worker.receipts[1] = opened[1];
    if (worker.run()) return 16;
    // keep: (c) Only the live terminal column is odd, including the singleton route.
    if (levels == 1) {
      const auto leaf = f128_mul(coefficients[0],f128_add(b.leaves[0],BatchOne));
      const auto parity = batch_weight(b.point,b.columns,mixed);
      if (!batch_equal(claim.value,f128_add(leaf,f128_mul(coefficients[1],parity)))) return 82;
    }
    BatchReceipt arithmetic[] = {receipt(0,BatchSite::Split,values,levels > 1 ? levels : 0),
                                 receipt(1,BatchSite::Normalize,&claim,levels)};
    if (batch_bind_arithmetic(b,front,claim,arithmetic) != BatchStatus::Order) return 18;
    // Keep the independent offset and empty-job checks on a separate cursor.
    const auto saved = front;
    Piece original[] = {pieces[0],{Destination::WideAdvice,Weight::Original,1}};
    Compiled control{original,2,{3,0},{4,0},endpoints,scratch_pieces,2};
    front.projected = scratch_pieces;
    for (unsigned i = 0; i < 2; ++i) scratch_pieces[i].piece = original[i];
    front.expected_jobs = 2;
    front.compiled = &control;
    front.tensors = nullptr;
    if (!fixture.split()) return 46;
    front = saved;
    fixture.source.catalogue = front.input.catalogue;
    for (unsigned table = 0; table < levels; ++table) {
      const U n = table ? front.aux[table-1].count*2 : 1;
      F128 scratch = poison;
      F128 expected{};
      for (unsigned f = 0; f < count; ++f) {
        const auto& term = b.terms[f];
        if (term.table != table) continue;
        const U width = U(1) << term.row_log;
        for (U j = 0; j < n*64; ++j) {
          const U col = table ? j/width : live[0];
          const auto mass = batch_weight(term.columns,term.column_log,col);
          const auto factor = f128_mul(term.rows[j%width],mass);
          if (col == live[f] && (j%width == 1 || (table && j%width == 0)))
            expected = f128_add(expected,factor);
        }
        if (table && !auxiliary_open(front.aux[table-1],term,live[f])) return 47;
      }
      Args args{};
      args.count = args.tiles = args.jobs = 1;
      args.p[Scratch] = U(&scratch);
      args.p[Reply] = U(values+table);
      if (table) {
        ++front.aux[table-1].count;
        if (front.split(args,19,1,table) != Status::Stale) return 55;
        --front.aux[table-1].count;
        ++front.aux[table-1].generation;
        if (front.split(args,19,1,table) != Status::Stale) return 49;
        --front.aux[table-1].generation;
      }
      if (front.split(args,19,1,table) != Status::Ok ||
          args.p[Packed] != (table ? U(front.aux[table-1].data) : U(fixture.packed)) ||
          front.reduced(values+table,1) != Status::Order) return 50;
      worker.op = ResidentOp::Project;
      worker.index = table;
      if (worker.run()) return 57;
      ++front.done.generation;
      if (front.reduced(values+table,1) != Status::Order) return 51;
      --front.done.generation;
      if (front.reduced(values+table,1) != Status::Ok ||
          !batch_equal(expected,values[table]) || batch_equal(expected,{})) return 52;
    }
    for (auto& r : arithmetic) {
      r.complete = false;
      if (batch_bind_arithmetic(b,front,claim,arithmetic) != BatchStatus::Receipt ||
          b.stage != BatchStage::Leaves) return 14;
      r.complete = true;
    }
    auto tamper = [&](F128& x, BatchStatus expected = BatchStatus::Leaf) {
      x.lo ^= 1;
      const auto status = batch_bind_arithmetic(b,front,claim,arithmetic);
      x.lo ^= 1;
      return status == expected && endpoints[0].piece == 19;
    };
    if (!tamper(values[levels-1],BatchStatus(unsigned(Status::Stale))) || !tamper(claim.value) || !tamper(claim.constant) ||
        !tamper(rows[0]) || !tamper(b.leaves[0]) || !tamper(b.identities[1]) ||
        !tamper(coefficients[b.equations-1])) return 19;
    pieces[0].weight = Weight::Original;
    if (batch_bind_arithmetic(b,front,claim,arithmetic) != BatchStatus::Leaf ||
        endpoints[0].piece != 19) return 20;
    pieces[0].destination = Destination::WideAdvice;
    if (batch_bind_arithmetic(b,front,claim,arithmetic) != BatchStatus::Leaf ||
        endpoints[0].piece != 19) return 58;
    pieces[0] = checked[0].piece;
    if (levels > 1) {
      const auto x = values[0];
      values[0] = values[1];
      values[1] = x;
      if (unsigned(batch_bind_arithmetic(b,front,claim,arithmetic)) != unsigned(Status::Stale)) return 59;
      values[1] = values[0];
      values[0] = x;
    }
    fixture.fault = 1;
    if (batch_bind_arithmetic(b,front,claim,arithmetic) != BatchStatus::Stale) return 17;
    fixture.fault = 0;
    worker.op = ResidentOp::Normalize;
    worker.index = b.sequence;
    worker.receipts[0] = arithmetic[0];
    worker.receipts[1] = arithmetic[1];
    if (worker.run() ||
        front.step != Step::Complete || b.stage != BatchStage::Complete ||
        batch_bind_arithmetic(b,front,claim,arithmetic) != BatchStatus::Order) return 15;
    // keep: (e) A replay receipt must come from this ticket's completed arithmetic.
    const auto& id = front.input.expected;
    CompletionKey key{id.proof,id.generation,id.source,front.input.bits.p[0],front.input.bits.p[3]};
    auto finish = [&] { return completion_status(worker,&fixture.fault,key); };
    if (finish()) return 87;
    for (auto* field : {&key.ticket,&key.generation,&key.source,&key.primary,&key.secondary}) {
      ++*field;
      if (finish() != unsigned(Status::Stale)) return 88;
      --*field;
    }
    b.stage = BatchStage::Leaves;
    if (finish() != unsigned(Status::Order)) return 89;
    b.stage = BatchStage::Complete;
    fixture.fault = unsigned(Status::Residual);
    if (finish() != fixture.fault) return 90;
    for (unsigned i = 0; i < levels; ++i)
      if (endpoints[i].piece != i || !batch_equal(endpoints[i].value,values[i])) return 53;
  }
  return 0;
}
} // namespace bjc_tree
