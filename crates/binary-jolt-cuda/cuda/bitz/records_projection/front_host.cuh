#pragma once
#include "bitz/tree/folded_batch.cuh"
#include "bitz/query.cuh"

namespace bjc_bitz {
struct Fixture {
  unsigned fault = 0, retired = 0, reason = 0;
  U packed[4]{2}, native[16]{}, classes[20]{}, rects[10]{};
  PrimeWord payload[8]{}, terminal[4]{}, tiles[4]{}, final[2]{}, query_scratch[10+512+1024]{};
  bjc_intervals::Span spans[3][3]{};
  Scatter source{};
  Arithmetic a{};
  Trial trial{};
  U equations[30]{}, terms[24]{}, recipe[12]{0,1,0,1,0,0,2,1,7,0,3,1};

  unsigned run(bool mixed, bool auxiliary, bool third = false, const CoefficientJobs* admitted = nullptr, bool singleton = false) {
    const Identity id{31,17,4,5,6,7,8,9,2,10};
    source = {id,{}, {},&fault,&retired,true};
    trial = {};
    Search search;
    PrimeMeter meter{};
    const PrimeWord q{~U(0),(U(1)<<43)-1};
    PrimePlan plan{q,q,0,0,0,0,{{q,{23,23,22,23}}},U(1)<<32,25,128,{},0,1,{}};
    auto bits_view = source.bits;
    auto columns_view = source.m;
    CoefficientJobs jobs{equations,terms,recipe,30,24,12,2};
    auto start = [&](Arithmetic& front, ArithmeticShape shape) {
      return front.begin({&source,id,shape,bits_view,columns_view,&fault,&retired,
                          source.catalogue,source.workspace},trial,meter,search,plan,jobs);
    };
    Arithmetic empty{};
    if (start(empty,{}) != Status::Ok || empty.step != Step::Complete) return 1;
    const unsigned bits = third ? 10 : auxiliary ? 9 : 8;
    const ArithmeticShape shape{1,bits,2,bits-7,U(mixed),1,
                                {auxiliary || singleton ? 8u : 7u,third ? 8u : 7u,7},4,{bits,bits-1,bits-2}};
    source.catalogue.classes = 2;
    PrimeWord triples[18]{}, coords[3]{}, equality[2]{}, inner_coords[7]{}, point[10]{};
    auto& rho = inner_coords[0];
    PrimeWord state[2048]{}, weights[6]{}, metadata[1026]{}, reductions[2], wires[33]{};
    source.workspace = {final,tiles,query_scratch+bits+(U(1) << (bits-1)),2,3,
        U(triples),0,0,U(equality),U(coords),U(&rho),U(weights),U(state),U(metadata),U(point),U(query_scratch),U(1)<<(bits-1),U(1)<<bits,
        wires,reductions,33,2,auxiliary ? reinterpret_cast<U*>(payload) : nullptr,auxiliary ? 16u : 0u};
    auto& view = source.bits;
    view = {{U(mixed ? native : packed),U(classes),U(rects),mixed ? U(packed) : 0},
            2,0,1};
    if (mixed) {
      source.m.slab = U(native);
      for (auto& t : source.m.trace) t = U(native+8);
      source.m.active = 2;
      source.m.rows = U(native+4);
      source.m.advice = 8;
      source.m.fault = U(&fault);
    }
    for (unsigned i = 0; i < 2; ++i) {
      auto* c = classes + 10*i;
      c[2] = 1;
      c[4] = 128;
      c[5] = i == unsigned(mixed) ? 0 : 16;
      c[0] = !mixed && i ? 16 : 0;
      auto* r = rects + 5*i;
      r[0] = i;
      r[2] = r[3] = bits-1;
      r[4] = (1u << (bits-1))*i;
    }
    if (!mixed) classes[15] = 0;
    bits_view = source.bits;
    columns_view = source.m;
    for (auto* field : {&source.id.proof,&source.id.generation,&source.id.source,
                        &source.id.rows,&source.id.slab,&source.id.placement,&source.id.active,
                        &source.bits.p[0],&source.m.trace[1],&source.m.rows}) {
      ++*field;
      Arithmetic crossed{};
      if (start(crossed,shape) != Status::Stale) return 2;
      --*field;
    }
    retired = 1;
    if (start(a,shape) != Status::Stale) return 3;
    retired = 0;
    a = {};
    source.complete = false;
    if (start(a,shape) != Status::Stale) return 4;
    source.complete = true;
    a = {};
    --jobs.recipe_words;
    if (start(a,shape) != Status::BadPlan) return 41;
    ++jobs.recipe_words;
    if (admitted) jobs = *admitted;
    a = {};
    if (start(a,shape) != Status::Ok || a.selected.joint.bits != 23 ||
        a.selected.joint.end != (U(1)<<30) || a.prime_receipt.cursor != &trial ||
        a.prime_receipt.position != trial.position()) return 5;
    const auto& p = a.selected.prime;
    const auto enc = [&](U k) { return prime_encode({k,0},p); };
    if (!admitted && (!prime_zero(prime_sub_raw({equations[0],equations[1]},enc(7))) ||
        !prime_zero(prime_sub_raw({terms[0],terms[1]},enc(6))))) return 42;
    const PrimeWord eta[] = {p.r,enc(3)};
    rho = enc(2);
    coords[0] = enc(4); coords[1] = eta[0]; coords[2] = eta[1];
    auto* wire = wires;
    if (jobs.equation_words < 30 || jobs.term_words < 24) return 47;
    auto* block = classes+10*mixed;
    block[2] = block[3] = block[8] = 2;
    U saved[54];
    for (unsigned i = 0; i < 54; ++i) saved[i] = i < 30 ? jobs.equations[i] : jobs.terms[i-30];
    bjc_tree::affine_fixture(jobs.equations,jobs.terms,p);
    packed[1] = 1;
    bjc_tree::ForestBank banks[5]{};
    bjc_tree::ResidentNode node{};
    // keep: (b) A dependent node and a cancelled M read preserve the first failure.
    unsigned failure = 0;
    bjc_records::latch(&failure,unsigned(Status::Work));
    if (node.admit(&failure,0)) return 55;
    bjc_records::PlacedM invalid{};
    invalid.fault = U(&failure);
    invalid.reject();
    if (failure != unsigned(Status::Work) || failure == unsigned(bjc_tree::BatchStatus::Stale)) return 56;
    auto& compact = node.source.outer;
    compact = {p,{view.p[0],U(classes),U(jobs.equations),U(jobs.terms),U(coords),0,0,U(equality),
                  U(tiles),0,0,U(triples)}, {6,2,2,2,0,1,1,2},{},CompactOperation::FirstRound,0,0};
    node.front = &a;
    node.banks = banks;
    node.generation = 17;
    node.op = bjc_tree::ResidentOp::Statistics;
    node.statistics = {17,Phase::Outer,0,nullptr,coords,tiles,2,reductions,wire,Statistics::BlockSums,&a.prime_receipt};
    auto run = [&](bjc_tree::ResidentOp op) {
      node.op = op;
      const auto result = node.run();
      node.op = bjc_tree::ResidentOp::Statistics;
      return result;
    };
    const auto produce = [&] { return run(bjc_tree::ResidentOp::ProduceStatistics); };
    const auto prepare = [&] { return run(bjc_tree::ResidentOp::PrepareStatistics); };
    // keep: (e) Neither packet geometry nor a spare rectangle can extend a lease.
    for (U wrong : {1u,3u}) {
      compact.n[1] = wrong;
      if (produce() != unsigned(Status::BadPlan)) return 52;
    }
    compact.n[1] = 2;
    compact.n[7] = node.statistics.count = 4096;
    if (produce() != unsigned(Status::BadPlan)) return 53;
    compact.n[7] = node.statistics.count = 2;
    // keep: (e) A wrapper alone cannot certify statistics or redirect a completed packet.
    if (node.run() != unsigned(Status::Stale) || produce() != unsigned(Status::Stale) || prepare()) return 48;
    // keep: (e) Changing the endpoint branch or replacing a bank invalidates both nodes.
    coords[0] = {};
    compact.endpoint_one = 1;
    if (!produce()) return 57;
    compact.endpoint_one = 0;
    coords[0] = enc(4);
    coords[2] = enc(5);
    if (!produce()) return 69;
    coords[2] = eta[1];
    compact.n[6] = 2;
    if (!produce()) return 65;
    compact.n[6] = 1;
    compact.p[11] = U(state);
    if (!produce()) return 58;
    compact.p[11] = U(triples);
    if (produce() || produce() != unsigned(Status::Order)) return 59;
    coords[0] = enc(5);
    if (!node.run() || a.rounds.index || !prime_zero(wire[0])) return 60;
    coords[0] = enc(4);
    PrimeWord substitute[4]{};
    node.statistics.pairs = substitute;
    if (node.run() != unsigned(Status::Stale)) return 49;
    node.statistics.pairs = tiles;
    // keep: (e) A bad source geometry must survive a dependent node's refusal.
    a.input.shape.dimensions[0] = 0;
    bjc_records::latch(&reason,node.run());
    a.input.shape.dimensions[0] = bits;
    if (node.admit(&reason,0) || reason != unsigned(Status::BadPlan)) return 76;
    auto stale = a.prime_receipt;
    node.statistics.receipt = &stale;
    if (!node.run()) return 43;
    node.statistics.receipt = &a.prime_receipt;
    a.selected.prime.q.lo ^= 2;
    if (!node.run()) return 44;
    a.selected.prime.q.lo ^= 2;
    const auto outer_start = a.rounds;
    for (unsigned j = 0; j < 2; ++j)
      final[j] = prime_decode(prime_add(tiles[j],tiles[j+2],p),p);
    const PrimeWord abc[] = {{2,0},{3,0},{4,0},{5,0},{3,0},{11,0}};
    auto* lambdas = inner_coords+1;
    const FormConstant forms[] = {{1,p.r,p.r},{3,p.r,p.r},{4,p.r,p.r},{5,p.r,p.r}};
    InnerWriter writer;
    if (node.run() ||
        !prime_zero(prime_sub_raw(wire[0],prime_sub_raw(p.q,{7,0}))) ||
        wire[1].lo != 7 || wire[1].hi || !prime_zero(wire[2])) return 14;
    a.rounds = outer_start;
    const PrimeWord first[] = {wire[0],wire[1],wire[2]};
    for (unsigned j = 0; j < 3; ++j) wire[j] = {};
    node.statistics = {17,Phase::Outer,0,nullptr,coords,final,1,nullptr,wire,Statistics::Final,
                       &a.prime_receipt};
    compact.n[7] = 1;
    compact.p[9] = U(final);
    const PrimeWord expected[] = {final[0],final[1]};
    final[0] = final[1] = {};
    if (node.run() != unsigned(Status::Stale) || prepare() || produce() || node.run()) return 45;
    for (unsigned j = 0; j < 2; ++j)
      if (!prime_zero(prime_sub_raw(final[j],expected[j]))) return 50;
    block[2] = 1;
    block[3] = block[8] = 0;
    packed[1] = 0;
    for (unsigned j = 0; j < 3; ++j)
      if (!prime_zero(prime_sub_raw(wire[j],first[j]))) return 46;
    if (a.rounds.outer(17,&rho,abc,3,eta,1,writer) != Status::BadPlan ||
        a.rounds.outer(17,&rho,abc,5,eta,2,writer) != Status::BadPlan ||
        a.rounds.outer(17,&rho,abc,6,eta,1,writer) != Status::BadPlan || writer.step) return 15;
    if (a.rounds.outer(17,&rho,abc,6,eta,2,writer) != Status::Ok ||
        a.rounds.start_inner(17,writer,lambdas,6,forms,4,bits) != Status::Ok) return 6;
    for (unsigned i = 0; i < 6; ++i)
      if (!prime_zero(prime_sub_raw(writer.packet.canonical[i],abc[i])) ||
          !prime_zero(prime_sub_raw(lambdas[i],enc(i+2)))) return 17;
    point[0] = enc(3);
    if (mixed) point[bits-1] = p.r;
    // Two live coefficients of 32 at lambda=2 and rho=2 give 128 X,
    // then the prefix has mass 384 at a single Boolean vertex.
    block[3] = block[8] = block[9] = 1;
    jobs.equations[6] = 2;
    jobs.equations[10] = jobs.equations[14] = 0;
    for (unsigned j = 0; j < 2; ++j) {
      jobs.terms[4*j] = j;
      const auto coefficient = prime_encode(enc(32),p);
      jobs.terms[4*j+2] = coefficient.lo;
      jobs.terms[4*j+3] = coefficient.hi;
    }
    for (unsigned i = 0; i < bits; ++i) {
      const bool high = !i || (i == bits-1 && mixed);
      const PrimeWord slope = !i ? PrimeWord{128,0} : high ? PrimeWord{} : prime_sub_raw(p.q,{768,0});
      const PrimeWord stats[] = {{high ? 0u : 384u,0},{i ? 384u : 0u,0}};
      auto& query = node.source.inner;
      query.p[0] = view.p[0];
      query.p[10] = view.p[3];
      query.p[6] = U(weights);
      query.p[11] = U(metadata);
      query.constants = p;
      query.p[1] = U(classes);
      query.p[2] = U(jobs.equations);
      query.p[3] = U(jobs.terms);
      query.p[4] = U(rects);
      query.p[5] = U(&rho);
      query.p[7] = U(state);
      query.p[8] = U(query_scratch);
      query.max_width = U(1) << (bits-1);
      query.classes = query.rectangles = 2;
      query.log_slots = query.tiles = 1;
      query.log_bits = bits;
      query.bound = i;
      query.operation = 5;
      query.columns = 2*query.max_width;
      wire += 3;
      node.index = i;
      node.statistics = {17,Phase::Inner,i,i ? point+i-1 : nullptr,nullptr,bjc_query::scratch(query),3,reductions,wire,
                         Statistics::BlockSums,&a.prime_receipt};
      query.classes = 1;
      if (produce() != unsigned(Status::BadPlan)) return 54;
      query.classes = 2;
      // keep: (b) Reusing a buffer at the next index requires a new projection operation.
      if (!i) {
        if (prepare() != unsigned(Status::Stale)) return 66;
        if (run(bjc_tree::ResidentOp::QueryColumns)) return 67;
        --a.query_columns.generation;
        if (prepare() != unsigned(Status::Stale)) return 75;
        ++a.query_columns.generation;
        // keep: (e) Mutating a draw after column publication cannot certify stale columns.
        for (auto& draw : inner_coords) {
          draw.lo ^= 1;
          if (prepare() != unsigned(Status::Stale)) return 71;
          draw.lo ^= 1;
        }
      }
      if (node.run() != unsigned(Status::Stale) || a.rounds.index != i ||
          produce() != unsigned(Status::Stale) || prepare()) return 51;
      --query.max_width;
      query.p[8] += sizeof(PrimeWord);
      if (!produce()) return 68;
      ++query.max_width;
      query.p[8] -= sizeof(PrimeWord);
      query.p[7] = U(metadata);
      if (!produce()) return 61;
      query.p[7] = U(state);
      if (i) {
        point[i-1].lo ^= 1;
        if (!produce()) return 62;
        point[i-1].lo ^= 1;
      }
      rho.lo ^= 1;
      if (!produce()) return 70;
      rho.lo ^= 1;
      if (produce()) return 63;
      // keep: (e) Neither the preceding wire nor an overlapping reduction is writable.
      const auto old = wire[-3];
      node.statistics.wire = wire-3;
      if (node.run() != unsigned(Status::BadPlan) || !prime_zero(prime_sub_raw(old,wire[-3]))) return 72;
      node.statistics.wire = wire;
      node.statistics.scratch = node.statistics.pairs+1;
      if (node.run() != unsigned(Status::BadPlan) || a.rounds.index != i) return 73;
      node.statistics.scratch = reductions;
      if (i) {
        const auto before = wire[0];
        point[i-1].lo ^= 1;
        if (!node.run() || a.rounds.index != i || !prime_zero(prime_sub_raw(before,wire[0]))) return 64;
        point[i-1].lo ^= 1;
      }
      if (node.run() || !prime_zero(prime_sub_raw(wire[0],stats[0])) ||
          !prime_zero(prime_sub_raw(wire[1],stats[1])) || !prime_zero(prime_sub_raw(wire[2],slope))) return 7;
    }
    for (unsigned i = 0; i < 54; ++i) (i < 30 ? jobs.equations[i] : jobs.terms[i-30]) = saved[i];
    block[3] = block[8] = block[9] = 0;
    point[0] = enc(4);
    if (a.tensor(point,bits,enc(128),{3,0}) != Status::Stale) return 13;
    point[0] = enc(3);
    if (a.tensor(point,bits,enc(128),{3,0}) != Status::Ok) return 8;
    PrimeWord subsets[8192];
    for (auto& x : payload) x = {~U(0),~U(0)};
    U offset = 0;
    for (unsigned i = 0; i < shape.levels; ++i) {
      BitzTensorSubsetArgs table{};
      BitzResidentColumnArgs columns{};
      BitzBitViewArgs aux{{i ? U(a.previous) : 0,0,0,0},0,0,0};
      const bool last = i+1 == shape.levels;
      auto* out = last ? terminal : payload;
      auto* result = last ? terminal : payload+offset;
      if (i) {
        auto crossed = aux;
        crossed.bit_offset = 64;
        if (a.partials(shape.row_log[i],crossed,subsets,reinterpret_cast<U*>(out),
                       last ? 0 : 2*offset,table,columns) != Status::BadPlan) return 11;
      }
      if (a.partials(shape.row_log[i],aux,subsets,reinterpret_cast<U*>(out),last ? 0 : 2*offset,table,columns)
          != Status::Ok) return 9;
      const unsigned count = third && !i ? 4 : singleton ? 1 : 2;
      SerialGroup group;
      const unsigned live = mixed ? count/2 : 0;
      bjc_intervals::Map map{spans[i],3,0,0,0};
      if (!map.append(live,0) || !map.append(live+1,1) || !map.append(count,0) ||
          map.work != 1) return 20;
      for (auto& x : terminal) x = {~U(0),~U(0)};
      node.op = bjc_tree::ResidentOp::Columns;
      node.index = i;
      banks[2*i].initial = map;
      auto invalid = table;
      invalid.blocks = 0;
      auto no_grid = columns;
      no_grid.blocks = 0;
      if (a.advance(shape.row_log[i],result,count) != Status::Order ||
          a.run_partials(invalid,columns,map,group) != Status::BadPlan ||
          a.run_partials(table,no_grid,map,group) != Status::BadPlan ||
          node.run() ||
          a.run_partials(table,columns,map,group) == Status::Ok) return 16;
      for (unsigned j = 0; j < count; ++j)
        if (result[j].lo != (j == unsigned(mixed)*count/2 ? 3u : 0u) ||
            result[j].hi) return 10;
      const auto completion = a.done;
      ++a.done.generation;
      if (a.advance(shape.row_log[i],result,count) != Status::Order) return 18;
      a.done = completion;
      if (a.advance(shape.row_log[i],result,count) != Status::Ok ||
          a.advance(shape.row_log[i],result,count) == Status::Ok) return 19;
      if (!last) offset += count;
    }
    // keep: (b) WHIR commits the padding of every reused auxiliary lease.
    if (auxiliary) for (U i = offset; i < 8; ++i) if (!prime_zero(payload[i])) return 74;
    return 0;
  }

  bool split() {
    using namespace bjc_projection;
    const bool mixed = source.m.slab != 0;
    const SplitWindow reads[] = {{0,3,U(mixed),6,0,UINT64_MAX,0,0,64,1},
                                 {1,2,U(mixed),6,0,UINT64_MAX,64,0,64,1}};
    a.input.shape.levels = 1;
    a.input.catalogue = source.catalogue = {reads,2,2};
    F128 rows[128] = {{5,0},{7,0}}, columns[3]{}, scratch[2]{};
    if (mixed) columns[a.input.shape.bits-8] = {1,0};
    const TensorTerm tensor{0,7,a.input.shape.bits-7,rows,columns};
    a.tensors = &tensor;
    Args args{};
    args.tiles = 1;
    args.jobs = 2;
    args.p[Scratch] = U(scratch);
    args.p[Reply] = U(a.splits);
    if (source.m.slab && (!source.m.span(0,0,1) || source.m.span(0,1,1) ||
        source.m.span(0,source.m.advice,1))) return false;
    if (a.split(args,37,2) != Status::BadPlan || a.split(args,38,1) != Status::BadPlan) return false;
    if (a.split(args,38,2) != Status::Ok || args.source != Source::Placed ||
        args.p[Packed] != U(packed)) return false;
    SerialGroup workers;
    if (a.reduced(a.splits,2) != Status::Order || a.run_split(workers) != Status::Ok ||
        a.run_split(workers) != Status::Order) return false;
    return a.reduced(scratch,2) == Status::Order &&
           a.reduced(a.splits,1) == Status::Order && a.reduced(a.splits,2) == Status::Ok &&
           a.splits->lo == 7 && !a.splits->hi && !a.splits[1].lo && !a.splits[1].hi && !fault;
  }
};
}

#include "catalogue_host.cuh"
