#include "projection.cuh"

using namespace bjc_projection;

extern "C" void binary_jolt_bitz_records_projection_host(const Args* request) {
  const auto& a = *request;
  for (U task = 0; task < a.count * a.tiles; ++task) {
    F128 sum{};
    for (U lane = 0; lane < Threads; ++lane)
      sum = f128_add(sum, split_partial(a, task, lane, Threads));
    a.scratch()[task] = sum;
  }
  for (U job = 0; job < a.jobs; ++job)
    a.replies()[job] = split_reply(a, job, 0, 1);
}

#include "bitz/schedule.cuh"

#define BJC_DUPLEX_HOST
#define __host__
#define __device__
#define __forceinline__ inline
#include "sha3.cuh"
#undef __forceinline__
#undef __device__
#undef __host__
#undef BJC_DUPLEX_HOST
#include "bitz/tape.cuh"
#include <new>

using bjc::PrimeWord;

namespace {
using namespace bjc_bitz;

struct Trial {
  const PrimeWord* draws;
  unsigned length, next;
  uint64_t accept_from, nonce, lanes[25], selected = 0;

  Status check_nonce(unsigned bits, uint64_t n) {
    lanes[1] = nonce = n;
    bjc::keccak_f1600(lanes);
    return (lanes[0] & ((uint64_t(1) << bits) - 1)) ? Status::GrindFailed : Status::Ok;
  }

  Status draw(PrimeWord& word) {
    if (!length) return Status::Transcript;
    if (nonce < accept_from) {
      // A tape of rejected candidates spends the real trial reservation.
      word = draws[0];
    } else {
      if (next == length) return Status::Transcript;
      word = draws[next++];
    }
    return Status::Ok;
  }

  uint64_t position() const { return next + 1; }

  Status bind(PrimeWord q) {
    selected = q.lo;
    return Status::Ok;
  }
};

struct Search {
  Status least(const Trial& snapshot, uint64_t first, Site site, SearchResult& hit) const {
    for (auto base = first; base < site.end; base += 8) {
      const auto count = site.end - base < 8 ? site.end - base : 8;
      for (auto i = count; i; --i) {
        auto probe = snapshot;
        ++hit.queries;
        if (probe.check_nonce(site.bits,base+i-1) == Status::Ok) {
          hit.found = true;
          hit.nonce = base+i-1;
        }
      }
      if (hit.found) break;
    }
    return Status::Ok;
  }
};

struct InnerWriter {
  unsigned step = 0;
  AbsorbedClaims packet{};
  bool fail = false;

  uint64_t position() const { return step; }
  const AbsorbedClaims& absorbed() const { return packet; }
  Status absorb_claims(uint64_t epoch, const PrimeWord* canonical, unsigned count) {
    if (step++ || count > 3 * AbsorbedClaims::MaxEquations) return Status::Order;
    packet = {epoch,step,count,{}};
    for (unsigned i = 0; i < count; ++i) packet.canonical[i] = canonical[i];
    return Status::Ok;
  }

  Status grind(Site site) { return step++ == 1 && !fail && site.bits ? Status::Ok : Status::Order; }
  Status challenge_vector(PrimeWord* values, unsigned count, const PrimeConstants& p) {
    if (step++ != 2 || count != packet.count) return Status::Order;
    for (unsigned i = 0; i < count; ++i) values[i] = prime_encode({i+2,0},p);
    return Status::Ok;
  }
};
}

extern "C" unsigned binary_jolt_bitz_trial_host(const bjc_bitz::PrimePlan* plan,
    const PrimeWord* draws, unsigned length, const uint64_t* params,
    bjc::PrimeConstants* prime, uint64_t* receipt) {
  using namespace bjc_bitz;
  Trial cursor{draws,length,0,params[4],0,{}};
  cursor.lanes[24] = params[7];
  PrimeMeter meter{{params[0],0},{params[1],0},{params[2],0},{params[3],0},8,plan->rate,plan->rate};
  Search search;
  Selection result{};
  QueryLedger ledger{};
  if (params[5] != plan->projection || params[6] != prime_zero(prime_sub_raw(plan->low,plan->high))) return unsigned(Status::BadPlan);
  Status single_cause{};
  const auto status = select_prime(cursor,meter,search,*plan,ledger,result,
                                   single_cause);
  if (status == Status::Ok) *prime = result.prime;
  receipt[0] = result.nonce;
  receipt[1] = cursor.next;
  receipt[2] = result.joint.bits;
  receipt[3] = result.outer.bits;
  receipt[4] = result.lambda.bits;
  receipt[5] = result.inner.end;
  receipt[6] = ledger.nonce_queries;
  receipt[7] = ledger.discarded;
  receipt[8] = meter.remaining.lo;
  receipt[9] = cursor.selected;
  receipt[10] = unsigned(single_cause);
  return unsigned(status);
}

extern "C" unsigned binary_jolt_bitz_round_host(const bjc::PrimeConstants* p, PrimeWord tau,
    const PrimeWord* stats, PrimeWord* wire) {
  using namespace bjc_bitz;
  Rounds rounds{*p, 7, Phase::Outer, 0, 1, {}, 1};
  const auto x = prime_encode(tau,*p);
  if (rounds.round(6,Phase::Outer,0,nullptr,&x,stats,wire) != Status::Stale) return 1;
  if (rounds.round(7,Phase::Outer,0,nullptr,&x,stats,wire) != Status::Ok) return 2;
  if (rounds.round(7,Phase::Outer,0,nullptr,&x,stats,wire) != Status::Order) return 3;
  Rounds singleton{*p, 9, Phase::Outer, 0, 0, {}, 1};
  singleton.lambda = {1,256};
  PrimeWord abc[3]{{2,0},{3,0},{5,0}};
  InnerWriter writer;
  PrimeWord lambdas[3]{};
  const auto two = prime_encode({2,0},*p), three = prime_encode({3,0},*p);
  const FormConstant forms[] = {{0,p->r,two},{2,two,three}};
  auto start = [&] { return singleton.start_inner(9,writer,lambdas,3,forms,2,0); };
  auto bad = singleton;
  if (bad.outer(9,nullptr,abc,3,&p->r,1,writer) != Status::Residual ||
      bad.start_inner(9,writer,lambdas,3,forms,2,0) != Status::Order || writer.step != 1) return 4;
  writer = {};
  if (start() != Status::Order || writer.step) return 5;
  abc[2] = {6,0};
  if (singleton.outer(9,nullptr,abc,3,&p->r,1,writer) != Status::Ok) return 6;
  auto aborted = singleton;
  writer.fail = true;
  if (aborted.start_inner(9,writer,lambdas,3,forms,2,0) != Status::Order ||
      aborted.start_inner(9,writer,lambdas,3,forms,2,0) != Status::Order ||
      writer.step != 2) return 7;

  // keep: (e) A draw needs a fresh receipt for the exact absorbed packet.
  for (unsigned which = 0; which < 5; ++which) {
    Rounds replay{*p, 9, Phase::Outer, 0, 0, {}, 1};
    writer = {};
    if (replay.outer(9,nullptr,abc,3,&p->r,1,writer) != Status::Ok) return 9;
    auto other = writer;
    if (which == 0) writer.packet.canonical[1].lo ^= 1;
    if (which == 1) ++writer.packet.generation;
    if (which == 2) writer.packet.count = 0;
    if (which == 3) ++writer.step;
    auto& used = which == 4 ? other : writer;
    const auto before = used.step;
    if (replay.start_inner(9,used,lambdas,3,forms,2,0) != Status::Stale ||
        used.step != before) return 10;
  }
  singleton = {*p, 9, Phase::Outer, 0, 0, {}, 1};
  singleton.lambda = {1,256};
  writer = {};
  if (singleton.outer(9,nullptr,abc,3,&p->r,1,writer) != Status::Ok) return 11;
  abc[1] = {}; // Reusing the source buffer cannot change the absorbed values.
  if (start() != Status::Ok || start() != Status::Order || writer.step != 3) return 8;
  // 2*2 + 3*3 + 4*6 - 2*1*2 - 4*2*3 = 9.
  return unsigned(singleton.inner(9,nullptr,three,{3,0}));
}

#include <initializer_list>
#include "front_host.cuh"
#include "forest_host.cuh"

extern "C" unsigned binary_jolt_bitz_writer_host(uint64_t* equations, uint64_t* terms,
    const uint64_t* recipe, const uint64_t* lengths, uint64_t* partials) {
  using namespace bjc_bitz;
  if (!partials) return 1;
  Fixture fixture;
  CoefficientJobs jobs{};
  if (lengths) jobs = {equations,terms,recipe,lengths[0],lengths[1],lengths[2],lengths[3]};
  const auto result = fixture.run(false,true,false,lengths ? &jobs : nullptr);
  if (result) return result;
  if (fixture.a.step != Step::Forest || fixture.a.aux[0].count != 2) return 2;
  for (unsigned i = 0; i < 2; ++i) {
    const auto field = fixture.a.aux[0].data[i];
    partials[2*i] = field.lo;
    partials[2*i+1] = field.hi;
  }
  partials[4] = fixture.a.selected.joint.bits;
  partials[5] = fixture.a.selected.joint.end;
  partials[6] = fixture.reason;
  return 0;
}


// keep: (d) Run the production packets on borrowed host storage at the WHIR cut.
namespace bjc_tree {
extern "C" uint64_t binary_jolt_bitz_front_size_host() { return sizeof(FrontStorage); }

extern "C" uint64_t binary_jolt_bitz_forest_size_host(unsigned pieces) { return forest_bytes(pieces); }

extern "C" unsigned binary_jolt_bitz_front_host(void* node, void* front, unsigned* fault,
    const bjc_bitz::PrimePlan* prime, const FrontPlan* plan, const BatchPlan* batch,
    const ForestLease* leases, const ForestArgs* args) {
  using namespace bjc_bitz;
  ForestSetup setup{};
  if (!front || !fault || !prime || !plan || !new_forest(setup,node,batch,leases,args) ||
      plan->tape != args->tape) return unsigned(Status::BadPlan);
  if (*fault) return *fault;
  auto& writer = *new(node) ForestWriter{};
  writer.initialize(setup);
  auto& storage = *new(front) FrontStorage{};
  storage.plan = *plan;
  auto& tape = *reinterpret_cast<Tape*>(plan->tape);
  NonceSearch search{};
  auto& n = writer.node;
  auto status = storage.begin(n,fault,*prime,tape,search);
  if (status != Status::Ok) bjc_records::latch(fault,unsigned(status));
  auto run = [&](ResidentOp op, uint64_t i) {
    if (*fault) return;
    const auto packet = storage.packet(n,fault,op,i,tape);
    if (packet != Status::Ok) bjc_records::latch(fault,unsigned(packet));
    if (n.admit(fault,unsigned(op))) {
      const auto result = n.complete(n.run());
      if (result) bjc_records::latch(fault,result);
    }
  };
  for (unsigned phase = 0; phase < 2 && !*fault; ++phase) {
    if (phase) run(ResidentOp::QueryColumns,0);
    const auto count = phase ? plan->bits_log : plan->slots;
    for (uint64_t i = 0; i < count && !*fault; ++i) {
      run(ResidentOp::PrepareStatistics,i);
      run(ResidentOp::ProduceStatistics,i);
      run(ResidentOp::Statistics,i);
    }
  }
  for (uint64_t i = 0; i < plan->levels && !*fault; ++i) run(ResidentOp::Columns,i);
  return *fault;
}

extern "C" unsigned binary_jolt_bitz_forest_step_host(void* node, unsigned* fault,
    unsigned op, uint64_t index) {
  if (!node || !fault || op < unsigned(ResidentOp::Roots) || op > unsigned(ResidentOp::Normalize))
    return unsigned(bjc_bitz::Status::BadPlan);
  if (*fault) return *fault;
  auto& writer = *static_cast<ForestWriter*>(node);
  const auto& n = writer.node;
  if (!n.front || n.front->input.fault != fault || !writer.args.tape)
    return unsigned(bjc_bitz::Status::Stale);
  auto& tape = *reinterpret_cast<bjc_bitz::Tape*>(writer.args.tape);
  const auto resident_op = static_cast<ResidentOp>(op);
  auto status = writer.prepare(tape, resident_op, index);
  if (status) {
    bjc_records::latch(fault, status);
    return *fault;
  }
  if (!writer.node.admit(fault, op)) return *fault;
  status = writer.node.run();
  if (status) {
    bjc_records::latch(fault, status);
    return *fault;
  }
  if (resident_op == ResidentOp::Round) {
    const auto reduced = writer.reduce();
    if (reduced != BatchStatus::Ok) {
      bjc_records::latch(fault, unsigned(reduced));
      return *fault;
    }
  }
  status = writer.publish(tape);
  if (status) bjc_records::latch(fault, status);
  return *fault;
}

extern "C" unsigned binary_jolt_bitz_forest_bind_round_host(void* node, unsigned* fault,
    unsigned round, uint64_t rho_lo, uint64_t rho_hi) {
  if (!node || !fault) return unsigned(bjc_bitz::Status::BadPlan);
  if (*fault) return *fault;
  auto& writer = *static_cast<ForestWriter*>(node);
  const auto status = writer.set_shared_bound(round, F128{rho_lo, rho_hi});
  if (status) bjc_records::latch(fault, status);
  return *fault;
}

extern "C" unsigned binary_jolt_bitz_forest_apply_selector_host(void* node, unsigned* fault,
    uint64_t s0_lo, uint64_t s0_hi, uint64_t s1_lo, uint64_t s1_hi) {
  if (!node || !fault) return unsigned(bjc_bitz::Status::BadPlan);
  if (*fault) return *fault;
  auto& writer = *static_cast<ForestWriter*>(node);
  const auto status = writer.apply_shared_selector(F128{s0_lo, s0_hi}, F128{s1_lo, s1_hi});
  if (status) bjc_records::latch(fault, status);
  return *fault;
}

extern "C" unsigned binary_jolt_bitz_complete_host(void* node, unsigned* fault) {
  if (!node || !fault) return unsigned(bjc_bitz::Status::BadPlan);
  if (*fault) return *fault;
  auto& writer = *static_cast<ForestWriter*>(node);
  const auto& n = writer.node;
  if (!n.front || n.front->input.fault != fault || !writer.args.tape)
    return unsigned(bjc_bitz::Status::Stale);
  const auto& id = n.front->input.expected;
  const CompletionKey key{id.proof,id.generation,id.source,id.slab,id.wide};
  return completion_status(n, fault, key);
}

extern "C" unsigned binary_jolt_bitz_replay_forest_host(void* node, unsigned* fault) {
  if (!node || !fault) return unsigned(bjc_bitz::Status::BadPlan);
  if (*fault) return *fault;
  auto& writer = *static_cast<ForestWriter*>(node);
  const auto& n = writer.node;
  if (!n.front || n.front->input.fault != fault || !writer.args.tape)
    return unsigned(bjc_bitz::Status::Stale);
  const auto& id = n.front->input.expected;
  const CompletionKey key{id.proof,id.generation,id.source,id.slab,id.wide};
  auto& tape = *reinterpret_cast<bjc_bitz::Tape*>(writer.args.tape);
  const auto status = invoke(writer,tape,fault);
  if (status) bjc_records::latch(fault,status);
  return completion_status(n,fault,key);
}
} // namespace bjc_tree
