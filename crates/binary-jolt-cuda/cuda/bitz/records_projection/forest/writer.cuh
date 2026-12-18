#pragma once

struct ForestArgs {
  uint64_t batch[7], split[4], split_fields[4], tape, basis, bytes;
};
static_assert(sizeof(ForestArgs) == 18*sizeof(uint64_t));

// Rust lowers the interpolation matrices at coordinates 0 and 1. For a
// nonzero coordinate, only the claim and its complementary endpoint change.
// A linear round instead interpolates the slope, including at zero.
BJC_BATCH void forest_matrix(F128* out, const F128* basis, unsigned arity, F128 x, F128 inverse, unsigned first = 0,
                             unsigned stride = 1) {
  const auto* zero = basis + (arity == 1 ? 0 : arity == 2 ? 50 : 100);
  const auto* one = zero + 25;
  for (unsigned i = first; i < 25; i += stride) {
    if (arity == 1) out[i] = fold(zero[i],one[i],x);
    else if (batch_equal(x,{})) out[i] = zero[i];
    else if (i%5 < 2)
      out[i] = f128_add(one[i],f128_mul(f128_add(BatchOne,inverse),one[i-i%5]));
    else out[i] = one[i];
  }
}

BJC_BATCH F128 forest_inverse(F128 x) {
  if (batch_equal(x,{})) return {};
  // Build x^(2^127-1) along the chain 1, 3, 7, ..., 127, then square.
  F128 y = x;
  for (unsigned bits = 1; bits < 127; bits = 2*bits+1) {
    const auto prev = y;
    for (unsigned j = 0; j < bits; ++j) y = f128_mul(y,y);
    y = f128_mul(y,prev);
    y = f128_mul(f128_mul(y,y),x);
  }
  return f128_mul(y,y);
}

struct ForestSetup {
  BatchPlan plan;
  ForestLease leases[16];
  ForestArgs args;
};

struct ForestWriter {
  using U = uint64_t;
  using Status = bjc_bitz::Status;
  static constexpr U SHARED_TICK_BIT = U(1) << 63;
  ResidentNode node;
  BatchCursor b;
  ForestBank banks[16];
  ForestLease leases[16];
  ForestArgs args;
  bjc_bitz::Compiled claim;
  F128 point[37], bound[37], selectors[2], coefficients[23];
  bool shared_round;

  BJC_BATCH void initialize(const ForestSetup& setup) {
    static_cast<BatchPlan&>(b) = setup.plan;
    for (unsigned i = 0; i < b.forests; ++i) leases[i] = setup.leases[i];
    args = setup.args;
    node.banks = banks;
    node.leases = leases;
    node.lease_count = b.forests;
    node.cursor = &b;
    node.compiled = &claim;
    b.writer = reinterpret_cast<const void*>(args.tape);
    b.states = reinterpret_cast<BatchForestState*>(args.batch[2]);
    b.global = reinterpret_cast<F128*>(args.batch[3]);
    b.slots = reinterpret_cast<F128*>(args.batch[4]);
    b.point = point;
    b.bound = bound;
    b.selector = selectors;
    b.bound_capacity = b.point_capacity = 37;
    b.arithmetic = reinterpret_cast<F128*>(args.split[3]);
    b.arithmetic_count = b.arithmetic_capacity = unsigned(args.split_fields[3]);
    auto* pieces = reinterpret_cast<bjc_bitz::Piece*>(this+1);
    auto* endpoints = reinterpret_cast<bjc_bitz::Endpoint*>(pieces+b.arithmetic_count);
    auto* checked = reinterpret_cast<bjc_bitz::Projected*>(endpoints+b.arithmetic_count);
    claim = {pieces,b.arithmetic_count,{},{},endpoints,checked,b.arithmetic_count};
  }

  BJC_BATCH BatchStep step() const { return {&b,b.generation,b.layer,b.next}; }

  BJC_BATCH BatchReceipt receipt(unsigned offset, BatchSite site, const void* data, unsigned n) const {
    return {step(),b.writer,data,b.sequence+offset,site,n,true};
  }

  template<class Tape>
  BJC_BATCH unsigned prepare(Tape& tape, ResidentOp op, U index, const F128* rho = nullptr) {
    const bool bind = op == ResidentOp::Round && rho && (index & SHARED_TICK_BIT) && unsigned(index);
    if (bind) {
      const auto status = set_shared_bound(unsigned(index)-1,*rho);
      if (status) return status;
    }
    if (!node.front || node.cursor != &b || node.generation != node.front->input.expected.generation ||
        node.lease_count != b.forests || b.writer != &tape || node.front->prime_receipt.cursor != &tape) return unsigned(Status::Stale);
    auto& front = *node.front;
    node.op = op;
    node.index = index;
    if (op == ResidentOp::Roots) {
      if (index || b.stage != BatchStage::Fresh || b.native_roots) return unsigned(Status::Order);
      const auto status = front.check(bjc_bitz::Step::Forest);
      if (status != Status::Ok) return unsigned(status);
      b.generation = node.generation;
      b.partials = front.terminal;
      b.partial_count = unsigned(front.terminal_count);
      if (!batch_matches(b,front)) return unsigned(BatchStatus::Geometry);
      node.output = reinterpret_cast<F128*>(args.batch[5]);
      node.capacity = 4*b.forests;
      return unsigned(tape.head(front.terminal,b.partial_count,point,b.columns));
    }
    if (!bind && !batch_live(b)) return unsigned(Status::Stale);
    if (op == ResidentOp::Round) {
      shared_round = (index & SHARED_TICK_BIT) != 0;
      const U raw_index = shared_round ? (index & ~SHARED_TICK_BIT) : index;
      node.index = raw_index;
      if (b.layer >= b.layers || raw_index != (U(b.layer)<<32 | b.next) ||
          b.next > b.axes[b.layer]+b.slot_log) return unsigned(Status::Order);
      if (!b.next) {
        const auto started = batch_begin_live_layer(b,step());
        if (started != BatchStatus::Ok) return unsigned(started);
      }
      node.output = reinterpret_cast<F128*>(args.batch[5+b.next%2]);
      node.capacity = 4*b.forests;
      return 0;
    }
    if (op == ResidentOp::Project) {
      if (b.stage != BatchStage::Leaves || index != front.completed || index >= claim.count ||
          front.compiled != &claim) return unsigned(Status::Order);
      node.projection = {};
      auto& p = node.projection;
#ifdef BJC_TREE_HOST
      p.jobs = 1;
#else
      p.jobs = front.split_jobs();
#endif
      p.tiles = 64;
      p.p[bjc_projection::Reply] = args.split[3]+index*sizeof(F128);
      p.p[bjc_projection::Scratch] = args.split[2];
      node.descriptor_words = sizeof(front.descriptors)/sizeof(U);
      node.scratch_fields = args.split_fields[2];
      node.split_table = claim.pieces[index].destination == bjc_bitz::Destination::Auxiliary
          ? unsigned(index+front.input.shape.levels-claim.count) : 0;
      return 0;
    }
    if (index) return unsigned(Status::Order);
    node.index = b.sequence;
    if (op == ResidentOp::Compile) {
      const auto finish = batch_finish_leaves(b,step());
      if (finish != BatchStatus::Ok) return unsigned(finish);
      if (!front.catalogue_pieces(claim,reinterpret_cast<bjc_bitz::Piece*>(this+1)))
        return unsigned(Status::BadPlan);
      const auto status = tape.leaves(b.leaves,b.forests,coefficients,b.equations);
      if (status != Status::Ok) return unsigned(status);
      node.output = reinterpret_cast<F128*>(args.split[1]);
      node.capacity = unsigned(args.split_fields[1]);
      node.receipts[0] = receipt(0,BatchSite::Leaves,b.leaves,b.forests);
      node.receipts[1] = receipt(1,BatchSite::Combination,coefficients,b.equations);
      return 0;
    }
    if (op != ResidentOp::Normalize || b.stage != BatchStage::Leaves || front.packet ||
        front.completed != claim.count || front.issued != claim.count) return unsigned(Status::Order);
    const unsigned count = claim.count > 1 ? claim.count : 0;
    const auto status = tape.splits(front.splits,count);
    if (status != Status::Ok) return unsigned(status);
    node.receipts[0] = receipt(0,BatchSite::Split,b.arithmetic,count);
    node.receipts[1] = receipt(1,BatchSite::Normalize,&claim,claim.count);
    return 0;
  }

  BJC_BATCH BatchStatus reduce(F128* slot_tile = nullptr) {
    const unsigned axes = b.axes[b.layer], phase = batch_phase(b,axes);
    const U last = args.batch[1]+b.forests*25*sizeof(F128);
    const FoldedBatchRound a{args.batch[0],args.batch[2],U(node.output),args.batch[4],args.batch[3],
        args.batch[1],last,b.next ? U(bound+b.next-1) : 0,last+25*sizeof(F128),0,
        b.forests,batch_active_slots(b,axes),phase,
        unsigned(phase != BatchRoundFinish && batch_equal(point[b.next],{}))};
    auto* metadata = reinterpret_cast<BatchForestRound*>(a.metadata);
    auto* matrices = reinterpret_cast<F128*>(a.forest_matrices);
    const auto* basis = fields(args.basis);
    const auto current = step();
#ifdef BJC_TREE_HOST
    const auto status = batch_check_step(b,current,a,node.replies);
    const auto inverse = phase == BatchRoundFinish ? F128{} : forest_inverse(point[b.next]);
#else
    if (blockDim.x != bjc::REDUCE_THREADS || blockDim.y != 1 || blockDim.z != 1)
      return BatchStatus::Geometry;
    __shared__ BatchStatus status;
    __shared__ F128 inverse;
    // Keep the validation walk and the inverse in separate warps from metadata.
    if (batch_lane() == 32) status = batch_check_step(b,current,a,node.replies);
    if (batch_lane() == 64 && phase != BatchRoundFinish) inverse = forest_inverse(point[b.next]);
#endif
    for (unsigned i = batch_lane(); i < b.forests; i += batch_width())
      metadata[i] = batch_metadata(b,i);
    if (phase == BatchRoundSlot) {
      auto* eq = reinterpret_cast<F128*>(a.equality);
      const unsigned n = axes+b.slot_log-b.next-1;
      for (unsigned i = batch_lane(); i < (1u<<n); i += batch_width())
        eq[i] = batch_weight(point+b.next+1,n,i);
    }
    batch_sync();
    if (status != BatchStatus::Ok) return status;
    if (phase != BatchRoundFinish) {
      const auto x = point[b.next];
      for (unsigned j = batch_lane(); j < 25*(b.forests+1); j += batch_width()) {
        const unsigned i = j/25;
        const unsigned arity = i == b.forests ? 4 : batch_arity(b,i);
        forest_matrix(matrices+25*i,basis,arity,x,inverse,j%25,25);
      }
      batch_sync();
    }
    return batch_reduce_step(b,current,a,node.replies.written,slot_tile);
  }

  template<class Tape>
  BJC_BATCH unsigned publish(Tape& tape) {
    if (node.op == ResidentOp::Roots) {
      const auto status = tape.roots(b.roots,b.forests/2,point+b.columns,b.slot_log);
      if (status != Status::Ok) return unsigned(status);
      const BatchReceipt head[] = {receipt(0,BatchSite::Partials,b.partials,b.partial_count),
          receipt(1,BatchSite::Columns,point,b.columns),
          receipt(2,BatchSite::Roots,b.roots,b.forests/2),
          receipt(3,BatchSite::Slots,point+b.columns,b.slot_log)};
      return unsigned(batch_resident_head(b,*node.front,node.output,head));
    }
#ifdef BJC_TREE_HOST
    if (node.op == ResidentOp::Project) return node.finish_project();
    if (node.op == ResidentOp::Round) return publish_round(tape);
#endif
    return 0;
  }

  template<class Tape>
  BJC_BATCH unsigned publish_round(Tape& tape) {
    if (b.round.phase != BatchRoundFinish) {
      RawQuartic raw{};
      const auto status = batch_round(b,step(),raw);
      if (status != BatchStatus::Ok) return unsigned(status);
      if (shared_round) return 0;
      return unsigned(tape.quartic(raw.coefficients+1,4,bound+b.next-1));
    }
    BatchExit exit{};
    BatchChildren children{};
    auto result = batch_last_bind(b,step(),exit);
    if (result == BatchStatus::Ok) result = batch_children(b,exit,children);
    if (result != BatchStatus::Ok) return unsigned(result);
    if (shared_round) return 0;
    const auto status = tape.children(children.combined,selectors);
    if (status != Status::Ok) return unsigned(status);
    const BatchReceipt checked[] = {receipt(0,BatchSite::Children,b.slots,4),
        receipt(1,BatchSite::Joint,bound,b.next),receipt(2,BatchSite::Selector,selectors,2)};
    return unsigned(batch_apply_selector(b,children,checked));
  }

  BJC_BATCH unsigned set_shared_bound(unsigned round, F128 rho) {
    if (!batch_live(b) || b.stage != BatchStage::Rounds || round >= b.bound_capacity ||
        round != b.next - 1) return unsigned(Status::Order);
    bound[round] = rho;
    return 0;
  }

  BJC_BATCH unsigned apply_shared_selector(F128 s0, F128 s1) {
    if (!batch_live(b) || b.stage != BatchStage::Children) return unsigned(Status::Order);
    selectors[0] = s0;
    selectors[1] = s1;
    const BatchExit exit{step()};
    const BatchChildren children{exit,b.states,b.slots};
    const BatchReceipt checked[] = {receipt(0,BatchSite::Children,b.slots,4),
        receipt(1,BatchSite::Joint,bound,b.next),receipt(2,BatchSite::Selector,selectors,2)};
    return unsigned(batch_apply_live_selector(b,children,checked));
  }
};

inline uint64_t forest_bytes(unsigned pieces) {
  using namespace bjc_bitz;
  return (sizeof(ForestWriter)+uint64_t(pieces)*(sizeof(Piece)+sizeof(Endpoint)+sizeof(Projected))+31)
      & ~uint64_t(31);
}

inline bool new_forest(ForestSetup& setup, void* workspace, const BatchPlan* plan,
                       const ForestLease* leases, const ForestArgs* args) {
  if (!workspace || uint64_t(workspace)%alignof(ForestWriter) || !plan || !leases || !args ||
      !args->tape || !args->basis || !args->split_fields[3] || args->split_fields[3] > UINT32_MAX ||
      !plan->forests || plan->forests > 16 || !plan->layers || plan->layers > 6 ||
      plan->columns > 35 || plan->slot_log > 4 || plan->columns+2*plan->layers+plan->slot_log > 37 ||
      args->split_fields[1] > UINT32_MAX || args->split_fields[2] < 64*64 ||
      args->bytes < forest_bytes(unsigned(args->split_fields[3]))) return false;
  for (unsigned i = 0; i < plan->layers; ++i)
    if (plan->axes[i] > 37-plan->slot_log) return false;
  for (auto p : args->batch) if (!p || p%alignof(F128)) return false;
  for (auto p : args->split) if (!p || p%alignof(F128)) return false;
  setup.plan = *plan;
  setup.args = *args;
  for (unsigned i = 0; i < plan->forests; ++i) setup.leases[i] = leases[i];
  return true;
}

#ifndef BJC_TREE_HOST
extern "C" uint64_t binary_jolt_bitz_forest_size(unsigned pieces) { return forest_bytes(pieces); }

__global__ void initialize_forest(ForestWriter* writer, const __grid_constant__ ForestSetup setup) {
  writer->initialize(setup);
}

extern "C" int binary_jolt_bitz_forest_init(cudaStream_t stream, void* workspace, const BatchPlan* plan,
                                            const ForestLease* leases, const ForestArgs* args) {
  ForestSetup setup{};
  if (!new_forest(setup,workspace,plan,leases,args)) return int(cudaErrorInvalidValue);
  const auto status = cudaMemsetAsync(workspace,0,sizeof(ForestWriter),stream);
  if (status != cudaSuccess) return int(status);
  initialize_forest<<<1,1,0,stream>>>(static_cast<ForestWriter*>(workspace),setup);
  return int(cudaGetLastError());
}

__global__ void __launch_bounds__(bjc::REDUCE_THREADS)
forest_project(ForestWriter* w, unsigned* fault, uint64_t pieces) {
  auto& n = w->node;
  auto& tape = *reinterpret_cast<bjc_bitz::Tape*>(w->args.tape);
  ResidentBlock block;
  for (uint64_t first = 0; first < pieces;) {
    if (!forest_rank() && !*fault) {
      unsigned status = n.validate();
      if (!status && n.front->input.fault != fault) status = unsigned(bjc_bitz::Status::Stale);
      if (!status && pieces != w->claim.count) status = unsigned(BatchStatus::Geometry);
      if (!status) status = w->prepare(tape,ResidentOp::Project,first);
      if (!status && n.admit(fault,unsigned(ResidentOp::Project))) status = n.issue_project();
      if (status) bjc_records::latch(fault,status);
    }
    forest_sync();
    const bool admitted = !*fault;
    forest_sync();
    if (!admitted) return;
    first += n.projection.jobs;
    const auto status = n.front->run_split(block);
    forest_sync();
    if (!forest_rank() && !*fault) {
      const unsigned result = status == bjc_bitz::Status::Ok ? n.finish_project() : unsigned(status);
      if (result) bjc_records::latch(fault,result);
    }
  }
}

template<ResidentOp Op>
static __device__ __noinline__ void forest_prepare_op(ForestWriter* w, unsigned* fault,
                                                      uint64_t index) {
  auto& tape = *reinterpret_cast<bjc_bitz::Tape*>(w->args.tape);
  const auto status = w->node.front && w->node.front->input.fault == fault
      ? w->prepare(tape, Op, index)
      : unsigned(bjc_bitz::Status::Stale);
  if (status) bjc_records::latch(fault, status);
  else w->node.admit(fault, unsigned(Op));
}

static __device__ __noinline__ void forest_publish_roots(ForestWriter* w, unsigned* fault) {
  auto& tape = *reinterpret_cast<bjc_bitz::Tape*>(w->args.tape);
  const auto published = w->publish(tape);
  if (published) bjc_records::latch(fault, published);
}

template<ResidentOp Op>
__global__ void __launch_bounds__(bjc::REDUCE_THREADS)
forest_worker_op(ForestWriter* w, unsigned* fault, uint64_t index) {
  if (!forest_rank() && !*fault) forest_prepare_op<Op>(w, fault, index);
  forest_sync();
  const bool admitted = !*fault;
  forest_sync();
  if (!admitted) return;
  const auto valid = w->node.validate();
  const auto status = valid ? valid : w->node.run_forest_op<Op>();
  forest_sync();
  if (blockIdx.x) return;
  if (status) {
    if (!batch_lane()) bjc_records::latch(fault, status);
    return;
  }
  if constexpr (Op == ResidentOp::Roots) {
    if (!batch_lane() && !*fault) forest_publish_roots(w, fault);
  }
}

#include "round.cuh"
#endif
