#pragma once

// Two affine triples (x,1+x,2x) and (1+2x,1+x,1+5x) have residual 7x(x-1) at eta=3.
BJC_BATCH void affine_fixture(uint64_t* e, uint64_t* terms, const bjc::PrimeConstants& p) {
  const unsigned slopes[] = {1,1,2,2,1,5};
  for (unsigned i = 0; i < 30; ++i) e[i] = 0;
  e[15] = 9;
  for (unsigned i = 0; i < 6; ++i) {
    auto* form = e + 15*(i/3) + 3 + 4*(i%3);
    if (i == 1 || i >= 3) { form[0] = p.r2.lo; form[1] = p.r2.hi; }
    form[2] = i;
    form[3] = 1;
    const auto slope = prime_encode(prime_encode({slopes[i],0},p),p);
    terms[4*i] = 0;
    terms[4*i+1] = 1;
    terms[4*i+2] = slope.lo;
    terms[4*i+3] = slope.hi;
  }
}

#ifndef BJC_TREE_HOST
// The native fixture borrows a zero-initialized arena. No thread can enter a
// native forest on these two suffix ticks, including the terminal child slot.
// keep: (c) A scripted draw tape selects the composite 2^107-3 before 2^107-1.
struct RetryTape {
  using Status = bjc_bitz::Status;
  uint64_t nonce, next;
  __device__ Status least(const RetryTape&, uint64_t first, bjc_bitz::Site,
                          bjc_bitz::SearchResult& hit) const {
    hit = {1,first,true};
    return Status::Ok;
  }
  __device__ Status check_nonce(unsigned, uint64_t n) {
    nonce = n;
    return n <= 1 ? Status::Ok : Status::NonceOutOfRange;
  }
  __device__ Status draw(bjc::PrimeWord& word) {
    word = {next++ ? 0 : nonce,0};
    return Status::Ok;
  }
  __device__ Status bind(bjc::PrimeWord q) {
    return q.lo == ~uint64_t(0) && q.hi == (uint64_t(1)<<43)-1 ? Status::Ok : Status::BadPlan;
  }
  __device__ uint64_t position() const { return next; }
};

struct SlotFixture {
  F128 result;
  BatchCursor cursor;
  bjc_bitz::Arithmetic front;
  bjc_bitz::Scatter scatter;
  ForestBank banks[3];
  BatchReplies replies;
  F128 values[12], bound[3];
  unsigned fault, retired;
  bjc::PrimeWord aux[2][2];
  RetryTape tape;
  ResidentNode node;
  ForestLease leases[3];
  uint64_t classes[10], equations[30], terms[24], recipe[6];
  bjc::PrimeWord triples[18], coords[3], equality[2], pairs[4], scratch[512], wire[3];
};
static_assert(sizeof(SlotFixture) <= 4096*sizeof(F128));

__global__ void setup_statistics(SlotFixture* s) {
  using namespace bjc_bitz;
  auto& front = s->front;
  auto& source = s->scatter;
  source.fault = &s->fault;
  source.retired = &s->retired;
  source.id.generation = 42;
  source.bits = {{U(s->values),U(s->classes),U(s->values+2),0},1,0,1};
  source.catalogue.classes = 1;
  source.workspace = {nullptr,s->pairs,nullptr,2,0,U(s->triples),0,0,U(s->equality),U(s->coords)};
  source.workspace.wire = s->wire;
  source.workspace.wire_words = 3;
  source.workspace.reduction = s->scratch;
  source.workspace.reduction_words = 512;
  source.complete = true;
  s->classes[2] = s->classes[3] = s->classes[8] = 2;
  s->values[0].hi = 1;
  s->recipe[3] = s->recipe[4] = 1;
  const CoefficientJobs jobs{s->equations,s->terms,s->recipe,30,24,6,1};
  const Borrowed input{&source,source.id,{1,9,2,2,0,1,{8,7},2,{9,8}},source.bits,{},
                       &s->fault,&s->retired,source.catalogue,source.workspace};
  PrimeMeter meter{};
  PrimePlan plan{{~U(3),(U(1)<<43)-1},{0,U(1)<<43},1,1,2,1,
                 {{{~U(2),(U(1)<<43)-1},{23,23,22,23}}},U(1)<<32,25,128,{2,5},1,1,{}};
  plan.products[107] = 142;
  if (front.begin(input,s->tape,meter,s->tape,plan,jobs) != Status::Ok ||
      front.ledger.discarded != 1 || front.selected.nonce != 1) {
    bjc_records::latch(&s->fault,unsigned(Status::Transcript));
    return;
  }
  const auto& p = front.selected.prime;
  affine_fixture(s->equations,s->terms,p);
  s->coords[0] = prime_encode({4,0},p);
  s->coords[1] = s->equality[0] = s->equality[1] = p.r;
  s->coords[2] = prime_encode({3,0},p);
  auto& n = s->node;
  n.front = &front;
  n.generation = 42;
  n.banks = s->banks;
  n.leases = s->leases;
  n.lease_count = 3;
  n.op = ResidentOp::PrepareStatistics;
  n.statistics = {42,Phase::Outer,0,nullptr,s->coords,s->pairs,2,s->scratch,s->wire,
                  Statistics::BlockSums,&front.prime_receipt};
  n.source.outer = {p,{U(s->values),U(s->classes),U(s->equations),U(s->terms),U(s->coords),
                       0,0,U(s->equality),U(s->pairs),0,0,U(s->triples)},
                    {4,1,2,2,0,1,1,2},{},CompactOperation::FirstRound,0,0};
}

__global__ void select_statistics(SlotFixture* s, ResidentOp op) {
  s->node.op = op;
}

__global__ void resident_slot_suffix(SlotFixture* s, BatchPlan plan) {
  auto& b = s->cursor;
  auto& front = s->front;
  if (s->fault || front.rounds.index != 1 || front.statistics.produced.owner ||
      !bjc::prime_zero(prime_sub_raw(s->wire[0],prime_sub_raw(front.selected.prime.q,{7,0}))) ||
      s->wire[1].lo != 7 || s->wire[1].hi || !bjc::prime_zero(s->wire[2])) return;
  if (!forest_rank()) {
    auto& input = front.input;
    b.generation = input.expected.generation;
    front.step = bjc_bitz::Step::Forest;
    b.front = &front;
    b.replay = input.expected;
    static_cast<BatchPlan&>(b) = plan;
    b.bound = s->bound;
    b.bound_source = b.bound;
    b.bound_capacity = 3;
    b.stage = BatchStage::Rounds;
    for (unsigned i = 0; i < 2; ++i) {
      front.sealed[i] = front.aux[i] = {s->aux[i],2,b.generation};
      b.sources[i] = s->aux[i];
    }
    b.partials = front.terminal = s->aux[1];
    b.partial_count = front.terminal_count = 2;
  }
  forest_sync();
  for (unsigned i = 2; i <= 3; ++i) {
    if (!forest_rank()) b.next = i;
    forest_sync();
    const auto result = batch_produce(b,s->banks,s->values,s->replies);
    if (result != BatchStatus::Ok || s->replies.written ||
        !batch_current(b,s->replies.step) || s->replies.values != s->values) return;
    forest_sync();
    if (batch_produce(b,s->banks,s->values,s->replies) != BatchStatus::Order) return;
    forest_sync();
  }
  if (!forest_rank()) s->result = BatchOne;
}

// keep: (c) Evaluating the deferred reply must agree with folding before the second round.
template<unsigned A>
__device__ void check_row_pair(SlotFixture* s, unsigned groups, unsigned remaining, F128 tau) {
  __shared__ F128 tile[16*A], point[3], p[5*A];
  const unsigned i = threadIdx.x;
  if (i < 16*A) tile[i] = {3*i+1,7*i+9};
  if (i < 3) point[i] = i ? F128{2*i,3*i} : tau;
  __syncthreads();
  forest_next_reply<A>(tile,groups,point,remaining,p);
  __syncthreads();
  if (!i) {
    const F128 rho{17,31};
    F128 expected[A];
    for (auto& x : expected) x = BatchOne;
    if (groups == 2) {
      for (unsigned h = 0; h < A; ++h) expected[h] = fold(tile[h],tile[A+h],rho);
    } else {
      for (unsigned j = 0; j < groups/4; ++j) {
        F128 lo[A], hi[A], raw[4];
        const auto* src = tile+4*A*j;
        for (unsigned h = 0; h < A; ++h) {
          lo[h] = fold(src[h],src[A+h],rho);
          hi[h] = fold(src[2*A+h],src[3*A+h],rho);
        }
        evals<A>(batch_equal(tau,{}),lo,hi,raw);
        const auto weight = batch_weight(point+1,remaining,j);
        for (unsigned h = 0; h < A; ++h)
          expected[h] = f128_add(expected[h],f128_mul(weight,f128_add(raw[h],BatchOne)));
      }
    }
    for (unsigned h = 0; h < A; ++h)
      if (!batch_equal(expected[h],batch_polynomial(p+5*h,rho))) s->result = {};
  }
  __syncthreads();
}

__global__ void check_forest_pairs(SlotFixture* s) {
  check_row_pair<2>(s,16,2,{});
  check_row_pair<4>(s,16,2,{11,0});
  check_row_pair<4>(s,2,0,{});
}

extern "C" int binary_jolt_launch_bitz_resident(cudaStream_t, void*, unsigned*, unsigned, unsigned);

extern "C" int binary_jolt_bitz_slot_suffix_test(cudaStream_t stream, void* arena,
                                                  const BatchPlan* plan) {
  if (!plan || !arena || uint64_t(arena)%alignof(SlotFixture)) return int(cudaErrorInvalidValue);
  auto* s = static_cast<SlotFixture*>(arena);
  setup_statistics<<<1,1,0,stream>>>(s);
  int status = int(cudaGetLastError());
  if (status) return status;
  status = binary_jolt_launch_bitz_resident(stream,&s->node,&s->fault,unsigned(ResidentOp::PrepareStatistics),2);
  if (status) return status;
  select_statistics<<<1,1,0,stream>>>(s,ResidentOp::ProduceStatistics);
  status = int(cudaGetLastError());
  if (status) return status;
  status = binary_jolt_launch_bitz_resident(stream,&s->node,&s->fault,unsigned(ResidentOp::ProduceStatistics),2);
  if (status) return status;
  select_statistics<<<1,1,0,stream>>>(s,ResidentOp::Statistics);
  status = int(cudaGetLastError());
  if (status) return status;
  status = binary_jolt_launch_bitz_resident(stream,&s->node,&s->fault,unsigned(ResidentOp::Statistics),1);
  if (status) return status;
  void* args[] = {&arena,const_cast<BatchPlan*>(plan)};
  status = int(cudaLaunchCooperativeKernel(reinterpret_cast<const void*>(resident_slot_suffix),
      2,bjc::REDUCE_THREADS,args,0,stream));
  if (status) return status;
  check_forest_pairs<<<1,bjc::REDUCE_THREADS,0,stream>>>(s);
  return int(cudaGetLastError());
}

struct CoopGrindTestArgs {
  uint64_t seed[25];
  uint64_t first, end;
  uint32_t nonce_word, bits;
};
static_assert(sizeof(CoopGrindTestArgs) == 224);

__global__ void __launch_bounds__(bjc::REDUCE_THREADS)
coop_grind_test_kernel(FrontStorage::GrindState* state, CoopGrindTestArgs args, uint64_t* out) {
  auto grid = cooperative_groups::this_grid();
  const bool master = grid.thread_rank() == 0;
  if (master) {
    for (unsigned i = 0; i < 25; ++i) state->seed[i] = args.seed[i];
    state->first = args.first;
    state->end = args.end;
    state->nonce_word = args.nonce_word;
    state->bits = args.bits;
    state->minima[0] = UINT64_MAX;
    state->minima[1] = UINT64_MAX;
    state->found_max[0] = 0;
    state->found_max[1] = 0;
  }
  grid.sync();
  uint64_t nonce = UINT64_MAX;
  bool found = false;
  run_coop_grind(grid, state, nonce, found);
  if (master) {
    out[0] = nonce;
    out[1] = found ? 1 : 0;
  }
}

extern "C" int binary_jolt_bitz_coop_grind_test(cudaStream_t stream, void* scratch,
                                                uint64_t scratch_bytes,
                                                const CoopGrindTestArgs* args, uint64_t* out) {
  if (!scratch || scratch_bytes < sizeof(FrontStorage::GrindState) || !args || !out ||
      !args->bits || args->bits >= 64 || args->nonce_word >= bjc::DUPLEX_RATE_LANES ||
      uint64_t(scratch) % alignof(FrontStorage::GrindState) || uint64_t(out) % alignof(uint64_t))
    return int(cudaErrorInvalidValue);
  auto* state = static_cast<FrontStorage::GrindState*>(scratch);
  auto copy = *args;
  void* kernel_args[] = {&state, &copy, &out};
  return launch_cooperative_grind(stream, reinterpret_cast<const void*>(coop_grind_test_kernel),
                                  kernel_args);
}

#endif
