#pragma once

// The bounded fixture owns the peer and observes K's result slots at their
// scheduled lifetime. Its callback and the indirect call share a device image.
namespace bjk {
namespace {

constexpr unsigned JOINT_ORDER = 0x4b000020;
constexpr unsigned JOINT_CALLBACK = 0x4b000021;
// Matches the Rust fixture's Fault discriminants.
enum JointFault : unsigned { NoFault, Callback, EarlySelector, LastWarpCallback, MissingCallback };
enum JointPart : unsigned { ReadProduct, ReadTerminal, DrawChild };

struct TestPeer {
  F128 trace[12][8];  // product, two alphas, three terminals, peer child, selector
  F128 *members;
  F128 peer, last;
  uint64_t message[2];
  unsigned first, layer, round, k_rounds, peer_rounds, fields;
  JointFault fault;
};
static_assert(sizeof(TestPeer) <= 4096);
static_assert(offsetof(TestPeer, trace) == 0);

__device__ void append_peer(TestPeer& p, Duplex* duplex, F128 value) {
  if (!tid()) {
    p.message[0] = value.lo;
    p.message[1] = value.hi;
  }
  sync();
  absorb(*duplex, p.message, 2);
}

// Deterministic stand-in for T. Both sides replay a weighted field message
// and a real duplex draw, including each round where only the peer remains.
__device__ void common_draw(TestPeer& p, Duplex* duplex, unsigned round, F128 term,
                            F128* challenge) {
  const auto* row = p.trace[p.layer - p.first];
  const F128 peer = round < p.peer_rounds ? p.peer : zero();
  const F128 message = bjc::f128_add(bjc::f128_mul(row[1], peer), bjc::f128_mul(row[2], term));
  append_peer(p, duplex, message);
  const F128 rho = squeeze(*duplex);
  sync();
  if (!tid()) {
    if (challenge) p.last = *challenge = rho;
    if (round < p.peer_rounds)
      p.peer = bjc::f128_mul(bjc::f128_add(p.peer, rho), F128{round + 2, 0});
    ++p.round;
  }
  sync();
}

__device__ void joint_bind(void* context, Duplex* duplex, unsigned layer, unsigned round,
                           const F128* coeff, const F128* factor, F128* challenge,
                           unsigned* status) {
  auto& p = *static_cast<TestPeer*>(context);
  // Round four runs in the cooperative table CTA. Write before the first
  // callback barrier, then require all ten warps to observe the failure.
  const bool inject = round == 4 && (p.fault == Callback || p.fault == LastWarpCallback);
  const unsigned writer = inject && p.fault == LastWarpCallback ? width() - 32 : 0;
  if (tid() == writer) {
    if (layer != p.layer || round != p.round || round >= p.k_rounds ||
        bool(factor) != (round < p.k_rounds - 11)) {
      *status = JOINT_ORDER;
    } else if (inject) {
      *status = JOINT_CALLBACK;
    } else {
      auto* record = p.members + 6 * ((layer - p.first) * p.k_rounds + round);
      for (unsigned i = 0; i < 4; ++i) record[i] = coeff[i];
      for (unsigned i = 0; i < 2; ++i) record[i + 4] = factor ? factor[i] : zero();
    }
  }
  sync();
  if (inject) {
    const unsigned observed = __syncthreads_count(*status == JOINT_CALLBACK);
    if (!tid() && observed != ROW) *status = JOINT_ORDER;
    return;
  }
  if (*status) return;
  common_draw(p, duplex, round, factor ? bjc::f128_mul(coeff[0], factor[0]) : coeff[0],
              challenge);
}

__global__ void install_peer(Resident r, TestPeer* p, unsigned rounds, JointFault fault) {
  if (tid()) return;
  p->first = __ffs(r.ticked) - 1;
  p->layer = p->first;
  p->members = r.members;
  p->k_rounds = r.y_vars + 11;
  p->peer_rounds = rounds;
  p->fault = fault;
  *reinterpret_cast<JointDriver*>(r.common) = {p, fault == MissingCallback ? nullptr : joint_bind};
}

struct TickSlots {
  uint64_t address[3];
};

__global__ void peer_boundary(Resident r, unsigned layer, JointPart part, TickSlots slots) {
  if (block_failed(r.status)) return;
  auto& p = *static_cast<TestPeer*>(reinterpret_cast<JointDriver*>(r.common)->context);
  if (!tid() && (p.layer != layer || layer < p.first || layer >= 12)) *r.status = JOINT_ORDER;
  sync();
  if (block_failed(r.status)) return;
  auto* row = p.trace[layer - p.first];
  if (part == ReadProduct) {
    if (!tid()) {
      for (unsigned i = 0; i < 3; ++i) row[i] = *at<F128>(slots.address[i]);
      p.round = 0;
      p.peer = F128{layer + 1, 0};
      p.fields = r.cursor->fields;
    }
    return;
  }
  if (part == ReadTerminal) {
    if (!tid()) {
      const F128 last = r.state->local[10];
      if (p.round != p.k_rounds || last.lo != p.last.lo || last.hi != p.last.hi)
        *r.status = JOINT_ORDER;
      else
        for (unsigned i = 0; i < 3; ++i) row[i + 3] = *at<F128>(slots.address[i]);
    }
    sync();
    if (*r.status) return;
    for (unsigned round = p.k_rounds; round < p.peer_rounds; ++round)
      common_draw(p, r.duplex, round, zero(), nullptr);
    if (!tid()) row[6] = p.peer;
    append_peer(p, r.duplex, p.peer);
    return;
  }
  // The peer child precedes the three K terminals. Only after their absorb
  // may the selector advance the same duplex that supplies K's beta.
  if (!tid() && (p.round != (p.k_rounds > p.peer_rounds ? p.k_rounds : p.peer_rounds) ||
                 r.cursor->fields != p.fields + 3 || r.cursor->flushed != r.cursor->fields))
    *r.status = JOINT_ORDER;
  sync();
  if (*r.status) return;
  const F128 selector = squeeze(*r.duplex);
  if (!tid()) {
    row[7] = selector;
    ++p.layer;
  }
}

}  // namespace
}  // namespace bjk

extern "C" int bjk_joint_begin(uint64_t stream, const Binding* b, uint64_t context,
                               unsigned rounds, unsigned fault, Graph** out) {
  if (!b->common || b->diagnostics || !b->ticked || !context) return int(cudaErrorInvalidValue);
  BJK_TRY(cudaGetLastError());
  auto* graph = new (std::nothrow) Graph();
  if (!graph) return int(cudaErrorMemoryAllocation);
  graph->wire = fault ? 0 : 16 * b->fields + 2 * b->nonces;
  auto code = cudaMallocHost(reinterpret_cast<void**>(&graph->receipt), 4 + graph->wire);
  const auto s = stream_of(stream);
  if (code == cudaSuccess) code = cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal);
  if (code == cudaSuccess) {
    install_peer<<<1, 32, 0, s>>>(bind_job(*b), at<TestPeer>(context), rounds, JointFault(fault));
    code = cudaGetLastError();
    if (code != cudaSuccess) {
      cudaGraph_t raw = nullptr;
      cudaStreamEndCapture(s, &raw);
      if (raw) cudaGraphDestroy(raw);
    }
  }
  if (code == cudaSuccess) *out = graph;
  else delete graph;
  return int(code);
}

extern "C" int bjk_joint_boundary(uint64_t stream, const Binding* b, unsigned layer,
                                  unsigned part, const uint64_t* slots) {
  if (part > DrawChild || layer >= 12) return int(cudaErrorInvalidValue);
  const TickSlots result{{slots[0], slots[1], slots[2]}};
  peer_boundary<<<1, 32, 0, stream_of(stream)>>>(bind_job(*b), layer, JointPart(part), result);
  return int(cudaGetLastError());
}

// Always end capture. On cancellation or error, ownership stays here.
extern "C" int bjk_joint_end(uint64_t stream, const Binding* b, Graph* graph, unsigned commit) {
  const auto s = stream_of(stream);
  cudaError_t code = cudaSuccess;
  if (commit) {
    const Resident r = bind_job(*b);
    code = cudaMemcpyAsync(graph->receipt, r.status, 4, cudaMemcpyDeviceToHost, s);
    if (code == cudaSuccess && graph->wire)
      code = cudaMemcpyAsync(graph->receipt + 4, r.messages, graph->wire, cudaMemcpyDeviceToHost, s);
    if (code == cudaSuccess && r.progress && graph->diagnostics)
      code = cudaMemcpyAsync(graph->receipt + 4 + graph->wire, r.progress, graph->diagnostics,
                             cudaMemcpyDeviceToHost, s);
  }
  cudaGraph_t raw = nullptr;
  const auto end = cudaStreamEndCapture(s, &raw);
  if (code == cudaSuccess) code = end;
  if (commit && code == cudaSuccess)
    code = raw ? cudaGraphInstantiate(&graph->exec, raw, 0) : cudaErrorInvalidValue;
  if (raw) cudaGraphDestroy(raw);
  if (!commit || code != cudaSuccess) delete graph;
  return int(code);
}
