#pragma once
#include <cstring>
#include <new>
#include "resident.cuh"
#include "resident_layers.cuh"

namespace bjk {
namespace {

constexpr unsigned INPUT_FIELDS = 16 * 64 * LANES * 2;
constexpr unsigned INPUT_TILE = 32;
constexpr unsigned K1_NODES = 4 + 12 * 10 + 5;

__device__ void initialize_native(Resident r) {
  const unsigned i = tid(), n = r.y_vars + 3;
  if (i >= n + 12 && i < 44) {
    r.state->middle_point[i] = zero();
    r.state->input_point[i] = zero();
  }
  if (i >= n + 11 && i < 43) r.state->output_point[i] = zero();
  begin_proof(r);
  if (tid() < 2 * LANES) r.opening[tid()] = zero();
}

__global__ void start_native(Resident r) { initialize_native(r); }

__global__ void finish_head(Resident r) {
  if (!*r.status) head(r);
}

template <unsigned Count>
__global__ void finalize(Resident r, unsigned layer) {
  if (*r.status) return;
  const uint64_t begin = r.times && !tid() ? timestamp() : 0;
  reduce_stripes(r, Count);
  constexpr unsigned index = unsigned(Count == POINTS);
  const uint64_t reduced = r.times && !tid() ? timestamp() : 0;
  if (r.times) sync();
  constexpr unsigned next = Count == PRODUCT_BITS ? POINTS : ROUND_SUMS;
  for (unsigned i = tid(); i < next * stripes(layer_rows(r)); i += width())
    r.partials[i] = zero();
  sync();
  if (r.times && !tid()) {
    r.times[RESETS + 3 * layer + 1 + index] = timestamp() - reduced;
    r.times[2 * layer + index] = reduced - begin;
  }
  __shared__ RoundCache cache;
  const bool standalone = !((r.ticked >> layer) & 1);
  const Resident local_job = standalone ? cache.load(r) : r;
  if constexpr (Count == POINTS) skip_rounds(local_job, layer);
  else product(local_job, layer);
  if (standalone) cache.publish(r);
}

__global__ void local_position(Resident r, unsigned layer) {
  if (*r.status) return;
  __shared__ RoundCache cache;
  const bool standalone = !((r.ticked >> layer) & 1);
  const bool owner = standalone && blockIdx.x == 0;
  position(owner ? cache.load(r) : r, layer, r.status);
  if (owner) cache.publish(r);
}

__global__ void finish_layer(Resident r, unsigned layer, bool split) {
  if (block_failed(r.status)) return;
  terminals(r, layer);
  if (!split && !*r.status) beta(r, layer);
}

__global__ void advance_layer(Resident r, unsigned layer) {
  if (!*r.status) beta(r, layer);
}

__global__ void open_middle(Resident r) {
  if (*r.status) return;
  __shared__ RoundCache cache;
  middle_tail(cache.load(r));
  cache.publish(r);
}

__host__ __device__ inline uint32_t input_stripes(uint32_t groups) {
  const auto tiles = (groups + INPUT_TILE - 1) / INPUT_TILE;
  return tiles < 5 ? tiles : 5;
}

__global__ void input_equality(Resident r, EqLaunch l) {
  if (*r.status) return;
  const auto i = blockIdx.x * blockDim.x + threadIdx.x;
  const auto n = l.groups.stored;
  if (i < n) r.opening_eq[i] = eq_suffix(l, i);
  for (unsigned j = i; j < input_stripes(n) * INPUT_FIELDS; j += gridDim.x * blockDim.x)
    r.partials[j] = zero();
}

// One half warp gathers the same eight words at sixteen different bit offsets.
__global__ void input_partials(Resident r) {
  if (*r.status) return;
  __shared__ F128 low[32], lookup[4 * 256];
  const unsigned t = tid(), i = t % 16;
  if (t < 32) low[t] = eq_entry(r.point, 0, 5, t);
  sync();
  for (unsigned j = t; j < 1024; j += width()) lookup[j] = byte_subset(low, j);
  sync();
  const unsigned seg = blockIdx.x / LANES, lane = blockIdx.x % LANES;
  const unsigned z = 16 * blockIdx.y + t / 16;
  const unsigned n = r.extent.groups.stored, stripes = input_stripes(n);
  const unsigned dst = 64 * (16 * blockIdx.x + i) + z;
  for (unsigned tile = blockIdx.z; tile * INPUT_TILE < n; tile += gridDim.z) {
    F128Accumulator acc;
    const unsigned first = tile * INPUT_TILE;
    for (unsigned g = first; g < first + INPUT_TILE && g < n; ++g) {
      const auto* words = slice(r.extent, seg * n + g) + (64 * lane + z) * WORDS;
      const auto word = i < WORDS ? words[i] : uint64_t(0);
      unsigned mask = 0;
#pragma unroll
      for (unsigned w = 0; w < WORDS; ++w) {
        const auto v = __shfl_sync(FULL, static_cast<unsigned long long>(word), w, 16);
        mask |= gather_packs(v >> i) << (4 * w);
      }
      acc.add(r.opening_eq[g], lookup_bytes(lookup, mask, 4));
    }
    xor_atomic(r.partials + INPUT_FIELDS * (tile % stripes) + dst, acc.reduce());
  }
}

__global__ void open_inputs(Resident r, unsigned stripes) {
  if (*r.status) return;
  auto grid = cooperative_groups::this_grid();
  const unsigned start = blockIdx.x * width() + tid(), step = gridDim.x * width();
  for (unsigned j = start; j < INPUT_FIELDS; j += step) {
    F128 f = zero();
    for (unsigned k = 0; k < stripes; ++k)
      f = bjc::f128_add(f, r.partials[k * INPUT_FIELDS + j]);
    r.opening[j] = f;
  }
  grid.sync();
  local::input_weights(r, start, step);
  grid.sync();
  local::pack_inputs(r, blockIdx.x, gridDim.x);
  grid.sync();

  // Only block zero advances the duplex. Publish errors before the other
  // blocks consume the low point, then retire them before the slot proof.
  __shared__ RoundCache cache;
  F128 scale = zero();
  const Resident job = blockIdx.x == 0 ? cache.load(r) : r;
  if (blockIdx.x == 0) {
    scale = bind_low(job);
    if (*job.status) cache.publish(r);
  }
  grid.sync();
  if (*r.status) return;
  project_slots(r, start, step);
  grid.sync();
  if (blockIdx.x == 0) {
    input_tail(job, scale);
    finish_proof(job);
    cache.publish(r);
  }
}

struct Graph {
  cudaGraphExec_t exec{};
  cudaEvent_t marks[K1_NODES + 1]{};
  unsigned count = 0;
  unsigned char* receipt = nullptr;
  size_t wire = 0, diagnostics = 0;
  ~Graph() {
    if (exec) cudaGraphExecDestroy(exec);
    if (receipt) cudaFreeHost(receipt);
    for (auto event : marks) if (event) cudaEventDestroy(event);
  }
  cudaError_t mark(cudaStream_t stream) {
    if (!marks[0]) return cudaSuccess;
    if (count >= K1_NODES + 1) return cudaErrorInvalidValue;
    return cudaEventRecordWithFlags(marks[count++], stream, cudaEventRecordExternal);
  }
};

#define BJK_TRY(op) do { const auto code = (op); if (code != cudaSuccess) return code; } while (0)

// Phase selectors are also entry points for T's surrounding capture. Its
// kernels can intervene before a shared product, terminals, beta and tail.
enum Part : unsigned { Head, Prologue, Rounds, Terminals, Beta, Tail };
cudaError_t phase(const Binding& b, Part part, unsigned layer, cudaStream_t s, Graph& graph, bool started = false) {
  const Resident r = bind_job(b);
  const auto groups = b.extent.groups;
  const unsigned n = groups.stored;
  const bool shared = (b.ticked >> layer) & 1;
  switch (part) {
    case Head: {
      if (!started) start_native<<<1, 256, 0, s>>>(r);
      BJK_TRY(cudaGetLastError());
      BJK_TRY(graph.mark(s));
      EqLaunch eq{b.instance, b.opening_eq, b.y_vars + 3, 6, 6, WORDS, groups};
      eq_kernel<<<grid(n * WORDS, 256), 256, 0, s>>>(eq, n * WORDS, r.status);
      BJK_TRY(cudaGetLastError());
      BJK_TRY(graph.mark(s));
      MiddleLaunch mid{b.extent, b.instance, b.opening_eq, b.opening};
      const unsigned chunks = (n * WORDS + MIDDLE_CHUNK - 1) / MIDDLE_CHUNK;
      middle_kernel<<<dim3(2 * LANES, chunks), 64, 0, s>>>(mid, r.status);
      BJK_TRY(cudaGetLastError());
      BJK_TRY(graph.mark(s));
      finish_head<<<1, 256, 0, s>>>(r);
      break;
    }
    case Prologue:
      BJK_TRY(launch_walk(r, layer ? 13 - layer : 0, 12 - layer, s));
      BJK_TRY(graph.mark(s));
      BJK_TRY(launch_prepare(r, layer, s));
      BJK_TRY(graph.mark(s));
      BJK_TRY(launch_products(r, s));
      BJK_TRY(graph.mark(s));
      finalize<PRODUCT_BITS><<<1, 256, 0, s>>>(r, layer);
      break;
    case Rounds:
      BJK_TRY(launch_skip(r, s));
      BJK_TRY(graph.mark(s));
      finalize<POINTS><<<1, 256, 0, s>>>(r, layer);
      BJK_TRY(cudaGetLastError());
      BJK_TRY(graph.mark(s));
      BJK_TRY(launch_build(r, s));
      BJK_TRY(graph.mark(s));
      BJK_TRY(launch_table(r, layer, s));
      BJK_TRY(graph.mark(s));
      BJK_TRY(launch_cooperative(local_position, r, layer, shared ? 1 : 8, shared ? 256 : 128, s));
      break;
    case Terminals:
      finish_layer<<<1, 256, 0, s>>>(r, layer, shared);
      break;
    case Beta:
      if (!shared) return cudaErrorInvalidValue;
      advance_layer<<<1, 256, 0, s>>>(r, layer);
      break;
    case Tail: {
      BJK_TRY(launch_walk(r, 1, 0, s));
      BJK_TRY(graph.mark(s));
      open_middle<<<1, 256, 0, s>>>(r);
      BJK_TRY(cudaGetLastError());
      BJK_TRY(graph.mark(s));
      EqLaunch eq{b.point, b.opening_eq, b.y_vars - 1, 5, 5, 1, groups};
      const unsigned work = INPUT_FIELDS * input_stripes(n);
      input_equality<<<grid(n > work ? n : work, 256), 256, 0, s>>>(r, eq);
      BJK_TRY(cudaGetLastError());
      BJK_TRY(graph.mark(s));
      const unsigned tiles = (n + INPUT_TILE - 1) / INPUT_TILE;
      input_partials<<<dim3(2 * LANES, 4, tiles < 1024 ? tiles : 1024), 256, 0, s>>>(r);
      BJK_TRY(cudaGetLastError());
      BJK_TRY(graph.mark(s));
      BJK_TRY(launch_cooperative(open_inputs, r, input_stripes(n), 16, 256, s));
      break;
    }
  }
  BJK_TRY(cudaGetLastError());
  return graph.mark(s);
}

cudaError_t record(Graph& g, const Binding& b, cudaStream_t s) {
  BJK_TRY(g.mark(s));
  BJK_TRY(phase(b, Head, 0, s, g));
  for (unsigned i = 0; i < 12; ++i) {
    BJK_TRY(phase(b, Prologue, i, s, g));
    BJK_TRY(phase(b, Rounds, i, s, g));
    BJK_TRY(phase(b, Terminals, i, s, g));
    if ((b.ticked >> i) & 1) BJK_TRY(phase(b, Beta, i, s, g));
  }
  BJK_TRY(phase(b, Tail, 0, s, g));
  if (g.receipt) {
    const Resident r = bind_job(b);
    BJK_TRY(cudaMemcpyAsync(g.receipt, r.status, 4, cudaMemcpyDeviceToHost, s));
    if (g.wire)
      BJK_TRY(cudaMemcpyAsync(g.receipt + 4, r.messages, g.wire, cudaMemcpyDeviceToHost, s));
    if (g.diagnostics) {
      auto* dst = g.receipt + 4 + g.wire;
      BJK_TRY(cudaMemcpyAsync(dst, &r.cursor->trials, 8, cudaMemcpyDeviceToHost, s));
      BJK_TRY(cudaMemcpyAsync(dst + 8, r.times, g.diagnostics - 8, cudaMemcpyDeviceToHost, s));
    }
  }
  return cudaSuccess;
}

// Check the executable's actual kernel count independently of the timing
// marks. Only the fixture drain and external event records may add nodes.
cudaError_t validate_nodes(cudaGraph_t graph, const Binding& b, const Graph& g) {
  cudaGraphNode_t nodes[2 * K1_NODES + 20];
  size_t count = 0;
  BJK_TRY(cudaGraphGetNodes(graph, nullptr, &count));
  if (count > sizeof(nodes) / sizeof(nodes[0])) return cudaErrorInvalidValue;
  BJK_TRY(cudaGraphGetNodes(graph, nodes, &count));
  unsigned kernels = 0, copies = 0, events = 0;
  for (size_t i = 0; i < count; ++i) {
    cudaGraphNodeType type;
    BJK_TRY(cudaGraphNodeGetType(nodes[i], &type));
    if (type == cudaGraphNodeTypeKernel) ++kernels;
    else if (type == cudaGraphNodeTypeEventRecord) ++events;
    else if (type == cudaGraphNodeTypeMemcpy) ++copies;
    else return cudaErrorInvalidValue;
  }
  unsigned expected = K1_NODES;
  for (unsigned mask = b.ticked; mask; mask >>= 1) expected += mask & 1;
  const unsigned drain = unsigned(g.receipt != nullptr) + unsigned(g.wire != 0)
                         + 2 * unsigned(g.diagnostics != 0);
  return kernels == expected && events == g.count && copies == drain
             ? cudaSuccess : cudaErrorInvalidValue;
}

cudaError_t capture(Graph& g, const Binding& b, cudaStream_t s, bool fixture) {
  BJK_TRY(cudaGetLastError());
  // Joint capture leaves the drain to the enclosing session. Standalone tests
  // capture a fixed-size proof drain and one completion word on the same stream.
  if (fixture) {
    g.wire = b.fault ? 0 : 16 * b.fields + 2 * b.nonces;
    if (b.diagnostics && !b.fault && !b.ticked)
      g.diagnostics = 8 * (1 + TABLE_INTERVALS + 24 * (b.y_vars - 4) + DRAW_WORDS * b.draws);
    BJK_TRY(cudaMallocHost(reinterpret_cast<void**>(&g.receipt), 4 + g.wire + g.diagnostics));
  }
  if (b.diagnostics && !b.ticked)
    for (auto& e : g.marks) BJK_TRY(cudaEventCreate(&e));
  BJK_TRY(cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal));
  cudaGraph_t raw = nullptr;
  auto code = record(g, b, s);
  const auto end = cudaStreamEndCapture(s, &raw);
  if (code == cudaSuccess) code = end;
  if (code == cudaSuccess && raw) code = validate_nodes(raw, b, g);
  if (code == cudaSuccess && raw)
    code = cudaGraphInstantiate(&g.exec, raw, 0);
  if (raw) cudaGraphDestroy(raw);
  if (code == cudaSuccess && !g.exec) return cudaErrorInvalidValue;
  return code;
}
}  // namespace
}  // namespace bjk

extern "C" int bjk_capture(uint64_t stream, const Binding* b, unsigned fixture, Graph** out) {
  auto* g = new (std::nothrow) Graph();
  if (!g) return int(cudaErrorMemoryAllocation);
  const auto code = capture(*g, *b, stream_of(stream), fixture != 0);
  if (code == cudaSuccess) *out = g;
  else delete g;
  return int(code);
}

extern "C" int bjk_record_phase(uint64_t stream, const Binding* b, unsigned part, unsigned layer) {
  if (part > Tail || layer >= 12) return int(cudaErrorInvalidValue);
  cudaStreamCaptureStatus state;
  BJK_TRY(cudaStreamIsCapturing(stream_of(stream), &state));
  if (state != cudaStreamCaptureStatusActive) return int(cudaErrorInvalidValue);
  Graph untimed;
  return int(phase(*b, Part(part), layer, stream_of(stream), untimed));
}

extern "C" int bjk_pending() { return int(cudaGetLastError()); }

extern "C" int bjk_graph_submit(uint64_t stream, Graph* graph) {
  return int(cudaGraphLaunch(graph->exec, stream_of(stream)));
}

extern "C" int bjk_graph_drain(uint64_t stream, Graph* graph, unsigned char* out, uint64_t size) {
  if (!graph->receipt || size != 4 + graph->wire + graph->diagnostics)
    return int(cudaErrorInvalidValue);
  BJK_TRY(cudaStreamSynchronize(stream_of(stream)));
  std::memcpy(out, graph->receipt, size);
  return 0;
}

extern "C" int bjk_graph_times(Graph* graph, uint64_t* ns) {
  if (graph->count != K1_NODES + 1) return int(cudaErrorInvalidValue);
  ns[0] = 0;
  for (unsigned i = 1; i <= K1_NODES; ++i) {
    float ms;
    BJK_TRY(cudaEventElapsedTime(&ms, graph->marks[i - 1], graph->marks[i]));
    ns[i] = ns[i - 1] + uint64_t(ms * 1.0e6f + 0.5f);
  }
  return 0;
}

extern "C" int bjk_restore_duplex(uint64_t stream, uint64_t dst, uint64_t src) {
  return int(cudaMemcpyAsync(at<Duplex>(dst), at<Duplex>(src), sizeof(Duplex),
                             cudaMemcpyDeviceToDevice, stream_of(stream)));
}

extern "C" void bjk_graph_destroy(Graph* graph) { delete graph; }
#include "joint_fixture.cuh"
#undef BJK_TRY
