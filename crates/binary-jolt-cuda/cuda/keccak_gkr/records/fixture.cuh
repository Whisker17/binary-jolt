#pragma once
namespace bjk::k2::fixture {
extern "C" int bjk_fixture_begin(uint64_t stream, const Binding* b, unsigned invalid, Graph** out) {
  if (auto code = cudaGetLastError()) return int(code);
  auto* graph = new (std::nothrow) Graph();
  if (!graph) return int(cudaErrorMemoryAllocation);
  graph->wire = invalid ? 0 : 16 * b->fields + 2 * b->nonces;
  graph->diagnostics = b->progress ? sizeof(Progress) : 0;
  auto code = cudaMallocHost(reinterpret_cast<void**>(&graph->receipt),
                             4 + graph->wire + graph->diagnostics);
  if (code == cudaSuccess)
    code = cudaStreamBeginCapture(stream_of(stream),cudaStreamCaptureModeThreadLocal);
  if (code == cudaSuccess) *out = graph;
  else delete graph;
  return int(code);
}
} // namespace bjk::k2::fixture
