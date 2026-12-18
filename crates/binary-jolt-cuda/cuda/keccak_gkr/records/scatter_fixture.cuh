#pragma once
#include <cstdint>
#ifdef __CUDACC__
#include <cooperative_groups.h>
#define DEVICE_TRACE_FN __device__ __forceinline__
#else
#define DEVICE_TRACE_FN inline
#endif

// Compile Z's cursor in the fixture namespace. Only Text crosses the
// packet ABI. Geometry and boundaries are call-local inputs to Cursor.
namespace bjk::k2::scatter_fixture {
using U = uint64_t;
namespace binary_fragment {
struct Text { U pc, fall, target, imm, registers, mode, raw, valid; };
struct Boundary { U x[32], pc, row, tape, zero, ports, posts; };
static_assert(sizeof(Text) == 64);
}
struct DeviceTraceReplay { U words[6], index, address; };
struct DeviceTraceGeometry { U lowest, kr, mode; };
DEVICE_TRACE_FN unsigned lowest_bit(U x) {
#ifdef __CUDA_ARCH__
  return unsigned(__ffsll(static_cast<long long>(x))-1);
#else
  return unsigned(__builtin_ctzll(x));
#endif
}
// Cursor also declares a scalar path. This call-only fixture never links
// the scalar executor or generates a second copy of the decoder tables.
struct DeviceTraceInstruction {
  U imm, ci, mask, wm;
  uint32_t rs1, rs2, rd, crs1, crs2, crd, variant, flags;
};
constexpr unsigned LOAD = 13;
constexpr U DEVICE_TRACE_Z_MODE = U(1)<<17;
#ifdef __CUDACC__
__device__
#endif
unsigned flag(const DeviceTraceInstruction&,unsigned);
#ifdef __CUDACC__
__device__
#endif
unsigned selector(const DeviceTraceInstruction&);
#ifdef __CUDACC__
__device__
#endif
DeviceTraceReplay execute(const DeviceTraceInstruction&,U,U,U,U,U,U&,U&,U&,U,U,U&,
                          const DeviceTraceGeometry&,bool,U);
#include "device/replay/events/history.cuh"

struct Columns { U* words[6]; U lowest, bits, first_code, lengths[4]; };
static_assert(sizeof(Columns) == 104);

DEVICE_TRACE_FN bool scatter(const z_history::ScatterArgs& a, Columns columns,
                             z_history::Cursor& cursor) {
  const auto& src = a.input;
  const DeviceTraceGeometry g{columns.lowest, columns.bits, 0};
  binary_fragment::Boundary left{};
  left.pc = 128;
  left.zero = a.incoming_words ? a.incoming[0] : 0;
  for (unsigned lane=0; lane<src.fragments; ++lane) {
    auto right = left;
    right.row = U(lane+1)*1024;
    if (right.row > src.rows) right.row = src.rows;
    while (right.ports < src.ports.count) {
      const auto& port = src.ports.at(right.ports);
      if (port.cycle >= right.row) break;
      const auto& text = a.seams.text[right.ports+1];
      const U flavour = text.imm - columns.first_code;
      if (flavour >= 4) return false;
      right.tape += columns.lengths[flavour];
      right.posts += port.post_count;
      right.pc += 4;
      ++right.ports;
    }
    if (!cursor.begin(lane,left,right)) return false;
    U pc = left.pc, zero = left.zero;
    for (U i=left.ports; i<right.ports; ++i) {
      const U c = src.ports.at(i).cycle;
      DeviceTraceReplay row{};
      if (!cursor.call(right,g,a.seams.text[i+1],c,i+1,
                       columns.words[0][c],columns.words[1][c],columns.words[2][c],
                       pc,zero,row)) return false;
      for (unsigned k=0;k<6;++k) columns.words[k][c] = row.words[k];
    }
    if (!cursor.finish(right,pc,zero,0,0)) return false;
    left = right;
  }
  return true;
}
#ifdef __CUDACC__
__global__ void run(const __grid_constant__ z_history::ScatterArgs args, Columns columns) {
  const auto block = cooperative_groups::this_thread_block();
  const auto src = args.source();
  z_history::Cursor cursor(block,src,args.outputs,args.completion);
  const bool ok = threadIdx.x || scatter(args,columns,cursor);
  z_history::commit(block,args,ok);
}
extern "C" int bjk_scatter_fixture(const z_history::ScatterArgs* args,
                                   const Columns* columns, void* stream) {
  run<<<1,64,0,cudaStream_t(stream)>>>(*args,*columns);
  return int(cudaGetLastError());
}
#endif
} // namespace bjk::k2::scatter_fixture
#undef DEVICE_TRACE_FN
