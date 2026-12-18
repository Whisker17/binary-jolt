#pragma once
#ifndef DEVICE_TRACE_HOST_ONLY
#include <cooperative_groups.h>

namespace z_history {
// One fragment, five active rows. All padding words were cleared by the fixture.
struct MixedColumns { U* words[6]; U bits; };

__device__ bool mixed_fragment(const ScatterArgs& a, MixedColumns columns, Cursor& cursor) {
  DeviceTraceGeometry g{};
  g.kr = unsigned(columns.bits);
  g.mode = DEVICE_TRACE_Z_MODE;
  const bool full = a.outputs.count == 4;
  if ((!full && a.outputs.count != 2) || !a.seams.text || a.seams.text_rows != 5) return false;
  const bool sponge = a.outputs.streams[1].live != 0;
  Boundary left{}, right{};
  left.pc = 128;
  right.pc = 148;
  right.row = 5;
  right.tape = full ? 59 : sponge ? 46 : 5;
  right.ports = full ? 2 : unsigned(sponge);
  right.posts = full ? 29 : sponge ? 25 : 0;
  if (!cursor.begin(0,left,right)) return false;
  U pc = left.pc, zero = left.zero, result = 0, face[4]{};
  DeviceTraceReplay row{};
  for (unsigned i=0;i<5;++i) {
    const auto& text = a.seams.text[i];
    if ((i==1 && full) || (i==2 && sponge)) {
      if (!cursor.call(right,g,text,i,i,i==1 ? 24 : 56,i==1 ? 168 : 72,
                       i==1 ? 56 : 0,pc,zero,row)) return false;
    } else {
      // Aligned loads into x0 replace absent calls and both crossing rows.
      U base=0, value=0;
      unsigned raw=0xb003u;
      if (i==0) {
        base=full ? 63 : 56;
        if (full) raw=0x9103u;
      } else if (i==3) {
        base=full ? 79 : 72;
        if (full) { raw=0x00209023u; value=0x5ca7; }
      } else if (i==4) {
        base=96; raw=0x0020b023u; value=0xacbd;
      }
      if (text.raw!=raw || text.pc!=pc || text.fall!=pc+4 || text.valid!=1) return false;
      const auto d=decode<1>(raw,0,0,face);
      if (!cursor.scalar(right,g,d,i,i,base,value,0,base,value,pc,zero,result,row))
        return false;
    }
    for (unsigned k=0;k<6;++k) columns.words[k][i]=row.words[k];
  }
  return cursor.finish(right,pc,zero,0,0);
}

__global__ void mixed_replay(const __grid_constant__ ScatterArgs a, MixedColumns columns) {
  const auto grid = cooperative_groups::this_thread_block();
  const auto src = a.source();
  Cursor cursor(grid,src,a.outputs,a.completion);
  const bool ok = threadIdx.x || mixed_fragment(a,columns,cursor);
  commit(grid,a,ok);
}
}  // namespace z_history

extern "C" int binary_jolt_z_mixed_replay(const z_history::ScatterArgs* args,
    const z_history::MixedColumns* columns, void* stream) {
  z_history::mixed_replay<<<1,64,0,cudaStream_t(stream)>>>(*args,*columns);
  return int(cudaGetLastError());
}
#endif
