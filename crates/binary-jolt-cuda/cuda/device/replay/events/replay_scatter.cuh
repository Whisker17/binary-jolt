#pragma once
#if defined(__CUDACC__) && !defined(DEVICE_TRACE_HOST_ONLY)
#include <cooperative_groups.h>
#endif

namespace z_history {

struct ReplayScatterControl {
  U lowest_address;
  U address_bits;
  U mode;
  U* words[6];
};
static_assert(sizeof(ReplayScatterControl) == 72, "z_history::ReplayScatterControl ABI");

DEVICE_TRACE_FN bool replay_fragment(const ScatterArgs& a,
                                     const ReplayScatterControl& ctrl,
                                     const binary_fragment::Boundary& left,
                                     const binary_fragment::Boundary& right,
                                     unsigned lane,
                                     Cursor& cursor) {
  if (!cursor.begin(lane, left, right)) return false;
  DeviceTraceGeometry g{};
  g.lowest = ctrl.lowest_address;
  g.kr = unsigned(ctrl.address_bits);
  g.mode = ctrl.mode;
  U x[32]{};
  for (unsigned k = 1; k < 32; ++k) x[k] = left.x[k - 1];
  U pc = left.pc, zero = left.zero, face[4]{};
  const U start = left.row - a.input.origin;
  const U end = right.row - a.input.origin;
  if (!a.seams.indices || !a.seams.text || end > a.input.rows || end > a.seams.cycles) {
    return false;
  }
  for (U cycle = start; cycle < end; ++cycle) {
    const U index = a.seams.indices[cycle];
    if (index >= a.seams.text_rows) return false;
    const Text& text = a.seams.text[index];
    if (text.valid != 1 || text.pc != pc) return false;
    DeviceTraceReplay row{};
    if (cursor.is_call(text)) {
      if (!cursor.call(right, g, text, cycle, index, x[10], x[11], x[12], pc, zero, row)) {
        return false;
      }
    } else {
      const auto d = decode<3>(uint32_t(text.raw), g.lowest, g.wrap_upper, face);
      if (empty_m_violated(g, d)) return false;
      U result = 0;
      if (flag(d, 0)) {
        if (!cursor.scalar(right, g, d, cycle, index, x[d.rs1], x[d.rs2],
                           x[d.crs1], x[d.crs2], x[d.crd], pc, zero, result, row)) {
          return false;
        }
      } else {
        if (!flag(d, 23) || flag(d, 24) || flag(d, 25)) return false;
        U dummy_tape = 0;
        row = execute(d, x[d.rs1], x[d.rs2], x[d.crs1], x[d.crs2], x[d.crd],
                      pc, zero, dummy_tape, 0, index, result, g);
      }
      if (d.rd) x[d.rd] = result;
    }
    for (unsigned k = 0; k < 6; ++k) {
      if (ctrl.words[k]) ctrl.words[k][cycle] = row.words[k];
    }
  }
  for (unsigned k = 1; k < 32; ++k) {
    if (x[k] != right.x[k - 1]) return false;
  }
  return cursor.finish(right, pc, zero, x[0], left.x[31]);
}

template<class Group>
DEVICE_TRACE_FN bool write_suffix_words(Group grid, const ScatterArgs& a,
                                        const ReplayScatterControl& ctrl, U final_zero) {
  const auto& src = a.input;
  if (a.seams.active != src.rows || a.seams.active > a.seams.cycles ||
      a.seams.cycles > (U(1) << 26) || !src.rows || !src.fragments ||
      src.fragments != 1 + ((src.origin % 1024 + src.rows - 1) / 1024)) {
    return false;
  }
  for (unsigned k = 0; k < 6; ++k) {
    if (!ctrl.words[k]) return false;
  }
  const U pad_words[6] = {0, 0, 0, final_zero, a.seams.pad_fall, 0};
  for (U r = a.seams.active + grid.thread_rank(); r < a.seams.cycles; r += grid.size()) {
    for (unsigned k = 0; k < 6; ++k) ctrl.words[k][r] = pad_words[k];
  }
  return true;
}

#if defined(__CUDACC__) && !defined(DEVICE_TRACE_HOST_ONLY)
__global__ void replay_scatter_kernel(const __grid_constant__ ScatterArgs a,
                                      ReplayScatterControl ctrl,
                                      const binary_fragment::Boundary* boundaries) {
  const auto grid = cooperative_groups::this_thread_block();
  const auto src = a.source();
  Cursor cursor(grid, src, a.outputs, a.completion);
  bool ok = boundaries != nullptr && src.fragments > 0 && src.rows > 0 &&
      src.fragments == 1 + ((src.origin % 1024 + src.rows - 1) / 1024);
  for (unsigned k = 0; k < 6; ++k) ok = ok && ctrl.words[k] != nullptr;
  for (unsigned lane = grid.thread_rank(); ok && lane < src.fragments; lane += grid.size()) {
    ok = replay_fragment(a, ctrl, boundaries[lane], boundaries[lane + 1], lane, cursor);
  }
  if (ok) ok = write_suffix_words(grid, a, ctrl, boundaries[src.fragments].zero);
  commit(grid, a, ok);
}
#endif

}  // namespace z_history

#if defined(__CUDACC__) && !defined(DEVICE_TRACE_HOST_ONLY)
extern "C" int binary_jolt_z_replay_scatter(const z_history::ScatterArgs* args,
                                            const z_history::ReplayScatterControl* ctrl,
                                            const void* boundaries,
                                            void* stream) {
  if (!args || !ctrl || !boundaries) return int(cudaErrorInvalidValue);
  z_history::replay_scatter_kernel<<<1, 64, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
      *args, *ctrl, reinterpret_cast<const binary_fragment::Boundary*>(boundaries));
  return int(cudaGetLastError());
}
#endif
