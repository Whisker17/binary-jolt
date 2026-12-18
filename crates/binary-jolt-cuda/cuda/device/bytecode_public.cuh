// Compact bytecode rows and numerical LUTs from device/schedule/bytecode/host_public.rs.
#pragma once

namespace bjg {

struct BytecodePublicArgs {
  const uint64_t* packed_rows;
  const F128* lut;
  F128* output;
  uint64_t rows;
  uint64_t halt[3];
};
static_assert(sizeof(BytecodePublicArgs) == 56, "BytecodePublicArgs layout");

__device__ __forceinline__ F128 bytecode_public_lift(const F128* table, uint64_t word) {
  F128 result{0, 0};
#pragma unroll
  for (unsigned byte = 0; byte < 8; ++byte)
    result = f128_add(result, table[byte * 256 + ((word >> (8 * byte)) & 255)]);
  return result;
}

__global__ void bytecode_public(BytecodePublicArgs a, F128Mul mul) {
  constexpr unsigned word_entries = 2048, variants = 128, regs = 64;
  const F128* lift = a.lut;
  const F128* kind = lift + 4 * word_entries;
  const F128* reg = kind + 2 * variants;
  const F128* consumers = reg + 4 * regs;
  for (uint64_t row = global_thread(); row < a.rows; row += grid_stride()) {
    const uint64_t pc = a.packed_rows[4 * row];
    const uint64_t imm = a.packed_rows[4 * row + 1];
    const uint64_t pc_imm = a.packed_rows[4 * row + 2];
    const uint64_t packed = a.packed_rows[4 * row + 3];
    const unsigned variant = packed & 127;
    const F128 hpc = bytecode_public_lift(lift, pc);
    F128 router = f128_add(mul(consumers[4], hpc),
                          bytecode_public_lift(lift + 2 * word_entries, pc + 4));
    F128 read{0, 0}, val{0, 0};
    uint64_t valid = 0;
    if (variant != 0) {
      const unsigned rs1 = (packed >> 8) & 63, rs2 = (packed >> 14) & 63, rd = (packed >> 20) & 63;
      router = f128_add(router, bytecode_public_lift(lift + word_entries, imm));
      router = f128_add(router, bytecode_public_lift(lift + 3 * word_entries, pc_imm));
      router = f128_add(router, f128_add(kind[variant], consumers[(packed >> 26) & 3]));
      read = f128_add(f128_add(reg[rs1], reg[regs + rs2]), reg[2 * regs + rd]);
      val = f128_add(reg[3 * regs + rd], kind[variants + variant]);
      valid = 1;
      if (a.halt[0] != 0) {
        const uint64_t opcode = variant < 64 ? (a.halt[0] >> variant) & 1 : 0;
        valid = opcode | (uint64_t(uint32_t(imm)) << a.halt[1]) |
                (uint64_t(rs1 ^ rs2) << a.halt[2]);
      }
    }
    a.output[row] = router;
    a.output[a.rows + row] = read;
    a.output[2 * a.rows + row] = val;
    a.output[3 * a.rows + row] = hpc;
    a.output[4 * a.rows + row] = F128{valid, 0};
  }
}

}  // namespace bjg

extern "C" int bjg_bytecode_public(const bjg::BytecodePublicArgs* args, void* stream) {
  if (args == nullptr || args->rows == 0) return int(cudaErrorInvalidValue);
  const unsigned blocks = bjg::grid_for(args->rows);
  bjg::bytecode_public<<<blocks, bjg::kBlockThreads, 0, cudaStream_t(stream)>>>(
      *args, bjg::multiplier());
  return cudaGetLastError();
}
