/-
Adapted from LayerZero-Labs/jolt-qed (revision in THIRD_PARTY_NOTICES.md):
  JoltBytecode/RiscvInstruction.lean
  JoltBytecode/InstructionEquivalence/Instructions/Natives/Mul.lean
  JoltBytecode/InstructionEquivalence/Instructions/Natives/Mulhu.lean
  JoltBytecode/InstructionEquivalence/Instructions/ALUFamily/Mult/Mulh.lean
  JoltBytecode/InstructionEquivalence/Instructions/ALUFamily/Mult/Mulhsu.lean
  JoltBytecode/Step/Instructions.lean
Copyright (c) 2026 Ari. All rights reserved.
Licensed under the Apache License, Version 2.0 (LICENSE-APACHE at the repository root).
Changes: only the declarations BinaryJoltQed uses are kept; the files are merged in dependency
order, each in its own section; ISA manual URLs are cited by volume and page; Rust citations name items
at the pinned upstream revision (see `Hart/README.md`); the docstrings of executable definitions state a
cost bound, and those that had no docstring now have one; the comments of the sections from `Mulh.lean`,
`Mulhsu.lean` and `Step/Instructions.lean` describe what is kept and name the jolt-qed declarations that
were not ported; comments that described Jolt's decoders or Jolt's execution of FENCE now describe
`RiscvInstruction` and `RiscvInstruction.Matches`; the comment on `MRET` cites the Rust decoder case
at that revision; the module and section comments name the declarations.
-/
import BinaryJoltQed.Hart.State

/-!
# Hart's RISC-V instructions

`RiscvInstruction`, `Natives.sailMulOp`, `Natives.sailMulhuOp`, `mulhOp`, `mulhsuOp` and
`RiscvInstruction.Matches`.

The sections below keep the names, statements and proofs of jolt-qed.
-/

-- From jolt-qed, `JoltBytecode/RiscvInstruction.lean`.

section

open LeanRV64D

open Sail Sail.ConcurrencyInterfaceV1 Sail.ConcurrencyInterfaceV1.PreSail LeanRV64D

/-- Hart's representation of a decoded RISC-V instruction, with operands.

It is not the list of source instructions Jolt's decoders accept: it has `ANDN`, a Zbb
instruction that `Decode.joltDecode` never returns and that the image decoder
(`crates/jolt-program/src/image/decode.rs::decode_instruction`) rejects, and it has no constructor
for Jolt's custom words such as `jolt.success` (`Decode.joltSuccessWord`).

Sources:
* RV32I base integer instructions:
  RISC-V ISA manual v20260120 (docs.riscv.org), unprivileged volume, page rv32
* RV64I base integer additions:
  RISC-V ISA manual v20260120 (docs.riscv.org), unprivileged volume, page rv64
* M extension:
  RISC-V ISA manual v20260120 (docs.riscv.org), unprivileged volume, page m-st-ext
* A extension:
  RISC-V ISA manual v20260120 (docs.riscv.org), unprivileged volume, page a-st-ext
* Zicsr extension:
  RISC-V ISA manual v20260120 (docs.riscv.org), unprivileged volume, page zicsr
* MRET privileged instruction listing:
  RISC-V ISA manual v20260120 (docs.riscv.org), privileged volume, page priv-insns
-/
inductive RiscvInstruction where
  /- RV32I base integer instruction set, inherited by RV64I, except `ANDN` below.
     Source: RISC-V ISA manual v20260120 (docs.riscv.org), unprivileged volume, page rv32 -/
  | LUI (rd : regidx) (imm : BitVec 20)
  | AUIPC (rd : regidx) (imm : BitVec 20)
  | JAL (rd : regidx) (imm : BitVec 21)
  | JALR (rd rs1 : regidx) (imm : BitVec 12)
  | BEQ (rs1 rs2 : regidx) (imm : BitVec 13)
  | BNE (rs1 rs2 : regidx) (imm : BitVec 13)
  | BLT (rs1 rs2 : regidx) (imm : BitVec 13)
  | BGE (rs1 rs2 : regidx) (imm : BitVec 13)
  | BLTU (rs1 rs2 : regidx) (imm : BitVec 13)
  | BGEU (rs1 rs2 : regidx) (imm : BitVec 13)
  | LB (rd rs1 : regidx) (imm : BitVec 12)
  | LH (rd rs1 : regidx) (imm : BitVec 12)
  | LW (rd rs1 : regidx) (imm : BitVec 12)
  | LBU (rd rs1 : regidx) (imm : BitVec 12)
  | LHU (rd rs1 : regidx) (imm : BitVec 12)
  | SB (rs2 rs1 : regidx) (imm : BitVec 12)
  | SH (rs2 rs1 : regidx) (imm : BitVec 12)
  | SW (rs2 rs1 : regidx) (imm : BitVec 12)
  | ADDI (rd rs1 : regidx) (imm : BitVec 12)
  | SLTI (rd rs1 : regidx) (imm : BitVec 12)
  | SLTIU (rd rs1 : regidx) (imm : BitVec 12)
  | XORI (rd rs1 : regidx) (imm : BitVec 12)
  | ORI (rd rs1 : regidx) (imm : BitVec 12)
  | ANDI (rd rs1 : regidx) (imm : BitVec 12)
  | SLLI (rd rs1 : regidx) (shamt : BitVec 6)
  | SRLI (rd rs1 : regidx) (shamt : BitVec 6)
  | SRAI (rd rs1 : regidx) (shamt : BitVec 6)
  | ADD (rd rs1 rs2 : regidx)
  | SUB (rd rs1 rs2 : regidx)
  | SLL (rd rs1 rs2 : regidx)
  | SLT (rd rs1 rs2 : regidx)
  | SLTU (rd rs1 rs2 : regidx)
  | XOR (rd rs1 rs2 : regidx)
  | SRL (rd rs1 rs2 : regidx)
  | SRA (rd rs1 rs2 : regidx)
  | OR (rd rs1 rs2 : regidx)
  | AND (rd rs1 rs2 : regidx)
  -- Zbb, not RV32I; `Decode.joltDecode` never returns it.
  | ANDN (rd rs1 rs2 : regidx)
  | FENCE
  | ECALL
  | EBREAK

  /- RV64I base integer additions.
     Source: RISC-V ISA manual v20260120 (docs.riscv.org), unprivileged volume, page rv64 -/
  | LWU (rd rs1 : regidx) (imm : BitVec 12)
  | LD (rd rs1 : regidx) (imm : BitVec 12)
  | SD (rs2 rs1 : regidx) (imm : BitVec 12)
  | ADDIW (rd rs1 : regidx) (imm : BitVec 12)
  | SLLIW (rd rs1 : regidx) (shamt : BitVec 5)
  | SRLIW (rd rs1 : regidx) (shamt : BitVec 5)
  | SRAIW (rd rs1 : regidx) (shamt : BitVec 5)
  | ADDW (rd rs1 rs2 : regidx)
  | SUBW (rd rs1 rs2 : regidx)
  | SLLW (rd rs1 rs2 : regidx)
  | SRLW (rd rs1 rs2 : regidx)
  | SRAW (rd rs1 rs2 : regidx)

  /- M extension for integer multiplication and division.
     Source: RISC-V ISA manual v20260120 (docs.riscv.org), unprivileged volume, page m-st-ext -/
  | MUL (rd rs1 rs2 : regidx)
  | MULH (rd rs1 rs2 : regidx)
  | MULHU (rd rs1 rs2 : regidx)
  | MULHSU (rd rs1 rs2 : regidx)
  | DIV (rd rs1 rs2 : regidx) (quotient : BitVec 64)
  | DIVU (rd rs1 rs2 : regidx) (quotient : BitVec 64)
  | REM (rd rs1 rs2 : regidx) (quotientMagnitude : BitVec 64)
  | REMU (rd rs1 rs2 : regidx) (quotient : BitVec 64)
  | MULW (rd rs1 rs2 : regidx)
  | DIVW (rd rs1 rs2 : regidx) (quotient : BitVec 64)
  | DIVUW (rd rs1 rs2 : regidx) (quotient : BitVec 64)
  | REMW (rd rs1 rs2 : regidx) (quotientMagnitude : BitVec 64)
  | REMUW (rd rs1 rs2 : regidx) (quotient : BitVec 64)

  /- A extension for atomic instructions. The `aq` and `rl` operands are the
     acquire and release bits in the atomic instruction encoding.
     Source: RISC-V ISA manual v20260120 (docs.riscv.org), unprivileged volume, page a-st-ext -/
  | LR_W (rd rs1 : regidx) (aq rl : Bool)
  | SC_W (rd rs1 rs2 : regidx) (aq rl : Bool)
  | AMOSWAP_W (rd rs1 rs2 : regidx) (aq rl : Bool)
  | AMOADD_W (rd rs1 rs2 : regidx) (aq rl : Bool)
  | AMOXOR_W (rd rs1 rs2 : regidx) (aq rl : Bool)
  | AMOAND_W (rd rs1 rs2 : regidx) (aq rl : Bool)
  | AMOOR_W (rd rs1 rs2 : regidx) (aq rl : Bool)
  | AMOMIN_W (rd rs1 rs2 : regidx) (aq rl : Bool)
  | AMOMAX_W (rd rs1 rs2 : regidx) (aq rl : Bool)
  | AMOMINU_W (rd rs1 rs2 : regidx) (aq rl : Bool)
  | AMOMAXU_W (rd rs1 rs2 : regidx) (aq rl : Bool)
  | LR_D (rd rs1 : regidx) (aq rl : Bool)
  | SC_D (rd rs1 rs2 : regidx) (aq rl : Bool)
  | AMOSWAP_D (rd rs1 rs2 : regidx) (aq rl : Bool)
  | AMOADD_D (rd rs1 rs2 : regidx) (aq rl : Bool)
  | AMOXOR_D (rd rs1 rs2 : regidx) (aq rl : Bool)
  | AMOAND_D (rd rs1 rs2 : regidx) (aq rl : Bool)
  | AMOOR_D (rd rs1 rs2 : regidx) (aq rl : Bool)
  | AMOMIN_D (rd rs1 rs2 : regidx) (aq rl : Bool)
  | AMOMAX_D (rd rs1 rs2 : regidx) (aq rl : Bool)
  | AMOMINU_D (rd rs1 rs2 : regidx) (aq rl : Bool)
  | AMOMAXU_D (rd rs1 rs2 : regidx) (aq rl : Bool)

  /- Zicsr instructions on the six CSRs of `JoltISA.SystemCSR`.
     Source: RISC-V ISA manual v20260120 (docs.riscv.org), unprivileged volume, page zicsr -/
  | CSRRW (rd : regidx) (csr : JoltISA.SystemCSR) (rs1 : regidx)
  | CSRRS (rd : regidx) (csr : JoltISA.SystemCSR) (rs1 : regidx)
  | CSRRC (rd : regidx) (csr : JoltISA.SystemCSR) (rs1 : regidx)
  | CSRRWI (rd : regidx) (csr : JoltISA.SystemCSR) (uimm : BitVec 5)
  | CSRRSI (rd : regidx) (csr : JoltISA.SystemCSR) (uimm : BitVec 5)
  | CSRRCI (rd : regidx) (csr : JoltISA.SystemCSR) (uimm : BitVec 5)

  /- MRET. `Decode.joltDecode` returns it for the word 0x30200073, the word for which
     `crates/jolt-program/src/image/decode.rs::decode_system` at the pinned upstream revision returns
     `SourceInstructionKind::MRET`.
     Source: RISC-V ISA manual v20260120 (docs.riscv.org), privileged volume, page priv-insns -/
  | MRET
  deriving Repr

namespace RiscvInstruction

end RiscvInstruction

end

-- From jolt-qed, `JoltBytecode/InstructionEquivalence/Instructions/Natives/Mul.lean`.

section

open LeanRV64D

open Sail Sail.ConcurrencyInterfaceV1 Sail.ConcurrencyInterfaceV1.PreSail LeanRV64D LeanRV64D.Functions

set_option autoImplicit true

noncomputable section

namespace Natives

/-- Sail operation descriptor for RV64 `MUL`. Cost: O(1), a constant record. -/
def sailMulOp : mul_op where
  result_part := VectorHalf.Low
  signed_rs1 := Signedness.Signed
  signed_rs2 := Signedness.Signed

end Natives

end

end

-- From jolt-qed, `JoltBytecode/InstructionEquivalence/Instructions/Natives/Mulhu.lean`.

section

open LeanRV64D

open Sail Sail.ConcurrencyInterfaceV1 Sail.ConcurrencyInterfaceV1.PreSail LeanRV64D LeanRV64D.Functions

set_option autoImplicit true

noncomputable section

namespace Natives

/-- Sail operation descriptor for RV64 `MULHU`. Cost: O(1), a constant record. -/
def sailMulhuOp : mul_op where
  result_part := VectorHalf.High
  signed_rs1 := Signedness.Unsigned
  signed_rs2 := Signedness.Unsigned

end Natives

end

end

-- From jolt-qed, `JoltBytecode/InstructionEquivalence/Instructions/ALUFamily/Mult/Mulh.lean`.

section

open LeanRV64D

set_option linter.unusedVariables false

open Sail Sail.ConcurrencyInterfaceV1 Sail.ConcurrencyInterfaceV1.PreSail LeanRV64D LeanRV64D.Functions

noncomputable section

/-!
# MULH

`mulhOp`. jolt-qed's `JoltISA.mulhProgramAuto`, `mulhProgramAuto_concrete` and
`mulh_correction_eq_mulhs` are not ported.
-/

/-- Sail operation descriptor for RV64 `MULH`. Cost: O(1), a constant record. -/
def mulhOp : mul_op :=
  { result_part := VectorHalf.High
    signed_rs1 := Signedness.Signed
    signed_rs2 := Signedness.Signed }

end

end

-- From jolt-qed, `JoltBytecode/InstructionEquivalence/Instructions/ALUFamily/Mult/Mulhsu.lean`.

section

open LeanRV64D

set_option linter.unusedVariables false

open Sail Sail.ConcurrencyInterfaceV1 Sail.ConcurrencyInterfaceV1.PreSail LeanRV64D LeanRV64D.Functions

noncomputable section

/-!
# MULHSU

`mulhsuOp`. jolt-qed's `JoltISA.mulhsuProgramAuto`, `mulhsuProgramAuto_concrete` and
`jolt_mulhsu_value_eq_mulhsu` are not ported.
-/

/-- Sail operation descriptor for RV64 `MULHSU`. Cost: O(1), a constant record. -/
def mulhsuOp : mul_op :=
  { result_part := VectorHalf.High
    signed_rs1 := Signedness.Signed
    signed_rs2 := Signedness.Unsigned }

end

end

-- From jolt-qed, `JoltBytecode/Step/Instructions.lean`.

section

/-!
# Which Sail instruction a Jolt instruction stands for

`RiscvInstruction.Matches`. jolt-qed's `joltRun`, `joltRun_eq_execute`, `Step.joltStep_base`,
`Step.joltStep_compressed` and `Step.execute_AMO_flags` are not ported.
-/

open Sail Sail.ConcurrencyInterfaceV1 Sail.ConcurrencyInterfaceV1.PreSail LeanRV64D LeanRV64D.Functions

namespace RiscvInstruction

/-- `Matches i ast`: `ast` is the Sail instruction that `i` stands for. FENCE
matches every Sail FENCE and FENCE_TSO, and atomics keep their `aq`/`rl` bits. -/
def Matches : RiscvInstruction → instruction → Prop
  | .LUI rd imm, ast => ast = .UTYPE (imm, rd, uop.LUI)
  | .AUIPC rd imm, ast => ast = .UTYPE (imm, rd, uop.AUIPC)
  | .JAL rd imm, ast => ast = .JAL (imm, rd)
  | .JALR rd rs1 imm, ast => ast = .JALR (imm, rs1, rd)
  | .BEQ rs1 rs2 imm, ast => ast = .BTYPE (imm, rs2, rs1, bop.BEQ)
  | .BNE rs1 rs2 imm, ast => ast = .BTYPE (imm, rs2, rs1, bop.BNE)
  | .BLT rs1 rs2 imm, ast => ast = .BTYPE (imm, rs2, rs1, bop.BLT)
  | .BGE rs1 rs2 imm, ast => ast = .BTYPE (imm, rs2, rs1, bop.BGE)
  | .BLTU rs1 rs2 imm, ast => ast = .BTYPE (imm, rs2, rs1, bop.BLTU)
  | .BGEU rs1 rs2 imm, ast => ast = .BTYPE (imm, rs2, rs1, bop.BGEU)
  | .LB rd rs1 imm, ast => ast = .LOAD (imm, rs1, rd, false, 1)
  | .LH rd rs1 imm, ast => ast = .LOAD (imm, rs1, rd, false, 2)
  | .LW rd rs1 imm, ast => ast = .LOAD (imm, rs1, rd, false, 4)
  | .LBU rd rs1 imm, ast => ast = .LOAD (imm, rs1, rd, true, 1)
  | .LHU rd rs1 imm, ast => ast = .LOAD (imm, rs1, rd, true, 2)
  | .ADDI rd rs1 imm, ast => ast = .ITYPE (imm, rs1, rd, iop.ADDI)
  | .SLTI rd rs1 imm, ast => ast = .ITYPE (imm, rs1, rd, iop.SLTI)
  | .SLTIU rd rs1 imm, ast => ast = .ITYPE (imm, rs1, rd, iop.SLTIU)
  | .XORI rd rs1 imm, ast => ast = .ITYPE (imm, rs1, rd, iop.XORI)
  | .ORI rd rs1 imm, ast => ast = .ITYPE (imm, rs1, rd, iop.ORI)
  | .ANDI rd rs1 imm, ast => ast = .ITYPE (imm, rs1, rd, iop.ANDI)
  | .SLLI rd rs1 shamt, ast => ast = .SHIFTIOP (shamt, rs1, rd, sop.SLLI)
  | .SRLI rd rs1 shamt, ast => ast = .SHIFTIOP (shamt, rs1, rd, sop.SRLI)
  | .SRAI rd rs1 shamt, ast => ast = .SHIFTIOP (shamt, rs1, rd, sop.SRAI)
  | .ADD rd rs1 rs2, ast => ast = .RTYPE (rs2, rs1, rd, rop.ADD)
  | .SUB rd rs1 rs2, ast => ast = .RTYPE (rs2, rs1, rd, rop.SUB)
  | .SLL rd rs1 rs2, ast => ast = .RTYPE (rs2, rs1, rd, rop.SLL)
  | .SLT rd rs1 rs2, ast => ast = .RTYPE (rs2, rs1, rd, rop.SLT)
  | .SLTU rd rs1 rs2, ast => ast = .RTYPE (rs2, rs1, rd, rop.SLTU)
  | .XOR rd rs1 rs2, ast => ast = .RTYPE (rs2, rs1, rd, rop.XOR)
  | .SRL rd rs1 rs2, ast => ast = .RTYPE (rs2, rs1, rd, rop.SRL)
  | .SRA rd rs1 rs2, ast => ast = .RTYPE (rs2, rs1, rd, rop.SRA)
  | .OR rd rs1 rs2, ast => ast = .RTYPE (rs2, rs1, rd, rop.OR)
  | .AND rd rs1 rs2, ast => ast = .RTYPE (rs2, rs1, rd, rop.AND)
  | .ANDN rd rs1 rs2, ast => ast = .ZBB_RTYPE (rs2, rs1, rd, brop_zbb.ANDN)
  | .FENCE, ast => (∃ fm pred succ rs1 rd, ast = .FENCE (fm, pred, succ, rs1, rd)) ∨ ast = .FENCE_TSO ()
  | .ECALL, ast => ast = .ECALL ()
  | .EBREAK, ast => ast = .EBREAK ()
  | .LWU rd rs1 imm, ast => ast = .LOAD (imm, rs1, rd, true, 4)
  | .LD rd rs1 imm, ast => ast = .LOAD (imm, rs1, rd, false, 8)
  | .ADDIW rd rs1 imm, ast => ast = .ADDIW (imm, rs1, rd)
  | .SLLIW rd rs1 shamt, ast => ast = .SHIFTIWOP (shamt, rs1, rd, sopw.SLLIW)
  | .SRLIW rd rs1 shamt, ast => ast = .SHIFTIWOP (shamt, rs1, rd, sopw.SRLIW)
  | .SRAIW rd rs1 shamt, ast => ast = .SHIFTIWOP (shamt, rs1, rd, sopw.SRAIW)
  | .ADDW rd rs1 rs2, ast => ast = .RTYPEW (rs2, rs1, rd, ropw.ADDW)
  | .SUBW rd rs1 rs2, ast => ast = .RTYPEW (rs2, rs1, rd, ropw.SUBW)
  | .SLLW rd rs1 rs2, ast => ast = .RTYPEW (rs2, rs1, rd, ropw.SLLW)
  | .SRLW rd rs1 rs2, ast => ast = .RTYPEW (rs2, rs1, rd, ropw.SRLW)
  | .SRAW rd rs1 rs2, ast => ast = .RTYPEW (rs2, rs1, rd, ropw.SRAW)
  | .MUL rd rs1 rs2, ast => ast = .MUL (rs2, rs1, rd, Natives.sailMulOp)
  | .MULH rd rs1 rs2, ast => ast = .MUL (rs2, rs1, rd, mulhOp)
  | .MULHU rd rs1 rs2, ast => ast = .MUL (rs2, rs1, rd, Natives.sailMulhuOp)
  | .MULHSU rd rs1 rs2, ast => ast = .MUL (rs2, rs1, rd, mulhsuOp)
  | .DIV rd rs1 rs2 _, ast => ast = .DIV (rs2, rs1, rd, false)
  | .DIVU rd rs1 rs2 _, ast => ast = .DIV (rs2, rs1, rd, true)
  | .REM rd rs1 rs2 _, ast => ast = .REM (rs2, rs1, rd, false)
  | .REMU rd rs1 rs2 _, ast => ast = .REM (rs2, rs1, rd, true)
  | .MULW rd rs1 rs2, ast => ast = .MULW (rs2, rs1, rd)
  | .DIVW rd rs1 rs2 _, ast => ast = .DIVW (rs2, rs1, rd, false)
  | .DIVUW rd rs1 rs2 _, ast => ast = .DIVW (rs2, rs1, rd, true)
  | .REMW rd rs1 rs2 _, ast => ast = .REMW (rs2, rs1, rd, false)
  | .REMUW rd rs1 rs2 _, ast => ast = .REMW (rs2, rs1, rd, true)
  | .LR_W rd rs1 aq rl, ast => ast = .LOADRES (aq, rl, rs1, 4, rd)
  | .SC_W rd rs1 rs2 aq rl, ast => ast = .STORECON (aq, rl, rs2, rs1, 4, rd)
  | .SB rs2 rs1 imm, ast => ast = .STORE (imm, rs2, rs1, 1)
  | .SH rs2 rs1 imm, ast => ast = .STORE (imm, rs2, rs1, 2)
  | .SW rs2 rs1 imm, ast => ast = .STORE (imm, rs2, rs1, 4)
  | .SD rs2 rs1 imm, ast => ast = .STORE (imm, rs2, rs1, 8)
  | .AMOSWAP_W rd rs1 rs2 aq rl, ast => ast = .AMO (amoop.AMOSWAP, aq, rl, rs2, rs1, 4, rd)
  | .AMOADD_W rd rs1 rs2 aq rl, ast => ast = .AMO (amoop.AMOADD, aq, rl, rs2, rs1, 4, rd)
  | .AMOXOR_W rd rs1 rs2 aq rl, ast => ast = .AMO (amoop.AMOXOR, aq, rl, rs2, rs1, 4, rd)
  | .AMOAND_W rd rs1 rs2 aq rl, ast => ast = .AMO (amoop.AMOAND, aq, rl, rs2, rs1, 4, rd)
  | .AMOOR_W rd rs1 rs2 aq rl, ast => ast = .AMO (amoop.AMOOR, aq, rl, rs2, rs1, 4, rd)
  | .AMOMIN_W rd rs1 rs2 aq rl, ast => ast = .AMO (amoop.AMOMIN, aq, rl, rs2, rs1, 4, rd)
  | .AMOMAX_W rd rs1 rs2 aq rl, ast => ast = .AMO (amoop.AMOMAX, aq, rl, rs2, rs1, 4, rd)
  | .AMOMINU_W rd rs1 rs2 aq rl, ast => ast = .AMO (amoop.AMOMINU, aq, rl, rs2, rs1, 4, rd)
  | .AMOMAXU_W rd rs1 rs2 aq rl, ast => ast = .AMO (amoop.AMOMAXU, aq, rl, rs2, rs1, 4, rd)
  | .LR_D rd rs1 aq rl, ast => ast = .LOADRES (aq, rl, rs1, 8, rd)
  | .SC_D rd rs1 rs2 aq rl, ast => ast = .STORECON (aq, rl, rs2, rs1, 8, rd)
  | .AMOSWAP_D rd rs1 rs2 aq rl, ast => ast = .AMO (amoop.AMOSWAP, aq, rl, rs2, rs1, 8, rd)
  | .AMOADD_D rd rs1 rs2 aq rl, ast => ast = .AMO (amoop.AMOADD, aq, rl, rs2, rs1, 8, rd)
  | .AMOXOR_D rd rs1 rs2 aq rl, ast => ast = .AMO (amoop.AMOXOR, aq, rl, rs2, rs1, 8, rd)
  | .AMOAND_D rd rs1 rs2 aq rl, ast => ast = .AMO (amoop.AMOAND, aq, rl, rs2, rs1, 8, rd)
  | .AMOOR_D rd rs1 rs2 aq rl, ast => ast = .AMO (amoop.AMOOR, aq, rl, rs2, rs1, 8, rd)
  | .AMOMIN_D rd rs1 rs2 aq rl, ast => ast = .AMO (amoop.AMOMIN, aq, rl, rs2, rs1, 8, rd)
  | .AMOMAX_D rd rs1 rs2 aq rl, ast => ast = .AMO (amoop.AMOMAX, aq, rl, rs2, rs1, 8, rd)
  | .AMOMINU_D rd rs1 rs2 aq rl, ast => ast = .AMO (amoop.AMOMINU, aq, rl, rs2, rs1, 8, rd)
  | .AMOMAXU_D rd rs1 rs2 aq rl, ast => ast = .AMO (amoop.AMOMAXU, aq, rl, rs2, rs1, 8, rd)
  | .CSRRW rd csr rs1, ast => ast = .CSRReg ((JoltISA.SystemCSR.address csr), rs1, rd, csrop.CSRRW)
  | .CSRRS rd csr rs1, ast => ast = .CSRReg ((JoltISA.SystemCSR.address csr), rs1, rd, csrop.CSRRS)
  | .CSRRC rd csr rs1, ast => ast = .CSRReg ((JoltISA.SystemCSR.address csr), rs1, rd, csrop.CSRRC)
  | .CSRRWI rd csr uimm, ast => ast = .CSRImm ((JoltISA.SystemCSR.address csr), uimm, rd, csrop.CSRRW)
  | .CSRRSI rd csr uimm, ast => ast = .CSRImm ((JoltISA.SystemCSR.address csr), uimm, rd, csrop.CSRRS)
  | .CSRRCI rd csr uimm, ast => ast = .CSRImm ((JoltISA.SystemCSR.address csr), uimm, rd, csrop.CSRRC)
  | .MRET, ast => ast = .MRET ()

end RiscvInstruction

end
