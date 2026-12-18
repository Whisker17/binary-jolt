import BinaryJoltQed.Machine
import BinaryJoltQed.Hart.Agreement

/-!
The embedding of the machine instruction catalogue into Hart's instruction representation
(`RiscvInstruction`, `Hart/Instruction.lean`) and Sail.
Operand order and widths follow `RiscvInstruction.Matches`.
-/

open Sail Sail.ConcurrencyInterfaceV1 LeanRV64D

namespace BinaryJoltQed.Rv64i

/-- The `RiscvInstruction` with the same operands. The private success marker has no
`RiscvInstruction` constructor and no standard RISC-V encoding. The division and remainder
constructors carry an advice word that `RiscvInstruction.Matches` ignores; it is zero here, the
advice `SourceDecodes` passes to `Decode.joltDecode`. -/
def toRiscv : Instr → Option RiscvInstruction
  | .lui rd imm => some (.LUI (.Regidx rd) imm)
  | .auipc rd imm => some (.AUIPC (.Regidx rd) imm)
  | .jal rd imm => some (.JAL (.Regidx rd) imm)
  | .jalr rd rs1 imm => some (.JALR (.Regidx rd) (.Regidx rs1) imm)
  | .addiw rd rs1 imm => some (.ADDIW (.Regidx rd) (.Regidx rs1) imm)
  | .branch .beq rs1 rs2 imm => some (.BEQ (.Regidx rs1) (.Regidx rs2) imm)
  | .branch .bne rs1 rs2 imm => some (.BNE (.Regidx rs1) (.Regidx rs2) imm)
  | .branch .blt rs1 rs2 imm => some (.BLT (.Regidx rs1) (.Regidx rs2) imm)
  | .branch .bge rs1 rs2 imm => some (.BGE (.Regidx rs1) (.Regidx rs2) imm)
  | .branch .bltu rs1 rs2 imm => some (.BLTU (.Regidx rs1) (.Regidx rs2) imm)
  | .branch .bgeu rs1 rs2 imm => some (.BGEU (.Regidx rs1) (.Regidx rs2) imm)
  | .load .lb rd rs1 imm => some (.LB (.Regidx rd) (.Regidx rs1) imm)
  | .load .lh rd rs1 imm => some (.LH (.Regidx rd) (.Regidx rs1) imm)
  | .load .lw rd rs1 imm => some (.LW (.Regidx rd) (.Regidx rs1) imm)
  | .load .ld rd rs1 imm => some (.LD (.Regidx rd) (.Regidx rs1) imm)
  | .load .lbu rd rs1 imm => some (.LBU (.Regidx rd) (.Regidx rs1) imm)
  | .load .lhu rd rs1 imm => some (.LHU (.Regidx rd) (.Regidx rs1) imm)
  | .load .lwu rd rs1 imm => some (.LWU (.Regidx rd) (.Regidx rs1) imm)
  | .store .sb rs2 rs1 imm => some (.SB (.Regidx rs2) (.Regidx rs1) imm)
  | .store .sh rs2 rs1 imm => some (.SH (.Regidx rs2) (.Regidx rs1) imm)
  | .store .sw rs2 rs1 imm => some (.SW (.Regidx rs2) (.Regidx rs1) imm)
  | .store .sd rs2 rs1 imm => some (.SD (.Regidx rs2) (.Regidx rs1) imm)
  | .opImm .addi rd rs1 imm => some (.ADDI (.Regidx rd) (.Regidx rs1) imm)
  | .opImm .slti rd rs1 imm => some (.SLTI (.Regidx rd) (.Regidx rs1) imm)
  | .opImm .sltiu rd rs1 imm => some (.SLTIU (.Regidx rd) (.Regidx rs1) imm)
  | .opImm .xori rd rs1 imm => some (.XORI (.Regidx rd) (.Regidx rs1) imm)
  | .opImm .ori rd rs1 imm => some (.ORI (.Regidx rd) (.Regidx rs1) imm)
  | .opImm .andi rd rs1 imm => some (.ANDI (.Regidx rd) (.Regidx rs1) imm)
  | .shiftImm .slli rd rs1 shamt => some (.SLLI (.Regidx rd) (.Regidx rs1) shamt)
  | .shiftImm .srli rd rs1 shamt => some (.SRLI (.Regidx rd) (.Regidx rs1) shamt)
  | .shiftImm .srai rd rs1 shamt => some (.SRAI (.Regidx rd) (.Regidx rs1) shamt)
  | .shiftImmW .slliw rd rs1 shamt => some (.SLLIW (.Regidx rd) (.Regidx rs1) shamt)
  | .shiftImmW .srliw rd rs1 shamt => some (.SRLIW (.Regidx rd) (.Regidx rs1) shamt)
  | .shiftImmW .sraiw rd rs1 shamt => some (.SRAIW (.Regidx rd) (.Regidx rs1) shamt)
  | .op .add rd rs1 rs2 => some (.ADD (.Regidx rd) (.Regidx rs1) (.Regidx rs2))
  | .op .sub rd rs1 rs2 => some (.SUB (.Regidx rd) (.Regidx rs1) (.Regidx rs2))
  | .op .sll rd rs1 rs2 => some (.SLL (.Regidx rd) (.Regidx rs1) (.Regidx rs2))
  | .op .slt rd rs1 rs2 => some (.SLT (.Regidx rd) (.Regidx rs1) (.Regidx rs2))
  | .op .sltu rd rs1 rs2 => some (.SLTU (.Regidx rd) (.Regidx rs1) (.Regidx rs2))
  | .op .xor rd rs1 rs2 => some (.XOR (.Regidx rd) (.Regidx rs1) (.Regidx rs2))
  | .op .srl rd rs1 rs2 => some (.SRL (.Regidx rd) (.Regidx rs1) (.Regidx rs2))
  | .op .sra rd rs1 rs2 => some (.SRA (.Regidx rd) (.Regidx rs1) (.Regidx rs2))
  | .op .or rd rs1 rs2 => some (.OR (.Regidx rd) (.Regidx rs1) (.Regidx rs2))
  | .op .and rd rs1 rs2 => some (.AND (.Regidx rd) (.Regidx rs1) (.Regidx rs2))
  | .opW .addw rd rs1 rs2 => some (.ADDW (.Regidx rd) (.Regidx rs1) (.Regidx rs2))
  | .opW .subw rd rs1 rs2 => some (.SUBW (.Regidx rd) (.Regidx rs1) (.Regidx rs2))
  | .opW .sllw rd rs1 rs2 => some (.SLLW (.Regidx rd) (.Regidx rs1) (.Regidx rs2))
  | .opW .srlw rd rs1 rs2 => some (.SRLW (.Regidx rd) (.Regidx rs1) (.Regidx rs2))
  | .opW .sraw rd rs1 rs2 => some (.SRAW (.Regidx rd) (.Regidx rs1) (.Regidx rs2))
  | .mulDiv .mul rd rs1 rs2 => some (.MUL (.Regidx rd) (.Regidx rs1) (.Regidx rs2))
  | .mulDiv .mulh rd rs1 rs2 => some (.MULH (.Regidx rd) (.Regidx rs1) (.Regidx rs2))
  | .mulDiv .mulhsu rd rs1 rs2 => some (.MULHSU (.Regidx rd) (.Regidx rs1) (.Regidx rs2))
  | .mulDiv .mulhu rd rs1 rs2 => some (.MULHU (.Regidx rd) (.Regidx rs1) (.Regidx rs2))
  | .mulDiv .div rd rs1 rs2 => some (.DIV (.Regidx rd) (.Regidx rs1) (.Regidx rs2) 0)
  | .mulDiv .divu rd rs1 rs2 => some (.DIVU (.Regidx rd) (.Regidx rs1) (.Regidx rs2) 0)
  | .mulDiv .rem rd rs1 rs2 => some (.REM (.Regidx rd) (.Regidx rs1) (.Regidx rs2) 0)
  | .mulDiv .remu rd rs1 rs2 => some (.REMU (.Regidx rd) (.Regidx rs1) (.Regidx rs2) 0)
  | .mulDivW .mulw rd rs1 rs2 => some (.MULW (.Regidx rd) (.Regidx rs1) (.Regidx rs2))
  | .mulDivW .divw rd rs1 rs2 => some (.DIVW (.Regidx rd) (.Regidx rs1) (.Regidx rs2) 0)
  | .mulDivW .divuw rd rs1 rs2 => some (.DIVUW (.Regidx rd) (.Regidx rs1) (.Regidx rs2) 0)
  | .mulDivW .remw rd rs1 rs2 => some (.REMW (.Regidx rd) (.Regidx rs1) (.Regidx rs2) 0)
  | .mulDivW .remuw rd rs1 rs2 => some (.REMUW (.Regidx rd) (.Regidx rs1) (.Regidx rs2) 0)
  | .fence => some .FENCE
  | .ecall => some .ECALL
  | .ebreak => some .EBREAK
  | .success => none

/-- The fetched AST may retain fields the machine ignores, such as the FENCE masks. -/
def Matches (i : Instr) (ast : instruction) : Prop :=
  match toRiscv i with
  | some riscv => riscv.Matches ast
  | none => False

/-- The word `bits` encodes the listed instruction: for `success`, `bits` is exactly
`Decode.joltSuccessWord`; otherwise `Decode.joltDecode` returns the instruction's `toRiscv`
image. -/
def SourceDecodes (bits : BitVec 32) (i : Instr) : Prop :=
  if i = .success then bits = Decode.joltSuccessWord
  else ∃ riscv, toRiscv i = some riscv ∧ Decode.joltDecode bits 0 = some riscv

/-- `SourceDecodes` admits every MISC-MEM word with funct3 zero as FENCE, including
FENCE.TSO. -/
private theorem SourceDecodes.fence (bits : BitVec 32)
    (hop : (bits.extractLsb 6 0).toNat = 0x0F) (hf : Decode.funct3 bits = 0) :
    SourceDecodes bits .fence := by
  refine ⟨.FENCE, rfl, ?_⟩
  simp [Decode.joltDecode, hop, hf]

/-- Decode agreement applies on the stepping state, including arbitrary FENCE fields
and the distinct FENCE_TSO AST. -/
theorem SourceDecodes.sail {bits : BitVec 32} {i : Instr} (h : SourceDecodes bits i)
    (hi : i ≠ .success) (s : SailState)
    (hinv : Step.StepInvariant s)
    (hmisa : s.regs.get? Register.misa = some Decode.resetMisa) :
    ∃ ast, Functions.ext_decode bits s = .ok ast s ∧ Matches i ast := by
  unfold SourceDecodes at h
  rw [ite_eq_right hi] at h
  obtain ⟨riscv, hr, hd⟩ := h
  obtain ⟨ast, hs, hm⟩ := Decode.joltDecode_agrees bits 0 riscv hd s hinv hmisa
  exact ⟨ast, hs, by simpa only [Matches, hr] using hm⟩

/-- A canonical Sail AST for each standard instruction. Decoding can yield a different
matching AST for FENCE. The private halt has no Sail AST. -/
def toAst : Instr → Option instruction
  | .lui rd imm => some (.UTYPE (imm, .Regidx rd, .LUI))
  | .auipc rd imm => some (.UTYPE (imm, .Regidx rd, .AUIPC))
  | .jal rd imm => some (.JAL (imm, .Regidx rd))
  | .jalr rd rs1 imm => some (.JALR (imm, .Regidx rs1, .Regidx rd))
  | .addiw rd rs1 imm => some (.ADDIW (imm, .Regidx rs1, .Regidx rd))
  | .branch .beq rs1 rs2 imm => some (.BTYPE (imm, .Regidx rs2, .Regidx rs1, .BEQ))
  | .branch .bne rs1 rs2 imm => some (.BTYPE (imm, .Regidx rs2, .Regidx rs1, .BNE))
  | .branch .blt rs1 rs2 imm => some (.BTYPE (imm, .Regidx rs2, .Regidx rs1, .BLT))
  | .branch .bge rs1 rs2 imm => some (.BTYPE (imm, .Regidx rs2, .Regidx rs1, .BGE))
  | .branch .bltu rs1 rs2 imm => some (.BTYPE (imm, .Regidx rs2, .Regidx rs1, .BLTU))
  | .branch .bgeu rs1 rs2 imm => some (.BTYPE (imm, .Regidx rs2, .Regidx rs1, .BGEU))
  | .load .lb rd rs1 imm => some (.LOAD (imm, .Regidx rs1, .Regidx rd, false, 1))
  | .load .lh rd rs1 imm => some (.LOAD (imm, .Regidx rs1, .Regidx rd, false, 2))
  | .load .lw rd rs1 imm => some (.LOAD (imm, .Regidx rs1, .Regidx rd, false, 4))
  | .load .ld rd rs1 imm => some (.LOAD (imm, .Regidx rs1, .Regidx rd, false, 8))
  | .load .lbu rd rs1 imm => some (.LOAD (imm, .Regidx rs1, .Regidx rd, true, 1))
  | .load .lhu rd rs1 imm => some (.LOAD (imm, .Regidx rs1, .Regidx rd, true, 2))
  | .load .lwu rd rs1 imm => some (.LOAD (imm, .Regidx rs1, .Regidx rd, true, 4))
  | .store .sb rs2 rs1 imm => some (.STORE (imm, .Regidx rs2, .Regidx rs1, 1))
  | .store .sh rs2 rs1 imm => some (.STORE (imm, .Regidx rs2, .Regidx rs1, 2))
  | .store .sw rs2 rs1 imm => some (.STORE (imm, .Regidx rs2, .Regidx rs1, 4))
  | .store .sd rs2 rs1 imm => some (.STORE (imm, .Regidx rs2, .Regidx rs1, 8))
  | .opImm .addi rd rs1 imm => some (.ITYPE (imm, .Regidx rs1, .Regidx rd, .ADDI))
  | .opImm .slti rd rs1 imm => some (.ITYPE (imm, .Regidx rs1, .Regidx rd, .SLTI))
  | .opImm .sltiu rd rs1 imm => some (.ITYPE (imm, .Regidx rs1, .Regidx rd, .SLTIU))
  | .opImm .xori rd rs1 imm => some (.ITYPE (imm, .Regidx rs1, .Regidx rd, .XORI))
  | .opImm .ori rd rs1 imm => some (.ITYPE (imm, .Regidx rs1, .Regidx rd, .ORI))
  | .opImm .andi rd rs1 imm => some (.ITYPE (imm, .Regidx rs1, .Regidx rd, .ANDI))
  | .shiftImm .slli rd rs1 shamt => some (.SHIFTIOP (shamt, .Regidx rs1, .Regidx rd, .SLLI))
  | .shiftImm .srli rd rs1 shamt => some (.SHIFTIOP (shamt, .Regidx rs1, .Regidx rd, .SRLI))
  | .shiftImm .srai rd rs1 shamt => some (.SHIFTIOP (shamt, .Regidx rs1, .Regidx rd, .SRAI))
  | .shiftImmW .slliw rd rs1 shamt => some (.SHIFTIWOP (shamt, .Regidx rs1, .Regidx rd, .SLLIW))
  | .shiftImmW .srliw rd rs1 shamt => some (.SHIFTIWOP (shamt, .Regidx rs1, .Regidx rd, .SRLIW))
  | .shiftImmW .sraiw rd rs1 shamt => some (.SHIFTIWOP (shamt, .Regidx rs1, .Regidx rd, .SRAIW))
  | .op .add rd rs1 rs2 => some (.RTYPE (.Regidx rs2, .Regidx rs1, .Regidx rd, .ADD))
  | .op .sub rd rs1 rs2 => some (.RTYPE (.Regidx rs2, .Regidx rs1, .Regidx rd, .SUB))
  | .op .sll rd rs1 rs2 => some (.RTYPE (.Regidx rs2, .Regidx rs1, .Regidx rd, .SLL))
  | .op .slt rd rs1 rs2 => some (.RTYPE (.Regidx rs2, .Regidx rs1, .Regidx rd, .SLT))
  | .op .sltu rd rs1 rs2 => some (.RTYPE (.Regidx rs2, .Regidx rs1, .Regidx rd, .SLTU))
  | .op .xor rd rs1 rs2 => some (.RTYPE (.Regidx rs2, .Regidx rs1, .Regidx rd, .XOR))
  | .op .srl rd rs1 rs2 => some (.RTYPE (.Regidx rs2, .Regidx rs1, .Regidx rd, .SRL))
  | .op .sra rd rs1 rs2 => some (.RTYPE (.Regidx rs2, .Regidx rs1, .Regidx rd, .SRA))
  | .op .or rd rs1 rs2 => some (.RTYPE (.Regidx rs2, .Regidx rs1, .Regidx rd, .OR))
  | .op .and rd rs1 rs2 => some (.RTYPE (.Regidx rs2, .Regidx rs1, .Regidx rd, .AND))
  | .opW .addw rd rs1 rs2 => some (.RTYPEW (.Regidx rs2, .Regidx rs1, .Regidx rd, .ADDW))
  | .opW .subw rd rs1 rs2 => some (.RTYPEW (.Regidx rs2, .Regidx rs1, .Regidx rd, .SUBW))
  | .opW .sllw rd rs1 rs2 => some (.RTYPEW (.Regidx rs2, .Regidx rs1, .Regidx rd, .SLLW))
  | .opW .srlw rd rs1 rs2 => some (.RTYPEW (.Regidx rs2, .Regidx rs1, .Regidx rd, .SRLW))
  | .opW .sraw rd rs1 rs2 => some (.RTYPEW (.Regidx rs2, .Regidx rs1, .Regidx rd, .SRAW))
  | .mulDiv .mul rd rs1 rs2 => some (.MUL (.Regidx rs2, .Regidx rs1, .Regidx rd, Natives.sailMulOp))
  | .mulDiv .mulh rd rs1 rs2 => some (.MUL (.Regidx rs2, .Regidx rs1, .Regidx rd, mulhOp))
  | .mulDiv .mulhsu rd rs1 rs2 => some (.MUL (.Regidx rs2, .Regidx rs1, .Regidx rd, mulhsuOp))
  | .mulDiv .mulhu rd rs1 rs2 =>
      some (.MUL (.Regidx rs2, .Regidx rs1, .Regidx rd, Natives.sailMulhuOp))
  | .mulDiv .div rd rs1 rs2 => some (.DIV (.Regidx rs2, .Regidx rs1, .Regidx rd, false))
  | .mulDiv .divu rd rs1 rs2 => some (.DIV (.Regidx rs2, .Regidx rs1, .Regidx rd, true))
  | .mulDiv .rem rd rs1 rs2 => some (.REM (.Regidx rs2, .Regidx rs1, .Regidx rd, false))
  | .mulDiv .remu rd rs1 rs2 => some (.REM (.Regidx rs2, .Regidx rs1, .Regidx rd, true))
  | .mulDivW .mulw rd rs1 rs2 => some (.MULW (.Regidx rs2, .Regidx rs1, .Regidx rd))
  | .mulDivW .divw rd rs1 rs2 => some (.DIVW (.Regidx rs2, .Regidx rs1, .Regidx rd, false))
  | .mulDivW .divuw rd rs1 rs2 => some (.DIVW (.Regidx rs2, .Regidx rs1, .Regidx rd, true))
  | .mulDivW .remw rd rs1 rs2 => some (.REMW (.Regidx rs2, .Regidx rs1, .Regidx rd, false))
  | .mulDivW .remuw rd rs1 rs2 => some (.REMW (.Regidx rs2, .Regidx rs1, .Regidx rd, true))
  | .fence => some (.FENCE (0, 0, 0, .Regidx 0, .Regidx 0))
  | .ecall => some (.ECALL ())
  | .ebreak => some (.EBREAK ())
  | .success => none

/-- The canonical AST agrees with Hart's instruction correspondence `RiscvInstruction.Matches`. -/
theorem toAst_matches (i : Instr) (hi : i ≠ .success) :
    ∃ ast, toAst i = some ast ∧ Matches i ast := by
  cases i with
  | lui rd imm => exact ⟨_, rfl, rfl⟩
  | auipc rd imm => exact ⟨_, rfl, rfl⟩
  | jal rd imm => exact ⟨_, rfl, rfl⟩
  | jalr rd rs1 imm => exact ⟨_, rfl, rfl⟩
  | addiw rd rs1 imm => exact ⟨_, rfl, rfl⟩
  | fence => exact ⟨_, rfl, Or.inl ⟨0, 0, 0, .Regidx 0, .Regidx 0, rfl⟩⟩
  | ecall => exact ⟨_, rfl, rfl⟩
  | ebreak => exact ⟨_, rfl, rfl⟩
  | branch op rs1 rs2 imm => cases op <;> exact ⟨_, rfl, rfl⟩
  | load op rd rs1 imm => cases op <;> exact ⟨_, rfl, rfl⟩
  | store op rs2 rs1 imm => cases op <;> exact ⟨_, rfl, rfl⟩
  | opImm op rd rs1 imm => cases op <;> exact ⟨_, rfl, rfl⟩
  | shiftImm op rd rs1 shamt => cases op <;> exact ⟨_, rfl, rfl⟩
  | shiftImmW op rd rs1 shamt => cases op <;> exact ⟨_, rfl, rfl⟩
  | op op rd rs1 rs2 => cases op <;> exact ⟨_, rfl, rfl⟩
  | opW op rd rs1 rs2 => cases op <;> exact ⟨_, rfl, rfl⟩
  | mulDiv op rd rs1 rs2 => cases op <;> exact ⟨_, rfl, rfl⟩
  | mulDivW op rd rs1 rs2 => cases op <;> exact ⟨_, rfl, rfl⟩
  | success => exact (hi rfl).elim

end BinaryJoltQed.Rv64i
