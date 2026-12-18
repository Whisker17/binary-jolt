import BinaryJoltQed.Refinement.Instructions
import BinaryJoltQed.Run.State

/-!
# Source instruction offsets

The source decoder appends a zero bit to branch and `JAL` offsets, so any decoded source
instruction satisfies `evenOffset`.
-/

namespace BinaryJoltQed.Run

open BinaryJoltQed.Rv64i

private def decodedEvenOffset : RiscvInstruction → Prop
  | .BEQ _ _ imm | .BNE _ _ imm | .BLT _ _ imm | .BGE _ _ imm
  | .BLTU _ _ imm | .BGEU _ _ imm => imm.getLsbD 0 = false
  | .JAL _ imm => imm.getLsbD 0 = false
  | _ => True

private theorem decodedEvenOffset_of_joltDecode {bits : BitVec 32} {i : RiscvInstruction}
    (h : Decode.joltDecode bits 0 = some i) : decodedEvenOffset i := by
  unfold Decode.joltDecode at h
  dsimp only at h
  simp only [Option.map] at h
  have branch : (Decode.immB bits).getLsbD 0 = false := by
    simp only [Decode.immB, BitVec.getLsbD_append, Nat.zero_lt_one, ite_true, BitVec.getLsbD_zero]
  have jump : (Decode.immJ bits).getLsbD 0 = false := by
    simp only [Decode.immJ, BitVec.getLsbD_append, Nat.zero_lt_one, ite_true, BitVec.getLsbD_zero]
  repeat' split at h
  all_goals cases h
  all_goals first | exact True.intro | exact branch | exact jump

/-- A decoded source instruction passes the machine's offset alignment check. -/
theorem evenOffset_of_sourceDecodes {bits : BitVec 32} {i : Instr}
    (h : SourceDecodes bits i) : evenOffset i = true := by
  cases i <;> try rfl
  all_goals try cases ‹BranchOp›
  all_goals
    obtain ⟨riscv, hr, hd⟩ := h
    simp only [toRiscv, Option.some.injEq] at hr
    subst riscv
    simpa [evenOffset, decodedEvenOffset] using decodedEvenOffset_of_joltDecode hd

end BinaryJoltQed.Run
