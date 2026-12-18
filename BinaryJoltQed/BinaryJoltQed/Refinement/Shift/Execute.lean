import BinaryJoltQed.Refinement.Relation

/-!
# How Sail computes the destination value for each of the twelve shift instructions

`Instr.inS2` selects SLLI, SRLI and SRAI (`execute_SHIFTIOP`),
SLLIW, SRLIW and SRAIW (`execute_SHIFTIWOP`), SLL, SRL and SRA (`execute_RTYPE`), and SLLW, SRLW and
SRAW (`execute_RTYPEW`). Each theorem reads the source registers explicitly and states that Sail
writes the machine's shift result to the destination. Sail masks a doubleword shift amount to its
low six bits and a word shift amount to its low five bits, as `RegOp.eval` and `RegWOp.eval` do.
-/

open Sail Sail.ConcurrencyInterfaceV1 LeanRV64D LeanRV64D.Functions

noncomputable section

namespace BinaryJoltQed.Rv64i

/-- Sail's left shift is core left shift by the amount's value. -/
private theorem sail_shl {n m : Nat} (a : BitVec n) (x : BitVec m) :
    shift_bits_left a x = a <<< x.toNat := rfl

/-- Sail's logical right shift is core logical right shift by the amount's value. -/
private theorem sail_shr {n m : Nat} (a : BitVec n) (x : BitVec m) :
    shift_bits_right a x = a >>> x.toNat := rfl

/-- Sail's arithmetic right shift is core arithmetic right shift by the amount's value. -/
private theorem sail_sar {n m : Nat} (a : BitVec n) (x : BitVec m) :
    shift_bits_right_arith a x = a.sshiftRight x.toNat := by
  simp [shift_bits_right_arith, Sail.BitVec.toNatInt]

/-- Sail's extraction of the low `hi + 1` bits keeps the value modulo `2 ^ (hi + 1)`. -/
private theorem sail_extract_toNat {w : Nat} (x : BitVec w) (hi : Nat) :
    (Sail.BitVec.extractLsb x hi 0).toNat = x.toNat % 2 ^ (hi + 1) := by
  simp [Sail.BitVec.extractLsb, BitVec.extractLsb_toNat]

/-- The top bit index of a doubleword shift amount in Sail is 5. -/
private theorem log2_xlen_hi : ((↑Functions.log2_xlen : Int) - 1).toNat = 5 := by
  simp [Functions.log2_xlen]

/-- A six-bit immediate shift amount survives Sail's six-bit mask. -/
private theorem shamt6 (x : BitVec 6) : x.toNat % 2 ^ (5 + 1) = x.toNat := Nat.mod_eq_of_lt x.isLt

/-- Sail's six-bit mask of a register is the machine's six-bit truncation. -/
private theorem low6 (b : Word) : b.toNat % 2 ^ (5 + 1) = (b.setWidth 6).toNat := by
  simp [BitVec.toNat_setWidth]

/-- Sail's five-bit mask of a register's low word is the machine's five-bit truncation. -/
private theorem low5 (b : Word) : (b.setWidth 32).toNat % 2 ^ (4 + 1) = (b.setWidth 5).toNat := by
  simp only [BitVec.toNat_setWidth]
  exact Nat.mod_mod_of_dvd _ (by decide)

/-- Sail's SLLI writes the left shift of `rs1` by the immediate amount to `rd`. -/
theorem execute_slli_run (s : SailState) (rs1 rd : Reg) (shamt : BitVec 6) (a : Word)
    (h1 : rX_bits (.Regidx rs1) s = .ok a s) :
    execute (.SHIFTIOP (shamt, .Regidx rs1, .Regidx rd, .SLLI)) s =
      .ok RETIRE_SUCCESS (stateAfterWrite s (.Regidx rd) (ShiftImmOp.eval .slli a shamt.toNat)) := by
  simp only [execute, execute_SHIFTIOP, bind, EStateM.bind, pure, EStateM.pure,
    h1, wX_bits_stateAfterWrite, sail_shl, sail_extract_toNat, log2_xlen_hi, shamt6, ShiftImmOp.eval]

/-- Sail's SRLI writes the logical right shift of `rs1` by the immediate amount to `rd`. -/
theorem execute_srli_run (s : SailState) (rs1 rd : Reg) (shamt : BitVec 6) (a : Word)
    (h1 : rX_bits (.Regidx rs1) s = .ok a s) :
    execute (.SHIFTIOP (shamt, .Regidx rs1, .Regidx rd, .SRLI)) s =
      .ok RETIRE_SUCCESS (stateAfterWrite s (.Regidx rd) (ShiftImmOp.eval .srli a shamt.toNat)) := by
  simp only [execute, execute_SHIFTIOP, bind, EStateM.bind, pure, EStateM.pure,
    h1, wX_bits_stateAfterWrite, sail_shr, sail_extract_toNat, log2_xlen_hi, shamt6, ShiftImmOp.eval]

/-- Sail's SRAI writes the arithmetic right shift of `rs1` by the immediate amount to `rd`. -/
theorem execute_srai_run (s : SailState) (rs1 rd : Reg) (shamt : BitVec 6) (a : Word)
    (h1 : rX_bits (.Regidx rs1) s = .ok a s) :
    execute (.SHIFTIOP (shamt, .Regidx rs1, .Regidx rd, .SRAI)) s =
      .ok RETIRE_SUCCESS (stateAfterWrite s (.Regidx rd) (ShiftImmOp.eval .srai a shamt.toNat)) := by
  simp only [execute, execute_SHIFTIOP, bind, EStateM.bind, pure, EStateM.pure,
    h1, wX_bits_stateAfterWrite, sail_sar, sail_extract_toNat, log2_xlen_hi, shamt6, ShiftImmOp.eval]

/-- Sail's SLLIW writes the sign-extended left shift of the low word of `rs1` by the
immediate amount to `rd`. -/
theorem execute_slliw_run (s : SailState) (rs1 rd : Reg) (shamt : BitVec 5) (a : Word)
    (h1 : rX_bits (.Regidx rs1) s = .ok a s) :
    execute (.SHIFTIWOP (shamt, .Regidx rs1, .Regidx rd, .SLLIW)) s =
      .ok RETIRE_SUCCESS (stateAfterWrite s (.Regidx rd) (ShiftImmWOp.eval .slliw a shamt.toNat)) := by
  simp only [execute, execute_SHIFTIWOP, bind, EStateM.bind, pure, EStateM.pure,
    h1, wX_bits_stateAfterWrite, sail_shl, sail_low_word, ShiftImmWOp.eval]
  rfl

/-- Sail's SRLIW writes the sign-extended logical right shift of the low word of `rs1` by the
immediate amount to `rd`. -/
theorem execute_srliw_run (s : SailState) (rs1 rd : Reg) (shamt : BitVec 5) (a : Word)
    (h1 : rX_bits (.Regidx rs1) s = .ok a s) :
    execute (.SHIFTIWOP (shamt, .Regidx rs1, .Regidx rd, .SRLIW)) s =
      .ok RETIRE_SUCCESS (stateAfterWrite s (.Regidx rd) (ShiftImmWOp.eval .srliw a shamt.toNat)) := by
  simp only [execute, execute_SHIFTIWOP, bind, EStateM.bind, pure, EStateM.pure,
    h1, wX_bits_stateAfterWrite, sail_shr, sail_low_word, ShiftImmWOp.eval]
  rfl

/-- Sail's SRAIW writes the sign-extended arithmetic right shift of the low word of `rs1` by the
immediate amount to `rd`. -/
theorem execute_sraiw_run (s : SailState) (rs1 rd : Reg) (shamt : BitVec 5) (a : Word)
    (h1 : rX_bits (.Regidx rs1) s = .ok a s) :
    execute (.SHIFTIWOP (shamt, .Regidx rs1, .Regidx rd, .SRAIW)) s =
      .ok RETIRE_SUCCESS (stateAfterWrite s (.Regidx rd) (ShiftImmWOp.eval .sraiw a shamt.toNat)) := by
  simp only [execute, execute_SHIFTIWOP, bind, EStateM.bind, pure, EStateM.pure,
    h1, wX_bits_stateAfterWrite, sail_sar, sail_low_word, ShiftImmWOp.eval]
  rfl

/-- Sail's SLL writes the left shift of `rs1` by the low six bits of `rs2` to `rd`. -/
theorem execute_sll_run (s : SailState) (rs1 rs2 rd : Reg) (a b : Word)
    (h1 : rX_bits (.Regidx rs1) s = .ok a s)
    (h2 : rX_bits (.Regidx rs2) s = .ok b s) :
    execute (.RTYPE (.Regidx rs2, .Regidx rs1, .Regidx rd, .SLL)) s =
      .ok RETIRE_SUCCESS (stateAfterWrite s (.Regidx rd) (RegOp.eval .sll a b)) := by
  simp only [execute, execute_RTYPE, bind, EStateM.bind, pure, EStateM.pure,
    h1, h2, wX_bits_stateAfterWrite, sail_shl, sail_extract_toNat, log2_xlen_hi, low6, RegOp.eval]

/-- Sail's SRL writes the logical right shift of `rs1` by the low six bits of `rs2` to `rd`. -/
theorem execute_srl_run (s : SailState) (rs1 rs2 rd : Reg) (a b : Word)
    (h1 : rX_bits (.Regidx rs1) s = .ok a s)
    (h2 : rX_bits (.Regidx rs2) s = .ok b s) :
    execute (.RTYPE (.Regidx rs2, .Regidx rs1, .Regidx rd, .SRL)) s =
      .ok RETIRE_SUCCESS (stateAfterWrite s (.Regidx rd) (RegOp.eval .srl a b)) := by
  simp only [execute, execute_RTYPE, bind, EStateM.bind, pure, EStateM.pure,
    h1, h2, wX_bits_stateAfterWrite, sail_shr, sail_extract_toNat, log2_xlen_hi, low6, RegOp.eval]

/-- Sail's SRA writes the arithmetic right shift of `rs1` by the low six bits of `rs2` to `rd`. -/
theorem execute_sra_run (s : SailState) (rs1 rs2 rd : Reg) (a b : Word)
    (h1 : rX_bits (.Regidx rs1) s = .ok a s)
    (h2 : rX_bits (.Regidx rs2) s = .ok b s) :
    execute (.RTYPE (.Regidx rs2, .Regidx rs1, .Regidx rd, .SRA)) s =
      .ok RETIRE_SUCCESS (stateAfterWrite s (.Regidx rd) (RegOp.eval .sra a b)) := by
  simp only [execute, execute_RTYPE, bind, EStateM.bind, pure, EStateM.pure,
    h1, h2, wX_bits_stateAfterWrite, sail_sar, sail_extract_toNat, log2_xlen_hi, low6, RegOp.eval]

/-- Sail's SLLW writes the sign-extended left shift of the low word of `rs1` by the low five
bits of `rs2` to `rd`. -/
theorem execute_sllw_run (s : SailState) (rs1 rs2 rd : Reg) (a b : Word)
    (h1 : rX_bits (.Regidx rs1) s = .ok a s)
    (h2 : rX_bits (.Regidx rs2) s = .ok b s) :
    execute (.RTYPEW (.Regidx rs2, .Regidx rs1, .Regidx rd, .SLLW)) s =
      .ok RETIRE_SUCCESS (stateAfterWrite s (.Regidx rd) (RegWOp.eval .sllw a b)) := by
  simp only [execute, execute_RTYPEW, bind, EStateM.bind, pure, EStateM.pure,
    h1, h2, wX_bits_stateAfterWrite, sail_shl, sail_extract_toNat, sail_low_word, low5, RegWOp.eval]
  rfl

/-- Sail's SRLW writes the sign-extended logical right shift of the low word of `rs1` by the low five
bits of `rs2` to `rd`. -/
theorem execute_srlw_run (s : SailState) (rs1 rs2 rd : Reg) (a b : Word)
    (h1 : rX_bits (.Regidx rs1) s = .ok a s)
    (h2 : rX_bits (.Regidx rs2) s = .ok b s) :
    execute (.RTYPEW (.Regidx rs2, .Regidx rs1, .Regidx rd, .SRLW)) s =
      .ok RETIRE_SUCCESS (stateAfterWrite s (.Regidx rd) (RegWOp.eval .srlw a b)) := by
  simp only [execute, execute_RTYPEW, bind, EStateM.bind, pure, EStateM.pure,
    h1, h2, wX_bits_stateAfterWrite, sail_shr, sail_extract_toNat, sail_low_word, low5, RegWOp.eval]
  rfl

/-- Sail's SRAW writes the sign-extended arithmetic right shift of the low word of `rs1` by the low five
bits of `rs2` to `rd`. -/
theorem execute_sraw_run (s : SailState) (rs1 rs2 rd : Reg) (a b : Word)
    (h1 : rX_bits (.Regidx rs1) s = .ok a s)
    (h2 : rX_bits (.Regidx rs2) s = .ok b s) :
    execute (.RTYPEW (.Regidx rs2, .Regidx rs1, .Regidx rd, .SRAW)) s =
      .ok RETIRE_SUCCESS (stateAfterWrite s (.Regidx rd) (RegWOp.eval .sraw a b)) := by
  simp only [execute, execute_RTYPEW, bind, EStateM.bind, pure, EStateM.pure,
    h1, h2, wX_bits_stateAfterWrite, sail_sar, sail_extract_toNat, sail_low_word, low5, RegWOp.eval]
  rfl

end BinaryJoltQed.Rv64i
