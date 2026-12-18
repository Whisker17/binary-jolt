import BinaryJoltQed.Ext.Gf128.Defs

/-!
# The Xgf128 step

The step writes the result to the two registers of `rd` and changes no other register.
`step_low`, `step_high` and `step_of_ne` give the value of every register after the step.
-/

namespace BinaryJoltQed.Ext.Gf128

open Rv64i (Reg Word)
open BF128Ghash

/-- The low half of a pair is its first argument. -/
@[simp] theorem lowHalf_pair (low high : Word) : lowHalf (pair low high) = low := by
  ext i hi
  simp only [lowHalf, pair, BitVec.getElem_extractLsb', BitVec.getLsbD_append]
  grind

/-- The high half of a pair is its second argument. -/
@[simp] theorem highHalf_pair (low high : Word) : highHalf (pair low high) = high := by
  ext i hi
  simp only [highHalf, pair, BitVec.getElem_extractLsb', BitVec.getLsbD_append]
  grind

/-- The two halves of a 128-bit value form the value again. -/
@[simp] theorem pair_halves (v : BitVec 128) : pair (lowHalf v) (highHalf v) = v := by
  ext i hi
  simp only [lowHalf, highHalf, pair, ← BitVec.getLsbD_eq_getElem, BitVec.getLsbD_append,
    BitVec.getLsbD_extractLsb']
  grind

/-- The high register of a pair is not the low register of any pair. Two pairs are therefore equal
or have no register in common. -/
theorem Pair.high_ne_low (p q : Pair) : p.high ≠ q.low := by
  obtain ⟨r, h⟩ := p
  obtain ⟨s, h'⟩ := q
  revert r s
  decide

/-- `x0` is not the high register of a pair. -/
theorem Pair.high_ne_zero (p : Pair) : p.high ≠ 0 := by
  obtain ⟨r, h⟩ := p
  revert r
  decide

/-- The step writes the low half of the result to the low register of `rd`. -/
theorem step_low (i : Instr) (regs : Reg → Word) :
    step i regs i.rd.low = lowHalf (i.result regs).toBitVec := by
  simp [step, writePair]

/-- The step writes the high half of the result to the high register of `rd`. -/
theorem step_high (i : Instr) (regs : Reg → Word) :
    step i regs i.rd.high = highHalf (i.result regs).toBitVec := by
  simp [step, writePair, i.rd.high_ne_low i.rd]

/-- The step changes no register outside `rd`. -/
theorem step_of_ne (i : Instr) (regs : Reg → Word) {r : Reg} (hl : r ≠ i.rd.low)
    (hh : r ≠ i.rd.high) : step i regs r = regs r := by
  simp [step, writePair, hl, hh]

/-- The step never changes `x0`. -/
theorem step_zero (i : Instr) (regs : Reg → Word) : step i regs 0 = regs 0 :=
  step_of_ne i regs i.rd.valid.1.symm i.rd.high_ne_zero.symm

/-- After the step, the pair `rd` contains the result computed from the old registers. -/
theorem readPair_step (i : Instr) (regs : Reg → Word) :
    readPair (step i regs) i.rd = i.result regs := by
  rw [readPair, step_low, step_high, pair_halves, ofBitVec_toBitVec]

end BinaryJoltQed.Ext.Gf128
