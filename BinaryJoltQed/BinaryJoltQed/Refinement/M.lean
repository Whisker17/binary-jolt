/-
Adapted from LayerZero-Labs/jolt-qed, JoltBytecode/InstructionEquivalence/
  ProofSupport/ValueLemmas.lean
  Instructions/ALUAdviceFamily/Div_math.lean
Licensed under the Apache License, Version 2.0 (LICENSE-APACHE at the repository root).
The low-product, quotient and remainder proofs share the same bit-vector lemmas at both widths.
-/
import BinaryJoltQed.Refinement.Simulation
import BinaryJoltQed.Refinement.Statements.M

/-!
# Sail refinement for the M extension

`step_refines_m` and `step_of_sail_m` prove result 1 for all thirteen M instructions.
`sail_falls_through_m` gives the successor PC even when the program ends at the current
instruction. The fetch proof in `try_step_simulates_of` uses `SourceDecodes.sail` and the
thirteen M cases of `Decode.joltDecode_agrees` under `Represents.misa`.
-/

open Sail Sail.ConcurrencyInterfaceV1 LeanRV64D LeanRV64D.Functions

noncomputable section

namespace BinaryJoltQed.Rv64i

variable {n : Nat}

private theorem low_ofInt {m : Nat} (h : n ≤ m) (x : Int) :
    (BitVec.ofInt m x).extractLsb' 0 n = BitVec.ofInt n x := by
  rw [← BitVec.setWidth_eq_extractLsb' h, ← BitVec.signExtend_eq_setWidth_of_le _ h]
  apply BitVec.eq_of_toInt_eq
  rw [BitVec.toInt_signExtend_eq_toInt_bmod_of_le _ h, BitVec.toInt_ofInt,
    BitVec.toInt_ofInt, Int.bmod_bmod_of_dvd (Nat.pow_dvd_pow _ h)]

private theorem truncate_eq (x : Int) :
    to_bits_truncate (l := n) x = BitVec.ofInt n x :=
  low_ofInt (m := 0 + n + 1) (by omega) x

private theorem low_product (a b : BitVec n) :
    BitVec.ofInt n (a.toInt * b.toInt) = a * b := by
  rw [BitVec.ofInt_mul, BitVec.ofInt_toInt, BitVec.ofInt_toInt]

private theorem mul_low (a b : Word) :
    mult_to_bits_half .Signed .Signed a b .Low = a * b := by
  change (to_bits_truncate (l := 128) (a.toInt * b.toInt)).extractLsb' 0 64 = _
  rw [truncate_eq, low_ofInt (by decide), low_product]

private theorem mul_high (a b : Word) :
    mult_to_bits_half .Signed .Signed a b .High = high (a.signExtend 128 * b.signExtend 128) := by
  change high (to_bits_truncate (a.toInt * b.toInt)) = _
  rw [truncate_eq, BitVec.ofInt_mul]
  rfl

private theorem mul_high_su (a b : Word) :
    mult_to_bits_half .Signed .Unsigned a b .High = high (a.signExtend 128 * b.setWidth 128) := by
  change high (to_bits_truncate (a.toInt * (b.toNat : Int))) = _
  rw [truncate_eq, BitVec.ofInt_mul, BitVec.ofInt_natCast, BitVec.ofNat_toNat]
  rfl

private theorem mul_high_u (a b : Word) :
    mult_to_bits_half .Unsigned .Unsigned a b .High = high (a.setWidth 128 * b.setWidth 128) := by
  change high (to_bits_truncate ((a.toNat : Int) * (b.toNat : Int))) = _
  rw [truncate_eq, BitVec.ofInt_mul, BitVec.ofInt_natCast, BitVec.ofInt_natCast,
    BitVec.ofNat_toNat, BitVec.ofNat_toNat]

private theorem trunc_neg_one : BitVec.ofInt n (-1) = BitVec.allOnes n := by
  rw [BitVec.ofInt_neg, ← BitVec.neg_one_eq_allOnes]
  exact congrArg Neg.neg (BitVec.ofInt_natCast n 1)

private theorem unsigned_div (a b : BitVec n) :
    to_bits_truncate (if (b.toNat : Int) == 0 then -1 else Int.tdiv a.toNat b.toNat) =
      if b = 0 then BitVec.allOnes n else a.udiv b := by
  rw [truncate_eq]
  by_cases h : b = 0
  · subst b
    simp [trunc_neg_one]
  · have hb : (b.toNat : Int) ≠ 0 := fun h0 => h (BitVec.eq_of_toNat_eq (by simpa using h0))
    simp only [beq_iff_eq]
    rw [ite_eq_right hb, ite_eq_right h, ← Int.ofNat_tdiv, BitVec.ofInt_natCast,
      ← BitVec.toNat_udiv, BitVec.ofNat_toNat, BitVec.setWidth_eq]
    rfl

private theorem unsigned_rem (a b : BitVec n) :
    to_bits_truncate (if (b.toNat : Int) == 0 then (a.toNat : Int) else
      Int.tmod a.toNat b.toNat) = a.umod b := by
  simp only [truncate_eq, beq_iff_eq]
  split
  · rename_i h
    have hb : b = 0#n := BitVec.eq_of_toNat_eq (by simpa using h)
    rw [hb, BitVec.ofInt_natCast, BitVec.ofNat_toNat, BitVec.setWidth_eq]
    exact BitVec.umod_zero.symm
  · rw [← Int.ofNat_tmod, BitVec.ofInt_natCast, ← BitVec.toNat_umod, BitVec.ofNat_toNat,
      BitVec.setWidth_eq]
    rfl

private theorem signed_rem (a b : BitVec n) :
    to_bits_truncate (if b.toInt == 0 then a.toInt else a.toInt.tmod b.toInt) =
      a.srem b := by
  simp only [truncate_eq, beq_iff_eq]
  split
  · rename_i h
    have hb : b = 0#n := BitVec.eq_of_toInt_eq (by simpa using h)
    rw [hb, BitVec.srem_zero, BitVec.ofInt_toInt]
  · rw [← BitVec.toInt_srem, BitVec.ofInt_toInt]

/-- Sail clamps the only positive quotient outside the signed range to the minimum value. -/
private theorem signed_div (hn : 0 < n) (a b : BitVec n) :
    (let q := if b.toInt == 0 then -1 else a.toInt.tdiv b.toInt
     to_bits_truncate (if (q ≥b (2 ^ (n - 1))) then -(2 ^ (n - 1)) else q)) =
      if b = 0 then BitVec.allOnes n else a.sdiv b := by
  simp only [truncate_eq, beq_iff_eq, decide_eq_true_eq]
  by_cases hb : b = 0
  · subst b
    have hpos : (0 : Int) ≤ 2 ^ (n - 1) := Int.pow_nonneg (by decide)
    simp [show ¬(-1 : Int) ≥ 2 ^ (n - 1) by omega, trunc_neg_one]
  have hne : b.toInt ≠ 0 := fun h => hb (BitVec.eq_of_toInt_eq (by simpa using h))
  rw [ite_eq_right hne, ite_eq_right hb]
  by_cases hov : a = BitVec.intMin n ∧ b = -1#n
  · obtain ⟨rfl, rfl⟩ := hov
    rw [BitVec.intMin_sdiv_neg_one, BitVec.toInt_intMin_of_pos hn,
      BitVec.neg_one_eq_allOnes, BitVec.toInt_allOnes, ite_eq_left hn, Int.tdiv_neg,
      Int.tdiv_one, Int.neg_neg, ite_eq_left le_rfl,
      ← BitVec.toInt_intMin_of_pos hn, BitVec.ofInt_toInt]
  · have h := Decidable.not_and_iff_not_or_not.mp hov
    rw [← BitVec.toInt_sdiv_of_ne_or_ne a b h,
      ite_eq_right (not_le.mpr BitVec.toInt_lt), BitVec.ofInt_toInt]

private theorem execute_mulDiv (op : MulDivOp) (rs1 rs2 rd : Reg) (s : SailState)
    (a b : Word) (h1 : rX_bits (.Regidx rs1) s = .ok a s)
    (h2 : rX_bits (.Regidx rs2) s = .ok b s)
    (ast : instruction) (ha : Matches (.mulDiv op rd rs1 rs2) ast) :
    execute ast s = .ok RETIRE_SUCCESS (stateAfterWrite s (.Regidx rd) (op.eval a b)) := by
  cases op <;> simp only [Matches, toRiscv, RiscvInstruction.Matches] at ha <;> subst ast
  all_goals
    simp only [execute, execute_MUL, execute_DIV, execute_REM, bind, EStateM.bind, pure,
      EStateM.pure, h1, h2, wX_bits_stateAfterWrite, MulDivOp.eval, Bool.false_eq_true,
      ↓reduceIte, Functions.not, Bool.not_true, Bool.not_false, Bool.false_and, Bool.true_and,
      Functions.xlen, Natives.sailMulOp, mulhOp, mulhsuOp, Natives.sailMulhuOp, mul_low, mul_high,
      mul_high_su, mul_high_u, signed_rem]
  case div =>
    congr 2
    exact signed_div (by decide) a b
  case divu =>
    congr 2
    exact unsigned_div a b
  case remu =>
    congr 2
    exact unsigned_rem a b

private theorem execute_mulDivW (op : MulDivWOp) (rs1 rs2 rd : Reg) (s : SailState)
    (a b : Word) (h1 : rX_bits (.Regidx rs1) s = .ok a s)
    (h2 : rX_bits (.Regidx rs2) s = .ok b s)
    (ast : instruction) (ha : Matches (.mulDivW op rd rs1 rs2) ast) :
    execute ast s = .ok RETIRE_SUCCESS (stateAfterWrite s (.Regidx rd) (op.eval a b)) := by
  cases op <;> simp only [Matches, toRiscv, RiscvInstruction.Matches] at ha <;> subst ast
  all_goals
    simp only [execute, execute_MULW, execute_DIVW, execute_REMW, bind, EStateM.bind, pure,
      EStateM.pure, h1, h2, wX_bits_stateAfterWrite, MulDivWOp.eval, Bool.false_eq_true,
      ↓reduceIte, Functions.not, Bool.not_true, Bool.not_false, Bool.false_and, Bool.true_and,
      sail_low_word, signed_rem, sign_extend, Sail.BitVec.signExtend]
  case mulw =>
    congr 3
    rw [truncate_eq]
    exact low_product _ _
  case divw =>
    congr 3
    exact signed_div (by decide) (a.setWidth 32) (b.setWidth 32)
  case divuw =>
    congr 3
    exact unsigned_div (a.setWidth 32) (b.setWidth 32)
  case remuw =>
    congr 3
    exact unsigned_rem (a.setWidth 32) (b.setWidth 32)

variable {K : Nat} {prog : Program} {image : Nat → Option (BitVec 8)}
  {w : Window K} {σ τ : State K}

/-- All M operations retire with one register write and preserve the prelude's nextPC. -/
theorem execute_simulates_m (i : Instr) (hi : i.inM = true)
    (he : exec w i σ = some τ) : ExecuteSimulates prog image w σ τ i := by
  intro ast s h ha hn
  cases i with
  | mulDiv op rd rs1 rs2 =>
    simp only [exec, Option.some.injEq] at he
    subst τ
    exact ⟨_, execute_mulDiv op rs1 rs2 rd s _ _ (h.read rs1) (h.read rs2) ast ha,
      writeback_simulates h rd (op.eval (σ.read rs1) (σ.read rs2)) hn⟩
  | mulDivW op rd rs1 rs2 =>
    simp only [exec, Option.some.injEq] at he
    subst τ
    exact ⟨_, execute_mulDivW op rs1 rs2 rd s _ _ (h.read rs1) (h.read rs2) ast ha,
      writeback_simulates h rd (op.eval (σ.read rs1) (σ.read rs2)) hn⟩
  | _ => simp [Instr.inM] at hi

private theorem try_step_m {i : Instr} {s : SailState} (hpc : σ.pc.toNat % 4 = 0)
    (hrep : Represents prog image w σ s) (hf : prog σ.pc = some i) (hi : i.inM = true)
    (he : exec w i σ = some τ) :
    ∃ t, try_step 0 false s = .ok false t ∧ Represents prog image w τ t := by
  have hne : i ≠ .success := by
    rintro rfl
    simp [Instr.inM] at hi
  exact try_step_simulates_of hpc hrep i hf hne (execute_simulates_m i hi he)

theorem step_refines_m : StepRefinesM := by
  intro K prog image w σ σ' s i hrep hf hi hstep
  obtain ⟨hpc, j, hj, he, -, -⟩ := (step_eq_some_iff prog w σ σ').mp hstep
  cases Option.some.inj (hf.symm.trans hj)
  exact try_step_m hpc hrep hf hi he

theorem step_of_sail_m : StepOfSailM := by
  intro K prog image w σ s s' i r hprog hrep hf hi hsail hin
  obtain ⟨τ, he, hsucc⟩ := hin
  obtain ⟨j, hj⟩ := Option.isSome_iff_exists.mp hsucc
  have hpc := (hprog σ.pc i hf).1
  have hstep := (step_eq_some_iff prog w σ τ).mpr
    ⟨hpc, i, hf, he, (hprog τ.pc j hj).1, hsucc⟩
  obtain ⟨t, ht, hrt⟩ := try_step_m hpc hrep hf hi he
  obtain ⟨hr, rfl⟩ := eStateM_deterministic hsail ht
  exact ⟨τ, hstep, hrt, hr⟩

theorem sail_falls_through_m : SailFallsThroughM := by
  intro K prog image w σ s s' i r hprog hrep hf hi hsail
  have hex : ∃ τ, exec w i σ = some τ ∧ τ.pc = σ.pc + 4 := by
    cases i with
    | mulDiv | mulDivW => exact ⟨_, rfl, rfl⟩
    | _ => simp [Instr.inM] at hi
  obtain ⟨τ, he, hnext⟩ := hex
  obtain ⟨t, ht, hrt⟩ := try_step_m (hprog σ.pc i hf).1 hrep hf hi he
  obtain ⟨hr, rfl⟩ := eStateM_deterministic hsail ht
  exact ⟨hr, hrt.pc.trans (congrArg some hnext)⟩

end BinaryJoltQed.Rv64i
