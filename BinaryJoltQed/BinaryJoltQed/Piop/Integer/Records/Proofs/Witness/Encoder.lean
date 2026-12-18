import BinaryJoltQed.Piop.Integer.Records.Proofs.Records
import Mathlib.Data.Nat.Size

/-! # Correctness of the configured integer encoder

The width-local equations characterize the result but allow redundant witnesses.
Here we check the specific flags, positions and advice words written by the encoder.
-/

namespace BinaryJoltQed.Piop.Integer.Records

open private checks_iff width_bounds eval_eq truncate_extension word_value from
  BinaryJoltQed.Piop.Integer.Records.Proofs.Records

namespace Arithmetic

open private order_at_bit fits magnitude_bound restore_mod sign_iff product_iff from
  BinaryJoltQed.Piop.Integer.Records.Proofs.RecordArithmetic

variable {w : ℕ}

/-- The high bit of the XOR witnesses the comparison, with position zero for equal keys. -/
private theorem encoded_key {l r : ℕ} (hl : l < 2 ^ 64) (hr : r < 2 ^ 64)
    (target : Bool) (correct : target = true ↔ l < r) :
    KeyCheck l r (Fin.ofNat 64 (l ^^^ r).log2) (l != r) target := by
  by_cases heq : l = r
  · subst l
    simp at correct
    simp [KeyCheck, correct]
  have nonzero : l ^^^ r ≠ 0 := mt xor_eq_zero_iff.mp heq
  have bound := (Nat.log2_lt nonzero).mpr (Nat.xor_lt_two_pow hl hr)
  have top : (l ^^^ r) / 2 ^ (l ^^^ r).log2 = 1 := by
    apply Nat.div_eq_of_lt_le
    · simpa using Nat.log2_self_le nonzero
    · simpa [pow_succ, Nat.mul_comm] using Nat.lt_log2_self (n := l ^^^ r)
  have pos : (Fin.ofNat 64 (l ^^^ r).log2).val = (l ^^^ r).log2 := Nat.mod_eq_of_lt bound
  rw [KeyCheck, ite_eq_left (by simp [heq]), pos, order_at_bit top]
  exact ⟨top, Bool.eq_iff_iff.mpr (by simpa using correct.symm)⟩

/-- The unsigned division and remainder encodings use the same comparison and quotient. -/
private theorem unsigned_fields (hle : w ≤ 64) (x y : BitVec w) :
    Unsigned x y (result .divu x y) (x % y)
      (Fin.ofNat 64 ((x % y).toNat ^^^ y.toNat).log2)
      (y.toNat == 0) ((x % y).toNat != y.toNat) := by
  have zero : y.toNat = 0 ↔ y = 0 := by rw [← BitVec.toNat_inj]; rfl
  refine ⟨?_, ?_, encoded_key (fits hle _) (fits hle _) _ ?_⟩
  · by_cases hy : y = 0
    · simp [hy]
    · rw [result, ite_eq_right hy, BitVec.toNat_umod, BitVec.toNat_udiv]
      exact Nat.mod_add_div _ _
  · intro h
    exact ite_eq_left (zero.mp (beq_iff_eq.mp h))
  · rw [BitVec.toNat_umod]
    by_cases h : y.toNat = 0
    · simp [h]
    · simp [h, Nat.mod_lt _ (Nat.pos_of_ne_zero h)]

/-- Reading the sign bit of the truncated operand gives the two's-complement sign. -/
private theorem sign_nat (x : BitVec w) : signOf w x.toNat = x.msb := by
  rw [BitVec.msb_eq_getLsbD_last]
  rfl

/-- The conditional subtraction in the encoder computes the signed magnitude. -/
private theorem magnitude_nat (x : BitVec w) : magnitudeOf w x.toNat = x.toInt.natAbs := by
  rw [magnitudeOf, sign_nat, BitVec.toInt_eq_msb_cond]
  have := x.isLt
  split <;> omega

/-- The overflow bit is set exactly when the wrapped quotient needs a correction. -/
private theorem encoded_overflow (hw : 0 < w) (x y : BitVec w) :
    let overflow := x.toNat == 2 ^ (w - 1) && y.toNat == 2 ^ w - 1
    (overflow = true → y.toInt = -1) ∧
    y.toInt * (x.sdiv y).toInt =
      y.toInt * (x.toInt.tdiv y.toInt) + (if overflow then 2 ^ w else 0) := by
  have minVal : (BitVec.intMin w).toNat = 2 ^ (w - 1) := by
    have eq := BitVec.toInt_intMin_of_pos hw
    rw [BitVec.toInt_eq_msb_cond,
      ← show ((2 ^ (w - 1) : ℕ) : ℤ) = 2 ^ (w - 1) by simp] at eq
    have pow : 2 ^ w = 2 ^ (w - 1) * 2 := by rw [← pow_succ, Nat.sub_add_cancel hw]
    have := Nat.two_pow_pos (w - 1)
    split at eq <;> omega
  have flag : (x.toNat == 2 ^ (w - 1) && y.toNat == 2 ^ w - 1) = true ↔
      x = BitVec.intMin w ∧ y = -1#w := by
    simp only [Bool.and_eq_true, beq_iff_eq, BitVec.neg_one_eq_allOnes,
      ← BitVec.toNat_inj, minVal, BitVec.toNat_allOnes]
  dsimp only
  simp only [flag]
  by_cases h : x = BitVec.intMin w ∧ y = -1#w
  · rw [ite_eq_left h]
    obtain ⟨rfl, rfl⟩ := h
    constructor
    · simp [BitVec.neg_one_eq_allOnes, hw]
    rw [BitVec.intMin_sdiv_neg_one, BitVec.toInt_intMin_of_pos hw,
      BitVec.neg_one_eq_allOnes, BitVec.toInt_allOnes, ite_eq_left hw]
    have pow : (2 : ℤ) ^ w = 2 ^ (w - 1) * 2 := by rw [← pow_succ, Nat.sub_add_cancel hw]
    simp [Int.tdiv_neg, pow]
    ring
  · exact ⟨fun impossible => (h impossible).elim, by
      rw [ite_eq_right h, BitVec.toInt_sdiv_of_ne_or_ne x y (by tauto), add_zero]⟩

/-- The complemented key subtracts one from a negative divisor's magnitude. -/
private theorem signed_fields (hw : 0 < w) (hle : w ≤ 64) (x y : BitVec w) :
    let m := x.toInt.natAbs % y.toInt.natAbs
    Signed x y (result .div x y) (BitVec.ofNat w m)
      (Fin.ofNat 64 (m ^^^ divisorKey y).log2) (y.toNat == 0)
      (x.toNat == 2 ^ (w - 1) && y.toNat == 2 ^ w - 1) (m != divisorKey y) := by
  intro m
  have zero : (y.toNat == 0) = true ↔ y = 0 := by rw [beq_iff_eq, ← BitVec.toNat_inj]; rfl
  have hm : m < 2 ^ w := lt_of_le_of_lt
    ((Nat.mod_le _ _).trans (magnitude_bound x)) (Nat.pow_lt_pow_right (by decide) (by omega))
  have keyBound : divisorKey y < 2 ^ w := by
    have := y.isLt
    unfold divisorKey
    split <;> omega
  have modulus := Nat.pow_le_pow_right (n := 2) (by decide) hle
  obtain ⟨overflow, prod⟩ := encoded_overflow hw x y
  simp only [Signed, BitVec.toNat_ofNat, Nat.mod_eq_of_lt hm, result]
  refine ⟨?_, zero.mp, fun h => ite_eq_left (zero.mp h), overflow,
    encoded_key (hm.trans_le modulus) (keyBound.trans_le modulus) _ ?_⟩
  · unfold m
    rw [restore_mod]
    have balance := Int.tmod_add_mul_tdiv x.toInt y.toInt
    split
    · rename_i hy
      rw [hy] at prod ⊢
      simp at prod ⊢
      exact prod
    · omega
  · by_cases hy : y = 0
    · simp [hy, divisorKey]
    have bound : m < y.toInt.natAbs := Nat.mod_lt _ (Int.natAbs_pos.mpr
      (fun h => hy (BitVec.eq_of_toInt_eq (by simpa using h))))
    rw [BitVec.toInt_eq_msb_cond] at bound
    have hn : y.toNat ≠ 0 := fun h => hy (BitVec.eq_of_toNat_eq h)
    have := y.isLt
    cases hs : y.msb <;> simp only [hs, Bool.false_eq_true, ↓reduceIte] at bound <;>
      simp [hs, hn, divisorKey] <;> omega

/-- If the gap is below the divisor, its bit length leaves room for the quotient. -/
private theorem packed_bound (hw : 0 < w) {u v g : ℕ} (hu : u ≤ 2 ^ (w - 1))
    (hv : v ≤ 2 ^ (w - 1)) (hg : g < v) :
    g.size < w ∧ g + u / v * 2 ^ g.size < 2 ^ w := by
  have small : g.size ≤ w - 1 := Nat.size_le.mpr (hg.trans_le hv)
  have gap := Nat.lt_size_self g
  have top : 2 ^ g.size < v * 2 := by
    by_cases zero : g.size = 0
    · rw [zero, pow_zero]; omega
    have := Nat.lt_size.mp (show g.size - 1 < g.size by omega)
    rw [show 2 ^ g.size = 2 ^ (g.size - 1) * 2 by rw [← pow_succ, Nat.sub_add_cancel (by omega)]]
    omega
  have bound : u / v * 2 ^ g.size < 2 ^ w := by
    by_cases zero : u / v = 0
    · rw [zero, zero_mul]
      exact Nat.two_pow_pos _
    calc
      _ < u / v * (v * 2) := Nat.mul_lt_mul_of_pos_left top (Nat.pos_of_ne_zero zero)
      _ = v * (u / v) * 2 := by ring
      _ ≤ u * 2 := Nat.mul_le_mul_right _ (Nat.mul_div_le _ _)
      _ ≤ 2 ^ (w - 1) * 2 := Nat.mul_le_mul_right _ hu
      _ = 2 ^ w := by rw [← pow_succ, Nat.sub_add_cancel hw]
  have pow : 2 ^ w = 2 ^ (w - g.size) * 2 ^ g.size := by
    rw [← pow_add, Nat.sub_add_cancel (by omega)]
  rw [pow] at bound
  have quotient := Nat.lt_of_mul_lt_mul_right bound
  have next := Nat.mul_le_mul_right (2 ^ g.size) (Nat.succ_le_of_lt quotient)
  rw [Nat.succ_mul] at next
  omega

/-- The writer's advice is bounded, and its width-local fields satisfy the eight equations. -/
private def Checked (shape : Shape) (x y : BitVec w) (fields : Constraints.Run.IntegerFields) : Prop :=
  fields.advice.toNat < 2 ^ w ∧ Equations shape x y (result shape x y)
    (fields.advice.setWidth w) fields.position fields.zeroDivisor fields.overflow fields.keysDiffer

/-- A bounded natural number passes through the 64-bit advice field unchanged. -/
private theorem checked_of_nat {shape : Shape} {x y : BitVec w} {a p : ℕ} {z v k : Bool}
    (hle : w ≤ 64) (ha : a < 2 ^ w)
    (eqs : Equations shape x y (result shape x y) (BitVec.ofNat w a) (Fin.ofNat 64 p) z v k) :
    Checked shape x y ⟨BitVec.ofNat 64 a, Fin.ofNat 64 p, z, v, k⟩ := by
  have full := lt_of_lt_of_le ha (Nat.pow_le_pow_right (by decide) hle)
  have advice : (BitVec.ofNat 64 a).setWidth w = BitVec.ofNat w a := by
    rw [← BitVec.toNat_inj, BitVec.toNat_setWidth, BitVec.toNat_ofNat, Nat.mod_eq_of_lt full]
    rfl
  simp only [Checked, BitVec.toNat_ofNat, Nat.mod_eq_of_lt full, advice, ha, eqs, and_self]

/-- Splitting the packed word recovers precisely the unsigned quotient and gap. -/
private theorem remainder_fields (hw : 0 < w) (hle : w ≤ 64) (x y : BitVec w) :
    let u := x.toInt.natAbs
    let v := y.toInt.natAbs
    let g := v - u % v - 1
    Checked .rem x y (if y.toNat = 0 then ⟨0, 0, true, false, false⟩ else
      ⟨BitVec.ofNat 64 (g + u / v * 2 ^ g.size), Fin.ofNat 64 g.size, false, false, false⟩) := by
  intro u v g
  have signed := (sign_iff x (x.srem y) (u % v)).mp (by rw [BitVec.toInt_srem, restore_mod])
  split
  · rename_i hy
    have zero : v = 0 := by
      have eq : y = 0 := BitVec.eq_of_toNat_eq hy
      simp [v, eq]
    refine ⟨Nat.two_pow_pos _, ?_⟩
    simp only [Equations, result, Remainder]
    refine ⟨?_, ?_, fun _ => zero, signed.2⟩
    · rw [signed.1, show y.toInt.natAbs = 0 from zero, zero]
      simp [u]
    · simp [parts]
  · rename_i hy
    have nonzero : y ≠ 0 := fun h => hy (congrArg BitVec.toNat h)
    have pos : 0 < v := Int.natAbs_pos.mpr (fun h => nonzero
      (BitVec.eq_of_toInt_eq (by simpa using h)))
    obtain ⟨size, bound⟩ := packed_bound hw (magnitude_bound x) (magnitude_bound y)
      (show g < v by unfold g; omega)
    apply checked_of_nat hle bound
    have splitEq : parts (BitVec.ofNat w (g + u / v * 2 ^ g.size)) (Fin.ofNat 64 g.size) =
        (u / v, g) := by
      have position : (Fin.ofNat 64 g.size).val = g.size := Nat.mod_eq_of_lt (by omega)
      rw [parts, position, ite_eq_right (by omega), BitVec.toNat_ofNat, Nat.mod_eq_of_lt bound]
      rw [Prod.mk.injEq, Nat.div_mod_unique (Nat.two_pow_pos _)]
      exact ⟨by rw [Nat.mul_comm (2 ^ g.size)], Nat.lt_size_self g⟩
    simp only [Equations, result, Remainder]
    refine ⟨?_, ?_, by simp, signed.2⟩
    · rw [splitEq, signed.1]
      exact Nat.mod_add_div _ _
    · rw [splitEq, signed.1]
      have := Nat.mod_lt u pos
      change g + u % v + 1 = v
      unfold g
      omega

/-- Signed multiplication has the same low half as multiplication of the unsigned words. -/
private theorem low_half (x y t : BitVec w) (b high : ℤ) (hy : BitVec.ofInt w b = y)
    (eq : x.toInt * b = t.toNat + (2 : ℤ) ^ w * high) :
    t = BitVec.ofNat w (truncate w (x.toNat * y.toNat)) := by
  have low := congrArg (BitVec.ofInt w) eq
  have zero : BitVec.ofInt w ((2 : ℤ) ^ w) = 0 := by
    rw [← show ((2 ^ w : ℕ) : ℤ) = 2 ^ w by simp, BitVec.ofInt_natCast]
    simp [← BitVec.toNat_inj]
  rw [BitVec.ofInt_mul, BitVec.ofInt_toInt, hy, BitVec.ofInt_add, BitVec.ofInt_mul,
    zero, zero_mul, add_zero, BitVec.ofInt_natCast, BitVec.ofNat_toNat, BitVec.setWidth_eq] at low
  rw [← low, ← BitVec.toNat_inj, BitVec.toNat_ofNat, truncate, Nat.mod_mod, BitVec.toNat_mul]

/-- The eight encoder branches produce width-local witnesses for the ISA result. -/
private theorem encoded_checked (op : MOpcode) (a b : Rv64i.Word) :
    Checked op.shape (a.setWidth op.width) (b.setWidth op.width) (encodeFields op a b) := by
  obtain ⟨hw, hle⟩ := width_bounds op
  unfold encodeFields
  dsimp only
  rw [word_value, word_value]
  generalize op.width = w at hw hle ⊢
  generalize a.setWidth w = x
  generalize b.setWidth w = y
  have pos : 0 < w := by omega
  have low : truncate w (x.toNat * y.toNat) < 2 ^ w := Nat.mod_lt _ (Nat.two_pow_pos _)
  cases op.shape with
  | mul =>
    apply checked_of_nat hle
    · rw [Nat.div_lt_iff_lt_mul (Nat.two_pow_pos _)]
      exact Nat.mul_lt_mul_of_lt_of_lt x.isLt y.isLt
    · exact (product_iff _ _ _ _).mpr ⟨rfl, rfl⟩
  | mulhu =>
    apply checked_of_nat hle low
    exact (product_iff _ _ _ _).mpr ⟨rfl, by rw [← BitVec.toNat_inj, BitVec.toNat_mul,
      BitVec.toNat_ofNat, truncate, Nat.mod_mod]⟩
  | mulh =>
    apply checked_of_nat hle low
    obtain ⟨t, p, z, v, k, eqs⟩ := (equations_iff pos hle .mulh x y _).mpr rfl
    rw [← low_half x y t y.toInt (result .mulh x y).toInt BitVec.ofInt_toInt eqs]
    exact eqs
  | mulhsu =>
    apply checked_of_nat hle low
    obtain ⟨t, p, z, v, k, eqs⟩ := (equations_iff pos hle .mulhsu x y _).mpr rfl
    rw [← low_half x y t y.toNat (result .mulhsu x y).toInt
      (by rw [BitVec.ofInt_natCast, BitVec.ofNat_toNat, BitVec.setWidth_eq]) eqs]
    exact eqs
  | divu =>
    apply checked_of_nat hle (lt_of_le_of_lt (Nat.mod_le _ _) x.isLt)
    rw [← BitVec.toNat_umod, BitVec.ofNat_toNat, BitVec.setWidth_eq]
    exact unsigned_fields hle x y
  | remu =>
    apply checked_of_nat hle
    · split
      · have := Nat.two_pow_pos w
        omega
      · exact lt_of_le_of_lt (Nat.div_le_self _ _) x.isLt
    · have quotient : BitVec.ofNat w (if y.toNat = 0 then 2 ^ w - 1 else x.toNat / y.toNat) =
          result .divu x y := by
        have zero : y.toNat = 0 ↔ y = 0 := by rw [← BitVec.toNat_inj]; rfl
        simp only [result, zero]
        split
        · rw [← BitVec.toNat_allOnes, BitVec.ofNat_toNat, BitVec.setWidth_eq]
        · rw [← BitVec.toNat_udiv, BitVec.ofNat_toNat, BitVec.setWidth_eq]
      rw [quotient, ← BitVec.toNat_umod]
      exact unsigned_fields hle x y
  | div =>
    rw [magnitude_nat, magnitude_nat, sign_nat]
    apply checked_of_nat hle
    · exact lt_of_le_of_lt ((Nat.mod_le _ _).trans (magnitude_bound x))
        (Nat.pow_lt_pow_right (by decide) (by omega))
    · exact signed_fields pos hle x y
  | rem =>
    rw [magnitude_nat, magnitude_nat]
    exact remainder_fields pos hle x y

end Arithmetic

/-- Honest advice has no nonzero bits above the committed operand width. -/
theorem encoded_advice_lt (op : MOpcode) (a b : Rv64i.Word) :
    (encodeFields op a b).advice.toNat < 2 ^ op.width :=
  (Arithmetic.encoded_checked op a b).1

/-- Discarding the uncommitted bits does not affect the width-local advice. -/
private theorem committed_advice (op : MOpcode) (advice : Rv64i.Word) :
    ((advice.setWidth (Constraints.Run.MOp.width op)).setWidth 64).setWidth op.width =
      advice.setWidth op.width := by
  have width : Constraints.Run.MOp.width op = op.width := by cases op <;> rfl
  apply BitVec.eq_of_getLsbD_eq
  intro i hi
  have bound := hi.trans_le (width_bounds op).2
  simp [hi, bound, width]

/-- The class checks hold on the encoded fields and depend only on their committed bits. -/
theorem encoder_argument : ConfiguredEncoder := by
  refine ⟨⟨encodeFields, runRecordChecks, ?_, ?_, ?_⟩, rfl, rfl⟩
  · intro cycle op a b
    have result : Constraints.Run.MOp.eval op a b = MOpcode.eval op a b := by cases op <;> rfl
    rw [result, runRecordChecks, checks_iff]
    dsimp only
    rw [eval_eq, truncate_extension (width_bounds op).2]
    exact ⟨(Arithmetic.encoded_checked op a b).2, rfl⟩
  · intro record checks
    unfold runRecordChecks at checks
    have result := mRecordChecks_sound _ _ checks
    change record.rd = MOpcode.eval record.op record.rs1 record.rs2 at result
    cases h : record.op <;> rw [h] at result <;> exact result
  · intro record
    rw [runRecordChecks, runRecordChecks, checks_iff, checks_iff]
    dsimp only [Constraints.Run.MRecord.withCommittedAdvice, Constraints.Run.MRecord.committed]
    rw [committed_advice]

end BinaryJoltQed.Piop.Integer.Records
