import BinaryJoltQed.Ext.Gf128.Defs

/-!
# CompPoly's product is the shift-and-reduce product

`toBitVec_mul_eq_shiftReduce` proves that CompPoly's multiplication on `F_{2^128}` agrees with the
loop of `crates/binary-jolt-isa/src/binary_multiply.rs::gf128_product` on all inputs. Each round
preserves `product + left * right` in the field, and `right` is zero after 128 rounds.
-/

namespace BinaryJoltQed.Ext.Gf128

open BF128Ghash Polynomial

/-- CompPoly's map from bits to the field turns XOR into addition. -/
theorem ofBitVec_xor (a b : BitVec 128) : ofBitVec (a ^^^ b) = ofBitVec a + ofBitVec b := by
  apply ConcreteBF128Ghash.ext
  simp

/-- A left shift that drops no bit multiplies the polynomial by `X`. -/
theorem toPoly_shiftLeft_one (v : BitVec 128) (h : v.msb = false) :
    toPoly (v <<< 1) = toPoly v * X := by
  have hv : v.toNat < 2 ^ 127 := by
    rw [BitVec.msb_eq_decide] at h
    simpa using h
  rw [toPoly_shiftLeft_no_overflow v hv (by omega), pow_one]

/-- `X^128` and the reduction constant `0x87` are the same element of the quotient ring. -/
theorem mk_X_pow_128 :
    AdjoinRoot.mk ghashPoly (X ^ 128) = AdjoinRoot.mk ghashPoly (toPoly 0x87#128) := by
  have h : toPoly 0x87#128 = ghashTail := R_val_eq_ghashTail
  rw [h, AdjoinRoot.mk_eq_mk, ghashPoly_eq_X_pow_add_tail]
  exact ⟨1, by rw [CharTwo.sub_eq_add]; ring⟩

/-- `timesX` multiplies by the field element `X`, whose bits are `2`. -/
theorem ofBitVec_timesX (v : BitVec 128) : ofBitVec (timesX v) = ofBitVec v * ofBitVec 2#128 := by
  apply eq_of_toQuot_eq
  have hX : toPoly 2#128 = X := by
    have := toPoly_one_shiftLeft (w := 128) 1 (by omega)
    simpa using this
  rw [toQuot_mul]
  simp only [toQuot, toBitVec_ofBitVec, hX, ← map_mul]
  cases hm : v.msb with
  | false => simp [timesX, hm, toPoly_shiftLeft_one v hm]
  | true =>
    -- Separate the top bit, which the shift drops.
    obtain ⟨low, rfl, hl⟩ : ∃ low : BitVec 128, v = low ^^^ (1#128 <<< 127) ∧ low.msb = false :=
      ⟨v ^^^ (1#128 <<< 127), by simp [BitVec.xor_assoc], by rw [BitVec.msb_xor, hm]; rfl⟩
    have hs : (low ^^^ (1#128 <<< 127)) <<< 1 = low <<< 1 := by
      rw [BitVec.shiftLeft_xor_distrib]
      simp
    simp only [timesX, hm, ite_true, hs, toPoly_xor, map_add, toPoly_shiftLeft_one low hl]
    have htop : toPoly (1#128 <<< 127) = X ^ 127 := by
      rw [← toPoly_one_shiftLeft (w := 128) 127 (by omega)]
      rfl
    rw [← mk_X_pow_128, ← map_add, htop]
    exact congrArg (AdjoinRoot.mk ghashPoly) (by ring)

/-- A 128-bit value is its lowest bit plus `X` times the remaining bits. -/
theorem ofBitVec_eq_bit_add (v : BitVec 128) :
    ofBitVec v =
      (if v.getLsbD 0 then 1 else 0) + ofBitVec (v >>> 1) * ofBitVec 2#128 := by
  have hm : (v >>> 1).msb = false := by
    rw [BitVec.msb_eq_getLsbD_last, BitVec.getLsbD_ushiftRight]
    simp
  rw [← ofBitVec_timesX, timesX, hm]
  have h : v = (if v.getLsbD 0 then 1#128 else 0#128) ^^^ ((v >>> 1) <<< 1) := by
    ext i hi
    split <;> cases i <;> simp_all [← BitVec.getLsbD_eq_getElem, Nat.add_comm]
  conv_lhs => rw [h, ofBitVec_xor]
  congr 1
  split <;> rfl

/-- The field value that every round preserves. -/
def LoopState.value (s : LoopState) : ConcreteBF128Ghash :=
  ofBitVec s.product + ofBitVec s.left * ofBitVec s.right

/-- One round preserves `product + left * right`. -/
theorem LoopState.value_next (s : LoopState) : s.next.value = s.value := by
  simp only [value, next, ofBitVec_timesX]
  conv_rhs => rw [ofBitVec_eq_bit_add s.right]
  split
  · rw [ofBitVec_xor]
    ring
  · ring

/-- After `n` rounds the right operand has lost its lowest `n` bits. -/
theorem LoopState.right_iterate (s : LoopState) (n : ℕ) :
    (LoopState.next^[n] s).right = s.right >>> n := by
  induction n with
  | zero => simp
  | succ n ih => rw [Function.iterate_succ_apply', next, ih, BitVec.shiftRight_add]

/-- Any number of rounds preserves `product + left * right`. -/
theorem LoopState.value_iterate (s : LoopState) (n : ℕ) :
    (LoopState.next^[n] s).value = s.value := by
  induction n with
  | zero => rfl
  | succ n ih => rw [Function.iterate_succ_apply', value_next, ih]

/-- The loop computes CompPoly's product. -/
theorem shiftReduce_eq_mul (a b : BitVec 128) :
    ofBitVec (shiftReduce a b) = ofBitVec a * ofBitVec b := by
  have h := LoopState.value_iterate { product := 0, left := a, right := b } 128
  have hr : (LoopState.next^[128] { product := 0, left := a, right := b }).right = 0#128 := by
    rw [LoopState.right_iterate, BitVec.ushiftRight_eq_zero (Nat.le_refl 128)]
  have h0 : ofBitVec 0#128 = 0 := rfl
  rw [LoopState.value, LoopState.value, hr, h0, mul_zero, add_zero] at h
  rw [shiftReduce, h]
  exact (congrArg (· + _) h0).trans (_root_.zero_add _)

/-- CompPoly's multiplication agrees bit for bit with
`crates/binary-jolt-isa/src/binary_multiply.rs::gf128_product`. -/
theorem toBitVec_mul_eq_shiftReduce (a b : ConcreteBF128Ghash) :
    (a * b).toBitVec = shiftReduce a.toBitVec b.toBitVec := by
  rw [← toBitVec_ofBitVec (shiftReduce _ _), shiftReduce_eq_mul, ofBitVec_toBitVec,
    ofBitVec_toBitVec]

end BinaryJoltQed.Ext.Gf128
