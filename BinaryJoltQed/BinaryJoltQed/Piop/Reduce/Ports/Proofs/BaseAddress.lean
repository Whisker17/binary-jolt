import BinaryJoltQed.Piop.Reduce.Ports.Proofs.DigitReads

/-!
# The aligned address of a decoded record

At each bit, only the digit containing that bit can contribute to the aligned address.
The shift by three and the restriction to 64 bits preserve this decomposition.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Reduce.Ports

open Verifier.Transcript

variable {bits : ℕ}

/-- Shifting an extracted digit back to its starting position recovers the bits in its block. -/
private theorem placed_digit (x j : ℕ) (i : Fin (pointerChunks bits)) :
    ((digitVal x i).val * 2 ^ digitStart bits i).testBit j =
      if digitStart bits i ≤ j ∧ j - digitStart bits i < digitWidth bits i then
        x.testBit j else false := by
  rw [← Nat.shiftLeft_eq, Nat.testBit_shiftLeft]
  simp only [digitVal, Nat.testBit_mod_two_pow, Nat.testBit_div_two_pow]
  by_cases hj : digitStart bits i ≤ j
  · rw [Nat.sub_add_cancel hj]
    by_cases hk : j - digitStart bits i < digitWidth bits i <;> simp [hj, hk]
  · simp [hj]

/-- The placed digits of a bounded index sum to its bit at every position. -/
private theorem digit_bit_sum (x : ℕ) (hx : x < 2 ^ bits) (j : ℕ) :
    (∑ i : Fin (pointerChunks bits),
      bitValue (((digitVal x i).val * 2 ^ digitStart bits i).testBit j)) =
      bitValue (x.testBit j) := by
  simp only [placed_digit]
  by_cases hj : j < bits
  · obtain ⟨⟨i, k⟩, h⟩ := (bitBlocks bits).surjective ⟨j, hj⟩
    have hpos : digitStart bits i + k.val = j := congrArg Fin.val h
    rw [Finset.sum_eq_single i]
    · rw [ite_eq_left (by omega)]
    · intro l _ hne
      have hout : ¬ (digitStart bits l ≤ j ∧ j - digitStart bits l < digitWidth bits l) := by
        intro hin
        let a : Fin (digitWidth bits l) := ⟨j - digitStart bits l, hin.2⟩
        have ha : bitBlocks bits ⟨l, a⟩ = ⟨j, hj⟩ :=
          Fin.ext (Nat.add_sub_of_le hin.1)
        exact hne (congrArg Sigma.fst ((bitBlocks bits).injective (ha.trans h.symm)))
      simp [hout, bitValue]
    · simp
  · have hz := Nat.testBit_lt_two_pow (hx.trans_le (Nat.pow_le_pow_right (by decide) (le_of_not_gt hj)))
    simp [hz, bitValue]

/-- After multiplying by eight, the three low bits vanish in every digit and in the index. -/
private theorem aligned_bit_sum (x : ℕ) (hx : x < 2 ^ bits) (j : ℕ) :
    (∑ i : Fin (pointerChunks bits),
      bitValue ((8 * (digitVal x i).val * 2 ^ digitStart bits i).testBit j)) =
      bitValue ((8 * x).testBit j) := by
  have hshift (n : ℕ) : 8 * n = n <<< 3 := by rw [Nat.shiftLeft_eq]; omega
  simp only [Nat.mul_assoc]
  simp only [hshift, Nat.testBit_shiftLeft]
  by_cases hj : 3 ≤ j
  · simpa only [hj, decide_true, Bool.true_and] using digit_bit_sum x hx (j - 3)
  · simp [hj, bitValue]

/-- Summing the aligned digit lifts gives the aligned word lift, even if high bits are lost. -/
private theorem aligned_lift_sum (x : ℕ) (hx : x < 2 ^ bits) (p : Fin 6 → F128) :
    (∑ i : Fin (pointerChunks bits),
      wordLift p (BitVec.ofNat 64 (8 * (digitVal x i).val * 2 ^ digitStart bits i))) =
      wordLift p (BitVec.ofNat 64 (8 * x)) := by
  unfold wordLift Protocol.lift
  rw [Finset.sum_comm]
  refine Finset.sum_congr rfl fun j _ => ?_
  have hj : j.val < 64 := j.isLt
  simp only [← Finset.mul_sum, BitVec.getLsbD_ofNat, hj, decide_true, Bool.true_and]
  exact congrArg (_ * ·) (aligned_bit_sum x hx j.val)

/-- The aligned base read restores the byte address from the encoded word index. -/
theorem base_lift {g : PortGeometry} {f : StraddleFamily} (r : PointerReads g f)
    (x : ℕ) (hx : x < 2 ^ g.logRamWords) (p : Fin 6 → F128) :
    (r.baseRead p).apply (encodedPointer g.logRamWords x) =
      wordLift p (BitVec.ofNat 64 (8 * x)) := by
  simp only [PointerReads.baseRead, AffineRead.apply, zero_add, Finset.sum_mul]
  rw [Finset.sum_comm, ← aligned_lift_sum x hx p]
  refine Finset.sum_congr rfl fun i _ => ?_
  have h := digit_eval i (fun d => wordLift p (BitVec.ofNat 64
    (8 * d * 2 ^ digitStart g.logRamWords i))) x
  have hz : wordLift p (BitVec.ofNat 64 0) = 0 := by simp [wordLift, Protocol.lift]
  rw [AffineRead.apply, show (digitRead i (fun d => wordLift p (BitVec.ofNat 64
    (8 * d * 2 ^ digitStart g.logRamWords i)))).constant = 0 by
      simp only [digitRead, Nat.mul_zero, Nat.zero_mul, hz], zero_add] at h
  exact h

end BinaryJoltQed.Piop.Reduce.Ports
