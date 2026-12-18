import BinaryJoltQed.Piop.Reduce.Ports.Proofs.DigitLayout
import BinaryJoltQed.Piop.Reduce.Ports.Proofs.Columns

/-!
# Affine reads of encoded digits

A nonzero digit selects one coefficient. A zero digit leaves just the constant.
The product of the resulting equality weights ranges over every bit exactly once.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Reduce.Ports

open Interactive Verifier.Transcript MvPolynomial

variable {O : OracleBundle} {g : PortGeometry} {f : StraddleFamily} {n : ℕ}

/-- Vanishing of the unique overflow product is the high word's range check. -/
def Overflow : Prop :=
  ∀ (g : PortGeometry) (f : StraddleFamily) (x : ℕ), x < 2^g.logRamWords →
    ((∏ i, ((pointerReads g f).carryFactor 0 i).apply (encodedPointer g.logRamWords x)) = 0 ↔
      x + 1 < 2^g.logRamWords)

variable {bits : ℕ}

/-- A digit indicator evaluates every affine lookup at its encoded value. -/
theorem digit_eval (i : Fin (pointerChunks bits)) (c : ℕ → F128) (x : ℕ) :
    (digitRead i c).apply (encodedPointer bits x) = c (digitVal x i).val := by
  rw [digit_apply]
  simp only [encoded_cell, bitValue, decide_eq_true_eq]
  by_cases hz : (digitVal x i).val = 0
  · simp [hz]
  let j : Fin (2^digitWidth bits i - 1) :=
    ⟨(digitVal x i).val - 1, by have := (digitVal x i).isLt; omega⟩
  have he : j.val + 1 = (digitVal x i).val := by dsimp [j]; omega
  rw [Finset.sum_eq_single j]
  · simp only [he, ↓reduceIte, mul_one]
    rw [add_left_comm, CharTwo.add_self_eq_zero, add_zero]
  · intro k _ hk
    have h : (digitVal x i).val ≠ k.val + 1 := by intro h; exact hk (Fin.ext (by omega))
    simp [h]
  · simp

/-- Index points are unchanged by reducing their index to the low bits. -/
theorem index_bit (x : ℕ) (i : Fin bits) :
    indexPoint bits x i = if x.testBit i.val then 1 else 0 := by
  simp [indexPoint, Protocol.bits, Nat.testBit_mod_two_pow, i.isLt]

/-- A digit reads the corresponding coordinates without padding. -/
theorem digit_at (p : Fin bits → F128) (i : Fin (pointerChunks bits))
    (j : Fin (digitWidth bits i)) : digitPoint p i j = p (bitCell i j) := by
  rw [digitPoint, dite_eq_left (show digitStart bits i + j.val < bits from (bitCell i j).isLt)]
  rfl

/-- Equality factors split along the disjoint digit blocks. -/
theorem factor_digits (p : Fin bits → F128) (x : ℕ) :
    (∏ i : Fin (pointerChunks bits),
      equalityWeight (digitPoint p i) (indexPoint (digitWidth bits i) (digitVal x i))) =
      equalityWeight p (indexPoint bits x) := by
  unfold equalityWeight Protocol.eq
  rw [← Equiv.prod_comp (bitBlocks bits) (fun j => 1 + p j + indexPoint bits x j),
    Fintype.prod_sigma]
  refine Finset.prod_congr rfl fun i _ => Finset.prod_congr rfl fun j _ => ?_
  rw [digit_at, index_bit, digit_bits, index_bit]
  rfl

end BinaryJoltQed.Piop.Reduce.Ports
