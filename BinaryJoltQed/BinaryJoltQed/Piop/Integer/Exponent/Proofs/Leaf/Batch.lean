import BinaryJoltQed.Piop.Integer.Exponent.Proofs.Arithmetic
import ArkLib.Data.Probability.Instances

/-!
# A linear combination of all the bit equations

A uniform linear combination of a nonzero vector of discrepancies vanishes with probability
exactly $2^{-128}$.
-/

namespace BinaryJoltQed.Piop.Integer.ExponentModel
open scoped ENNReal
open BF128Ghash ExponentSchedule OracleComp

local notation "F" => ConcreteBF128Ghash

variable {n : ℕ} (s : ExponentSchedule n)

/-- The coefficient of an equation in the batch, in left, right and parity order. -/
def discrepancyVector (leaf parityError : ℕ → F) (i : Fin s.equationCount) : F :=
  if i.val % 3 = 0 then leaf (2 * (i.val / 3))
  else if i.val % 3 = 1 ∧ i.val / 3 < s.nonterminalCount then leaf (2 * (i.val / 3) + 1)
  else parityError (i.val / 3)

/-- A zero discrepancy vector forces each leaf and each parity equation separately. -/
theorem discrepancyVector_zero (leaf parityError : ℕ → F)
    (hz : discrepancyVector s leaf parityError = 0) :
    (∀ i < s.slotCount, leaf i = 0) ∧ (∀ l ≤ s.nonterminalCount, parityError l = 0) := by
  have h (i : ℕ) (hi : i < 3 * s.nonterminalCount + 2) :=
    congrFun hz (⟨i, hi⟩ : Fin s.equationCount)
  constructor
  · intro i hi
    unfold slotCount at hi
    have he := h (3 * (i / 2) + i % 2) (by omega)
    change discrepancyVector _ _ _ _ = 0 at he
    simp only [discrepancyVector] at he
    split_ifs at he <;> first | omega | (rw [← he]; congr 1; omega)
  · intro l hl
    have he := h (s.parityEquation l) (by unfold parityEquation; split <;> omega)
    change discrepancyVector _ _ _ _ = 0 at he
    simp only [discrepancyVector, parityEquation] at he
    split_ifs at he <;> first | omega | (rw [← he]; congr 1; omega)

/-- Split the coefficient dot product into the three sums used by the protocol. -/
theorem discrepancyVector_dot (leaf parityError : ℕ → F) (c : Fin s.equationCount → F) :
    ∑ i, discrepancyVector s leaf parityError i * c i =
    (∑ l ∈ Finset.range s.levelCount, pointAt c (leftEquation l) * leaf (2 * l)) +
    (∑ l ∈ Finset.range s.nonterminalCount, pointAt c (rightEquation l) * leaf (2 * l + 1)) +
    ∑ l ∈ Finset.range s.levelCount, pointAt c (s.parityEquation l) * parityError l := by
  let f := fun i => pointAt (discrepancyVector s leaf parityError) i * pointAt c i
  have hf : ∑ i, discrepancyVector s leaf parityError i * c i =
      ∑ i ∈ Finset.range (3 * s.nonterminalCount + 2), f i := by
    rw [← Fin.sum_univ_eq_sum_range]
    refine Finset.sum_congr rfl fun i _ => ?_
    simp [f, pointAt, show i.val < s.equationCount from i.isLt]
  have blocks (k : ℕ) : ∑ i ∈ Finset.range (3 * k), f i =
      ∑ l ∈ Finset.range k, (f (3 * l) + f (3 * l + 1) + f (3 * l + 2)) := by
    induction k with
    | zero => simp
    | succ k ih =>
      rw [Nat.mul_succ, Finset.sum_range_succ, Finset.sum_range_succ, Finset.sum_range_succ,
        Finset.sum_range_succ, ih, add_assoc, add_assoc, add_assoc]
  have hblock (l : ℕ) (hl : l < s.nonterminalCount) :
      f (3 * l) + f (3 * l + 1) + f (3 * l + 2) =
        pointAt c (leftEquation l) * leaf (2 * l) +
        pointAt c (rightEquation l) * leaf (2 * l + 1) +
        pointAt c (s.parityEquation l) * parityError l := by
    simp only [f, pointAt, discrepancyVector, leftEquation, rightEquation, parityEquation,
      hl, ↓reduceIte, show 3 * l < s.equationCount by unfold equationCount; omega,
      show 3 * l + 1 < s.equationCount by unfold equationCount; omega,
      show 3 * l + 2 < s.equationCount by unfold equationCount; omega, ↓reduceDIte]
    simp [Nat.mul_add_div (by decide : 0 < 3), hl, mul_comm]
  have hlast : f (3 * s.nonterminalCount) + f (3 * s.nonterminalCount + 1) =
      pointAt c (leftEquation s.nonterminalCount) * leaf (2 * s.nonterminalCount) +
      pointAt c (s.parityEquation s.nonterminalCount) * parityError s.nonterminalCount := by
    simp only [f, pointAt, discrepancyVector, leftEquation, parityEquation, lt_self_iff_false,
      ↓reduceIte, show 3 * s.nonterminalCount < s.equationCount by unfold equationCount; omega,
      show 3 * s.nonterminalCount + 1 < s.equationCount by unfold equationCount; omega, ↓reduceDIte]
    simp [Nat.mul_add_div (by decide : 0 < 3), mul_comm]
  rw [hf, Finset.sum_range_succ, Finset.sum_range_succ, blocks, add_assoc, hlast,
    Finset.sum_congr rfl (fun l hl => hblock l (Finset.mem_range.mp hl)),
    Finset.sum_add_distrib, Finset.sum_add_distrib, levelCount,
    Finset.sum_range_succ (n := s.nonterminalCount) (f := fun l => pointAt c (leftEquation l) *
      leaf (2 * l)), Finset.sum_range_succ (n := s.nonterminalCount) (f := fun l =>
        pointAt c (s.parityEquation l) * parityError l)]
  abel

/-- A false batch collides with probability exactly one field atom. -/
theorem discrepancyVector_collision (d : Fin s.equationCount → F) (hd : d ≠ 0) :
    Pr{let c ← $ᵗ (Fin s.equationCount → F)}[(∑ i, d i * c i) = 0] = fieldAtom := by
  rw [Probability.prob_dotProduct_eq_zero_eq_inv_card d hd,
    show Fintype.card F = 2 ^ 128 from field_card_eq_two_pow_128, Nat.cast_pow, Nat.cast_ofNat]
  rfl

end BinaryJoltQed.Piop.Integer.ExponentModel
