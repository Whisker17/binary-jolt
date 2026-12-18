import BinaryJoltQed.Piop.Integer.Exponent.Proofs.Cube
import BinaryJoltQed.Piop.Integer.Exponent.Proofs.Leaf.Batch
import BinaryJoltQed.Piop.Integer.Exponent.Proofs.Leaf.Splits

/-!
# The discrepancy of the batched leaf check

The difference between the weighted table sum and the claimed value is a linear combination of
the leaf and parity errors.
-/

namespace BinaryJoltQed.Piop.Integer.ExponentModel

open BF128Ghash (ConcreteBF128Ghash)
open ExponentSchedule

local notation "F" => ConcreteBF128Ghash

/-- At each index, add the weight of the leaf equation and the parity equation. -/
private def combinedWeight {r c : ℕ} (rows : Fin r → F) (cols : Fin c → F)
    (base par : ℕ → F) (a b : F) (i : ℕ) : F :=
  cubeWeight cols (i / 2 ^ r) *
    (a * cubeWeight rows (i % 2 ^ r) * (base (i % 2 ^ r) + 1) + b * par (i % 2 ^ r))

/-- The constant term of every leaf functional contributes exactly one. -/
private theorem leaf_constant {r c : ℕ} (rows : Fin r → F) (cols : Fin c → F)
    (base t : ℕ → F) (value : ℕ → ℕ → F)
    (hv : ∀ i < 2 ^ r, ∀ j < 2 ^ c, value i j = 1 + (base i + 1) * t (i + 2 ^ r * j)) :
    (∑ i ∈ Finset.range (2 ^ r), ∑ j ∈ Finset.range (2 ^ c),
        cubeWeight rows i * cubeWeight cols j * value i j) + 1 =
       ∑ j ∈ Finset.range (2 ^ c), ∑ i ∈ Finset.range (2 ^ r),
        cubeWeight rows i * cubeWeight cols j * ((base i + 1) * t (i + 2 ^ r * j)) := by
  rw [Finset.sum_comm]
  have h (j : ℕ) (hj : j ∈ Finset.range (2 ^ c)) :
      ∑ i ∈ Finset.range (2 ^ r), cubeWeight rows i * cubeWeight cols j * value i j =
      cubeWeight cols j + ∑ i ∈ Finset.range (2 ^ r),
        cubeWeight rows i * cubeWeight cols j * ((base i + 1) * t (i + 2 ^ r * j)) := by
    rw [Finset.sum_congr rfl (fun i hi =>
      congrArg (cubeWeight rows i * cubeWeight cols j * ·) (hv i (Finset.mem_range.mp hi)
        j (Finset.mem_range.mp hj)))]
    simp only [mul_add, mul_one, Finset.sum_add_distrib, ← Finset.sum_mul, cubeWeight_sum, one_mul]
  rw [Finset.sum_congr rfl h, Finset.sum_add_distrib, cubeWeight_sum, add_comm 1,
    add_assoc, BF128Ghash.add_self_cancel, add_zero]

/-- The weighted table sum is the combination of a leaf value and a parity value. -/
private theorem combined_sum {r c : ℕ} (rows : Fin r → F) (cols : Fin c → F)
    (base par t : ℕ → F) (a b : F) (value : ℕ → ℕ → F)
    (hv : ∀ i < 2 ^ r, ∀ j < 2 ^ c, value i j = 1 + (base i + 1) * t (i + 2 ^ r * j)) :
    (∑ i ∈ Finset.range (2 ^ (r + c)), combinedWeight rows cols base par a b i * t i) =
      a * ((∑ i ∈ Finset.range (2 ^ r), ∑ j ∈ Finset.range (2 ^ c),
        cubeWeight rows i * cubeWeight cols j * value i j) + 1) +
      b * ∑ j ∈ Finset.range (2 ^ c), cubeWeight cols j *
        ∑ i ∈ Finset.range (2 ^ r), par i * t (i + 2 ^ r * j) := by
  rw [leaf_constant rows cols base t value hv, pow_add, sum_blocks, Finset.mul_sum,
    Finset.mul_sum, ← Finset.sum_add_distrib]
  refine Finset.sum_congr rfl fun j _ => ?_
  simp only [Finset.mul_sum, ← Finset.sum_add_distrib]
  refine Finset.sum_congr rfl fun i hi => ?_
  have hil := Finset.mem_range.mp hi
  rw [combinedWeight, Nat.add_mul_div_left _ _ (by positivity), Nat.div_eq_of_lt hil,
    Nat.zero_add, Nat.add_mul_mod_self_left, Nat.mod_eq_of_lt hil]
  ring

variable {n q : ℕ} (s : ExponentSchedule n) (p : Fin n → ZMod q) (t : ℕ → ℕ → F)
  (v : Fin (2 ^ s.columnLog s.terminal) → Word) (x : Fin (s.parentVars s.layerCount) → F)
  (c : Fin s.equationCount → F)

/-- The parity contribution from the rows of a level. -/
private def ownParity (l : ℕ) : F :=
  ∑ j ∈ Finset.range (2 ^ s.columnLog l), cubeWeight (s.leafColumns x (s.columnLog l)) j *
    ∑ i ∈ Finset.range (2 ^ s.logRows l), s.rowParity p l i * t l (i + 2 ^ s.logRows l * j)

/-- The parity contribution of the next level's least significant bits. -/
private def nextParity (l : ℕ) : F :=
  ∑ j ∈ Finset.range (2 ^ s.columnLog l), cubeWeight (s.leafColumns x (s.columnLog l)) j *
    t (l + 1) (2 ^ partialRowLog * j)

/-- A level's own contribution to the linear combination. -/
private def ownWeight (l : ℕ) : ℕ → F :=
  combinedWeight (s.leafRows x (s.logRows l)) (s.leafColumns x (s.columnLog l))
    (s.rowBase p l) (s.rowParity p l) (pointAt c (leftEquation l))
    (pointAt c (s.parityEquation l))

/-- The successor level contributes the right leaf and its low bit. -/
private def nextWeight (l : ℕ) : ℕ → F :=
  combinedWeight (s.leafRows x partialRowLog) (s.leafColumns x (s.columnLog l))
    partialBase (fun i => if i = 0 then 1 else 0) (pointAt c (rightEquation l))
    (pointAt c (s.parityEquation l))

/-- Evaluate a slot with its row and column lengths made explicit. -/
private theorem leaf_lengths (k r d : ℕ) (hr : s.leafRowLog k = r) (hd : s.leafColumnLog k = d) :
    honestLeafValue s p t x k = ∑ i ∈ Finset.range (2 ^ r), ∑ j ∈ Finset.range (2 ^ d),
      cubeWeight (s.leafRows x r) i * cubeWeight (s.leafColumns x d) j *
        leafValue s p t k i j := by
  subst r d
  rfl

/-- Opening the left slot gives the row coefficient product and parity checks. -/
private theorem ownWeight_sum (l : ℕ) (hl : l ≤ s.nonterminalCount) :
    (∑ i ∈ Finset.range (2 ^ s.logBits l), ownWeight s p x c l i * t l i) =
      pointAt c (leftEquation l) * (honestLeafValue s p t x (2 * l) + 1) +
      pointAt c (s.parityEquation l) * ownParity s p t x l := by
  have hd : s.logBits l = s.logRows l + s.columnLog l :=
    (Nat.add_sub_of_le (s.logRows_le l hl)).symm
  rw [hd, ownWeight, ownParity, leaf_lengths s p t x (2 * l) (s.logRows l) (s.columnLog l)
    (by simp [leafRowLog]) (by simp [leafColumnLog])]
  apply combined_sum
  intro i hi j hj
  simp [leafValue, hl, hi, Nat.mod_eq_of_lt hj]

/-- Opening the right slot checks the word formed from the successor table. -/
private theorem nextWeight_sum (l : ℕ) (hl : l < s.nonterminalCount) :
    (∑ i ∈ Finset.range (2 ^ s.logBits (l + 1)), nextWeight s x c l i * t (l + 1) i) =
      pointAt c (rightEquation l) * (honestLeafValue s p t x (2 * l + 1) + 1) +
      pointAt c (s.parityEquation l) * nextParity s t x l := by
  have hd : s.logBits (l + 1) = partialRowLog + s.columnLog l := by
    rw [Nat.add_comm partialRowLog]; rfl
  have hv (i : ℕ) (hi : i < 2 ^ partialRowLog) (j : ℕ) (hj : j < 2 ^ s.columnLog l) :
      leafValue s p t (2 * l + 1) i j =
        1 + (partialBase i + 1) * t (l + 1) (i + 2 ^ partialRowLog * j) := by
    simp [leafValue, hl, hi, Nat.mod_eq_of_lt hj, show (2 * l + 1) / 2 = l by omega]
  rw [hd, nextWeight, combined_sum _ _ _ _ _ _ _ _ hv]
  rw [leaf_lengths s p t x (2 * l + 1) partialRowLog (s.columnLog l)
    (by simp [leafRowLog]) (by simp [leafColumnLog, show (2 * l + 1) / 2 = l by omega])]
  simp [nextParity, ite_mul, show 0 < 2 ^ partialRowLog by positivity]

/-- Every table except the first contributes also to the preceding level. -/
private theorem weighted_decompose :
    weightedTotal s t (s.tableWeight p x c) =
      (∑ l ∈ Finset.range s.levelCount,
        ∑ i ∈ Finset.range (2 ^ s.logBits l), ownWeight s p x c l i * t l i) +
      ∑ l ∈ Finset.range s.nonterminalCount,
        ∑ i ∈ Finset.range (2 ^ s.logBits (l + 1)), nextWeight s x c l i * t (l + 1) i := by
  let other := fun l i => if 0 < l then nextWeight s x c (l - 1) i else 0
  have hw (l : ℕ) (hl : l ∈ Finset.range s.levelCount) (i : ℕ) :
      s.tableWeight p x c l i = ownWeight s p x c l i + other l i := by
    have h : l ≤ s.nonterminalCount := Nat.le_of_lt_succ (Finset.mem_range.mp hl)
    by_cases hpos : 0 < l
    · have hp : l - 1 < s.nonterminalCount := by omega
      simp only [tableWeight, h, hpos, hp, true_and, ↓reduceIte, ownWeight, nextWeight, other,
        combinedWeight, mul_ite, mul_one, mul_zero]
    · simp only [tableWeight, h, hpos, false_and, ↓reduceIte, ownWeight, other, combinedWeight]
  have step (l : ℕ) (hl : l ∈ Finset.range s.levelCount) :
      (∑ i ∈ Finset.range (2 ^ s.logBits l), s.tableWeight p x c l i * t l i) =
      (∑ i ∈ Finset.range (2 ^ s.logBits l), ownWeight s p x c l i * t l i) +
      ∑ i ∈ Finset.range (2 ^ s.logBits l), other l i * t l i := by
    simp only [hw l hl, add_mul, Finset.sum_add_distrib]
  rw [weightedTotal, Finset.sum_congr rfl step, Finset.sum_add_distrib]
  apply congrArg (_ + ·)
  rw [levelCount, Finset.sum_range_succ']
  simp [other]

/-- The parity discrepancy at the leaf point. -/
def parityError (l : ℕ) : F :=
  ∑ j ∈ Finset.range (2 ^ s.columnLog l),
    cubeWeight (s.leafColumns x (s.columnLog l)) j * parity s p t v l j

/-- Only the final parity value comes from the disclosure. -/
private theorem parity_decompose :
    (∑ l ∈ Finset.range s.levelCount, pointAt c (s.parityEquation l) * parityError s p t v x l) =
      (∑ l ∈ Finset.range s.levelCount, pointAt c (s.parityEquation l) * ownParity s p t x l) +
      (∑ l ∈ Finset.range s.nonterminalCount, pointAt c (s.parityEquation l) * nextParity s t x l) +
      pointAt c (s.parityEquation s.terminal) * s.disclosedParity x v := by
  have step (l : ℕ) (hl : l ∈ Finset.range s.nonterminalCount) :
      pointAt c (s.parityEquation l) * parityError s p t v x l =
      pointAt c (s.parityEquation l) * ownParity s p t x l +
      pointAt c (s.parityEquation l) * nextParity s t x l := by
    simp only [parityError, parity, Finset.mem_range.mp hl, ↓reduceIte, mul_add,
      Finset.sum_add_distrib, ownParity, nextParity]
  have last : parityError s p t v x s.terminal =
      ownParity s p t x s.terminal + s.disclosedParity x v := by
    simp only [parityError, parity, show ¬s.terminal < s.nonterminalCount from lt_irrefl _,
      ↓reduceIte, mul_add, Finset.sum_add_distrib, ownParity, disclosedParity]
    apply congrArg (_ + ·)
    rw [← Fin.sum_univ_eq_sum_range]
    exact Finset.sum_congr rfl fun j _ => by simp [pointAt, j.isLt]
  rw [levelCount, Finset.sum_range_succ, Finset.sum_range_succ (n := s.nonterminalCount)
    (f := fun l => pointAt c (s.parityEquation l) * ownParity s p t x l),
    Finset.sum_congr rfl step, Finset.sum_add_distrib]
  unfold terminal at *
  rw [last, mul_add]
  abel

/-- Pairing the compiled weights with the tables evaluates exactly the batched error. -/
theorem combined_discrepancy (leaves : Fin s.slotCount → F) :
    ∑ i, discrepancyVector s (fun k => honestLeafValue s p t x k + pointAt leaves k)
      (parityError s p t v x) i * c i =
    weightedTotal s t (s.tableWeight p x c) + s.combinedValue x c leaves v := by
  have left (l : ℕ) (hl : l ∈ Finset.range s.levelCount) :=
    ownWeight_sum s p t x c l (Nat.le_of_lt_succ (Finset.mem_range.mp hl))
  have right (l : ℕ) (hl : l ∈ Finset.range s.nonterminalCount) :=
    nextWeight_sum s p t x c l (Finset.mem_range.mp hl)
  have cancel (u z : F) : u + z = (u + 1) + (z + 1) := by
    rw [add_add_add_comm, BF128Ghash.add_self_cancel, add_zero]
  have left_error (l : ℕ) :
      pointAt c (leftEquation l) * (honestLeafValue s p t x (2 * l) + pointAt leaves (2 * l)) =
      pointAt c (leftEquation l) * (honestLeafValue s p t x (2 * l) + 1) +
      pointAt c (leftEquation l) * (pointAt leaves (2 * l) + 1) := by
    rw [← mul_add, ← cancel]
  have right_error (l : ℕ) :
      pointAt c (rightEquation l) *
          (honestLeafValue s p t x (2 * l + 1) + pointAt leaves (2 * l + 1)) =
      pointAt c (rightEquation l) * (honestLeafValue s p t x (2 * l + 1) + 1) +
      pointAt c (rightEquation l) * (pointAt leaves (2 * l + 1) + 1) := by
    rw [← mul_add, ← cancel]
  rw [discrepancyVector_dot, parity_decompose, weighted_decompose,
    Finset.sum_congr rfl left, Finset.sum_congr rfl right, combinedValue]
  simp only [left_error, right_error, Finset.sum_add_distrib]
  abel

/-- Honest leaves and correct parity imply the combined equation for every draw. -/
theorem combined_honest (h : ParityAt s p t v x) :
    weightedTotal s t (s.tableWeight p x c) =
      s.combinedValue x c (fun k => honestLeafValue s p t x k) v := by
  let leaves : Fin s.slotCount → F := fun k => honestLeafValue s p t x k
  have hz : discrepancyVector s (fun k => honestLeafValue s p t x k + pointAt leaves k)
      (parityError s p t v x) = 0 := by
    funext i
    have hi : i.val < 3 * s.nonterminalCount + 2 := i.isLt
    have hpar : parityError s p t v x (i.val / 3) = 0 := h _ (by omega)
    have he (k : ℕ) (hk : k < s.slotCount) :
        honestLeafValue s p t x k + pointAt leaves k = 0 := by
      simp [pointAt, hk, leaves, BF128Ghash.add_self_cancel]
    simp only [discrepancyVector, Pi.zero_apply, hpar]
    split_ifs <;> first | rfl | apply he; unfold slotCount; omega
  have hsum := combined_discrepancy s p t v x c leaves
  rw [hz] at hsum
  simp only [Pi.zero_apply, zero_mul, Finset.sum_const_zero] at hsum
  exact add_right_cancel (hsum.symm.trans (BF128Ghash.add_self_cancel _).symm)

end BinaryJoltQed.Piop.Integer.ExponentModel
