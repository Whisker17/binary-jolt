import ArkLib.ProofSystem.Binius.BinaryBasefold.Algebra
import BinaryJoltQed.Verifier.Commitment.Whir.Fold
import BinaryJoltQed.Verifier.Commitment.Whir.Defs.Code
import BinaryJoltQed.Verifier.Commitment.Whir.Basis

/-!
# Overflow, final code and the final evaluation agree with the formulas

This module states that the executable overflow correction, final code and final evaluation
compute the reference formulas of `Spec/Formulas`. Each statement holds on the inputs that a
shaped opening gives the kernel.

## Main results

* `overflowAt_eq`: `overflowAt` equals `overflowSpec` within Rust's bounds on the overflow.
* `overflowAt_empty`, `overflowSpec_empty`: both forms give 0 without overflow, for any dimension.
* `finalCode_eq`: `finalCode` lists `encode` at each position, in input order.
* `evalFinal_eq`: `evalFinal` equals `mleSpec` on $2^{|u|}$ values.
-/

namespace BinaryJoltQed.Verifier.Whir

open Transcript

open Binius.BinaryBasefold in
/-- The linear fold sums the first $2^n$ weighted entries, padding missing entries with zero and ignoring the rest. -/
private theorem foldLevels_sum (combine : F128 → F128 → F128 → F128) (w : F128 → Bool → F128)
    (hLinear : ∀ p a b, combine p a b = a * w p false + b * w p true)
    (n : Nat) (p : Nat → F128) (xs : List F128) :
    foldLevels combine ((List.range n).map p) xs =
      ∑ j ∈ Finset.range (2 ^ n), xs.getD j 0 *
        ∏ i ∈ Finset.range n, w (p i) (j.testBit i) := by
  induction n generalizing xs p with
  | zero => cases xs <;> simp [foldLevels]
  | succ n ih =>
    have hZero : combine (p 0) 0 0 = 0 := by simp [hLinear]
    rw [List.range_succ_eq_map, List.map_cons, List.map_map, pow_succ,
      Nat.mul_comm (2 ^ n) 2, sum_range_two_mul]
    have hTail := ih (p ∘ Nat.succ) (foldPairs (combine (p 0)) xs)
    refine hTail.trans (Finset.sum_congr rfl fun j _ => ?_)
    rw [foldPairs_getD _ hZero, hLinear, Finset.prod_range_succ', Finset.prod_range_succ',
      testBit_two_mul_zero, testBit_two_mul_add_one_zero]
    simp only [testBit_two_mul_succ, testBit_two_mul_add_one_succ, Function.comp_def,
      Nat.succ_eq_add_one]
    ring

/-- A prefix of the computed coordinates lists the corresponding normalized polynomials. -/
private theorem coordinates_prefix (z : F128) (n count : Nat) (hn : n ≤ count) (hc : count ≤ 33) :
    (coordinates z count).toList.take n = (List.range n).map fun i => normalized i z := by
  rw [coordinates_eq z _ hc]
  apply List.ext_getElem
  · simp [hn]
  intro i _ hi
  have hi' : i < n := by simpa using hi
  rw [List.getElem_take, Array.getElem_toList, Array.getElem_ofFn, List.getElem_map,
    List.getElem_range, wHat_eq i (by omega)]

/-- The novel-basis sum uses the first $2^n$ entries, padding missing entries with zero and ignoring the rest. -/
private theorem novelSum_eq (n : Nat) (coords : List F128) (values : Array F128) (z : F128)
    (hc : coords = (List.range n).map fun i => normalized i z) :
    novelSum coords values.toList =
      ∑ j ∈ Finset.range (2 ^ n), values.toList.getD j 0 * novel n j z := by
  rw [novelSum, hc]
  exact foldLevels_sum (fun w a b => a + w * b) (fun p b => if b then p else 1)
    (by intro p a b; simp [mul_comm]) n (fun i => normalized i z) values.toList

/-- The overflow correction from the first $c + 1$ coordinates of $z$ equals `overflowSpec`.
The premises are Rust's: $c < 32$ and at most $\min(64, 2^c)$ coefficients. A Johnson level
meets them through $c < d \le 32$ and its scheduled overflow length. -/
theorem overflowAt_eq (vars : Nat) (overflow : Array F128) (z : F128) (hVars : vars < 32)
    (hOverflow : overflow.size ≤ min 64 (2 ^ vars)) :
    overflowAt vars overflow (coordinates z (vars + 1)) = overflowSpec vars overflow z := by
  by_cases hEmpty : overflow.isEmpty
  · have hNil := Array.isEmpty_iff.mp hEmpty
    subst overflow
    simp [overflowAt, overflowSpec]
  have hCoords := coordinates_eq z (vars + 1) (by omega)
  have hLast : (coordinates z (vars + 1)).getD vars 0 = normalized vars z := by
    rw [hCoords, Array.getD_eq_getD_getElem?, getElem?_pos _ _ (by simp), Option.getD_some,
      Array.getElem_ofFn, wHat_eq vars (by omega)]
  rw [overflowAt, ite_eq_right hEmpty, hLast, overflowSpec,
    novelSum_eq vars ((coordinates z (vars + 1)).toList.take vars) overflow z]
  · apply congrArg (normalized vars z * ·)
    rw [← Finset.sum_subset (Finset.range_mono (le_min_iff.mp hOverflow).2),
      ← Fin.sum_univ_eq_sum_range]
    · refine Finset.sum_congr rfl fun j _ => ?_
      rw [List.getD_eq_getElem?_getD, Array.getElem?_toList, getElem?_pos overflow j.val j.isLt,
        Option.getD_some]
      rfl
    · intro j _ hj
      rw [Finset.mem_range] at hj
      rw [List.getD_eq_getElem?_getD, Array.getElem?_toList, getElem?_neg overflow j hj]
      simp
  · exact coordinates_prefix z vars (vars + 1) (by omega) (by omega)

/-- Without overflow coefficients the executable correction is 0, for any dimension and any
coordinates. -/
theorem overflowAt_empty (vars : Nat) (coords : Array F128) : overflowAt vars #[] coords = 0 := by
  simp [overflowAt]

/-- Without overflow coefficients the reference correction is 0, for any dimension and point. -/
theorem overflowSpec_empty (vars : Nat) (z : F128) : overflowSpec vars #[] z = 0 := by
  simp [overflowSpec]

/-- The final code lists the codeword `encode` of the final message at each position, in input
order. The premises are Rust's checks: $c \le d \le 32$, $2^c$ values and every position below
$2^d$. The last level of a valid schedule and its shape give them. The index `values[j]!`
matches `Spec/Accepts`. `encode` reads only $j < 2^c$, where the index is valid by `hValues`. -/
theorem finalCode_eq (vars logDomain : Nat) (values : Array F128) (positions : Array Nat)
    (hVars : vars ≤ logDomain) (hDomain : logDomain ≤ 32) (hValues : values.size = 2 ^ vars)
    (hPositions : ∀ x ∈ positions, x < 2 ^ logDomain) :
    finalCode vars logDomain values positions =
      positions.map fun x => encode vars (fun j => values[j]!) (ofRaw x) := by
  -- Position bounds guard the Rust transform. The direct sum works at every field point.
  have _ := hPositions
  unfold finalCode
  apply Array.map_congr_left
  intro x _
  have hSize : vars ≤ 33 := by omega
  have hCoords := coordinates_prefix (ofRaw x) vars vars le_rfl hSize
  rw [List.take_of_length_le (by rw [coordinates_eq _ _ hSize]; simp)] at hCoords
  rw [novelSum_eq vars _ _ _ hCoords, encode]
  refine Finset.sum_congr rfl fun j hj => ?_
  have hIndex : j < values.size := by rw [hValues]; exact Finset.mem_range.mp hj
  rw [List.getD_eq_getElem?_getD, Array.getElem?_toList, getElem?_pos values j hIndex,
    Option.getD_some, getElem!_pos values j hIndex]

/-- The final evaluation equals the multilinear extension `mleSpec` when there are exactly
$2^{|\mathrm{point}|}$ values. The shape of the last level's message gives this length. -/
theorem evalFinal_eq (values point : Array F128) (hValues : values.size = 2 ^ point.size) :
    evalFinal values point = mleSpec values point := by
  have hPoint : point.toList = (List.range point.size).map fun i => point[i]! := by
    apply List.ext_getElem
    · simp
    intro i hi _
    rw [Array.getElem_toList, List.getElem_map, List.getElem_range,
      getElem!_pos _ _ (by simpa using hi)]
  let w := fun (p : F128) (b : Bool) => 1 + p + if b then 1 else 0
  have hLinear : ∀ p a b : F128, a + p * (b - a) = a * w p false + b * w p true := by
    intro p a b
    have hOne : (1 : F128) + 1 = 0 := CharTwo.add_self_eq_zero _
    simp only [w, Bool.false_eq_true, ↓reduceIte, add_zero, CharTwo.sub_eq_add]
    rw [add_right_comm (1 : F128) p 1, hOne, zero_add]
    ring
  rw [evalFinal, hPoint, foldLevels_sum (fun p a b => a + p * (b - a)) w hLinear, mleSpec]
  refine Finset.sum_congr rfl fun j hj => ?_
  have hIndex : j < values.size := by rw [hValues]; exact Finset.mem_range.mp hj
  rw [List.getD_eq_getElem?_getD, Array.getElem?_toList, getElem?_pos values j hIndex,
    Option.getD_some, getElem!_pos values j hIndex, mul_comm]
  rfl

end BinaryJoltQed.Verifier.Whir
