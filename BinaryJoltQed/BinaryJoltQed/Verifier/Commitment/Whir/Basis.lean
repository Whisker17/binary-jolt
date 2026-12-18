import BinaryJoltQed.Verifier.Commitment.Whir.Defs.Basis
import BinaryJoltQed.Verifier.Commitment.Whir.Spec.Formulas
import BinaryJoltQed.Verifier.Commitment.Whir.WHat

/-!
# The recurrence, the coordinates and the query weight

The executable basis code computes $\hat W_l$ by a recurrence with generated constants. This
module states that the recurrence gives CompPoly's normalized subspace polynomials for every
$l \le 32$. It then states that `coordinates` lists these values and that `pointWeight` equals
the query weight `weightAt`.

## Main results

* `wHat_eq`: the recurrence `wHat` equals CompPoly's `normalized` for $l < 33$.
* `coordinates_eq`: `coordinates z n` lists $\hat W_l(z)$ for $l < n \le 33$.
* `pointWeight_eq`: the product form of the query weight equals the multilinear sum `weightAt`.
-/

namespace BinaryJoltQed.Verifier.Whir

open Transcript

/-- The recurrence preserves proportionality to the vanishing polynomial at each level. -/
private theorem wHat_scale (l : Nat) (hl : l < 33) :
    ∃ s : F128, ∀ z, wHat l z = s * AdditiveNTT.Coset.vanishing rawBasis l z := by
  induction l with
  | zero => exact ⟨1, fun z => by simp [wHat]⟩
  | succ l ih =>
    obtain ⟨s, hScale⟩ := ih (by omega)
    have hUnit := wHat_basis l (by omega)
    rw [hScale] at hUnit
    refine ⟨steps[l]! * s ^ 2, fun z => ?_⟩
    rw [wHat, hScale, AdditiveNTT.Coset.vanishing_succ']
    calc
      _ = steps[l]! * ((s * AdditiveNTT.Coset.vanishing rawBasis l z) *
          (s * AdditiveNTT.Coset.vanishing rawBasis l z) +
          (s * AdditiveNTT.Coset.vanishing rawBasis l z) *
          (s * AdditiveNTT.Coset.vanishing rawBasis l (rawBasis l))) := by rw [hUnit, mul_one]
      _ = _ := by ring

/-- Splitting off the top bit of the sum gives exactly the last query-weight factor. -/
private theorem weightPrefix_eq (z : F128) (q : Array F128) (n : Nat) :
    ((List.range n).map fun i => (q[i]!, normalized i z)).foldl
      (fun acc (p, w) => acc * (1 + p + p * w)) 1 =
    ∑ j ∈ Finset.range (2 ^ n), Exec.eqPrefix q n j * novel n j z := by
  induction n with
  | zero => simp [Exec.eqPrefix, novel, AdditiveNTT.Coset.novel]
  | succ n ih =>
    rw [List.range_succ, List.map_append, List.foldl_append, ih, List.map_singleton,
      List.foldl_cons, List.foldl_nil, pow_succ, mul_two, Finset.sum_range_add]
    dsimp only
    rw [Finset.sum_mul, ← Finset.sum_add_distrib]
    refine Finset.sum_congr rfl fun j hj => ?_
    have hj' := Finset.mem_range.mp hj
    rw [Nat.add_comm (2 ^ n) j, Exec.eqPrefix_low _ _ _ hj', Exec.eqPrefix_high _ _ _ hj']
    simp only [novel, normalized, AdditiveNTT.Coset.novel_succ_low rawBasis n hj',
      AdditiveNTT.Coset.novel_succ_high rawBasis n hj']
    ring

/-- The recurrence `wHat` computes CompPoly's normalized subspace polynomial on the raw basis,
for every index $l < 33$. The proof uses the subspace recurrence and `wHat_basis`. -/
theorem wHat_eq (l : Nat) (hl : l < 33) (z : F128) : wHat l z = normalized l z := by
  obtain ⟨s, hScale⟩ := wHat_scale l hl
  have hUnit := wHat_basis l hl
  rw [hScale] at hUnit
  have hNonzero : AdditiveNTT.Coset.vanishing rawBasis l (rawBasis l) ≠ 0 := by
    intro h
    simp [h] at hUnit
  rw [hScale, normalized, AdditiveNTT.Coset.normalized, eq_div_iff hNonzero]
  rw [mul_right_comm, hUnit, one_mul]

/-- For at most 33 coordinates, `coordinates z count` lists $\hat W_l(z)$ for $l < $ `count`.
Rust's `sample_coordinates` serves the same range. -/
theorem coordinates_eq (z : F128) (count : Nat) (hCount : count ≤ 33) :
    coordinates z count = Array.ofFn fun l : Fin count => wHat l.val z := by
  cases count with
  | zero => simp [coordinates]
  | succ n =>
    have hLength : (steps.toList.take n).length = n := by
      rw [List.length_take, Vector.length_toList, min_eq_left (by omega)]
    simp only [coordinates, Nat.succ_ne_zero, ↓reduceIte, Nat.add_sub_cancel]
    apply Array.ext
    · simp [hLength]
    intro i hi _
    rw [List.getElem_toArray, Array.getElem_ofFn]
    simp only [List.size_toArray] at hi
    induction i with
    | zero => exact List.getElem_scanl_zero
    | succ i ih =>
      have hi' : i < 32 := by rw [List.length_scanl, hLength] at hi; omega
      rw [List.getElem_succ_scanl, ih (by omega) (by omega) (by omega),
        List.getElem_take, Vector.getElem_toList,
        wHat, getElem!_pos steps i hi']

/-- The product $\prod_l (1 + q_l + q_l \hat W_l(z))$ equals the query weight
$\sum_j \mathrm{eq}(q, j)\, X_j(z)$, for a point $q$ of at most 33 coordinates. Rust's
`sample_weight` rejects longer points. -/
theorem pointWeight_eq (z : F128) (point : Array F128) (hPoint : point.size ≤ 33) :
    pointWeight (coordinates z point.size) point = weightAt z point := by
  have hZip : (point.zip (coordinates z point.size)).toList =
      (List.range point.size).map fun i => (point[i]!, normalized i z) := by
    rw [coordinates_eq z _ hPoint]
    apply List.ext_getElem
    · simp
    intro i _ hi
    have hi' : i < point.size := by simpa using hi
    rw [Array.getElem_toList, Array.getElem_zip, Array.getElem_ofFn, List.getElem_map,
      List.getElem_range, getElem!_pos point i hi', wHat_eq i (by omega)]
  rw [pointWeight, ← Array.foldl_toList, hZip, weightAt]
  exact weightPrefix_eq z point point.size

end BinaryJoltQed.Verifier.Whir
