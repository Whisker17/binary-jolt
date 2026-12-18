import BinaryJoltQed.Piop.Integer.Bridge.Statements

/-!
# Integer-indexed bridge tables and ArkLib's multilinear extensions

Indexing each table entry by the bits of its position gives the same multilinear extension as
ArkLib's Boolean cube construction.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Integer.Bridge

open MvPolynomial Hosted Verifier.Transcript

variable {n : ℕ}

/-- The Boolean vertex indexed by the low bits of an integer. -/
def bitVertex (i : Fin (2 ^ n)) : Fin n → F128 :=
  (finFunctionFinEquiv.symm i : Fin n → F128)

/-- The bridge and ArkLib order the variables of a Boolean vertex low bit first. -/
lemma cubeWeightPolynomial_eq (i : Fin (2 ^ n)) :
    cubeWeightPolynomial n i = eqPolynomial (bitVertex i) := by
  rw [cubeWeightPolynomial]
  unfold bitVertex
  rw [eqPolynomial_zeroOne]
  refine Finset.prod_congr rfl fun k _ => ?_
  rw [Nat.testBit_eq_decide_div_mod_eq, ← finFunctionFinEquiv_symm_apply_val i k]
  generalize finFunctionFinEquiv.symm i k = b
  fin_cases b <;> simp

/-- Evaluating a basis polynomial gives the corresponding equality weight. -/
lemma eval_cubeWeightPolynomial (p : Fin n → F128) (i : ℕ) :
    eval p (cubeWeightPolynomial n i) = cubeWeight p i := by
  simp only [cubeWeightPolynomial, cubeWeight, map_prod]
  refine Finset.prod_congr rfl fun k _ => ?_
  split <;> simp

/-- The integer equality weight is the evaluation of ArkLib's equality polynomial. -/
lemma cubeWeight_eq_eval (p : Fin n → F128) (i : Fin (2 ^ n)) :
    cubeWeight p i = eval p (eqPolynomial (finFunctionFinEquiv.symm i : Fin n → F128)) := by
  rw [← eval_cubeWeightPolynomial, cubeWeightPolynomial_eq]
  rfl

/-- Reindexing a bridge table by its bits gives ArkLib's multilinear extension. -/
lemma tableExtension_eq_MLE (t : Fin (2 ^ n) → F128) :
    tableExtension t = MLE (t ∘ finFunctionFinEquiv) := by
  rw [tableExtension, ← finFunctionFinEquiv.sum_comp, MLE]
  refine Finset.sum_congr rfl fun x _ => ?_
  rw [cubeWeightPolynomial_eq]
  unfold bitVertex
  rw [Equiv.symm_apply_apply, mul_comm]
  rfl

/-- The polynomial and sum definitions agree at arbitrary points. -/
lemma eval_tableExtension (p : Fin n → F128) (t : Fin (2 ^ n) → F128) :
    eval p (tableExtension t) = multilinearAt p t := by
  simp only [tableExtension, map_sum, map_mul, eval_C, eval_cubeWeightPolynomial, multilinearAt]
  exact Finset.sum_congr rfl fun _ _ => mul_comm _ _

/-- Each coordinate occurs at most linearly in a table extension. -/
lemma degreeOf_tableExtension (t : Fin (2 ^ n) → F128) (i : Fin n) :
    (tableExtension t).degreeOf i ≤ 1 := by
  rw [tableExtension_eq_MLE]
  exact MLE_degreeOf _ _

/-- A table extension recovers its entries on the Boolean cube. -/
lemma eval_tableExtension_vertex (t : Fin (2 ^ n) → F128) (i : Fin (2 ^ n)) :
    eval (bitVertex i) (tableExtension t) = t i := by
  rw [tableExtension_eq_MLE]
  unfold bitVertex
  rw [MLE_eval_zeroOne, Function.comp_apply,
    Equiv.apply_symm_apply]

/-- The hosted Boolean sum enumerates the same vertices as the bridge table. -/
lemma cubeSum_eq_sum (f : MvPolynomial (Fin n) F128) :
    cubeSum f = ∑ i : Fin (2 ^ n), eval (bitVertex i) f := by
  rw [cubeSum, ← finFunctionFinEquiv.sum_comp]
  refine Finset.sum_congr rfl fun x _ => ?_
  unfold bitVertex
  rw [Equiv.symm_apply_apply]
  apply congrArg (fun p : Fin n → F128 => eval p f)
  funext i
  simp only [Function.comp_apply]
  generalize x i = b
  fin_cases b <;> simp

/-- The multilinear extension of the constant table one is one. -/
lemma sum_cubeWeight (p : Fin n → F128) :
    (∑ i : Fin (2 ^ n), cubeWeight p i) = 1 := by
  have h : tableExtension (count := n) (fun _ => 1) = 1 := by
    rw [tableExtension_eq_MLE]
    exact (eq_MLE_of_degreeOf_le_one_of_eval_zeroOne_eq _ _
      (fun _ => by simp) (fun _ => by simp)).symm
  simpa only [eval_tableExtension, multilinearAt, mul_one, map_one] using congrArg (eval p) h

/-- The live prefix can be summed over all slots with a Boolean mask. -/
lemma liveMass_eq_sum (p : Fin n → F128) {live : ℕ} (h : live ≤ 2 ^ n) :
    liveMass p live = ∑ i : Fin (2 ^ n), if i.val < live then cubeWeight p i else 0 := by
  rw [liveMass, Fin.sum_univ_eq_sum_range (fun i => if i < live then cubeWeight p i else 0),
    ← Finset.sum_filter]
  congr 1
  ext i
  simp only [Finset.mem_range, Finset.mem_filter]
  omega

end BinaryJoltQed.Piop.Integer.Bridge
