import BinaryJoltQed.Piop.Keccak.Proofs.Sumcheck
import BinaryJoltQed.Piop.Keccak.Proofs.Packing
import BinaryJoltQed.Piop.Keccak.Proofs.Permutation

/-!
# The terminal claim of a Keccak GKR layer

The three terminal evaluations differ by horizontal shifts. Moving these shifts to the
weights and applying the adjoint of the linear round gives the claim on the earlier state.
-/

namespace BinaryJoltQed.Piop.Keccak

variable {F : Type} [Field F] {shape : Shape}

/-- Moving along a row and then back preserves the bit and lane. -/
private theorem along_inverse (j : Fin 1600) (a b : ℕ) (h : a + b = 5) :
    along (along j a) b = j := by
  apply Fin.ext
  simp only [along]
  omega

/-- A cyclic shift may be moved across a pairing by reversing its direction. -/
private theorem shift_pair (w a : Fin 1600 → F) (k l : ℕ) (h : k + l = 5) :
    ∑ j, w j * a (along j k) = ∑ j, w (along j l) * a j := by
  let e : Fin 1600 ≃ Fin 1600 :=
    ⟨(along · k), (along · l), fun j => along_inverse j k l h,
      fun j => along_inverse j l k (by omega)⟩
  rw [← e.sum_comp (fun j => w (along j l) * a j)]
  exact Finset.sum_congr rfl fun j _ => by simp only [e, Equiv.coe_fn_mk, along_inverse j k l h]

/-- The three shifted evaluations combine into a single pairing with the χ weights. -/
private theorem chi_pair (p : Fin localVars → F) (beta : F) (a : Fin 1600 → F) :
    ∑ j, chiWeights p beta j * a j =
      (∑ j, eqAt p j.val * a (along j 0)) + beta *
        ((∑ j, eqAt p j.val * a (along j 1)) + beta * ∑ j, eqAt p j.val * a (along j 2)) := by
  have zero (j : Fin 1600) : along j 0 = j := by
    apply Fin.ext
    simp only [along]
    omega
  rw [shift_pair (fun j => eqAt p j.val) a 1 4 rfl, shift_pair (fun j => eqAt p j.val) a 2 3 rfl]
  simp only [chiWeights, zero, add_mul, mul_add, mul_assoc, Finset.sum_add_distrib, Finset.mul_sum]

/-- The linear part of the round commutes with the inclusion of bits into the field. -/
private theorem linear_bits [CharP F 2] (a : BitState) (j : Fin 1600) :
    linear (fun k => (bitValue (a k) : F)) j = bitValue (linear a j) := by
  simp only [linear, thetaEffect, parity, cell, bitValue_eq, map_add]

/-- The three authentic terminal messages at the verifier points. -/
def LayerFrame.values (frame : LayerFrame shape F) (r : Fin shape.yVars → F)
    (p : Fin localVars → F) (i : Fin 3) : F :=
  frame.linearAt i.val r p

/-- Evaluate one terminal by first pairing the shifted position weights in each instance. -/
private theorem linearAt_instances (frame : LayerFrame shape F) (r : Fin shape.yVars → F)
    (p : Fin localVars → F) (k : ℕ) :
    frame.linearAt k r p =
      ∑ y : Fin (2 ^ shape.yVars), eqAt r y.val *
        ∑ i : Fin 16, instanceWeights frame.rmfe frame.productPoint i *
          ∑ j : Fin 1600, eqAt p j.val *
            bitValue (linear (frame.before (16 * (y.val % 2 ^ shape.packVars) + i.val)
              (y.val / 2 ^ shape.packVars)) (along j k)) := by
  unfold LayerFrame.linearAt
  refine Finset.sum_congr rfl fun y _ => ?_
  rw [sum_positions (fun j => eqAt r y.val * eqAt p j * frame.linearTable k y.val j)
    (by intro j hj; simp [LayerFrame.linearTable, not_lt.mpr hj])]
  simp only [LayerFrame.linearTable, dite_eq_left (Fin.isLt _), Fin.eta, Finset.mul_sum]
  rw [Finset.sum_comm]
  refine Finset.sum_congr rfl fun i _ => Finset.sum_congr rfl fun j _ => ?_
  ac_rfl

/-- The next claim holds precisely when the two quadratic combinations agree. -/
theorem nextClaim_iff [CharP F 2] (frame : LayerFrame shape F) (r : Fin shape.yVars → F)
    (p : Fin localVars → F) (t : Fin 3 → F) (beta : F) :
    (nextClaim (shape := shape) (instanceWeights frame.rmfe frame.productPoint) r p beta t).Holds
        frame.before ↔
      t 0 + beta * (t 1 + beta * t 2) = frame.values r p 0 +
        beta * (frame.values r p 1 + beta * frame.values r p 2) := by
  rw [claim_packed]
  apply iff_of_eq
  apply congrArg (t 0 + beta * (t 1 + beta * t 2) = ·)
  simp only [nextClaim, LayerFrame.values, linearAt_instances, Fin.val_zero, Fin.val_one,
    show (2 : Fin 3).val = 2 from rfl]
  simp only [Finset.mul_sum, ← Finset.sum_add_distrib]
  refine Finset.sum_congr rfl fun y _ => ?_
  rw [Finset.sum_comm]
  refine Finset.sum_congr rfl fun i _ => ?_
  let a := frame.before (16 * (y.val % 2 ^ shape.packVars) + i.val) (y.val / 2 ^ shape.packVars)
  let mu := instanceWeights frame.rmfe frame.productPoint i
  have pair := linearTranspose_adjoint (chiWeights p beta) (fun j => (bitValue (a j) : F))
  rw [chi_pair] at pair
  simp only [linear_bits] at pair
  have scaled := congrArg (fun z => eqAt r y.val * (mu * z)) pair.symm
  simp only [mul_add, Finset.mul_sum, ← Finset.sum_add_distrib] at scaled
  refine Eq.trans ?_ (Eq.trans scaled ?_) <;>
    refine Finset.sum_congr rfl fun j _ => ?_
  · dsimp only [mu, a]; ac_rfl
  · dsimp only [mu, a]

    simp only [mul_add, mul_left_comm beta (eqAt r y.val), mul_left_comm beta
      (instanceWeights frame.rmfe frame.productPoint i)]

/-- Binding all coordinates removes the Boolean suffix. -/
private theorem mix_full {n : ℕ} (r : Fin n → F) (b : ℕ) : mixPoint n r b = r := by
  funext i
  simp [mixPoint, i.isLt]

/-- After the last pack variable the remaining sum is the initial position claim. -/
theorem pack_end (frame : LayerFrame shape F) (r : Fin shape.yVars → F) (v : F) :
    frame.PackHolds shape.yVars r v ↔ frame.PositionHolds r 0 0 v := by
  have eq (b : ℕ) : eqFrom shape.yVars frame.point b = 1 := by
    apply Finset.prod_eq_one
    intro i _
    simp [i.isLt]
  have mix (b : ℕ) : mixPoint 0 (0 : Fin localVars → F) b = boolPoint b := by
    funext i
    simp [mixPoint, boolPoint]
  simp [LayerFrame.PackHolds, LayerFrame.PositionHolds, mix_full, eq, mix]

/-- No sum remains when the entire position point has been drawn. -/
theorem position_end (frame : LayerFrame shape F) (r : Fin shape.yVars → F)
    (p : Fin localVars → F) (v : F) :
    frame.PositionHolds r localVars p v ↔
      v = layerTerm frame.weights (∑ i, instanceWeights frame.rmfe frame.productPoint i)
        (frame.values r p) p := by
  simp only [LayerFrame.PositionHolds, mix_full]
  change (v = ∑ _ : Fin 1, frame.poly r p) ↔ _
  rw [Fin.sum_univ_one]
  rfl

open Polynomial
open scoped ENNReal

/-- Two distinct coefficient vectors of length n agree on at most n − 1 challenges. -/
theorem coefficient_collision [DecidableEq F] {n : ℕ} (space : Finset F)
    (event : F → Prop) (a b : Fin n → F)
    (h : ∀ x, event x → a ≠ b ∧ polyEval a x = polyEval b x) :
    uniformProb space event ≤ ((n - 1 : ℕ) : ℝ≥0∞) / (space.card : ℝ≥0∞) := by
  classical
  by_cases he : a = b
  · have empty : ∀ x, ¬event x := fun x hx => (h x hx).1 he
    simp [uniformProb, empty]
  let diff : Polynomial F := ∑ i, C (a i - b i) * X ^ i.val
  have nz : diff ≠ 0 := by
    intro hz
    apply he
    funext i
    have hc := congrArg (fun p : Polynomial F => p.coeff i.val) hz
    simp only [diff, finsetSum_coeff, coeff_C_mul_X_pow, Fin.val_inj] at hc
    simpa [sub_eq_zero] using hc
  have deg : diff.natDegree ≤ n - 1 :=
    natDegree_sum_le_of_forall_le _ _ fun i _ =>
      (natDegree_C_mul_X_pow_le _ _).trans (by omega)
  refine uniformProb_roots_le space event diff nz deg ?_
  intro x hx
  simp only [diff, eval_finsetSum, eval_mul, eval_C, eval_pow, eval_X, sub_mul,
    Finset.sum_sub_distrib]
  exact sub_eq_zero.mpr (h x hx).2

/-- False terminal values that satisfy the final check must collide under quadratic batching. -/
theorem beta_error [CharP F 2] [Fintype F] [DecidableEq F] (frame : LayerFrame shape F)
    (r : Fin shape.yVars → F) (p : Fin localVars → F) (v : F) (t : Fin 3 → F)
    (hf : ¬ frame.PositionHolds r localVars p v)
    (ht : layerTerm frame.weights (∑ i, instanceWeights frame.rmfe frame.productPoint i) t p = v) :
    uniformProb (Finset.univ : Finset F)
      (fun beta => (nextClaim (shape := shape) (instanceWeights frame.rmfe frame.productPoint)
        r p beta t).Holds frame.before) ≤ 2 / (Fintype.card F : ℝ≥0∞) := by
  have ne : t ≠ frame.values r p := by
    rintro rfl
    exact hf ((position_end frame r p v).mpr ht.symm)
  have eval3 (u : Fin 3 → F) (x : F) : polyEval u x = u 0 + x * (u 1 + x * u 2) := by
    simp [polyEval, Fin.sum_univ_succ]
    ring
  rw [← Finset.card_univ, show (2 : ℝ≥0∞) = ((3 - 1 : ℕ) : ℝ≥0∞) by norm_num]
  refine coefficient_collision _ _ t (frame.values r p) ?_
  intro beta h
  rw [eval3, eval3]
  exact ⟨ne, (nextClaim_iff frame r p t beta).mp h⟩

end BinaryJoltQed.Piop.Keccak
