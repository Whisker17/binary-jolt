import BinaryJoltQed.Verifier.Commitment.Whir.Defs.Batch
import BinaryJoltQed.Verifier.Commitment.Whir.Basis

/-!
# Batched claims and weights agree with the formulas

This module states that Horner's rule gives the power sums of `Spec/Formulas`, and that a
batch's executable claim and weight equal their reference forms.

## Main results

* `powerSum_eq`: Horner's rule gives $\sum_j \gamma^{j+1} x_j$.
* `Batch.claim_eq`: the executable batch claim equals `Batch.claimSpec`.
* `Batch.eval_eq`: the executable batch weight equals `Batch.weight` at a final point of at most
  33 coordinates.
-/

namespace BinaryJoltQed.Verifier.Whir

open Transcript

/-- Horner's rule from the last value gives the combination with powers that start at exponent
one. It holds for every challenge and list. -/
theorem powerSum_eq (γ : F128) (values : List F128) : powerSum γ values = powerSpec γ values := by
  induction values with
  | nil => simp [powerSum, powerSpec]
  | cons x xs ih =>
    change γ * (x + powerSum γ xs) = _
    rw [ih, mul_add]
    simp only [powerSpec, List.zipIdx_cons, List.zipIdx_succ, List.map_cons, List.map_map,
      List.sum_cons, Function.comp_def, Nat.zero_add, pow_one, ← List.sum_map_mul_left]
    apply congrArg (γ * x + ·)
    apply congrArg List.sum
    apply List.map_congr_left
    intro pair _
    rw [pow_succ' γ (pair.2 + 1), mul_assoc]

/-- The executable batch claim equals `Batch.claimSpec` for every batch. -/
theorem Batch.claim_eq (batch : Batch) : batch.claim = batch.claimSpec := by
  simp only [Batch.claim, Batch.claimSpec, powerSum_eq]

/-- The executable batch weight equals `Batch.weight` when the final point has at most 33
coordinates. The suffix past the batch's offset is then also at most 33 long. At the closing
identity the final point has $\mu \le 33$ coordinates. -/
theorem Batch.eval_eq (batch : Batch) (finalPoint : Array F128) (hPoint : finalPoint.size ≤ 33) :
    batch.eval finalPoint = batch.weight finalPoint := by
  have hTail : (finalPoint.extract batch.offset finalPoint.size).size ≤ 33 := by
    rw [Array.size_extract]
    omega
  simp only [Batch.eval, Batch.weight, powerSum_eq, pointWeight_eq _ _ hTail]

end BinaryJoltQed.Verifier.Whir
