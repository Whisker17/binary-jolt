import BinaryJoltQed.Piop.Memory.Value.Statements

/-!
# Proof of the error bound of the value evaluation

## Main definitions

This file defines nothing.

## Main statements

* `valueEvaluation_path_error_le`: proof of `ValueEvaluationPathErrorLe`.
-/

namespace BinaryJoltQed.Piop.Memory.Value

open scoped ENNReal NNReal
open Interactive Interaction PFunctor FreeM Verifier.Transcript

/-- The verifier draws both coefficients as one challenge, contributing $1/q$ once. -/
private theorem coefficientPair_path_error (path : Path coefficientPairProtocolSpec) :
    ∑ _node ∈ challengeNodesOn oracleRoles coefficientPairProtocolSpec path,
        (Fintype.card F128 : ℝ≥0∞)⁻¹ = (Fintype.card F128 : ℝ≥0∞)⁻¹ := by
  obtain ⟨_, ⟨⟩⟩ := path
  rw [sum_challengeNodesOn_receiver (h := rfl), challengeNodesOn_pure, Finset.sum_empty, add_zero]

/-- Along any execution of the value evaluation, the errors of `valueEvaluationRoundError` sum to
at most $(2 + 4t)/2^{128}$. -/
theorem valueEvaluation_path_error_le : ValueEvaluationPathErrorLe := by
  intro logCycles portCount path
  simp only [valueEvaluationProtocolSpec, valueEvaluationRoundError,
    sum_challengeNodesOn_combineDraw, Finset.sum_const_zero, add_zero]
  refine (add_le_add (coefficientPair_path_error _).le
    (add_le_add (coefficientPair_path_error _).le
      (quarticCodec.sum_challengeNodesOn_sumcheckRbrError_le logCycles _))).trans_eq ?_
  have hCardinality : Fintype.card F128 = 2 ^ 128 := field_card_eq_two_pow_128
  simp only [ENNReal.coe_div (by simp : (Fintype.card F128 : ℝ≥0) ≠ 0), ENNReal.coe_natCast]
  rw [hCardinality]
  push_cast
  simp only [div_eq_mul_inv]
  ring_nf

end BinaryJoltQed.Piop.Memory.Value
