import BinaryJoltQed.Piop.Router.Cycles.Statements

/-!
# The soundness error of the router cycle Sum-check along an execution

## Main statements

* `routerCycles_path_error_le`: proof of `RouterCyclesPathErrorLe`.
-/

namespace BinaryJoltQed.Piop.Router.Cycles

open scoped ENNReal NNReal
open Interactive Interaction PFunctor FreeM Verifier.Transcript

/-- For a trace of $2^t$ cycles, the challenge errors along any execution of the router cycle
Sum-check sum to at most $(1 + 5t)/2^{128}$. -/
theorem routerCycles_path_error_le : RouterCyclesPathErrorLe := by
  intro logCycles path
  have hBatch (batchPath : Path (Batching.combineClaimsProtocolSpec (Fin 5 → F128))) :
      ∑ _node ∈ challengeNodesOn oracleRoles (Batching.combineClaimsProtocolSpec (Fin 5 → F128))
          batchPath, (Fintype.card F128 : ℝ≥0∞)⁻¹ = (Fintype.card F128 : ℝ≥0∞)⁻¹ := by
    obtain ⟨_, ⟨⟩⟩ := batchPath
    rw [sum_challengeNodesOn_receiver (h := rfl), challengeNodesOn_pure, Finset.sum_empty, add_zero]
  simp only [routerCyclesRoundError, configuredCoreRoundError, sum_challengeNodesOn_combineDraw,
    hBatch, Finset.sum_const_zero, add_zero]
  refine (add_le_add le_rfl
    (quinticCodec.sum_challengeNodesOn_sumcheckRbrError_le logCycles _)).trans_eq ?_
  have hCardinality : Fintype.card F128 = 2 ^ 128 := field_card_eq_two_pow_128
  rw [ENNReal.coe_div (by simp : (Fintype.card F128 : ℝ≥0) ≠ 0), ENNReal.coe_natCast, hCardinality]
  push_cast
  simp only [div_eq_mul_inv]
  ring_nf

end BinaryJoltQed.Piop.Router.Cycles
