import BinaryJoltQed.Piop.Memory.Bytecode.Statements

/-!
# Proof of the soundness error bound of the bytecode read-address batch

## Main statements

* `bytecode_path_error_le`: proof of `BytecodePathErrorLe`.
-/

namespace BinaryJoltQed.Piop.Memory.Bytecode

open scoped ENNReal NNReal
open Interactive Interaction PFunctor FreeM Verifier.Transcript

/-- For $b$ bytecode address variables, the errors along any execution of batch
`memory.bytecode` sum to at most $(2 + 2b)/2^{128}$. -/
theorem bytecode_path_error_le : BytecodePathErrorLe := by
  intro logKBytecode path
  change ∑ node ∈ challengeNodesOn oracleRoles (bytecodeProtocolSpecParts logKBytecode) path,
      bytecodeRoundError logKBytecode node ≤ _
  obtain ⟨coefficients, beta, rest⟩ := path
  simp only [bytecodeRoundError, configuredRoundError, sum_challengeNodesOn_combineDraw,
    Finset.sum_const_zero, add_zero]
  have hRounds := quadraticCodec.sum_challengeNodesOn_sumcheckRbrError_le logKBytecode
  let drawError := (Fintype.card F128 : ℝ≥0∞)⁻¹
  refine (add_le_add (b := drawError) ?coefficients (add_le_add (b := drawError) ?beta
    (hRounds _))).trans_eq ?_
  case coefficients | beta =>
    apply le_of_eq
    erw [sum_challengeNodesOn_receiver (h := rfl), challengeNodesOn_pure, Finset.sum_empty, add_zero]
  unfold drawError
  have hCardinality : Fintype.card F128 = 2 ^ 128 := field_card_eq_two_pow_128
  simp only [ENNReal.coe_div (by simp : (Fintype.card F128 : ℝ≥0) ≠ 0), ENNReal.coe_natCast]
  rw [hCardinality]
  push_cast
  simp only [div_eq_mul_inv]
  ring_nf

end BinaryJoltQed.Piop.Memory.Bytecode
