import BinaryJoltQed.Piop.Memory.Read.Statements

/-!
# The error bound of the memory read batch

## Main statements

* `memoryRead_path_error_le`: proof of `MemoryReadPathErrorLe`.
* `configured_path_error_le`: proof of `ConfiguredPathErrorLe`.
-/

namespace BinaryJoltQed.Piop.Memory.Read

open scoped ENNReal NNReal
open Interactive Interaction PFunctor FreeM Sumcheck Verifier.Transcript

/-- A leading verifier challenge adds its charge to the error on the remaining path. -/
private theorem challenge_prefix_error {Challenge : Type} (rest : OracleProtocolSpec)
    (error : ℝ≥0∞) (tailError : ChallengeNode oracleRoles rest → ℝ≥0∞)
    (path : Path (OracleProtocolSpec.challenge Challenge rest)) :
    ∑ node ∈ challengeNodesOn oracleRoles (OracleProtocolSpec.challenge Challenge rest) path,
        combineDraw (m := fun _ => ℝ≥0∞) oracleRoles
          (OracleProtocolSpec.challenge Challenge OracleProtocolSpec.done)
          (fun _ => rest) (fun _ => error) (fun _ => tailError) node =
      error + ∑ node ∈ challengeNodesOn oracleRoles rest path.2, tailError node := by
  obtain ⟨_, tail⟩ := path
  rw [sum_challengeNodesOn_receiver (h := rfl)]
  rfl

/-- A leading prover message does not change the error on the remaining path. -/
private theorem message_prefix_error {Message : Type} (rest : OracleProtocolSpec)
    (tailError : ChallengeNode oracleRoles rest → ℝ≥0∞)
    (path : Path (OracleProtocolSpec.message Message fun _ => rest)) :
    ∑ node ∈ challengeNodesOn oracleRoles (OracleProtocolSpec.message Message fun _ => rest) path,
        combineDraw (m := fun _ => ℝ≥0∞) oracleRoles
          (OracleProtocolSpec.message Message fun _ => OracleProtocolSpec.done)
          (fun _ => rest) (fun _ => 0) (fun _ => tailError) node =
      ∑ node ∈ challengeNodesOn oracleRoles rest path.2, tailError node := by
  obtain ⟨_, tail⟩ := path
  rw [sum_challengeNodesOn_sender (h := rfl)]
  rfl

/-- Each comparison contributes its point dimension plus one, and the final register draw adds one. -/
private theorem phases_path_error (shapes : List ComparisonShape)
    (path : Path (comparisonPhasesProtocolSpec shapes)) :
    ∑ node ∈ challengeNodesOn oracleRoles (comparisonPhasesProtocolSpec shapes) path,
        phasesError shapes node =
      ((1 + (shapes.map fun shape => shape.pointBits + 1).sum : ℕ) : ℝ≥0∞) /
        Fintype.card F128 := by
  induction shapes with
  | nil =>
    obtain ⟨_, ⟨⟩⟩ := path
    simp only [phasesError, comparisonPhasesProtocolSpec]
    rw [sum_challengeNodesOn_receiver (h := rfl), challengeNodesOn_pure, Finset.sum_empty]
    simp
  | cons shape rest ih =>
    rw [phasesError]
    erw [challenge_prefix_error, message_prefix_error]
    simp only [sum_challengeNodesOn_combineDraw, Finset.sum_const_zero, add_zero, ih,
      List.map_cons, List.sum_cons, Nat.cast_add, div_eq_mul_inv]
    rw [← add_mul, add_left_comm]

/-- The register draw is separate exactly when there is at least one comparison. -/
private theorem comparisons_path_error (shapes : List ComparisonShape)
    (path : Path (comparisonsProtocolSpec shapes)) :
    ∑ node ∈ challengeNodesOn oracleRoles (comparisonsProtocolSpec shapes) path,
        comparisonsError shapes node =
      (((if shapes.isEmpty then 0 else 1) +
        (shapes.map fun shape => shape.pointBits + 1).sum : ℕ) : ℝ≥0∞) / Fintype.card F128 := by
  cases shapes with
  | nil => simp [comparisonsError]
  | cons shape rest => exact phases_path_error (shape :: rest) path

/-- The protection draw always includes the native coefficient in addition to the port loss. -/
private theorem protection_error_eq (plan : PortPlan) (addressBits : ℕ) :
    protectionError addressBits plan =
      ((extraProtectionLoss plan addressBits + 1 : ℕ) : ℝ≥0∞) / Fintype.card F128 := by
  cases plan with
  | nil => simp [protectionError, extraProtectionLoss]
  | cons => rfl

/-- On every execution of the batch for a port plan, the errors of `configuredRoundError` sum to
at most the native numerator plus the port draws, over $2^{128}$. -/
theorem configured_path_error_le : ConfiguredPathErrorLe := by
  intro plan addressBits cycleBits path
  simp only [configuredRoundError, challenge_prefix_error, sum_challengeNodesOn_combineDraw,
    comparisons_path_error, protection_error_eq, Finset.sum_const_zero, add_zero, ← add_assoc]
  have hRounds := cubicCodec.sum_challengeNodesOn_sumcheckRbrError_le (addressBits + cycleBits)
  refine (add_le_add le_rfl (hRounds _)).trans_eq ?_
  have hCardinality : Fintype.card F128 = 2 ^ 128 := field_card_eq_two_pow_128
  simp only [ENNReal.coe_div (by simp : (Fintype.card F128 : ℝ≥0) ≠ 0), ENNReal.coe_natCast]
  rw [hCardinality]
  push_cast
  simp only [div_eq_mul_inv]
  ring_nf

/-- On every execution of the memory read batch, the errors of `memoryReadRoundError` sum to at
most $(4a + 3t + 2)/2^{128}$. -/
theorem memoryRead_path_error_le : MemoryReadPathErrorLe := by
  intro addressBits cycleBits path
  refine (configured_path_error_le [] addressBits cycleBits path).trans_eq ?_
  simp [portComparisons, extraProtectionLoss]

end BinaryJoltQed.Piop.Memory.Read
