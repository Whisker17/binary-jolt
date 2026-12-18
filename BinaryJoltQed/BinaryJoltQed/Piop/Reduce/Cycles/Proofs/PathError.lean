import BinaryJoltQed.Piop.Reduce.Cycles.Statements

/-!
# The error along a path of the final cycle reduction

The two coefficient vectors contribute one challenge each. The family window, when present,
has the same length as the native window and does not increase any round's degree.
-/

namespace BinaryJoltQed.Piop.Reduce.Cycles

open scoped ENNReal NNReal
open Interactive Interaction PFunctor FreeM Hosted
open BinaryJoltQed.Verifier BinaryJoltQed.Verifier.Transcript
open BinaryJoltQed.Verifier.Stages.Reduce.Cycles (degree)

variable {admitted : Admitted} {O : OracleBundle}

/-- The native and family windows both run over all cycle variables. -/
private theorem cycle_host_rounds (view : TableView admitted O) (shape : BatchShape admitted) :
    hostRounds (nativeShape view shape) (familyShapes view shape) = admitted.logT := by
  unfold familyShapes
  split <;> simp [hostRounds, nativeShape, familyShape]

/-- Every family round has degree two, below the native degree of at least three. -/
private theorem cycle_degree_schedule (view : TableView admitted O) (shape : BatchShape admitted) :
    ∀ round, degreeSchedule (nativeShape view shape) (familyShapes view shape) round =
      degree admitted := by
  have hDegree : 2 ≤ degree admitted := le_trans (by decide : 2 ≤ 3) (le_max_left _ _)
  have hs : familyShapes view shape = [] ∨ familyShapes view shape = [familyShape admitted] := by
    unfold familyShapes
    split <;> simp
  rcases hs with h | h <;> rw [h] <;> intro round <;> have hRound := round.isLt <;>
    simp [hostRounds, nativeShape, familyShape] at hRound <;>
    simp [degreeSchedule, hostRounds, nativeShape, familyShape, paddedDegree, hRound,
      max_eq_right hDegree]

/-- A constant degree schedule charges the same error at every step of the countdown. -/
private theorem scheduled_path_error_le {rounds D : ℕ} (bound : ℕ) (schedule : Fin rounds → ℕ)
    (hDegree : ∀ round, schedule round = D)
    (path : Path (scheduledSumcheckProtocolSpec bound (degreeLeftOf schedule) rounds)) :
    ∑ node ∈ challengeNodesOn oracleRoles
        (scheduledSumcheckProtocolSpec bound (degreeLeftOf schedule) rounds) path,
      scheduledRbrError bound (degreeLeftOf schedule) rounds node ≤
        (rounds : ℝ≥0∞) * (((D : ℝ≥0) / Fintype.card F128 : ℝ≥0) : ℝ≥0∞) := by
  have hLeft (k : Fin rounds) : degreeLeftOf schedule k = D := by
    rw [degreeLeftOf, dite_eq_left k.isLt, hDegree]
  refine (Choreo.sum_challengeNodesOn_repeatDownNodes_le rounds OracleProtocolSpec.done _ _
    (fun k => (((degreeLeftOf schedule k : ℝ≥0) / Fintype.card F128 : ℝ≥0) : ℝ≥0∞)) 0
    (fun k => (scheduledCodec bound (degreeLeftOf schedule k)).sum_challengeNodesOn_roundProtocolSpec_le _)
    (fun tail => by rcases tail with ⟨⟩; simp) path).trans_eq ?_
  simp [hLeft, nsmul_eq_mul]

/-- A vector sent as a single challenge contributes its error once. -/
private theorem coefficient_draw_error {C : Type} (error : ℝ≥0∞)
    (path : Path (OracleProtocolSpec.challenge C OracleProtocolSpec.done)) :
    ∑ _node ∈ challengeNodesOn oracleRoles
      (OracleProtocolSpec.challenge C OracleProtocolSpec.done) path, error = error := by
  obtain ⟨_, ⟨⟩⟩ := path
  rw [sum_challengeNodesOn_receiver (h := rfl), challengeNodesOn_pure, Finset.sum_empty, add_zero]

/-- The two vector draws and the cycle rounds contribute at most $(2+tD)/2^{128}$. -/
theorem pathErrorBound : ReduceCyclesPathErrorLe := by
  intro admitted O view shape path
  change ∑ node ∈ challengeNodesOn oracleRoles
      (FreeM.append (coefficientProtocolSpec shape) fun _ =>
        FreeM.append (hostProtocolSpec (nativeShape view shape) (familyShapes view shape))
          fun _ => OracleProtocolSpec.done) path, reduceCyclesRoundError view shape node ≤ _
  simp only [reduceCyclesRoundError, hostRbrError, sum_challengeNodesOn_combineDraw,
    Finset.sum_const_zero, add_zero]
  refine (add_le_add (coefficient_draw_error _ _).le (add_le_add (coefficient_draw_error _ _).le
    (scheduled_path_error_le _ _ (cycle_degree_schedule view shape) _))).trans_eq ?_
  have hCard : Fintype.card F128 = 2 ^ 128 := field_card_eq_two_pow_128
  rw [cycle_host_rounds, ENNReal.coe_div (by simp : (Fintype.card F128 : ℝ≥0) ≠ 0),
    ENNReal.coe_natCast, ENNReal.coe_natCast, hCard]
  push_cast
  simp only [div_eq_mul_inv]
  ring_nf

end BinaryJoltQed.Piop.Reduce.Cycles
