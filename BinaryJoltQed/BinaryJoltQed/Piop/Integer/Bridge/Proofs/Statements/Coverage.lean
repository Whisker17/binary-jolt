import BinaryJoltQed.Piop.Integer.Bridge.Defs.Coverage.Sum
import BinaryJoltQed.Piop.Integer.Bridge.Proofs.Statements

/-!
# Statements about the epoch-1 output of coverage registration

Coverage registration keeps its protocol and its errors in epoch 1, and promises only that the
gather values sum to the gathers' weighted claims. The sum of the gather discrepancies is the
registered claims' discrepancies combined with the fresh coefficients
(`coverageResidual_gatherValue`). A false endpoint leaves a nonzero discrepancy vector. Failed
membership does too, except when the membership point is a root of the membership error, an event
of probability at most $m/q$. Outside that event a false claim survives the coefficient draw with
probability at most $1/q$, as before.

## Main statements

* `coverageOutput_subset_sum`: the per-source output implies the summed output.
* `coverageResidual_gatherValue`: the residual of the registered gathers is one linear
  combination of the registered claims' discrepancies.
* `coverageSum_complete`, `coverageSum_round_by_round_sound`, `coverageSum_knowledge_sound`:
  the security of coverage registration with the summed output and the errors
  `coverageRbrError`.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Integer.Bridge

open scoped ENNReal
open Interactive Interaction OracleComp Verifier.Transcript
open private registrationError gather_error membership_error_bound from
  BinaryJoltQed.Piop.Integer.Bridge.Proofs.Statements

variable {O : OracleBundle}

/-- Every per-source true output is a summed true output. -/
theorem coverageOutput_subset_sum (view : BridgeView O) :
    coverageOutputLanguage view ⊆ coverageSumLanguage view := by
  intro output h
  exact Finset.sum_eq_zero fun source _ => sub_eq_zero.mpr (h source)

/-- **The coverage residual is one combination of the claims' discrepancies.** For the gathers
that registration computes, the sum over sources of the gather value minus the gather's weighted
claim is $\sum_e c_e\,(v_e - \langle \omega_e, V_{j(e)} \rangle)$ over the registered claims. -/
theorem coverageResidual_gatherValue (view : BridgeView O) (data : O.Data)
    (values : Fin view.registration.endpointCount → F128) (point : Fin view.logRecords → F128)
    (coefficients : Fin (view.registration.endpointCount + 2) → F128) :
    coverageResidual view
        ⟨point, coefficients, gatherValue view.registration view.live point coefficients values⟩
        data =
      ∑ claim, coefficients claim *
        (registeredValue view.registration view.live point values claim -
          virtualClaim (registeredWeight view.registration view.live point claim)
            (view.virtualSource (registeredSource view.registration claim) data)) := by
  simp only [coverageResidual, gather_error, dotProduct]
  rw [Finset.sum_comm]
  refine Finset.sum_congr rfl fun claim _ => ?_
  rw [← Finset.mul_sum]
  simp [registrationError]

/-- **Completeness of coverage registration with the summed output**, with error `0` for every
challenge oracle. -/
theorem coverageSum_complete (view : BridgeView O)
    (oracle : StatefulOracle unifSpec
      (challengeSpec oracleRoles
        (coverageProtocolSpec view.logRecords view.registration.endpointCount))) :
    (Choreo.oracleReduction (coverageProtocol view)).completeness oracle
      {pair | pair.1 ∈ coverageInputLanguage view}
      {pair | pair.1 ∈ coverageSumLanguage view} 0 := by
  intro input witness h
  refine (coverage_complete view oracle input witness h).trans (MeasureTheory.measure_mono ?_)
  rintro obs ⟨output, accepted, agreed, w, hw, hout⟩
  exact ⟨output, accepted, agreed, w, hw, coverageOutput_subset_sum view hout⟩

/-- **Round-by-round soundness of coverage registration with the summed output.** The errors are
those of the per-source output: $m/q$ for the membership point and $1/q$ for the coefficients.
A false endpoint leaves a nonzero discrepancy vector. Failed membership need not: with $m = 1$,
an error at record 1 vanishes at $\tau = 0$. The $m/q$ allowance covers the membership points at
which the error vanishes, and outside that event the vector is nonzero. A nonzero vector's
combination with the uniform coefficients vanishes with probability at most $1/q$. -/
theorem coverageSum_round_by_round_sound (view : BridgeView O) :
    (Choreo.oracleVerifier (coverageProtocol view)).rbrSoundness
      (coverageInputLanguage view) (coverageSumLanguage view)
      (coverageRbrError view.logRecords view.registration.endpointCount) := by
  refine RBRSoundnessTree.oracleVerifier_rbrSoundnessUsing _ _ _ _ _ fun ⟨values, data⟩ hfalse => ?_
  refine .oracleChallenge (fun p => registrationError view data values p = 0)
    (fun _ => membership_error_bound view data values hfalse) fun p => ?_
  refine .oracleChallenge (C := Fin (view.registration.endpointCount + 2) → F128)
    (rest := OracleProtocolSpec.done) (fun c => c ⬝ᵥ registrationError view data values p = 0)
    (fun hne => ?_) fun c => ?_
  · have bound := CoreDefinitions.prob_dotProduct_independentGenerator_eq_zero _ hne
    rw [one_div] at bound
    exact bound.le
  · refine .done fun hbad hacc => hbad ?_
    have hout := ((Choreo.oracleVerifier_validAcceptance_iff (coverageProtocol view)
      values data _ _).mp hacc).2
    change coverageResidual view
      ⟨p, c, gatherValue view.registration view.live p c values⟩ data = 0 at hout
    rw [coverageResidual_gatherValue] at hout
    exact hout

/-- **Round-by-round knowledge soundness of coverage registration with the summed output**, with
empty witnesses and the errors of `coverageSum_round_by_round_sound`. -/
theorem coverageSum_knowledge_sound (view : BridgeView O) :
    (Choreo.oracleVerifier (coverageProtocol view)).rbrKnowledgeSoundness
      (fun input (_ : Unit) => input ∈ coverageInputLanguage view)
      (fun _ _ output (_ : Unit) => output ∈ coverageSumLanguage view)
      (coverageRbrError view.logRecords view.registration.endpointCount) := by
  exact Choreo.rbrKnowledgeSoundnessUsing_of_rbrSoundnessUsing
    (coverageSum_round_by_round_sound view)

end BinaryJoltQed.Piop.Integer.Bridge
