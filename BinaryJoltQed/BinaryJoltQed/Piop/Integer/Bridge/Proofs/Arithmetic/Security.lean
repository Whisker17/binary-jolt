import BinaryJoltQed.Piop.Integer.Bridge.Proofs.Arithmetic.Prime
import BinaryJoltQed.Piop.Integer.Proofs.PrimePlan

/-!
# Security of the selected arithmetic front

Admission supplies the level chain and prime schedule used by the verifier.
The bound on a fixed prime depends on the system's defect width. The bound on
a sampled modulus uses the maximum row exponent of this very chain.

## Main definitions

* `FrontSecurity` collects completeness and the two round-by-round guarantees.

## Main results

* `selected_security` supplies the guarantees at the entry cursor of the prime phase.
-/

namespace BinaryJoltQed.Piop.Integer.Bridge

open Interactive Interaction OracleComp

-- CHECK: crates/binary-jolt-verifier/src/bitz/front.rs::verify_arithmetic runs the
-- prime phase and the exponent checks on one plan. `selected_prime` recovers its rank.
/-- The three guarantees for the selected levels and prime source, with the same
external interval count bound as the scheduled verifier. The errors include the
modular prefix, the partials and every normalized endpoint.
`crates/binary-jolt-verifier/src/bitz/prime/mod.rs::verify_planned` -/
def FrontSecurity (stage : IntegerStage) (schedule : PrimeSchedule) : Prop :=
  ∀ hCount : PublishedPrimeCountBound,
    let source := schedule.source prothPrimes_prime hCount
    let spec := bitzFrontProtocolSpec source stage.plan.system
    let draw := Choreo.uniformDraw (configuredProtocolSpec stage.levels stage.sources spec)
    let error := configuredError stage.levels stage.sources spec
      (bitzFrontRoundError source stage.plan.system)
    (Choreo.oracleReduction (stage.bitzFront source)).completeness
      (.ofStateless ⟨draw⟩)
      {input | input.1 ∈ stage.inputLanguage} {output | output.1 ∈ stage.outputLanguage}
      (primeAbortProbability source) ∧
    (Choreo.oracleVerifier (stage.bitzFront source)).rbrSoundness
      stage.inputLanguage stage.outputLanguage error ∧
    (Choreo.oracleVerifier (stage.bitzFront source)).rbrKnowledgeSoundness
      (fun input (_ : Unit) => input ∈ stage.inputLanguage)
      (fun _ _ output (_ : Unit) => output ∈ stage.outputLanguage)
      error

-- CHECK: crates/binary-jolt-verifier/src/bitz/front.rs::verify_arithmetic uses the
-- cursor at entry. `selected_prime` supplies the system, row exponent and work budget.
/-- The verifier's selected schedule suffices for the configured front's security.
No comparison with level chains outside the published frontier is needed.
`crates/binary-jolt-verifier/src/bitz/plan/mod.rs::plan_selected` and
`crates/binary-jolt-verifier/src/bitz/piop/layout.rs::IntegerLayout::bind_bigint_counts` -/
theorem selected_security {shape : Spec.Shape} (inst : Spec.Instance shape)
    (front : CommittedFront) (cursor : LaneCursor)
    (bounded : cursor.absorbed ≤ laneRate ∧ cursor.squeezed ≤ laneRate)
    (recovered : inst.admitted.bitzPlan.bind (Records.arithmeticPlan inst.header.integerCapacity inst.header.integerCount) =
      some front.sparsePlan) :
    ∃ plan : Spec.BitzPlan, inst.admitted.bitzPlan = some plan ∧
      ∃ schedule : PrimeSchedule, PrimeAgreement front.stage plan cursor schedule ∧
        FrontSecurity front.stage schedule := by
  obtain ⟨plan, selected, schedule, agreement⟩ := selected_prime inst front cursor bounded recovered
  refine ⟨plan, selected, schedule, agreement, ?_⟩
  intro hCount
  exact ⟨primeScheduleFront_complete front.stage schedule prothPrimes_prime hCount agreement.2.1,
    primeScheduleFront_round_by_round_sound front.stage schedule prothPrimes_prime hCount agreement.1,
    primeScheduleFront_knowledge_sound front.stage schedule prothPrimes_prime hCount agreement.1⟩

end BinaryJoltQed.Piop.Integer.Bridge
