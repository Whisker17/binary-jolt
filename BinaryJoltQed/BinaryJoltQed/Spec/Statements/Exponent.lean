import BinaryJoltQed.Spec.Defs.Plan

/-!
# The exponent schedule of an admitted plan

The planner prices each candidate with the integer protocol's exponent schedule. The
verifier and the ledger recover it from the levels of the selected plan.

## Main definitions

* `ExponentScheduleOfAdmission` states that the conversion preserves all levels and the prime rank.

## Main results

The proof is in `Spec/Proofs/Exponent.lean`.
-/

namespace BinaryJoltQed.Spec

open Verifier Piop.Integer

/-- Every plan admitted for nonempty M capacities gives an exponent schedule with exactly the
selected levels. The largest row exponent selects the same prime table as the plan. Admission
is needed because an arbitrary list of row exponents can violate the level transition.
`crates/binary-jolt-verifier/src/bitz/plan/geometry.rs::Levels::chain`,
`crates/binary-jolt-verifier/src/bitz/plan/schedule.rs::ScheduleRequest::select` -/
def ExponentScheduleOfAdmission : Prop :=
  ∀ (capacities : Fin mClassCount → ℕ) (plan : BitzPlan),
    bitzPlanAdmitted capacities (some plan) = true →
      ∃ schedule : ExponentSchedule plan.logBits,
        plan.toExponentSchedule = some schedule ∧ exponentLevels schedule = plan.levels ∧
          schedule.maxRowLog = plan.maxRows

end BinaryJoltQed.Spec
