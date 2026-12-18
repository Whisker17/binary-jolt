import BinaryJoltQed.Piop.Integer.Bridge.Defs.Arithmetic.Plan
import BinaryJoltQed.Piop.Integer.Records.Proofs.Admission.Plan
import BinaryJoltQed.Spec.Proofs.PublicRows

/-!
# The prime schedule of the selected arithmetic front

The verifier takes the row bound, the choice of prime source and the work
reservation from a single candidate on the published schedule frontier.

## Main definitions

* `PrimeAgreement` identifies the system, rank, interval and meter at entry.

## Main results

* `selected_prime` constructs the prime schedule for the front at the incoming cursor.
-/

namespace BinaryJoltQed.Piop.Integer.Bridge

open Records Spec
open private Candidate Candidate.plan priceSchedule bestSchedule Spec.choosePrime
  from BinaryJoltQed.Spec.Defs.Plan

-- CHECK: crates/binary-jolt-verifier/src/bitz/prime/mod.rs::verify_planned uses the
-- selected rank, prime and reservation. `selected_prime` recovers all three fields.
/-- The prime sampler uses the arithmetic front's defect bound and maximum row
exponent. The entry cursor determines the first charge to the sampler's meter.
`crates/binary-jolt-verifier/src/bitz/front.rs::verify_arithmetic` -/
def PrimeAgreement (stage : IntegerStage) (plan : Spec.BitzPlan)
    (cursor : LaneCursor) (schedule : PrimeSchedule) : Prop :=
  schedule.system = stage.plan.system ∧ stage.levels.maxRowLog = schedule.rowExponent ∧
  schedule.rank = plan.rank ∧ schedule.reservation = plan.reservation ∧
  schedule.entryCursor = cursor ∧
    (if schedule.UsesFixedPrime then Spec.BitzPrime.fixed else .sampled schedule.choice) =
      plan.prime

/-- Selection tests the defect width at the chosen rank and charges the fixed
reservation before allowing a schedule onto the frontier. -/
private def Priced (layout : MLayout) (plan : Spec.BitzPlan) : Prop :=
  plan.reservation ≤ workBudget ∧
    (plan.prime = .fixed ↔ layout.logBound < Nat.log 2 (fixedPrimeAt plan.rank))

/-- The grinding limits may reject a candidate but do not change its source.
The work search for the sampled interval has no effect on the fixed branch. -/
private theorem retained (fixed : Prop) [Decidable fixed] {interval : Fin 5}
    {allowed : Prop} [Decidable allowed] {prime : Spec.BitzPrime}
    (checked : (if allowed then some (if fixed then Spec.BitzPrime.fixed else .sampled interval)
      else none) = some prime) : prime = .fixed ↔ fixed := by
  split at checked
  · cases Option.some.inj checked
    by_cases useFixed : fixed <;> simp [useFixed]
  · contradiction

/-- The admissibility check never changes the selected prime. -/
private theorem prime_test {layout : MLayout} {rank : Fin 12} {prime : Spec.BitzPrime}
    (checked : Spec.choosePrime layout rank = some prime) :
    prime = .fixed ↔ layout.logBound < Nat.log 2 (fixedPrimeAt rank) := by
  -- Reduce the table lookup before taking the logarithm of the fixed prime.
  fin_cases rank
  all_goals exact retained _ checked

/-- The first element of the sorted frontier passed the table and work checks
before its cost was compared with those of the other candidates. -/
private theorem best_priced {kind : Spec.BitzLayout} {layout : MLayout} {plan : Spec.BitzPlan}
    (chosen : bestSchedule kind layout = some plan) :
    Priced layout plan ∧ plan.layout = kind ∧ plan.logSlots = layout.logSlots ∧
      plan.logBits = layout.logBits := by
  obtain ⟨candidate, head, rfl⟩ := Option.map_eq_some_iff.mp chosen
  have member := List.mem_mergeSort.mp (List.mem_of_head? head)
  obtain ⟨schedule, _, price⟩ := List.mem_filterMap.mp member
  unfold priceSchedule at price
  obtain ⟨_, _, table⟩ := Option.bind_eq_some_iff.mp price
  split at table <;> try contradiction
  simp only [Option.bind_eq_bind, Option.bind_eq_some_iff, Option.pure_def, Option.some.injEq]
    at table
  obtain ⟨_, prime, _, _, _, budget, rfl⟩ := table
  refine ⟨⟨?_, prime_test prime⟩, rfl, rfl, rfl⟩
  simp only [guard] at budget
  split at budget
  · rename_i fits
    exact Nat.le_of_add_right_le fits
  · contradiction

/-- The two layout branches pass their exact blocks and dimensions to the same
price search. Reconstructing the layout therefore preserves its defect bound. -/
private theorem selected_price {counts : Fin Verifier.mClassCount → ℕ} {plan : Spec.BitzPlan}
    (valid : Spec.bitzPlanAdmitted counts (some plan)) :
    Priced (plan.toMLayout counts) plan := by
  have selected : Spec.selectedPlan counts = some plan := of_decide_eq_true valid
  unfold Spec.selectedPlan at selected
  obtain ⟨_, _, choice⟩ := Option.bind_eq_some_iff.mp selected
  dsimp only at choice
  obtain ⟨_, _, choice⟩ := Option.bind_eq_some_iff.mp choice
  split at choice
  · rename_i primary chosen
    cases Option.some.inj choice
    obtain ⟨price, kind, slots, bits⟩ := best_priced chosen
    simp only [Spec.BitzPlan.toMLayout, kind, slots, bits]
    exact price
  · obtain ⟨_, _, shared⟩ := Option.bind_eq_some_iff.mp choice
    obtain ⟨price, kind, slots, bits⟩ := best_priced shared
    simp only [Spec.BitzPlan.toMLayout, kind, slots, bits]
    exact price

-- CHECK: crates/binary-jolt-verifier/src/bitz/plan/schedule.rs::ScheduleRequest::plan
-- chooses the least score on the published frontier. `selected_price` and `selected_rank`
-- recover the sampler inputs from this choice. `pinned_front` identifies the same levels.
/-- The selected arithmetic plan supplies a prime schedule at every entry cursor within the rate.
The sampled interval index has no effect when the verifier uses the fixed prime.
`crates/binary-jolt-verifier/src/bitz/plan/mod.rs::plan_selected` and
`crates/binary-jolt-verifier/src/bitz/piop/layout.rs::IntegerLayout::bind_bigint_counts` -/
theorem selected_prime {shape : Spec.Shape} (inst : Spec.Instance shape)
    (front : CommittedFront) (cursor : LaneCursor)
    (bounded : cursor.absorbed ≤ laneRate ∧ cursor.squeezed ≤ laneRate)
    (recovered : inst.admitted.bitzPlan.bind (arithmeticPlan inst.header.integerCapacity inst.header.integerCount) =
      some front.sparsePlan) :
    ∃ plan : Spec.BitzPlan, inst.admitted.bitzPlan = some plan ∧
      ∃ schedule : PrimeSchedule, PrimeAgreement front.stage plan cursor schedule := by
  obtain ⟨plan, chosen, layout⟩ := Option.bind_eq_some_iff.mp recovered
  have valid := inst.admitted.bitzPlanValid
  rw [(Spec.acceptedFields inst).1, chosen] at valid
  obtain ⟨sparse, retrieved, same, _⟩ :=
    selected_sparse valid inst.header.integerCount (Spec.headerLive _ (Spec.headerEntries inst))
  have eq := Option.some.inj (retrieved.symm.trans layout)
  subst sparse
  have price := selected_price valid
  have bound : front.sparsePlan.layout.logBound =
      (plan.toMLayout inst.header.integerCapacity).logBound := by
    rw [same, BitzPlan.bound_logBound]
  obtain ⟨budget, prime⟩ := price
  rw [← bound] at prime
  let interval := match plan.prime with
    | .fixed => (0 : Fin 5)
    | .sampled index => index
  let schedule : PrimeSchedule := ⟨front.stage.plan.system, plan.rank, interval,
    plan.reservation, budget, cursor, bounded⟩
  refine ⟨plan, chosen, schedule, rfl, Records.Admission.selected_rank valid layout,
    rfl, rfl, rfl, ?_⟩
  have fixed : schedule.UsesFixedPrime ↔ plan.prime = .fixed := prime.symm
  split
  · rename_i useFixed
    exact (fixed.mp useFixed).symm
  · rename_i sampled
    have present := fixed.not.mp sampled
    change Spec.BitzPrime.sampled interval = _
    unfold interval
    cases hp : plan.prime with
    | fixed => exact (present hp).elim
    | sampled index => rfl

end BinaryJoltQed.Piop.Integer.Bridge
