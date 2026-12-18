import BinaryJoltQed.Piop.Integer.Records.Defs.Selected
import BinaryJoltQed.Spec.Proofs.Exponent

/-!
# The sparse plan of an admitted header

The price search stores only the selected levels and dimensions. The candidate that
attained this price supplies the layout, the schedule and the auxiliary capacity.

## Main definitions

* `arithmeticPlan` reads the selected exponent levels and bit positions.
* `SparsePlan.UsesPlan` compares the result with the admitted descriptor.

## Main results

* `selected_sparse` recovers the sparse plan at the counts of the header.
-/

namespace BinaryJoltQed.Piop.Integer.Records

open Spec

/-- Binding live counts preserves every opcode in the physical block order. In P1 this
includes one entry for each rank span. The shared layout keeps one entry per reserved class.
`crates/binary-jolt-verifier/src/bitz/piop/layout.rs::IntegerLayout::bind_bigint_counts` -/
theorem _root_.BinaryJoltQed.Spec.BitzPlan.bound_opcodes (plan : BitzPlan)
    (caps live : Fin Verifier.mClassCount → ℕ) :
    (plan.boundLayout caps live).blocks.map Block.opcode =
      (plan.toMLayout caps).blocks.map Block.opcode := by
  unfold BitzPlan.boundLayout BitzPlan.toMLayout
  cases plan.layout with
  | primary => simp only [p1Layout, List.map_map, Function.comp_def]
  | shared width =>
    let counts := fun op : MOpcode => live op.index
    let capacities := fun op : MOpcode => caps op.index
    let base : MLayout := ⟨counts, [], plan.logSlots, plan.logBits,
      .shared width (canonicalTiles counts), MOpcode.all.map capacities⟩
    have same : base.capacities = capacities := MLayout.capacity_map base capacities rfl
    change base.classBlocks.map Block.opcode = (liveBlocks capacities).map Block.opcode
    simp only [MLayout.classBlocks, same, liveBlocks, List.map_map, Function.comp_def]

/-- Each physical P1 block keeps the span's opcode, slot base and height. The live
prefix contributes only the ranks between the span's first rank and its upper bound.
`crates/binary-jolt-verifier/src/bitz/piop/layout.rs::IntegerLayout::bind_bigint_counts`,
`crates/binary-jolt-arith/src/family/capacity/slots.rs::SlotSpans::with_widen_mask` -/
theorem _root_.BinaryJoltQed.Spec.BitzPlan.bound_span (plan : BitzPlan)
    (caps live : Fin Verifier.mClassCount → ℕ) (primary : plan.layout = .primary) (i : ℕ) :
    let reserved := fun op : MOpcode => caps op.index
    let spans := (slotSpansWith reserved (optimalWidenMask reserved)).spans
    (plan.boundLayout caps live).blocks[i]? = spans[i]?.map fun span =>
      ⟨span.opcode, min (live span.opcode.index - span.firstRank) (2 ^ span.logHeight),
        span.logHeight, span.slotBase⟩ := by
  simp only [BitzPlan.boundLayout, primary, p1Layout, List.getElem?_map]

/-- Binding the live prefix preserves the defect bound used to price the prime schedule.
`crates/binary-jolt-verifier/src/bitz/plan/mod.rs::BitzPlan` and
`crates/binary-jolt-verifier/src/bitz/piop/layout.rs::IntegerLayout::bind_bigint_counts` -/
theorem _root_.BinaryJoltQed.Spec.BitzPlan.bound_logBound (plan : BitzPlan)
    (caps live : Fin Verifier.mClassCount → ℕ) :
    (plan.boundLayout caps live).logBound = (plan.toMLayout caps).logBound := by
  have same := congrArg (List.map defectBits) (plan.bound_opcodes caps live)
  simp only [List.map_map, Function.comp_def] at same
  rw [MLayout.logBound, MLayout.logBound, same]

/-- The verifier uses the planned equation width even if a whole class has no live records.
`crates/binary-jolt-verifier/src/bitz/piop/layout.rs::IntegerLayout::equation_slots` -/
theorem _root_.BinaryJoltQed.Spec.BitzPlan.bound_equationCount (plan : BitzPlan)
    (caps live : Fin Verifier.mClassCount → ℕ) :
    (plan.boundLayout caps live).equationCount = (plan.toMLayout caps).equationCount := by
  have same := congrArg (List.map fun op : MOpcode => op.integerClass.equations.length)
    (plan.bound_opcodes caps live)
  simp only [List.map_map, Function.comp_def] at same
  rw [MLayout.equationCount, MLayout.equationCount, same]

/-- A live count beyond its class capacity makes the layout uncovered. The verifier
reports this failure as `RecordCountBucket` before using the bound layout.
`crates/binary-jolt-verifier/src/bitz/piop/layout.rs::IntegerLayout::bind_bigint_counts`,
`crates/binary-jolt-verifier/src/bitz/prepared.rs::placed_layout` -/
theorem arithmeticPlan_uncovered {counts live : Fin Verifier.mClassCount → ℕ} (plan : BitzPlan)
    (i : Fin Verifier.mClassCount) (over : counts i < live i) :
    arithmeticPlan counts live plan = none := by
  have outside : ¬ ∀ j, live j ≤ counts j := fun h => (Nat.not_le_of_lt over) (h i)
  rw [arithmeticPlan, ite_eq_right outside]

/-- A recovered schedule binds a covered live prefix in every class.
`crates/binary-jolt-verifier/src/bitz/piop/layout.rs::IntegerLayout::bind_bigint_counts` -/
theorem arithmeticPlan_covered {counts live : Fin Verifier.mClassCount → ℕ} {plan : BitzPlan}
    {sparse : SparsePlan} (recovered : arithmeticPlan counts live plan = some sparse) :
    ∀ i, live i ≤ counts i := by
  intro i
  by_contra outside
  rw [arithmeticPlan_uncovered (counts := counts) (live := live) plan i
    (Nat.lt_of_not_ge outside)] at recovered
  cases recovered

-- CHECK: crates/binary-jolt-verifier/src/bitz/plan/mod.rs::plan_selected supplies the
-- schedule of the selected layout. `selected_packing` uses the admitted header's plan check.
/-- Both planner branches bind covered live counts and preserve the selected levels.
`crates/binary-jolt-verifier/src/bitz/plan/mod.rs::plan_selected` and
`crates/binary-jolt-verifier/src/bitz/piop/layout.rs::IntegerLayout::bind_bigint_counts` -/
theorem selected_sparse {counts : Fin Verifier.mClassCount → ℕ} {plan : BitzPlan}
    (valid : bitzPlanAdmitted counts (some plan)) (live : Fin Verifier.mClassCount → ℕ)
    (covered : ∀ i, live i ≤ counts i) :
    ∃ sparse : SparsePlan, arithmeticPlan counts live plan = some sparse ∧
      sparse.layout = plan.boundLayout counts live ∧ sparse.layout.counts = (fun op => live op.index) ∧
      sparse.rootCapacity = sparse.capacity ∧ sparse.UsesPlan plan counts live := by
  obtain ⟨schedule, recovered, levels, _⟩ := exponentSchedule_of_admission counts plan valid
  unfold arithmeticPlan
  rw [ite_eq_left covered, recovered, Option.map_some]
  refine ⟨_, rfl, rfl, ?_, rfl, ?_⟩
  · simp only [BitzPlan.boundLayout]
    cases plan.layout <;> rfl
  · rcases plan with ⟨kind, slots, bits, chain, rank, prime, reservation, rate⟩
    cases kind <;> exact ⟨rfl, rfl, rfl, rfl, levels.symm⟩

end BinaryJoltQed.Piop.Integer.Records
