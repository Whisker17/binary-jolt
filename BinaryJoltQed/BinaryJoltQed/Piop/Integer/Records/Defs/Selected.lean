import BinaryJoltQed.Piop.Integer.Records.Defs.Protocol
import BinaryJoltQed.Spec.Defs.Machine

/-!
# The physical layout of an admitted M front

The header fixes the class populations. The allocator chooses a pointer width and
decides whether wide records interleave both halves in one word and whether to pad the ranks.

## Main definitions

* `arithmeticPlan` reads the layout and schedule stored in the BitZ plan.
* `PhysicalLayout.placement` takes the M suffix of the selected rectangles.
* `PhysicalLayout.front` keeps the same placement when appending the sparse checks.

## Main results

`selected_packing` constructs the layout and the sparse plan from the admitted instance.
-/

namespace BinaryJoltQed.Piop.Integer.Records

open Protocol.Tables

/-- Binding the live counts preserves every class capacity, including a zero-live class.
`crates/binary-jolt-verifier/src/bitz/piop/layout.rs::IntegerLayout::class_capacity` -/
theorem _root_.BinaryJoltQed.Spec.BitzPlan.bound_capacities (plan : Spec.BitzPlan)
    (caps live : Fin Verifier.mClassCount → ℕ) :
    (plan.boundLayout caps live).capacities = fun op => caps op.index := by
  apply MLayout.capacity_map
  unfold Spec.BitzPlan.boundLayout
  cases plan.layout <;> rfl

-- CHECK: crates/binary-jolt-verifier/src/bitz/plan/mod.rs::plan_selected fixes both
-- the layout and the exponent schedule. `selected_sparse` proves that recovery succeeds.
/-- Reject any class whose live count exceeds its capacity. Otherwise bind the live
counts to the selected geometry and recover the schedule and auxiliary capacity.
`crates/binary-jolt-verifier/src/bitz/piop/layout.rs::IntegerLayout::bind_bigint_counts`,
`crates/binary-jolt-verifier/src/bitz/prepared.rs::placed_layout`,
`crates/binary-jolt-verifier/src/bitz/plan/geometry.rs::aux_log_capacity` -/
def arithmeticPlan (counts live : Fin Verifier.mClassCount → ℕ) (plan : Spec.BitzPlan) :
    Option SparsePlan :=
  letI : Decidable (∀ i, live i ≤ counts i) :=
    decidable_of_iff ((List.finRange Verifier.mClassCount).all
      (fun i => decide (live i ≤ counts i)) = true) (by simp)
  if ∀ i, live i ≤ counts i then
    plan.toExponentSchedule.map fun schedule =>
      let layout := plan.boundLayout counts live
      have dimension : plan.logBits = layout.logBits := by
        simp only [layout, Spec.BitzPlan.boundLayout]
        cases plan.layout <;> rfl
      let sparse : SparsePlan := ⟨layout, dimension ▸ schedule, none⟩
      { sparse with rootCapacity := sparse.capacity }
  else none

variable {shape : Spec.Shape} (inst : Spec.Instance shape)

-- CHECK: crates/binary-jolt-arith/src/integer/advice.rs::AdviceLayout::padded preserves
-- the format chosen for the shared words. `selected_parameters` recovers both choices.
/-- The choices made by the allocator and the public rows at the selected widths. -/
structure PhysicalLayout where
  /-- The native table with the address chunks of the joint placement. -/
  rows : PublicRows (logKRam inst.admitted.widths) (logKBytecode inst.admitted.widths)
  /-- The allocator may round the reserved ranks up to the next power of two. -/
  padded : Bool
  /-- The two word halves may share one word instead of using a separate upper segment. -/
  interleaved : Bool
  /-- Number of digits per pointer. -/
  chunks : ℕ

-- CHECK: crates/binary-jolt-arith/src/integer/placement.rs::RecordPlacement::m_rects
-- skips the preceding families. `selected_suffix` identifies the remaining rectangles.
/-- The physical capacity is the placement's reserved record count of each opcode, before
padding. It may exceed the header's active count.
`crates/binary-jolt-arith/src/integer/placement.rs::RecordPlacement::capacities` -/
def PhysicalLayout.placement (layout : PhysicalLayout inst) : RecordPlacement where
  registration := shape.registration
  logT := shape.logT
  header := inst.header
  widths := inst.admitted.widths
  publicRows := layout.rows
  logSheets := shape.placement.logSheets
  capacity := inst.witnessGeometry.integerCapacity
  padded := layout.padded
  interleaved := layout.interleaved
  pointerChunks := layout.chunks
  rectangles := shape.placement.rects.drop
    (Spec.StraddleFamily.all.flatMap inst.header.straddlePrefix).length

-- CHECK: crates/binary-jolt-verifier/src/bitz/bridge/coverage.rs::RegisteredCoverage::register
-- takes the sparse claims of this placement. `selected_packing` supplies the plan.
/-- Earlier stage identities are carried on the same witness. -/
def PhysicalLayout.front (layout : PhysicalLayout inst) (sparse : SparsePlan) (Rest : Type)
    (carried : Rest → Spec.Instance.Sheets shape → (ℕ → Bool) → Prop) : SparseFront :=
  ⟨layout.placement inst, inst.admitted, some sparse, Rest, carried⟩

end BinaryJoltQed.Piop.Integer.Records
