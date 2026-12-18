import BinaryJoltQed.Piop.Integer.Records.Proofs.Admission.Auxiliary
import BinaryJoltQed.Piop.Integer.Records.Proofs.Admission.Sorting
import BinaryJoltQed.Piop.Integer.Records.Proofs.Layout.Geometry
import BinaryJoltQed.Piop.Integer.Records.Proofs.Selected.Plan
import BinaryJoltQed.Piop.Integer.Records.Proofs.Selected.Suffix

/-!
# Sparse admission for the selected arithmetic plan

The verifier plans from the declared M capacities. The primary branch uses the P1 layout of
the capacities, and the shared branch packs the capacities into dyadic tiles and checks the
width of its low record address. Both recover the same exponent rows that determined the
prime-table index.

## Main definitions

* `SparsePlan.Admitted` checks the record layout and auxiliary table intervals.
* `arithmeticPlan` reads the selected layout and the exponent wire from the header.

## Main results

* `admitted_sparse` discharges the sparse checks for the plan recovered by admission.
-/

namespace BinaryJoltQed.Piop.Integer.Records

open Spec
open private Candidate Candidate.plan priceSchedule bestSchedule
  from BinaryJoltQed.Spec.Defs.Plan
open private exponents from BinaryJoltQed.Piop.Integer.Records.Proofs.Selected.Suffix

namespace Admission

/-- The frontier search preserves the dimensions and layout of the priced candidate.
`crates/binary-jolt-verifier/src/bitz/plan/schedule.rs::ScheduleRequest::plan` -/
private theorem dimensions {kind : BitzLayout} {layout : MLayout} {plan : BitzPlan}
    (selected : bestSchedule kind layout = some plan) :
    plan.layout = kind ∧ plan.logSlots = layout.logSlots ∧ plan.logBits = layout.logBits := by
  obtain ⟨candidate, first, rfl⟩ := Option.map_eq_some_iff.mp selected
  obtain ⟨_, _, price⟩ :=
    List.mem_filterMap.mp (List.mem_mergeSort.mp (List.mem_of_head? first))
  unfold priceSchedule at price
  obtain ⟨_, _, table⟩ := Option.bind_eq_some_iff.mp price
  split at table <;> try contradiction
  simp only [Option.bind_eq_bind, Option.bind_eq_some_iff, Option.pure_def, Option.some.injEq]
    at table
  obtain ⟨_, _, _, _, _, _, rfl⟩ := table
  exact ⟨rfl, rfl, rfl⟩

/-- Filtering absent classes preserves the total reserved capacity.
`crates/binary-jolt-verifier/src/bitz/plan/mod.rs::plan_shared` -/
private theorem live_sum (counts : MOpcode → ℕ) :
    ((liveBlocks counts).map Block.records).sum = (MOpcode.all.map counts).sum := by
  simp only [liveBlocks, List.map_map, Function.comp_def]
  generalize MOpcode.all = ops
  induction ops with
  | nil => rfl
  | cons op ops ih =>
    by_cases active : counts op = 0 <;> simp [active] at ih ⊢ <;> exact ih

/-- The shared planner assigns consecutive offsets in decreasing dyadic tile order. -/
private theorem shared_tiles (counts : Fin Verifier.mClassCount → ℕ) :
    mTiles counts = canonicalTiles (fun op => counts op.index) := by
  unfold mTiles canonicalTiles
  simp only [exponents]
  exact place_tiles _

/-- The sparse table checks that depend only on the logical layout. -/
private def Fits (layout : MLayout) : Prop :=
  layout.Admitted ∧ layout.logBits ≤ 36 ∧
  match layout.placement with
  | .perClass _ => True
  | .shared width _ => layout.logSlots ≤ 28 ∧ min 12 layout.logBits - width ≤ 5

-- CHECK: crates/binary-jolt-verifier/src/bitz/plan/mod.rs::plan_selected tries the
-- P1 plan before plan_shared. `admitted_sparse` reads the capacities from the header.
/-- The successful branch of the price search supplies every logical layout check.
`crates/binary-jolt-verifier/src/bitz/plan/mod.rs::plan_selected` -/
private theorem selected_layout {counts : Fin Verifier.mClassCount → ℕ} {plan : BitzPlan}
    (selected : selectedPlan counts = some plan) (bounded : ∀ index, counts index < 2 ^ 32)
    {live : Fin Verifier.mClassCount → ℕ} (fits : ∀ i, live i ≤ counts i) :
    Fits (plan.boundLayout counts live) := by
  let caps := fun op : MOpcode => counts op.index
  let used := fun op : MOpcode => live op.index
  unfold selectedPlan at selected
  obtain ⟨_, nonempty, choice⟩ := Option.bind_eq_some_iff.mp selected
  have active : ∃ op : MOpcode, counts op.index ≠ 0 := by
    by_contra! empty
    simp [guard, liveBlocks, empty] at nonempty
  obtain ⟨_, limit, choice⟩ := Option.bind_eq_some_iff.mp choice
  have small : (p1Layout caps caps (optimalWidenMask caps)).logBits ≤ 36 := by
    simp only [guard] at limit
    split at limit <;> first | assumption | contradiction
  have within : ∀ op, used op ≤ caps op := fun op => fits op.index
  have bound : ∀ op, caps op < 2 ^ 32 := fun op => bounded op.index
  dsimp only at choice
  split at choice
  · rename_i preferred chosen
    cases Option.some.inj choice
    obtain ⟨kind, slots, bits⟩ := dimensions chosen
    simp only [BitzPlan.boundLayout, kind, slots, bits]
    let primary := p1Layout caps used (optimalWidenMask caps)
    change Fits primary
    have capacity : primary.capacities = caps := MLayout.capacity_map _ _ rfl
    refine ⟨⟨small.trans (by decide : 36 ≤ maxLogBits), ?_, ?_⟩, small, trivial⟩
    · rw [capacity]
      exact ⟨active, bound, within⟩
    · rw [capacity]
      exact ⟨optimalWidenMask caps, rfl, rfl⟩
  · obtain ⟨_, limits, retained⟩ := Option.bind_eq_some_iff.mp choice
    obtain ⟨kind, slots, bits⟩ := dimensions retained
    let reserved := liveBlocks caps
    let width := Nat.clog 2 ((reserved.map fun b => b.opcode.integerClass.logicalBits).foldr max 0)
    let height := Nat.clog 2 (reserved.map Block.records).sum
    have ok : 0 < (reserved.map Block.records).sum ∧ height ≤ 28 ∧
        height + width ≤ 36 ∧ min 12 (height + width) - width ≤ 5 := by
      simp only [guard] at limits
      split at limits <;> first | assumption | contradiction
    let base : MLayout := ⟨used, [], height, height + width,
      .shared width (canonicalTiles used), MOpcode.all.map caps⟩
    let shared := {base with blocks := base.classBlocks}
    have capacity : shared.capacities = caps := MLayout.capacity_map _ _ rfl
    have count : height = Nat.clog 2 (MOpcode.all.map caps).sum := by
      unfold height reserved
      rw [live_sum]
    have tiles : TilesAdmitted used height (canonicalTiles used) := by
      refine ⟨fun op => (within op).trans_lt (bound op), ok.2.1.trans (by decide), ?_, rfl⟩
      rw [count]
      exact (List.sum_le_sum (l := MOpcode.all) (f := used) (g := caps) fun op _ =>
        within op).trans (Nat.le_pow_clog (by decide) _)
    have widths : shared.blocks.map Block.opcode = reserved.map Block.opcode := by
      change shared.classBlocks.map Block.opcode = _
      simp only [MLayout.classBlocks, capacity, reserved, liveBlocks, List.map_map, Function.comp_def]
    simp only [BitzPlan.boundLayout, kind, slots, bits]
    change Fits shared
    refine ⟨⟨ok.2.2.1.trans (by decide : 36 ≤ maxLogBits), ?_, ?_⟩, ok.2.2.1,
      ok.2.1, ok.2.2.2⟩
    · rw [capacity]
      exact ⟨active, bound, within⟩
    · refine ⟨rfl, ?_, ?_, rfl, tiles⟩
      · rw [capacity]
        exact count
      · have same := congrArg (List.map fun op : MOpcode => op.integerClass.logicalBits) widths
        simp only [List.map_map, Function.comp_def] at same
        rw [same]

/-- The maximum row exponent is one more than the index in a twelve-entry table.
`crates/binary-jolt-verifier/src/bitz/plan/mod.rs::plan_selected` -/
theorem selected_rank {counts : Fin Verifier.mClassCount → ℕ} {plan : BitzPlan}
    (valid : bitzPlanAdmitted counts (some plan))
    {live : Fin Verifier.mClassCount → ℕ}
    {sparse : SparsePlan} (recovered : arithmeticPlan counts live plan = some sparse) :
    sparse.schedule.maxRowLog = plan.maxRows := by
  obtain ⟨schedule, checked, _, rank⟩ := exponentSchedule_of_admission counts plan valid
  have covered := arithmeticPlan_covered recovered
  rw [arithmeticPlan, ite_eq_left covered] at recovered
  rw [checked, Option.map_some] at recovered
  cases Option.some.inj recovered
  rcases plan with ⟨kind, slots, bits, chain, index, prime, reservation, rate⟩
  cases kind <;> exact rank

end Admission

-- CHECK: crates/binary-jolt-verifier/src/bitz/prepared.rs::ArithmeticShape::from_schedule
-- builds the sparse and auxiliary geometry from the pinned plan. `selected_packing`
-- recovers the live plan and `sparse_geometry` checks each aligned partial table.
/-- The arithmetic plan of an admitted instance with M capacity passes sparse admission.
The lookup fixes the plan, including its auxiliary capacity, without any further
choice of schedule, layout or committed table.
`crates/binary-jolt-verifier/src/bitz/plan/mod.rs::plan_selected` -/
theorem admitted_sparse {shape : Spec.Shape} (inst : Spec.Instance shape) (sparse : SparsePlan)
    (recovered : inst.admitted.bitzPlan.bind (arithmeticPlan inst.header.integerCapacity inst.header.integerCount) =
      some sparse) : sparse.Admitted := by
  obtain ⟨plan, present, schedule⟩ := Option.bind_eq_some_iff.mp recovered
  have valid := inst.admitted.bitzPlanValid
  rw [(acceptedFields inst).1, present] at valid
  have bounded (index : Fin Verifier.mClassCount) : inst.header.integerCapacity index < 2 ^ 32 := by
    have checked := (Bool.and_eq_true_iff.mp (headerEntries inst)).1
    unfold Header.integerCapacity Full.RecordEntries.capacityOf Full.RecordEntries.get
    cases found : inst.header.records.find? (·.type == .m index) with
    | none => decide
    | some entry =>
      have valid := List.all_eq_true.mp checked entry (List.mem_of_find?_eq_some found)
      simp only [Full.RecordEntry.valid, Bool.and_eq_true, decide_eq_true_eq] at valid
      exact valid.1.2
  obtain ⟨other, same, layout, _, capacity, _⟩ :=
    selected_sparse valid inst.header.integerCount (Spec.headerLive _ (Spec.headerEntries inst))
  have eq := Option.some.inj (same.symm.trans schedule)
  subst other
  have fits := Admission.selected_layout (of_decide_eq_true valid) bounded (headerLive _ (headerEntries inst))
  rw [← layout] at fits
  refine sparse_geometry sparse fits.1 fits.2.2 fits.2.1 ?_ capacity
  rw [Admission.selected_rank valid schedule]
  exact plan.rank.isLt

-- CHECK: crates/binary-jolt-verifier/src/bitz/plan/mod.rs::plan_selected omits the
-- arithmetic plan when no M capacity is declared. A positive capacity may have no live record.
/-- A recovered arithmetic plan certifies a positive M capacity in the admitted header.
`crates/binary-jolt-verifier/src/bitz/plan/mod.rs::plan_selected` -/
theorem recovered_reserved {shape : Spec.Shape} (inst : Spec.Instance shape) (sparse : SparsePlan)
    (recovered : inst.admitted.bitzPlan.bind (arithmeticPlan inst.header.integerCapacity inst.header.integerCount) =
      some sparse) : (∑ op, inst.header.integerCapacity op) ≠ 0 := by
  obtain ⟨plan, present, schedule⟩ := Option.bind_eq_some_iff.mp recovered
  have valid := inst.admitted.bitzPlanValid
  rw [(acceptedFields inst).1, present] at valid
  obtain ⟨other, same, layout, _⟩ :=
    selected_sparse valid inst.header.integerCount (Spec.headerLive _ (Spec.headerEntries inst))
  have eq := Option.some.inj (same.symm.trans schedule)
  subst other
  obtain ⟨op, pos⟩ := (admitted_sparse inst sparse recovered).1.2.1.1
  rw [layout, BitzPlan.bound_capacities] at pos
  exact (Nat.lt_of_lt_of_le (Nat.pos_of_ne_zero pos)
    (Finset.single_le_sum (f := inst.header.integerCapacity) (fun _ _ => Nat.zero_le _)
      (Finset.mem_univ op.index))).ne'

end BinaryJoltQed.Piop.Integer.Records
