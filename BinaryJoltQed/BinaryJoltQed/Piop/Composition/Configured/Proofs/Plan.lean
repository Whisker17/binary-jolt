import BinaryJoltQed.Piop.Composition.Configured.Defs.Plan

/-!
# Admission facts for a configured plan with M records

Each lemma restates a `Composition.LivePlan` lemma for the configured plan.
The mask-3 proofs never use the mask. The same arguments therefore apply.

## Main results

* `LivePlan.admitted_plan` identifies the plan read from the header.
* `LivePlan.valid` gives the public layout conditions.
* `LivePlan.placement_admitted` shows that the packed M suffix fits the commitment.
-/

namespace BinaryJoltQed.Piop.Composition.Configured

open Integer Integer.Records Spec
open private acceptedPlan from BinaryJoltQed.Piop.Integer.Records.Proofs.Selected.Packing
open private canonical from BinaryJoltQed.Piop.Integer.Proofs.AdmittedPlacement
open private padding_of_ranks from BinaryJoltQed.Piop.Composition.Proofs.Front

variable {shape : Spec.Shape} {inst : Instance shape}

namespace LivePlan

variable (live : LivePlan inst)

-- CHECK: crates/binary-jolt-verifier/src/bitz/plan/mod.rs::plan_selected
/-- The plan read from the header is the one checked at admission.
This is `Composition.LivePlan.admitted_plan` for a configured plan.
`crates/binary-jolt-verifier/src/bitz/plan/mod.rs::plan_selected` -/
theorem admitted_plan :
    inst.admitted.bitzPlan.bind (arithmeticPlan inst.header.integerCapacity inst.header.integerCount) = some live.sparse := by
  rw [acceptedPlan inst, live.selected, Option.bind_some]
  exact live.recovered

/-- The recovered sparse plan uses the header counts and the selected exponent schedule.
`crates/binary-jolt-verifier/src/bitz/piop/layout.rs::IntegerLayout::bind_bigint_counts` -/
private theorem sparse_fields :
    live.sparse.layout.counts = (fun opcode => inst.header.integerCount opcode.index) ∧
      live.sparse.UsesPlan live.plan inst.header.integerCapacity inst.header.integerCount := by
  have checked := inst.admitted.bitzPlanValid
  rw [(acceptedFields inst).1, acceptedPlan inst, live.selected] at checked
  obtain ⟨sparse, recovered, _, counts, _, uses⟩ :=
    selected_sparse checked inst.header.integerCount (Spec.headerLive _ (Spec.headerEntries inst))
  obtain rfl := Option.some.inj (live.recovered.symm.trans recovered)
  exact ⟨counts, uses⟩

-- CHECK: crates/binary-jolt-verifier/src/bitz/piop/layout.rs::IntegerLayout
/-- The selected layout uses the header counts and the canonical class tiles.
A selected plan reserves M records. Admission therefore also fixes M as enabled.
This is `Composition.LivePlan.valid` for a configured plan.
`crates/binary-jolt-verifier/src/bitz/piop/layout.rs::IntegerLayout::bind_bigint_counts` -/
theorem valid : live.Valid := by
  have checked := inst.admitted.bitzPlanValid
  rw [(acceptedFields inst).1, acceptedPlan inst, live.selected] at checked
  obtain ⟨sparse, recovered, same, counts, _, _⟩ :=
    selected_sparse checked inst.header.integerCount (Spec.headerLive _ (Spec.headerEntries inst))
  obtain rfl := Option.some.inj (live.recovered.symm.trans recovered)
  have admitted := (admitted_sparse inst live.sparse live.admitted_plan).1
  refine ⟨live_configuration inst (recovered_reserved inst _ live.admitted_plan),
    fun op => congrFun counts op, counts.symm, ?_, (selected_lawful inst).1,
    admitted, canonical _ admitted, mLayout_residualBounded _ admitted⟩
  rw [same, BitzPlan.bound_capacities]
  exact funext fun op => congrFun (placementCapacity inst) (MOpcode.index op)

/-- The rank count recovers the descriptor even when padding leaves it unchanged. -/
private theorem reserved_fields (capacities : Fin Verifier.mClassCount → ℕ) (interleave : Bool)
    (chunks : ℕ) (padded : Bool) :
    let selected := reservedLayout capacities interleave chunks padded
    selected.pointerChunks = chunks ∧
      selected = reservedLayout capacities interleave chunks
        (decide ((∑ opcode, capacities opcode) ≠ selected.ranks)) ∧
      selected.inWord = (adviceLayout capacities interleave chunks).inWord := by
  let base := adviceLayout capacities interleave chunks
  have ranks : (∑ opcode, capacities opcode) = base.ranks := rfl
  rw [ranks]
  refine ⟨?_, padding_of_ranks base padded, ?_⟩ <;> cases padded <;> rfl

/-- The allocator fixes the pointer width, rank reservation and word format together. -/
private theorem reservation :
    ∃ interleave, live.integer.pointerChunks ∈ pointerFrontier shape.logT ∧
      live.integer = reservedLayout shape.placement.integerCapacity interleave
        live.integer.pointerChunks
        (decide ((∑ opcode, shape.placement.integerCapacity opcode) ≠ live.integer.ranks)) ∧
      live.integer.inWord = (adviceLayout shape.placement.integerCapacity interleave
        live.integer.pointerChunks).inWord := by
  have reserved := capacityReserved inst (recovered_reserved inst _ live.admitted_plan)
  obtain ⟨interleave, chunks, padded, allowed, chosen⟩ :=
    selected_parameters (shapeLayout inst).1 reserved
  have integer := Option.some.inj (live.placed.symm.trans chosen)
  obtain ⟨count, reserved, packed⟩ :=
    reserved_fields shape.placement.integerCapacity interleave chunks padded
  refine ⟨interleave, ?_⟩
  rw [integer, count]
  exact ⟨allowed, reserved, packed⟩

-- CHECK: crates/binary-jolt-arith/src/integer/placement.rs::RecordPlacement::with_live_counts
/-- The packed M suffix lies outside the trace and fits all active ranks.
This is `Composition.LivePlan.placement_admitted` for a configured plan.
`crates/binary-jolt-arith/src/integer/placement.rs::RecordPlacement::with_live_counts` -/
theorem placement_admitted : (live.packing live.valid).placement.Admitted := by
  let physical : PhysicalLayout inst :=
    ⟨publicRows inst, decide ((∑ opcode, shape.placement.integerCapacity opcode) ≠ live.integer.ranks),
      live.integer.inWord, live.integer.pointerChunks⟩
  let placement := physical.placement inst
  obtain ⟨header, placed, _⟩ := acceptedFields inst
  obtain ⟨interleave, allowed, reserved, packed⟩ := live.reservation
  have suffix : placement.UsesSuffix inst.admitted := by
    refine selected_suffix placement _ header.symm (capacities := shape.placement.integerCapacity)
      rfl (fun op => capacityBound inst op.index) (capacityFits inst)
      (capacityReserved inst (recovered_reserved inst _ live.admitted_plan)) allowed interleave ?_
      packed ?_
    · rw [placed, live.placed]
      exact congrArg some reserved
    · rw [placed]
      rfl
  refine (selected_checks placement inst.admitted (some live.sparse) ?_).1
  refine ⟨?_, header.symm, rfl, (selectedDimensions inst).1, (selectedDimensions inst).2,
    cast_heq _ _, congrArg Placement.logSheets placed.symm, suffix,
    funext (fun op => congrFun (placementCapacity inst) (MOpcode.index op)), ?_⟩
  · rw [placed, acceptedPlan inst, (baseFields inst).1]
    exact inst.accepted
  · rw [acceptedPlan inst, live.selected]
    exact ⟨live.sparse_fields.1, live.valid.reservation.symm, live.sparse_fields.2⟩

end LivePlan

end BinaryJoltQed.Piop.Composition.Configured
