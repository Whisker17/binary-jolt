import BinaryJoltQed.Piop.Composition.Defs.Front
import BinaryJoltQed.Piop.Integer.Bridge.Proofs.Arithmetic.Front
import BinaryJoltQed.Piop.Integer.Proofs.PrimePlan

/-!
# Recovering the arithmetic argument from the header

Admission selects the class layout, placement and prime source together.

## Main definitions

`LivePlan` and its two projections are in `Defs/Front.lean`.

## Main results

* `LivePlan.valid` and `LivePlan.placement_admitted` check the two views of the commitment.
* `interval_nonempty` supplies a prime for perfect completeness without a density estimate.
-/

namespace BinaryJoltQed.Piop.Composition

open Integer Integer.Records Spec
open private acceptedPlan from BinaryJoltQed.Piop.Integer.Records.Proofs.Selected.Packing
open private canonical from BinaryJoltQed.Piop.Integer.Proofs.AdmittedPlacement

variable {shape : Spec.Shape} {inst : Instance shape}

-- CHECK: crates/binary-jolt-verifier/src/bitz/plan/mod.rs::plan_selected
/-- A selected plan has both a physical table and a logical exponent schedule.
`crates/binary-jolt-verifier/src/bitz/piop/layout.rs::IntegerLayout::bind_bigint_counts` -/
theorem plan_recovered (inst : Instance shape) (plan : BitzPlan)
    (selected : shape.bitzPlan = some plan) :
    (∃ integer, shape.placement.integer = some integer) ∧
      ∃ sparse, arithmeticPlan inst.header.integerCapacity inst.header.integerCount plan = some sparse := by
  have valid := inst.admitted.bitzPlanValid
  rw [(acceptedFields inst).1, acceptedPlan inst, selected] at valid
  obtain ⟨sparse, recovered, _⟩ :=
    selected_sparse valid inst.header.integerCount (Spec.headerLive _ (Spec.headerEntries inst))
  have live := recovered_reserved inst sparse (by
    rw [acceptedPlan inst, selected, Option.bind_some]; exact recovered)
  obtain ⟨interleave, chunks, padded, _, placed⟩ :=
    selected_parameters (shapeLayout inst).1 (capacityReserved inst live)
  exact ⟨⟨_, placed⟩, sparse, recovered⟩

-- CHECK: crates/binary-jolt-verifier/src/bitz/plan/mod.rs::plan_selected
/-- The plan read from the header is the one checked at admission.
`crates/binary-jolt-verifier/src/bitz/plan/mod.rs::plan_selected` -/
theorem LivePlan.admitted_plan (live : LivePlan inst) :
    inst.admitted.bitzPlan.bind (arithmeticPlan inst.header.integerCapacity inst.header.integerCount) = some live.sparse := by
  rw [acceptedPlan inst, live.selected, Option.bind_some]
  exact live.recovered

-- CHECK: crates/binary-jolt-verifier/src/bitz/piop/layout.rs::IntegerLayout
/-- The selected layout uses the header counts and the canonical class tiles.
`crates/binary-jolt-verifier/src/bitz/piop/layout.rs::IntegerLayout::bind_bigint_counts` -/
theorem LivePlan.valid (live : LivePlan inst) : live.Valid := by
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

-- CHECK: crates/binary-jolt-arith/src/integer/advice.rs::AdviceLayout::padded
/-- Rounding the rank count leaves a power of two unchanged. The allocated count
therefore determines the descriptor even if both trials give the same result. -/
private theorem padding_of_ranks (base : IntegerPlacement) (padded : Bool) :
    let rounded := { base with ranks := 2 ^ Nat.clog 2 base.ranks }
    let selected := if padded then rounded else base
    selected = if decide (base.ranks ≠ selected.ranks) then rounded else base := by
  cases padded
  · simp
  · simp only [↓reduceIte, decide_eq_true_eq]
    split
    · rfl
    · rename_i equal
      rw [not_not] at equal
      change base.ranks = 2 ^ Nat.clog 2 base.ranks at equal
      rw [← equal]

set_option maxHeartbeats 500000 in
-- CHECK: crates/binary-jolt-arith/src/integer/placement.rs::RecordPlacement::with_live_counts
/-- The packed M suffix lies outside the trace and fits all live ranks.
`crates/binary-jolt-arith/src/integer/placement.rs::RecordPlacement::with_live_counts` -/
theorem LivePlan.placement_admitted (live : LivePlan inst) :
    (live.packing live.valid).placement.Admitted := by
  let physical : PhysicalLayout inst :=
    ⟨publicRows inst, decide ((∑ opcode, shape.placement.integerCapacity opcode) ≠ live.integer.ranks),
      live.integer.inWord, live.integer.pointerChunks⟩
  let placement := physical.placement inst
  have reserved := capacityReserved inst (recovered_reserved inst _ live.admitted_plan)
  obtain ⟨header, placed, _⟩ := acceptedFields inst
  obtain ⟨interleave, chunks, padded, allowed, chosen⟩ :=
    selected_parameters (shapeLayout inst).1 reserved
  have integer := Option.some.inj (live.placed.symm.trans chosen)
  have count : placement.pointerChunks = chunks := by
    change live.integer.pointerChunks = chunks
    rw [integer]
    cases padded <;> rfl
  have suffix : placement.UsesSuffix inst.admitted := by
    apply selected_suffix placement _ header.symm (capacities := shape.placement.integerCapacity)
      rfl (fun op => capacityBound inst op.index) (capacityFits inst) reserved
      (count.symm ▸ allowed) interleave
    · rw [placed, live.placed, count]
      change some live.integer = some (reservedLayout shape.placement.integerCapacity interleave chunks
        (decide ((∑ opcode, shape.placement.integerCapacity opcode) ≠ live.integer.ranks)))
      rw [integer]
      exact congrArg some (padding_of_ranks (adviceLayout shape.placement.integerCapacity interleave chunks)
        padded)
    · rw [count]
      change live.integer.inWord = (adviceLayout shape.placement.integerCapacity interleave chunks).inWord
      rw [integer]
      cases padded <;> rfl
    · rw [placed]; rfl
  have checked := inst.admitted.bitzPlanValid
  rw [header, acceptedPlan inst, live.selected] at checked
  obtain ⟨sparse, recovered, _, counts, _, uses⟩ :=
    selected_sparse checked inst.header.integerCount (Spec.headerLive _ (Spec.headerEntries inst))
  obtain rfl := Option.some.inj (live.recovered.symm.trans recovered)
  refine (selected_checks placement inst.admitted (some live.sparse) ?_).1
  refine ⟨?_, header.symm, rfl, (selectedDimensions inst).1, (selectedDimensions inst).2,
    cast_heq _ _, congrArg Placement.logSheets placed.symm, suffix,
    funext (fun op => congrFun (placementCapacity inst) (MOpcode.index op)), ?_⟩
  · rw [placed, acceptedPlan inst, (baseFields inst).1]
    exact inst.accepted
  · rw [acceptedPlan inst, live.selected]
    exact ⟨counts, live.valid.reservation.symm, uses⟩

-- CHECK: crates/binary-jolt-verifier/src/bitz/plan/prime.rs::ProthPrime::q0
/-- The fixed prime fits the residue carrier and exceeds every unsigned register word. -/
theorem fixed_bounds (rank : Fin 12) :
    2 ^ 64 < fixedPrimeAt rank ∧ fixedPrimeAt rank < 2 ^ 128 := by
  revert rank; decide

-- CHECK: crates/binary-jolt-verifier/src/bitz/plan/prime.rs::PrimeSource::choose
/-- The fixed Proth prime belongs to every interval at its rank. This one prime suffices
to define the ideal draw. -/
theorem interval_nonempty (rank : Fin 12) (choice : Fin 5) :
    1 ≤ ((Finset.Ico (modulusLowAt rank choice) (modulusHighAt rank)).filter Nat.Prime).card := by
  apply Finset.card_pos.mpr
  refine ⟨fixedPrimeAt rank, Finset.mem_filter.mpr ⟨Finset.mem_Ico.mpr ?_, prothPrimes_prime rank⟩⟩
  revert rank choice
  decide

end BinaryJoltQed.Piop.Composition
