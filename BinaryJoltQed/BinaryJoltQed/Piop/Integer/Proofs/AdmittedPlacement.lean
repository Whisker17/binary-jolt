import BinaryJoltQed.Piop.Integer.Records.Proofs.Admission.Plan
import BinaryJoltQed.Piop.Integer.Proofs.PlacementBridge
import BinaryJoltQed.Piop.Integer.Records.Proofs.Layout
import BinaryJoltQed.Piop.Integer.Records.Proofs.Selected.Packing

/-!
# Packing the integer bridge after admission

The selected program reads the original witness for every auxiliary payload. The
logical layout check is independent of the choice of physical rectangles.

## Main definitions

* `arithmeticPlan` recovers the logical layout and schedule.
* `PhysicalLayout.placement` supplies the corresponding rank and rectangle addresses.

## Main results

* `admittedPlacement_bridge` supplies the physical writer and the prepared program.
* `admitted_front` instantiates both readers on the admitted arithmetic plan.
-/

namespace BinaryJoltQed.Piop.Integer

open Interactive Records
open private rank_record rank_none from BinaryJoltQed.Piop.Integer.Records.Proofs.Bridge

/-- The shared layout uses the same tile order as the configured rank decoder.
`crates/binary-jolt-verifier/src/bitz/piop/layout.rs::IntegerLayout::from_shared` -/
private theorem canonical (layout : MLayout) (valid : layout.Admitted)
    (width : ℕ) (tiles : List SharedTile) (shared : layout.placement = .shared width tiles) :
    tiles = recordTiles layout.counts := by
  have checks := valid.2.2
  rw [shared] at checks
  have allocation : TilesAdmitted layout.counts layout.logSlots tiles := checks.2.2.2.2
  exact allocation.2.2.2.trans (canonicalTiles_eq_recordTiles _ allocation.1)

/-- Extending the advice word to a full register preserves its original width bound. -/
private theorem advice_limit (op : MOpcode) (word : BitVec op.width) :
    (word.setWidth 64).toNat < 2 ^ op.width := by
  rw [BitVec.toNat_setWidth]
  exact lt_of_le_of_lt (Nat.mod_le _ _) word.isLt

set_option maxHeartbeats 600000 in
-- CHECK: crates/binary-jolt-prover/src/bitz/placement.rs::write_blocks takes the selected
-- rectangles. `selected_packing` and `selected_program` construct both inputs of
-- `honestPlacement_packedBridge` independently of any reported values.
/-- The selected ranks and the configured projection share the public rows and the census.
`crates/binary-jolt-verifier/src/bitz/bridge/coverage.rs::RegisteredCoverage::register` -/
theorem admittedPlacement_bridge : AdmittedPlacementBridge := by
  intro shape inst live
  obtain ⟨layout, sparse, recovered, _, counts, selected, admitted, preservesPrefix, front⟩ :=
    selected_packing inst live
  let p := layout.placement inst
  have binding := (selected_checks p inst.admitted (some sparse) selected).2.2.2
  have reserved : 0 < p.ranks := by
    have total := census_sum p (capacities := shape.placement.integerCapacity) rfl
    rw [RecordPlacement.ranks, total]
    split
    · exact Nat.two_pow_pos _
    · exact Nat.pos_of_ne_zero (Spec.capacityReserved inst live)
  have physical (bundle : OracleBundle) (read : bundle.Data → p.Witness) :
      ∃ (program : BridgeProgram p bundle) (view : Bridge.BridgeView bundle),
        program.straddles = inst.decodeStraddle ∘ read ∧ program.Matches view ∧
        p.SameCommitment read view ∧ p.ReadsDigits read view := by
    obtain ⟨program, straddles, _⟩ := selected_program inst live layout sparse selected bundle read
    obtain ⟨view, checks⟩ := p.committed_bridge read admitted program reserved
    exact ⟨program, view, straddles, checks⟩
  have lawful := selected_lawful inst
  have logical := admitted_sparse inst sparse recovered
  refine ⟨layout, sparse, recovered, logical, fun rest carried => (front rest carried).mpr logical,
    selected, admitted, lawful, physical, ?_, ?_⟩
  · intro table template cycles words
    have fits : (MOpcode.all.map p.counts).sum ≤ p.ranks :=
      counts_le_ranks p fun op => Spec.capacityBound inst op.index
    obtain ⟨witness, kept, reads⟩ := packed_witness p admitted table template cycles
      (fun op i => (words op i).setWidth 64) (fun op i _ => advice_limit op (words op i))
      p.atRank fits (rank_record p) (rank_none p) (upper_lookup p admitted)
    exact ⟨witness, kept, preservesPrefix witness template table kept, reads⟩
  have valid := logical.1
  let plan : ConfiguredLayout :=
    { logT := shape.logT
      configuration := shape.configuration
      supported := live_configuration inst live
      header := inst.admitted.classCounts
      geometry := inst.witnessGeometry
      widths := inst.admitted.widths
      pub := layout.rows
      layout := sparse.layout
      census := fun op => (congrFun counts op).trans
        ((Spec.classCountsInteger inst.admitted (live_configuration inst live).1 op.index).trans
          (congrArg (fun h => Spec.Header.integerCount h op.index) (Spec.acceptedFields inst).1)).symm
      population := counts.symm
      reservation := binding.2.symm
      capacities := lawful.1
      admitted := valid
      canonical := canonical _ valid
      bounded := mLayout_residualBounded _ valid }
  let packing : plan.Packing :=
    ⟨shape.registration, shape.logKRam, inst.finalPc, shape.records, layout.padded,
      layout.interleaved, layout.chunks, p.rectangles, fun op => (congrFun counts op).symm⟩
  refine ⟨plan, packing, rfl, rfl, ?_⟩
  intro execution aux placement read
  obtain ⟨program, _, _⟩ := selected_program inst live layout sparse selected
    (sparseBundle p aux) (witnessOf p aux)
  obtain ⟨view, witness, prepared, same, kept, digits, vector, _, available, bridge⟩ :=
    honestPlacement_packedBridge plan execution packing admitted aux program
  exact ⟨program, view, witness, prepared, same, kept, digits, vector, available, bridge⟩

-- CHECK: crates/binary-jolt-verifier/src/bitz/prepared.rs::PreparedInteger::with_arithmetic
-- starts with the plan checked by `admitted_sparse`. `selected_packing` recovers it and
-- `admittedPlacement_bridge` supplies its original sheets and physical reads.
/-- An admitted arithmetic input extends to both the sparse front and the configured
bridge. The recovered plan supplies the logical checks shared by all sparse fronts.
The verifier recovers the schedule and layout from the header before reading any claims.
`crates/binary-jolt-verifier/src/bitz/plan/mod.rs::plan_selected` -/
theorem admitted_front {shape : Spec.Shape} (inst : Spec.Instance shape)
    (sparse : SparsePlan)
    (recovered : inst.admitted.bitzPlan.bind (arithmeticPlan inst.header.integerCapacity inst.header.integerCount) =
      some sparse) :
    ∃ (layout : PhysicalLayout inst) (plan : ConfiguredLayout) (packing : plan.Packing),
      plan.layout = sparse.layout ∧ packing.placement = layout.placement inst ∧
      packing.placement.Admitted ∧
      ∀ Rest carried, let front := layout.front inst sparse Rest carried
      front.Admitted ∧
        ∃ (program : BridgeProgram front.placement front.bundle)
          (view : Bridge.BridgeView front.bundle),
          program.Matches view ∧ front.placement.SameCommitment
            (witnessOf front.placement front.shape.auxiliary) view := by
  have live := recovered_reserved inst sparse recovered
  obtain ⟨layout, chosen, same, _, front, _, admitted, _, physical, _, configured⟩ :=
    admittedPlacement_bridge shape inst live
  have eq := Option.some.inj (same.symm.trans recovered)
  subst chosen
  obtain ⟨plan, packing, logical, placed, _⟩ := configured
  refine ⟨layout, plan, packing, logical, placed, placed.symm ▸ admitted, ?_⟩
  intro Rest carried input
  obtain ⟨program, view, _, matched, commitment, _⟩ :=
    physical input.bundle (witnessOf input.placement input.shape.auxiliary)
  exact ⟨front Rest carried, program, view, matched, commitment⟩

end BinaryJoltQed.Piop.Integer
