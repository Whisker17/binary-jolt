import BinaryJoltQed.Piop.Integer.Bridge.Proofs.Arithmetic.Geometry
import BinaryJoltQed.Piop.Integer.Bridge.Proofs.Arithmetic.Security
import BinaryJoltQed.Piop.Integer.Bridge.Proofs.CommittedFront
import BinaryJoltQed.Piop.Integer.Proofs.AdmittedPlacement

/-!
# The committed arithmetic front after admission

The verifier selects the layout and exponent schedule from the reserved capacities.
It binds the live counts and builds the original splits in the order it first uses
each source. It reads the original sheets through the same projection as the bridge.

## Main definitions

* `CommittedFront.Pinned` identifies the selected levels and logical partition.

## Main results

* `pinned_front` builds the catalogue and the oracle projection together.
* `committed_of_admission` recovers the front and the bridge from the selected plan.
-/

namespace BinaryJoltQed.Piop.Integer.Bridge

open Records Interactive MachineProofs

-- CHECK: crates/binary-jolt-verifier/src/bitz/prepared.rs::PinnedArithmetic::from_layout
-- takes the levels and the leaves from the same layout. `admitted_front` supplies the
-- placement and `admittedCatalogue` assigns each split its physical source.
/-- The committed front uses the recovered levels and the original leaf partition.
The preceding statement and its relation on the committed sheets are unchanged. -/
theorem pinned_front {plan : ConfiguredLayout} (packing : plan.Packing)
    (admitted : packing.placement.Admitted) (sparse : SparsePlan) (valid : sparse.Admitted)
    (same : plan.layout = sparse.layout) (Stage : Type)
    (carried : Set (Stage × packing.placement.Witness)) :
    ∃ front : CommittedFront, front.Pinned sparse ∧ front.packing.placement = packing.placement ∧
      front.Stage = Stage ∧ HEq front.carried carried := by
  rcases sparse with ⟨layout, schedule, capacity⟩
  change plan.layout = layout at same
  subst layout
  let sparse : SparsePlan := ⟨plan.layout, schedule, capacity⟩
  have count : sparse.leafSources.pieceCount = plan.layout.originalClasses.length :=
    LeafProof.piece_count valid
  have kinds (index : Fin sparse.leafSources.pieceCount) :
      sparse.leafSources.kind index =
        (plan.layout.originalClasses.get (Fin.cast count index)).2.kind := by
    have bound : index.val < plan.layout.originalClasses.length := by
      rw [← count]
      exact index.isLt
    change ((plan.layout.originalClasses[index.val]?).map fun entry => entry.2.kind).getD
      .native = _
    rw [List.getElem?_eq_getElem bound]
    rfl
  let catalogue := admittedCatalogue plan sparse.leafSources count kinds
  let front := committedFront packing admitted schedule sparse.leafSources catalogue Stage carried
  have checked : capacity = sparse.capacity := valid.2.2.2.2.1
  exact ⟨front, ⟨congrArg (fun root => (⟨plan.layout, schedule, root⟩ : SparsePlan))
    checked.symm, rfl⟩, rfl, rfl, HEq.rfl⟩

/-- The bridge keeps the selected program when the front and the physical layout
give two descriptions of the same placement. -/
private theorem placed_view (front : CommittedFront) {placement : Records.RecordPlacement}
    (original : front.packing.placement = placement)
    (program : BridgeProgram placement front.stage.extended) :
    ∃ view : BridgeView front.stage.extended, program.Matches view ∧
      ∃ context : FrontOn view, context.front = front := by
  subst placement
  exact committed_view front program

-- CHECK: crates/binary-jolt-verifier/src/verifier/commitments/stream.rs::register_integer
-- reads the placement from the same context as the outer verifier in
-- crates/binary-jolt-verifier/src/verifier/outer.rs::verify_outer_stream.
-- `selected_program` fixes the decoder and both families. `placed_view` retains them.
/-- The admitted sparse front and its bridge use the same selected placement and program.
The recovered plan fixes the sparse shape and the schedule for the security bounds.
The bridge decodes straddles on the original sheets and takes the presence of each
straddle family from the admitted header.
`crates/binary-jolt-verifier/src/bitz/plan/mod.rs::plan_selected` and
`crates/binary-jolt-verifier/src/bitz/piop/layout.rs::IntegerLayout::bind_bigint_counts` -/
theorem committed_of_admission {shape : Spec.Shape} (inst : Spec.Instance shape)
    (sparse : SparsePlan)
    (recovered : inst.admitted.bitzPlan.bind (arithmeticPlan inst.header.integerCapacity inst.header.integerCount) =
      some sparse) (Stage : Type)
    (carried : Set (Stage × Spec.Instance.Sheets shape)) :
    ∃ (layout : PhysicalLayout inst) (front : CommittedFront)
      (original : front.packing.placement = layout.placement inst),
      (layout.placement inst).Selected inst.admitted (some sparse) ∧ front.Pinned sparse ∧
      front.Stage = Stage ∧ HEq front.carried carried ∧
      (∀ split, front.stage.sparseShape split = sparse.shape) ∧
      (∀ cursor : LaneCursor, cursor.absorbed ≤ laneRate ∧ cursor.squeezed ≤ laneRate →
        ∃ plan : Spec.BitzPlan, inst.admitted.bitzPlan = some plan ∧
        ∃ schedule : PrimeSchedule, PrimeAgreement front.stage plan cursor schedule ∧
          FrontSecurity front.stage schedule) ∧
      ∃ program : BridgeProgram (layout.placement inst) front.stage.extended,
        program.straddles = inst.decodeStraddle ∘ (fun data : front.stage.extended.Data =>
          cast (congrArg Records.RecordPlacement.Witness original) data.1) ∧
        program.load = (inst.header.familySlots .load != 0) ∧
        program.store = (inst.header.familySlots .store != 0) ∧
        ∃ view : BridgeView front.stage.extended, program.Matches view ∧
          ∃ context : FrontOn view, context.front = front := by
  have valid := admitted_sparse inst sparse recovered
  obtain ⟨layout, plan, packing, same, placed, admitted, admissible⟩ :=
    admitted_front inst sparse recovered
  have sheets : packing.placement.Witness = Spec.Instance.Sheets shape :=
    congrArg Records.RecordPlacement.Witness placed
  let relation := cast (congrArg (fun T : Type => Set (Stage × T)) sheets.symm) carried
  obtain ⟨front, pinned, equal, statement, kept⟩ :=
    pinned_front packing admitted sparse valid same Stage relation
  have original := equal.trans placed
  have selected := (admissible Stage (fun earlier witness _ => (earlier, witness) ∈ carried)).1.1
  refine ⟨layout, front, original, selected, pinned, statement, HEq.trans kept (cast_heq _ _),
    pinned_shape pinned, ?_, ?_⟩
  · intro cursor bounded
    apply selected_security inst front cursor bounded
    rw [pinned.1]
    exact recovered
  have live := recovered_reserved inst sparse recovered
  obtain ⟨program, decoder, load, store⟩ := selected_program inst live layout sparse selected
    front.stage.extended
    (fun data => cast (congrArg Records.RecordPlacement.Witness original) data.1)
  exact ⟨program, decoder, load, store, placed_view front original program⟩

end BinaryJoltQed.Piop.Integer.Bridge
