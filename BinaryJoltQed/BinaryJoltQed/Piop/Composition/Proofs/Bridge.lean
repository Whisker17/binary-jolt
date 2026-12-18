import BinaryJoltQed.Piop.Composition.Defs.Bridge

/-!
# Agreement of the bridge and the admitted witness

The native reader and the packed record reader use different indices for the
same sheets. The public number of cycles identifies their row indices.

## Main definitions

`LivePlan.bridge` prepares the public sources and the original commitment.

## Main results

* `LivePlan.bridge_matches` identifies both readers on all data.
* `LivePlan.certificate_placed` supplies the address bounds of the certificate.
-/

namespace BinaryJoltQed.Piop.Composition

open Interactive Integer Integer.Records
open private pointerLayout indicator_eq pointerRects packedSpan from
  BinaryJoltQed.Piop.Integer.Records.Proofs.Committed

variable {bundle : OracleBundle}

-- CHECK: crates/binary-jolt-arith/src/family/pointer/packed.rs::Pointer::packed_cell
/-- Transport to the native cycle index changes neither the digit positions nor
the bits at those positions. Sheet zero is the original native trace. -/
private theorem reader_fields (placement : RecordPlacement) (admitted : placement.Admitted)
    (positive : 0 < placement.ranks) (read : bundle.Data → placement.Witness)
    {cycles : ℕ} (same : cycles = placement.logT) :
    let reader := pointerReader placement admitted positive read same
    List.ofFn reader.width = placement.pointerWidths ∧
    reader.committedSheetsLog = placement.logSheets ∧
    reader.spans = (pointerRects placement).map packedSpan ∧
    (∀ data cycle column, reader.cell data cycle column =
      read data (Fin.ofNat _ (column.val / 256)) (Fin.ofNat _ cycle.val)
        (Fin.ofNat 256 column.val)) ∧
    (∀ data, HEq (fun cycle (column : Fin 256) => reader.cell data cycle
      (Fin.castLE (Nat.mul_le_mul_left 256 (Nat.two_pow_pos reader.committedSheetsLog)) column))
        (placement.native (read data))) ∧
    (∀ data rank cycle, reader.indicator data rank cycle =
      placement.pointerIndicator (read data) rank.val (Fin.ofNat _ cycle.val)) ∧
    (∀ rank digit entry, match reader.address rank digit entry with
    | none => placement.ranks ≤ rank.val
    | some (cycle, column) => rank.val < placement.ranks ∧ cycle < 2 ^ cycles ∧
        column < 256 * 2 ^ reader.committedSheetsLog) := by
  subst cycles
  refine ⟨List.ofFn_get _, rfl, rfl, ?_, ?_, ?_, pointer_placed placement admitted read positive⟩
  · intro data cycle column
    rw [show Fin.ofNat (2 ^ placement.logT) cycle.val = cycle from
      Fin.ext (Nat.mod_eq_of_lt cycle.isLt)]
    rfl
  · intro data
    apply heq_of_eq
    funext cycle column
    change read data (Fin.ofNat _ (column.val / 256)) cycle (Fin.ofNat _ column.val) =
      read data ⟨0, Nat.two_pow_pos _⟩ cycle column
    rw [Nat.div_eq_of_lt column.isLt, show Fin.ofNat 256 column.val = column from
      Fin.ext (Nat.mod_eq_of_lt column.isLt)]
    rfl
  · intro data rank cycle
    rw [show Fin.ofNat (2 ^ placement.logT) cycle.val = cycle from
      Fin.ext (Nat.mod_eq_of_lt cycle.isLt)]
    exact indicator_eq placement read admitted positive data rank cycle

namespace LivePlan

variable {shape : Spec.Shape} {inst : Spec.Instance shape} (live : LivePlan inst)
  (read : bundle.Data → Witness shape)

set_option maxHeartbeats 800000 in
/-- The chosen rectangles give a view on the original projection of the bundle.
The verifier registers the sources of all reserved classes and reads their witness bits.
`crates/binary-jolt-verifier/src/verifier/commitments/stream.rs::register_integer` -/
theorem bridge_matches : live.Matches read (live.bridge read) := by
  let placed := live.front.packing.placement
  let rows := native_rows inst
  obtain ⟨digits, sheets, rectangles, cells, trace, indicators, _⟩ :=
    reader_fields placed live.placement_admitted live.allocated (bundle := bundle) read rows.1
  refine ⟨rows, rfl, rfl, rfl, ?_, ?_, digits, sheets, ?_, cells⟩
  · refine ⟨rows.1, ?_, ?_, rfl, rfl, ?_, ?_, ?_⟩
    · simp only [bridge, recordTable]
    · simp only [bridge, recordTable]
    · exact rows.2.2.2.1.trans (cast_heq _ _).symm
    · exact trace
    · simpa only [Bridge.BridgeView.pointerIndicator, bridge, placed, rows] using indicators
  · have counts : live.front.packing.placement.capacity = live.sparse.layout.capacities :=
      live.valid.reservation
    rw [counts]
    dsimp only [Bridge.BridgeView.composition, bridge]
    exact (Composition.sourceOrder live.valid.admitted).property.1
  · refine rectangles.trans ?_
    simp only [pointerSpans, physical, placed, pointerRects, spans, List.drop_drop, List.map_map]
    rfl

-- CHECK: crates/binary-jolt-arith/src/integer/placement.rs::RecordPlacement::record_rects
/-- The certificate has one stored cell for every nonzero indicator of every
allocated rank. No rank beyond the reservation has a physical address. -/
theorem certificate_placed :
    let view := live.bridge read
    ∀ rank digit entry, match view.pointer.address rank digit entry with
    | none => view.registration.placement.ranks ≤ rank.val
    | some (cycle, column) => rank.val < view.registration.placement.ranks ∧
        cycle < 2 ^ view.logT ∧ column < 256 * 2 ^ view.pointer.committedSheetsLog := by
  have placed := (reader_fields live.front.packing.placement live.placement_admitted live.allocated
    (bundle := bundle) read (native_rows inst).1).2.2.2.2.2.2
  simp only [bridge, recordTable, Bridge.BridgeView.logT]
  exact placed

end LivePlan

end BinaryJoltQed.Piop.Composition
