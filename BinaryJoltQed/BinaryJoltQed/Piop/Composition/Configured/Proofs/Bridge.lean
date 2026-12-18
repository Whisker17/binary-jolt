import BinaryJoltQed.Piop.Composition.Configured.Defs.Bridge

/-!
# The configured bridge reads the admitted cells

The configured plan uses the admitted cells and pointer bounds. The layout fixes
the endpoint order before the outer batch supplies the values.

## Main results

* `LivePlan.bridge_matches` identifies the bridge view with the admitted layout.
* `LivePlan.bridge_endpoints` recovers the planned endpoints from their gather indices.
* `LivePlan.certificate_placed` bounds every stored pointer cell.
-/

namespace BinaryJoltQed.Piop.Composition.Configured

open Interactive Integer Integer.Records
open private reader_fields from BinaryJoltQed.Piop.Composition.Proofs.Bridge
open private pointerRects from BinaryJoltQed.Piop.Integer.Records.Proofs.Committed

namespace LivePlan

variable {shape : Spec.Shape} {inst : Spec.Instance shape} {bundle : OracleBundle}
  (live : LivePlan inst) (read : bundle.Data → Witness shape)

-- CHECK: crates/binary-jolt-verifier/src/verifier/commitments/stream.rs::register_integer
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

/-- The configured bridge indexes the native leaves in layout order before the sparse
endpoints. Per-class layouts visit the larger rectangles first.
`crates/binary-jolt-arith/src/family/capacity/slots.rs::SlotSpans::with_widen_mask`,
`crates/binary-jolt-verifier/src/bitz/leaves/compile/sizes.rs::original_sizes` -/
theorem bridge_endpoints :
    let reg := (live.bridge read).registration
    List.ofFn (fun i => ((reg.endpoint i).opcode, reg.source (reg.endpointSource i))) =
      live.sparse.layout.plannedEndpoints := by
  dsimp only [bridge]
  exact (Composition.sourceOrder live.valid.admitted).property.2

set_option maxHeartbeats 2000000 in
-- keep: (b) The two-slot MULHU rectangle precedes the one-slot MUL rectangle.
example :
    let mul : MOpcode := .inl .mul
    let hi : MOpcode := .inl .mulhu
    let caps := fun op : MOpcode => if op = mul then 1 else if op = hi then 2 else 0
    (p1Layout caps caps 0).plannedEndpoints =
      [(hi, .rs1), (hi, .rs2), (hi, .rdOut), (mul, .rs1), (mul, .rs2), (mul, .rdOut)] := by
  intro mul hi caps
  have ranks : (MOpcode.all.flatMap fun op =>
      (dyadicRanges (caps op)).map fun (first, log) => (op, first, log)) =
      [(mul, 0, 0), (hi, 0, 1)] := by
    simp [MOpcode.all, caps, mul, hi, dyadicRanges, dyadicExponents, dyadicStart,
      Nat.log2, Nat.testBit]
    decide +kernel
  simp only [p1Layout, slotSpansWith, ranks, List.mergeSort_pair]
  rw [List.mergeSort_of_pairwise (by decide +revert)]
  decide +revert +kernel

-- CHECK: crates/binary-jolt-arith/src/integer/placement.rs::RecordPlacement::record_rects
/-- The certificate has one stored cell for every nonzero indicator of every
allocated rank. No rank beyond the reservation has a physical address. -/
theorem certificate_placed :
    let view := live.bridge read
    ∀ rank digit entry, match view.pointer.address rank digit entry with
    | none => view.registration.placement.ranks ≤ rank.val
    | some (cycle, column) => rank.val < view.registration.placement.ranks ∧
        cycle < 2 ^ view.logT ∧ column < 256 * 2 ^ view.pointer.committedSheetsLog := by
  obtain ⟨_, _, _, _, _, _, bounds⟩ :=
    reader_fields live.front.packing.placement live.placement_admitted live.allocated
      (bundle := bundle) read (native_rows inst).1
  simp only [bridge, recordTable, Bridge.BridgeView.logT]
  exact bounds

end LivePlan

end BinaryJoltQed.Piop.Composition.Configured
