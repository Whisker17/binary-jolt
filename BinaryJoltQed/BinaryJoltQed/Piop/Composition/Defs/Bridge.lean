import BinaryJoltQed.Piop.Composition.Proofs.Pointer

/-!
# Preparing the integer bridge

The header fixes the source indices, the record tiles and the addresses of the
pointer digits before the outer batch supplies the values of the endpoints.

## Main definitions

* `sourceOrder` indexes the planned endpoints by the prepared composition.
* `recordTable` reserves the padded ranks and assigns the live tiles.
* `LivePlan.bridge` reads the program and the record rectangles from the original sheets.

## Main results

`LivePlan.bridge_matches` identifies the physical cells and prepared sources.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Composition

open Interactive Integer Integer.Records Reduce.Ports
open private pointerLayout from BinaryJoltQed.Piop.Integer.Records.Proofs.Committed

/-- The selected layout fixes the endpoint order. The gather indices refer to the
distinct sources in increasing code order, including the two membership reads.
`crates/binary-jolt-verifier/src/bitz/prepared.rs::PinnedArithmetic::from_layout`,
`crates/binary-jolt-verifier/src/bitz/prepared.rs::PreparedInteger::with_arithmetic`,
`crates/binary-jolt-verifier/src/bitz/bridge/claims.rs::SourceComposition::sort_sources` -/
def sourceOrder {layout : MLayout} (admitted : layout.Admitted) :
    { order : Bridge.SourceOrder (preparedComposition layout.capacities).length //
      List.ofFn order.source = preparedComposition layout.capacities ∧
      List.ofFn (fun i => ((order.endpoint i).opcode, order.source (order.endpointSource i))) =
        layout.plannedEndpoints } := by
  apply Classical.indefiniteDescription
  obtain ⟨count, order, sources, endpoints⟩ := Prepared.layout_order admitted
  have size : count = (preparedComposition layout.capacities).length := by
    rw [← sources, List.length_ofFn]
  subst count
  exact ⟨order, sources, endpoints⟩

variable (placement : RecordPlacement) (admitted : placement.Admitted)
  (positive : 0 < placement.ranks) {bundle : OracleBundle}

/-- The opcode tiles cover the live ranks. Their height includes the padding ranks.
`crates/binary-jolt-arith/src/integer/placement.rs::RecordPlacement::with_live_counts` -/
def recordTable : Bridge.RecordPlacement (Nat.clog 2 placement.ranks) :=
  { counts := placement.counts
    tiles := canonicalTiles placement.counts
    ranks := placement.ranks
    height := rfl
    admitted := by
      obtain ⟨_, table, counts, _, _⟩ :=
        ((bridge_registration_exists placement admitted).2 [] (by simp)).2 positive
      rw [← counts, ← table.admitted.2.2.2]
      exact table.admitted
    live_le := by
      obtain ⟨_, table, counts, ranks, _⟩ :=
        ((bridge_registration_exists placement admitted).2 [] (by simp)).2 positive
      have fits := table.live_le
      rw [counts, ranks] at fits
      exact fits
    packed := by
      obtain ⟨_, table, counts, _, _⟩ :=
        ((bridge_registration_exists placement admitted).2 [] (by simp)).2 positive
      rw [← counts, ← table.admitted.2.2.2]
      exact table.packed }

/-- The pointer reserves ranks even when the live prefix is empty.
`crates/binary-jolt-verifier/src/bitz/bridge/coverage.rs::RegisteredCoverage::register` -/
theorem recordTable_positive : 0 < (recordTable placement admitted positive).ranks := positive

/-- Change only the spelling of the cycle count. The bundle still supplies the
same sheets at every query.
`crates/binary-jolt-arith/src/family/pointer/packed.rs::Pointer::packed_cell` -/
def pointerReader (read : bundle.Data → placement.Witness) {cycles : ℕ}
    (same : cycles = placement.logT) :
    Bridge.PointerLayout bundle cycles (Nat.clog 2 placement.ranks) :=
  same.symm ▸ pointerLayout placement read admitted positive

namespace LivePlan

variable {shape : Spec.Shape} {inst : Spec.Instance shape} (live : LivePlan inst)

/-- The public bridge before the endpoint values are known. Both straddle flags
come from the same placement as the arithmetic records.
`crates/binary-jolt-verifier/src/verifier/commitments/stream.rs::register_integer` -/
def bridge (read : bundle.Data → Witness shape) : Bridge.BridgeView bundle :=
  let placed := live.front.packing.placement
  let valid : placed.Admitted := live.placement_admitted
  let total := (MOpcode.all.map placed.counts).sum
  let rows := native_rows inst
  let geometry := PortGeometry.ofAdmitted inst.admitted
  { admitted := nativeContext inst
    bytecode := nativeConfiguration inst
    configured := by
      rw [(configured rows live.mask).1]
      have enabled : (nativeConfiguration inst).configuration.m = true := live.valid.supported.1
      rw [enabled]
    straddleLoad := geometry.occupied .load
    straddleStore := geometry.occupied .store
    store_enabled := fun _ => (configured rows live.mask).2
    load_enabled := fun _ => (configured rows live.mask).2
    straddles := inst.decodeStraddle ∘ read
    logRecords := Nat.clog 2 placed.ranks
    sourceCount := (preparedComposition live.sparse.layout.capacities).length
    registration := ⟨(sourceOrder live.valid.admitted).val,
      recordTable placed valid live.allocated⟩
    live := total
    reserved_pos := recordTable_positive placed valid live.allocated
    live_eq := rfl
    live_le := (bridge_registration_exists placed valid).1
    pointer := pointerReader placed valid live.allocated read rows.1 }

end LivePlan

end BinaryJoltQed.Piop.Composition
