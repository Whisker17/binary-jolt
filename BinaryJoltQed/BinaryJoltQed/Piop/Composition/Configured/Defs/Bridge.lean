import BinaryJoltQed.Piop.Composition.Configured.Proofs.Sources

/-!
# The integer bridge of a configured plan with M records

`Composition.LivePlan.bridge` derives both port permissions from mask 3.
This bridge derives them from the header instead: an occupied crossing family implies Zicclsm.
Under RV64IM both families are empty and the permissions are never used.

## Main definitions

`LivePlan.bridge` reads the program and the record rectangles from the original sheets.

## Main results

`LivePlan.bridge_matches` in `Proofs/Bridge.lean` identifies the cells and prepared sources.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Composition.Configured

open Interactive Integer Integer.Records Reduce.Ports

namespace LivePlan

variable {shape : Spec.Shape} {inst : Spec.Instance shape} {bundle : OracleBundle}
  (live : LivePlan inst)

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
      rw [configured_of_scope rows live.scope]
      have enabled : (nativeConfiguration inst).configuration.m = true := by
        rw [rows.2.2.1]
        exact live.valid.supported.1
      rw [enabled]
    straddleLoad := geometry.occupied .load
    straddleStore := geometry.occupied .store
    store_enabled := straddle_enabled inst .store
    load_enabled := straddle_enabled inst .load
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

end BinaryJoltQed.Piop.Composition.Configured
