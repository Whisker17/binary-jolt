import BinaryJoltQed.Piop.Composition.Defs.Reduction.Checked
import BinaryJoltQed.Piop.Reduce.Ports.Proofs.Epoch1.Memory

/-!
# The memory claims of the registered crossing families

The same live records determine the fold of the read-address claim and both store
write openings. The pushed weight comes from the registered pair of RAM endpoints.

## Main results

* `CycleSource.access_eq` identifies the read-address share of an occupied family.
* `CycleSource.write_eq` identifies the two write openings of the occupied store.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Composition.Epoch1

open Interactive Interaction Verifier Verifier.Transcript Router.Cycles Integer.Bridge
open Reduce.Ports Reduce.Ports.Epoch1
open Memory.Read (twoPartValue threePartValue)
open Memory.Read.Epoch1 (readShare writeBits)
open Reduce.Cycles (TableView)

variable {admitted : Admitted} {oracles : ConfiguredOracles admitted}
    {host : JoinHost admitted oracles} {links : CycleKeys host}
    {view : TableView admitted oracles.bundle} {placement : Placement view}



/-- A registered value check already certifies that the live prefix fits in its reservation. -/
theorem CycleResult.fits (cycle : CycleResult host links placement) (family : StraddleFamily)
    (occupied : (portGeometry placement.frame).occupied family = true) :
    (Geometry.ofPlaced placement.frame).Fits family := by
  obtain ⟨c, hc⟩ := cycle.has_crossing family occupied
  unfold Crossings.fromRouter at hc
  have kind : c.crossing.family = family := by simpa using List.find?_some hc
  obtain ⟨census, ranks, _⟩ := cycle.layout.2 c (List.mem_of_find?_eq_some hc)
  rw [← kind]
  unfold Geometry.Fits Geometry.live
  rw [← census, ← ranks]
  exact c.crossing.valid.1

namespace CycleSource

variable (source : CycleSource host placement)
    (cycle : CycleResult host source.links placement)
    (claims : MemoryClaims (geometry := portGeometry placement.frame) source.native view
      ((Crossings.fromRouter cycle.after).sources source.records))
    (data : oracles.bundle.Data)

/-- The physical geometry and census recover the same decoded table. -/
theorem records_eq (family : StraddleFamily) :
    source.records family data = liveRecords (Geometry.ofPlaced placement.frame) family (source.tables data family).table.row := by
  rfl

/-- The record member and the memory check use the same two pre-state weights. -/
theorem pushed_eq (family : StraddleFamily)
    (occupied : (portGeometry placement.frame).occupied family = true) :
    ((cycle.ports source.records claims).family family).pushed =
      (((Crossings.fromRouter cycle.after).sources source.records).reads family data).memoryWeight := by
  obtain ⟨c, hc⟩ := cycle.has_crossing family occupied
  rw [Crossings.memoryWeight _ _ _ hc]
  simp only [CycleResult.ports, hc, MemoryClaims.familyMemory, occupied, ↓reduceIte,
    KeyOutput.familyInput]

/-- The read-address member reduces the read check on exactly the live records. -/
theorem access_eq (family : StraddleFamily)
    (occupied : (portGeometry placement.frame).occupied family = true)
    (tables : Reduce.Ports.Epoch1.Tables (Geometry.ofPlaced placement.frame)) (params : Parameters (Geometry.ofPlaced placement.frame) family)
    (decodes : RanksDecode (Geometry.ofPlaced placement.frame) family (tables family) (source.tables data family).table.row) :
    let input := cycle.ports source.records claims
    let reads := ((Crossings.fromRouter cycle.after).sources source.records).reads family data
    (portAccessMember (Geometry.ofPlaced placement.frame) family input params).sum tables =
      (input.family family).memory.fold *
        twoPartValue input.shared.address input.shared.read fun k j =>
          readShare reads.records reads.memoryWeight k.val j.val := by
  dsimp only
  rw [portAccess_eq _ _ _ _ _ _ (cycle.fits family occupied) decodes,
    ← source.records_eq data family, source.pushed_eq cycle claims data family occupied]
  rfl

/-- The two store openings use the same live increments at the value and read points. -/
theorem write_eq (occupied : (portGeometry placement.frame).occupied .store = true)
    (tables : Reduce.Ports.Epoch1.Tables (Geometry.ofPlaced placement.frame)) (params : Parameters (Geometry.ofPlaced placement.frame) .store)
    (decodes : RanksDecode (Geometry.ofPlaced placement.frame) .store (tables .store) (source.tables data .store).table.row) :
    let input := cycle.ports source.records claims
    let bits := writeBits (source.records .store data)
    (portWriteMember (Geometry.ofPlaced placement.frame) .store input params).sum tables =
      threePartValue input.shared.address input.shared.wordBits input.shared.value
          (fun k z j => bits k.val z.val j.val) +
        params.protectionWeight.getD 0 *
          threePartValue input.shared.address input.shared.wordBits input.shared.read
            (fun k z j => bits k.val z.val j.val) := by
  dsimp only
  rw [portWrite_eq_openings _ _ _ _ _ (cycle.fits .store occupied) decodes,
    ← source.records_eq data .store]

end CycleSource

end BinaryJoltQed.Piop.Composition.Epoch1
