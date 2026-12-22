import BinaryJoltQed.Piop.Ports.Write

/-!
# Epoch-1 port records: the committed increments

A crossing store carries the two lanes of its $\Delta$. A load has zero increments regardless
of the row's $\Delta$ field. Projecting a semantic record preserves its epoch-5 port, and the
epoch-1 port writes agree with the epoch-5 writes for all record families.

## Main results

* `deltaLane_project_store`, `deltaLane_project_load`: the lanes of a projected $\Delta$.
* `ofCrossing_project`: the port of a projected record is its epoch-5 port.
* `CommittedRecord.writeAt_ofCrossing`: the addressed increment of a crossing row.
* `incrementsWritten_ofCrossing`, `incrementsWritten_ofPort`: only written ports carry increments.
* `portWrite_ofPort`: epoch-1 port writes of epoch-5 records are the epoch-5 port writes.
-/

namespace BinaryJoltQed.Piop.Ports.Epoch1

open Rv64i (Word StraddleRecord)
open Reduce.Ports (StraddlePair)
open Straddle (Projected)

/-- **A projected store increment splits into the record's lanes**: lane `ℓ` of the $\Delta$ of
the store projection of `record` is the record's increment of lane `ℓ`.
`crates/binary-jolt-verifier/src/stages/reduce/ports/direction/straddle.rs::StraddlePort::delta` -/
theorem deltaLane_project_store (record : StraddleRecord) (lane : Fin 2) :
    deltaLane (Straddle.project .store record) lane.val = record.increment lane := by
  fin_cases lane
  · exact BitVec.extractLsb'_append_eq_right (a := record.increment 1) (b := record.increment 0)
  · exact BitVec.extractLsb'_append_eq_left (a := record.increment 1) (b := record.increment 0)

/-- The load projection carries no $\Delta$, so each of its lanes has increment zero. -/
theorem deltaLane_project_load (record : StraddleRecord) (lane : ℕ) :
    deltaLane (Straddle.project .load record) lane = 0 := by
  simp [deltaLane, Straddle.project]

/-- **The port of a projected record is its epoch-5 port**: projecting a semantic record into its
own family and lowering the row with the record's public class gives the committed part of the
record's epoch-5 port. A load gets the read port with zero increments, a store the read-write
port with its two increments.
`crates/binary-jolt-verifier/src/stages/reduce/ports/direction/straddle.rs::FamilyLowering::straddle` -/
theorem ofCrossing_project (family : Straddle.Family) (record : StraddleRecord)
    (hfamily : family = .store ↔ record.kind.isStore = true) :
    ofCrossing record.pair (Straddle.project family record) =
      CommittedRecord.ofPort (.straddle record) := by
  have lanes : (if record.pair.kind.isStore then deltaLane (Straddle.project family record)
      else fun _ => 0) =
      fun lane => if h : lane < 2 then record.increment ⟨lane, h⟩ else 0 := by
    funext lane
    by_cases store : record.pair.kind.isStore = true
    · rw [if_pos store, hfamily.mpr store]
      split
      · exact deltaLane_project_store record ⟨lane, by assumption⟩
      · simp [deltaLane, Straddle.project, show lane ≠ 0 by omega, show lane ≠ 1 by omega]
    · rw [if_neg store]
      change ¬record.kind.isStore = true at store
      simp [StraddleRecord.increment, store]
  unfold ofCrossing
  rw [lanes]
  rfl

/-- **The addressed increment of a crossing row**: a store row adds lane `k - A` of its $\Delta$
at its base word $A$ and the next word, and a load row adds nothing.
`crates/binary-jolt-verifier/src/stages/reduce/ports/members.rs::PortFamily::plan_write` -/
theorem CommittedRecord.writeAt_ofCrossing (pair : StraddlePair) (row : Projected) (k : ℕ) :
    (ofCrossing pair row).writeAt k =
      if pair.kind.isStore = true ∧ row.baseWord ≤ k ∧ k < row.baseWord + 2 then
        deltaLane row (k - row.baseWord)
      else 0 := by
  cases h : pair.kind.isStore <;>
    simp [writeAt, ofCrossing, PortAccess.writeAt, h, Ext.Direction.writes]

/-- The ports of crossing rows carry increments only on writes: a load port has no increment,
whatever its row holds in place of $\Delta$.
`crates/binary-jolt-verifier/src/stages/reduce/ports/direction.rs::PortLowering::increment_forms` -/
theorem incrementsWritten_ofCrossing (rows : List (StraddlePair × Projected)) :
    IncrementsWritten (rows.map fun row => ofCrossing row.1 row.2) := by
  intro record hrecord
  obtain ⟨⟨pair, row⟩, _, rfl⟩ := List.mem_map.mp hrecord
  cases store : pair.kind.isStore <;> simp [ofCrossing, store, Ext.Direction.writes]

/-- A read-only call port takes no lanes from the call's increment vector. -/
private theorem callAccesses_written {m n : ℕ} (ports : List Ext.Port) (bases : Vector ℕ m)
    (increment : Vector Word n) :
    ∀ access ∈ callAccesses ports bases increment, access.direction.writes = false →
      ∀ lane, access.increment lane = 0 := by
  intro access haccess
  obtain ⟨⟨port, index⟩, _, rfl⟩ := List.mem_map.mp haccess
  dsimp only
  intro hw lane
  simp [laneIncrement, hw]

/-- The committed parts of epoch-5 records carry increments only on writes.
`crates/binary-jolt-verifier/src/stages/reduce/ports/direction.rs::PortLowering::increment_forms` -/
theorem incrementsWritten_ofPort (records : List PortRecord) :
    IncrementsWritten (records.map CommittedRecord.ofPort) := by
  intro record hrecord
  obtain ⟨source, _, rfl⟩ := List.mem_map.mp hrecord
  cases source with
  | straddle r =>
    cases h : r.kind.isStore <;>
      simp [CommittedRecord.ofPort, PortRecord.accesses, h, Ext.Direction.writes,
        StraddleRecord.increment]
  | keccak sponge r =>
    simp only [CommittedRecord.ofPort, PortRecord.accesses]
    cases r.flavour? sponge with
    | none => simp
    | some call => exact callAccesses_written call.ports r.bases r.increment
  | bigint _ _ => exact callAccesses_written _ _ _

/-- **The epoch-1 port writes of epoch-5 records are the epoch-5 port writes.**
`crates/binary-jolt-verifier/src/claims/val_evaluation.rs::RamValEvaluationSymbolic::with_port_writes` -/
theorem portWrite_ofPort (records : List PortRecord) (cycle k : ℕ) :
    portWrite (records.map CommittedRecord.ofPort) cycle k = Ports.portWrite records cycle k := by
  rw [portWrite, Ports.portWrite, List.filter_map, List.foldl_map]
  rfl

end BinaryJoltQed.Piop.Ports.Epoch1
