import BinaryJoltQed.Piop.Ports.Defs.Memory
import BinaryJoltQed.Piop.Straddle.Projection

/-!
# Epoch-1 port records and their writes

Epoch 1 removes every committed old word from the port families. A port record now holds only
what the commitment authenticates: its family, the cycle its pointer names, and for each port the
base word, the word count, the direction and the increments of the written lanes. The old words
are no longer data of the record. A reader obtains them later from the RAM history before the
record's cycle (`Piop/Ports/History.lean`).

A crossing record enters through its committed projection: the cycle pointer, the base pointer
and, for a store, the 128-bit increment $\Delta$. Its class is public and decides the direction
of its port. A load port has no increment, so a load row's $\Delta$ field never enters. Keccak
and Xbigint records already commit no old word, so their epoch-5 ports carry over unchanged.

The epoch-5 `PortRecord` in `Piop/Ports/Defs/Records.lean` stays in place until its consumers
switch.

## Main definitions

* `Epoch1.CommittedRecord`: a port record without old words.
* `Epoch1.deltaLane`, `Epoch1.ofCrossing`: the port of a committed crossing row.
* `Epoch1.CommittedRecord.ofPort`: the committed part of an epoch-5 record.
* `Epoch1.CommittedRecord.writeAt`, `Epoch1.portWrite`: the addressed increments.
* `Epoch1.CommittedRecord.InRam`, `Epoch1.IncrementsWritten`: the bounds and the write shape.
* `Epoch1.PortsKeepProtected`: aggregate protection of committed writes.
-/

namespace BinaryJoltQed.Piop.Ports.Epoch1

open BinaryJoltQed.Ext
open Rv64i (Word)
open Reduce.Ports (StraddlePair)
open Straddle (Projected)

/-- **A committed port record**: the family, the cycle that the cycle pointer names and the
ports in the order `rs1`, `rs2`, `rd`, each with its base word, word count, direction and
increments. No field holds an old word: a port reads its words from RAM before the cycle.
`crates/binary-jolt-verifier/src/stages/reduce/ports/direction.rs::PortLowering`,
`crates/binary-jolt-verifier/src/stages/reduce/ports/direction.rs::PortLowering::increment_forms` -/
structure CommittedRecord where
  /-- The family of the record. -/
  id : PortId
  /-- The cycle $\sigma$ of the record. -/
  cycle : ℕ
  /-- The ports, in the order `rs1`, `rs2`, `rd`. -/
  accesses : List PortAccess

/-- The increment of lane `lane` of a committed crossing row: the low 64 bits of $\Delta$ for
lane zero, the high 64 bits for lane one, and zero for every other lane and for a row without
$\Delta$.
`crates/binary-jolt-verifier/src/stages/reduce/ports/direction/straddle.rs::StraddlePort::delta` -/
def deltaLane (row : Projected) (lane : ℕ) : Word :=
  match row.delta with
  | some delta =>
    if lane = 0 then delta.extractLsb' 0 64
    else if lane = 1 then delta.extractLsb' 64 64
    else 0
  | none => 0

/-- **The port record of a committed crossing row** of public class `pair`. The family and the
direction follow the class: a store kind reads and writes its two words, a load kind only reads
them. A store's increments come from the committed $\Delta$, never from old words. A load has no
increment at all: its increments are zero whatever its row holds in place of $\Delta$.
`crates/binary-jolt-verifier/src/stages/reduce/ports/direction/straddle.rs::FamilyLowering::straddle` -/
def ofCrossing (pair : StraddlePair) (row : Projected) : CommittedRecord where
  id := if pair.kind.isStore then .straddleStore else .straddleLoad
  cycle := row.cycle
  accesses :=
    [{ base := row.baseWord
       words := 2
       direction := if pair.kind.isStore then .readWrite else .read
       increment := if pair.kind.isStore then deltaLane row else fun _ => 0 }]

/-- The committed part of an epoch-5 record: its family, cycle and ports. For a Keccak or Xbigint
record this is all the record commits. For a straddle record it keeps the semantic increments,
which the epoch-1 commitment replaces by $\Delta$ (`ofCrossing`).
`crates/binary-jolt-verifier/src/stages/reduce/ports/direction.rs::PortLowering::increment_forms` -/
def CommittedRecord.ofPort (record : PortRecord) : CommittedRecord :=
  ⟨record.id, record.cycle, record.accesses⟩

/-- **The increment of a committed record at RAM word `k`**: the XOR of the increments of its
ports at `k`.
`crates/binary-jolt-verifier/src/stages/reduce/ports/members.rs::PortFamily::plan_write` -/
def CommittedRecord.writeAt (record : CommittedRecord) (k : ℕ) : Word :=
  record.accesses.foldl (fun sum access => sum ^^^ access.writeAt k) 0

/-- **The port increment at word `k` and cycle `j`**: the XOR of the increments at `k` of the
committed records whose cycle is `j`. Summed over the families, this is $\mathrm{WA}[k, j]$.
`crates/binary-jolt-verifier/src/claims/val_evaluation.rs::RamValEvaluationSymbolic::with_port_writes` -/
def portWrite (records : List CommittedRecord) (cycle k : ℕ) : Word :=
  (records.filter fun record => record.cycle = cycle).foldl
    (fun sum record => sum ^^^ record.writeAt k) 0

/-- Every port of a committed record lies in a RAM of `K` words.
`crates/binary-jolt-verifier/src/stages/reduce/ports/members.rs::PortFamily::plan_bounds` -/
def CommittedRecord.InRam (K : ℕ) (record : CommittedRecord) : Prop :=
  ∀ access ∈ record.accesses, access.InRam K

/-- Only written ports carry increments: a port that does not write has increment zero at every
lane. Every Keccak, Xbigint and crossing record has this shape.
`crates/binary-jolt-verifier/src/stages/reduce/ports/direction.rs::PortLowering::increment_forms` -/
def IncrementsWritten (records : List CommittedRecord) : Prop :=
  ∀ record ∈ records, ∀ access ∈ record.accesses, access.direction.writes = false →
    ∀ lane, access.increment lane = 0

/-- **Protected committed writes in aggregate**: at every cycle, the summed port increment is
zero at every protected word.
`crates/binary-jolt-verifier/src/stages/memory/read/ports.rs::RamReadPorts::protect` -/
def PortsKeepProtected (isProtected : ℕ → Prop) (records : List CommittedRecord) : Prop :=
  ∀ cycle k, isProtected k → portWrite records cycle k = 0

end BinaryJoltQed.Piop.Ports.Epoch1
