import BinaryJoltQed.Constraints.Run.Defs.Records
import BinaryJoltQed.Piop.Ports.Write

/-!
# Configured whole runs: the epoch-1 record update

Epoch 1 commits a crossing record as its projection: the cycle pointer, the base pointer and,
for a store, the increment $\Delta$ of both words. The class of a record is public, the class of
the tile that holds its rank. A crossing row is that class with the projection. The RAM update
of a configured run adds the committed $\Delta$ of every row naming a cycle to the native
increment of that cycle. It reads no old word, so it is defined before any semantic record.

The epoch-5 update in `Constraints/Run/Defs/Records.lean` adds the increments of semantic records
and stays in place until its consumers switch.

## Main definitions

* `Epoch1.CrossingRow`: the public class and the committed projection of a live rank.
* `Epoch1.crossingPort`: the committed port record of a row.
* `Epoch1.recordDelta`: the XOR of the committed updates of every row naming a cycle.
* `Epoch1.recordIncrement`: the same sum as a field table, bit by bit.
-/

namespace BinaryJoltQed.Constraints.Run.Epoch1

open BinaryJoltQed.Rv64i
open BinaryJoltQed.Piop.Reduce.Ports (StraddlePair)
open BinaryJoltQed.Piop.Straddle (Projected)
open BinaryJoltQed.Protocol.Layout (ChunkWidths)
open BinaryJoltQed.Protocol.Tables (logKRam)

/-- A live crossing row: the public class of its tile and its committed projection. The live rows
of a family table are `Piop.Straddle.Table.live`.
`crates/binary-jolt-prover/src/stages/link/ports/straddle.rs::straddle_record` -/
abbrev CrossingRow := StraddlePair × Projected

/-- The committed port record of a crossing row.
`crates/binary-jolt-verifier/src/stages/reduce/ports/direction/straddle.rs::FamilyLowering::straddle` -/
def crossingPort (row : CrossingRow) : Piop.Ports.Epoch1.CommittedRecord :=
  Piop.Ports.Epoch1.ofCrossing row.1 row.2

/-- **The committed record update** of RAM word `index` at `cycle`: the port increment of the
rows naming `cycle`. A store row adds the two lanes of its $\Delta$ at its base word and the next
word. A load row adds nothing.
`crates/binary-jolt-verifier/src/claims/val_evaluation.rs::RamValEvaluationSymbolic::with_port_writes` -/
def recordDelta {memorySize : ℕ} (rows : List CrossingRow) (cycle : ℕ) (index : Fin memorySize) :
    Word :=
  Piop.Ports.Epoch1.portWrite (rows.map crossingPort) cycle index.val

/-- Bit `bit` of the committed record update of RAM word `word` at cycle `cycle`, as a field
table: the sum, over every row naming `cycle`, of bit `bit` of the row's update at `word`. In
characteristic two this is the embedded bit of `recordDelta`.
`crates/binary-jolt-verifier/src/stages/memory/value/verify.rs::verify_stream` -/
def recordIncrement {R : Type*} [CommRing R] {T : ℕ} (widths : ChunkWidths)
    (rows : List CrossingRow) (word : Fin (2 ^ logKRam widths)) (bit : Fin 64) (cycle : Fin T) :
    R :=
  ((rows.filter fun row => row.2.cycle = cycle.val).map fun row =>
    Protocol.Tables.ofBool (((crossingPort row).writeAt word.val).getLsbD bit.val)).sum

end BinaryJoltQed.Constraints.Run.Epoch1
