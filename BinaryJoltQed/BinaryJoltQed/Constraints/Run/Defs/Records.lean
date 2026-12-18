import BinaryJoltQed.Cycle.Straddle
import BinaryJoltQed.Protocol.Tables.States

/-!
# Configured whole runs: the RAM update of the straddle records

Under Zicclsm the native row of a straddling store writes no RAM word, and the records of the
`StraddleStore` family write both words (`crates/binary-jolt-arith/src/decode.rs::store_form_for`,
`docs/book/src/04-families.md`, section "Zicclsm"). A cycle can be named by an odd
number of records, not only one, since the straddle records may contain duplicates. The RAM
history of a configured run therefore adds the increments of every live record naming a cycle to
the native increment of that cycle. This file defines that addition at the level of words and at
the level of field tables.

Throughout, `memorySize` is the number of 64-bit words in the RAM window, and a record list holds
the live records of both straddle families (`Rv64i.StraddleRecord`); inactive records, whose
flags are all zero, contribute nothing and are omitted.

## Main definitions

* `StraddleRecord.delta`: the word a record XORs into one RAM word.
* `recordDelta`: the XOR of the deltas of every record naming a cycle.
* `recordIncrement`: the same sum as a field table, bit by bit, as the RAM value check adds it.

## Main statements

None. `Constraints/Run/Statements.lean` states that on a checked cycle `recordDelta` is the
update of the first record (`RecordDeltaOfAgreeing`).
-/

open scoped BigOperators

namespace BinaryJoltQed.Rv64i.StraddleRecord

variable {memorySize : ℕ}

/-- The word that `record` XORs into RAM word `index`: `applyIncrements` applied to the all-zero
RAM, which is its first increment $D_0$ at word $A$, its second increment $D_1$ at word $A + 1$,
and zero elsewhere. `applyIncrements` stays the only definition of the two target words. -/
def delta (record : StraddleRecord) (index : Fin memorySize) : Word :=
  record.applyIncrements (fun _ => 0) index

end BinaryJoltQed.Rv64i.StraddleRecord

namespace BinaryJoltQed.Constraints.Run

open BinaryJoltQed.Rv64i
open BinaryJoltQed.Rv64i.StraddleRecord (recordsAt)
open BinaryJoltQed.Protocol.Layout (ChunkWidths)
open BinaryJoltQed.Protocol.Tables (logKRam)

/-- The XOR, over every record of `records` that names `cycle`, of the word the record XORs into
RAM word `index` (`StraddleRecord.delta`). This is the port part of the RAM update at that cycle:
the RAM value check adds the increments of every live port record to the native increment
(`docs/book/src/04-families.md`). Records that do not
name `cycle` contribute nothing. -/
def recordDelta {memorySize : ℕ} (records : List StraddleRecord) (cycle : ℕ)
    (index : Fin memorySize) : Word :=
  ((recordsAt records cycle).map fun record => record.delta index).foldl (· ^^^ ·) 0

/-- Bit `bit` of the port update of RAM word `word` at cycle `cycle`, as a field table: the sum,
over every record naming `cycle`, of bit `bit` of the word the record XORs into `word`. In
characteristic two this is the bit of `recordDelta` embedded as 0 or 1. The configured RAM
history `ramVal` adds it to the native increment
(`crates/binary-jolt-verifier/src/stages/memory/read/ports.rs::RamReadPorts`). -/
def recordIncrement {R : Type*} [CommRing R] {T : ℕ} (widths : ChunkWidths)
    (records : List StraddleRecord) (word : Fin (2 ^ logKRam widths)) (bit : Fin 64)
    (cycle : Fin T) : R :=
  ((recordsAt records cycle.val).map fun record =>
    Protocol.Tables.ofBool ((record.delta word).getLsbD bit.val)).sum

end BinaryJoltQed.Constraints.Run
