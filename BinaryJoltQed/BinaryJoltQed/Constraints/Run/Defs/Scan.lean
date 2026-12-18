import BinaryJoltQed.Constraints.Run.Defs.Extract

/-!
# Configured whole runs: the record-aware RAM scan

The executable scan `Exec.scan` replays the RAM of an RV64I proof word by word: before cycle
`j + 1`, RAM is RAM before `j` with the native increment XORed into the stored word. The
configured scan also XORs the update of every straddle record naming `j` (`recordDelta`). It reads
a Boolean table directly, with one RAM word per cycle selected by the RAM chunks.

## Main definitions

* `storesAt`, `incWord`: the store bit of the fetched row and the native increment of a cycle.
* `scanRam`: RAM before a cycle, with record updates.
* `scanRead`, `scanFinal`: the word read at a cycle and the final RAM.

## Main statements

None. `Constraints/Run/Statements.lean` states that the scan agrees with the configured RAM
history (`ScanAgreesWithHistory`) and with the configured extractor (`ScanAgreesWithExtract`).
-/

namespace BinaryJoltQed.Constraints.Run

open BinaryJoltQed.Rv64i
open BinaryJoltQed.Protocol.Layout (ChunkWidths)
open BinaryJoltQed.Protocol.Tables (PublicRows logKRam logKBytecode)

variable {T : ℕ} (boolBits : Fin T → Fin 256 → Bool) (widths : ChunkWidths)
  (records : List StraddleRecord) (pub : PublicRows (logKRam widths) (logKBytecode widths))

/-- The store bit of the bytecode row that cycle `j` fetches, `false` when the bytecode chunks
name no row. -/
def storesAt (j : Fin T) : Bool :=
  let k := Protocol.Layout.bytecodeIndex widths (boolBits j)
  if h : k < 2 ^ logKBytecode widths then pub.store ⟨k, h⟩ else false

/-- The native increment of cycle `j`: columns 0–63 of its row. -/
def incWord (j : Fin T) : Word :=
  BitVec.ofFnLE fun i : Fin 64 => boolBits j ⟨i.val, by omega⟩

/-- RAM word `k` before cycle `j` of the record-aware scan: the public initial RAM at `j = 0`;
before `j + 1`, the word before `j`, XOR the native increment when cycle `j` stores to word `k`
(the RAM chunks select `k`), XOR the update of every record naming `j` (`recordDelta`). Past the
trace the words stay. -/
def scanRam : ℕ → Fin (2 ^ logKRam widths) → Word
  | 0 => pub.initialRam
  | j + 1 => fun k =>
    if h : j < T then
      scanRam j k ^^^
        (if storesAt boolBits widths pub ⟨j, h⟩ = true ∧
            Protocol.Layout.ramIndex widths (boolBits ⟨j, h⟩) = k.val
          then incWord boolBits ⟨j, h⟩ else 0) ^^^
        recordDelta records j k
    else scanRam j k

/-- The word that cycle `j` reads: `scanRam` before `j` at the word the RAM chunks select, `0`
when they select no word of the window. -/
def scanRead (j : Fin T) : Word :=
  let k := Protocol.Layout.ramIndex widths (boolBits j)
  if h : k < 2 ^ logKRam widths then scanRam boolBits widths records pub j.val ⟨k, h⟩ else 0

/-- The final RAM of the scan: `scanRam` after all `T` cycles. -/
def scanFinal : Fin (2 ^ logKRam widths) → Word :=
  scanRam boolBits widths records pub T

end BinaryJoltQed.Constraints.Run
