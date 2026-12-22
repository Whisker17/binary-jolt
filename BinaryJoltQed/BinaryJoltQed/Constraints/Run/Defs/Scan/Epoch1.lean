import BinaryJoltQed.Constraints.Run.Defs.Records.Epoch1
import BinaryJoltQed.Constraints.Run.Defs.Scan
import BinaryJoltQed.Piop.Ports.History

/-!
# Configured whole runs: the epoch-1 scan from committed increments

The epoch-1 scan replays RAM from authenticated data alone. Before cycle $j + 1$, RAM is RAM
before $j$ with the native increment of $j$ at the word its RAM chunks select, when its row
stores, and with the committed update of every crossing row naming $j$ (`Epoch1.recordDelta`).
This is the port history `Piop.Ports.Epoch1.history` of these writes. A word before cycle $j$
depends only on the rows of strictly earlier cycles, so a crossing record can read its old words
from the scan before its own increment is checked.

The epoch-5 scan in `Constraints/Run/Defs/Scan.lean` adds the increments of semantic records
and stays in place until its consumers switch.

## Main definitions

* `Epoch1.nativeWrite`, `Epoch1.scanWrite`: the native and the total writes of a cycle.
* `Epoch1.scanWord`, `Epoch1.scanRam`: RAM before a cycle, by word index.
* `Epoch1.scanRead`, `Epoch1.scanFinal`: the word read at a cycle and the final RAM.
-/

namespace BinaryJoltQed.Constraints.Run.Epoch1

open BinaryJoltQed.Rv64i
open BinaryJoltQed.Protocol.Layout (ChunkWidths)
open BinaryJoltQed.Protocol.Tables (PublicRows logKRam logKBytecode)

variable {T : ℕ} (boolBits : Fin T → Fin 256 → Bool) (widths : ChunkWidths)
  (rows : List CrossingRow) (pub : PublicRows (logKRam widths) (logKBytecode widths))

/-- The native write of cycle `j` at word `k`: the increment of the cycle when its fetched row
stores and its RAM chunks select `k`, and zero otherwise and past the trace.
`crates/binary-jolt-prover/src/plane/replay.rs::ReplayEffects::apply` -/
def nativeWrite : ℕ → Piop.Ports.Ram := fun j k =>
  if h : j < T then
    if storesAt boolBits widths pub ⟨j, h⟩ = true ∧
        Protocol.Layout.ramIndex widths (boolBits ⟨j, h⟩) = k
      then incWord boolBits ⟨j, h⟩ else 0
  else 0

/-- **The writes of cycle `j`**: the native write plus the committed update of every crossing row
naming `j`. Past the trace nothing is written.
`crates/binary-jolt-prover/src/plane/replay.rs::ReplayEffects::apply` -/
def scanWrite : ℕ → Piop.Ports.Ram := fun j k =>
  if j < T then
    Piop.Ports.Epoch1.cycleWrite (nativeWrite boolBits widths pub) (rows.map crossingPort) j k
  else 0

/-- **RAM word `k` before cycle `j`** of the epoch-1 scan: the port history of the public initial
RAM under `scanWrite`. Words past the window start at zero.
`crates/binary-jolt-verifier/src/claims/val_evaluation.rs::RamValEvaluationSymbolic::output_expression` -/
def scanWord : ℕ → ℕ → Word :=
  Piop.Ports.Epoch1.history (Piop.Ports.Ram.ofFin pub.initialRam)
    (scanWrite boolBits widths rows pub)

/-- RAM before cycle `j` on the window: `scanWord` at each word of the window.
`crates/binary-jolt-verifier/src/claims/val_evaluation.rs::RamValEvaluationSymbolic::output_expression` -/
def scanRam (j : ℕ) (k : Fin (2 ^ logKRam widths)) : Word :=
  scanWord boolBits widths rows pub j k.val

/-- The word that cycle `j` reads: `scanRam` before `j` at the word the RAM chunks select, `0`
when they select no word of the window.
`crates/binary-jolt-verifier/src/claims/ram/read_checking.rs::RamReadCheckingSymbolic` -/
def scanRead (j : Fin T) : Word :=
  let k := Protocol.Layout.ramIndex widths (boolBits j)
  if h : k < 2 ^ logKRam widths then scanRam boolBits widths rows pub j.val ⟨k, h⟩ else 0

/-- The final RAM of the scan: `scanRam` after all `T` cycles.
`crates/binary-jolt-verifier/src/claims/ram/output_check.rs::RamOutputCheckSymbolic` -/
def scanFinal : Fin (2 ^ logKRam widths) → Word :=
  scanRam boolBits widths rows pub T

end BinaryJoltQed.Constraints.Run.Epoch1
