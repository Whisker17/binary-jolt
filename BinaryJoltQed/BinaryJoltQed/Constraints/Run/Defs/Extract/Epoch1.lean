import BinaryJoltQed.Constraints.Run.Defs.Scan.Epoch1
import BinaryJoltQed.Constraints.Run.Defs.Extract

/-!
# Configured whole runs: semantic records after the scan

Epoch 1 commits no old word and no store source, so the extractor builds each semantic crossing
record from data it already has. It first runs the scan of committed increments
(`Epoch1.scanWord`). A crossing row then becomes a semantic record whose old words are the scan
before the row's cycle at its base word and the next word, and whose store source is the
cycle's `RdPreValue`. Reconstruction assumes nothing about the row: it is defined for every row
whose class straddles, and the obligations of the record are separate premises.

A reconstructed store record has its own semantic increment, computed from these old words and
source. It equals the committed $\Delta$ exactly when the crossing value check holds
(`Epoch1.DeltasMatch`). Under that equality the epoch-5 definitions on the reconstructed records
agree with the epoch-1 definitions on the rows.

The extractor itself applies the committed updates: each step is the native update followed by
the committed record update of the cycle.

## Main definitions

* `Epoch1.rdPreAt`: the `RdPreValue` of a cycle of the table.
* `Epoch1.reconstruct`, `Epoch1.records`: the semantic record of a row and of every row.
* `Epoch1.RowsStraddle`, `Epoch1.DeltasMatch`: every class straddles, and every committed
  store $\Delta$ is the reconstructed increment.
* `Epoch1.stepWithRecords`, `Epoch1.cycleState`, `Epoch1.stateAt`, `Epoch1.extract`: the
  extracted states with committed updates.
-/

namespace BinaryJoltQed.Constraints.Run.Epoch1

open BinaryJoltQed.Rv64i
open BinaryJoltQed.Bytecode (BytecodeRow BaseWords Configuration SourceParts straddles)
open BinaryJoltQed.Protocol.Layout (ChunkWidths)
open BinaryJoltQed.Protocol.Tables (PublicRows logKRam logKBytecode)

variable {T : ℕ} (boolBits : Fin T → Fin 256 → Bool) (widths : ChunkWidths)
  (pub : PublicRows (logKRam widths) (logKBytecode widths)) (rows : List CrossingRow)

/-- The `RdPreValue` of cycle `cycle` read from the table, and zero past the trace. A store
record's source is this word.
`crates/binary-jolt-verifier/src/bitz/bridge/straddle.rs::ValuePoint::register` -/
def rdPreAt (cycle : ℕ) : Word :=
  if h : cycle < T then (Protocol.laneBase boolBits widths pub ⟨cycle, h⟩).rdPreValue else 0

/-- **The semantic record of a crossing row**, when its class straddles: the row's cycle, class
and base word, the old words that the scan `Epoch1.scanWord rows` gives before the cycle at the
base word and the next word, and for a store the cycle's `RdPreValue` as source. A load gets
source zero, as its committed part has (`StraddleRecord.committed`). Nothing about the row is
assumed.
`crates/binary-jolt-verifier/src/stages/router/cycles/straddle.rs::StraddleValues::members` -/
def reconstruct (row : CrossingRow) : Option StraddleRecord :=
  if h : straddles row.1.kind.width row.1.offset = true then
    let scan := scanWord boolBits widths rows pub row.2.cycle
    some (row.2.lift row.1 h (scan row.2.baseWord) (scan (row.2.baseWord + 1))
      (if row.1.kind.isStore then rdPreAt boolBits widths pub row.2.cycle else 0))
  else none

/-- The semantic records of the rows whose class straddles, in row order.
`crates/binary-jolt-verifier/src/stages/router/cycles/straddle.rs::StraddleValues::members` -/
def records : List StraddleRecord :=
  rows.filterMap (reconstruct boolBits widths pub rows)

/-- Every row's class straddles, as every class of `Piop.Straddle.Family.pairs` does.
`crates/binary-jolt-arith/src/straddle.rs::Family::pairs` -/
def RowsStraddle : Prop :=
  ∀ row ∈ rows, straddles row.1.kind.width row.1.offset = true

/-- **The committed increments are the reconstructed ones**: every store row's committed
$\Delta$, zero when absent, is the increment of both lanes of its reconstructed record. The
crossing value check establishes this equation bit by bit on the RAM words it reads before each
cycle. A load has no increment, so a load row is not constrained: its $\Delta$ field enters
neither its port (`Piop.Ports.Epoch1.ofCrossing`) nor the value check.
`crates/binary-jolt-verifier/src/bitz/bridge/straddle.rs::ValuePoint::register`,
`crates/binary-jolt-verifier/src/stages/reduce/ports/direction/straddle.rs::StraddlePort::delta` -/
def DeltasMatch : Prop :=
  ∀ row ∈ rows, row.1.kind.isStore = true → ∀ record,
    reconstruct boolBits widths pub rows row = some record →
      row.2.delta.getD 0 = Piop.Straddle.deltaPair record

/-- The state after a cycle from the state `σ` before it: the native update `Run.postTotal`,
with the committed record update `Epoch1.recordDelta rows cycle` XORed into every RAM word.
`crates/binary-jolt-prover/src/plane/replay.rs::ReplayEffects::apply` -/
def stepWithRecords {K : ℕ} (σ : State K) (row : BytecodeRow) (base : BaseWords)
    (parts : SourceParts) (rows : List CrossingRow) (cycle : ℕ) : State K :=
  let native := Run.postTotal σ row base parts
  { native with ram := fun index => native.ram index ^^^ recordDelta rows cycle index }

/-- The state after cycle `j` of the Boolean table `boolBits` under `cfg`, from the state `σ`
before it: `Epoch1.stepWithRecords` on the configured fetched row, as in `Run.cycleState`.
`crates/binary-jolt-prover/src/plane/replay.rs::ReplayEffects::apply` -/
def cycleState (cfg : Configuration) (j : Fin T) (σ : State (2 ^ logKRam widths)) :
    State (2 ^ logKRam widths) :=
  let row := laneRow cfg boolBits widths pub j
  let parts := Protocol.laneParts boolBits widths j
  let nextPc := Protocol.wordOf fun i =>
    Protocol.Tables.nextPC widths (Protocol.boolTable boolBits) pub i j
  stepWithRecords σ row (Run.stateBase σ row parts nextPc) parts rows j.val

/-- The extracted state before cycle `n`: `Run.initialState pub` at 0, then
`Epoch1.cycleState` at each cycle below `T`, and the state after the last cycle past `T`.
`crates/binary-jolt-prover/src/plane/replay.rs::ReplayEffects::apply` -/
def stateAt (cfg : Configuration) : ℕ → State (2 ^ logKRam widths)
  | 0 => Run.initialState pub
  | n + 1 =>
    if h : n < T then cycleState boolBits widths pub rows cfg ⟨n, h⟩ (stateAt cfg n)
    else stateAt cfg n

/-- **The epoch-1 configured trace extractor.** The machine trace that the committed table `bits`
over $T=2^{\mathit{logT}}$ cycles, the crossing rows `rows` and the public rows `pub` determine
under `cfg`: state `j` is `Epoch1.stateAt` at `j` on the Boolean reading `Run.boolOf bits`.
`crates/binary-jolt-prover/src/plane/replay.rs::ReplayEffects::apply` -/
def extract {F : Type*} [DecidableEq F] [One F] {logT : ℕ} (cfg : Configuration)
    (widths : ChunkWidths) (bits : Fin (2 ^ logT) → Fin 256 → F) (rows : List CrossingRow)
    (pub : PublicRows (logKRam widths) (logKBytecode widths)) :
    Fin (2 ^ logT + 1) → State (2 ^ logKRam widths) :=
  fun j => stateAt (Run.boolOf bits) widths pub rows cfg j.val

end BinaryJoltQed.Constraints.Run.Epoch1
