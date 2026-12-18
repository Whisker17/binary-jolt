import BinaryJoltQed.Constraints.Run.Defs.Tables

/-!
# Configured whole runs: the extractor

The extractor of a configured proof reads each cycle's fetched row with the variants of `cfg`
(`laneRow`) and applies the native update `Run.postTotal`, then XORs the update of every straddle
record naming the cycle into RAM (`recordDelta`). The RV64I extractor `Run.extract` is this
extractor at `Configuration.rv64i` with no records.

## Main definitions

* `stepWithRecords`: the native update followed by the record updates of one cycle.
* `cycleState`, `stateAt`, `extract`: the extracted states of a committed table and its records.
* `windowOf`: the RAM window of a configuration, which allows misaligned accesses exactly when the
  configuration has Zicclsm.

## Main statements

None. `Constraints/Run/Statements.lean` relates `stepWithRecords` to
`Rv64i.Configured.postWithRecord` (`ExtractionStepEq`).
-/

namespace BinaryJoltQed.Constraints.Run

open BinaryJoltQed.Rv64i
open BinaryJoltQed.Bytecode (BytecodeRow BaseWords Configuration SourceParts)
open BinaryJoltQed.Protocol.Layout (ChunkWidths)
open BinaryJoltQed.Protocol.Tables (PublicRows logKRam logKBytecode)

variable {K T : ℕ}

/-- The state after a cycle from the state `σ` before it: the native update `Run.postTotal` on
the row, base words and source parts, with the record update `recordDelta records cycle` XORed
into every RAM word. On a checked cycle this is the update `Rv64i.Configured.postWithRecord` with
the first record naming the cycle: the records naming a cycle agree, so an even number of them
cancels and an odd number gives one record's update (`ExtractionStepEq`). -/
def stepWithRecords (σ : State K) (row : BytecodeRow) (base : BaseWords) (parts : SourceParts)
    (records : List StraddleRecord) (cycle : ℕ) : State K :=
  let native := Run.postTotal σ row base parts
  { native with ram := fun index => native.ram index ^^^ recordDelta records cycle index }

/-- The state after cycle `j` of the Boolean table `boolBits` under `cfg`, from the state `σ`
before it: `stepWithRecords` on the configured fetched row `laneRow cfg`, the source parts
`Protocol.laneParts` and the base words `Run.stateBase` read from `σ` with the table's `NextPC`. -/
def cycleState (cfg : Configuration) (widths : ChunkWidths) (boolBits : Fin T → Fin 256 → Bool)
    (records : List StraddleRecord) (pub : PublicRows (logKRam widths) (logKBytecode widths))
    (j : Fin T) (σ : State (2 ^ logKRam widths)) : State (2 ^ logKRam widths) :=
  let row := laneRow cfg boolBits widths pub j
  let parts := Protocol.laneParts boolBits widths j
  let nextPc := Protocol.wordOf fun i =>
    Protocol.Tables.nextPC widths (Protocol.boolTable boolBits) pub i j
  stepWithRecords σ row (Run.stateBase σ row parts nextPc) parts records j.val

/-- The extracted state before cycle `n`: `Run.initialState pub` at 0, then `cycleState` at each
cycle below `T`, and the state after the last cycle past `T`. -/
def stateAt (cfg : Configuration) (widths : ChunkWidths) (boolBits : Fin T → Fin 256 → Bool)
    (records : List StraddleRecord) (pub : PublicRows (logKRam widths) (logKBytecode widths)) :
    ℕ → State (2 ^ logKRam widths)
  | 0 => Run.initialState pub
  | n + 1 =>
    if h : n < T then cycleState cfg widths boolBits records pub ⟨n, h⟩
      (stateAt cfg widths boolBits records pub n)
    else stateAt cfg widths boolBits records pub n

/-- **The configured trace extractor.** The machine trace that the committed table `bits` over
$T=2^{\mathit{logT}}$ cycles, the straddle records `records` and the public rows `pub`
determine under `cfg`: state `j` is `stateAt` at `j` on the Boolean reading `Run.boolOf bits`. -/
def extract {F : Type*} [DecidableEq F] [One F] {logT : ℕ} (cfg : Configuration)
    (widths : ChunkWidths) (bits : Fin (2 ^ logT) → Fin 256 → F) (records : List StraddleRecord)
    (pub : PublicRows (logKRam widths) (logKBytecode widths)) :
    Fin (2 ^ logT + 1) → State (2 ^ logKRam widths) :=
  fun j => stateAt cfg widths (Run.boolOf bits) records pub j.val

/-- The RAM window of $2^a$ doublewords at `lowestAddress` under `cfg`: `Run.windowOf` with
misaligned accesses allowed exactly when `cfg` has Zicclsm. The Zicclsm lines accept misaligned
accesses (`Rv64i.Configured.CycleSoundZicclsm` needs `Window.zicclsm`), and the base lines check
alignment. -/
def windowOf (cfg : Configuration) (a : ℕ) (lowestAddress : Word)
    (aligned : lowestAddress.toNat % 8 = 0) (fits : lowestAddress.toNat + 8 * 2 ^ a ≤ 2 ^ 64) :
    Window (2 ^ a) :=
  ⟨lowestAddress, aligned, fits, cfg.zicclsm⟩

end BinaryJoltQed.Constraints.Run
