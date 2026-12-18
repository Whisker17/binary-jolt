import BinaryJoltQed.Constraints.Run.Defs.Routes

/-!
# Configured whole runs: every constraint entry

## Main definitions

* `ConstraintEquations`: every entry of a configured proof.

## Main statements

None. `Machine/Run/Statements.lean` states extraction soundness and completeness against
`ConstraintEquations`.
-/

namespace BinaryJoltQed.Constraints.Run

open BinaryJoltQed.Rv64i
open BinaryJoltQed.Bytecode (Configuration)
open BinaryJoltQed.Protocol.Layout (ChunkWidths)
open BinaryJoltQed.Protocol.Tables (PublicRows logKRam logKBytecode)

/-- The ideal entries of a configured proof under configuration `cfg`, with committed table
`bits` over $T=2^{\mathit{logT}}$ cycles, live straddle records `records` and configured routes
`routes`. The fields that read the fetched row, the RAM history, the records, the routes or the
variant selectors are the configured entries; the others are the entries of
`Protocol.ConstraintEquations`, whose batches the docstrings name. As for
`Protocol.ConstraintEquations`, no theorem derives these entries from verifier acceptance. -/
structure ConstraintEquations {F : Type*} [Field F] [CharP F 2] {logT : ℕ} (cfg : Configuration)
    (widths : ChunkWidths) (bits : Fin (2 ^ logT) → Fin 256 → F) (records : List StraddleRecord)
    (pub : PublicRows (logKRam widths) (logKBytecode widths)) (lowestAddress : Word)
    (routes : ConfiguredRoutes cfg) (panic : Bool) (r₆ : Fin logT → F)
    (claimedRow : Fin Protocol.Layout.width → F) : Prop where
  /-- Batch `spartan.outer`: the configured lane rows hold. -/
  laneRows : LaneRowsHold cfg widths bits records pub lowestAddress
  /-- Batch `router.slots`: the configured routed witness is the lane witness plus the crossing
  term of control bit 3, before the record parity cancels it. -/
  routedWitness : RoutedWitnessIdentity cfg widths bits records pub lowestAddress routes
  /-- The integer records hold. -/
  integerRecords : IntegerRecordsHold cfg widths bits records pub
  /-- The straddle records satisfy their obligations. -/
  straddleRecords : StraddleRecordsHold cfg widths bits records pub
  /-- Batch `router.cycles`: the position chunks select one position below 64. -/
  position : Protocol.PositionSelected bits
  /-- Batch `router.cycles`: the bytecode chunks select one public row. -/
  bytecodeRow : Protocol.BytecodeRowSelected widths bits
  /-- Batch `router.cycles`: the register reads. -/
  registerReads : Protocol.RegisterReads widths bits pub
  /-- Batch `router.cycles`: the register write. -/
  registerWrite : Protocol.RegisterWrite widths bits pub
  /-- Batch `router.cycles`: the RAM access with record increments. -/
  ramAccess : RamAccess widths bits records pub
  /-- Batch `router.cycles`: the shifted PC column equals `NextPC`. -/
  pcSuccessor : Protocol.PcSuccessor widths bits pub
  /-- Batch `router.cycles`: the claimed row is the column evaluation at `r₆`. -/
  columnClaims : Protocol.ColumnClaimsCorrect bits r₆ claimedRow
  /-- Batch `memory.read`: the final RAM with record increments agrees with the outputs. -/
  outputs : OutputsAgree widths bits records pub
  /-- Batch `memory.value`: registers start at zero and RAM at the public initial words. -/
  initialMemory : Protocol.InitialMemory widths bits pub
  /-- Batch `memory.bytecode`: the entry PC. -/
  entryPc : Protocol.EntryPc widths bits pub
  /-- Batch `memory.bytecode`: the final row halts under `cfg`. -/
  finalRow : FinalRowHalts cfg widths pub panic
  /-- Batch `reduce.cycles`: every chunk is one-hot. -/
  chunksOneHot : Protocol.ChunksOneHot widths bits
  /-- Batch `reduce.cycles`: the RAM chunks select one word. -/
  ramWord : Protocol.RamWordSelected widths bits
  /-- Every committed entry is 0 or 1. -/
  commitment : Protocol.BitsBoolean bits

end BinaryJoltQed.Constraints.Run
