import BinaryJoltQed.Protocol.Constraints.Entries

/-!
# Constraint entries: grouped by batch

`ConstraintEquations`, the entries grouped under batch names in wire order, and
`IdealTrace`.

The conventions are those of `Protocol/Constraints.lean`.
-/

open scoped BigOperators

namespace BinaryJoltQed.Protocol

open Layout (ChunkWidths)
open Tables (PublicRows logKRam logKBytecode)
open BinaryJoltQed.Bytecode (BytecodeRow BaseWords SourceParts Configuration Variant)

/-! ## The entries grouped by batch -/

section Batches

variable {F : Type*} [Field F] [CharP F 2] {logT : ℕ}

/-- **Batch `spartan.outer`** (`SpartanOuter`, $(6+t)\times3$): the zero check of the packed
lane relation $A\cdot B+C=0$ (`Tables.laneA`, `Tables.laneB`, `Tables.laneC`) over 64 rows and
all cycles. It reduces the lane rows to three factor claims at a row point $\rho_1$ and a cycle
point $r_1$. The ideal entry `LaneRowsHold` follows from vanishing at every batch point under
`RoutedWitnessMatches` (`SpartanOuter.laneRowsHold_of_sum_summand_eq_zero`). -/
structure SpartanOuterEntries (widths : ChunkWidths) (bits : Fin (2 ^ logT) → Fin 256 → F)
    (pub : PublicRows (logKRam widths) (logKBytecode widths))
    (lowestAddress : BitVec 64) : Prop where
  /-- The lane rows hold at every cycle. -/
  laneRows : LaneRowsHold widths bits pub lowestAddress

/-- **Batch `router.slots`** (`RouterShort`, $17\times2$): combines the three lane-factor
claims and reduces them, through the route tensors, to the five router fold claims.
`RoutedWitnessMatches` is the pointwise routing premise. Deriving it from verifier acceptance
remains open. -/
structure RouterSlotsEntries (widths : ChunkWidths) (bits : Fin (2 ^ logT) → Fin 256 → F)
    (pub : PublicRows (logKRam widths) (logKBytecode widths)) (lowestAddress : BitVec 64) :
    Prop where
  /-- The routed witness equals the lane witness column at every routed column and cycle. -/
  routedWitness : RoutedWitnessMatches widths bits pub lowestAddress

/-- **Batch `router.cycles`** (the five `RouterCycle` members, $t\times5$): reduces the five
fold claims to claims on the read words, the fetched fields and the committed functionals at
the cycle point $r_3$. One-hot chunks imply `PositionSelected` and `BytecodeRowSelected`, and
`Tables.nextPC` gives `PcSuccessor` by definition. `ColumnClaimsCorrect` concerns the terminal
point of `reduce.cycles` and the final opening. -/
structure RouterCyclesEntries (widths : ChunkWidths) (bits : Fin (2 ^ logT) → Fin 256 → F)
    (pub : PublicRows (logKRam widths) (logKBytecode widths)) (r₆ : Fin logT → F)
    (claimedRow : Fin Layout.width → F) : Prop where
  /-- The position chunks select one position below 64. -/
  position : PositionSelected bits
  /-- The bytecode chunks select one public row. -/
  bytecodeRow : BytecodeRowSelected widths bits
  /-- The register indicators are one-hot and the read words equal the register history. -/
  registerReads : RegisterReads widths bits pub
  /-- Register zero holds zero and the destination register takes the write word. -/
  registerWrite : RegisterWrite widths bits pub
  /-- One RAM word per cycle is read and updated, within the address bounds. -/
  ramAccess : RamAccess widths bits pub
  /-- The shifted PC column equals `NextPC`. -/
  pcSuccessor : PcSuccessor widths bits pub
  /-- The claimed row `claimedRow` is the true column evaluation at the terminal point `r₆`. -/
  columnClaims : ColumnClaimsCorrect bits r₆ claimedRow

/-- **Batch `memory.read`** (`RegistersReadChecking`, `RamReadChecking`, `RamOutputCheck`,
$(a+t)\times3$): the register and RAM read checks and the sampled final I/O zero check
associated with `OutputsAgree`. -/
structure MemoryReadEntries (widths : ChunkWidths) (bits : Fin (2 ^ logT) → Fin 256 → F)
    (pub : PublicRows (logKRam widths) (logKBytecode widths)) : Prop where
  /-- The final RAM agrees with the public I/O words under the I/O mask. -/
  outputs : OutputsAgree widths bits pub

/-- **Batch `memory.value`** (`RegistersValEvaluation`, `RamValEvaluation`, $t\times4$): the
register and RAM histories from the initial values and the gated increments.
`InitialMemory` follows from the history definitions at cycle zero. -/
structure MemoryValueEntries (widths : ChunkWidths) (bits : Fin (2 ^ logT) → Fin 256 → F)
    (pub : PublicRows (logKRam widths) (logKBytecode widths)) : Prop where
  /-- At cycle zero the registers are zero and RAM holds the public initial words. -/
  initialMemory : InitialMemory widths bits pub

/-- **Batch `memory.bytecode`** (`BytecodeReadAddress`, $b\times2$): the public bytecode
lookup over the address variables, including the entry, successor and final-row membership
terms associated with `EntryPc` and `FinalRowHalts`. -/
structure MemoryBytecodeEntries (widths : ChunkWidths) (bits : Fin (2 ^ logT) → Fin 256 → F)
    (pub : PublicRows (logKRam widths) (logKBytecode widths)) (panic : Bool) : Prop where
  /-- The PC fetched at cycle zero is the entry PC. -/
  entryPc : EntryPc widths bits pub
  /-- The PC range fits and the final PC names a valid halt row of the kind `panic` selects. -/
  finalRow : FinalRowHalts widths pub panic

/-- **Batch `reduce.cycles`** (`BytecodeReadCycle`, `RamRaProduct`, `BitsReduction`,
`ChunkMirror`, $t\times\max(d_b+1,d_a+1,2,3)$): reduces every remaining claim and the chunk
mirror residuals to the committed row at $r_6$. Here $d_a$ and $d_b$ are the numbers of RAM
and bytecode chunks. `ChunkMirror` compares a weighted sum of mirror products at the sampled
points with the corresponding weighted target. `ChunksOneHot` concerns each full residual
polynomial, and one-hot RAM chunks imply `RamWordSelected`. -/
structure ReduceCyclesEntries (widths : ChunkWidths) (bits : Fin (2 ^ logT) → Fin 256 → F) : Prop where
  /-- Every chunk's restored vector is the indicator of one digit. -/
  chunksOneHot : ChunksOneHot widths bits
  /-- The RAM chunks select one word index below $2^a$. -/
  ramWord : RamWordSelected widths bits

/-- The ideal entries for RV64I extraction, grouped under batch names in wire order
(`spartan.outer`, `router.slots`, `router.cycles`, `memory.read`, `memory.value`,
`memory.bytecode`, `reduce.cycles`), then the commitment premise `BitsBoolean`. The parameters are
the layout `widths`, the committed table `bits` over $T=2^{\mathit{logT}}$ cycles, the public rows
`pub`, the lowest RAM byte address `lowestAddress` (which, with `widths`, fixes the route tensor of
`RoutedWitnessMatches`), the panic bit `panic` of `FinalRowHalts`, and the terminal
cycle point of `reduce.cycles` `r₆` with the claimed committed row `claimedRow` of
`ColumnClaimsCorrect`. The protected lift adds `ProtectedStoresKeep` separately. No theorem
derives these equations from verifier acceptance. -/
structure ConstraintEquations (widths : ChunkWidths) (bits : Fin (2 ^ logT) → Fin 256 → F)
    (pub : PublicRows (logKRam widths) (logKBytecode widths)) (lowestAddress : BitVec 64)
    (panic : Bool) (r₆ : Fin logT → F) (claimedRow : Fin Layout.width → F) : Prop where
  /-- Batch `spartan.outer`. -/
  spartanOuter : SpartanOuterEntries widths bits pub lowestAddress
  /-- Batch `router.slots`. -/
  routerSlots : RouterSlotsEntries widths bits pub lowestAddress
  /-- Batch `router.cycles`. -/
  routerCycles : RouterCyclesEntries widths bits pub r₆ claimedRow
  /-- Batch `memory.read`. -/
  memoryRead : MemoryReadEntries widths bits pub
  /-- Batch `memory.value`. -/
  memoryValue : MemoryValueEntries widths bits pub
  /-- Batch `memory.bytecode`. -/
  memoryBytecode : MemoryBytecodeEntries widths bits pub panic
  /-- Batch `reduce.cycles`. -/
  reduceCycles : ReduceCyclesEntries widths bits
  /-- Every committed entry is 0 or 1. This is the commitment premise, which no batch checks. -/
  commitment : BitsBoolean bits

end Batches

/-! ## The ideal trace -/

/-- A partial relation on a fixed committed table. It states only four facts at
Boolean points, namely one-hot chunks, the lane rows, output agreement and the entry PC. The
table has the protocol trace size $T=2^{\mathit{logT}}$. Hence cycle zero exists, and the entry fact
is stated at it. Rust also requires $\mathit{logT}\ge1$ (`geometry_for_layout`,
`proof/schedule.rs::geometry_for_layout`); no field needs it. -/
structure IdealTrace {F : Type*} [Field F] [CharP F 2] {logT : ℕ} (widths : ChunkWidths)
    (bits : Fin (2 ^ logT) → Fin 256 → F) (pub : PublicRows (logKRam widths) (logKBytecode widths))
    (lowestAddress : BitVec 64) : Prop where
  /-- Every chunk of every cycle is one-hot. -/
  oneHot : ChunksOneHot widths bits
  /-- Every lane row holds at every cycle. -/
  rows : LaneRowsHold widths bits pub lowestAddress
  /-- The final RAM agrees with the public I/O words under the I/O mask. -/
  outputs : OutputsAgree widths bits pub
  /-- The PC fetched at cycle zero is the entry PC. -/
  entry : EntryPc widths bits pub


end BinaryJoltQed.Protocol
