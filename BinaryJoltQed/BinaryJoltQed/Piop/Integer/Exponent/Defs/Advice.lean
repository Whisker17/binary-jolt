import BinaryJoltQed.Piop.Integer.Exponent.Defs.Interface

/-!
# Advice reads on the configured table

An advice word has 32 or 64 bits. In a mixed layout the upper halves of the wide words
occupy either the odd cells of each word or a separate upper segment. That segment has one
rectangle per dyadic span of the reserved wide records.
In an interleaved layout a narrow word reads only its even cells. Its odd cells have zero weight.
Their committed contents therefore never change a read.

## Main definitions

* `AdvicePlacement`, `AdvicePlacement.read`: the cells and the field element read at a bit.
* `AdvicePlacement.tensorWeight`, `AdvicePlacement.tensorValue`: the physical functional.
* `AdvicePlacement.outputLanguage`: the pending claims with physical advice endpoints.
* `AdvicePlacement.queryLanguage`: the product and parity conditions on those reads.
* `AdvicePlacement.projectedQueryLanguage`, `AdvicePlacement.projectedOutputLanguage`: the
  logical languages on projecting tables, and the physical ones elsewhere.

## Main results

`AdviceTensorEq` in `Statements.lean` identifies the tensor sum with the endpoint evaluation.
`NarrowAdviceIgnoresOddCells` states that the odd cells of narrow interleaved words never
change a claim.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Integer

open BF128Ghash Records

/-- A row and a column of the configured Boolean table. -/
abbrev ConfiguredCell (logRows : ℕ) := Fin (2 ^ logRows) × Fin 256

/-- The active record tiles and the maps from the placement rectangles into the configured
table. The reserved capacities fix the word width. They fix the storage mode together with
the placement's interleaving choice. A rebind of the live counts changes neither. The live
tiles only decide which ranks hold records. The word map includes the choice of span for the global
rank. The upper map takes a compact upper slot, including the choice of upper span, and is
unused when the two halves share a word.
`crates/binary-jolt-arith/src/integer/advice.rs::AdviceLayout`,
`crates/binary-jolt-arith/src/integer/placement.rs::RecordPlacement` -/
structure AdvicePlacement (sources : LeafSources) where
  /-- The number of coordinates of a global record rank. -/
  logRecords : ℕ
  /-- The active tiles of the committed records, independent of the logical bit layout. -/
  tiles : List SharedTile
  /-- Each active record has exactly one rank. -/
  admitted : TilesAdmitted sources.layout.counts logRecords tiles
  /-- Whether the placement permits interleaving within a word.
  `crates/binary-jolt-arith/src/integer/placement.rs::RecordPlacementImage` -/
  allowInterleaving : Bool
  /-- The reserved records of each opcode, fixed before the live counts are bound.
  `crates/binary-jolt-arith/src/integer/placement.rs::RecordPlacement::capacities` -/
  capacities : MOpcode → ℕ
  /-- Every live tile belongs to an opcode with reserved records.
  `crates/binary-jolt-arith/src/integer/placement.rs::RecordPlacement::with_live_counts` -/
  reserved : ∀ tile ∈ tiles, capacities tile.opcode ≠ 0
  /-- The shared rectangle's cell at a global rank and a word offset. -/
  wordCell : ℕ → ℕ → ConfiguredCell sources.logRows
  /-- The separate segment's cell at a compact upper slot and a bit offset.
  `crates/binary-jolt-arith/src/integer/placement.rs::RecordPlacement::upper_span` -/
  upperCell : ℕ → ℕ → ConfiguredCell sources.logRows

namespace AdvicePlacement

variable {sources : LeafSources} (placement : AdvicePlacement sources)

/-- The narrowest reserved word sets the width of the shared part, so a rebind to fewer
live classes keeps it.
`crates/binary-jolt-arith/src/integer/advice.rs::AdviceLayout::new` -/
def sharedWidth : ℕ :=
  if MOpcode.all.any (fun opcode => opcode.width == 32 && placement.capacities opcode != 0)
  then 32 else 64

/-- Interleave only when the placement permits it, both widths are reserved, and the reserved
wide records round up to the same capacity as all reserved records. In a mixed M layout both
halves have 32 bits.
The live counts do not enter, so a rebind keeps the mode.
`crates/binary-jolt-arith/src/integer/advice.rs::AdviceLayout::new` -/
def inWord : Bool :=
  let reserved := (MOpcode.all.map placement.capacities).sum
  let wide := ((MOpcode.all.filter fun opcode => placement.sharedWidth < opcode.width).map
    placement.capacities).sum
  placement.allowInterleaving && wide != 0 && Nat.clog 2 wide == Nat.clog 2 reserved

/-- The compact upper slot of a wide record in the separate segment. Only live wide records
before this rank take a slot. The minimum counts just the preceding part of the current
tile.
`crates/binary-jolt-arith/src/integer/advice.rs::AdviceLayout::upper_rank` -/
def upperSlot (rank : ℕ) : ℕ :=
  (placement.tiles.map fun tile =>
    if placement.sharedWidth < tile.opcode.width then
      min (rank - tile.offset) (2 ^ tile.logSize)
    else 0).sum

/-- The Boolean cell of a logical advice bit within the opcode's width.
`crates/binary-jolt-arith/src/integer/advice.rs::AdviceLayout::word_cell` -/
def bitCell (rank bit : ℕ) : ConfiguredCell sources.logRows :=
  let shared := placement.sharedWidth
  if placement.inWord then placement.wordCell rank (2 * (bit % shared) + bit / shared)
  else if bit < shared then placement.wordCell rank bit
  else placement.upperCell (placement.upperSlot rank) (bit - shared)

/-- A narrow interleaved word reads only its even cells: the verifier fixes the low coordinate
of the word to the Boolean vertex 0.
`crates/binary-jolt-verifier/src/bitz/front.rs::advice_claims`,
`crates/binary-jolt-verifier/src/stages/reduce/cycles/family.rs::Window::vertex` -/
def readsEvenCells (opcode : MOpcode) : Bool :=
  placement.inWord && opcode.width == placement.sharedWidth

/-- Read one configured cell as a field element. -/
def cellValue (data : sources.bundle.Data) (cell : ConfiguredCell sources.logRows) :
    ConcreteBF128Ghash :=
  bitValue (data cell.1 cell.2)

/-- The advice bit read at a rank: the committed cell of the logical bit within the opcode's
width, and zero outside it. A narrow interleaved word reads its even cell only.
`crates/binary-jolt-verifier/src/bitz/front.rs::advice_claims` -/
def read (data : sources.bundle.Data) (opcode : MOpcode) (rank bit : ℕ) : ConcreteBF128Ghash :=
  if bit < opcode.width then cellValue data (placement.bitCell rank bit) else 0

/-- The logical record projection reads the low and any active upper cells. It imposes no
condition on the unused odd cells of narrow records. No advice claim reads those cells. -/
def ProjectsAdvice (data : sources.bundle.Data) : Prop :=
  ∀ tile ∈ placement.tiles, ∀ offset < 2 ^ tile.logSize, ∀ bit < tile.opcode.width,
    let cell := placement.bitCell (tile.offset + offset) bit
    (sources.records data tile.opcode (tile.localStart + offset)).advice.toNat.testBit bit =
      data cell.1 cell.2

/-- The weight on one cell of a shared word. A narrow interleaved word puts the logical weight
of bit $j$ on cell $2j$ and zero on every odd cell. A wide interleaved word alternates the low
and upper logical weights. Without interleaving the cells carry the logical weights in order.
`crates/binary-jolt-verifier/src/bitz/front.rs::advice_claims`,
`crates/binary-jolt-verifier/src/stages/reduce/cycles/family.rs::Window::vertex` -/
def wordWeight (opcode : MOpcode) (weight : ℕ → ConcreteBF128Ghash) (cell : ℕ) :
    ConcreteBF128Ghash :=
  if placement.readsEvenCells opcode then
    if cell % 2 = 0 then weight (cell / 2) else 0
  else if placement.inWord then weight ((cell % 2) * placement.sharedWidth + cell / 2)
  else weight cell

/-- The sum of Rust's tensor reads at a configured cell. The record and bit weights already
include the tensor coefficients and record windows. The second sum is empty for a narrow
record and absent when the upper half is in the word.
`crates/binary-jolt-verifier/src/bitz/front.rs::advice_claims` -/
def tensorWeight (claim : OriginalClaim sources) (cell : ConfiguredCell sources.logRows) :
    ConcreteBF128Ghash :=
  let shared := placement.sharedWidth
  let stride := if placement.inWord then 2 * shared else shared
  ∑ rank : Fin (2 ^ placement.logRecords),
    let weight := claim.onTiles placement.tiles rank
    (∑ offset ∈ Finset.range stride,
      if placement.wordCell rank offset = cell then
        placement.wordWeight claim.piece.opcode weight offset else 0) +
    if placement.inWord then 0
    else ∑ offset ∈ Finset.range (claim.piece.opcode.width - shared),
      if placement.upperCell (placement.upperSlot rank) offset = cell then
        weight (shared + offset) else 0

/-- The advice tensor evaluated on the whole configured table. -/
def tensorValue (claim : OriginalClaim sources) (data : sources.bundle.Data) :
    ConcreteBF128Ghash :=
  ∑ row, ∑ column, placement.tensorWeight claim (row, column) * bitValue (data row column)

/-- The same functional in global record coordinates, before pushing the weights onto cells. -/
def endpointValue (claim : OriginalClaim sources) (data : sources.bundle.Data) :
    ConcreteBF128Ghash :=
  Bridge.virtualClaim (claim.endpointWeight placement.logRecords placement.tiles)
    fun rank bit => placement.read data claim.piece.opcode rank bit

/-- The value of a pending piece. The advice functional reads physical cells. Native
sources and the decoder use the opcode's record projection. -/
def sourceValue (claim : OriginalClaim sources) (data : sources.bundle.Data) :
    ConcreteBF128Ghash :=
  if claim.piece.source = .word .advice then placement.tensorValue claim data
  else sources.sourceSum data claim.piece claim.weight

variable {schedule : ExponentSchedule sources.system.logBits}

/-- The pending claims with the advice pieces evaluated by their physical tensor reads.
All other pieces use the original record projections and the same auxiliary payload. -/
def ClaimsHold (claims : ExponentClaims sources schedule) (data : sources.bundle.Data)
    (payload : schedule.AuxiliaryPayload) : Prop :=
  (∀ index, claims.original index = placement.sourceValue (claims.boundPiece index) data) ∧
    ∀ level, (claims.auxiliary level).Holds payload

/-- The exponent output language on the original table and the optional payload. -/
def outputLanguage (schedule : ExponentSchedule sources.system.logBits) :
    Set (ExponentClaims sources schedule × (exponentOracles sources schedule).Data) :=
  {output | placement.ClaimsHold output.1
    (configuredData sources schedule schedule.hasAuxiliary output.2)
    (auxiliaryData sources schedule schedule.hasAuxiliary output.2)}

/-- The field element at one logical bit, obtained by compiling its unit weight. The dummy
contribution is public. Only the direct advice pieces read physical cells. -/
def logicalEntry (data : sources.bundle.Data) (index : ℕ) : ConcreteBF128Ghash :=
  let unitWeight := fun bit : Fin (2 ^ sources.layout.logBits) =>
    if bit.val = index then (1 : ConcreteBF128Ghash) else 0
  sources.constant unitWeight + ∑ position : Fin sources.classes.length,
    let piece := sources.classes.get position
    let claim : OriginalClaim sources :=
      ⟨position, sources.sourceWeight unitWeight piece, sources.honestSplit data unitWeight position⟩
    if piece.source = .word .advice then placement.endpointValue claim data else claim.value

/-- The first level checks one product and one parity per column. For arbitrary advice
these are equations over the binary field. Later levels operate on Boolean partial bits.
The column coefficients combine the resulting 128-bit words modulo the query prime.
`crates/binary-jolt-verifier/src/bitz/exponent/batch.rs::Batch::combine_opened` -/
def queryLanguage (schedule : ExponentSchedule sources.system.logBits) :
    Set (BitQuery sources.system × sources.bundle.Data) :=
  {input | ∃ partials : Fin (2 ^ schedule.columnLog 0) → Word,
    let query := input.1
    let rows := 2 ^ schedule.logRows 0
    query.value = ∑ column : Fin (2 ^ schedule.columnLog 0),
      schedule.columnCoefficient query.point 0 column * ((partials column).val : ZMod query.prime) ∧
    ∀ column : Fin (2 ^ schedule.columnLog 0),
      let entry := fun row => placement.logicalEntry input.2 (row + rows * column.val)
      generator ^ (partials column).val =
        ∏ row ∈ Finset.range rows, (1 + (schedule.rowBase query.point 0 row + 1) * entry row) ∧
      bitValue ((partials column).val % 2 = 1) =
        ∑ row ∈ Finset.range rows, schedule.rowParity query.point 0 row * entry row}

/-- The input language that reads the logical bit query on every input whose table projects
the advice records and whose prime is positive and admitted. Every other input keeps the
physical product and parity conditions of `queryLanguage`. `AdviceQueryIff` makes this set
equal to `queryLanguage`.
`crates/binary-jolt-verifier/src/bitz/front.rs::advice_claims` -/
def projectedQueryLanguage (schedule : ExponentSchedule sources.system.logBits) :
    Set (BitQuery sources.system × sources.bundle.Data) :=
  {input |
    (placement.ProjectsAdvice input.2 ∧ 0 < input.1.prime ∧ schedule.AdmitsModulus input.1.prime →
      (input.1, sources.bitsOf input.2) ∈ bitQueryLanguage sources.system) ∧
    (¬(placement.ProjectsAdvice input.2 ∧ 0 < input.1.prime ∧
        schedule.AdmitsModulus input.1.prime) →
      input ∈ placement.queryLanguage schedule)}

/-- The output language that reads the logical pending claims on every output whose
configured table projects the advice records. Every other output keeps the physical tensor
reads of `outputLanguage`. `AdviceClaimsIff` makes this set equal to `outputLanguage`.
`crates/binary-jolt-verifier/src/bitz/front.rs::advice_claims` -/
def projectedOutputLanguage (schedule : ExponentSchedule sources.system.logBits) :
    Set (ExponentClaims sources schedule × (exponentOracles sources schedule).Data) :=
  {output |
    (placement.ProjectsAdvice (configuredData sources schedule schedule.hasAuxiliary output.2) →
      output ∈ exponentClaimsLanguage sources schedule) ∧
    (¬placement.ProjectsAdvice (configuredData sources schedule schedule.hasAuxiliary output.2) →
      output ∈ placement.outputLanguage schedule)}

end AdvicePlacement

end BinaryJoltQed.Piop.Integer
