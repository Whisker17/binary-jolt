import BinaryJoltQed.Constraints.Run.Defs.Honest
import BinaryJoltQed.Piop.Integer.Records.Defs.Layout
import BinaryJoltQed.Spec.Defs.Admission

/-!
# Reading the M records from the configured witness

Each live record has a rank in the shared advice and pointer tables, even when the integer
equations use per-class slots. The live counts fix the rank order. A placement can reserve more
cells than the live counts require. Only the native row named by the pointer supplies the
operands, destination, flags and position.

## Main definitions

* `RecordPlacement.Admitted` checks the census and the rectangles reserved for M.
* `RecordPlacement.pointer` and `RecordPlacement.advice` read the two packed tables.
* `RecordPlacement.liveRecord` and `RecordPlacement.logicalVector` read the integer witness.

## Main results

`ConfiguredIntegerRecords` and `ConfiguredHonestRecords` in `Statements.lean` use these reads in
both directions.
-/

namespace BinaryJoltQed.Piop.Integer.Records

open BinaryJoltQed.Protocol.Layout (ChunkWidths balancedWidths indicators usedColumns)
open BinaryJoltQed.Protocol.Tables (PublicRows logKRam logKBytecode)

/-- The public data for reading M records. The rectangles are the M suffix of the family
placement, in segment order. The capacities describe the allocated cells before the header
sets the live counts.
`crates/binary-jolt-arith/src/integer/placement.rs::RecordPlacement` -/
structure RecordPlacement where
  /-- The registration supplies the configuration and class domains. -/
  registration : Spec.Registration
  /-- The trace has $2^{\mathrm{logT}}$ cycles. -/
  logT : ℕ
  /-- The public header supplies the live counts in opcode order. -/
  header : Spec.Header registration.configuration logT
  /-- The native address chunks select the program and RAM rows. -/
  widths : ChunkWidths
  /-- The program and initial memory tables used to recover the native words. -/
  publicRows : PublicRows (logKRam widths) (logKBytecode widths)
  /-- The committed table has this many sheet coordinates. -/
  logSheets : ℕ
  /-- The allocated record count per opcode. -/
  capacity : MOpcode → ℕ
  /-- Whether the allocator rounded the number of ranks up to a power of two. -/
  padded : Bool
  /-- Whether mixed widths share a word with interleaved low and high halves. -/
  interleaved : Bool
  /-- Number of balanced digits in the shared pointer. -/
  pointerChunks : ℕ
  /-- The shared advice rectangles, any separate upper segment and the pointer rectangles,
  in order. The upper segment has one rectangle per dyadic span of the reserved wide records. -/
  rectangles : List Spec.Rect

/-- One power-of-two range of ranks and one of cells within each rank.
`crates/binary-jolt-arith/src/family/pointer/packed.rs::RecordSpan` -/
structure RecordSpan where
  /-- First rank in the rectangle. -/
  first : ℕ
  /-- Logarithm of the number of ranks. -/
  logRecords : ℕ
  /-- First cell within a rank. -/
  offset : ℕ
  /-- Logarithm of the cells per rank. -/
  logWidth : ℕ

/-- The spans of a packed table, in decreasing width and then decreasing height.
`crates/binary-jolt-arith/src/family/pointer/packed.rs::RecordRects::new` -/
def recordSpans (ranks cells : ℕ) : List RecordSpan :=
  (dyadicExponents cells).flatMap fun logWidth =>
    (dyadicExponents ranks).map fun logRecords =>
      ⟨dyadicStart ranks logRecords, logRecords, dyadicStart cells logWidth, logWidth⟩

namespace RecordPlacement

variable (placement : RecordPlacement)

/-- The configured Boolean witness, with columns varying fastest within a sheet. -/
abbrev Witness :=
  Fin (2 ^ placement.logSheets) → Fin (2 ^ placement.logT) → Fin 256 → Bool

/-- The live count of an opcode, zero without M. -/
def counts (opcode : MOpcode) : ℕ := placement.header.integerCount opcode.index

/-- The number of reserved ranks, including any padding.
`crates/binary-jolt-arith/src/integer/advice.rs::AdviceLayout::ranks` -/
def ranks : ℕ :=
  let total := (MOpcode.all.map placement.capacity).sum
  if placement.padded && total != 0 then 2 ^ Nat.clog 2 total else total

/-- The rank of a live record in the shared tables, and its rank among wide records only.
The latter counts the wide tiles before its tile, even on a placement with spare capacity.
`crates/binary-jolt-arith/src/integer/advice.rs::AdviceLayout::upper_tiles_into` -/
def recordRanks (opcode : MOpcode) (index : ℕ) : ℕ × ℕ :=
  let tiles := canonicalTiles placement.counts
  let contains := fun tile : SharedTile =>
    decide (tile.opcode = opcode ∧ tile.localStart ≤ index ∧ index < tile.localStart + 2 ^ tile.logSize)
  match tiles.find? contains with
  | none => (0, 0)
  | some tile =>
    let wide := (tiles.takeWhile fun prior => prior.offset < tile.offset).filter
      fun prior => prior.opcode.width == 64
    let localIndex := index - tile.localStart
    (tile.offset + localIndex, (wide.map fun prior => 2 ^ prior.logSize).sum + localIndex)

/-- The allocated wide records. Only mixed widths can require a separate upper segment. -/
def wideCount : ℕ :=
  ((MOpcode.all.filter fun opcode => opcode.width == 64).map placement.capacity).sum

/-- Whether both operand widths occur in the allocation. -/
def mixed : Bool :=
  placement.wideCount != 0 && MOpcode.all.any fun opcode =>
    opcode.width == 32 && placement.capacity opcode != 0

/-- The base-two logarithm of the shared advice width. The words have 32 cells if
all records are narrow or the upper halves form a separate upper segment, and 64 otherwise.
`crates/binary-jolt-arith/src/integer/advice.rs::AdviceLayout::word_log_stride` -/
def wordLogStride : ℕ :=
  if placement.wideCount == 0 || (placement.mixed && !placement.interleaved) then 5 else 6

/-- The shared rectangles reserve one advice word per rank, including padded ranks.
`crates/binary-jolt-arith/src/integer/advice.rs::AdviceLayout::shared_rects` -/
def sharedSpans : List RecordSpan :=
  recordSpans placement.ranks (2 ^ placement.wordLogStride)

/-- A separate upper segment holds one 32-bit half per reserved wide record. It has one
rectangle per dyadic span of the reserved slots, largest first.
`crates/binary-jolt-arith/src/integer/advice.rs::AdviceLayout::segments`,
`crates/binary-jolt-arith/src/integer/placement.rs::RecordPlacement::upper_span` -/
def upperSpans : List RecordSpan :=
  if placement.mixed && !placement.interleaved then recordSpans placement.wideCount (2 ^ 5)
  else []

/-- The balanced widths of the pointer digits, low bits first. -/
def pointerWidths : List ℕ := balancedWidths placement.logT placement.pointerChunks

/-- The spans of the nonzero digit indicators. Digit zero is implicit.
`crates/binary-jolt-arith/src/family/pointer/packed.rs::Pointer::pointer_rects` -/
def pointerSpans : List RecordSpan :=
  recordSpans placement.ranks (placement.pointerWidths.map indicators).sum

/-- The active counts fit the reserved capacities. A reserved class may have no active records.
The shared and upper words may interleave only when their capacities agree. The pointer
digits have to fit the packed table, whose spans follow the advice spans in order.
`crates/binary-jolt-arith/src/integer/placement.rs::RecordPlacement::with_live_counts`,
`crates/binary-jolt-arith/src/integer/placement.rs::RecordPlacement::record_rects` -/
def AllocationValid : Prop :=
  (∀ opcode, placement.counts opcode ≤ placement.capacity opcode) ∧
  (MOpcode.all.map placement.capacity).sum ≤ 2 ^ placement.logT ∧
  (placement.interleaved → placement.mixed ∧
    Nat.clog 2 placement.wideCount = Nat.clog 2 placement.ranks) ∧
  (if placement.ranks = 0 then placement.pointerChunks = 0 else
    1 ≤ placement.pointerChunks ∧ placement.pointerChunks ≤ min 12 placement.logT ∧
    (∀ width ∈ placement.pointerWidths, 1 ≤ width ∧ width ≤ 12) ∧
    (placement.pointerWidths.map indicators).sum ≤ 512) ∧
  placement.rectangles.map Spec.Rect.logCells =
    (placement.sharedSpans ++ placement.upperSpans ++ placement.pointerSpans).map
      (fun span => span.logRecords + span.logWidth)

/-- The placement conditions used by the projection. The record entries must pass the capacity
checks of the registration and match the allocation for each opcode.
The rectangles must fit the committed sheets without
overwriting each other or the native trace. Their dimensions must match the packed spans in
order. These checks apply to the selected M rectangles independently of the allocator's cost.
`crates/binary-jolt-verifier/src/admission/descriptor/capacity.rs::RegistrationDescriptor::check_capacities`,
`crates/binary-jolt-verifier/src/bitz/prepared.rs::PreparedInteger::with_arithmetic`,
`crates/binary-jolt-arith/src/integer/placement.rs::RecordPlacement::with_live_counts`,
`crates/binary-jolt-arith/src/integer/placement.rs::RecordPlacement::record_rects` -/
def Admitted : Prop :=
  placement.registration.configuration.InScope ∧
  Spec.recordsAdmitted placement.registration placement.logT placement.header.records = true ∧
  1 ≤ placement.logT ∧ placement.logT ≤ 31 ∧
  placement.logT + placement.logSheets ≤ Spec.maxLogRows ∧
  Protocol.Layout.Admissible placement.widths ∧
  placement.AllocationValid ∧
  (∀ rect ∈ placement.rectangles, rect.Inside (placement.logT + placement.logSheets) ∧
    (usedColumns placement.widths ≤ rect.column ∨ 2 ^ placement.logT ≤ rect.row)) ∧
  placement.rectangles.Pairwise Spec.Rect.Disjoint ∧
  placement.capacity = fun op => placement.header.integerCapacity op.index

-- keep: (b) an empty MUL prefix cannot hide a larger reservation in the header.
example (allocated : placement.capacity (.inl .mul) = 1)
    (header : placement.header.records = [⟨.m 0, 2, some 0⟩]) : ¬placement.Admitted := by
  intro valid
  have declared := congrFun valid.2.2.2.2.2.2.2.2.2 (.inl .mul)
  change placement.capacity (.inl .mul) = placement.header.records.capacityOf (.m 0) at declared
  rw [allocated, header] at declared
  exact (by decide : (1 : ℕ) ≠ 2) declared

variable (witness : placement.Witness)

/-- Read a packed cell by its rank and record-local offset. The low bits select a column,
then the row within a sheet, then the sheet. Missing cells read as zero outside the domain.
`crates/binary-jolt-arith/src/family/pointer/packed.rs::RecordRects::cell`,
`crates/binary-jolt-arith/src/family/segments.rs::Rect::cell` -/
def packedBit (spans : List RecordSpan) (start rank cell : ℕ) : Bool :=
  let rectangles := spans.zip (placement.rectangles.drop start)
  match rectangles.find? fun (span, _) =>
      decide (span.first ≤ rank ∧ rank < span.first + 2 ^ span.logRecords ∧
        span.offset ≤ cell ∧ cell < span.offset + 2 ^ span.logWidth) with
  | none => false
  | some (span, rect) =>
    let index := (rank - span.first) * 2 ^ span.logWidth + (cell - span.offset)
    let column := rect.column + index % 2 ^ rect.logColumns
    let row := rect.row + index / 2 ^ rect.logColumns
    let sheet := row / 2 ^ placement.logT
    if hSheet : sheet < 2 ^ placement.logSheets then
      if hColumn : column < 256 then
        witness ⟨sheet, hSheet⟩ (Fin.ofNat _ row) ⟨column, hColumn⟩
      else false
    else false

/-- The advice word, zero above the operand width. A mixed layout either interleaves the
halves or reads the upper half by its separate rank.
`crates/binary-jolt-arith/src/integer/advice.rs::AdviceLayout::word_cell` -/
def advice (opcode : MOpcode) (index : ℕ) : Rv64i.Word :=
  let (rank, upper) := placement.recordRanks opcode index
  Protocol.boolWord fun bit =>
    if opcode.width ≤ bit.val then false
    else if placement.interleaved then
      placement.packedBit witness placement.sharedSpans 0 rank (2 * (bit.val % 32) + bit.val / 32)
    else if placement.mixed && 32 ≤ bit.val then
      placement.packedBit witness placement.upperSpans placement.sharedSpans.length upper (bit.val - 32)
    else placement.packedBit witness placement.sharedSpans 0 rank bit.val

/-- The committed indicator of nonzero digit `value` in the given pointer chunk.
`crates/binary-jolt-arith/src/family/pointer/packed.rs::Pointer::packed_cell` -/
def pointerBit (rank chunk value : ℕ) : Bool :=
  let start := placement.sharedSpans.length + placement.upperSpans.length
  let offset := ((placement.pointerWidths.take chunk).map indicators).sum
  placement.packedBit witness placement.pointerSpans start rank (offset + value - 1)

/-- The pointer bits are the nonzero digit indicators of `cycle`. All zero bits in a chunk
select digit zero. This also rules out two set bits in a chunk.
`crates/binary-jolt-arith/src/family/pointer.rs::Pointer::indicators` -/
def PointsTo (rank : ℕ) (cycle : Fin (2 ^ placement.logT)) : Prop :=
  ∀ (chunk : Fin placement.pointerWidths.length) (value : ℕ),
    1 ≤ value → value < 2 ^ placement.pointerWidths[chunk] →
      placement.pointerBit witness rank chunk value =
        decide (cycle.val / 2 ^ (placement.pointerWidths.take chunk.val).sum %
          2 ^ placement.pointerWidths[chunk] = value)

open Classical in
/-- Decode the committed pointer of a live record. The pointer certificate excludes the
fallback on malformed indicators. -/
noncomputable def pointer (opcode : MOpcode) (index : ℕ) : Fin (2 ^ placement.logT) :=
  let rank := (placement.recordRanks opcode index).1
  if h : ∃ cycle, placement.PointsTo witness rank cycle then Classical.choose h
  else ⟨0, Nat.two_pow_pos _⟩

/-- The native trace on sheet zero. Reads of its words and digits use only native columns. -/
def native : Fin (2 ^ placement.logT) → Fin 256 → Bool :=
  witness ⟨0, Nat.two_pow_pos _⟩

/-- The configured row fetched at a trace cycle. Only an ADVICE row can have M mode. -/
def row := Constraints.Run.laneRow placement.registration.configuration
  (placement.native witness) placement.widths placement.publicRows

/-- The bridge reads the destination as the bitwise sum of the previous register value
and the committed increment. This read precedes membership, so even a pointer to a store
uses the increment.
`crates/binary-jolt-verifier/src/bitz/bridge/claims.rs::SourceId::affine`,
`crates/binary-jolt-verifier/src/bitz/bridge/claims.rs::AffineSource::evaluate` -/
def rdOut (cycle : Fin (2 ^ placement.logT)) : Rv64i.Word :=
  let bits := Protocol.boolTable (placement.native witness)
  Protocol.wordOf fun bit =>
    Protocol.Tables.rdPre placement.widths bits placement.publicRows bit cycle +
      Protocol.Tables.incTable bits bit cycle

/-- Read the record at a live local index. The shared pointer selects the native cycle,
including its two position digits and flags. Only the advice comes from the advice rectangles.
`crates/binary-jolt-arith/src/integer/rv64m.rs::Record` -/
noncomputable def liveRecord (opcode : MOpcode) (index : ℕ) : MRecord :=
  let cycle := placement.pointer witness opcode index
  let table := placement.native witness
  let base := Protocol.laneBase table placement.widths placement.publicRows cycle
  let parts := Protocol.laneParts table placement.widths cycle
  ⟨base.rs1Value, base.rs2Value, placement.rdOut witness cycle, placement.advice witness opcode index,
    Fin.ofNat 64 parts.pos.toNat, parts.shouldBranch, parts.jalrLowBit, parts.keysDiffer⟩

/-- The integer system's logical bits, with the public dummy suffix and zero guard bits. -/
noncomputable def logicalVector (layout : MLayout) (bits : placement.Witness) :=
  layout.logicalVector (placement.liveRecord bits)

end RecordPlacement

end BinaryJoltQed.Piop.Integer.Records
