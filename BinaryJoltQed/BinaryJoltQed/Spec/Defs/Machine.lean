import BinaryJoltQed.Constraints.Run.Defs.Geometry
import BinaryJoltQed.Machine.Run.Defs
import BinaryJoltQed.Piop.Straddle.Defs.Family
import BinaryJoltQed.Spec.Defs.HonestHeader

/-!
# From admitted rectangles to the machine witness

The native columns occupy the start of sheet zero. The remaining committed cells store
straddle records, M advice and pointers. Each segment below lists its cells in rectangle
order. Reading and writing use the same correspondence between cells and coordinates.

## Main definitions

* `RecordCell` names the bit or indicator stored at a record coordinate.
* `Instance.recordCells` assigns those names to the admitted rectangles.
* `Instance.witnessGeometry` places the records and reads their committed parts back.
* `TraceFieldsAgree` relates each M record's position and flags to its native cycle.

## Main results

`Spec/Statements/Machine.lean` states the projection and count guarantees.
-/

noncomputable section

namespace BinaryJoltQed.Spec

open Bytecode Rv64i Protocol
open Constraints.Run (MOp MRecord IntegerFields WitnessGeometry)
open Piop.Integer.Records (MOpcode)
open Piop.Reduce.Ports (StraddlePair)

/-- The header family corresponding to a machine record family. -/
def headerFamily : Constraints.Run.StraddleFamily → StraddleFamily
  | .load => .load
  | .store => .store

/-- One stored indicator for a nonzero digit. The digit occupies `width` bits starting at
`shift` in the pointer. Its zero indicator is implicit.
`crates/binary-jolt-arith/src/family/pointer/packed.rs::Pointer::packed_cell` -/
structure PointerIndicator where
  /-- The first bit of the digit in the pointer. -/
  shift : ℕ
  /-- The number of bits of the digit. -/
  width : ℕ
  /-- The nonzero value selected by this indicator. -/
  value : ℕ
  deriving DecidableEq

/-- The committed indicators of a pointer, grouped by digit, low digit first. -/
def pointerIndicators (widths : List ℕ) : List (List PointerIndicator) :=
  widths.zipIdx.map fun (width, index) =>
    (List.range (Layout.indicators width)).map fun position =>
      ⟨(widths.take index).sum, width, position + 1⟩

/-- The indicator bit of `pointer` for the specified digit value. -/
def PointerIndicator.bit (indicator : PointerIndicator) (pointer : ℕ) : Bool :=
  decide (pointer / 2 ^ indicator.shift % 2 ^ indicator.width = indicator.value)

/-- Read the pointer from its nonzero indicators. A digit with no indicator set is zero.
On a malformed digit the first set indicator wins. The pointer checks rule that case out. -/
def readPointer (widths : List ℕ) (read : PointerIndicator → Bool) : ℕ :=
  ((pointerIndicators widths).map fun digit =>
    match digit.find? read with
    | none => 0
    | some indicator => indicator.value * 2 ^ indicator.shift).sum

/-- A record bit in the committed table. A straddle slot is local to its family. An M rank
is shared by all opcodes in the order of the live tiles, independently of the BitZ layout. -/
inductive RecordCell
  /-- Bit of the two old words, low word first. -/
  | old (family : StraddleFamily) (slot bit : ℕ)
  /-- Bit of the store source. -/
  | source (slot bit : ℕ)
  /-- Indicator of the access kind and offset. -/
  | flag (family : StraddleFamily) (slot : ℕ) (pair : StraddlePair)
  /-- A straddle cycle indicator. -/
  | cycle (family : StraddleFamily) (slot : ℕ) (indicator : PointerIndicator)
  /-- A straddle RAM word indicator. -/
  | base (family : StraddleFamily) (slot : ℕ) (indicator : PointerIndicator)
  /-- Bit of the M advice word. -/
  | advice (rank bit : ℕ)
  /-- An M cycle indicator. -/
  | pointer (rank : ℕ) (indicator : PointerIndicator)
  deriving DecidableEq

/-- Split a list at its aligned power-of-two spans, largest first.
`crates/binary-jolt-arith/src/family/pointer/packed.rs::RecordRects::rank_spans` -/
def recordSpans {α : Type} (items : List α) : List (List α) :=
  (dyadicSpans items.length).map fun exponent =>
    let start := items.length / 2 ^ (exponent + 1) * 2 ^ (exponent + 1)
    (items.drop start).take (2 ^ exponent)

/-- One segment per power-of-two block of a straddle pointer digit. Each segment maps a span
of record slots to its cells, and the indicator varies faster than the record slot.
`crates/binary-jolt-arith/src/straddle/geometry.rs::Family::segments` -/
def straddleIndicators {Cell : Type} (bits : ℕ) (cell : ℕ → PointerIndicator → Cell) :
    List (List ℕ → List Cell) :=
  (pointerIndicators (straddleWidths bits)).flatMap fun digit =>
    (recordSpans digit).map fun block slots => slots.flatMap fun slot => block.map (cell slot)

/-- The cells of one straddle family, one list per rectangle. The old words, store source
and flags precede both pointers. Each segment has one rectangle per rank span of the capacity,
segments outermost, so an absent family occupies no rectangle.
`crates/binary-jolt-arith/src/straddle/geometry.rs::Segment::pieces`,
`crates/binary-jolt-prover/src/stages/link/ports/straddle.rs::write_straddle_records` -/
def straddleCells (logT logKRam capacity : ℕ) (family : StraddleFamily) :
    List (List RecordCell) :=
  let old := fun (slots : List ℕ) =>
    slots.flatMap fun slot => (List.range 128).map (RecordCell.old family slot)
  let source := if family = .store then
      [fun (slots : List ℕ) => slots.flatMap fun slot => (List.range 64).map (RecordCell.source slot)]
    else []
  let flags := family.port.pairs.map fun pair (slots : List ℕ) =>
    slots.map fun slot => RecordCell.flag family slot pair
  let segments := [old] ++ source ++ flags ++ straddleIndicators logT (RecordCell.cycle family) ++
    straddleIndicators logKRam (RecordCell.base family)
  segments.flatMap fun segment => (recordSpans (List.range capacity)).map segment

/-- The M advice rectangles and the packed cycle indicators. Wide records keep the upper
half of their word either at odd positions or in a separate segment. That segment has one
rectangle per dyadic span of reserved slots. The active wide records take the first slots in
rank order, so each rectangle lists its active slots first. Pointer rectangles run over cell
spans first, then rank spans.
`crates/binary-jolt-arith/src/integer/advice.rs::AdviceLayout::segments`,
`crates/binary-jolt-arith/src/integer/placement.rs::RecordPlacement::upper_span`,
`crates/binary-jolt-arith/src/family/pointer/packed.rs::RecordRects::new` -/
def integerCells (logT : ℕ) (integer : IntegerPlacement) (opcodes : List MOp) :
    List (List RecordCell) :=
  let ranks := recordSpans (List.range integer.ranks)
  let sharedWidth := 2 ^ integer.adviceWidth
  let shared : List (List RecordCell) := ranks.map fun span => span.flatMap fun rank =>
    (List.range sharedWidth).flatMap fun bit =>
      if integer.inWord then [.advice rank bit, .advice rank (sharedWidth + bit)]
      else [.advice rank bit]
  let wide := (opcodes.zipIdx.filter fun (opcode, _) => sharedWidth < MOp.width opcode).map
    Prod.snd
  let upper := integer.upper.toList.flatMap fun (slots, stride) =>
    (recordSpans (List.range slots)).map fun span => span.flatMap fun slot =>
      (wide[slot]?).toList.flatMap fun rank =>
        (List.range (2 ^ stride)).map fun bit => RecordCell.advice rank (sharedWidth + bit)
  let widths := Layout.balancedWidths logT integer.pointerChunks
  let pointer := (recordSpans (pointerIndicators widths).flatten).flatMap fun block =>
    ranks.map fun span => span.flatMap fun rank => block.map (RecordCell.pointer rank)
  shared ++ upper ++ pointer

/-- The column and stacked row of cell `index` of the rectangle. The low bits select a column.
`crates/binary-jolt-arith/src/family/segments.rs::Rect::cell` -/
def Rect.coordinate (rect : Rect) (index : ℕ) : ℕ × ℕ :=
  (rect.column + index % 2 ^ rect.logColumns, rect.row + index / 2 ^ rect.logColumns)

namespace Instance

variable {shape : Shape} (inst : Instance shape)

/-- The opcode and class-local index of each live M rank, in shared rank order.
`crates/binary-jolt-arith/src/family/dyadic_tiles.rs::DyadicTiledTable::from_counts` -/
def integerRanks : List (MOp × ℕ) :=
  (mTiles inst.header.integerCount).flatMap fun tile =>
    (List.range (2 ^ tile.logSize)).map fun index => (tile.opcode, tile.localStart + index)

/-- The physical addresses of the committed record cells, in the order of the selected
rectangles. Unused upper slots and unassigned cells stay zero.
`crates/binary-jolt-arith/src/family/segments.rs::Placement` -/
def recordCells : List ((ℕ × ℕ) × RecordCell) :=
  let straddle := StraddleFamily.all.flatMap fun family =>
    straddleCells shape.logT shape.logKRam.toNat (inst.header.familySlots family) family
  let integer := shape.placement.integer.toList.flatMap fun layout =>
    integerCells shape.logT layout (inst.integerRanks.map Prod.fst)
  (shape.placement.rects.zip (straddle ++ integer)).flatMap fun (rect, cells) =>
    cells.zipIdx.map fun (cell, index) => (rect.coordinate index, cell)

/-- The value to write at each record cell. Each list keeps its order within a family or
opcode. The tail beyond the live records is zero, including the pointers of padded M ranks.
`crates/binary-jolt-arith/src/integer/advice.rs::AdviceLayout::padded` -/
def recordBit (straddle : List StraddleRecord) (integer : List MRecord) : RecordCell → Bool :=
  let access := fun (family : StraddleFamily) (slot : ℕ) =>
    (straddle.filter fun record => headerFamily record.family = family)[slot]?
  let arithmetic := fun (rank : ℕ) => inst.integerRanks[rank]?.bind fun (opcode, index) =>
    (integer.filter fun record => record.op = opcode)[index]?
  fun cell => match cell with
  | .old family slot bit => (access family slot).any fun record => record.oldPair.getLsbD bit
  | .source slot bit => (access .store slot).any fun record => record.source.getLsbD bit
  | .flag family slot pair => (access family slot).any fun record =>
    decide (record.kind = pair.kind ∧ record.offset = pair.offset)
  | .cycle family slot indicator => (access family slot).any fun record => indicator.bit record.cycle
  | .base family slot indicator => (access family slot).any fun record => indicator.bit record.baseWord
  | .advice rank bit => (arithmetic rank).any fun record => record.committed.advice.getLsbD bit
  | .pointer rank indicator => (arithmetic rank).any fun record => indicator.bit record.cycle

/-- The committed bits indexed by sheet, cycle and column. -/
abbrev Sheets (shape : Shape) :=
  Fin (2 ^ shape.placement.logSheets) → Fin (2 ^ shape.logT) → Fin 256 → Bool

/-- The native columns the chosen chunk counts reserve in the first sheet.
`crates/binary-jolt-arith/src/layout.rs::Layout::from_widths` -/
def nativeColumns (shape : Shape) : ℕ :=
  Layout.usedColumns (shape.placement.widths shape.logKBytecode shape.logKRam.toNat)

/-- The native columns of sheet zero followed by the records in their selected rectangles.
Every unused cell is zero. -/
def placeRecords (table : Fin (2 ^ shape.logT) → Fin 256 → Bool)
    (straddle : List StraddleRecord) (integer : List MRecord) : Sheets shape :=
  fun sheet cycle column =>
    if sheet.val = 0 ∧ column.val < nativeColumns shape then table cycle column
    else
      let row := sheet.val * 2 ^ shape.logT + cycle.val
      (inst.recordCells.find? fun entry => entry.1 == (column.val, row)).any fun entry =>
        inst.recordBit straddle integer entry.2

/-- Read a named cell from its rectangle. A cell absent from this layout is zero. -/
def readRecord (witness : Sheets shape) (cell : RecordCell) : Bool :=
  match inst.recordCells.find? (fun entry => entry.2 == cell) with
  | none => false
  | some ((column, row), _) =>
    if inside : row / 2 ^ shape.logT < 2 ^ shape.placement.logSheets ∧
        row % 2 ^ shape.logT < 2 ^ shape.logT ∧ column < 256 then
      witness ⟨_, inside.1⟩ ⟨_, inside.2.1⟩ ⟨_, inside.2.2⟩
    else false

/-- Read the live straddle slots in family order. A slot with no flag set is inactive.
A live flag fixes the kind and offset, and only a store has a committed source word.
`crates/binary-jolt-prover/src/stages/link/ports/straddle.rs::write_straddle_records` -/
def decodeStraddle (witness : Sheets shape) : List StraddleRecord :=
  let read := inst.readRecord witness
  StraddleFamily.all.flatMap fun family =>
    (List.range (inst.header.familySlots family)).filterMap fun slot => do
      let pair ← family.port.pairs.find? fun pair => read (.flag family slot pair)
      if crossing : straddles pair.kind.width pair.offset = true then
        return {
          cycle := readPointer (straddleWidths shape.logT) fun digit => read (.cycle family slot digit)
          kind := pair.kind
          offset := pair.offset
          straddling := crossing
          baseWord := readPointer (straddleWidths shape.logKRam.toNat) fun digit =>
            read (.base family slot digit)
          oldLow := BitVec.ofFnLE fun bit : Fin 64 => read (.old family slot bit.val)
          oldHigh := BitVec.ofFnLE fun bit : Fin 64 => read (.old family slot (64 + bit.val))
          source := if family = .store then
            BitVec.ofFnLE fun bit : Fin 64 => read (.source slot bit.val)
            else 0 }
      else none

end Instance

/-- The integer fields at a native cycle. The pointer determines the cycle, whose two
position digits and three flags accompany the advice word.
`crates/binary-jolt-arith/src/integer/rv64m.rs::Record::write_trace_fields` -/
def traceFields {T : ℕ} (widths : Layout.ChunkWidths) (table : Fin T → Fin 256 → Bool)
    (cycle : ℕ) (advice : Word) : IntegerFields :=
  if within : cycle < T then
    let parts := laneParts table widths ⟨cycle, within⟩
    ⟨advice, Fin.ofNat 64 parts.pos.toNat, parts.shouldBranch, parts.jalrLowBit, parts.keysDiffer⟩
  else ⟨advice, 0, false, false, false⟩

/-- Every M record has the position and flags stored at its cycle. The advice word itself is
in the record rectangles, so this comparison leaves it unchanged. -/
def TraceFieldsAgree {T : ℕ} (widths : Layout.ChunkWidths) (table : Fin T → Fin 256 → Bool)
    (integer : List MRecord) : Prop :=
  ∀ record ∈ integer, traceFields widths table record.cycle record.fields.advice = record.fields

namespace Instance

variable {shape : Shape} (inst : Instance shape)

/-- Read exactly the live M ranks. The opcode comes from its tile, the advice from its
record cells, and the position and flags from the named cycle. The three virtual words are zero.
`crates/binary-jolt-arith/src/integer/rv64m.rs::Record` -/
def decodeInteger (witness : Sheets shape) : List MRecord :=
  let read := inst.readRecord witness
  let table := witness ⟨0, Nat.two_pow_pos _⟩
  shape.placement.integer.toList.flatMap fun layout =>
    let widths := Layout.balancedWidths shape.logT layout.pointerChunks
    inst.integerRanks.zipIdx.map fun ((opcode, _), rank) =>
      let cycle := readPointer widths fun digit => read (.pointer rank digit)
      let advice := BitVec.ofFnLE fun bit : Fin 64 =>
        decide (bit.val < MOp.width opcode) && read (.advice rank bit.val)
      ⟨cycle, opcode, 0, 0, 0, traceFields inst.admitted.widths table cycle advice⟩

/-- The witness geometry fixed by admission. The class tiles give each opcode exactly its
live records, and the placement reserves the header's capacities. Any reserved M ranks beyond the
live records are outside the tiles. A straddle family may have inactive slots with all flags
zero.
`crates/binary-jolt-arith/src/family/capacity/maps.rs::Reserved::bind`,
`crates/binary-jolt-arith/src/family/capacity/table.rs::RecordTable::virtual_suffix` -/
def witnessGeometry : WitnessGeometry (2 ^ shape.logT) where
  logSheets := shape.placement.logSheets
  nativeColumns := nativeColumns shape
  integerLive opcode := inst.header.integerCount (MOpcode.index opcode)
  integerCapacity opcode := shape.placement.integerCapacity (MOpcode.index opcode)
  straddleCapacity family := inst.header.familySlots (headerFamily family)
  place := inst.placeRecords
  decodeStraddle := inst.decodeStraddle
  decodeInteger witness := (inst.decodeInteger witness).map MRecord.committed

end Instance

end BinaryJoltQed.Spec
