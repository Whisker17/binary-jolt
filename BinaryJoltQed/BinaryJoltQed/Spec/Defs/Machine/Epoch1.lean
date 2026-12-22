import BinaryJoltQed.Spec.Defs.Machine
import BinaryJoltQed.Spec.Defs.Placement.Epoch1
import BinaryJoltQed.Constraints.Run.Defs.Geometry.Epoch1

/-!
# The epoch-1 committed records in their rectangles

An epoch-1 crossing table stores, for each of its $R$ physical ranks, the 128 increment bits
$\Delta$ of a store and then the indicator blocks of the cycle and base pointers, in that segment
order. A load table has no increment segment.
The table spans every class of the family; the class of a rank is the class of its public tile.
There are no old-word, source or flag cells. The M records keep the epoch-5 cells. The crossing
segments come first, loads before stores, then the M segments, as in `Epoch1.PlacementAdmitted`.

Decoding reads one row per rank: both pointers and the increment. A rank of the implicit suffix
has no cells, so it reads as zeros. The honest prover places the records of class $h$ at the ranks
of the tiles of $h$, in run order, and writes nothing at the inactive ranks.

## Main definitions

* `PlacedHeader`: an admitted epoch-1 header with its admitted placement.
* `classType`, `PlacedHeader.census`, `PlacedHeader.ranks`: the public classes and the table
  dimensions of a crossing family.
* `CrossingCell`, `RecordCell`, `crossingCells`, `PlacedHeader.blocks`: the named cells.
* `PlacedHeader.recordCells`, `PlacedHeader.recordBit`, `PlacedHeader.placeRecords`: placement.
* `PlacedHeader.readRecord`, `PlacedHeader.decodeRow`, `PlacedHeader.decodeTable`,
  `PlacedHeader.decodeInteger`: decoding.
* `PlacedHeader.witnessGeometry`: the epoch-1 witness geometry of the placement.

## Main results

`Spec/Proofs/Cells/Epoch1.lean` reads named cells back, and `Spec/Proofs/Straddle/Epoch1.lean`
states the live inverse, the blank inactive and suffix ranks, and the lawful geometry.
-/

noncomputable section

namespace BinaryJoltQed.Spec.Epoch1

open Bytecode Rv64i Protocol
open Constraints.Run (MOp MRecord)
open Piop.Integer.Records (MOpcode)
open Piop.Straddle (Projected Table familyRecords)
open Records.PublicTiles (Census)

/-- An epoch-1 header whose record entries and placement passed admission.
`crates/binary-jolt-verifier/src/statement.rs::FamilyDescriptor`,
`crates/binary-jolt-arith/src/family/segments.rs::Placement::from_admitted_rects` -/
structure PlacedHeader where
  /-- The registration. -/
  registration : Full.Epoch1.Registration
  /-- The trace exponent `log_T`. -/
  logT : ℕ
  /-- The program-table exponent. -/
  logKBytecode : ℕ
  /-- The header. -/
  header : Header registration.configuration logT
  /-- The placement. -/
  placement : Placement
  /-- The record entries pass admission. -/
  records : recordsAdmitted registration logT header.records = true
  /-- The placement is the selected one and passes the execution checks. -/
  admitted : PlacementAdmitted registration header logKBytecode placement

/-- The record type of class `h` of a crossing family.
`crates/binary-jolt-arith/src/family/capacity/entries.rs::RecordType::from_straddle_index` -/
def classType : (family : Piop.Straddle.Family) → Fin family.flagCount → Full.Epoch1.RecordType
  | .load, h => .straddleLoad (h.cast (by decide))
  | .store, h => .straddleStore (h.cast (by decide))

/-- The catalogue row of a crossing family. -/
def familyKind (family : Piop.Straddle.Family) : Full.FamilyKind :=
  Full.Epoch1.straddleKind (family == .store)

namespace PlacedHeader

variable (frame : PlacedHeader)

/-- The class census of a crossing family: each class's live count, in class order.
`crates/binary-jolt-arith/src/family/capacity/entries.rs::RecordEntries::class_tiles` -/
def census (family : Piop.Straddle.Family) : Census (Fin family.flagCount) where
  order := List.finRange _
  distinct := List.nodup_finRange _
  complete := List.mem_finRange
  count h := frame.header.records.liveCount (classType family h)

/-- The physical ranks $R$ of a crossing family, its reservation $B$.
`crates/binary-jolt-verifier/src/statement/straddle.rs::FamilyDescriptor::straddle_table` -/
def ranks (family : Piop.Straddle.Family) : ℕ :=
  frame.header.familyReserved (familyKind family)

/-- The record dimension $m = \lceil \log_2 R \rceil$ of a crossing family.
`crates/binary-jolt-arith/src/family/capacity/table.rs::RecordTable::log_records` -/
def logRecords (family : Piop.Straddle.Family) : ℕ :=
  Nat.clog 2 (frame.ranks family)

/-- The RAM exponent of the header. -/
def logKRam : ℕ := frame.header.logKRam.toNat

/-- The chunk widths of the selected placement. -/
def widths : Layout.ChunkWidths := frame.placement.widths frame.logKBytecode frame.logKRam

/-- The native columns the selected chunk counts reserve in sheet zero.
`crates/binary-jolt-arith/src/layout.rs::Layout::from_widths` -/
def nativeColumns : ℕ := Layout.usedColumns frame.widths

end PlacedHeader

/-- A named cell of a crossing table. The rank is the family's shared rank. -/
inductive CrossingCell
  /-- Bit $64\ell + z$ of the increment of a store. -/
  | delta (rank bit : ℕ)
  /-- A cycle-pointer indicator. -/
  | cycle (family : Piop.Straddle.Family) (rank : ℕ) (indicator : PointerIndicator)
  /-- A base-pointer indicator. -/
  | base (family : Piop.Straddle.Family) (rank : ℕ) (indicator : PointerIndicator)
  deriving DecidableEq

/-- A named epoch-1 record cell: a crossing cell, or an M advice or pointer cell of the epoch-5
encoding. -/
inductive RecordCell
  /-- A crossing cell. -/
  | crossing (cell : CrossingCell)
  /-- An M cell. Only the advice and pointer cells of `Spec.integerCells` occur. -/
  | integer (cell : Spec.RecordCell)
  deriving DecidableEq

/-- The cells of one crossing family with `ranks` physical ranks, one list per rectangle: the
store's increment segment, then the cycle and base indicator blocks, each split over the rank
spans of `ranks`, segments outermost. Within a piece the cell coordinate varies faster than the
rank. An absent family has no rectangle.
`crates/binary-jolt-arith/src/straddle/geometry.rs::Family::segments`,
`crates/binary-jolt-arith/src/straddle/geometry.rs::Segment::pieces`,
`crates/binary-jolt-prover/src/stages/link/ports/straddle.rs::write_straddle_records` -/
def crossingCells (logT logKRam ranks : ℕ) (family : Piop.Straddle.Family) :
    List (List CrossingCell) :=
  let delta : List (List ℕ → List CrossingCell) :=
    if family = .store then
      [fun span => span.flatMap fun g => (List.range 128).map (CrossingCell.delta g)]
    else []
  let segments := delta ++ straddleIndicators logT (CrossingCell.cycle family) ++
    straddleIndicators logKRam (CrossingCell.base family)
  segments.flatMap fun segment => (recordSpans (List.range ranks)).map segment

namespace PlacedHeader

variable (frame : PlacedHeader)

/-- The opcode and class-local index of each live M rank, in shared rank order.
`crates/binary-jolt-arith/src/family/dyadic_tiles.rs::DyadicTiledTable::from_counts` -/
def integerRanks : List (MOp × ℕ) :=
  (mTiles frame.header.integerCount).flatMap fun tile =>
    (List.range (2 ^ tile.logSize)).map fun index => (tile.opcode, tile.localStart + index)

/-- The cells of every rectangle in placement order: the crossing families, loads first, then the
M advice and pointer segments.
`crates/binary-jolt-verifier/src/statement/integer.rs::FamilyDescriptor::place_native_prefix` -/
def blocks : List (List RecordCell) :=
  (Piop.Straddle.Family.all.flatMap fun family =>
    (crossingCells frame.logT frame.logKRam (frame.ranks family) family).map
      (·.map RecordCell.crossing)) ++
  frame.placement.integer.toList.flatMap fun layout =>
    (integerCells frame.logT layout (frame.integerRanks.map Prod.fst)).map
      (·.map RecordCell.integer)

/-- The physical addresses of the named cells, rectangle by rectangle.
`crates/binary-jolt-arith/src/family/segments.rs::Rect::cell` -/
def recordCells : List ((ℕ × ℕ) × RecordCell) :=
  (frame.placement.rects.zip frame.blocks).flatMap fun (rect, cells) =>
    cells.zipIdx.map fun (cell, index) => (rect.coordinate index, cell)

/-- The honest row of a crossing family at a rank: the projection of the record that the tiles
place there, else the blank row. -/
def honestRow (family : Piop.Straddle.Family) (straddle : List StraddleRecord) : ℕ → Projected :=
  Piop.Straddle.honestRow family (frame.census family) (familyRecords family straddle)

/-- The value to write at each named cell. A crossing cell holds the bit of its rank's honest row,
so an inactive rank holds zeros. An M cell holds the bit of the live record of its rank.
`crates/binary-jolt-prover/src/stages/link/ports/straddle.rs::write_straddle_records`,
`crates/binary-jolt-arith/src/integer/advice.rs::AdviceLayout::padded` -/
def recordBit (straddle : List StraddleRecord) (integer : List MRecord) : RecordCell → Bool :=
  let arithmetic := fun (rank : ℕ) => frame.integerRanks[rank]?.bind fun (opcode, index) =>
    (integer.filter fun record => record.op = opcode)[index]?
  fun cell => match cell with
  | .crossing (.delta g bit) =>
    (((frame.honestRow .store straddle g).delta.map (·.getLsbD bit))).getD false
  | .crossing (.cycle family g indicator) => indicator.bit (frame.honestRow family straddle g).cycle
  | .crossing (.base family g indicator) =>
    indicator.bit (frame.honestRow family straddle g).baseWord
  | .integer (.advice rank bit) =>
    (arithmetic rank).any fun record => record.committed.advice.getLsbD bit
  | .integer (.pointer rank indicator) =>
    (arithmetic rank).any fun record => indicator.bit record.cycle
  | .integer _ => false

/-- The committed bits indexed by sheet, cycle and column. -/
abbrev Sheets := Fin (2 ^ frame.placement.logSheets) → Fin (2 ^ frame.logT) → Fin 256 → Bool

/-- The native columns of sheet zero followed by the records in their rectangles. Every other
cell is zero. -/
def placeRecords (table : Fin (2 ^ frame.logT) → Fin 256 → Bool)
    (straddle : List StraddleRecord) (integer : List MRecord) : frame.Sheets :=
  fun sheet cycle column =>
    if sheet.val = 0 ∧ column.val < frame.nativeColumns then table cycle column
    else
      let row := sheet.val * 2 ^ frame.logT + cycle.val
      (frame.recordCells.find? fun entry => entry.1 == (column.val, row)).any fun entry =>
        frame.recordBit straddle integer entry.2

/-- Read a named cell from its rectangle. A cell with no address reads as zero. -/
def readRecord (witness : frame.Sheets) (cell : RecordCell) : Bool :=
  match frame.recordCells.find? (fun entry => entry.2 == cell) with
  | none => false
  | some ((column, row), _) =>
    if inside : row / 2 ^ frame.logT < 2 ^ frame.placement.logSheets ∧
        row % 2 ^ frame.logT < 2 ^ frame.logT ∧ column < 256 then
      witness ⟨_, inside.1⟩ ⟨_, inside.2.1⟩ ⟨_, inside.2.2⟩
    else false

/-- **The decoded row** of rank `g` of a crossing family: both pointers from their indicators and,
for a store, the 128 increment bits. No class is read: it is public.
`crates/binary-jolt-verifier/src/stages/reduce/ports/batch/geometry.rs::PortGeometry` -/
def decodeRow (witness : frame.Sheets) (family : Piop.Straddle.Family) (g : ℕ) : Projected :=
  let read := frame.readRecord witness
  { cycle := readPointer (straddleWidths frame.logT) fun digit =>
      read (.crossing (.cycle family g digit))
    baseWord := readPointer (straddleWidths frame.logKRam) fun digit =>
      read (.crossing (.base family g digit))
    delta := if family = .store then
        some (BitVec.ofFnLE fun bit : Fin 128 => read (.crossing (.delta g bit.val)))
      else none }

/-- The decoded table of a crossing family. -/
def decodeTable (witness : frame.Sheets) (family : Piop.Straddle.Family) : Table family :=
  ⟨frame.census family, frame.ranks family, frame.logRecords family, frame.decodeRow witness family⟩

/-- Read exactly the live M ranks, as `Instance.decodeInteger` does for epoch 5.
`crates/binary-jolt-arith/src/integer/rv64m.rs::Record` -/
def decodeInteger (witness : frame.Sheets) : List MRecord :=
  let read := frame.readRecord witness
  let table := witness ⟨0, Nat.two_pow_pos _⟩
  frame.placement.integer.toList.flatMap fun layout =>
    let widths := Layout.balancedWidths frame.logT layout.pointerChunks
    frame.integerRanks.zipIdx.map fun ((opcode, _), rank) =>
      let cycle := readPointer widths fun digit => read (.integer (.pointer rank digit))
      let advice := BitVec.ofFnLE fun bit : Fin 64 =>
        decide (bit.val < MOp.width opcode) && read (.integer (.advice rank bit.val))
      ⟨cycle, opcode, 0, 0, 0, traceFields frame.widths table cycle advice⟩

/-- The epoch-1 witness geometry of the placement.
`crates/binary-jolt-arith/src/family/capacity/maps.rs::Reserved::bind`,
`crates/binary-jolt-arith/src/family/capacity/table.rs::RecordTable::virtual_suffix` -/
def witnessGeometry : Constraints.Run.Epoch1.WitnessGeometry (2 ^ frame.logT) where
  logSheets := frame.placement.logSheets
  nativeColumns := frame.nativeColumns
  integerLive opcode := frame.header.integerCount (MOpcode.index opcode)
  integerCapacity opcode := frame.placement.integerCapacity (MOpcode.index opcode)
  census := frame.census
  straddleRanks := frame.ranks
  straddleLogRecords := frame.logRecords
  place := frame.placeRecords
  decodeStraddle := frame.decodeRow
  decodeInteger witness := (frame.decodeInteger witness).map MRecord.committed

end PlacedHeader

/-! ### Test cases -/

-- Three store ranks over cycle and RAM exponents of 2 bits: the increment segment and one
-- one-bit indicator block for each of the cycle and base digits (`[2]` balanced into `[2]`
-- gives blocks of 2 and 1). Each segment splits into the spans 2 and 1.
#guard (crossingCells 2 2 3 .store).map List.length ==
  [256, 128, 4, 2, 2, 1, 4, 2, 2, 1]
#guard (crossingCells 2 2 3 .load).map List.length == [4, 2, 2, 1, 4, 2, 2, 1]
#guard crossingCells 2 2 0 .store == []

end BinaryJoltQed.Spec.Epoch1
