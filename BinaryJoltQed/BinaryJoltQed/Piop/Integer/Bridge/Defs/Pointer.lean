import BinaryJoltQed.Piop.Hosted.Defs.Protocol
import BinaryJoltQed.Piop.Integer.Defs.Multilinear
import BinaryJoltQed.Piop.Integer.Records.Defs.Layout
import BinaryJoltQed.Verifier.Transcript.Encode

/-!
# Packed cycle pointers

The placement gives each record a row of indicators for the nonzero values of each digit.
The low bits of a rectangle index select the column. The high bits of its row select the sheet.
A rank outside the allocated spans has no stored bits.

## Main definitions

* `RecordSpan.address` locates a stored indicator in the committed table.
* `PointerLayout.indicator` multiplies the restored digit entries for one cycle.
* `PointerLayout.OneHot` describes the digits on live and unused records.

## Main results

The bridge statements relate these Boolean entries to the certificate and tensor claims.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Integer.Bridge

open Interactive Verifier.Transcript

/-- An aligned block of ranks and record-local offsets, packed in one rectangle.
`crates/binary-jolt-arith/src/family/pointer/packed.rs::RecordSpan` -/
structure RecordSpan where
  /-- First rank in the block. -/
  first : ℕ
  /-- Number of rank bits in the block. -/
  logRecords : ℕ
  /-- First indicator offset in the block. -/
  offset : ℕ
  /-- Number of offset bits in the block. -/
  logWidth : ℕ
  /-- First physical row, counting through the sheets. -/
  row : ℕ
  /-- First column in a sheet. -/
  column : ℕ
  /-- Number of local index bits that select a column. -/
  logColumns : ℕ

/-- Locate a rank and offset in this span. Split the physical row into cycle and sheet.
`crates/binary-jolt-arith/src/family/pointer/packed.rs::RecordRects::locate`,
`crates/binary-jolt-arith/src/family/segments.rs::Rect::cell` -/
def RecordSpan.address (span : RecordSpan) (logT rank offset : ℕ) : Option (ℕ × ℕ) :=
  if span.first ≤ rank ∧ rank < span.first + 2 ^ span.logRecords ∧
      span.offset ≤ offset ∧ offset < span.offset + 2 ^ span.logWidth then
    let index := (rank - span.first) * 2 ^ span.logWidth + (offset - span.offset)
    let row := span.row + index / 2 ^ span.logColumns
    some (row % 2 ^ logT, 256 * (row / 2 ^ logT) + span.column + index % 2 ^ span.logColumns)
  else none

/-- The cycle chunks and Boolean commitment of the M placement. The widths partition the
cycle coordinates, with at most twelve digits to fit the bytecode degree schedule.
`crates/binary-jolt-verifier/src/bitz/bridge/records.rs::RecordShape::new` -/
structure PointerLayout (O : OracleBundle) (logT logRecords : ℕ) where
  /-- The number of digits in each pointer. -/
  digitCount : ℕ
  /-- The range accepted by the record relation. -/
  digitCount_mem : digitCount ∈ Finset.Icc 1 12
  /-- Cycle bits per digit, low digit first. -/
  width : Fin digitCount → ℕ
  /-- No digit is empty. -/
  width_pos : ∀ digit, 0 < width digit
  /-- Every cycle bit belongs to exactly one digit. -/
  covers : ∑ digit, width digit = logT
  /-- The record space fits in the trace. -/
  records_le : logRecords ≤ logT
  /-- Number of sheet bits of the full commitment. -/
  committedSheetsLog : ℕ
  /-- The original Boolean cells, with sheet bits above the eight column bits. -/
  cell : O.Data → Fin (2 ^ logT) → Fin (256 * 2 ^ committedSheetsLog) → Bool
  /-- The placement's packed pointer rectangles. -/
  spans : List RecordSpan

namespace PointerLayout

variable {O : OracleBundle} {logT logRecords : ℕ} (layout : PointerLayout O logT logRecords)

/-- The first cycle bit of a digit. -/
def start (digit : Fin layout.digitCount) : ℕ :=
  ∑ earlier ∈ Finset.Iio digit, layout.width earlier

/-- The first stored indicator of a digit. Each earlier digit omits its zero entry.
`crates/binary-jolt-arith/src/family/pointer/packed.rs::Pointer::packed_chunks` -/
def offset (digit : Fin layout.digitCount) : ℕ :=
  ∑ earlier ∈ Finset.Iio digit, (2 ^ layout.width earlier - 1)

/-- The cycle and committed column of a nonzero value, absent for an unallocated rank.
`crates/binary-jolt-arith/src/family/pointer/packed.rs::Pointer::packed_cell` -/
def address (record : Fin (2 ^ logRecords)) (digit : Fin layout.digitCount)
    (entry : Fin (2 ^ layout.width digit - 1)) : Option (ℕ × ℕ) :=
  layout.spans.findSome? fun span => span.address logT record (layout.offset digit + entry.val)

/-- A nonzero digit entry as a field element. Unallocated padding reads zero. -/
def stored (data : O.Data) (record : Fin (2 ^ logRecords)) (digit : Fin layout.digitCount)
    (entry : Fin (2 ^ layout.width digit - 1)) : F128 :=
  match layout.address record digit entry with
  | none => 0
  | some (cycle, column) =>
    if inBounds : cycle < 2 ^ logT ∧ column < 256 * 2 ^ layout.committedSheetsLog then
      if layout.cell data ⟨cycle, inBounds.1⟩ ⟨column, inBounds.2⟩ then 1 else 0
    else 0

/-- Restore digit zero as one plus the sum of all nonzero indicators.
`crates/binary-jolt-verifier/src/stages/link/pointer.rs::AuxRead::digit` -/
def entryAt (data : O.Data) (record : Fin (2 ^ logRecords)) (digit : Fin layout.digitCount)
    (value : ℕ) : F128 :=
  if value = 0 then 1 + ∑ entry, layout.stored data record digit entry
  else ∑ entry, if entry.val + 1 = value then layout.stored data record digit entry else 0

/-- The product of the digit indicators for the successive chunks of a Boolean cycle. -/
def indicator (data : O.Data) (record : Fin (2 ^ logRecords)) (cycle : Fin (2 ^ logT)) : F128 :=
  ∏ digit, layout.entryAt data record digit
    ((cycle.val / 2 ^ layout.start digit) % 2 ^ layout.width digit)

/-- Each digit selects one value. On every unused record that value must be zero. -/
def OneHot (live : ℕ) (data : O.Data) : Prop :=
  ∀ (record : Fin (2 ^ logRecords)) digit, ∃ selected : Fin (2 ^ layout.width digit),
    (live ≤ record.val → selected.val = 0) ∧
    ∀ value : Fin (2 ^ layout.width digit),
      layout.entryAt data record digit value = if value = selected then 1 else 0

end PointerLayout

end BinaryJoltQed.Piop.Integer.Bridge
