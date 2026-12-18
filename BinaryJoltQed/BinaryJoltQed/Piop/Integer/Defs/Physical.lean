import BinaryJoltQed.Piop.Integer.Defs.Endpoints
import BinaryJoltQed.Piop.Integer.Defs.SharedCycle
import BinaryJoltQed.Piop.Reduce.Cycles.Defs.Family

/-!
# Opening M advice and pointer reads on the original sheets

The family member takes one tensor claim per certificate read followed by one per advice
endpoint. The verifier uses the rectangles of the original commitment for both. The bridge
also contributes a column claim to the bits reduction at the native cycle point.

## Main definitions

* `MPlacement.adviceClaim` places the advice weights on the cells of the logical advice bits.
* `PointerColumns.readOrder` lists the direct, mirrored and padding reads.
* `MPlacement.integerClaims` gives the ordered M part of the joint family member.
* `CyclePlan.columnClaim` folds the bridge reads into one trace-column claim.

## Main results

The statements are in `Piop/Integer/PhysicalStatements.lean`.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Integer

open Interactive Hosted Records Bridge Verifier.Transcript
open Reduce.Cycles (TableView TensorClaim AddedColumnClaim)

variable {admitted : Verifier.Admitted} {bundle : OracleBundle} {view : BridgeView bundle}

/-- A rectangle starts at an in-sheet column and a sheet-major row. The low bits of
the local index select a column.
`crates/binary-jolt-arith/src/family/segments.rs::Rect` -/
structure MRectangle where
  /-- The first in-sheet column. -/
  column : ℕ
  /-- The first row. -/
  row : ℕ
  /-- The number of local column bits. -/
  logColumns : ℕ

/-- The cell as a cycle and a committed column, including the sheet number.
`crates/binary-jolt-arith/src/family/segments.rs::Rect::cell` -/
def MRectangle.cell (rectangle : MRectangle) (logT index : ℕ) : ℕ × ℕ :=
  let row := rectangle.row + index / 2 ^ rectangle.logColumns
  (row % 2 ^ logT, row / 2 ^ logT * 256 + rectangle.column + index % 2 ^ rectangle.logColumns)

/-- One physical rectangle covers a dyadic interval of ranks and an interval of
cells within each rank.
`crates/binary-jolt-arith/src/family/pointer/packed.rs::RecordSpan` -/
structure MSpan where
  /-- The first rank in the rectangle. -/
  first : ℕ
  /-- The number of rank bits. -/
  logRecords : ℕ
  /-- The first cell within a rank. -/
  offset : ℕ
  /-- The number of cell bits per rank. -/
  logWidth : ℕ
  /-- The rectangle on the committed sheets. -/
  rectangle : MRectangle

/-- The packed cell, absent for a rank without storage.
`crates/binary-jolt-arith/src/family/pointer/packed.rs::RecordRects::cell` -/
def packedCell (spans : List MSpan) (logT rank index : ℕ) : Option (ℕ × ℕ) :=
  (spans.find? fun span => decide (span.first ≤ rank ∧ rank < span.first + 2 ^ span.logRecords ∧
    span.offset ≤ index ∧ index < span.offset + 2 ^ span.logWidth)).map fun span =>
      span.rectangle.cell logT ((rank - span.first) * 2 ^ span.logWidth + (index - span.offset))

/-- The shared advice words and pointer indicators use the same active ranks. When wide
and narrow words coexist, the upper half can occupy the odd cells of each word or a
separate upper segment with one rectangle per dyadic span of the reserved wide records. The
reserved capacities fix the word width. They fix the storage mode together with the
placement's interleaving choice. The live counts only decide which ranks hold records.
`crates/binary-jolt-arith/src/integer/placement.rs::RecordPlacement` -/
structure MPlacement (layout : ConfiguredLayout) where
  /-- The packed word rectangles. -/
  advice : List MSpan
  /-- The packed indicator rectangles. -/
  pointers : List MSpan
  /-- Whether the admitted placement permits interleaving.
  `crates/binary-jolt-arith/src/integer/placement.rs::RecordPlacementImage` -/
  allowInWord : Bool
  /-- The reserved records of each opcode, fixed before the live counts are bound.
  `crates/binary-jolt-arith/src/integer/placement.rs::RecordPlacement::capacities` -/
  capacities : MOpcode → ℕ
  /-- The rectangles of a separate upper segment in compact slot order, one per aligned span
  of the reserved wide records. The list is empty when the halves share a word.
  `crates/binary-jolt-arith/src/integer/placement.rs::RecordPlacement::upper_rects` -/
  upper : List MSpan

/-- A missing cell contributes zero. The rank spans specify which ranks have storage. -/
def cellAt (table : TableView admitted bundle) (data : bundle.Data) (cell : Option (ℕ × ℕ)) :
    F128 :=
  ∑ cycle : Fin (2 ^ admitted.logT), ∑ column : Fin (256 * 2 ^ table.logCommittedSheets),
    if cell = some (cycle.val, column.val) then table.cells data cycle column else 0

/-- Evaluate one tensor functional over all committed sheets, including growth. -/
def tensorAt (table : TableView admitted bundle) (data : bundle.Data)
    (claim : TensorClaim table) : F128 :=
  ∑ cycle, ∑ column, claim.weight cycle column * table.cells data cycle column

variable {layout : ConfiguredLayout}

namespace MPlacement

/-- The number of active ranks of the shared placement. -/
def ranks (layout : ConfiguredLayout) : ℕ := (MOpcode.all.map layout.layout.counts).sum

/-- The number of reserved ranks, before any padding.
`crates/binary-jolt-arith/src/integer/advice.rs::AdviceLayout::new` -/
def reservedRanks (placement : MPlacement layout) : ℕ :=
  (MOpcode.all.map placement.capacities).sum

/-- The number of reserved 64-bit records, counted in every storage mode. Rust computes it
from the capacities. `AdviceLayout::upper_ranks` equals it only when both widths are reserved
and the upper halves form a separate segment. It is zero for in-word and wide-only layouts.
`crates/binary-jolt-arith/src/integer/advice.rs::AdviceLayout::new` -/
def reservedWide (placement : MPlacement layout) : ℕ :=
  ((MOpcode.all.filter fun opcode => opcode.width == 64).map placement.capacities).sum

/-- The advice width common to all reserved classes. It is 64 when every reserved record is
wide and 32 otherwise. A rebind to fewer active classes keeps it. Rust builds no advice layout
without reserved records, and the model then uses 64 like the specification.
`crates/binary-jolt-arith/src/integer/advice.rs::AdviceLayout::new` -/
def sharedWidth (placement : MPlacement layout) : ℕ :=
  if placement.reservedWide = placement.reservedRanks then 64 else 32

/-- The upper slot counts the earlier active wide records in rank order. A wide opcode is
wider than the reserved shared width.
`crates/binary-jolt-arith/src/integer/advice.rs::AdviceLayout::upper_rank` -/
def upperSlot (placement : MPlacement layout) (rank : ℕ) : ℕ :=
  ((List.range rank).filter fun earlier =>
    (layout.rankRecord earlier).any fun record =>
      decide (placement.sharedWidth < record.1.width)).length

/-- Interleave only if the placement permits it, both widths are reserved, and the reserved
upper slots would have the same padded capacity as the reserved shared words. The two halves
then each have 32 cells.
`crates/binary-jolt-arith/src/integer/advice.rs::AdviceLayout::new` -/
def inWord (placement : MPlacement layout) : Bool :=
  placement.allowInWord && decide (placement.sharedWidth = 32 ∧ 0 < placement.reservedWide ∧
    Nat.clog 2 placement.reservedWide = Nat.clog 2 placement.reservedRanks)

/-- The address of a logical advice bit. Under interleaving a narrow bit $j$ sits in
cell $2j$ of its word. The upper segment omits the narrow ranks. Its compact slot selects
the containing upper span and the cell within that span.
`crates/binary-jolt-arith/src/integer/advice.rs::AdviceLayout::upper_rank`,
`crates/binary-jolt-arith/src/integer/placement.rs::RecordPlacement::upper_span`,
`crates/binary-jolt-verifier/src/bitz/front.rs::advice_claims` -/
def adviceCell (placement : MPlacement layout) (rank bit : ℕ) : Option (ℕ × ℕ) :=
  let width := placement.sharedWidth
  if placement.inWord then
    packedCell placement.advice layout.logT rank (2 * (bit % width) + bit / width)
  else if bit < width then
    packedCell placement.advice layout.logT rank bit
  else
    packedCell placement.upper layout.logT (placement.upperSlot rank) (bit - width)

/-- **The physical advice claim.** The claim puts each bit's weight on the cell of that
logical bit and nowhere else. The odd cells of a narrow interleaved word have zero weight.
The claim is therefore a functional of the logical advice cells on an arbitrary commitment.
`crates/binary-jolt-verifier/src/bitz/front.rs::advice_claims`,
`crates/binary-jolt-verifier/src/stages/reduce/cycles/family.rs::Window::vertex` -/
def adviceClaim (placement : MPlacement layout) (table : TableView admitted bundle)
    (endpoint : MEndpoint) : TensorClaim table where
  weight cycle column :=
    ∑ rank ∈ Finset.range (ranks layout), ∑ bit : Fin (2 ^ wordBits),
      if bit.val < endpoint.opcode.width then
        endpoint.onTiles layout rank bit *
          if placement.adviceCell rank bit = some (cycle.val, column.val) then 1 else 0
      else 0
  value := endpoint.value

/-- The placement projects the active advice words from the original sheets. This
condition leaves all unused cells free. -/
def ReadsAdvice (placement : MPlacement layout) (table : TableView admitted bundle)
    (data : bundle.Data) (records : MOpcode → ℕ → MRecord) : Prop :=
  ∀ rank, rank < ranks layout → ∀ opcode index, layout.rankRecord rank = some (opcode, index) →
    ∀ bit : Fin (2 ^ wordBits), bit.val < opcode.width →
      (∃ cycle : Fin (2 ^ admitted.logT), ∃ column : Fin (256 * 2 ^ table.logCommittedSheets),
        placement.adviceCell rank bit = some (cycle.val, column.val)) ∧
      cellAt table data (placement.adviceCell rank bit) =
        MSource.read (records opcode index) bit (.word .advice)

end MPlacement

/-- The read kind fixes its chunk and whether to reflect the equality table.
`crates/binary-jolt-verifier/src/bitz/bridge/certificate.rs::PointerRelation::reads` -/
inductive PointerRead (digits : ℕ)
  | direct (chunk : Fin digits)
  | mirror (chunk : Fin digits)
  | padding

namespace PointerColumns

variable (columns : PointerColumns view)

/-- Read all direct digits, then the reflections of the wider digits, then one
linear combination of the padding indicators.
`crates/binary-jolt-verifier/src/stages/link/pointer.rs::MirrorCertificate::new_with_tables` -/
def readOrder : List (PointerRead columns.digits) :=
  let chunks := List.finRange columns.digits
  chunks.map PointerRead.direct ++
    (chunks.filter fun chunk => decide (1 < columns.width chunk)).map PointerRead.mirror ++
    [.padding]

/-- Values of the equality table on a digit or its bitwise complement. -/
def digitWeight (point : Fin view.logT → F128) (chunk : Fin columns.digits)
    (reflected : Bool) (digit : ℕ) : F128 :=
  let localPoint := subPoint point (columns.offset chunk) (columns.width chunk)
  cubeWeight localPoint (if reflected then 2 ^ columns.width chunk - 1 - digit else digit)

/-- The affine constant restores the missing zero indicator.
`crates/binary-jolt-verifier/src/stages/link/pointer.rs::AuxRead::digit` -/
def readConstant (point : Fin view.logT → F128) : PointerRead columns.digits → F128
  | .direct chunk => columns.digitWeight point chunk false 0
  | .mirror chunk => columns.digitWeight point chunk true 0
  | .padding => 0

/-- Weights of the stored nonzero indicators. Each padding coefficient follows the
optional mirror coefficient for its chunk.
`crates/binary-jolt-verifier/src/stages/link/pointer.rs::AuxRead::digit`,
`crates/binary-jolt-verifier/src/stages/link/pointer.rs::AuxRead::add_padding` -/
def readWeight (point : Fin view.logT → F128) (coefficients : List F128)
    (read : PointerRead columns.digits) (chunk : Fin columns.digits)
    (index : Fin (2 ^ columns.width chunk - 1)) : F128 :=
  let weight := fun reflected =>
    columns.digitWeight point chunk reflected (index.val + 1) +
      columns.digitWeight point chunk reflected 0
  match read with
  | .direct target => if chunk = target then weight false else 0
  | .mirror target => if chunk = target then weight true else 0
  | .padding => coefficients.getD (columns.drawOffset (chunk.val + 1) - 1) 0

/-- The first indicator of a chunk follows the stored indicators of the earlier chunks. -/
def firstIndicator (chunk : Fin columns.digits) : ℕ :=
  (((List.ofFn columns.width).take chunk.val).map fun width => 2 ^ width - 1).sum

end PointerColumns

namespace MPlacement

variable (placement : MPlacement layout) (table : TableView admitted bundle)
  (columns : PointerColumns view) (certificate : PointerCertificateView view)
  (cyclePoint : Fin view.logT → F128) (draws : Fin (pointerDrawCount view certificate) → F128)

/-- The committed address of a nonzero pointer digit. -/
def indicator (rank : Fin (2 ^ view.logRecords)) (chunk : Fin columns.digits)
    (index : Fin (2 ^ columns.width chunk - 1)) : Option (ℕ × ℕ) :=
  packedCell placement.pointers layout.logT rank (columns.firstIndicator chunk + index.val)

-- CHECK: crates/binary-jolt-verifier/src/bitz/bridge/certificate.rs::PointerCertificate::new
-- derives every read, including the padding read, from the same placement.
/-- **The original commitment supplies the pointer indicators.** Every allocated
rank has physical cells, including ranks beyond the active prefix. The direct and
reflected reads depend only on the cycle point. The padding read combines the
same indicators for every choice of coefficients.
`crates/binary-jolt-verifier/src/bitz/bridge/certificate.rs::PointerRelation::reads`,
`crates/binary-jolt-verifier/src/stages/link/pointer.rs::AuxRead::add_padding` -/
def ReadsPointers (data : bundle.Data) : Prop :=
  certificate.digitCount = columns.digits ∧
  certificate.mirrorCount = columns.drawOffset columns.digits ∧
  certificate.readCount = columns.readOrder.length ∧
  (∀ rank chunk index,
    let cell := placement.indicator columns rank chunk index
    (columns.allocated rank = true ↔
      ∃ cycle : Fin (2 ^ admitted.logT), ∃ column : Fin (256 * 2 ^ table.logCommittedSheets),
        cell = some (cycle.val, column.val)) ∧
    cellAt table data cell = boolField (columns.stored data rank chunk index)) ∧
  ∀ (coefficients : Fin certificate.mirrorCount → F128) (read : Fin certificate.readCount)
    (rank : Fin (2 ^ view.logRecords)),
    let kind := columns.readOrder.getD read.val .padding
    certificate.readTable data cyclePoint coefficients read rank =
      columns.readConstant cyclePoint kind + ∑ chunk, ∑ index,
        columns.readWeight cyclePoint (List.ofFn coefficients) kind chunk index *
          boolField (columns.stored data rank chunk index)

/-- Remove the public constant of each affine read from the reported value. Cell
weights include the equality at the record endpoint even for a zero-round member.
`crates/binary-jolt-verifier/src/bitz/bridge/certificate.rs::PointerCertificate::claims` -/
def pointerClaim (point : Fin view.logRecords → F128)
    (values : Fin certificate.readCount → F128) (read : Fin certificate.readCount) :
    TensorClaim table :=
  let kind := columns.readOrder.getD read.val .padding
  { weight := fun cycle column =>
      ∑ rank : Fin (2 ^ view.logRecords), cubeWeight point rank * ∑ chunk, ∑ index,
        if placement.indicator columns rank chunk index = some (cycle.val, column.val) then
          columns.readWeight cyclePoint (List.ofFn (mirrorCoefficients draws)) kind chunk index
        else 0
    value := values read + columns.readConstant cyclePoint kind }

/-- The M group in the joint family member. The pointer certificate fixes the
number of record outputs. Advice follows the pointer reads in the same order
as in the normalized list.
`crates/binary-jolt-verifier/src/stages/reduce/cycles/family/claims.rs::FamilyClaims::extend_integer`,
`crates/binary-jolt-verifier/src/stages/reduce/cycles/family/claims.rs::FamilyClaims::extend_integer_advice` -/
def integerClaims (point : Fin view.logRecords → F128) (values : Fin certificate.readCount → F128)
    (endpoints : MEndpoints) : List (TensorClaim table) :=
  List.ofFn (placement.pointerClaim table columns certificate cyclePoint draws point values) ++
    endpoints.advice.map (placement.adviceClaim table)

end MPlacement

/-- An increment read weights the low 64 columns by the word-bit point. Every other
read selects exactly one column.
`crates/binary-jolt-verifier/src/bitz/bridge/reads.rs::ReadPlan::column_claim` -/
def bridgeColumnWeight (bitPoint : Fin wordBits → F128) (column : ℕ) : BridgeRead → F128
  | .increment => if column < 2 ^ wordBits then cubeWeight bitPoint column else 0
  | .column index => if column = index then 1 else 0

/-- Fold the authenticated reads into the bits member's added column claim.
`crates/binary-jolt-verifier/src/bitz/bridge/reads.rs::ReadPlan::column_claim` -/
def CyclePlan.columnClaim (plan : CyclePlan view) (table : TableView admitted bundle)
    (bitPoint : Fin wordBits → F128) (coefficients reads : Fin plan.reads.length → F128) :
    AddedColumnClaim table.traceColumns where
  columnWeight column :=
    ∑ index, coefficients index * bridgeColumnWeight bitPoint column (plan.reads.get index)
  value := columnValue coefficients reads

end BinaryJoltQed.Piop.Integer
