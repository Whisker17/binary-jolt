import BinaryJoltQed.Piop.Reduce.Cycles.Defs.Table
import BinaryJoltQed.Piop.Reduce.Ports.Defs.Records
import BinaryJoltQed.Spec.Defs.Admission

/-!
# Straddle records in the committed table

The verifier assigns one rectangle per rank span of each segment. Within a rectangle the
low coordinates select the bit of the record and the high coordinates select the local rank.
The same assignment tells the port members which bits to read and the cycle reduction
which cells carry the weights of a tensor claim.

## Main definitions

* `PortPlacement` relates the admitted rectangles to the table of the final cycle reduction.
* `PortPlacement.tablesOf` reads the records from an array of bits.
* `PortPlacement.tables` reads the records from the committed table.

## Main results

See `BinaryJoltQed.Piop.Reduce.Ports.Statements`.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Reduce.Ports

open Interactive Verifier Verifier.Transcript

/-- The sizes of a family's segments, as exponents, in allocator order: one per rank span of the
capacity within each segment. An unoccupied family has no segments.
`crates/binary-jolt-arith/src/straddle/geometry.rs::Segment::pieces` -/
def segmentSizes (geometry : PortGeometry) (family : StraddleFamily) : List ℕ :=
  Spec.straddleSegments geometry.logCycles geometry.logRamWords family.headerFamily
    (if geometry.occupied family then geometry.recordCapacity family else 0)

/-- The admitted placement of the straddle records in the table that the cycle reduction
reads. Admission checks the multiset of segment sizes. The port verifier also checks the
size of each rectangle in segment order, with loads before stores.
`crates/binary-jolt-verifier/src/statement/straddle.rs::FamilyDescriptor::straddle_rectangles`,
`crates/binary-jolt-verifier/src/stages/reduce/ports/batch/claims.rs::tensor_claims` -/
structure PortPlacement (geometry : PortGeometry) {admitted : Admitted} {O : OracleBundle}
    (view : Cycles.TableView admitted O) where
  /-- The registration under which the verifier checked the header. -/
  registration : Spec.Registration
  /-- The header and placement at the trace length of the cycle reduction. -/
  configured : Spec.Admitted registration admitted.logT
  /-- The header fixes the occupied families and their pointer and record sizes. -/
  dimensions : geometry = PortGeometry.ofAdmitted configured
  /-- The two reductions use the same RAM size. -/
  ram : geometry.logRamWords = admitted.logKRam
  /-- The committed sheets contain exactly the rows of the placement. -/
  sheets : view.logCommittedSheets = configured.placement.logSheets
  /-- Each straddle rectangle has the size of its assigned segment. The M rectangles follow. -/
  sizes :
    let sizes := (occupiedFamilies geometry).flatMap (segmentSizes geometry)
    (configured.placement.rects.take sizes.length).map Spec.Rect.logCells = sizes

variable {geometry : PortGeometry} {admitted : Admitted} {O : OracleBundle}
  {view : Cycles.TableView admitted O}

/-- The segment and local index of each stored pointer bit. A digit of width $w$ occupies
blocks of $2^{w-1}, \ldots, 1$ consecutive indicators, in that order.
`crates/binary-jolt-verifier/src/stages/reduce/ports/straddle/geometry.rs::straddle_family` -/
def pointerPositions (bits : ℕ) : List (ℕ × ℕ) :=
  (Spec.digitSegments 0 bits).zipIdx.flatMap fun block =>
    (List.range (2 ^ block.1)).map fun index => (block.2, index)

/-- Locate a bit of a logical segment in the family's physical rectangles. Each segment
uses the same descending rank spans. The suffix beyond the capacity has no address.
`crates/binary-jolt-arith/src/straddle/geometry.rs::Segment::pieces`,
`crates/binary-jolt-arith/src/family/capacity/table.rs::RecordTable::virtual_suffix` -/
def segmentAddress (geometry : PortGeometry) (family : StraddleFamily)
    (slot segment index : ℕ) : Option (ℕ × ℕ) := do
  let offsets := Spec.straddleOffsets geometry.logCycles geometry.logRamWords family.headerFamily
  let exponent ← offsets[segment]?
  let capacity := geometry.recordCapacity family
  let spans := Spec.dyadicSpans capacity
  let start := fun k => capacity / 2 ^ (k + 1) * 2 ^ (k + 1)
  let width := 2 ^ exponent
  let bit := index + width * slot
  let span ← spans.zipIdx.find? fun p =>
    decide (width * start p.1 ≤ bit ∧ bit < width * (start p.1 + 2 ^ p.1))
  return (segment * spans.length + span.2, bit - width * start span.1)

/-- The bit of a segment at a record slot and local index. Rectangle columns vary first,
then rows. Each group of $2^t$ rows is one sheet of 256 columns in the cycle reduction.
`crates/binary-jolt-verifier/src/stages/reduce/cycles/family.rs::TensorRead::lifted_at_cell` -/
def PortPlacement.segmentBit (placement : PortPlacement geometry view)
    (bits : Fin (2 ^ admitted.logT) → Fin view.committedColumns → Bool)
    (family : StraddleFamily) (slot : Vertex (geometry.recordBits family))
    (segment index : ℕ) : Bool :=
  let first := if family = .store then (segmentSizes geometry .load).length else 0
  let address := segmentAddress geometry family (vertexIndex slot) segment index
  match address.bind (fun p =>
      placement.configured.placement.rects[first + p.1]?.map fun rect => (rect, p.2)) with
  | none => false
  | some piece =>
    let rect := piece.1
    let position := piece.2
    let row := rect.row + position / 2 ^ rect.logColumns
    let cycle := row % 2 ^ admitted.logT
    let column := row / 2 ^ admitted.logT * 256 + rect.column + position % 2 ^ rect.logColumns
    if hCell : cycle < 2 ^ admitted.logT ∧ column < view.committedColumns then
      geometry.occupied family && bits ⟨cycle, hCell.1⟩ ⟨column, hCell.2⟩
    else false

/-- The records read from an array of bits by the admitted placement. Old words come first,
then the store source, the flags, the cycle digits and the RAM-base digits.
`crates/binary-jolt-arith/src/straddle/geometry.rs::Family::segments` -/
def PortPlacement.tablesOf (placement : PortPlacement geometry view)
    (bits : Fin (2 ^ admitted.logT) → Fin view.committedColumns → Bool) : PortTables geometry :=
  fun family slot =>
    let read := placement.segmentBit bits family slot
    let firstFlag := if family = .store then 2 else 1
    let firstCycle := firstFlag + family.flagCount
    let firstBase := firstCycle + (Spec.digitSegments 0 geometry.logCycles).length
    let pointer := fun (first width index : ℕ) =>
      match (pointerPositions width)[index]? with
      | some (block, localIndex) => read (first + block) localIndex
      | none => false
    { oldWord := fun lane => BitVec.ofFnLE fun bit : Fin 64 => read 0 (64 * lane.val + bit.val)
      source := if family = .store then BitVec.ofFnLE fun bit : Fin 64 => read 1 bit.val else 0
      flag := fun flag => read (firstFlag + flag.val) 0
      cycleAux := fun index => pointer firstCycle geometry.logCycles index.val
      baseAux := fun index => pointer firstBase geometry.logRamWords index.val }

/-- Every committed cell is the field encoding of a bit. This lets the cycle reduction use
field-valued cells while the port members read Boolean records. -/
def PortPlacement.Binary (_placement : PortPlacement geometry view) (data : O.Data) : Prop :=
  ∀ cycle column, view.cells data cycle column = 0 ∨ view.cells data cycle column = 1

/-- The port tables extracted from the same committed cells as the tensor claims. -/
def PortPlacement.tables (placement : PortPlacement geometry view) (data : O.Data) :
    PortTables geometry :=
  open Classical in
  placement.tablesOf fun cycle column => decide (view.cells data cycle column = 1)

end BinaryJoltQed.Piop.Reduce.Ports
