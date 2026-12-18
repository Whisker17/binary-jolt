import Mathlib.Data.Nat.Log
import BinaryJoltQed.Piop.Integer.Records.Defs.Class

/-!
# The admitted M layouts and their integer systems

The integer PIOP queries a padded logical Boolean vector of $2^n$ bits across $2^m$ slots.
The committed trace, advice words and cycle pointers determine the virtual operands and flags.
A *layout* says which record each slot holds and
where each logical bit of the slot's record sits in the bit vector. Rust has two layouts
(`crates/binary-jolt-verifier/src/bitz/piop/layout.rs::IntegerLayout`):
* the *per-class* (P1) layout splits each present opcode's declared capacity $B$ into its dyadic
  rank spans, gives each span a block of slots, fills the ranks after the live records with the
  opcode's public padding record, and places each span's columns in pieces of the bit vector;
* the *shared* layout places the live records in dyadic tiles of the slots, with a zero tail and
  no padding record, and gives every slot the same power-of-two width of bits.

An admitted layout defines an `IntegerSystem`: each slot carries the forms of its record's class,
moved to the bit positions of the layout, and each unused slot carries zero forms.

## Main definitions

* `Block`, `Rectangle`, `SharedTile`, `Placement`, `MLayout`: a layout.
* `SlotSpan`, `BitPiece`, `SlotSpans`, `slotSpansWith`, `optimalWidenMask`: the P1 rank spans
  and bit pieces of the declared capacities.
* `liveBlocks`, `p1Layout`: the shared layout's class blocks and the P1 layout.
* `canonicalTiles`: the shared layout's ordering of live records.
* `MLayout.Admitted`: the layouts that Rust's constructors return.
* `MLayout.slotRecord`, `MLayout.bitPosition`: the record of each slot and the position of each
  of its logical bits.
* `MLayout.slotForm`, `MLayout.ResidualBounded`, `MLayout.toIntegerSystem`: the integer system of
  a layout.
* `recordAt`, `MLayout.logicalVector`, `MLayout.projectBit`: the bit vector of the records, and
  the projection of a bit vector back to the logical bits of a slot.
* `pointEq`, `blockWeight`, `classBitWeight`, `rectangleWeight`, `perClassCoefficientAt`: the
  block constants and bit weights of the per-class layout.
* `sharedMass`, `sharedCoefficientAt`: the corresponding weights on shared rows.

## Main results

This file states no theorems. The statements are in `Piop/Integer/Records/Statements.lean`.
-/

namespace BinaryJoltQed.Piop.Integer.Records

open scoped BigOperators

/-- **A block of record slots**: the opcode, its live records, the base-two logarithm of its
number of slots, and its first slot. A P1 block holds one rank span of its class, and a block of
a shared layout holds the capacity of its class rounded up to a power of two.
`crates/binary-jolt-verifier/src/bitz/piop/layout.rs::Block` -/
structure Block where
  /-- The opcode of the block's records. -/
  opcode : MOpcode
  /-- The number of live records. -/
  records : ℕ
  /-- The base-two logarithm of the number of slots. -/
  logCapacity : ℕ
  /-- The first slot. -/
  offset : ℕ

/-- **A rectangle of the per-class layout**: the columns `firstBit` to
`firstBit + 2^logWidth - 1` of every slot of block `block`, at bit `offset` of the bit vector.
Column $c$ of the block's local record $i$ sits at bit `offset + c + 2^logWidth * i`.
`crates/binary-jolt-verifier/src/bitz/piop/layout.rs::Rectangle` -/
structure Rectangle where
  /-- The index of the block in `MLayout.blocks`. -/
  block : ℕ
  /-- The first logical bit. -/
  firstBit : ℕ
  /-- The base-two logarithm of the number of columns. -/
  logWidth : ℕ
  /-- The first bit in the bit vector. -/
  offset : ℕ

/-- **A tile of the shared layout**: $2^h$ consecutive live records of one opcode, from local
record `localStart`, at slots `offset` to `offset + 2^h - 1`.
`crates/binary-jolt-arith/src/family/dyadic_tiles.rs::DyadicTile` -/
structure SharedTile where
  /-- The opcode of the tile's records. -/
  opcode : MOpcode
  /-- The first local record of the opcode in the tile. -/
  localStart : ℕ
  /-- The base-two logarithm $h$ of the tile's size. -/
  logSize : ℕ
  /-- The first slot of the tile. -/
  offset : ℕ

/-- The placement of the bits: per-class rectangles, or a shared width with the tiles of the
records. `crates/binary-jolt-verifier/src/bitz/piop/layout.rs::IntegerLayout` -/
inductive Placement
  /-- The per-class layout, with its rectangles in bit order. -/
  | perClass (rectangles : List Rectangle)
  /-- The shared layout, with $2^{\text{logWidth}}$ bits per slot and its tiles. -/
  | shared (logWidth : ℕ) (tiles : List SharedTile)

/-- **An M layout**: the record count of each opcode, the blocks, the number of slots $2^m$
and bits $2^n$, the placement, and the declared class capacities.
`crates/binary-jolt-verifier/src/bitz/piop/layout.rs::IntegerLayout` -/
structure MLayout where
  /-- The number of records of each opcode at or below which a rank is live. -/
  counts : MOpcode → ℕ
  /-- The blocks, in Rust's order. -/
  blocks : List Block
  /-- The base-two logarithm $m$ of the number of slots. -/
  logSlots : ℕ
  /-- The base-two logarithm $n$ of the number of bits. -/
  logBits : ℕ
  /-- The placement of the bits. -/
  placement : Placement
  /-- Capacities in opcode order. A shared plan before binding uses its counts directly.
  `crates/binary-jolt-verifier/src/bitz/piop/layout.rs::IntegerLayout::class_capacity` -/
  reservation : List ℕ

/-- The class domain remains fixed when the live prefix changes.
`crates/binary-jolt-verifier/src/bitz/piop/layout.rs::IntegerLayout::class_capacity` -/
def MLayout.capacities (layout : MLayout) (op : MOpcode) : ℕ :=
  layout.reservation.getD op.index.val (layout.counts op)

/-- Earlier spans of this opcode determine the class rank at the start of each P1 block.
`crates/binary-jolt-verifier/src/bitz/piop/layout.rs::IntegerLayout::packed` -/
def MLayout.rankStarts (layout : MLayout) : List ℕ :=
  match layout.placement with
  | .shared .. => []
  | .perClass _ => layout.blocks.zipIdx.map fun (block, i) =>
      (((layout.blocks.take i).filter fun prior => prior.opcode == block.opcode).map
        fun prior => 2 ^ prior.logCapacity).sum

/-- Sparse verification visits each reserved opcode once, including a zero live prefix.
`crates/binary-jolt-verifier/src/bitz/piop/layout.rs::IntegerLayout::m_blocks` -/
def MLayout.classBlocks (layout : MLayout) : List Block :=
  (MOpcode.all.filter fun op => decide (layout.capacities op ≠ 0)).map fun op =>
    ⟨op, layout.counts op, Nat.clog 2 (layout.capacities op), 0⟩

/-- Reading the catalogue in opcode order recovers every declared capacity.
`crates/binary-jolt-verifier/src/bitz/piop/layout.rs::IntegerLayout::class_capacity` -/
theorem MLayout.capacity_map (layout : MLayout) (caps : MOpcode → ℕ)
    (stored : layout.reservation = MOpcode.all.map caps) : layout.capacities = caps := by
  funext op
  rw [MLayout.capacities, stored]
  rcases op with op | op <;> cases op <;> rfl

/-- The largest exponent of a bit vector, $2^{48}$ bits.
`crates/binary-jolt-verifier/src/bitz/piop/layout.rs::MAX_LOG_BITS` -/
def maxLogBits : ℕ := 48

/-- **The live blocks**: one block per opcode with records, in opcode order, with capacity
$2^{\lceil \log_2 c \rceil}$ and offset zero.
`crates/binary-jolt-verifier/src/bitz/piop/layout.rs::IntegerLayout::live_blocks` -/
def liveBlocks (counts : MOpcode → ℕ) : List Block :=
  (MOpcode.all.filter fun op => decide (counts op ≠ 0)).map fun op =>
    ⟨op, counts op, Nat.clog 2 (counts op), 0⟩

/-- The exponents of the powers of two in the binary expansion of a width or count,
largest first. Each power gives one rank span, one piece of a split class or one tile of a
shared class. `crates/binary-jolt-arith/src/family/capacity.rs::spans` -/
def dyadicExponents (value : ℕ) : List ℕ :=
  ((List.range (value.log2 + 1)).filter fun exponent => value.testBit exponent).reverse

/-- The number of columns or records before the part of size $2^j$. Clearing bits $0$ through
$j$ leaves the sum of the larger parts. -/
def dyadicStart (value j : ℕ) : ℕ :=
  value / 2 ^ (j + 1) * 2 ^ (j + 1)

/-- The first index and exponent of each aligned span of `count` items, widest first.
`crates/binary-jolt-arith/src/family/capacity.rs::ranges` -/
def dyadicRanges (count : ℕ) : List (ℕ × ℕ) :=
  (dyadicExponents count).map fun exponent => (dyadicStart count exponent, exponent)

/-! ### The P1 slot spans -/

/-- **One rank span of the P1 layout**: the $2^h$ class ranks from `firstRank` of one opcode, in
the slots from `slotBase`.
`crates/binary-jolt-arith/src/family/capacity/slots.rs::SlotSpan` -/
structure SlotSpan where
  /-- The opcode of the span's records. -/
  opcode : MOpcode
  /-- The first class rank of the span. -/
  firstRank : ℕ
  /-- The base-two logarithm $h$ of the number of ranks. -/
  logHeight : ℕ
  /-- The first slot of the span. -/
  slotBase : ℕ
  deriving DecidableEq

/-- **One bit piece of the P1 layout**: the $2^w$ logical bits from `firstBit` of every rank of a
span, at bit `offset` of the bit vector.
`crates/binary-jolt-arith/src/family/capacity/slots.rs::BitPiece` -/
structure BitPiece where
  /-- The rank span of the piece. -/
  span : SlotSpan
  /-- The first logical bit. -/
  firstBit : ℕ
  /-- The base-two logarithm $w$ of the number of columns. -/
  logWidth : ℕ
  /-- The first bit in the bit vector. -/
  offset : ℕ

/-- The base-two logarithm of the number of bits of a piece.
`crates/binary-jolt-arith/src/family/capacity/slots.rs::BitPiece::area` -/
def BitPiece.logArea (piece : BitPiece) : ℕ := piece.logWidth + piece.span.logHeight

/-- **The P1 spans and pieces of the declared capacities.** The rank spans of every present
class, sorted by decreasing height, then opcode, then first rank, take consecutive slots from
zero. A class whose logical width is a power of two, or which `widenMask` widens, has one piece
per span of its padded width. Another class has one piece per set bit of its width. The pieces,
sorted by decreasing area, then opcode, first rank and first bit, take consecutive bits from zero.
`equations` and `bits` are the assigned slots and bits.
`crates/binary-jolt-arith/src/family/capacity/slots.rs::SlotSpans` -/
structure SlotSpans where
  /-- The rank spans in slot order. -/
  spans : List SlotSpan
  /-- The bit pieces in bit order. -/
  pieces : List BitPiece
  /-- The number of assigned slots. -/
  equations : ℕ
  /-- The number of assigned bits. -/
  bits : ℕ

/-- Whether a logical width is a power of two. -/
def isPowerOfTwo (width : ℕ) : Bool := decide (width = 2 ^ Nat.clog 2 width)

/-- The widen mask uses the global record type ID. The M classes start at ID six.
`crates/binary-jolt-arith/src/family/capacity/entries.rs::RecordType::id` -/
def widenBit (opcode : MOpcode) : ℕ := 2 ^ (6 + opcode.index.val)

/-- **The P1 spans for a widen mask.** See `SlotSpans`.
`crates/binary-jolt-arith/src/family/capacity/slots.rs::SlotSpans::with_widen_mask` -/
def slotSpansWith (capacities : MOpcode → ℕ) (widenMask : ℕ) : SlotSpans :=
  let ranks := MOpcode.all.flatMap fun opcode =>
    (dyadicRanges (capacities opcode)).map fun (first, log) => (opcode, first, log)
  let sorted := ranks.mergeSort fun (left right : MOpcode × ℕ × ℕ) =>
    decide (right.2.2 < left.2.2 ∨ right.2.2 = left.2.2 ∧
      (left.1.index < right.1.index ∨ left.1 = right.1 ∧ left.2.1 ≤ right.2.1))
  let spans := sorted.zipIdx.map fun ((opcode, first, log), index) =>
    (⟨opcode, first, log, ((sorted.take index).map fun rank => 2 ^ rank.2.2).sum⟩ : SlotSpan)
  let unplaced := spans.flatMap fun span =>
    let width := span.opcode.integerClass.logicalBits
    if isPowerOfTwo width || (widenMask &&& widenBit span.opcode != 0) then
      [(⟨span, 0, Nat.clog 2 width, 0⟩ : BitPiece)]
    else (dyadicRanges width).map fun (first, log) => (⟨span, first, log, 0⟩ : BitPiece)
  let ordered := unplaced.mergeSort fun (left right : BitPiece) =>
    decide (right.logArea < left.logArea ∨ right.logArea = left.logArea ∧
      (left.span.opcode.index < right.span.opcode.index ∨
        left.span.opcode = right.span.opcode ∧ (left.span.firstRank < right.span.firstRank ∨
          left.span.firstRank = right.span.firstRank ∧ left.firstBit ≤ right.firstBit)))
  let pieces := ordered.zipIdx.map fun (piece, index) =>
    { piece with offset := ((ordered.take index).map fun prior => 2 ^ prior.logArea).sum }
  ⟨spans, pieces, (spans.map fun span => 2 ^ span.logHeight).sum,
    (pieces.map fun piece => 2 ^ piece.logArea).sum⟩

/-- The number of set bits. -/
def setBits (value : ℕ) : ℕ := (dyadicExponents value).length

/-- **The default widen mask.** A class whose width $b$ is not a power of two can widen to
$2^{\lceil \log_2 b \rceil}$ columns at a cost of $(2^{\lceil \log_2 b \rceil} - b) B$ bits for
capacity $B$, and save $(\mathrm{popcount}(b) - 1) \cdot \mathrm{popcount}(B)$ pieces. Among the
sets of such classes whose total cost fits the spare bits below the next power of two of the
logical bits $\sum b B$, choose the most saved pieces, then the least cost, then the least mask.
`crates/binary-jolt-arith/src/family/capacity/slots.rs::optimal_widen_mask` -/
def optimalWidenMask (capacities : MOpcode → ℕ) : ℕ :=
  let logical := (MOpcode.all.map fun opcode =>
    opcode.integerClass.logicalBits * capacities opcode).sum
  let spare := 2 ^ Nat.clog 2 logical - logical
  let candidates := MOpcode.all.filterMap fun opcode =>
    let width := opcode.integerClass.logicalBits
    let cost := (2 ^ Nat.clog 2 width - width) * capacities opcode
    if capacities opcode = 0 ∨ isPowerOfTwo width ∨ spare < cost then none
    else some (widenBit opcode, cost, (setBits width - 1) * setBits (capacities opcode))
  let key := fun (chosen : List (ℕ × ℕ × ℕ)) =>
    ((chosen.map fun candidate => candidate.2.2).sum, (chosen.map fun candidate => candidate.2.1).sum,
      (chosen.map Prod.fst).sum)
  let feasible := candidates.sublists.filter fun chosen => (key chosen).2.1 ≤ spare
  let better := fun (left right : ℕ × ℕ × ℕ) =>
    right.1 < left.1 ∨ right.1 = left.1 ∧ (left.2.1 < right.2.1 ∨
      left.2.1 = right.2.1 ∧ left.2.2 < right.2.2)
  (feasible.foldl (fun best chosen => if better (key chosen) best then key chosen else best)
    (0, 0, 0)).2.2

/-- **The P1 layout of the declared capacities with live counts `counts`.** Block $i$ holds span
$i$, with the live ranks of the span among its $2^h$ ranks, and rectangle $j$ holds piece $j$.
$2^m$ and $2^n$ are the assigned slots and bits rounded up to powers of two.
`crates/binary-jolt-verifier/src/bitz/piop/layout.rs::IntegerLayout::from_bigint_plan`,
`crates/binary-jolt-verifier/src/bitz/piop/layout.rs::IntegerLayout::bind_bigint_counts` -/
def p1Layout (capacities counts : MOpcode → ℕ) (widenMask : ℕ) : MLayout :=
  let layout := slotSpansWith capacities widenMask
  let blocks := layout.spans.map fun span =>
    (⟨span.opcode, min (counts span.opcode - span.firstRank) (2 ^ span.logHeight), span.logHeight,
      span.slotBase⟩ : Block)
  let rectangles := layout.pieces.map fun piece =>
    (⟨layout.spans.findIdx (· == piece.span), piece.firstBit, piece.logWidth, piece.offset⟩ :
      Rectangle)
  ⟨counts, blocks, Nat.clog 2 layout.equations, Nat.clog 2 layout.bits, .perClass rectangles,
    MOpcode.all.map capacities⟩

/-- The number of slots the blocks fill. -/
def slotTotal (blocks : List Block) : ℕ :=
  (blocks.map fun block => 2 ^ block.logCapacity).sum

/-- The base-two logarithm of the number of bits of a rectangle: its columns times its block's
slots (`Rectangle::is_full_height`). -/
def rectangleLogSize (blocks : List Block) (rectangle : Rectangle) : ℕ :=
  rectangle.logWidth + ((blocks[rectangle.block]?.map Block.logCapacity).getD 0)

/-- Assign consecutive global slots to the tiles, preserving each class's local indices.
`crates/binary-jolt-arith/src/family/dyadic_tiles.rs::DyadicTiledTable::from_counts` -/
def placeTiles (start : ℕ) : List SharedTile → List SharedTile
  | [] => []
  | tile :: rest =>
      { tile with offset := start } :: placeTiles (start + 2 ^ tile.logSize) rest

-- NOTE: The spec gives each opcode one interval. Rust interleaves the opcodes' dyadic tiles.
/-- **The shared tiles in global slot order.** Each set bit of the count gives a tile, largest
first within its class. Rust sorts all tiles by decreasing size, breaking ties in opcode order,
and packs them from slot zero. Only the suffix after all the tiles is unused.
`crates/binary-jolt-arith/src/family/dyadic_tiles.rs::DyadicTiledTable::from_counts` -/
def canonicalTiles (counts : MOpcode → ℕ) : List SharedTile :=
  let tiles : List SharedTile := MOpcode.all.flatMap fun opcode =>
    (dyadicExponents (counts opcode)).map fun exponent =>
      (⟨opcode, dyadicStart (counts opcode) exponent, exponent, 0⟩ : SharedTile)
  placeTiles 0 (tiles.mergeSort fun left right => decide (right.logSize ≤ left.logSize))

/-- **The shared slots hold the canonical tiles.** Rust converts each count to a 32-bit
unsigned integer and the row exponent to a trace exponent, then checks the total against
the row capacity. A single record needs zero row coordinates.
`crates/binary-jolt-arith/src/family/dyadic_tiles.rs::DyadicTiledTable::rv64m`,
`crates/binary-jolt-arith/src/trace_exponent.rs::TraceExponent` -/
def TilesAdmitted (counts : MOpcode → ℕ) (logSlots : ℕ) (tiles : List SharedTile) : Prop :=
  (∀ opcode, counts opcode < 2 ^ 32) ∧ logSlots ≤ 31 ∧
  (MOpcode.all.map counts).sum ≤ 2 ^ logSlots ∧ tiles = canonicalTiles counts

/-- Both layouts reserve at least one class and bound each live count by its capacity.
P1 splits the reservation into spans. Shared rows keep the reserved height and width
when the verifier replaces the tiles with those of the live counts.
`crates/binary-jolt-verifier/src/bitz/piop/layout.rs::IntegerLayout::bind_bigint_counts`,
`crates/binary-jolt-verifier/src/bitz/piop/layout.rs::IntegerLayout::from_shared` -/
def MLayout.Admitted (layout : MLayout) : Prop :=
  layout.logBits ≤ maxLogBits ∧
  ((∃ op, layout.capacities op ≠ 0) ∧ (∀ op, layout.capacities op < 2 ^ 32) ∧
    (∀ op, layout.counts op ≤ layout.capacities op)) ∧
  match layout.placement with
  | .perClass _ =>
      ∃ widenMask,
        Nat.clog 2 (slotSpansWith layout.capacities widenMask).bits =
          Nat.clog 2 (slotSpansWith layout.capacities (optimalWidenMask layout.capacities)).bits ∧
        layout = p1Layout layout.capacities layout.counts widenMask
  | .shared logWidth tiles =>
      layout.blocks = layout.classBlocks ∧
      layout.logSlots = Nat.clog 2 ((MOpcode.all.map layout.capacities).sum) ∧
      logWidth = Nat.clog 2
        ((layout.blocks.map fun block => block.opcode.integerClass.logicalBits).foldr max 0) ∧
      layout.logBits = layout.logSlots + logWidth ∧
      TilesAdmitted layout.counts layout.logSlots tiles

/-- The live prefix fits even when no record of this opcode executes.
`crates/binary-jolt-arith/src/family/capacity/maps.rs::Reserved::bind` -/
theorem MLayout.Admitted.live_le {layout : MLayout} (h : layout.Admitted) (op : MOpcode) :
    layout.counts op ≤ layout.capacities op := h.2.1.2.2 op

/-- The arithmetic path has a positive reservation, including for an empty trace of M events.
`crates/binary-jolt-verifier/src/bitz/plan/mod.rs::plan_selected` -/
theorem MLayout.Admitted.reserved {layout : MLayout} (h : layout.Admitted) :
    0 < (MOpcode.all.map layout.capacities).sum := by
  obtain ⟨op, pos⟩ := h.2.1.1
  have mem : op ∈ MOpcode.all := by rcases op with op | op <;> cases op <;> decide
  exact (Nat.pos_of_ne_zero pos).trans_le (List.single_le_sum (fun _ _ => Nat.zero_le _) _
    (List.mem_map.mpr ⟨op, mem, rfl⟩))

namespace MLayout

variable (layout : MLayout)

/-- **The record of a slot**: the opcode and the class rank of the block or tile that contains
the slot, or nothing for a slot outside them. A P1 block's ranks start at its rank start. In the
per-class layout a rank at or past the class's live count is a padding slot.
`crates/binary-jolt-verifier/src/bitz/piop/layout.rs::Block::live_tiles` -/
def slotRecord (slot : ℕ) : Option (MOpcode × ℕ) :=
  match layout.placement with
  | .perClass _ =>
      (layout.blocks.findIdx? fun block =>
          decide (block.offset ≤ slot ∧ slot < block.offset + 2 ^ block.logCapacity)).bind
        fun index => layout.blocks[index]?.map fun block =>
          (block.opcode, layout.rankStarts.getD index 0 + (slot - block.offset))
  | .shared _ tiles =>
      (tiles.find? fun tile =>
          decide (tile.offset ≤ slot ∧ slot < tile.offset + 2 ^ tile.logSize)).map
        fun tile => (tile.opcode, tile.localStart + (slot - tile.offset))

/-- **The position of logical bit `bit` of slot `slot`** in the bit vector:
* per class: `offset + (bit - firstBit) + 2^logWidth * i` for the rectangle of the slot's block
  that holds the column and the slot's local index $i$;
* shared: `bit + 2^w * slot` for a bit below the width $2^w$.
`crates/binary-jolt-verifier/src/bitz/piop/weight/mod.rs::coefficient_at` -/
def bitPosition (slot bit : ℕ) : Option ℕ :=
  match layout.placement with
  | .perClass rectangles =>
      match layout.blocks.findIdx? (fun block =>
          decide (block.offset ≤ slot ∧ slot < block.offset + 2 ^ block.logCapacity)) with
      | none => none
      | some index =>
          match layout.blocks[index]? with
          | none => none
          | some block =>
              (rectangles.find? fun r =>
                  decide (r.block = index ∧ r.firstBit ≤ bit ∧ bit < r.firstBit + 2 ^ r.logWidth)).map
                fun r => r.offset + (bit - r.firstBit) + 2 ^ r.logWidth * (slot - block.offset)
  | .shared logWidth _ => if bit < 2 ^ logWidth then some (bit + 2 ^ logWidth * slot) else none

/-- The number $E$ of equation slots: the most equations of a present class, at least one.
`crates/binary-jolt-verifier/src/bitz/piop/layout.rs::IntegerLayout::equation_slots` -/
def equationCount : ℕ :=
  max 1 ((layout.blocks.map fun block => block.opcode.integerClass.equations.length).foldr max 0)

/-- Every layout has at least one equation slot. -/
theorem equationCount_pos : 0 < layout.equationCount :=
  Nat.lt_of_lt_of_le Nat.one_pos (le_max_left _ _)

/-- The integer bound $D$: the largest $D_c$ of a present class.
`crates/binary-jolt-verifier/src/bitz/plan/mod.rs::BitzPlan` -/
def logBound : ℕ :=
  (layout.blocks.map fun block => defectBits block.opcode).foldr max 0

/-- **The form of one side of one equation of a slot**: the form of the slot's class with each
logical bit moved to its position, or the zero form for an unused slot or equation. Padding
slots carry their class's forms. -/
def slotForm (equation : ℕ) (side : FormSide) (slot : ℕ) : AffineForm (Fin (2 ^ layout.logBits)) :=
  match layout.slotRecord slot with
  | none => ⟨0, fun _ => 0⟩
  | some (op, _) =>
      { constant := op.integerClass.formConstant equation side
        coefficient := fun position =>
          ∑ bit ∈ Finset.range op.integerClass.logicalBits,
            if layout.bitPosition slot bit = some position.val then
              op.integerClass.bitCoefficient equation side bit
            else 0 }

/-- **The residual bound of a layout**: on every assignment of the bits, every residual of every
slot is below $2^D$ in absolute value. -/
def ResidualBounded : Prop :=
  ∀ (bits : Fin (2 ^ layout.logBits) → Bool) (equation : Fin layout.equationCount)
    (slot : Fin (2 ^ layout.logSlots)),
    |(layout.slotForm equation .left slot).eval bits * (layout.slotForm equation .right slot).eval bits -
      (layout.slotForm equation .output slot).eval bits| < 2 ^ layout.logBound

/-- **The integer system of a layout** with the residual bound. -/
def toIntegerSystem (hBound : layout.ResidualBounded) : IntegerSystem where
  logRecords := layout.logSlots
  logBits := layout.logBits
  equationCount := layout.equationCount
  equationCount_pos := layout.equationCount_pos
  form equation side slot := layout.slotForm equation side slot
  logBound := layout.logBound
  residual_lt := hBound

end MLayout

/-- The record at local index `index` of opcode `op`: the live record below the count, and the
padding record past it. -/
def recordAt (counts : MOpcode → ℕ) (live : MOpcode → ℕ → MRecord) (op : MOpcode) (index : ℕ) :
    MRecord :=
  if index < counts op then live op index else dummyRecord op

namespace MLayout

variable (layout : MLayout)

/-- Logical bit `bit` of the record of slot `slot`, false for an unused slot. -/
def slotBit (live : MOpcode → ℕ → MRecord) (slot bit : ℕ) : Bool :=
  match layout.slotRecord slot with
  | none => false
  | some (op, index) => (recordAt layout.counts live op index).logicalBit op bit

open Classical in
/-- **The bit vector of the records**: a bit is set when it is the position of a set logical bit
of a slot's record. -/
noncomputable def logicalVector (live : MOpcode → ℕ → MRecord) : Fin (2 ^ layout.logBits) → Bool :=
  fun position => decide (∃ slot < 2 ^ layout.logSlots, ∃ bit,
    layout.bitPosition slot bit = some position.val ∧ layout.slotBit live slot bit = true)

/-- **The logical-bit projection**: logical bit `bit` of slot `slot` read from a bit vector at
its position, false when the bit has no position. -/
def projectBit (bits : Fin (2 ^ layout.logBits) → Bool) (slot bit : ℕ) : Bool :=
  match layout.bitPosition slot bit with
  | some position => if h : position < 2 ^ layout.logBits then bits ⟨position, h⟩ else false
  | none => false

end MLayout

section Weights

variable {R : Type} [CommRing R]

/-- Coordinates `start` to `start + len - 1` of a point, zero past its end. -/
def subPoint {count : ℕ} (point : Fin count → R) (start len : ℕ) : Fin len → R :=
  fun j => if h : start + j.val < count then point ⟨start + j.val, h⟩ else 0

/-- The equality polynomial of two points, $\prod_j (x_j y_j + (1 - x_j)(1 - y_j))$. -/
def pointEq {count : ℕ} (x y : Fin count → R) : R :=
  ∏ j, (x j * y j + (1 - x j) * (1 - y j))

/-- **The weight of a block at the record point** $\rho$:
$\mathrm{eq}(\rho_{\ge c}, \text{offset} / 2^c)$ for a block of $2^c$ slots. The low coordinates
sum away over the block. Rust skips the factor (`None`) when the block fills every slot; the
product over no coordinate is one.
`crates/binary-jolt-verifier/src/bitz/piop/query.rs::block_weight` -/
def blockWeight {count : ℕ} (point : Fin count → R) (block : Block) : R :=
  cubeWeight (subPoint point block.logCapacity (count - block.logCapacity))
    (block.offset / 2 ^ block.logCapacity)

/-- The weight of logical bit `bit` of an opcode's class under the claim weights $\lambda$:
$\sum_{e, \text{side}} \lambda_{3e + \text{side}} \cdot \mathrm{coeff}_{e,\text{side}}(\text{bit})$. -/
def classBitWeight (op : MOpcode) (claimWeight : ℕ → R) (bit : ℕ) : R :=
  ∑ equation ∈ Finset.range op.integerClass.equations.length, ∑ side : FormSide,
    claimWeight (3 * equation + side.index) *
      (op.integerClass.bitCoefficient equation side bit : R)

/-- **The weight of a rectangle at the record point** $\rho$ and the bit point $r$, split as
$r = (r_{\text{bits}}, r_{\text{records}}, r_{\text{high}})$ with $2^{\text{logWidth}}$ columns
and $2^c$ records: $\mathrm{eq}(r_{\text{high}}, \text{offset} / 2^{\text{logWidth} + c}) \cdot
\mathrm{eq}(\rho_{< c}, r_{\text{records}}) \cdot \sum_{\text{col}} \mathrm{eq}(r_{\text{bits}},
\text{col}) \, \text{classBitWeight}(\text{firstBit} + \text{col})$.
`crates/binary-jolt-verifier/src/bitz/piop/weight/mod.rs::coefficient_at` -/
def rectangleWeight {logSlots logBits : ℕ} (blocks : List Block) (recordPoint : Fin logSlots → R)
    (bitPoint : Fin logBits → R) (claimWeight : ℕ → R) (rectangle : Rectangle) : R :=
  match blocks[rectangle.block]? with
  | none => 0
  | some block =>
      let logSize := rectangle.logWidth + block.logCapacity
      cubeWeight (subPoint bitPoint logSize (logBits - logSize)) (rectangle.offset / 2 ^ logSize) *
        pointEq (subPoint recordPoint 0 block.logCapacity)
          (subPoint bitPoint rectangle.logWidth block.logCapacity) *
        ∑ column ∈ Finset.range (2 ^ rectangle.logWidth),
          cubeWeight (subPoint bitPoint 0 rectangle.logWidth) column *
            classBitWeight block.opcode claimWeight (rectangle.firstBit + column)

/-- **Rust's bit weight of the per-class layout** at the record point and the bit point: each
block's weight times the sum of its rectangles' weights.
`crates/binary-jolt-verifier/src/bitz/piop/weight/mod.rs::coefficient_at` -/
def perClassCoefficientAt (layout : MLayout) (rectangles : List Rectangle)
    (recordPoint : Fin layout.logSlots → R) (bitPoint : Fin layout.logBits → R)
    (claimWeight : ℕ → R) : R :=
  ((List.range layout.blocks.length).map fun index =>
    match layout.blocks[index]? with
    | none => 0
    | some block =>
        blockWeight recordPoint block *
          ((rectangles.filter fun r => decide (r.block = index)).map
            (rectangleWeight layout.blocks recordPoint bitPoint claimWeight)).sum).sum

/-- The weight of a tile of $2^h$ live slots at the record point $\rho$. The high coordinates
select the tile. For the bit query the row point selects the same tile, and summing the two
equality factors over the free low coordinates gives $\mathrm{eq}(\rho_{<h}, r_{<h})$.
`crates/binary-jolt-verifier/src/bitz/piop/query.rs::shared_masses` -/
def sharedTileMass {logSlots : ℕ} (recordPoint : Fin logSlots → R)
    (rowPoint : Option (Fin logSlots → R)) (tile : SharedTile) : R :=
  let highWeight := fun (point : Fin logSlots → R) =>
    cubeWeight (subPoint point tile.logSize (logSlots - tile.logSize))
      (tile.offset / 2 ^ tile.logSize)
  match rowPoint with
  | none => highWeight recordPoint
  | some rows =>
      highWeight recordPoint * highWeight rows *
        pointEq (subPoint recordPoint 0 tile.logSize) (subPoint rows 0 tile.logSize)

/-- The live mass of one opcode. The constant subtraction uses only the record point.
The bit query also supplies the row coordinates of the bit point.
`crates/binary-jolt-verifier/src/bitz/piop/query.rs::shared_masses` -/
def sharedMass {logSlots : ℕ} (tiles : List SharedTile) (recordPoint : Fin logSlots → R)
    (rowPoint : Option (Fin logSlots → R)) (opcode : MOpcode) : R :=
  ((tiles.filter fun tile => decide (tile.opcode = opcode)).map
    (sharedTileMass recordPoint rowPoint)).sum

/-- **Rust's bit weight on shared rows.** Each class contributes its live mass times its
column polynomial. For a class narrower than the common stride, the high column coordinates
select zero because the extra columns have zero coefficients.
`crates/binary-jolt-verifier/src/bitz/piop/weight/mod.rs::shared_coefficient` -/
def sharedCoefficientAt (layout : MLayout) (logWidth : ℕ) (tiles : List SharedTile)
    (recordPoint : Fin layout.logSlots → R) (bitPoint : Fin layout.logBits → R)
    (claimWeight : ℕ → R) : R :=
  let rows := subPoint bitPoint logWidth layout.logSlots
  (layout.blocks.map fun block =>
    let classWidth := Nat.clog 2 block.opcode.integerClass.logicalBits
    let columns := subPoint bitPoint 0 classWidth
    let padding := subPoint bitPoint classWidth (logWidth - classWidth)
    sharedMass tiles recordPoint (some rows) block.opcode * cubeWeight padding 0 *
      ∑ column ∈ Finset.range (2 ^ classWidth),
        cubeWeight columns column * classBitWeight block.opcode claimWeight column).sum

end Weights

end BinaryJoltQed.Piop.Integer.Records
