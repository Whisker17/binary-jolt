import BinaryJoltQed.Piop.Integer.Bridge.Defs.Tables
import BinaryJoltQed.Piop.Integer.Exponent.Defs.Schedule
import BinaryJoltQed.Piop.Integer.Records.Defs.Sparse

/-!
# Compiling the logical bits of the M records

Both Sum-checks modulo the prime read the logical vector of an M layout. The exponent argument
turns a linear claim on that vector into one claim per opcode and primitive source. In the binary
field a complement adds the sign bit. The verifier can evaluate the public padding records itself.

## Main definitions

* `ConfiguredBits`, `LeafSources`, `LeafSources.bitsOf`: the configured table and its logical bits.
* `LeafSource`, `PieceClass`, `viewReads`, `LeafSources.classes`: the sources in split order.
* `LeafSources.sourceWeight`, `LeafSources.constant`: the linear and constant parts of the claim.
* `OriginalClaim`, `OriginalClaim.onTiles`: the pending claims in local and global record order.

## Main results

`CompiledSourceSumEq` in `Statements.lean` relates the compiled sum to the logical vector.
-/

namespace BinaryJoltQed.Piop.Integer

open BF128Ghash Records Interactive OracleComp

/-- The configured witness has 256 columns. Its row coordinates consist of the cycle
coordinates followed by the sheet coordinates.
`crates/binary-jolt-verifier/src/verifier/commitments.rs::commitment_geometry` -/
abbrev ConfiguredBits (logRows : ℕ) := Fin (2 ^ logRows) → Fin 256 → Bool

/-- Oracle access to the configured table at a column point and a row point. All committed
sheets participate, including those beyond the trace sheets. -/
@[reducible]
def configuredBitsInterface (logRows : ℕ) : OracleInterface (ConfiguredBits logRows) where
  Query := (Fin 8 → ConcreteBF128Ghash) × (Fin logRows → ConcreteBF128Ghash)
  spec := ((Fin 8 → ConcreteBF128Ghash) × (Fin logRows → ConcreteBF128Ghash)) →ₒ ConcreteBF128Ghash
  answer bits point := multilinearAt point.2 fun row =>
    multilinearAt point.1 fun column => bitValue (bits row column)

/-- The layout and its record projection from the configured oracle data. The projection fixes
the native words, flags, position and advice of each live record before the prime draw. The
layout checks justify the placement of logical bits and the bound supplies the integer system.
`crates/binary-jolt-verifier/src/bitz/piop/layout.rs::IntegerLayout` -/
structure LeafSources where
  /-- The public placement of the M records. -/
  layout : MLayout
  /-- The rectangles or shared tiles cover the records without overlap. -/
  admitted : layout.Admitted
  /-- Every residual fits the advertised integer bound. -/
  bounded : layout.ResidualBounded
  /-- The sum of the cycle and committed sheet logarithms. -/
  logRows : ℕ
  /-- The configured record projection by opcode and local index. The caller supplies the
  placement and pointer interpretation through this map. -/
  records : ConfiguredBits logRows → MOpcode → ℕ → MRecord

/-- The original oracle contains the configured Boolean table alone. -/
@[reducible]
def LeafSources.bundle (sources : LeafSources) : OracleBundle :=
  OracleBundle.of (ConfiguredBits sources.logRows) (configuredBitsInterface sources.logRows)

/-- The equations of the same layout that the leaf compiler reads. -/
abbrev LeafSources.system (sources : LeafSources) : IntegerSystem :=
  sources.layout.toIntegerSystem sources.bounded

/-- The logical bits read by the prover, with the layout's public padding. -/
noncomputable def LeafSources.bitsOf (sources : LeafSources) (data : sources.bundle.Data) :
    sources.system.Bits :=
  sources.layout.logicalVector (sources.records data)

/-- A word, scalar flag or decoded part of a packed advice word. The native words are the
two operands and the written destination. The flags select the branch, low-bit and keys-differ
columns respectively.
`crates/binary-jolt-verifier/src/bitz/leaves/source.rs::LeafSource` -/
inductive LeafSource
  /-- A record word, including the advice word. -/
  | word (source : RecordWord)
  /-- A one-bit native flag. -/
  | flag (source : RecordFlag)
  /-- The quotient or gap computed from advice and position. -/
  | decoded (part : DecoderPart)
  deriving DecidableEq

/-- The bridge groups endpoints in order of these native source codes. The advice word
and the two decoder pieces close separately.
`crates/binary-jolt-verifier/src/bitz/leaves/source.rs::source_correspondence`,
`crates/binary-jolt-verifier/src/bitz/bridge/claims.rs::SourceId::code` -/
def LeafSource.nativeCode : LeafSource → Option ℕ
  | .word .rs1 => some 0
  | .word .rs2 => some 1
  | .word .rd => some 4
  | .flag .zeroDivisor => some 5
  | .flag .overflow => some 6
  | .flag .keysDiffer => some 7
  | .word .advice | .decoded _ => none

/-- An independently closed claim. Different opcodes have different record windows even
when they read the same word.
`crates/binary-jolt-verifier/src/bitz/leaves.rs::PieceClass` -/
structure PieceClass where
  /-- The opcode of the records. -/
  opcode : MOpcode
  /-- The source within each record. -/
  source : LeafSource
  deriving DecidableEq

/-- The source bit at a local record, with scalar flags in column zero.
`crates/binary-jolt-verifier/src/bitz/leaves/source.rs::LeafSource::of_class` -/
def PieceClass.read (piece : PieceClass) (record : MRecord) (bit : ℕ) : Bool :=
  match piece.source with
  | .word word => (record.word word).testBit bit
  | .flag flag => decide (bit = 0) && record.flag flag
  | .decoded part =>
    let halves := splitPacked piece.opcode.width record.advice.toNat record.position
    (match part with | .quotient => halves.1 | .gap => halves.2).testBit bit

/-- Every primitive coordinate contributing to one bit of a view. A complemented bit uses
both coordinates even when they name the same source. The top bit of a tagged gap is the
zero-divisor flag.
`crates/binary-jolt-arith/src/integer/view.rs::ViewKind::read` -/
def viewReads (width bit : ℕ) : ViewKind → List (LeafSource × ℕ)
  | .word word => [(.word word, bit)]
  | .complement word sign => [(.word word, bit), (.word sign, width - 1)]
  | .tagged word =>
    if bit = width - 1 then [(.word word, bit)]
    else [(.word word, bit), (.word word, width - 1)]
  | .flag flag => [(.flag flag, 0)]
  | .quotient => [(.decoded .quotient, bit)]
  | .gapWithZero =>
    if bit = width - 1 then [(.flag .zeroDivisor, 0)] else [(.decoded .gap, bit)]

/-- The reads of each logical bit, in view order, before placement in the bit vector. -/
def recordReads (opcode : MOpcode) : List (List (LeafSource × ℕ)) :=
  opcode.integerClass.views.flatMap fun view =>
    (List.range (view.bitWidth opcode.width)).map fun bit => viewReads opcode.width bit view

namespace LeafSources

variable (sources : LeafSources)

/-- The verifier assigns classes in order of first use. In P1 it visits the rectangles
of each opcode's first span. Shared layouts visit each block's views in order.
`crates/binary-jolt-verifier/src/bitz/leaves/compile/sizes.rs::original_sizes`,
`crates/binary-jolt-verifier/src/bitz/leaves/compile/shared.rs::sources` -/
def classes : List PieceClass :=
  let pieces := fun (opcode : MOpcode) (reads : List (List (LeafSource × ℕ))) =>
    reads.flatten.map fun coordinate => PieceClass.mk opcode coordinate.1
  let all : List PieceClass := match sources.layout.placement with
    | .perClass rectangles =>
      (rectangles.filter fun (r : Rectangle) => sources.layout.rankStarts.getD r.block 0 == 0).flatMap
        fun (rectangle : Rectangle) =>
          match sources.layout.blocks[rectangle.block]? with
          | none => []
          | some block => pieces block.opcode
              (((recordReads block.opcode).drop rectangle.firstBit).take (2 ^ rectangle.logWidth))
    | .shared .. => sources.layout.blocks.flatMap fun (block : Block) =>
        pieces block.opcode (recordReads block.opcode)
  all.eraseDups

/-- The weight of a logical bit in a slot. Unplaced bits contribute zero. -/
def slotWeight (weight : Fin (2 ^ sources.layout.logBits) → ConcreteBF128Ghash)
    (slot bit : ℕ) : ConcreteBF128Ghash :=
  match sources.layout.bitPosition slot bit with
  | none => 0
  | some position => pointAt weight position

/-- The coefficient of a source bit in a live record. Sum over all occurrences, including
sign bits used by several views. Inactive records contribute through `constant` alone.
`crates/binary-jolt-verifier/src/bitz/leaves/compile.rs::original` -/
def sourceWeight (weight : Fin (2 ^ sources.layout.logBits) → ConcreteBF128Ghash)
    (piece : PieceClass) (record bit : ℕ) : ConcreteBF128Ghash :=
  if record < sources.layout.counts piece.opcode then
    ∑ slot ∈ Finset.range (2 ^ sources.layout.logSlots),
      if sources.layout.slotRecord slot = some (piece.opcode, record) then
        ((recordReads piece.opcode).zipIdx.map fun entry =>
          (entry.1.map fun coordinate =>
            if coordinate = (piece.source, bit) then sources.slotWeight weight slot entry.2
            else 0).sum).sum
      else 0
  else 0

/-- The known contribution of the dummy suffixes. In a shared layout every occupied slot
is live and the remaining slots are zero.
`crates/binary-jolt-verifier/src/bitz/leaves/compile.rs::original` -/
def constant (weight : Fin (2 ^ sources.layout.logBits) → ConcreteBF128Ghash) :
    ConcreteBF128Ghash :=
  ∑ slot ∈ Finset.range (2 ^ sources.layout.logSlots),
    match sources.layout.slotRecord slot with
    | none => 0
    | some (opcode, record) =>
      if record < sources.layout.counts opcode then 0
      else ∑ bit ∈ Finset.range opcode.integerClass.logicalBits,
        sources.slotWeight weight slot bit * bitValue ((dummyRecord opcode).logicalBit opcode bit)

/-- The source's weighted sum over live records. Scalar flags use only bit zero. -/
def sourceSum (data : sources.bundle.Data) (piece : PieceClass)
    (weight : ℕ → ℕ → ConcreteBF128Ghash) : ConcreteBF128Ghash :=
  ∑ record ∈ Finset.range (sources.layout.counts piece.opcode),
    ∑ bit ∈ Finset.range 64, weight record bit *
      bitValue (piece.read (sources.records data piece.opcode record) bit)

/-- The honest split for one class evaluates its compiled weight on the configured data. -/
def honestSplit (data : sources.bundle.Data)
    (weight : Fin (2 ^ sources.layout.logBits) → ConcreteBF128Ghash)
    (index : Fin sources.classes.length) : ConcreteBF128Ghash :=
  let piece := sources.classes.get index
  sources.sourceSum data piece (sources.sourceWeight weight piece)

end LeafSources

/-- A claim on one source in local record coordinates. The layout fixes its opcode and
source by the index in split order.
`crates/binary-jolt-verifier/src/bitz/leaves.rs::BoundPiece` -/
structure OriginalClaim (sources : LeafSources) where
  /-- The position in the canonical list of classes. -/
  index : Fin sources.classes.length
  /-- The public weight on local record and bit coordinates. -/
  weight : ℕ → ℕ → ConcreteBF128Ghash
  /-- The value bound to the source. -/
  value : ConcreteBF128Ghash

namespace OriginalClaim

variable {sources : LeafSources} (claim : OriginalClaim sources)

/-- The opcode and source that determine which record bits the claim reads. -/
def piece : PieceClass := sources.classes.get claim.index

/-- Truth of the claim on the configured witness. -/
def Holds (data : sources.bundle.Data) : Prop :=
  claim.value = sources.sourceSum data claim.piece claim.weight

/-- The functional in global record order. Coverage uses the native source identity to
group these weights. For advice, the tiles place the live prefix in its committed rectangle.
`crates/binary-jolt-verifier/src/bitz/bridge/weights.rs::Omega::on_tiles` -/
def onTiles (tiles : List SharedTile) (globalRecord bit : ℕ) : ConcreteBF128Ghash :=
  (tiles.map fun tile =>
    if tile.opcode = claim.piece.opcode ∧ tile.offset ≤ globalRecord ∧
        globalRecord < tile.offset + 2 ^ tile.logSize then
      claim.weight (tile.localStart + (globalRecord - tile.offset)) bit
    else 0).sum

/-- The weight on the global record table used by coverage and the advice functionals.
The caller supplies the record placement, which may differ from the logical bit layout.
`crates/binary-jolt-verifier/src/bitz/bridge/coverage.rs::RegisteredCoverage::register`,
`crates/binary-jolt-verifier/src/bitz/front.rs::advice_claims` -/
def endpointWeight (logRecords : ℕ) (tiles : List SharedTile) :
    Fin (2 ^ logRecords) → Fin (2 ^ Bridge.wordBits) → ConcreteBF128Ghash :=
  fun record bit => claim.onTiles tiles record bit

/-- The global table reads the Boolean source on each live tile of this opcode. Coverage
uses this for native words and flags. An in-range narrow interleaved advice read is the
Boolean value of its even cell, and the unused odd cells contribute zero. The physical
advice functional is defined in `Advice.lean`.
`crates/binary-jolt-verifier/src/bitz/front.rs::advice_claims` -/
def ReadsSource {logRecords : ℕ} (tiles : List SharedTile) (data : sources.bundle.Data)
    (table : Fin (2 ^ logRecords) → Fin (2 ^ Bridge.wordBits) → ConcreteBF128Ghash) : Prop :=
  ∀ tile ∈ tiles, tile.opcode = claim.piece.opcode →
    ∀ (row : Fin (2 ^ logRecords)) (bit : Fin (2 ^ Bridge.wordBits)),
      tile.offset ≤ row.val → row.val < tile.offset + 2 ^ tile.logSize →
        table row bit = bitValue (claim.piece.read
          (sources.records data tile.opcode (tile.localStart + (row.val - tile.offset))) bit)

end OriginalClaim

end BinaryJoltQed.Piop.Integer
