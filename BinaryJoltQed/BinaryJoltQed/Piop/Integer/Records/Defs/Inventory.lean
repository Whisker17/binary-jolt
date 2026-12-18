import BinaryJoltQed.Piop.Integer.Records.Defs.Sparse

/-!
# Source classes of the integer leaves

The verifier splits the combined exponent claim into one claim per distinct source.
It numbers the sources in order of first use, before it evaluates any weights. In
particular, a zero coefficient cannot remove a quotient or gap from the sparse prologue.

## Main definitions

* `MOpcode.sourceReads` gives the source bits whose sum is one logical bit.
* `MLayout.plannedClasses` lists the original sources followed by the auxiliary tables.
* `MLayout.decoderInventory` retains the indices of the quotient and gap claims in that list.

## Main results

The decoder count and order are stated in `Records/Statements.lean`.
-/

namespace BinaryJoltQed.Piop.Integer.Records

/-- A source of a logical bit. Each opcode has its own copy of each source.
`crates/binary-jolt-verifier/src/bitz/leaves/source.rs::LeafSource` -/
inductive LeafSource
  /-- A record word or flag, including the committed advice word. -/
  | column (source : SparseColumn)
  /-- The quotient or gap decoded from the advice word. -/
  | decoder (part : DecoderPart)
  deriving DecidableEq

/-- The source bits whose sum in the binary field gives bit `bit` of a view.
A complemented bit reads the word first and the sign second. The top bit of the gap
view reads the zero-divisor flag alone. Bits outside the view read nothing.
`crates/binary-jolt-arith/src/integer/view.rs::ViewKind::read`,
`crates/binary-jolt-verifier/src/bitz/leaves/source.rs::LeafSource::reads` -/
def ViewKind.sourceReads (view : ViewKind) (width bit : ℕ) : List (LeafSource × ℕ) :=
  if bit < ViewKind.bitWidth width view then
    let top := width - 1
    match view with
    | .word operand => [(.column (.word operand), bit)]
    | .complement operand sign => [(.column (.word operand), bit), (.column (.word sign), top)]
    | .tagged operand =>
        if bit = top then [(.column (.word operand), top)]
        else [(.column (.word operand), bit), (.column (.word operand), top)]
    | .flag sourceFlag => [(.column (.flag sourceFlag), 0)]
    | .quotient => [(.decoder .quotient, bit)]
    | .gapWithZero =>
        if bit = top then [(.column (.flag .zeroDivisor), 0)]
        else [(.decoder .gap, bit)]
  else []

/-- The reads of one logical column of the opcode. The views occupy consecutive columns.
Columns past the last view are padding and read no sources.
`crates/binary-jolt-verifier/src/bitz/leaves/compile/shared.rs::read_plan` -/
def MOpcode.sourceReads (opcode : MOpcode) (logicalBit : ℕ) : List (LeafSource × ℕ) :=
  let cls := opcode.integerClass
  cls.views.zipIdx.flatMap fun (view, index) =>
    let start := cls.viewOffset index
    if start ≤ logicalBit then view.sourceReads cls.width (logicalBit - start) else []

/-- The classes read by a range of columns, with repetitions, in view and bit order.
`crates/binary-jolt-verifier/src/bitz/leaves/compile.rs::rectangle_bits` -/
def MOpcode.columnClasses (opcode : MOpcode) (firstBit width : ℕ) : List (MOpcode × LeafSource) :=
  (List.range width).flatMap fun offset =>
    (opcode.sourceReads (firstBit + offset)).map fun read => (opcode, read.1)

/-- The distinct sources of the original table in order of first use. Per-class layouts
visit rank-zero rectangles in placement order, so two pieces of the same block can be separated
by other blocks. Shared layouts visit each block once, independently of tile order.
`crates/binary-jolt-verifier/src/bitz/leaves/compile/sizes.rs::original_sizes`,
`crates/binary-jolt-verifier/src/bitz/leaves/compile/shared.rs::sizes` -/
def MLayout.originalClasses (layout : MLayout) : List (MOpcode × LeafSource) :=
  let reads : List (MOpcode × LeafSource) := match layout.placement with
    | .perClass rectangles => (rectangles.filter fun r => layout.rankStarts.getD r.block 0 == 0).flatMap fun rectangle =>
        match layout.blocks[rectangle.block]? with
        | none => []
        | some block => block.opcode.columnClasses rectangle.firstBit (2 ^ rectangle.logWidth)
    | .shared _ _ => layout.blocks.flatMap fun block =>
        block.opcode.columnClasses 0 block.opcode.integerClass.logicalBits
  reads.foldl (fun classes source =>
    if source ∈ classes then classes else classes ++ [source]) []

/-- The source classes of the combined exponent claim. The first left leaf reads table zero.
Each nonterminal level first introduces its auxiliary table in its right leaf, so the
auxiliary tables follow the original sources in increasing order starting at one.
`crates/binary-jolt-verifier/src/bitz/exponent/claims.rs::planned_claim_tables`,
`crates/binary-jolt-verifier/src/bitz/leaves.rs::planned_classes` -/
def MLayout.plannedClasses (layout : MLayout) (nonterminalCount : ℕ) :
    List (Sum (MOpcode × LeafSource) ℕ) :=
  layout.originalClasses.map Sum.inl ++
    (List.range nonterminalCount).map fun level => Sum.inr (level + 1)

/-- The decoder inputs in split order. Numbering precedes filtering, and auxiliary tables
come last, so the indices are independent of the number of exponent levels.
`crates/binary-jolt-verifier/src/bitz/leaves.rs::BoundLeaves::split_decoder` -/
def MLayout.decoderInventory (layout : MLayout) : List DecoderSource :=
  layout.originalClasses.zipIdx.filterMap fun ((opcode, source), piece) =>
    match source with
    | .column _ => none
    | .decoder part => some ⟨piece, opcode, part⟩

end BinaryJoltQed.Piop.Integer.Records
