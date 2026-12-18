import BinaryJoltQed.Piop.Integer.Defs.Configured
import BinaryJoltQed.Piop.Integer.Defs.Logical

/-!
# Binding logical leaves to the committed record sources

A complemented advice bit reads the advice and the dividend sign. The two weights
belong to different claims. A tagged bit can read two bits of the same source.
Padding contributes a public constant and has no pending opening.

## Main definitions

* `RecordSource.viewReads` lists the primitive reads of a logical bit.
* `sourceOrder` and `SourceCatalogue` fix the order and kinds of the split claims.
* `sourceWeight` expresses a primitive claim in the logical coordinates of the front.
* `LeafBinding.claims` separates the decoder from the native, advice and auxiliary claims.

## Main results

The weight and padding identities are in `Piop/Integer/StageStatements.lean`.
-/

namespace BinaryJoltQed.Piop.Integer

open Records Verifier.Transcript

/-- The separately opened sources of one M class.
`crates/binary-jolt-verifier/src/bitz/leaves/source.rs::LeafSource` -/
inductive RecordSource
  | word (word : RecordWord)
  | flag (flag : RecordFlag)
  | quotient
  | gap
  deriving DecidableEq

/-- The advice word has its own commitment. The decoder closes the quotient and gap. -/
def RecordSource.kind : RecordSource → PieceKind
  | .word .advice => .advice
  | .word _ | .flag _ => .native
  | .quotient => .quotient
  | .gap => .gap

/-- Read one primitive bit before complementing or tagging the word.
`crates/binary-jolt-arith/src/integer/view.rs::split_packed` -/
def RecordSource.read (record : MRecord) (width bit : ℕ) : RecordSource → Bool
  | .word field => (record.word field).testBit bit
  | .flag field => record.flag field
  | .quotient => (splitPacked width record.advice.toNat record.position).1.testBit bit
  | .gap => (splitPacked width record.advice.toNat record.position).2.testBit bit

/-- The Boolean sum of these reads gives the indicated bit of the view. The top
bit of the gap is the zero-divisor flag, so the decoder never opens it.
`crates/binary-jolt-arith/src/integer/view.rs::ViewKind::read` -/
def RecordSource.viewReads (width bit : ℕ) : ViewKind → List (RecordSource × ℕ)
  | .word field => [(.word field, bit)]
  | .flag field => [(.flag field, 0)]
  | .complement field sign => [(.word field, bit), (.word sign, width - 1)]
  | .tagged field => [(.word field, bit)] ++
      (if bit = width - 1 then [] else [(.word field, width - 1)])
  | .quotient => [(.quotient, bit)]
  | .gapWithZero => if bit = width - 1 then [(.flag .zeroDivisor, 0)] else [(.gap, bit)]

/-- All logical columns of an opcode in order, paired with their primitive reads. -/
def columnReads (opcode : MOpcode) : List (List (RecordSource × ℕ)) :=
  opcode.integerClass.views.flatMap fun view =>
    (List.range (view.bitWidth opcode.width)).map fun bit => RecordSource.viewReads opcode.width bit view

/-- The split message lists each source once, at its first occurrence in rectangle
order or, for a shared layout, in block order.
`crates/binary-jolt-verifier/src/bitz/leaves/compile/sizes.rs::original_sizes` -/
def sourceOrder (layout : MLayout) : List (MOpcode × RecordSource) :=
  let reads := fun (opcode : MOpcode) (start count : ℕ) =>
    (((columnReads opcode).drop start).take count).flatten.map fun read => (opcode, read.1)
  let entries : List (MOpcode × RecordSource) := match layout.placement with
    | .shared .. => layout.blocks.flatMap fun (block : Block) =>
        reads block.opcode 0 block.opcode.integerClass.logicalBits
    | .perClass rectangles => (rectangles.filter fun r => layout.rankStarts.getD r.block 0 == 0).flatMap fun (rectangle : Rectangle) =>
        match layout.blocks[rectangle.block]? with
        | none => []
        | some block => reads block.opcode rectangle.firstBit (2 ^ rectangle.logWidth)
  entries.reverse.dedup.reverse

/-- **The split indices of the configured front.** Only the count and kinds of
`LogicalSources` enter the message type and binding. A partition by `pieceOf` would
miss the second read of a complemented bit. -/
structure SourceCatalogue (plan : ConfiguredLayout) (sources : LogicalSources plan.system.logBits) where
  /-- The opcode and source at each split index. -/
  entry : Fin sources.pieceCount → MOpcode × RecordSource
  /-- The order is public and complete. -/
  order : List.ofFn entry = sourceOrder plan.layout
  /-- The source determines which phase closes its claim. -/
  kind : ∀ index, sources.kind index = (entry index).2.kind

/-- Express a primitive read in logical columns. Complement and tag are involutions
because the sign is unchanged. In DIV the sign comes from the first operand. -/
def logicalColumns (opcode : MOpcode) (bit : ℕ) : RecordSource → List ℕ
  | .word word =>
    let offset := match word with
      | .rs1 => 0
      | .rs2 => opcode.width
      | .rd => 2 * opcode.width
      | .advice => 3 * opcode.width
    let own := offset + bit
    match opcode.shape with
    | .div => if word = .advice then [own, opcode.width - 1] else [own]
    | .rem => if bit = opcode.width - 1 then [own] else [own, offset + opcode.width - 1]
    | _ => [own]
  | .flag .zeroDivisor =>
    [if opcode.shape = .rem then 5 * opcode.width - 1 else 4 * opcode.width]
  | .flag .overflow => [4 * opcode.width + 1]
  | .flag .keysDiffer => []
  | .quotient => [3 * opcode.width + bit]
  | .gap => [4 * opcode.width + bit]

variable (plan : ConfiguredLayout)

/-- The weight of a logical column, zero outside the bit vector. -/
def columnWeight (weight : Fin (2 ^ plan.system.logBits) → F128) (slot column : ℕ) : F128 :=
  match plan.layout.bitPosition slot column with
  | none => 0
  | some position => if h : position < 2 ^ plan.system.logBits then weight ⟨position, h⟩ else 0

/-- Sum the contributions of each live read of the given source. A shared tile uses
its local rank. Padded records are accounted for separately.
`crates/binary-jolt-verifier/src/bitz/leaves/compile.rs::original` -/
def sourceSum (weight : Fin (2 ^ plan.system.logBits) → F128) (entry : MOpcode × RecordSource)
    (read : ℕ → ℕ → ℕ → F128) : F128 :=
  ∑ slot : Fin (2 ^ plan.layout.logSlots),
    match plan.layout.slotRecord slot with
    | none => 0
    | some (opcode, index) =>
      if opcode = entry.1 ∧ index < plan.layout.counts opcode then
        (((columnReads opcode).zipIdx).map fun column =>
          columnWeight plan weight slot column.2 *
            (column.1.map fun term =>
              if term.1 = entry.2 then read slot index term.2 else 0).sum).sum
      else 0

/-- The coefficient of each logical bit in one primitive claim. This representation
lets the exponent argument return the same type of pending claim for both layouts. -/
def sourceWeight (weight : Fin (2 ^ plan.system.logBits) → F128) (entry : MOpcode × RecordSource)
    (position : Fin (2 ^ plan.system.logBits)) : F128 :=
  sourceSum plan weight entry fun slot _ bit =>
    ((logicalColumns entry.1 bit entry.2).map fun column =>
      if plan.layout.bitPosition slot column = some position.val then (1 : F128) else 0).sum

/-- The public contribution of all padding slots. The shared layout has none.
`crates/binary-jolt-verifier/src/bitz/leaves/compile.rs::original` -/
def paddingValue (weight : Fin (2 ^ plan.system.logBits) → F128) : F128 :=
  ∑ slot : Fin (2 ^ plan.layout.logSlots),
    match plan.layout.slotRecord slot with
    | none => 0
    | some (opcode, index) =>
      if index < plan.layout.counts opcode then 0 else
        ∑ column ∈ Finset.range opcode.integerClass.logicalBits,
          columnWeight plan weight slot column * bitValue ((dummyRecord opcode).logicalBit opcode column)

/-- The public constant and the claim weights compiled from a combined leaf weight.
`crates/binary-jolt-verifier/src/bitz/leaves.rs::CompiledLeaves::bind` -/
structure LeafBinding {logBits : ℕ} (sources : LogicalSources logBits) where
  /-- The known contribution to remove from the combined value. -/
  constant : (Fin (2 ^ logBits) → F128) → F128
  /-- The linear functional of each piece on the logical bits. -/
  weight : (Fin (2 ^ logBits) → F128) → Fin sources.pieceCount → Fin (2 ^ logBits) → F128

/-- Binding on the configured placement, including dummy subtraction. -/
def SourceCatalogue.binding {plan : ConfiguredLayout} {sources : LogicalSources plan.system.logBits}
    (catalogue : SourceCatalogue plan sources) : LeafBinding sources :=
  ⟨paddingValue plan, fun weight piece => sourceWeight plan weight (catalogue.entry piece)⟩

/-- The special case used by the standalone exponent protocol, where the logical
bits are already partitioned and there are no public constants. -/
def logicalBinding {logBits : ℕ} (sources : LogicalSources logBits) : LeafBinding sources :=
  ⟨fun _ => 0, fun weight piece index => if sources.pieceOf index = piece then weight index else 0⟩

variable {logBits : ℕ} {sources : LogicalSources logBits} (binding : LeafBinding sources)
  (levels : ExponentSchedule logBits) {prime : ℕ} (point : Fin logBits → ZMod prime)
  (leaf : Fin (levels.parentVars levels.layerCount) → F128)
  (coefficients : Fin levels.equationCount → F128)

/-- The value left for the live sources and the auxiliary tables after padding.
In characteristic two, adding the constant removes it. -/
def LeafBinding.target (value : F128) : F128 :=
  value + binding.constant (fun index => levels.tableWeight point leaf coefficients 0 index)

/-- Split the live original weight and carry every auxiliary weight to its table.
`crates/binary-jolt-verifier/src/bitz/leaves.rs::BoundLeaves::normalize_endpoints` -/
def LeafBinding.claims (splits : SplitValues levels sources) : LogicalClaims levels :=
  let weight := fun index : Fin (2 ^ logBits) => levels.tableWeight point leaf coefficients 0 index
  let pieces := splitDecoder (List.ofFn fun piece : Fin sources.pieceCount =>
    (⟨piece.val, sources.kind piece, binding.weight weight piece, splits.1 piece⟩ : LogicalClaim logBits))
  ⟨pieces.2, normalizeEndpoints pieces.1 fun level =>
    ⟨fun index => levels.tableWeight point leaf coefficients (level + 1) index, splits.2 level⟩⟩

/-- The honest values of the primitive sources and the partial tables. -/
def LeafBinding.splits (bits : Fin (2 ^ logBits) → Bool) (tables : levels.AuxiliaryTables) :
    SplitValues levels sources :=
  let weight := fun index : Fin (2 ^ logBits) => levels.tableWeight point leaf coefficients 0 index
  (fun piece => ∑ index, binding.weight weight piece index * bitValue (bits index),
    fun level => ∑ index : Fin (2 ^ levels.logBits (level.val + 1)),
      levels.tableWeight point leaf coefficients (level + 1) index * bitValue (tables level index))

end BinaryJoltQed.Piop.Integer
