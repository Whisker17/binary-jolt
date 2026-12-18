import BinaryJoltQed.Piop.Integer.Defs.Logical
import BinaryJoltQed.Piop.Integer.Records.Defs.Inventory

/-!
# The bound leaves of the sparse prologue

The exponent argument leaves one weight and one claimed value per source. For the decoder
the weight is a sum of tensors on aligned windows of records. Each auxiliary weight reads
one table of the committed payload. The exponent transcript fixes both kinds of weights
before the sparse draws.

## Main definitions

* `DecoderTensor`, `BoundDecoder`, `AuxiliaryTensor` describe the two kinds of weights.
* `SparsePlan.Admitted` checks the layout and auxiliary capacity.
* `LeafTranscript.claims` is the output of the exponent argument on the planned source classes.
* `SparsePlan.earlier` gives the normalized native and advice claims.
* `SparsePlan.shape` and `SparsePlan.projectInput` give the members their weights and values.

## Main results

The statements about admission and the two languages are in `Records/Statements.lean`.
-/

namespace BinaryJoltQed.Piop.Integer.Records

/-- One term of a decoder weight. The low record coordinates select a row of a small
public table. The remaining coordinates of the window carry an equality weight.
`crates/binary-jolt-verifier/src/bitz/bridge/weights.rs::OmegaTensor` -/
structure DecoderTensor where
  /-- The first record of the window. -/
  start : ℕ
  /-- The number of low record coordinates. -/
  lowLog : ℕ
  /-- The number of record coordinates above the low ones inside this window. -/
  highLog : ℕ
  /-- The equality point on those high coordinates. -/
  point : Fin highLog → SparseField
  /-- A scalar row selects bit zero. A word row gives all 64 bit weights. -/
  scalar : Bool
  /-- The public table in row order, bits first. -/
  table : List SparseField
  /-- The factor multiplying this term. -/
  coefficient : SparseField

/-- The number of bit weights per row.
`crates/binary-jolt-verifier/src/bitz/bridge/weights.rs::TableBits::width` -/
def DecoderTensor.width (term : DecoderTensor) : ℕ := if term.scalar then 1 else 64

/-- The table fits the implementation's 4096 entries and its aligned window lies inside
the block. A restriction to a tile uses just the selected rows of the original table.
`crates/binary-jolt-verifier/src/bitz/bridge/weights.rs::OmegaTensor::fits` -/
def DecoderTensor.Fits (term : DecoderTensor) (logCapacity : ℕ) : Prop :=
  let size := 2 ^ (term.lowLog + term.highLog)
  term.table.length = term.width * 2 ^ term.lowLog ∧ term.table.length ≤ 2 ^ 12 ∧
    term.start % size = 0 ∧ term.start + size ≤ 2 ^ logCapacity

/-- The weight on one Boolean record and bit, zero outside the window or the row.
`crates/binary-jolt-verifier/src/bitz/bridge/weights.rs::OmegaTensor` -/
def DecoderTensor.weight (term : DecoderTensor) (record bit : ℕ) : SparseField :=
  let index := record - term.start
  if term.start ≤ record ∧ index < 2 ^ (term.lowLog + term.highLog) ∧ bit < term.width then
    term.coefficient * term.table[bit + term.width * (index % 2 ^ term.lowLog)]?.getD 0 *
      cubeWeight term.point (index / 2 ^ term.lowLog)
  else 0

/-- The public part of a bound decoder input. Only quotient and gap pieces with an original
weight (a sum of window tensors) can be represented here.
`crates/binary-jolt-verifier/src/bitz/sparse.rs::SparsePrologue::draw` -/
structure BoundDecoder where
  /-- The source class index of the exponent claim. -/
  piece : ℕ
  /-- The opcode that owns the packed word. -/
  opcode : MOpcode
  /-- Which part of the word the claim reads. -/
  part : DecoderPart
  /-- The terms of the original weight. -/
  terms : List DecoderTensor

/-- The decoder reads the sum of the terms before applying its fresh coefficient.
`crates/binary-jolt-verifier/src/bitz/bridge/weights.rs::Omega` -/
def BoundDecoder.toPiece (bound : BoundDecoder) : DecoderPiece where
  opcode := bound.opcode
  part := bound.part
  weight record bit := (bound.terms.map fun term => term.weight record bit).sum

/-- A term of the weight on one auxiliary table. The row count is a power of two
by construction. The table index comes from the normalized claim that contains it.
`crates/binary-jolt-verifier/src/bitz/exponent/claims.rs::TensorTerm` -/
structure AuxiliaryTensor where
  /-- The number of low coordinates selecting a row. -/
  rowLog : ℕ
  /-- The row factors in Boolean order. -/
  rows : Fin (2 ^ rowLog) → SparseField
  /-- The number of coordinates selecting a column. -/
  columnLog : ℕ
  /-- The column equality point. -/
  columns : Fin columnLog → SparseField

/-- The tensor's coefficient at a Boolean index relative to the start of its table.
`crates/binary-jolt-verifier/src/bitz/auxiliary/reduce.rs::term_weight` -/
def AuxiliaryTensor.weight (term : AuxiliaryTensor) (index : ℕ) : SparseField :=
  term.rows (Fin.ofNat (2 ^ term.rowLog) index) * cubeWeight term.columns (index / 2 ^ term.rowLog)

/-- The layout and schedule fixed before the exponent argument.
There is one auxiliary claim per nonterminal level, in level order.
`crates/binary-jolt-verifier/src/bitz/front.rs::IntegerFront` -/
structure SparsePlan where
  /-- The layout of the logical record bits. -/
  layout : MLayout
  /-- The levels of the exponent argument on those bits. -/
  schedule : ExponentSchedule layout.logBits
  /-- The capacity exponent of the committed auxiliary root, absent for a single level. -/
  rootCapacity : Option ℕ

namespace SparsePlan

variable (plan : SparsePlan)

/-- The bit offset of the partials of this level in the auxiliary payload.
`crates/binary-jolt-verifier/src/bitz/plan/geometry.rs::Levels::aux_layout` -/
def offset (level : Fin plan.schedule.nonterminalCount) : ℕ :=
  ∑ earlier ∈ Finset.range level.val, 2 ^ plan.schedule.logBits (earlier + 1)

/-- The partial tables decrease strictly in size, so a second table doubles the capacity.
`crates/binary-jolt-verifier/src/bitz/plan/geometry.rs::aux_log_capacity` -/
def capacity : Option ℕ :=
  if plan.schedule.nonterminalCount = 0 then none
  else some (plan.schedule.logBits 1 + if plan.schedule.nonterminalCount = 1 then 0 else 1)

/-- The payload has eight column coordinates and at least one row coordinate.
`crates/binary-jolt-verifier/src/bitz/auxiliary/mod.rs::AuxSource::new` -/
def variableCount : ℕ := 8 + max (plan.capacity.getD 0 - 8) 1

/-- Shared rows have at most 28 record coordinates and at most five low record bits
in the first weight table. Per-class rows need no additional bound here.
`crates/binary-jolt-verifier/src/bitz/plan/mod.rs::plan_shared` -/
def SharedRowsFit : Prop :=
  match plan.layout.placement with
  | .perClass _ => True
  | .shared logWidth _ =>
      plan.layout.logSlots ≤ 28 ∧ min 12 plan.layout.logBits - logWidth ≤ 5

/-- The planned levels fit the public tables. Each partial table starts at an aligned
offset and fits inside the committed payload. The transcript determines its coefficients.
`crates/binary-jolt-verifier/src/bitz/auxiliary/reduce.rs::term_table` -/
def Admitted : Prop :=
  plan.layout.Admitted ∧ plan.SharedRowsFit ∧ plan.layout.logBits ≤ 36 ∧
  plan.schedule.maxRowLog ≤ 12 ∧
  plan.rootCapacity = plan.capacity ∧ plan.variableCount ≤ 40 ∧
  ∀ level : Fin plan.schedule.nonterminalCount,
    let logBits := plan.schedule.logBits (level.val + 1)
    logBits ≤ plan.variableCount ∧ plan.offset level % 2 ^ logBits = 0 ∧
      plan.offset level + 2 ^ logBits ≤ 2 ^ plan.variableCount

/-- Each reserved opcode contributes one rounded record domain, even with no live records.
Each planned decoder source contributes a draw, including sources with zero weight.
`crates/binary-jolt-verifier/src/bitz/piop/layout.rs::IntegerLayout::m_blocks`,
`crates/binary-jolt-verifier/src/bitz/sparse.rs::SparseGeometry::new` -/
def shape : SparseShape where
  blocks := plan.layout.classBlocks
  decoderPieces := plan.layout.decoderInventory
  auxiliary := plan.capacity.map fun _ => ⟨plan.variableCount, plan.schedule.nonterminalCount⟩

/-- The auxiliary tables of the exponent argument, read back from the single committed payload.
`crates/binary-jolt-verifier/src/bitz/plan/geometry.rs::Levels::aux_layout` -/
def tables (payload : ℕ → Bool) : plan.schedule.AuxiliaryTables :=
  fun level index => payload (plan.offset level + index.val)

end SparsePlan

/-- The four kinds of original claims at the exponent boundary.
`crates/binary-jolt-verifier/src/bitz/leaves.rs::PieceClass` -/
def LeafSource.kind : LeafSource → PieceKind
  | .column (.word .advice) => .advice
  | .column _ => .native
  | .decoder .quotient => .quotient
  | .decoder .gap => .gap

/-- The first read of a logical bit determines its class in the exponent argument's
logical partition. Unused positions have value zero and go to the first native class. -/
def MLayout.primaryPiece (layout : MLayout) (position : Fin (2 ^ layout.logBits)) : ℕ :=
  let classes := layout.originalClasses
  let reads := (List.range (2 ^ layout.logSlots)).flatMap fun slot =>
    match layout.slotRecord slot with
    | none => []
    | some (opcode, _) =>
      (List.range opcode.integerClass.logicalBits).flatMap fun bit =>
        if layout.bitPosition slot bit = some position.val then
          (opcode.sourceReads bit).map fun read => (opcode, read.1)
        else []
  match reads.head? with
  | some source => classes.idxOf source
  | none => classes.findIdx fun entry => decide (entry.2.kind = .native)

/-- The logical partition used by `logicalClaims`. An admitted plan has a native
class, so the extra case for an empty list and the reduction modulo the size are unused.
`crates/binary-jolt-verifier/src/bitz/leaves.rs::planned_classes` -/
def SparsePlan.leafSources (plan : SparsePlan) : LogicalSources plan.layout.logBits where
  pieceCount := plan.layout.originalClasses.length.pred + 1
  pieceOf position := Fin.ofNat _ (plan.layout.primaryPiece position)
  kind index := ((plan.layout.originalClasses[index.val]?).map fun entry => entry.2.kind).getD .native

/-- The data from which the exponent verifier forms its output. The split values are
untrusted. Neither the order of the sources nor their weights comes from the prover.
`crates/binary-jolt-verifier/src/bitz/leaves.rs::CompiledLeaves::bind` -/
structure LeafTranscript (plan : SparsePlan) where
  /-- The modulus of the bit query. -/
  prime : ℕ
  /-- The point of the bit query. -/
  point : Fin plan.layout.logBits → ZMod prime
  /-- The last point of the exponent tree. -/
  leafPoint : Fin (plan.schedule.parentVars plan.schedule.layerCount) → SparseField
  /-- The equation batching coefficients. -/
  coefficients : Fin plan.schedule.equationCount → SparseField
  /-- The prover's answers for the original classes and the partial tables. -/
  splits : SplitValues plan.schedule plan.leafSources

namespace LeafTranscript

variable {plan : SparsePlan} (leaves : LeafTranscript plan)

/-- The exponent verifier's output on this transcript.
`crates/binary-jolt-verifier/src/bitz/front.rs::verify_prepared_stream` -/
def claims : LogicalClaims plan.schedule :=
  plan.schedule.logicalClaims plan.leafSources leaves.point leaves.leafPoint
    leaves.coefficients leaves.splits

/-- The original coefficient of a logical bit in a slot. Missing columns have zero weight.
`crates/binary-jolt-verifier/src/bitz/exponent/claims.rs::leaf_claim` -/
def slotWeight (slot bit : ℕ) : SparseField :=
  match plan.layout.bitPosition slot bit with
  | none => 0
  | some position =>
      plan.schedule.tableWeight leaves.point leaves.leafPoint leaves.coefficients 0 position

end LeafTranscript

namespace SparsePlan

variable (plan : SparsePlan) (claims : LogicalClaims plan.schedule)

/-- Recover the weight at one logical bit by adding the disjoint restrictions in the
exponent output. The expansion uses all original claims because a single logical class
can contribute to several physical sources.
`crates/binary-jolt-verifier/src/bitz/leaves/compile.rs::from_combined_terms` -/
def logicalWeight (slot bit : ℕ) : SparseField :=
  match plan.layout.bitPosition slot bit with
  | none => 0
  | some position =>
    if hPosition : position < 2 ^ plan.layout.logBits then
      let pieces := claims.decoder ++ claims.normalized.native ++ claims.normalized.advice
      (pieces.map fun claim => claim.weight ⟨position, hPosition⟩).sum
    else 0

/-- Sum the coefficients of all views that read a source bit. Both reads of a complemented
or tagged bit get its coefficient. The high bit of the gap contributes only to the flag.
`crates/binary-jolt-verifier/src/bitz/leaves/compile.rs::from_combined_terms` -/
def originalWeight (opcode : MOpcode) (source : LeafSource) (record bit : ℕ) : SparseField :=
  ∑ slot ∈ Finset.range (2 ^ plan.layout.logSlots),
    if plan.layout.slotRecord slot = some (opcode, record) then
      ∑ column ∈ Finset.range opcode.integerClass.logicalBits,
        ((opcode.sourceReads column).map fun read =>
          if read = (source, bit) then plan.logicalWeight claims slot column else 0).sum
    else 0

/-- Extend a local auxiliary weight by zero on all other tables and the unused tail.
`crates/binary-jolt-verifier/src/bitz/auxiliary/reduce.rs::term_weight` -/
def payloadWeight (level : Fin plan.schedule.nonterminalCount) (index : ℕ) : SparseField :=
  let localIndex := index - plan.offset level
  if plan.offset level ≤ index then
    if hIndex : localIndex < 2 ^ plan.schedule.logBits (level.val + 1) then
      (claims.normalized.auxiliary level).weight ⟨localIndex, hIndex⟩
    else 0
  else 0

/-- The prologue takes its values from the actual exponent output. The source scan fixes
the order independently of the challenges, even if an entire weight vanishes.
`crates/binary-jolt-verifier/src/verifier/outer.rs::verify_outer_stream` -/
def projectInput : PrologueInput plan.shape where
  decoderValues index := (claims.decoder[index.val]?.map LogicalClaim.value).getD 0
  decoderWeight index :=
    let source := plan.shape.decoderPieces[index]
    plan.originalWeight claims source.opcode (.decoder source.part)
  auxiliaryValues index :=
    if hLevel : index.val < plan.schedule.nonterminalCount then
      (claims.normalized.auxiliary ⟨index.val, hLevel⟩).value
    else 0
  auxiliaryWeight index :=
    if hLevel : index.val < plan.schedule.nonterminalCount then
      plan.payloadWeight claims ⟨index.val, hLevel⟩
    else fun _ => 0

/-- The normalized original leaves on the physical sources. Native weights stop at the
last live record. Advice weights vanish on the unrestricted suffix. Rust has already
removed the public constant when checking the sum of these split values.
`crates/binary-jolt-verifier/src/bitz/leaves.rs::BoundLeaves::normalize_endpoints` -/
def earlier : List SparsePending :=
  (claims.normalized.native ++ claims.normalized.advice).filterMap fun claim => do
    let (opcode, source) ← plan.layout.originalClasses[claim.piece]?
    let .column column := source | none
    let count := plan.layout.counts opcode
    let weight := fun record (bit : Fin 64) =>
      if record < count then plan.originalWeight claims opcode source record bit.val else 0
    return .linear opcode column count weight claim.value

end SparsePlan

namespace LeafTranscript

variable {plan : SparsePlan} (leaves : LeafTranscript plan)

/-- The sparse verifier checks each decoder weight against the rounded class capacity.
The term bound applies separately to each original piece. Each of two adjacent levels
contributes at most one tensor on a partial table.
`crates/binary-jolt-verifier/src/bitz/sparse.rs::SparsePrologue::draw`,
`crates/binary-jolt-verifier/src/bitz/auxiliary/reduce.rs::term_table` -/
def WeightsFit : Prop :=
  (∀ index : Fin plan.shape.decoderPieces.length,
    let source := plan.shape.decoderPieces[index]
    ∃ block ∈ plan.layout.classBlocks, block.opcode = source.opcode ∧
      ∃ terms : List DecoderTensor, terms.length ≤ 64 ∧
        (∀ term ∈ terms, term.Fits block.logCapacity) ∧
        (BoundDecoder.toPiece ⟨source.piece, source.opcode, source.part, terms⟩) =
          (plan.projectInput leaves.claims).piece index) ∧
  ∀ level : Fin plan.schedule.nonterminalCount,
    ∃ terms : List AuxiliaryTensor, terms.length ≤ 2 ∧
      (∀ term ∈ terms, term.rowLog ≤ 12 ∧
        term.rowLog + term.columnLog = plan.schedule.logBits (level.val + 1)) ∧
      ∀ index, (leaves.claims.normalized.auxiliary level).weight index =
        (terms.map fun term => term.weight index.val).sum

/-- The public constant removed from one logical class. Shared layouts have no dummy
slots. In a per-class layout the padding contributes its full logical view.
`crates/binary-jolt-verifier/src/bitz/leaves.rs::CompiledClaim::constant` -/
def padding (opcode : MOpcode) (source : LeafSource) : SparseField :=
  ∑ slot ∈ Finset.range (2 ^ plan.layout.logSlots),
    match plan.layout.slotRecord slot with
    | none => 0
    | some (owner, record) =>
      if owner = opcode ∧ plan.layout.counts opcode ≤ record then
        ∑ bit ∈ Finset.range opcode.integerClass.logicalBits,
          if ((opcode.sourceReads bit).head?.map Prod.fst) = some source then
            leaves.slotWeight slot bit * boolField ((dummyRecord opcode).logicalBit opcode bit)
          else 0
      else 0

/-- Signed division moves the sign term from the logical advice class to the first
operand. Tagged words already read their own sign. The transfer cancels in the sum
over classes because the field has characteristic two.
`crates/binary-jolt-arith/src/integer/view.rs::ViewKind::read` -/
def signTransfer (oracle : SparseOracle) (opcode : MOpcode) : SparseField :=
  ∑ slot ∈ Finset.range (2 ^ plan.layout.logSlots),
    match plan.layout.slotRecord slot with
    | none => 0
    | some (owner, record) =>
      if owner = opcode ∧ record < plan.layout.counts opcode then
        ∑ bit ∈ Finset.range opcode.integerClass.logicalBits,
          match opcode.sourceReads bit with
          | [(.column (.word .advice), _), (.column (.word .rs1), top)] =>
            leaves.slotWeight slot bit * oracle.bit opcode record (Fin.ofNat 64 top) (.word .rs1)
          | _ => 0
      else 0

-- CHECK: `crates/binary-jolt-verifier/src/bitz/leaves.rs::CompiledLeaves::bind` binds physical
-- splits directly. Only the language proof changes coordinates from logical splits.
/-- Convert logical splits to source splits, or conversely. This map on the relation
uses the oracle. The verifier never queries a secret bit to change a reported split. -/
def changeSplits (oracle : SparseOracle) : LeafTranscript plan :=
  let adjust : Fin plan.leafSources.pieceCount → SparseField := fun index =>
    match plan.layout.originalClasses[index.val]? with
    | none => 0
    | some (opcode, source) =>
      leaves.padding opcode source +
        match source with
        | .column (.word .advice) | .column (.word .rs1) => leaves.signTransfer oracle opcode
        | _ => 0
  { leaves with splits := (fun index => leaves.splits.1 index + adjust index, leaves.splits.2) }

end LeafTranscript

end BinaryJoltQed.Piop.Integer.Records
