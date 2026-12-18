import BinaryJoltQed.Piop.Integer.Records.Defs.Bridge
import BinaryJoltQed.Piop.Integer.Records.Defs.Inventory

/-!
# Prepared sources of the integer bridge

The verifier plans its reads before it receives the exponent leaves or sparse reports.
The reservation fixes the opcodes, their column reads and their sparse members.
Binding the live counts leaves that plan unchanged.
A position claim uses the eight indicators of a digit in both the decoder and the comparison.

## Main definitions

* `plannedLeaves` lists the native sources of the original table for one opcode.
* `plannedSparse` and `plannedSign` give the sources of the sparse reports and sign check.
* `preparedComposition` adds membership reads when the placement reserves a pointer.

## Main results

`prepared_order` in `Proofs/Prepared/Order.lean` constructs the read plan for the bridge.
-/

namespace BinaryJoltQed.Piop.Integer.Records

open Bridge (SourceId)

/-- The cycle source of a physical column. The advice word has its own commitment.
`crates/binary-jolt-verifier/src/bitz/leaves/source.rs::LeafSource::reads` -/
def plannedColumn : SparseColumn → Option SourceId
  | .word .rs1 => some .rs1
  | .word .rs2 => some .rs2
  | .word .rd => some .rdOut
  | .word .advice => none
  | .flag flag => some (BridgeSource.flag flag).sourceId
  | .position digit => some (.positionOneHot digit)

/-- Decoder pieces go to the sparse argument before the verifier registers native claims.
`crates/binary-jolt-verifier/src/bitz/leaves.rs::BoundLeaves::split_decoder` -/
def plannedLeaf : LeafSource → Option SourceId
  | .column column => plannedColumn column
  | .decoder _ => none

-- CHECK: crates/binary-jolt-verifier/src/bitz/prepared.rs::PinnedArithmetic::from_layout
-- takes the original sources from the leaf schedule before any values are bound.
/-- The first use of each original source in an opcode's logical columns. -/
def plannedLeaves (opcode : MOpcode) : List SourceId :=
  let classes := (opcode.columnClasses 0 opcode.integerClass.logicalBits).foldl
    (fun seen entry => if entry ∈ seen then seen else seen ++ [entry]) []
  classes.filterMap fun entry => plannedLeaf entry.2

/-- A complemented key uses the sign of the same word.
`crates/binary-jolt-verifier/src/bitz/sparse/endpoints.rs::key` -/
def plannedKey : ComparisonKey → Option SourceId
  | .word field | .complement field _ => plannedColumn (.word field)

/-- The two key evaluations, the right key at the position, the flags, the optional
divisor sign and the two position digits.
`crates/binary-jolt-verifier/src/bitz/sparse/endpoints.rs::register` -/
def plannedComparison (comparison : Comparison) : List SourceId :=
  [comparison.left, comparison.right, comparison.right].filterMap plannedKey ++
    [.keysDiffer, .shouldBranch] ++
    (match comparison.target with | .divisor => [] | .signedDivisor => [.rs2]) ++
    [.positionOneHot 0, .positionOneHot 1]

-- CHECK: crates/binary-jolt-verifier/src/bitz/sparse.rs::planned_native_sources
-- uses the sparse geometry. A decoder adds only its position reads to the native batch.
/-- The native sources left by an opcode's hosted members. -/
def plannedSparse (opcode : MOpcode) : List SourceId :=
  (if SparseShape.hasComparison opcode then plannedComparison (comparisonOf opcode) else []) ++
    (if SparseShape.hasDecoder opcode then [.positionOneHot 0, .positionOneHot 1] else [])

/-- A W operation checks the high destination bits even without a hosted member.
`crates/binary-jolt-verifier/src/bitz/sparse/endpoints.rs::sign_extension` -/
def plannedSign (opcode : MOpcode) : List SourceId :=
  if opcode.integerClass.signExtension.isSome then [.rdOut] else []

/-- Position claims move to the end of the sparse list when the verifier normalizes them.
`crates/binary-jolt-verifier/src/bitz/sparse.rs::planned_native_sources` -/
def plannedPosition (entry : MOpcode × SourceId) : Bool :=
  match entry.2 with
  | .positionOneHot _ => true
  | _ => false

/-- For each reserved opcode the verifier prepares the comparison before sign extension.
It then appends all position digits in member order.
`crates/binary-jolt-verifier/src/bitz/sparse.rs::planned_native_sources` -/
def plannedSparseEndpoints (capacities : MOpcode → ℕ) : List (MOpcode × SourceId) :=
  let entries := (liveBlocks capacities).flatMap fun block =>
    let opcode := block.opcode
    (plannedSparse opcode ++ plannedSign opcode).map (opcode, ·)
  entries.filter (fun entry => !plannedPosition entry) ++ entries.filter plannedPosition

/-- The capacity-only inventory visits leaves in catalogue order, then sparse endpoints.
A zero live count leaves both lists unchanged.
`crates/binary-jolt-verifier/src/bitz/prepared.rs::PinnedArithmetic::from_layout` -/
def plannedEndpoints (capacities : MOpcode → ℕ) : List (MOpcode × SourceId) :=
  ((liveBlocks capacities).flatMap fun block =>
    (plannedLeaves block.opcode).map (block.opcode, ·)) ++ plannedSparseEndpoints capacities

/-- The selected layout fixes the order of the leaves, including split rectangles.
The sparse suffix depends only on the reservation.
`crates/binary-jolt-verifier/src/bitz/leaves.rs::LeafSchedule::new`,
`crates/binary-jolt-verifier/src/bitz/prepared.rs::PinnedArithmetic::from_layout` -/
def MLayout.plannedEndpoints (layout : MLayout) : List (MOpcode × SourceId) :=
  (layout.originalClasses.filterMap fun entry =>
    (plannedLeaf entry.2).map (entry.1, ·)) ++ plannedSparseEndpoints layout.capacities

/-- The router catalogue in increasing code order.
`crates/binary-jolt-verifier/src/bitz/bridge/claims.rs::SourceId::code` -/
def sourceCatalogue : List SourceId :=
  [.rs1, .rs2, .rdPre, .branch, .rdOut, .shouldBranch, .jalrLowBit, .keysDiffer,
   .position 0, .position 1, .advice, .imm, .positionOneHot 0, .positionOneHot 1,
   .ramPre, .ramPost]

-- CHECK: crates/binary-jolt-verifier/src/bitz/prepared.rs::PreparedInteger::with_arithmetic
-- adds the ADVICE selector and immediate for a nonempty reservation. `prepared_order` constructs
-- the sorted read plan without challenges or reports.
/-- The verifier reads no M sources without a pointer. A positive reservation requires both
membership reads and the planned endpoints, even when every live count is zero.
`crates/binary-jolt-verifier/src/bitz/prepared.rs::PreparedInteger::with_arithmetic` -/
def preparedComposition (capacities : MOpcode → ℕ) : List SourceId :=
  if 0 < (MOpcode.all.map capacities).sum then
    sourceCatalogue.filter fun source =>
      decide (source = .advice ∨ source = .imm ∨ source ∈ (plannedEndpoints capacities).map Prod.snd)
  else []

end BinaryJoltQed.Piop.Integer.Records
