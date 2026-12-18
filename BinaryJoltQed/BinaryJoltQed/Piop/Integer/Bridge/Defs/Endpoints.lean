import BinaryJoltQed.Piop.Integer.Bridge.Defs.Composition
import BinaryJoltQed.Piop.Integer.Defs.Phases
import BinaryJoltQed.Piop.Integer.Records.Defs.Protocol

/-!
# From the arithmetic bits to the bridge's native endpoints

The integer equations and the sparse members read the same records. A record's opcode
and local index locate its pointer in the common table. The pointer supplies its words
and flags from the trace. Only the advice word comes from the separate advice commitment.

## Main definitions

* `ArithmeticWitness.live` supplies the records for the logical vector and sparse checks.
* `nativeEndpoints` binds the combined leaf weight to the live primitive reads.

## Main results

`EndpointStatements` relates these claims to coverage and the integer-record entry.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Integer.Bridge

open Interactive Verifier.Transcript Records

variable {O : OracleBundle} {view : BridgeView O}

/-- The arithmetic witness over the same oracles as the bridge. The two layouts can
number their slots differently, but their local record counts must agree. The sparse
checks use one rounded block per reserved opcode in class order.
`crates/binary-jolt-verifier/src/bitz/piop/layout.rs::IntegerLayout` -/
structure ArithmeticWitness (view : BridgeView O) where
  /-- The placement of logical bits in the exponent argument's input. -/
  layout : MLayout
  /-- Each live record has a unique slot and each logical bit a unique position. -/
  admitted : layout.Admitted
  /-- The arithmetic layout and the common pointer table have the same census. -/
  counts : layout.counts = view.registration.placement.counts
  /-- The sparse members and their incoming decoder pieces. -/
  sparse : SparseShape
  /-- The sparse checks cover each reserved class once, even with several P1 spans.
  `crates/binary-jolt-verifier/src/bitz/piop/layout.rs::IntegerLayout::m_blocks` -/
  blocks : sparse.blocks = layout.classBlocks
  /-- The word read from the advice commitment of this opcode and local record. -/
  advice : O.Data → MOpcode → ℕ → Rv64i.Word
  /-- The auxiliary partials passed through the sparse prologue. -/
  auxiliary : O.Data → ℕ → F128

namespace ArithmeticWitness

variable (witness : ArithmeticWitness view)

/-- The selected position has the two three-bit digits read by the comparison and
decoder. The position checks ensure that exactly one such position exists. -/
def position (view : BridgeView O) (data : O.Data) (slot : Fin (2 ^ view.logRecords)) : Fin 64 :=
  ((List.finRange 64).find? fun candidate =>
    decide (view.recordBit (.positionOneHot 0) data slot (Fin.ofNat 64 (candidate.val % 8)) = 1 ∧
      view.recordBit (.positionOneHot 1) data slot (Fin.ofNat 64 (candidate.val / 8)) = 1)).getD 0

/-- Read the three operands and the comparison columns at a record's own pointer.
An index outside the live tiles has the public dummy record. The advice word uses
class-local addressing even when the pointer table interleaves opcodes.
`crates/binary-jolt-verifier/src/bitz/leaves/source.rs::LeafSource` -/
def live (data : O.Data) (opcode : MOpcode) (localIndex : ℕ) : MRecord :=
  match (List.finRange (2 ^ view.logRecords)).find? fun slot =>
      decide (view.registration.placement.recordAt slot = some (opcode, localIndex)) with
  | none => dummyRecord opcode
  | some slot =>
    { rs1 := view.recordWord .rs1 data slot
      rs2 := view.recordWord .rs2 data slot
      rd := view.recordWord .rdOut data slot
      advice := witness.advice data opcode localIndex
      position := position view data slot
      zeroDivisor := decide (view.recordBit .shouldBranch data slot 0 = 1)
      overflow := decide (view.recordBit .jalrLowBit data slot 0 = 1)
      keysDiffer := decide (view.recordBit .keysDiffer data slot 0 = 1) }

/-- The sparse tables include the public padding up to each block's capacity. -/
def sources (data : O.Data) : SparseSources witness.sparse where
  live := witness.live data
  auxiliaryTable := witness.auxiliary data

end ArithmeticWitness

-- CHECK: crates/binary-jolt-verifier/src/bitz/leaves/compile.rs::original and
-- crates/binary-jolt-verifier/src/bitz/leaves/source.rs::LeafSource::reads
-- add each complemented DIV coefficient to both the advice bit and the Rs1 sign.
/-- Compile the native leaves from the original weight in catalogue order. Each
primitive read receives its column's coefficient. Only live slots contribute because
the split target already excludes the public padding.
`crates/binary-jolt-verifier/src/bitz/leaves.rs::BoundLeaves::normalize_endpoints` -/
def nativeEndpoints (stage : IntegerStage) (split : stage.Split) : List PrimitiveEndpoint :=
  (List.finRange stage.sources.pieceCount).filterMap fun piece =>
    let entry := stage.catalogue.entry piece
    entry.2.router.map fun source =>
      ⟨entry.1, source.sourceId, fun index bit =>
        sourceSum stage.plan (stage.originalWeight split) entry fun _ localIndex column =>
          if localIndex = index ∧ column = bit.val then 1 else 0, split.values.1 piece⟩

end BinaryJoltQed.Piop.Integer.Bridge
