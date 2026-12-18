import BinaryJoltQed.Piop.Integer.Records.Defs.Admission
import BinaryJoltQed.Piop.Integer.Records.Defs.ProtocolSpec
import BinaryJoltQed.Verifier.Transcript.Program

/-!
# The sparse prologue as an oracle protocol

The exponent argument leaves claims on the configured witness and the auxiliary payload.
The prologue draws the challenges of the M records' comparisons, decoders and sign
extensions and the coefficients of the auxiliary claims in one phase. It passes the
earlier claims and oracles through to the outer Sum-check.

## Main definitions

* `SparseFront` fixes the placement and the optional arithmetic plan.
* `SparseFront.projectInput` reads the bound decoder and auxiliary values.
* `sparsePrologue` and `updateOutput` add the draws to the stage data.
* `sparseInputLanguage` and `sparseOutputLanguage` describe the two boundaries.
* `sparseReplay` draws the same coordinates through the executable transcript interface.

## Main results

The statements about composition, security and replay are in `Records/Statements.lean`.
-/

namespace BinaryJoltQed.Piop.Integer.Records

open scoped Interactive.Choreo.ProtocolNotation
open Interactive Interaction OracleComp

/-- Oracle access to the configured Boolean table. Coordinates select a column, a cycle
and a sheet, in that order. -/
@[reducible]
def recordInterface (placement : RecordPlacement) : OracleInterface placement.Witness where
  Query := (Fin 8 → SparseField) × (Fin placement.logT → SparseField) ×
    (Fin placement.logSheets → SparseField)
  spec := ((Fin 8 → SparseField) × (Fin placement.logT → SparseField) ×
    (Fin placement.logSheets → SparseField)) →ₒ SparseField
  answer witness query :=
    multilinearAt query.2.2 fun sheet => multilinearAt query.2.1 fun cycle =>
      multilinearAt query.1 fun column => boolField (witness sheet cycle column)

/-- The auxiliary oracle evaluates the whole committed Boolean payload, including the
unused tail. `crates/binary-jolt-verifier/src/bitz/auxiliary/mod.rs::AuxSource` -/
@[reducible]
def payloadInterface (variableCount : ℕ) : OracleInterface (Fin (2 ^ variableCount) → Bool) where
  Query := Fin variableCount → SparseField
  spec := (Fin variableCount → SparseField) →ₒ SparseField
  answer bits point := multilinearAt point fun index => boolField (bits index)

/-- A one-level schedule and a proof without arithmetic both use the original bundle.
A longer schedule adds the auxiliary payload that the exponent argument committed.
`crates/binary-jolt-verifier/src/bitz/auxiliary/mod.rs::commit_session` -/
def sparseBundle (placement : RecordPlacement) : Option AuxiliaryGeometry → OracleBundle
  | none => OracleBundle.of placement.Witness (recordInterface placement)
  | some aux =>
    (OracleBundle.of placement.Witness (recordInterface placement)).sum
      (OracleBundle.of (Fin (2 ^ aux.variableCount) → Bool) (payloadInterface aux.variableCount))

/-- Read the configured witness, with or without an auxiliary commitment. -/
def witnessOf (placement : RecordPlacement) : (aux : Option AuxiliaryGeometry) →
    (sparseBundle placement aux).Data → placement.Witness
  | none, witness => witness
  | some _, data => data.1

/-- Read the auxiliary bits, returning false outside the committed payload. -/
def payloadOf (placement : RecordPlacement) : (aux : Option AuxiliaryGeometry) →
    (sparseBundle placement aux).Data → ℕ → Bool
  | none, _ => fun _ => false
  | some aux, data => fun index =>
    if hIndex : index < 2 ^ aux.variableCount then data.2 ⟨index, hIndex⟩ else false

/-- The public front and the stage data that pass unchanged through its prologue.
`crates/binary-jolt-verifier/src/bitz/front.rs::IntegerFront` -/
structure SparseFront where
  /-- The header and placement of the shared record tables. -/
  placement : RecordPlacement
  /-- The selected joint placement, header and BitZ plan. -/
  admitted : Spec.Admitted placement.registration placement.logT
  /-- The arithmetic plan, absent when there are no M records. -/
  plan : Option SparsePlan
  /-- Earlier stage data that the prologue does not read. -/
  Rest : Type
  /-- Other obligations on the stage data, configured witness and auxiliary payload. -/
  carried : Rest → placement.Witness → (ℕ → Bool) → Prop

/-- The public shape has no members when arithmetic is absent. -/
def shapeOfPlan : Option SparsePlan → SparseShape
  | none => ⟨[], [], none⟩
  | some plan => plan.shape

/-- The sparse stage retains the exponent challenges and source splits so that every
weight is determined, including those of zero-valued claims. -/
def PendingLeaves : Option SparsePlan → Type
  | none => Unit
  | some plan => LeafTranscript plan

/-- Extract the pieces and claims consumed here, preserving their order. -/
def projectLeaves : (plan : Option SparsePlan) → PendingLeaves plan → PrologueInput (shapeOfPlan plan)
  | none, _ => ⟨Fin.elim0, Fin.elim0, Fin.elim0, Fin.elim0⟩
  | some plan, leaves => plan.projectInput leaves.claims

/-- The earlier native and advice claims for registration after the hosted checks.
`crates/binary-jolt-verifier/src/bitz/leaves.rs::NormalizedLeaves::append_sparse` -/
def earlierLeaves : (plan : Option SparsePlan) → PendingLeaves plan → List SparsePending
  | none, _ => []
  | some plan, leaves => plan.earlier leaves.claims

/-- Pull the exponent output language back to the configured witness and the single
payload. The logical partition counts an affine read in its first class. Changing
the split coordinates moves the other read to its own class and removes public padding.
The live comparisons and sign extensions remain separate obligations.
`crates/binary-jolt-verifier/src/bitz/front.rs::verify_prepared` -/
def LeavesHold (placement : RecordPlacement) (witness : placement.Witness) (payload : ℕ → Bool) :
    (plan : Option SparsePlan) → PendingLeaves plan → Prop
  | none, _ => True
  | some plan, leaves =>
    let logical := leaves.changeSplits (placement.sparseOracle witness payload)
    (∃ hBound : plan.layout.ResidualBounded,
      (logical.claims, placement.logicalVector plan.layout witness, plan.tables payload) ∈
        logicalClaimsLanguage (plan.layout.toIntegerSystem hBound) plan.schedule) ∧
    ∀ opcode index, index < placement.counts opcode →
      SparseChecksHold opcode (placement.liveRecord witness opcode index)

namespace SparseFront

variable (front : SparseFront)

/-- Admission fixes the joint placement, census and exponent levels. A present plan must
also satisfy the layout and tensor size bounds of the sparse members. -/
def Admitted : Prop :=
  front.placement.Selected front.admitted front.plan ∧
    ∀ plan ∈ front.plan, plan.Admitted

/-- The public shape of this front. -/
abbrev shape : SparseShape := shapeOfPlan front.plan

/-- The configured oracle bundle after the exponent argument. -/
abbrev bundle : OracleBundle := sparseBundle front.placement front.shape.auxiliary

/-- The public statement before the draws. -/
abbrev Stage := front.Rest × PendingLeaves front.plan

/-- The member claims read the projected decoder and auxiliary values. -/
def projectInput (stage : front.Stage) : PrologueInput front.shape :=
  projectLeaves front.plan stage.2

/-- The same committed witness supplies the integer equations and the sparse members. -/
noncomputable def sources (data : front.bundle.Data) : SparseSources front.shape :=
  front.placement.sparseSources front.shape (witnessOf front.placement front.shape.auxiliary data)
    (payloadOf front.placement front.shape.auxiliary data)

/-- The integer equations on the same witness as the sparse checks. Without arithmetic
there is no system to check. Admission then forces the M census to be empty. -/
def EquationsHold (witness : front.placement.Witness) : Prop :=
  ∀ plan, front.plan = some plan →
    ∃ hBound : plan.layout.ResidualBounded,
      IntegerEquationsHold (plan.layout.toIntegerSystem hBound)
        (front.placement.logicalVector plan.layout witness)

/-- The unconsumed claims, including the native and advice leaves. -/
def Carried (stage : front.Stage) (data : front.bundle.Data) : Prop :=
  let witness := witnessOf front.placement front.shape.auxiliary data
  front.carried stage.1 witness (payloadOf front.placement front.shape.auxiliary data) ∧
    ∀ claim ∈ earlierLeaves front.plan stage.2,
      claim.Holds (front.placement.sparseOracle witness
        (payloadOf front.placement front.shape.auxiliary data))

/-- The intermediate language at the output of the exponent argument. -/
def frontOutputLanguage : Set (front.Stage × front.bundle.Data) :=
  {input |
    let witness := witnessOf front.placement front.shape.auxiliary input.2
    let payload := payloadOf front.placement front.shape.auxiliary input.2
    front.carried input.1.1 witness payload ∧
      LeavesHold front.placement witness payload front.plan input.1.2}

end SparseFront

/-- A nonempty phase appends its draws. An empty phase preserves the statement type. -/
def SparseOutput (Stage : Type) : ℕ → Type
  | 0 => Stage
  | count + 1 => Stage × (Fin (count + 1) → SparseField)

/-- Keep all earlier stage data and append the coordinates in squeeze order. -/
def updateOutput {Stage : Type} (stage : Stage) : (count : ℕ) →
    (Fin count → SparseField) → SparseOutput Stage count
  | 0, _ => stage
  | _ + 1, draws => (stage, draws)

/-- Recover the statement from before the prologue. -/
def stageOf {Stage : Type} : (count : ℕ) → SparseOutput Stage count → Stage
  | 0, stage => stage
  | _ + 1, output => output.1

/-- Read the sparse draws and auxiliary coefficients for the outer batch. -/
def drawsOf {Stage : Type} : (count : ℕ) → SparseOutput Stage count → Fin count → SparseField
  | 0, _ => Fin.elim0
  | _ + 1, output => output.2

/-- The verifier draws once for an active phase and makes no move for an empty phase.
-- NOTE: when the loss is nonzero Rust first absorbs the tag `bitz.sparse.hosted.v1` and checks a
-- grinding nonce (`crates/binary-jolt-verifier/src/bitz/sparse.rs::SparsePrologue::verify`).
-- Fiat–Shamir and grinding are outside this protocol. -/
def sparseDraw (Stage : Type) (bundle : OracleBundle) : (count : ℕ) →
    Choreo.OracleScript Stage bundle (SparseOutput Stage count) bundle
      (sparseDrawProtocolSpec count)
  | 0 =>
    protocol
      input statement, oracles data
      output statement, oracles data
  | count + 1 =>
    protocol
      input statement, oracles data
      verifier sends challenge draws : Fin (count + 1) → SparseField
      output (statement, draws), oracles data

variable (front : SparseFront)

/-- **The sparse prologue** on the bound leaves and the configured oracles.
`crates/binary-jolt-verifier/src/bitz/sparse.rs::SparsePrologue::verify` -/
def sparsePrologue :
    Choreo.OracleScript front.Stage front.bundle (SparseOutput front.Stage front.shape.drawCount)
      front.bundle (sparsePrologueProtocolSpec front.shape) :=
  sparseDraw front.Stage front.bundle front.shape.drawCount

/-- The unconsumed claims and all the sparse relations before batching. -/
def sparseInputLanguage : Set (front.Stage × front.bundle.Data) :=
  {input | front.Carried input.1 input.2 ∧
    front.shape.SparseRelationsHold (front.projectInput input.1) (front.sources input.2)}

/-- The unconsumed claims, the input sums of the outer batch and the sign-extension claims. -/
def sparseOutputLanguage :
    Set (SparseOutput front.Stage front.shape.drawCount × front.bundle.Data) :=
  {output |
    let stage := stageOf (Stage := front.Stage) front.shape.drawCount output.1
    let draws := drawsOf (Stage := front.Stage) front.shape.drawCount output.1
    front.Carried stage output.2 ∧
      front.shape.SparseClaimsHold (front.projectInput stage) (front.sources output.2) draws}

/-- The input language as a relation with an empty witness. -/
def sparseInputRelation : Set ((front.Stage × front.bundle.Data) × Unit) :=
  {input | input.1 ∈ sparseInputLanguage front}

/-- The output language as a relation with an empty witness. -/
def sparseOutputRelation :
    Set ((SparseOutput front.Stage front.shape.drawCount × front.bundle.Data) × Unit) :=
  {output | output.1 ∈ sparseOutputLanguage front}

/-- The transcript of the phase, empty when there are no draws. -/
def sparseTranscript : (count : ℕ) → (Fin count → SparseField) →
    OracleTranscript (sparseDrawProtocolSpec count)
  | 0, _ => ⟨⟩
  | _ + 1, draws => ⟨draws, ⟨⟩⟩

/-- The vector lengths in the executable transcript. A comparison draws two vectors and two
scalars, a decoder draws one scalar per piece, and a sign extension draws two vectors.
`crates/binary-jolt-verifier/src/bitz/sparse.rs::SparsePrologue::draw` -/
def blockDrawLengths (shape : SparseShape) (block : Block) : List ℕ :=
  (if SparseShape.hasComparison block.opcode then [block.logCapacity, 6, 1, 1] else []) ++
  List.replicate (shape.decoderDraws block) 1 ++
  (if block.opcode.integerClass.signExtension.isSome then [block.logCapacity, 6] else [])

/-- The auxiliary coefficients come after all the per-block draws.
`crates/binary-jolt-verifier/src/bitz/auxiliary/reduce.rs::AuxMember::draw` -/
def SparseShape.drawLengths (shape : SparseShape) : List ℕ :=
  shape.blocks.flatMap (blockDrawLengths shape) ++
    if shape.auxiliary.isSome then [shape.auxiliaryClaims] else []

/-- Flattening the individual verifier calls gives exactly the challenge dimension.
`crates/binary-jolt-verifier/src/bitz/sparse.rs::SparseGeometry::sparse_coordinates`,
`crates/binary-jolt-verifier/src/bitz/sparse.rs::SparsePrologue::draw` -/
theorem SparseShape.drawLengths_sum (shape : SparseShape) : shape.drawLengths.sum = shape.drawCount := by
  have blocks (bs : List Block) :
      (bs.flatMap (blockDrawLengths shape)).sum = (bs.map shape.blockDraws).sum := by
    induction bs with
    | nil => rfl
    | cons b bs ih =>
      rw [List.flatMap_cons, List.sum_append, ih, List.map_cons, List.sum_cons]
      congr 1
      unfold blockDrawLengths SparseShape.blockDraws SparseShape.comparisonDraws
        SparseShape.signExtensionDraws
      split_ifs <;> simp [List.sum_replicate] <;> omega
  rw [SparseShape.drawLengths, List.sum_append, blocks, SparseShape.drawCount]
  cases h : shape.auxiliary <;> simp [SparseShape.sparseDraws, SparseShape.auxiliaryClaims, h]

/-- The executable draw program after the grinding check. It returns the coordinates in
the order in which the verifier consumes them.
-- CHECK: `Verifier/Stages/Arithmetic.lean` still exposes `ArithmeticFrontPlaceholder`.
-- Its replacement must use this draw program or establish replay agreement with it. -/
def sparseReplay (shape : SparseShape) : Verifier.Transcript.FS Unit (List SparseField) := do
  let vectors ← shape.drawLengths.mapM fun count => do
    let vector ← Verifier.Transcript.drawF count
    pure vector.toArray.toList
  pure vectors.flatten

end BinaryJoltQed.Piop.Integer.Records
