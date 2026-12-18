import BinaryJoltQed.Piop.Integer.Defs.Routing

/-!
# The auxiliary opening and the configured sparse prologue

The honest payload contains the partial tables followed by zeros. For soundness,
the host and the opening use the same payload even if its tail is nonzero.

## Main definitions

* `PhysicalCapacity` compares the two dimensions of an auxiliary table.
* `AuxiliaryHostEndpoint` identifies the last member and its opening.
* `ConfiguredRouting` and `PrologueInputExact` identify the intermediate language.
* The three security statements retain all earlier identities and primitive claims.

## Main results

The proofs are in `Piop/Integer/Proofs/Payload.lean`.
-/

namespace BinaryJoltQed.Piop.Integer

open Interactive Interaction OracleComp Hosted Records Verifier.Transcript

/-- **The tables fit the priced capacity and the physical commitment.** A live
commitment has at least nine coordinates, even for a single table of 256 bits.
`crates/binary-jolt-verifier/src/bitz/auxiliary/mod.rs::AuxSource::new` -/
def PhysicalCapacity : Prop :=
  ∀ {logBits : ℕ} (levels : ExponentSchedule logBits), 0 < levels.nonterminalCount →
    levels.payloadVariables = max 9 (Planner.auxiliaryLog levels) ∧
    tableOffset levels levels.nonterminalCount ≤ 2 ^ Planner.auxiliaryLog levels ∧
    2 ^ Planner.auxiliaryLog levels ≤ levels.payloadSize

/-- **Projection recovers every honest table.** All unused bits are zero in the
honest construction. No such premise is needed to project a supplied payload. -/
def PayloadProjects : Prop :=
  ∀ {logBits : ℕ} (levels : ExponentSchedule logBits) (tables : levels.AuxiliaryTables),
    levels.tablesOf (levels.packTables tables) = tables ∧
    ∀ position : Fin levels.payloadSize, tableOffset levels levels.nonterminalCount ≤ position.val →
      levels.packTables tables position = false

/-- **Interpolating the 128 partials gives the opening of the whole payload.**
The seven low coordinates select a partial. The other coordinates include the
high column bit and all row bits.
`crates/binary-jolt-verifier/src/bitz/auxiliary/reduce.rs::AuxMember` -/
def OpeningReconstructs : Prop :=
  ∀ {logBits : ℕ} (levels : ExponentSchedule logBits) (payload : levels.Payload)
    (point : Fin levels.payloadVariables → F128),
    multilinearAt (subPoint point 0 7) (levels.openingPartials payload point) =
      levels.payloadInterface.answer payload (.inr point)

/-- **The auxiliary member yields exactly the pending opening.** Its position
follows the sparse members. The host uses two as the degree of every physical
round. A single level produces no opening.
`crates/binary-jolt-verifier/src/bitz/auxiliary/mod.rs::AuxPending` -/
def AuxiliaryHostEndpoint : Prop :=
  ∀ (stage : IntegerStage) (split : stage.Split) (data : stage.extended.Data)
    (draws : Fin (stage.sparseShape split).drawCount → F128)
    (batch : SparseBatch stage.extended) (nativeShape : NativeShape)
    (output : HostOutput nativeShape batch.shapes),
    let shape := stage.sparseShape split
    batch.Represents shape (stage.sparseInput split) (stage.sourcesForSparse shape) draws →
    let opening := stage.pendingOpening (nativeShape := nativeShape) split batch output
    (opening = none ↔ stage.levels.nonterminalCount = 0) ∧
    (0 < stage.levels.nonterminalCount →
      ∃ (member : Fin batch.shapes.length) (pending : PendingAuxiliary stage.levels),
        member.val = (sparseBlocks shape).length ∧ member.val + 1 = batch.shapes.length ∧
        (batch.shapes.get member).windowLength = stage.levels.payloadVariables ∧
        (∀ round, (batch.shapes.get member).degrees round = 2) ∧ opening = some pending ∧
        (pending.Holds data.2 ↔ output.2.2.2.1 member = (batch.members member).outputs data
          (tailPoint (batch.shapes.get member).windowLength output.1)))

/-- **Every split determines a valid routing.** The indexed split excludes any
piece outside the catalogue, even one claiming zero with zero weight.
`crates/binary-jolt-verifier/src/bitz/leaves.rs::CompiledLeaves::bind` -/
def ConfiguredRouting : Prop :=
  ∀ (stage : IntegerStage) (split : stage.Split),
    let claims := stage.claims split
    SparseRouting stage claims (stage.sparseShape split) (stage.sparseInput split) ∧
    ∀ claim ∈ claims.decoder ++ claims.normalized.native ++ claims.normalized.advice,
      ∃ piece : Fin stage.sources.pieceCount,
        claim.piece = piece.val ∧ claim.kind = stage.sources.kind piece

/-- **The two stages use the same intermediate language.** The decoder and auxiliary
claims enter the sparse checks. The remaining identities pass through untouched. -/
def PrologueInputExact : Prop :=
  ∀ (stage : IntegerStage) (split : stage.Split) (earlier : stage.Stage)
    (data : stage.extended.Data),
    (earlier, data) ∈ stage.beforePrologue split ↔
      stage.remaining split earlier data ∧
      (stage.sparseShape split).SparseRelationsHold (stage.sparseInput split)
        (stage.sourcesForSparse (stage.sparseShape split) data)

/-- **The configured prologue preserves all true claims.** -/
def ConfiguredPrologueComplete : Prop :=
  ∀ (stage : IntegerStage) (split : stage.Split),
    Choreo.PerfectlyComplete (stage.prologue split)
      {input | input.1 ∈ stage.beforePrologue split}
      {output | output.1 ∈ stage.afterPrologue split}

/-- **Round-by-round soundness uses only the sparse draw error.** A false earlier
identity remains false at every draw. -/
def ConfiguredPrologueSound : Prop :=
  ∀ (stage : IntegerStage) (split : stage.Split),
    (Choreo.oracleVerifier (stage.prologue split)).rbrSoundness
      (stage.beforePrologue split) (stage.afterPrologue split)
      (sparsePrologueError (stage.sparseShape split))

/-- **Knowledge soundness preserves the same claims with the same error.** -/
def ConfiguredPrologueKnowledgeSound : Prop :=
  ∀ (stage : IntegerStage) (split : stage.Split),
    (Choreo.oracleVerifier (stage.prologue split)).rbrKnowledgeSoundness
      (fun input (_ : Unit) => input ∈ stage.beforePrologue split)
      (fun _ _ output (_ : Unit) => output ∈ stage.afterPrologue split)
      (sparsePrologueError (stage.sparseShape split))

end BinaryJoltQed.Piop.Integer
