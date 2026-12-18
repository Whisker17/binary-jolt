import BinaryJoltQed.Piop.Integer.Defs.Endpoints

/-!
# The split at the entrance to the sparse prologue

The public split determines both the decoder projections and the auxiliary weights.
The prologue adds its draws to the earlier statement. The original native and advice
claims remain available when the outer batch registers its endpoints.

## Main definitions

* `IntegerStage.sparseShape` and `IntegerStage.sparseInput` project a split.
* `IntegerStage.prologue` keeps the earlier statement and the split.
* `IntegerStage.pendingOpening` reads the last member's partials.

## Main results

The statements are in `Piop/Integer/PayloadStatements.lean`.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Integer

open Interactive Hosted Records Verifier.Transcript

/-- Decoder weights cover all ranks of a P1 span. A shared tile contributes only its
occupied slots. The dummy record has zero quotient and gap bits.
`crates/binary-jolt-verifier/src/bitz/leaves/compile.rs::original`,
`crates/binary-jolt-verifier/src/bitz/sparse/decoder.rs::DecoderWeights::contract_at` -/
def decoderWeightAt (plan : ConfiguredLayout) (weight : Fin (2 ^ plan.system.logBits) → F128)
    (entry : MOpcode × RecordSource) (index bit : ℕ) : F128 :=
  ∑ slot : Fin (2 ^ plan.layout.logSlots),
    match plan.layout.slotRecord slot with
    | none => 0
    | some (opcode, rank) =>
      if opcode = entry.1 then
        (((columnReads opcode).zipIdx).map fun column =>
          columnWeight plan weight slot column.2 *
            (column.1.map fun term =>
              if term.1 = entry.2 then
                if rank = index ∧ term.2 = bit then 1 else 0
              else 0).sum).sum
      else 0

namespace IntegerStage

variable (stage : IntegerStage) (split : stage.Split)

/-- Project the quotient and gap weights onto local record indices in split order.
The projection includes the full decoder window on each reserved span.
`crates/binary-jolt-verifier/src/bitz/leaves.rs::CompiledLeaves::bind` -/
def decoderEntries : List (DecoderPiece × F128) :=
  (List.finRange stage.sources.pieceCount).filterMap fun piece =>
    let entry := stage.catalogue.entry piece
    let weight := decoderWeightAt stage.plan (stage.originalWeight split) entry
    match entry.2 with
    | .quotient => some (⟨entry.1, .quotient, weight⟩, split.values.1 piece)
    | .gap => some (⟨entry.1, .gap, weight⟩, split.values.1 piece)
    | .word _ | .flag _ => none

-- CHECK: crates/binary-jolt-verifier/src/bitz/sparse.rs::SparseGeometry fixes the
-- source ordinals and auxiliary dimensions before the leaf weights are known.
/-- Each live level contributes one claim to a single physical commitment.
`crates/binary-jolt-verifier/src/bitz/sparse.rs::SparsePrologue::verify` -/
def sparseShape : SparseShape where
  blocks := stage.plan.layout.classBlocks
  decoderPieces := (stage.decoderEntries split).map fun entry =>
    let source : RecordSource := match entry.1.part with
      | .quotient => .quotient
      | .gap => .gap
    ⟨(List.ofFn stage.catalogue.entry).idxOf (entry.1.opcode, source), entry.1.opcode, entry.1.part⟩
  auxiliary := if stage.levels.nonterminalCount = 0 then none else
    some ⟨stage.levels.payloadVariables, stage.levels.nonterminalCount⟩

-- CHECK: crates/binary-jolt-verifier/src/bitz/leaves.rs::CompiledLeaves::bind supplies
-- the weights together with the decoder and auxiliary values.
/-- The same projections select the claimed values and their weights. -/
def sparseInput : PrologueInput (stage.sparseShape split) where
  decoderValues index := ((stage.decoderEntries split)[index.val]?.map Prod.snd).getD 0
  auxiliaryValues index := if hLevel : index.val < stage.levels.nonterminalCount then
    split.values.2 ⟨index.val, hLevel⟩ else 0
  decoderWeight index :=
    ((stage.decoderEntries split).get (Fin.cast (by simp [sparseShape]) index)).1.weight
  auxiliaryWeight index := if hLevel : index.val < stage.levels.nonterminalCount then
    packedWeight stage.levels ⟨index.val, hLevel⟩
      ((stage.claims split).normalized.auxiliary ⟨index.val, hLevel⟩)
    else fun _ => 0

/-- Comparison and sign extension remain obligations throughout the front. -/
def withSparse : IntegerStage :=
  { stage with carried := {input | input ∈ stage.carried ∧
      ∀ opcode index, index < stage.plan.layout.counts opcode →
        SparseChecksHold opcode (stage.plan.recordsOf (stage.witness input.2) opcode index)} }

/-- These identities pass unchanged through all the sparse draws. -/
def remaining (earlier : stage.Stage) (data : stage.extended.Data) : Prop :=
  (earlier, data.1) ∈ stage.carried ∧
  (∀ claim ∈ (stage.claims split).normalized.native, claim.Holds (stage.bits data.1)) ∧
  ∀ claim ∈ (stage.claims split).normalized.advice, claim.Holds (stage.bits data.1)

/-- Fixing the public split fixes the protocol specification. Its input language
is the corresponding section of the front's output language. -/
def beforePrologue : Set (stage.Stage × stage.extended.Data) :=
  {input | ((input.1, split), input.2) ∈ stage.withSparse.outputLanguage}

/-- The output retains the earlier identities and the two lists of primitive claims. -/
def afterPrologue :
    Set (((stage.Stage × stage.Split) × (Fin (stage.sparseShape split).drawCount → F128)) ×
      stage.extended.Data) :=
  {output | output.1.1.2 = split ∧ stage.remaining split output.1.1.1 output.2 ∧
    (stage.sparseShape split).SparseClaimsHold (stage.sparseInput split)
      (stage.sourcesForSparse (stage.sparseShape split) output.2) output.1.2}

/-- Retain the split and the earlier claims even when the prologue makes no draw. -/
def prologueOutput (result : SparseOutput stage.Stage (stage.sparseShape split).drawCount) :
    (stage.Stage × stage.Split) × (Fin (stage.sparseShape split).drawCount → F128) :=
  let count := (stage.sparseShape split).drawCount
  ((stageOf (Stage := stage.Stage) count result, split), drawsOf (Stage := stage.Stage) count result)

/-- The split has one value per catalogue piece. No list of claims is supplied
by the prover at this boundary.
`crates/binary-jolt-verifier/src/bitz/sparse.rs::SparsePrologue::verify` -/
def prologue :
    Choreo.OracleScript stage.Stage stage.extended
      ((stage.Stage × stage.Split) × (Fin (stage.sparseShape split).drawCount → F128))
      stage.extended (sparsePrologueProtocolSpec (stage.sparseShape split)) :=
  fun earlier =>
    (sparseDraw stage.Stage stage.extended (stage.sparseShape split).drawCount earlier).mapStmt
      (stage.prologueOutput split)

/-- Read the auxiliary partials after the comparison and decoder endpoints.
A one-level schedule has no such member.
`crates/binary-jolt-verifier/src/bitz/auxiliary/reduce.rs::AuxMember` -/
def pendingOpening {nativeShape : NativeShape} (batch : SparseBatch stage.extended)
    (output : HostOutput nativeShape batch.shapes) : Option (PendingAuxiliary stage.levels) :=
  let index := (sparseBlocks (stage.sparseShape split)).length
  if hMember : index < batch.shapes.length then
    let member : Fin batch.shapes.length := ⟨index, hMember⟩
    if hCount : (batch.shapes.get member).outputCount = 128 then
      some (pendingAuxiliary stage.levels (tailPoint stage.levels.payloadVariables output.1)
        fun low => output.2.2.2.1 member (Fin.cast hCount.symm low))
    else none
  else none

end IntegerStage

end BinaryJoltQed.Piop.Integer
