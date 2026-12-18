import BinaryJoltQed.Piop.Integer.Defs.Phases

/-!
# The sparse phase and the batches that close integer claims

The front supplies the decoder and auxiliary claims. The prologue turns these claims
and the record checks into the integer inputs of the outer batch. The router and
bytecode batches use the same host protocol with different members.

## Main definitions

* `SparseInputOfFront`, `SparseBatchExists` and `SparseInputOfPrologue` connect the stages.
* `IntegerHostComplete`, `IntegerHostRoundByRoundSound` and `IntegerHostKnowledgeSound`
  use the host's ledger, including the native rounds with an idle member.
* The replay statements cover the sparse phase, registration and record preparation.
  The shared rounds are in `Piop/Integer/HostedReplayStatements.lean`.

## Main results

The proofs are in `Piop/Integer/Proofs/Phases.lean`.
-/

namespace BinaryJoltQed.Piop.Integer

open Interactive Interaction OracleComp Hosted Records Bridge Verifier.Transcript

/-- **The front and the record checks supply the sparse input.** The routing fixes which
decoder piece and auxiliary level each claim refers to. Comparisons and sign extensions
are separate obligations because the prime equations alone do not imply them.
`crates/binary-jolt-verifier/src/bitz/sparse.rs::SparsePrologue::verify` -/
def SparseInputOfFront : Prop :=
  ∀ (stage : IntegerStage) (earlier : stage.Stage) (split : stage.Split)
    (data : stage.extended.Data) (shape : SparseShape) (input : PrologueInput shape),
    ((earlier, split), data) ∈ stage.outputLanguage →
    SparseRouting stage (stage.claims split) shape input →
    (∀ index block, shape.blocks[index]? = some block →
      ∀ position < 2 ^ block.logCapacity,
        SparseChecksHold block.opcode ((stage.sourcesForSparse shape data).records index position)) →
    shape.SparseRelationsHold input (stage.sourcesForSparse shape data)

/-- **The host can use the prologue's members with the stated degrees and message sizes.**
The auxiliary table needs enough variables for the 128 partials. An unsigned comparison
omits the sign, which its terminal ignores.
`crates/binary-jolt-verifier/src/bitz/sparse.rs::EndpointValues` -/
def SparseBatchExists : Prop :=
  ∀ (bundle : OracleBundle) (shape : SparseShape) (input : PrologueInput shape)
    (sources : bundle.Data → SparseSources shape) (draws : Fin shape.drawCount → F128),
    shape.WellFormed → ∃ batch : SparseBatch bundle, batch.Represents shape input sources draws

/-- **The prologue supplies all the host's integer claims and the separate sign checks.**
The native claims must hold because the outer Sum-check combines them with these members.
`crates/binary-jolt-verifier/src/verifier/outer.rs::verify_outer_stream` -/
def SparseInputOfPrologue : Prop :=
  ∀ {bundle : OracleBundle} {nativeShape : NativeShape} (native : NativePart bundle nativeShape)
    (shape : SparseShape) (input : PrologueInput shape) (sources : bundle.Data → SparseSources shape)
    (draws : Fin shape.drawCount → F128) (batch : SparseBatch bundle) (data : bundle.Data)
    (claims : Fin nativeShape.claimCount → F128), batch.Represents shape input sources draws →
    shape.SparseClaimsHold input (sources data) draws →
    (∀ claim, claims claim = Hosted.cubeSum (native.summand claim data)) →
    (Fin.append claims batch.claims, data) ∈ hostInputLanguage native batch.members ∧
      ∀ value ∈ shape.signExtensionClaims (sources data) draws, value = 0

/-- **Each integer terminal agrees with its summand at the host point.** No member defers
a claim within these batches. The slot prefix has its own residual protocol. -/
def IntegerMemberTermsAgree : Prop :=
  ∀ {bundle : OracleBundle} {shape : NativeShape} {shapes : List MemberShape}
    (native : NativePart bundle shape) (members : HostedMembers bundle shapes),
    IntegerMembers native members → MemberTermsAgree native members ∧ deferralCount shapes = 0

/-- **The integer batches are perfectly complete.** The native terminal must compute
its own summand because the host checks the combined value. -/
def IntegerHostComplete : Prop :=
  ∀ {bundle : OracleBundle} {shape : NativeShape} {shapes : List MemberShape}
    (native : NativePart bundle shape) (members : HostedMembers bundle shapes),
    NativeTermsAgree native → IntegerMembers native members →
    ∀ oracle : StatefulOracle unifSpec (challengeSpec oracleRoles (hostProtocolSpec shape shapes)),
      (Choreo.oracleReduction (hostProtocol native members)).completeness oracle
        {input | input.1 ∈ hostInputLanguage native members}
        {output | output.1 ∈ hostOutputLanguage native members} 0

/-- **Round-by-round soundness of the integer batches** uses the host's coefficient
and round errors, also when there are no gathers or just one record. -/
def IntegerHostRoundByRoundSound : Prop :=
  ∀ {bundle : OracleBundle} {shape : NativeShape} {shapes : List MemberShape}
    (native : NativePart bundle shape) (members : HostedMembers bundle shapes),
    NativeTermsAgree native → IntegerMembers native members →
    (Choreo.oracleVerifier (hostProtocol native members)).rbrSoundness
      (hostInputLanguage native members) (hostOutputLanguage native members)
      (hostRbrError shape shapes)

/-- **Knowledge soundness of the integer batches** has the same ledger. All the
witness data are in the oracles, including the auxiliary table when present. -/
def IntegerHostKnowledgeSound : Prop :=
  ∀ {bundle : OracleBundle} {shape : NativeShape} {shapes : List MemberShape}
    (native : NativePart bundle shape) (members : HostedMembers bundle shapes),
    NativeTermsAgree native → IntegerMembers native members →
    (Choreo.oracleVerifier (hostProtocol native members)).rbrKnowledgeSoundness
      (fun input (_ : Unit) => input ∈ hostInputLanguage native members)
      (fun _ _ output (_ : Unit) => output ∈ hostOutputLanguage native members)
      (hostRbrError shape shapes)

-- CHECK: crates/binary-jolt-verifier/src/bitz/sparse.rs::SparsePrologue::draw
-- makes no move when there are no sparse coordinates or auxiliary coefficients.
/-- **Sparse replay consumes exactly the prologue's draws.** The claims and oracles
pass through to the host even if there are no coordinates or coefficients.
`crates/binary-jolt-verifier/src/bitz/sparse.rs::SparsePrologue::verify` -/
def SparseReplayRefines : Prop :=
  ∀ (bundle : OracleBundle) (shape : SparseShape) (input : PrologueInput shape)
    (data : bundle.Data) (draws : Fin shape.drawCount → F128) (nonce : Option UInt64) (stream unused : List F128),
    (runSparse shape nonce).runReplay stream = .ok (draws, unused) →
    stream = List.ofFn draws ++ unused ∧
    (sparseDraw (PrologueInput shape) bundle shape.drawCount input).eval data
      (sparseTranscript shape.drawCount draws) = ([], updateOutput input shape.drawCount draws, data)

-- CHECK: crates/binary-jolt-verifier/src/bitz/bridge/coverage.rs::RegisteredCoverage::register
-- uses the registration of the committed bridge for the transcript.
/-- **Registration replay groups the same endpoint and membership claims by source.**
The membership coordinates precede all the coefficients.
`crates/binary-jolt-verifier/src/bitz/bridge/coverage.rs::RegisteredCoverage::register` -/
def CoverageReplayRefines : Prop :=
  ∀ {bundle : OracleBundle} (view : BridgeView bundle) (data : bundle.Data)
    (values : Fin view.registration.endpointCount → F128) (nonce : Option UInt64) (stream unused : List F128)
    (output : CoverageOutput view.logRecords view.sourceCount view.registration.endpointCount),
    (runCoverage view values nonce).runReplay stream = .ok (output, unused) →
    stream = List.ofFn output.membershipPoint ++ List.ofFn output.coefficients ++ unused ∧
    (coverageProtocol view values).eval data
      ⟨output.membershipPoint, output.coefficients, ⟨⟩⟩ = ([], output, data)

/-- **Preparation replay checks coverage and produces the same record and read claims.**
It consumes the pointer certificate draws before the column coefficients.
`crates/binary-jolt-verifier/src/bitz/bridge/coverage.rs::RegisteredCoverage::prepare` -/
def PreparationReplayRefines : Prop :=
  ∀ {bundle : OracleBundle} (view : BridgeView bundle) (data : bundle.Data)
    (certificate : PointerCertificateView view) (cyclePoint : Fin view.logT → F128)
    {readCount : ℕ} (input : RecordPreparationInput view.sourceCount readCount)
    (contribution : F128) (nonce : Option UInt64) (stream unused : List F128)
    (output : RecordPreparation view certificate readCount),
    (runPreparation view certificate input contribution nonce).runReplay stream = .ok (output, unused) →
    stream = List.ofFn output.pointerDraws ++ List.ofFn output.readCoefficients ++ unused ∧
    let evaluation := (prepareRecords view certificate cyclePoint readCount input).eval data
      ⟨contribution, Fin.append output.pointerDraws output.readCoefficients, ⟨⟩⟩
    (∀ check ∈ evaluation.1, check.holds = true) ∧ evaluation.2 = ((input, output), data)

/-- **With no M table, registration accepts exactly zero endpoints.** There are no
draws, so the knowledge error is zero. -/
def EmptyCoverageKnowledgeSound : Prop :=
  ∀ {bundle : OracleBundle} (endpointCount : ℕ),
    (Choreo.oracleVerifier (emptyCoverageProtocol (O := bundle) endpointCount)).rbrKnowledgeSoundness
        (fun _ (_ : Unit) => endpointCount = 0) (fun _ _ _ (_ : Unit) => True)
        (fun _ => 0)

/-- **With no M contribution the verifier still checks the other counts.** No
challenge or auxiliary witness is needed for this equality. -/
def EmptyPreparationKnowledgeSound : Prop :=
  ∀ {bundle : OracleBundle} {sourceCount readCount : ℕ},
    (Choreo.oracleVerifier (emptyRecordPreparation (O := bundle) (sourceCount := sourceCount)
      (readCount := readCount))).rbrKnowledgeSoundness
      (fun input (_ : Unit) => input.1.otherCounts = input.1.advice)
      (fun _ _ _ (_ : Unit) => True)
      (fun _ => 0)

/-- **Both empty checks preserve the stream and agree with their protocols.**
Registration rejects a stray endpoint. Preparation rejects an uncovered advice value.
`crates/binary-jolt-verifier/src/verifier/lanes.rs::RouterSession::read_cycles` -/
def EmptyBridgeReplayRefines : Prop :=
  ∀ (bundle : OracleBundle) (data : bundle.Data) {endpointCount sourceCount readCount : ℕ}
    (values : Fin endpointCount → F128) (input : RecordPreparationInput sourceCount readCount)
    (stream : List F128),
    let registration := (emptyCoverageProtocol (O := bundle) endpointCount values).eval data ⟨⟩
    let preparation := (emptyRecordPreparation (O := bundle) input).eval data ⟨⟩
    ((runEmptyCoverage endpointCount).runReplay stream = .ok ((), stream) ↔
      ∀ check ∈ registration.1, check.holds = true) ∧
    ((runEmptyPreparation input).runReplay stream = .ok ((), stream) ↔
      ∀ check ∈ preparation.1, check.holds = true) ∧
    registration.2 = ((), data) ∧ preparation.2 = ((), data)

/-- **Every split of the configured leaves has a sparse input.** Its decoder weights
come from the quotient and gap reads. Each auxiliary claim is translated by the offset
of its own table. The construction does not require the claimed values to be honest.
`crates/binary-jolt-verifier/src/bitz/front.rs::verify_arithmetic` -/
def SparseRoutingExists : Prop :=
  ∀ (stage : IntegerStage) (query : BitQuery stage.plan.system)
    (leaf : Fin (stage.levels.parentVars stage.levels.layerCount) → F128)
    (coefficients : Fin stage.levels.equationCount → F128)
    (splits : SplitValues stage.levels stage.sources),
    let claims := stage.catalogue.binding.claims stage.levels query.point leaf coefficients splits
    ∃ (shape : SparseShape) (input : PrologueInput shape), SparseRouting stage claims shape input

/-- **A native split has the same value after mapping it onto the bridge tiles.**
The bridge and the front must use the same live count and read the same primitive
bits at each live rank. The statement also gives the support condition of the gathers.
`crates/binary-jolt-verifier/src/bitz/bridge/coverage.rs::RegisteredCoverage::register` -/
def RegisteredLeafValue : Prop :=
  ∀ (stage : IntegerStage) (view : BridgeView stage.extended) (plan : CyclePlan view)
    (data : stage.extended.Data) (piece : Fin stage.sources.pieceCount)
    (weight : Fin (2 ^ stage.plan.system.logBits) → F128) (source : Fin view.sourceCount),
    let entry := stage.catalogue.entry piece
    let records := stage.plan.recordsOf (stage.witness data.1)
    entry.2.router = some (plan.source source) →
    view.live = (MOpcode.all.map stage.plan.layout.counts).sum →
    (∀ rank : Fin (2 ^ view.logRecords), rank.val < view.live →
      ∀ index, stage.plan.rankRecord rank = some (entry.1, index) →
      ∀ bit : Fin (2 ^ wordBits),
        (∃ column ∈ columnReads entry.1, (entry.2, bit.val) ∈ column) →
        view.virtualSource source data rank bit =
          bitValue (entry.2.read (records entry.1 index) entry.1.width bit.val)) →
    let mapped := registeredLeafWeight view stage piece weight
    WeightsOnLive view.live mapped ∧
      virtualClaim mapped (view.virtualSource source data) =
        ∑ bit, stage.catalogue.binding.weight weight piece bit * bitValue (stage.bits data.1 bit)

end BinaryJoltQed.Piop.Integer
