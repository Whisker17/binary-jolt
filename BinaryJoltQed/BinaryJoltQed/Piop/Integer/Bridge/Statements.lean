import BinaryJoltQed.Piop.Integer.Bridge.Defs.Configured
import BinaryJoltQed.Piop.Integer.Bridge.Defs.Composition
import BinaryJoltQed.Piop.Integer.Bridge.Defs.Reduction

/-!
# Statements about the BitZ bridge

The bridge closes the integer argument's weighted claims on virtual sources against the native
trace. Its pieces run in order: coverage registration after the first batch, the gather prefix
of `router.slots`, the cycle gather in `router.cycles`, record preparation, and the record member
of `memory.bytecode`. Each statement is a `Prop`; its proof is in
`BinaryJoltQed.Piop.Integer.Bridge.Proofs`.

Soundness is ArkLib's round-by-round soundness, and knowledge soundness is ArkLib's
round-by-round knowledge soundness, of the interactive protocol with uniform challenges. The
Fiat–Shamir transform, the hash sponge and grinding are outside these statements. The host
batches themselves are `Hosted.hostProtocol` and `Hosted.prefixProtocol`, whose general
statements are in `BinaryJoltQed.Piop.Hosted.Statements`; the statements here instantiate them
with the bridge's members and add what the bridge must prove about those members.

## Main definitions

The protocols and their languages are in `Defs`. Each proposition below states a proof obligation.

## Main results

* Coverage: `CoverageComplete`, `CoverageRoundByRoundSound`, `CoverageKnowledgeSound`, and
  without reserved M ranks `EmptyCoverageComplete`, `EmptyCoverageRoundByRoundSound` and
  `EmptyCoverageKnowledgeSound`.
* Prefix: `GatherClaimIdentity`, `GatherSummandsBounded`, `SlotsPrefixInputOfCoverage`,
  `SlotsPrefixComplete`, `SlotsPrefixRoundByRoundSound`, `SlotsPrefixKnowledgeSound`,
  `PrefixResidualIsPending`, `NoGatherPrefixRejects`, `RegisteredSlotsInputIff`,
  `RegisteredSlotsOutputIff` and `RegisteredSlotsRoundByRoundSound`.
* Cycle gather: `CycleGatherTermsAgree`, `CycleHostInputOfPending`,
  `CycleGatherEndsAtNativePoint`, `CycleHostComplete`, `CycleHostRoundByRoundSound`,
  `CycleHostKnowledgeSound` and `CycleHostCarriesPointers`.
* `PointerResidualDegrees`, `PointerIdentitiesIff`, `ActiveRowsOfBridge` and
  `IntegerRecordsOfBridge` connect the committed cells to the machine relation.
* Records: `RecordInputOfTrace`, `PrepareRecordsComplete`, `PrepareRecordsRoundByRoundSound`,
  `PrepareRecordsKnowledgeSound`, `EmptyRecordPreparationComplete`,
  `EmptyRecordPreparationRoundByRoundSound`, `EmptyRecordPreparationKnowledgeSound`,
  `PreparationDiscrepancyBound`, `RecordSummandBounded`, `RecordMemberTermsAgree`,
  `RecordHostInputOfPreparation`, `ZeroRoundRecordMemberScaledByEveryRound`.
* `BridgeColumnClaimIff`, `PointerClaimsIff`, `PreparedBytecodeInputIff` and
  `BytecodePointerClaimsIff` identify the claims sent to the final cycle reduction.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Integer.Bridge

open scoped ENNReal
open Interactive Interaction OracleComp Verifier.Transcript Piop.Hosted

/-! ### Coverage registration -/

/-- **Completeness of coverage registration**, ArkLib's completeness with error `0`, for every
challenge oracle: from true endpoint values and class membership (`coverageInputLanguage`), the
honest run is accepted with true gather values (`coverageOutputLanguage`). -/
def CoverageComplete : Prop :=
  ∀ {O : OracleBundle} (view : BridgeView O)
    (oracle : StatefulOracle unifSpec
      (challengeSpec oracleRoles (coverageProtocolSpec view.logRecords view.registration.endpointCount))),
    (Choreo.oracleReduction (coverageProtocol view)).completeness oracle
      {pair | pair.1 ∈ coverageInputLanguage view}
      {pair | pair.1 ∈ coverageOutputLanguage view} 0

/-- **Round-by-round soundness of coverage registration.** The verifier of `coverageProtocol`
with uniform challenges is round-by-round sound from `coverageInputLanguage` to
`coverageOutputLanguage` with the errors of `coverageRbrError`: $m/q$ for the membership point
and $1/q$ for the gather coefficients. Informally: if an endpoint value is false or a live
record fails class membership, some gather value is false except after a bad challenge. -/
def CoverageRoundByRoundSound : Prop :=
  ∀ {O : OracleBundle} (view : BridgeView O),
    (Choreo.oracleVerifier (coverageProtocol view)).rbrSoundness
      (coverageInputLanguage view) (coverageOutputLanguage view)
      (coverageRbrError view.logRecords view.registration.endpointCount)

/-- **Round-by-round knowledge soundness of coverage registration**, with the challenges and
errors of `CoverageRoundByRoundSound` and the languages as relations with an empty auxiliary
witness: the oracles are attached to every claim, so there is nothing left to extract. -/
def CoverageKnowledgeSound : Prop :=
  ∀ {O : OracleBundle} (view : BridgeView O),
    (Choreo.oracleVerifier (coverageProtocol view)).rbrKnowledgeSoundness
      (fun input (_ : Unit) => input ∈ coverageInputLanguage view)
      (fun _ _ output (_ : Unit) => output ∈ coverageOutputLanguage view)
      (coverageRbrError view.logRecords view.registration.endpointCount)

/-- Without reserved M ranks or native endpoints, the verifier accepts every run for
every challenge oracle.
`crates/binary-jolt-verifier/src/bitz/bridge/coverage.rs::RegisteredCoverage::register` -/
def EmptyCoverageComplete : Prop :=
  ∀ {O : OracleBundle}
    (oracle : StatefulOracle unifSpec (challengeSpec oracleRoles OracleProtocolSpec.done)),
    (Choreo.oracleReduction (emptyCoverageProtocol (O := O) 0)).completeness oracle
      Set.univ Set.univ 0

/-- **Without reserved M ranks, endpoints are rejected.** The verifier of `emptyCoverageProtocol`
is round-by-round sound with error `0` from the language "there is no endpoint" to every output:
with an endpoint, it rejects every run, as Rust rejects native endpoints without reserved M ranks.
`crates/binary-jolt-verifier/src/bitz/bridge/coverage.rs::RegisteredCoverage::register` -/
def EmptyCoverageRoundByRoundSound : Prop :=
  ∀ {O : OracleBundle} (endpointCount : ℕ),
    (Choreo.oracleVerifier (emptyCoverageProtocol (O := O) endpointCount)).rbrSoundness
      {_input | endpointCount = 0} Set.univ
      (fun _ => 0)

/-- With no table, knowledge soundness uses the same endpoint check and empty witnesses. -/
def EmptyCoverageKnowledgeSound : Prop :=
  ∀ {O : OracleBundle} (endpointCount : ℕ),
    (Choreo.oracleVerifier (emptyCoverageProtocol (O := O) endpointCount)).rbrKnowledgeSoundness
      (fun _ (_ : Unit) => endpointCount = 0) (fun _ _ _ (_ : Unit) => True)
      (fun _ => 0)

/-! ### The gather prefix of `router.slots` -/

/-- **The prefix gather polynomial sums to the gather claim.** If the virtual sources agree with
the trace and the gather weight vanishes off the live records, the prefix gather polynomial of
a source sums over the word-bit cube to the source's weighted virtual claim:
$\sum_{b, t} W_j(b, t) \, S_j(b, t) = \sum_{i, b} \Omega_j(i, b) \, V_j(i, b)$
(`docs/book/src/protocol/bitz.md`). -/
def GatherClaimIdentity : Prop :=
  ∀ {O : OracleBundle} (view : BridgeView O)
    (gatherWeights : Fin view.sourceCount → Fin (2 ^ view.logRecords) → Fin (2 ^ wordBits) → F128)
    (source : Fin view.sourceCount) (data : O.Data),
    VirtualAgreesWithTrace view data → WeightsOnLive view.live (gatherWeights source) →
      cubeSum (prefixGatherSummand view gatherWeights source data) =
        virtualClaim (gatherWeights source) (view.virtualSource source data)

/-- **The degree caps of the gather members are never taken**: every prefix gather polynomial
and every cycle gather polynomial has degree at most two in each variable, so the members'
summands are these polynomials (`boundedPolynomial`). -/
def GatherSummandsBounded : Prop :=
  ∀ {O : OracleBundle} (view : BridgeView O)
    (gatherWeights : Fin view.sourceCount → Fin (2 ^ view.logRecords) → Fin (2 ^ wordBits) → F128)
    (data : O.Data),
    (∀ source coordinate,
      (prefixGatherSummand view gatherWeights source data).degreeOf coordinate ≤ 2) ∧
    ∀ (pending : PendingCycleClaim view.sourceCount) coordinate,
      (cycleGatherSummand view gatherWeights pending data).degreeOf coordinate ≤ 2

-- CHECK: The bridge statements now range over the schedules Hosted accepts. Native windows
-- must be nonempty and all round degrees positive. A member can still have zero rounds.
/-- **True gather values are true prefix inputs.** If the virtual sources agree with the trace,
every endpoint weight vanishes off the live records, the gather values of coverage registration
are true, and the native claims of `router.slots` are true, then the native claims followed by
the gather values are true input claims of the prefix with the gather members. -/
def SlotsPrefixInputOfCoverage : Prop :=
  ∀ {O : OracleBundle} {shape : NativeShape} (native : NativePart O shape) (view : BridgeView O)
    (output : CoverageOutput view.logRecords view.sourceCount view.registration.endpointCount)
    (data : O.Data) (nativeClaims : Fin shape.claimCount → F128),
    VirtualAgreesWithTrace view data →
    (∀ endpoint, WeightsOnLive view.live (view.registration.endpointWeight endpoint)) →
    (output, data) ∈ coverageOutputLanguage view →
    (∀ claim, nativeClaims claim = cubeSum (native.summand claim data)) →
    (slotsPrefixInput shape view.sourceCount nativeClaims output.gatherValues, data) ∈
      hostInputLanguage native
        (gatherMembers view
          (gatherWeight view.registration view.live output.membershipPoint output.coefficients))

/-- Registration projects to the prefix without losing a false claim. The admitted tiles
make every gather vanish outside the live prefix. The pullback uses the same committed
indicators even if their one-hot checks have yet to run. -/
def RegisteredSlotsInputIff : Prop :=
  ∀ {O : OracleBundle} {shape : NativeShape} (native : NativePart O shape) (view : BridgeView O)
    (input : RegisteredSlots view shape) (data : O.Data),
    VirtualAgreesWithTrace view data ∧
    (∀ source, WeightsOnLive view.live (input.weights source)) ∧
    ((input.projectInput, data) ∈ hostInputLanguage native (gatherMembers view input.weights) ↔
      (input.coverage, data) ∈ coverageOutputLanguage view ∧
      ∀ claim, input.nativeClaims claim = cubeSum (native.summand claim data))

/-- The updated record keeps the native openings and the native exit obligation alongside
the pending cycle sum. Requiring all three preserves falsity in either part of the prefix.
`crates/binary-jolt-verifier/src/bitz/bridge/slots/stream.rs::verify_stream` -/
def RegisteredSlotsOutputIff : Prop :=
  ∀ {O : OracleBundle} {shape : NativeShape} (native : NativePart O shape) (view : BridgeView O)
    (input : RegisteredSlots view shape) (output : PrefixOutput shape (gatherShapes view.sourceCount))
    (data : O.Data),
    wordBits < shape.rounds →
    let updated := input.updateOutput output
    (output, data) ∈ prefixOutputLanguage native (gatherMembers view input.weights) wordBits ↔
      updated.2.1.2.2.1 = native.values data output.1 ∧
      updated.2.1.2.2.2.1 = cubeSum (prefixTailPolynomial native (gatherShapes view.sourceCount)
        wordBits output.2.1 updated.2.2.bitPoint data) ∧
      (updated.2.2, data) ∈ pendingLanguage view input.weights

-- CHECK: Hosted now includes the native exit value in the prefix output. A true prefix
-- output also requires that value to equal the sum of the native continuation.
/-- **Completeness of the gather prefix**, ArkLib's completeness with error `0`, for every
challenge oracle, when there is a gather, the six word-bit rounds lie strictly inside the native
window and the native terms are the native summands. From true input claims, the honest run
is accepted with true native values, a true exit value and a true residual
(`Hosted.prefixOutputLanguage`). -/
def SlotsPrefixComplete : Prop :=
  ∀ {O : OracleBundle} {shape : NativeShape} (native : NativePart O shape) (view : BridgeView O)
    (gatherWeights : Fin view.sourceCount → Fin (2 ^ view.logRecords) → Fin (2 ^ wordBits) → F128),
    0 < view.sourceCount → wordBits < shape.rounds →
    NativeTermsAgree native →
    ∀ oracle : StatefulOracle unifSpec (challengeSpec oracleRoles
        (prefixProtocolSpec shape (gatherShapes view.sourceCount) wordBits)),
      (Choreo.oracleReduction (slotsPrefixProtocol native view gatherWeights)).completeness
        oracle
        {pair | pair.1 ∈ hostInputLanguage native (gatherMembers view gatherWeights)}
        {pair | pair.1 ∈ prefixOutputLanguage native (gatherMembers view gatherWeights) wordBits}
        0

/-- **Round-by-round soundness of the gather prefix.** The verifier of `slotsPrefixProtocol`
with uniform challenges is round-by-round sound from `Hosted.hostInputLanguage` to
`Hosted.prefixOutputLanguage` with the errors of `Hosted.prefixRbrError`: $1/q$ for the
coefficients, the round degree over $q$ for each round. Whatever exit value
$c_{\mathrm{native}}$ the prover sends, a false input claim leaves a false native value,
exit value or residual except after a bad challenge. -/
def SlotsPrefixRoundByRoundSound : Prop :=
  ∀ {O : OracleBundle} {shape : NativeShape} (native : NativePart O shape) (view : BridgeView O)
    (gatherWeights : Fin view.sourceCount → Fin (2 ^ view.logRecords) → Fin (2 ^ wordBits) → F128),
    NativeTermsAgree native →
    letI := Choreo.HasUniformChallenges.sampleableOracle
      (prefixProtocolSpec shape (gatherShapes view.sourceCount) wordBits)
    (Choreo.oracleVerifier (slotsPrefixProtocol native view gatherWeights)).rbrSoundness
      (hostInputLanguage native (gatherMembers view gatherWeights))
      (prefixOutputLanguage native (gatherMembers view gatherWeights) wordBits)
      (prefixRbrError shape (gatherShapes view.sourceCount) wordBits)

/-- **Round-by-round knowledge soundness of the gather prefix**, with the challenges and errors
of `SlotsPrefixRoundByRoundSound` and the languages as relations with an empty auxiliary
witness. -/
def SlotsPrefixKnowledgeSound : Prop :=
  ∀ {O : OracleBundle} {shape : NativeShape} (native : NativePart O shape) (view : BridgeView O)
    (gatherWeights : Fin view.sourceCount → Fin (2 ^ view.logRecords) → Fin (2 ^ wordBits) → F128),
    NativeTermsAgree native →
    letI := Choreo.HasUniformChallenges.sampleableOracle
      (prefixProtocolSpec shape (gatherShapes view.sourceCount) wordBits)
    (Choreo.oracleVerifier (slotsPrefixProtocol native view gatherWeights)).rbrKnowledgeSoundness
      (fun input (_ : Unit) => input ∈ hostInputLanguage native (gatherMembers view gatherWeights))
      (fun _ _ output (_ : Unit) =>
        output ∈ prefixOutputLanguage native (gatherMembers view gatherWeights) wordBits)
      (prefixRbrError shape (gatherShapes view.sourceCount) wordBits)

-- CHECK: `crates/binary-jolt-verifier/src/bitz/bridge/slots/stream.rs::verify_stream`
-- The native folds use the trace on sheet zero of the bridge commitment.
/-- After the continuation rounds the cycle router needs only the native folds and
the pending gather. A false exit must already fail the continuation or leave a false
fold, except after a bad draw. The routing identities tie the lane claims and the final
check to the configured native summand. Registration fixes the weights of both members.
`crates/binary-jolt-verifier/src/bitz/bridge/slots/stream.rs::verify_stream` -/
def RegisteredSlotsRoundByRoundSound : Prop :=
  open Router in
  ∀ {O : OracleBundle} (view : BridgeView O)
    (routing : Slots.NativeRouting ⟨view.logT⟩ (bitsOracle view.admitted))
    (coverage : CoverageOutput view.logRecords view.sourceCount view.registration.endpointCount),
    routing.SumsToClaim → routing.FinalValueMatches →
    let weights := gatherWeight view.registration view.live coverage.membershipPoint
      coverage.coefficients
    letI : Choreo.HasUniformChallenges (Slots.prefixedProtocolSpecParts
        (gatherShapes view.sourceCount)) :=
      @Choreo.HasUniformChallenges.append _ _ inferInstance fun _ =>
        @Choreo.HasUniformChallenges.append _ _ inferInstance fun _ => inferInstance
    (Choreo.oracleVerifier (registeredSlots view routing coverage)).rbrSoundness
      (protocol := Slots.prefixedProtocolSpecParts (gatherShapes view.sourceCount))
      {input | (input.1, view.trace input.2) ∈ Slots.inputLanguage routing ∧
        (coverage, input.2) ∈ coverageOutputLanguage view}
      {output | output.1.result.2.2.1 =
          Slots.nativeValues routing output.1.input (view.trace output.2) output.1.result.1 ∧
        (output.1.pending, output.2) ∈ pendingLanguage view weights}
      (Slots.prefixedRoundError (gatherShapes view.sourceCount))

/-- **The residual of a true prefix output is a true pending claim.** If the prefix's output is
true, the pending claim it leaves (`pendingOfPrefix`: the word-bit point, the members'
coefficients and the residual) is true: the residual is
$\sum_j \alpha_j G_j(r_{\mathrm{bit}})$, the sum of the cycle gather polynomial over the cycle
cube. This is the interface between `router.slots` and `router.cycles`.
`crates/binary-jolt-verifier/src/bitz/bridge/slots/stream.rs::verify_stream` -/
def PrefixResidualIsPending : Prop :=
  ∀ {O : OracleBundle} {shape : NativeShape} (native : NativePart O shape) (view : BridgeView O)
    (gatherWeights : Fin view.sourceCount → Fin (2 ^ view.logRecords) → Fin (2 ^ wordBits) → F128)
    (output : PrefixOutput shape (gatherShapes view.sourceCount)) (data : O.Data),
    wordBits < shape.rounds →
    (output, data) ∈ prefixOutputLanguage native (gatherMembers view gatherWeights) wordBits →
      (pendingOfPrefix shape view.sourceCount output, data) ∈
        pendingLanguage view gatherWeights

-- CHECK: Hosted allows an empty member list at any interior exit. Rejection now concerns
-- exit zero, the exit that Rust derives from the empty list.
/-- **Without a gather, the prefix is rejected.** With no member, `PrefixExit::new` sets the
exit to zero. The verifier then fails a check on every input, oracle data and transcript.
Rust runs `router.slots` as a plain native batch (`Hosted.hostProtocol` with
no member) and leaves no pending claim, so `router.cycles` hosts no cycle gather
(`cycleGatherMembers` of `none`).
`crates/binary-jolt-verifier/src/stages/hosted/prefix.rs::PrefixExit::new`,
`crates/binary-jolt-verifier/src/bitz/bridge/slots/stream.rs::verify_stream` -/
def NoGatherPrefixRejects : Prop :=
  ∀ {O : OracleBundle} {shape : NativeShape} (native : NativePart O shape)
    (claims : Fin shape.claimCount → F128)
    (data : O.Data) (transcript : OracleTranscript (prefixProtocolSpec shape [] 0)),
    ((prefixProtocol native noMembers 0 claims).eval data transcript).1.all
      Choreo.VerifierCheck.holds = false

/-! ### The cycle gather in `router.cycles` -/

/-- **The cycle gather's terminal is its summand.** At every point, the expected final claim of
the cycle gather from its true outputs and the native openings is its summand. The read
plan and the native opening order must agree with the registration so that the member
satisfies `Hosted.MemberTermsAgree`. -/
def CycleGatherTermsAgree : Prop :=
  ∀ {O : OracleBundle} (view : BridgeView O)
    (gatherWeights : Fin view.sourceCount → Fin (2 ^ view.logRecords) → Fin (2 ^ wordBits) → F128)
    (pending : PendingCycleClaim view.sourceCount) {readCount : ℕ}
    (reads : Fin readCount → BridgeRead),
    ∀ {shape : NativeShape} (native : NativePart O shape),
      CycleNativeInterface native view pending reads →
      MemberTermsAgree native (singleMember (cycleGatherMember view gatherWeights pending reads))

/-- **A true pending claim is a true cycle gather input.** If the pending claim is true and the
native claims of `router.cycles` are true, the native claims followed by the residual are true
input claims of the host with the cycle gather. -/
def CycleHostInputOfPending : Prop :=
  ∀ {O : OracleBundle} {shape : NativeShape} (native : NativePart O shape) (view : BridgeView O)
    (gatherWeights : Fin view.sourceCount → Fin (2 ^ view.logRecords) → Fin (2 ^ wordBits) → F128)
    (pending : PendingCycleClaim view.sourceCount) {readCount : ℕ}
    (reads : Fin readCount → BridgeRead) (data : O.Data)
    (nativeClaims : Fin shape.claimCount → F128),
    (pending, data) ∈ pendingLanguage view gatherWeights →
    (∀ claim, nativeClaims claim = cubeSum (native.summand claim data)) →
    (Fin.append nativeClaims ![pending.residual], data) ∈
      hostInputLanguage native (cycleGatherMembers view gatherWeights (some pending) reads)

/-- **The cycle gather ends at the native cycle point.** When the native window of
`router.cycles` has $\log T$ rounds, the cycle gather's point is the native point $r_3$ at which
its source values and reads are taken, as Rust checks before record preparation.
`crates/binary-jolt-verifier/src/bitz/bridge/coverage.rs::RegisteredCoverage::prepare` -/
def CycleGatherEndsAtNativePoint : Prop :=
  ∀ {O : OracleBundle} (shape : NativeShape) (view : BridgeView O) (readCount : ℕ)
    (hRounds : shape.rounds = view.logT)
    (point : Fin (hostRounds shape [cycleGatherShape view readCount]) → F128)
    (coordinate : Fin view.logT),
    tailPoint view.logT point coordinate =
      tailPoint shape.rounds point (Fin.cast hRounds.symm coordinate)

/-- **Completeness of `router.cycles` with the cycle gather**, ArkLib's completeness with error
`0`, for every challenge oracle, when the native terms are the native summands and the
router opens the sources at the shared points in read-plan order. From true
input claims, the honest run is accepted with true native values
and true member outputs, the pushed weights and reads at $(r_{\mathrm{bit}}, r_3)$
(`Hosted.hostOutputLanguage`). -/
def CycleHostComplete : Prop :=
  ∀ {O : OracleBundle} {shape : NativeShape} (native : NativePart O shape) (view : BridgeView O)
    (gatherWeights : Fin view.sourceCount → Fin (2 ^ view.logRecords) → Fin (2 ^ wordBits) → F128)
    (pending : PendingCycleClaim view.sourceCount) {readCount : ℕ}
    (reads : Fin readCount → BridgeRead),
    NativeTermsAgree native → CycleNativeInterface native view pending reads →
    let members := cycleGatherMembers view gatherWeights (some pending) reads
    ∀ oracle : StatefulOracle unifSpec (challengeSpec oracleRoles
        (hostProtocolSpec shape [cycleGatherShape view readCount])),
      (Choreo.oracleReduction (hostProtocol native members)).completeness oracle
        {pair | pair.1 ∈ hostInputLanguage native members}
        {pair | pair.1 ∈ hostOutputLanguage native members} 0

/-- **Round-by-round soundness of `router.cycles` with the cycle gather**, from
`Hosted.hostInputLanguage` to `Hosted.hostOutputLanguage` with uniform challenges and the errors
of `Hosted.hostRbrError`. -/
def CycleHostRoundByRoundSound : Prop :=
  ∀ {O : OracleBundle} {shape : NativeShape} (native : NativePart O shape) (view : BridgeView O)
    (gatherWeights : Fin view.sourceCount → Fin (2 ^ view.logRecords) → Fin (2 ^ wordBits) → F128)
    (pending : PendingCycleClaim view.sourceCount) {readCount : ℕ}
    (reads : Fin readCount → BridgeRead),
    NativeTermsAgree native → CycleNativeInterface native view pending reads →
    let members := cycleGatherMembers view gatherWeights (some pending) reads
    (Choreo.oracleVerifier (hostProtocol native members)).rbrSoundness
      (hostInputLanguage native members)
      (hostOutputLanguage native members)
      (hostRbrError shape [cycleGatherShape view readCount])

/-- **Round-by-round knowledge soundness of `router.cycles` with the cycle gather**, with the
challenges and errors of `CycleHostRoundByRoundSound` and the languages as relations with an
empty auxiliary witness. -/
def CycleHostKnowledgeSound : Prop :=
  ∀ {O : OracleBundle} {shape : NativeShape} (native : NativePart O shape) (view : BridgeView O)
    (gatherWeights : Fin view.sourceCount → Fin (2 ^ view.logRecords) → Fin (2 ^ wordBits) → F128)
    (pending : PendingCycleClaim view.sourceCount) {readCount : ℕ}
    (reads : Fin readCount → BridgeRead),
    NativeTermsAgree native → CycleNativeInterface native view pending reads →
    let members := cycleGatherMembers view gatherWeights (some pending) reads
    (Choreo.oracleVerifier (hostProtocol native members)).rbrKnowledgeSoundness
      (fun input (_ : Unit) => input ∈ hostInputLanguage native members)
      (fun _ _ output (_ : Unit) => output ∈ hostOutputLanguage native members)
      (hostRbrError shape [cycleGatherShape view readCount])

/-! ### Record preparation and the record member -/

/-- Every direct digit product is the extension of its Boolean pointer indicator.
The mirror polynomial has individual degree at most two in the cycle coordinates and
is linear in the mirror and padding draws, including the last read.
`crates/binary-jolt-verifier/src/stages/link/pointer.rs::MirrorCertificate::residual` -/
def PointerResidualDegrees : Prop :=
  ∀ {O : OracleBundle} (view : BridgeView O) (certificate : PointerCertificateView view)
    (data : O.Data),
    (∀ point, DigitsMatchPointer certificate data point) ∧
    ∀ record,
      (∀ mirror, ∃ polynomial : MvPolynomial (Fin view.logT) F128,
        (∀ coordinate, polynomial.degreeOf coordinate ≤ 2) ∧
        ∀ point, MvPolynomial.eval point polynomial =
          pointerResidual certificate data point mirror record) ∧
      ∀ point, ∃ coefficients : Fin certificate.mirrorCount → F128,
        ∀ mirror, pointerResidual certificate data point mirror record =
          ∑ draw, coefficients draw * mirror draw

/-- The mirror and padding identities as polynomials characterize one-hot digits with
zero padding. The count identity at every point characterizes per-cycle parity. A single
evaluation at the verifier's point would not suffice for either implication. -/
def PointerIdentitiesIff : Prop :=
  ∀ {O : OracleBundle} (view : BridgeView O) (certificate : PointerCertificateView view)
    (data : O.Data),
    ((∀ point, PointerCertified certificate data point) ↔ view.pointer.OneHot view.live data) ∧
    ((∀ point, (∑ record : Fin (2 ^ view.logRecords),
        if record.val < view.live then digitProduct certificate data point record else 0) +
          multilinearAt point (view.otherCountTable data) =
          multilinearAt point (view.adviceTable data)) ↔ ParityCoverage view data)

/-- Every active advice row has a live record. Every such record names the correct
opcode and reads that cycle's native operands. The bytecode argument must identify a
single fetched row before packing its Boolean immediate determines the mode. -/
def ActiveRowsOfBridge : Prop :=
  ∀ {O : OracleBundle} (view : BridgeView O) (data : O.Data),
    BytecodeSelected view data → view.pointer.OneHot view.live data → ParityCoverage view data →
    MembershipHolds view data →
    ActiveRowsCovered view data ∧ PointedRowsAgree view data

/-- The live integer checks give the configured machine's integer-record entry.
The arithmetic argument must establish its class checks on the virtual words of each
live tile. The router and bytecode checks then identify the actual operation and its
source and destination words. Parity suffices even if several records name one cycle. -/
def IntegerRecordsOfBridge : Prop :=
  ∀ {O : OracleBundle} (view : BridgeView O) (data : O.Data),
    BytecodeSelected view data → view.pointer.OneHot view.live data → ParityCoverage view data →
    MembershipHolds view data →
    (∀ (slot : Fin (2 ^ view.logRecords)) opcode localIndex, slot.val < view.live →
      view.registration.placement.recordAt slot = some (opcode, localIndex) →
      ∃ record : Records.MRecord, Records.MRecordChecks opcode record ∧
        record.rs1 = view.recordWord .rs1 data slot ∧
        record.rs2 = view.recordWord .rs2 data slot ∧
        record.rd = view.recordWord .rdOut data slot) →
    Constraints.Run.IntegerRecordsHold view.bytecode.configuration view.admitted.widths
      (fieldTable (view.trace data)) (view.straddles data) view.bytecode.pub

/-- The configured router binds both pointer identities and coverage to its own cycle
point. At each draw the extra identities have degree at most two, within the router's
quintic bound. The native output must retain the sampled point. The link phase must
reduce the family claims, or those claims must already hold if there is no link phase.
The predicate `carried` keeps any other obligations on the shared slot point. -/
def CycleHostCarriesPointers : Prop :=
  open Router.Cycles in
  ∀ {O : OracleBundle} (host : CycleHost O) (certificate : PointerCertificateView host.view)
    (linkError : ℝ≥0∞) (carried : (Fin 17 → F128) → O.Data → Prop),
    host.configured.OutputContract →
    (host.batch.withHosted host.view.admitted none).TerminalAgrees →
    LinkPhaseSound linkError host.phase host.configured none →
    (host.phase = none → ∀ statement data, host.native.familyHolds statement data) →
    let batch := host.batch.withHosted host.view.admitted none
    (Choreo.oracleVerifier host.run).rbrSoundness
      {input | input ∈ configuredInputLanguage host.phase host.configured none ∧
        carried (host.native.view input.1).slotPoint input.2 ∧
        host.view.pointer.OneHot host.view.live input.2 ∧ ParityCoverage host.view input.2}
      {output | output ∈ configuredOutputLanguage host.configured none ∧
        carried (host.batch.outputSlotPoint output.1) output.2 ∧
        host.residualsAt certificate output.1.1 output.2}
      (configuredRoundError host.view.logT linkError host.phase batch.count batch.Opening)

/-- **The trace facts give a true record preparation input.** The cycle-level facts
(`recordTraceLanguage`: true pushed weights and reads, true advice values, the coverage identity
at every cycle, one-hot digits with zero padding) imply the input language of
record preparation: each pushed weight is its record sum over the digit products, and the
coverage identity holds at $r_3$ with the live digit products. -/
def RecordInputOfTrace : Prop :=
  ∀ {O : OracleBundle} (view : BridgeView O) (certificate : PointerCertificateView view)
    (gatherWeights : Fin view.sourceCount → Fin (2 ^ view.logRecords) → Fin (2 ^ wordBits) → F128)
    (bitPoint : Fin wordBits → F128) (cyclePoint : Fin view.logT → F128) {readCount : ℕ}
    (reads : Fin readCount → BridgeRead),
    recordTraceLanguage view gatherWeights bitPoint cyclePoint reads ⊆
      recordPreparationInputLanguage view certificate gatherWeights bitPoint cyclePoint reads

/-- **Completeness of record preparation**, ArkLib's completeness with error `0`, for every
challenge oracle: from a true input (`recordPreparationInputLanguage`), the honest run passes the
advice coverage check, and the record member's input claim and the folded column claim are true
(`recordPreparationOutputLanguage`). -/
def PrepareRecordsComplete : Prop :=
  ∀ {O : OracleBundle} (view : BridgeView O) (certificate : PointerCertificateView view)
    (gatherWeights : Fin view.sourceCount → Fin (2 ^ view.logRecords) → Fin (2 ^ wordBits) → F128)
    (bitPoint : Fin wordBits → F128) (cyclePoint : Fin view.logT → F128) {readCount : ℕ}
    (reads : Fin readCount → BridgeRead)
    (oracle : StatefulOracle unifSpec
      (challengeSpec oracleRoles (recordPreparationProtocolSpec view certificate readCount))),
    (Choreo.oracleReduction (prepareRecords view certificate cyclePoint readCount)).completeness
      oracle
      {pair | pair.1 ∈
        recordPreparationInputLanguage view certificate gatherWeights bitPoint cyclePoint reads}
      {pair | pair.1 ∈
        recordPreparationOutputLanguage view certificate gatherWeights bitPoint cyclePoint reads}
      0

/-- A false preparation input that passes the deterministic check leaves a nonzero
polynomial in the single shared draw. The record discrepancy has degree at most $m+1$
because the equality weight multiplies a linear mirror residual. The column discrepancy
is linear. At least one must be nonzero, even when there are no column reads. -/
def PreparationDiscrepancyBound : Prop :=
  ∀ {O : OracleBundle} (view : BridgeView O) (certificate : PointerCertificateView view)
    (weights : Fin view.sourceCount → Fin (2 ^ view.logRecords) → Fin (2 ^ wordBits) → F128)
    (bitPoint : Fin wordBits → F128) (cyclePoint : Fin view.logT → F128) {readCount : ℕ}
    (reads : Fin readCount → BridgeRead) (input : RecordPreparationInput view.sourceCount readCount)
    (data : O.Data) (contribution : F128),
    contribution + input.otherCounts = input.advice →
    (input, data) ∉ recordPreparationInputLanguage view certificate weights bitPoint cyclePoint reads →
    ∃ recordError readError :
        MvPolynomial (Fin (pointerDrawCount view certificate + readCount)) F128,
      recordError.totalDegree ≤ view.logRecords + 1 ∧ readError.totalDegree ≤ 1 ∧
      (recordError ≠ 0 ∨ readError ≠ 0) ∧
      ∀ draws,
        let pointer := draws ∘ Fin.castAdd readCount
        let columns := draws ∘ Fin.natAdd (pointerDrawCount view certificate)
        MvPolynomial.eval draws recordError =
          recordInputClaim pointer input.pushed contribution -
            cubeSum (recordSummand view certificate weights bitPoint cyclePoint pointer data) ∧
        MvPolynomial.eval draws readError = columnValue columns input.reads -
          ∑ read, columns read * readValue view data bitPoint cyclePoint (reads read)

/-- **Round-by-round soundness of record preparation.** The verifier of `prepareRecords` with
uniform challenges is round-by-round sound from `recordPreparationInputLanguage` to
`recordPreparationOutputLanguage` with error $(m + 3)/q$ for the single shared draw.
The deterministic check fixes the contribution given the supplied router values. The randomized
record claim tests its agreement with the live digit mass. The native and port opening claims
in `CycleHost.OpeningsAgree` authenticate the supplied values at the router point. -/
def PrepareRecordsRoundByRoundSound : Prop :=
  ∀ {O : OracleBundle} (view : BridgeView O) (certificate : PointerCertificateView view)
    (gatherWeights : Fin view.sourceCount → Fin (2 ^ view.logRecords) → Fin (2 ^ wordBits) → F128)
    (bitPoint : Fin wordBits → F128) (cyclePoint : Fin view.logT → F128) {readCount : ℕ}
    (reads : Fin readCount → BridgeRead),
    (Choreo.oracleVerifier (prepareRecords view certificate cyclePoint readCount)).rbrSoundness
      (recordPreparationInputLanguage view certificate gatherWeights bitPoint cyclePoint reads)
      (recordPreparationOutputLanguage view certificate gatherWeights bitPoint cyclePoint reads)
      (recordPreparationRbrError view certificate readCount)

/-- **Round-by-round knowledge soundness of record preparation**, with the challenges and errors
of `PrepareRecordsRoundByRoundSound` and the languages as relations with an empty auxiliary
witness. -/
def PrepareRecordsKnowledgeSound : Prop :=
  ∀ {O : OracleBundle} (view : BridgeView O) (certificate : PointerCertificateView view)
    (gatherWeights : Fin view.sourceCount → Fin (2 ^ view.logRecords) → Fin (2 ^ wordBits) → F128)
    (bitPoint : Fin wordBits → F128) (cyclePoint : Fin view.logT → F128) {readCount : ℕ}
    (reads : Fin readCount → BridgeRead),
    (Choreo.oracleVerifier
        (prepareRecords view certificate cyclePoint readCount)).rbrKnowledgeSoundness
      (fun input (_ : Unit) => input ∈
        recordPreparationInputLanguage view certificate gatherWeights bitPoint cyclePoint reads)
      (fun _ _ output (_ : Unit) => output ∈
        recordPreparationOutputLanguage view certificate gatherWeights bitPoint cyclePoint reads)
      (recordPreparationRbrError view certificate readCount)

/-- Without reserved M ranks, the verifier accepts for every challenge oracle when
the other advice families' counts at $r_3$ equal $\mathrm{Advice}(r_3)$.
`crates/binary-jolt-verifier/src/verifier/lanes.rs::RouterSession::read_cycles` -/
def EmptyRecordPreparationComplete : Prop :=
  ∀ {O : OracleBundle} {sourceCount readCount : ℕ}
    (oracle : StatefulOracle unifSpec (challengeSpec oracleRoles OracleProtocolSpec.done)),
    (Choreo.oracleReduction
        (emptyRecordPreparation (O := O) (sourceCount := sourceCount)
          (readCount := readCount))).completeness oracle
      {pair | pair.1.1.otherCounts = pair.1.1.advice} Set.univ 0

/-- **Without reserved M ranks, the advice coverage check still runs.** The verifier of
`emptyRecordPreparation` is round-by-round sound with error `0` from the coverage identity at
$r_3$ with $\mathrm{count}_M = 0$ to every output: when the other counts differ from
$\mathrm{Advice}(r_3)$, it rejects every run, including when the integer census is empty.
`crates/binary-jolt-verifier/src/verifier/lanes.rs::RouterSession::read_cycles` -/
def EmptyRecordPreparationRoundByRoundSound : Prop :=
  ∀ {O : OracleBundle} {sourceCount readCount : ℕ},
    (Choreo.oracleVerifier
        (emptyRecordPreparation (O := O) (sourceCount := sourceCount)
          (readCount := readCount))).rbrSoundness
      {input | input.1.otherCounts = input.1.advice} Set.univ
      (fun _ => 0)

/-- The zero-contribution check is knowledge sound with empty witnesses and no draws. -/
def EmptyRecordPreparationKnowledgeSound : Prop :=
  ∀ {O : OracleBundle} {sourceCount readCount : ℕ},
    (Choreo.oracleVerifier
        (emptyRecordPreparation (O := O) (sourceCount := sourceCount)
          (readCount := readCount))).rbrKnowledgeSoundness
      (fun input (_ : Unit) => input.1.otherCounts = input.1.advice)
      (fun _ _ _ (_ : Unit) => True)
      (fun _ => 0)

/-- **The degree cap of the record member is never taken**: the record summand has degree at
most $\max(d + 1, 3)$ in each record variable. -/
def RecordSummandBounded : Prop :=
  ∀ {O : OracleBundle} (view : BridgeView O) (certificate : PointerCertificateView view)
    (gatherWeights : Fin view.sourceCount → Fin (2 ^ view.logRecords) → Fin (2 ^ wordBits) → F128)
    (bitPoint : Fin wordBits → F128) (cyclePoint : Fin view.logT → F128)
    (draws : Fin (pointerDrawCount view certificate) → F128) (data : O.Data)
    (coordinate : Fin view.logRecords),
    (recordSummand view certificate gatherWeights bitPoint cyclePoint draws data).degreeOf
      coordinate ≤ max (certificate.digitCount + 1) 3

/-- **The record member's terminal is its summand.** At every record point, Rust's expected
final claim from the true certificate reads is the record summand at that point, so the member
satisfies `Hosted.MemberTermsAgree`.
`crates/binary-jolt-verifier/src/bitz/bridge/coverage.rs::RecordCheck` -/
def RecordMemberTermsAgree : Prop :=
  ∀ {O : OracleBundle} (view : BridgeView O) (certificate : PointerCertificateView view)
    (gatherWeights : Fin view.sourceCount → Fin (2 ^ view.logRecords) → Fin (2 ^ wordBits) → F128)
    (bitPoint : Fin wordBits → F128) (cyclePoint : Fin view.logT → F128)
    (draws : Fin (pointerDrawCount view certificate) → F128),
    ∀ {shape : NativeShape} (native : NativePart O shape),
      MemberTermsAgree native
        (singleMember (recordMember view certificate gatherWeights bitPoint cyclePoint draws))

/-- **A true record preparation output is a true member claim of `memory.bytecode`.** The input
claim that record preparation computes is the sum of the record member's summand over the record
cube, the claim that `Hosted.hostInputLanguage` asks of the member. -/
def RecordHostInputOfPreparation : Prop :=
  ∀ {O : OracleBundle} (view : BridgeView O) (certificate : PointerCertificateView view)
    (gatherWeights : Fin view.sourceCount → Fin (2 ^ view.logRecords) → Fin (2 ^ wordBits) → F128)
    (bitPoint : Fin wordBits → F128) (cyclePoint : Fin view.logT → F128) {readCount : ℕ}
    (reads : Fin readCount → BridgeRead)
    (output : RecordPreparationInput view.sourceCount readCount ×
      RecordPreparation view certificate readCount) (data : O.Data),
    (output, data) ∈
        recordPreparationOutputLanguage view certificate gatherWeights bitPoint cyclePoint reads →
      recordInputClaim output.2.pointerDraws output.1.pushed output.2.contribution =
        cubeSum ((recordMember view certificate gatherWeights bitPoint cyclePoint
          output.2.pointerDraws).summand data)

/-- **With one record slot, the record member has no round and every idle factor.** When
$m = 0$, the record member's window is empty, so in any host the member's idle scale is the
product of $1 - r_j$ over every round, and its input claim is its summand's constant value.
Rust pushes `(RoundBatch::Bytecode, degrees)` with zero rounds in this case.
`crates/binary-jolt-verifier/src/hosting.rs::Hosting::before_bigint_records` -/
def ZeroRoundRecordMemberScaledByEveryRound : Prop :=
  ∀ {O : OracleBundle} (view : BridgeView O) (certificate : PointerCertificateView view)
    (gatherWeights : Fin view.sourceCount → Fin (2 ^ view.logRecords) → Fin (2 ^ wordBits) → F128)
    (bitPoint : Fin wordBits → F128) (cyclePoint : Fin view.logT → F128)
    (draws : Fin (pointerDrawCount view certificate) → F128),
    view.logRecords = 0 →
    ∀ (shape : NativeShape) (shapes : List MemberShape) (members : HostedMembers O shapes)
      (member : Fin shapes.length),
      (⟨shapes.get member, members member⟩ : Σ memberShape, HostedMember O memberShape) =
        ⟨recordShape view certificate,
          recordMember view certificate gatherWeights bitPoint cyclePoint draws⟩ →
      ∀ (point : Fin (hostRounds shape shapes) → F128) (data : O.Data),
        idleScale (hostRounds shape shapes - (shapes.get member).windowLength) point =
            ∏ round, (1 - point round) ∧
          cubeSum ((members member).summand data) =
            MvPolynomial.eval (tailPoint (shapes.get member).windowLength point)
              ((members member).summand data)

/-! ### Claims handed to the final cycle reduction -/

open Reduce.Cycles

/-- The added column functional at the native cycle point holds exactly when the folded
reads are correct. The plan restricts every individual read to a trace column. With no
reads the absent claim imposes no condition.
`crates/binary-jolt-verifier/src/bitz/bridge/reads.rs::ReadPlan::column_claim` -/
def BridgeColumnClaimIff : Prop :=
  ∀ {O : OracleBundle} (view : BridgeView O) (record : StageInput view.admitted)
    (bitPoint : Fin wordBits → F128) {readCount : ℕ} (reads : Fin readCount → BridgeRead)
    (coefficients values : Fin readCount → F128) (data : O.Data),
    ReadPlanMatches view reads →
    ((∀ claim ∈ bridgeColumnClaim reads bitPoint coefficients values,
      termsSum ((committedTable view).traceRow data)
        (addedClaimTerms record ![claim] ![1]) = claim.value) ↔
      columnValue coefficients values =
        ∑ read, coefficients read * readValue view data bitPoint (pointOf record.r₃) (reads read))

/-- The family member authenticates the pointer openings, including the padding read.
The tensor values include each public affine constant, while the weights cover only
stored cells in the placement spans.
`crates/binary-jolt-verifier/src/bitz/bridge/coverage.rs::RecordReduction::claims` -/
def PointerClaimsIff : Prop :=
  ∀ {O : OracleBundle} (view : BridgeView O) (certificate : PointerCertificateView view)
    (cyclePoint : Fin view.logT → F128) (mirror : Fin certificate.mirrorCount → F128)
    (recordPoint : Fin view.logRecords → F128) (values : Fin certificate.readCount → F128)
    (data : O.Data),
    let claims := pointerClaims view certificate cyclePoint mirror recordPoint values
    (∀ read, ∑ cycle, ∑ column, (claims read).weight cycle column *
        (committedTable view).cells data cycle column = (claims read).value) ↔
      ∀ read, values read =
        multilinearAt recordPoint (certificate.readTable data cyclePoint mirror read)

/-- The bytecode input and the carried column claim preserve and reflect preparation.
The native and port claims are separate obligations. Both reductions must use the same
cycle point, and the record member must use the challenges drawn in preparation.
`crates/binary-jolt-verifier/src/bitz/bridge/coverage.rs::RegisteredCoverage::prepare` -/
def PreparedBytecodeInputIff : Prop :=
  ∀ {O : OracleBundle} (host : BytecodeHost O)
    (native : Memory.Bytecode.ConfiguredInput host.view.admitted host.view.bytecode host.occupancy)
    (ports : Reduce.Ports.PortInput host.schedule.geometry) {readCount : ℕ} (reads : Fin readCount → BridgeRead)
    (prepared : RecordPreparationInput host.view.sourceCount readCount ×
      RecordPreparation host.view host.certificate readCount)
    (record : StageInput host.view.admitted) (data : O.Data),
    ReadPlanMatches host.view reads → host.draws = prepared.2.pointerDraws →
    pointOf record.r₃ = native.base.points.r₃ →
    let projected := host.projectInput native ports reads prepared
    ((projected.1, data) ∈ host.batch.inputLanguage ∧
      ∀ claim ∈ projected.2, termsSum ((committedTable host.view).traceRow data)
        (addedClaimTerms record ![claim] ![1]) = claim.value) ↔
    ((native, host.view.trace data) ∈ Memory.Bytecode.configuredInputLanguage
        host.view.admitted host.view.bytecode host.occupancy ∧
      (ports, data) ∈ host.schedule.inputLanguage ∧
      (prepared, data) ∈ recordPreparationOutputLanguage host.view host.certificate host.weights
        (prefixHead wordBits native.base.points.x) native.base.points.r₃ reads)

/-- The tensor claims returned by the bytecode batch are true exactly when the first
member's reported values are the honest openings. The address and port openings remain
separate obligations of the same host.
`crates/binary-jolt-verifier/src/bitz/bridge/coverage.rs::RecordReduction::claims` -/
def BytecodePointerClaimsIff : Prop :=
  ∀ {O : OracleBundle} (host : BytecodeHost O) (output : host.batch.Output) (data : O.Data),
    let result := output.2.2.2
    let first : Fin host.shapes.length := ⟨0, Nat.zero_lt_succ _⟩
    (∀ read, ∑ cycle, ∑ column, (host.finish output read).weight cycle column *
      (committedTable host.view).cells data cycle column = (host.finish output read).value) ↔
      result.2.2.2.1 first = ((host.batch.members output.1 output.2.2.1) first).outputs data
        (tailPoint (host.shapes.get first).windowLength result.1)

end BinaryJoltQed.Piop.Integer.Bridge
