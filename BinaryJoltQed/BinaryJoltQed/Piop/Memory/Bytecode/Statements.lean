import BinaryJoltQed.Constraints.Run.Defs.Tables
import BinaryJoltQed.Piop.Memory.Bytecode.Defs.HostedLanguage
import BinaryJoltQed.Piop.Memory.Bytecode.Defs.Interface
import BinaryJoltQed.Piop.Memory.Bytecode.Defs.Mirror
import BinaryJoltQed.Piop.Memory.Bytecode.Defs.Openings
import BinaryJoltQed.Piop.Memory.Bytecode.Defs.Transcript
import BinaryJoltQed.Protocol.Constraints.Equations
import BinaryJoltQed.Protocol.Correspondence.SpartanOuter

/-!
# Statements about the bytecode read-address batch

This file states, without proof, what is owed about `protocol`, batch `memory.bytecode`: its
soundness error, its agreement with the executable stage `Verifier.Stages.Memory.Bytecode.run`,
its completeness and round-by-round (knowledge) soundness in ArkLib's sense, and what its input
and output languages mean for the machine tables. The proofs are in `Proofs/`.

Soundness here is for the interactive protocol with uniform challenges. The Fiat–Shamir
transform, the hash sponge, grinding and the commitment to the witness table are out of scope.

## Main statements

* `BytecodePathErrorLe`: the errors along any execution sum to at most $(2 + 2b)/2^{128}$.
* `TerminalClaimIff`: the last round claim holds exactly when it is `terminalValue` at the true
  address claim.
* `AddressClaimAtEqOpening`: the output language's address claim is the catalogue's opening of
  `bytecodeAddressClaim` at $a_{\mathrm{bc}}$.
* `InputLanguageIffIdentity`: the input language holds exactly when the final row halts and the
  identity that the protocol tests holds for every choice of coefficients.
* `FinalLaneSumOfHaltCheck`: under the halt check, the 45 variant columns sum to one at the final
  row.
* `MemoryBytecodeEntriesOfResiduals`: the halt check and an entry residual that vanishes at every
  Boolean point give the machine equations of batch `memory.bytecode`.
* `BytecodeRefines`, `BytecodeDecisionAgreement`, `BytecodeHaltRejection`,
  `BytecodeCarriedAgree`: the executable stage and the protocol make the same decision with the
  same outputs.
* `BytecodeComplete`: ArkLib completeness with error 0.
* `BytecodeRoundByRoundSound`, `BytecodeKnowledgeSound`: ArkLib round-by-round soundness and
  knowledge soundness with the error of `bytecodeRoundError`.
* `BytecodeMirrorDegreeLe`: the bytecode chunks' mirror residuals have degree at most two in each
  digit coordinate.
* `BytecodeMirrorComplete`, `BytecodeMirrorRoundByRoundSound`, `BytecodeMirrorKnowledgeSound`:
  the same three properties with both languages strengthened by the mirror residuals, and the
  same errors.
* `ConfiguredBaseAgrees`: at the base native configuration, `configuredProtocol` and its
  languages are `protocol` and its languages with the mirror residuals.
* `ConfiguredFoldsAtBase`: at the base native configuration, the configured folds, lane sum, halt
  check and terminal value are the RV64I ones.
* `ConfiguredAddedClaimsFetched`: under the configured identity, the `Advice` claim and the
  straddle value are the fetched values of their row values at $r_3$.
* `ConfiguredIdentityIffOpenings` relates the tested identity to the individual input claims.
* `ConfiguredEntriesOfResiduals` gives the entry and halt equations for the configured rows.
* `ConfiguredFoldsAgree` and `ConfiguredAddressClaimEqOpening` relate the reconstructed folds
  and the address claim to the weighted table of the cycle reduction.
* `BytecodeNativeInputIff`, `BytecodeNativeTermsAgree` and `HostedProtocolEmpty` describe the
  native claim, its terminal check and the specialization without hosted members.
* `HostedProtocolSpecWithoutPorts` gives the schedule when only M records are live.
* `HostedComplete`, `HostedRoundByRoundSound` and `HostedKnowledgeSound` carry the bytecode
  mirror residuals through the joint rounds with the M and port claims.
* `ConfiguredComplete`, `ConfiguredRoundByRoundSound`, `ConfiguredKnowledgeSound`: the three
  properties for every native configuration and occupancy, with the mirror residuals in both
  languages.
* `UpdateOutputKeepsRecord`, `ProtocolKeepsPoints`, `UpdateOutputLanguage`: the update keeps the
  record before the batch, the protocol passes the points through, and the output language read
  on the updated record is the protocol's.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Memory.Bytecode

open scoped ENNReal NNReal
open Interactive Interaction Sumcheck
open BinaryJoltQed.Protocol BinaryJoltQed.Verifier BinaryJoltQed.Verifier.Transcript
open BinaryJoltQed.Verifier.Stages
open BinaryJoltQed.Verifier.Stages.Memory.Bytecode (haltCheck In Msg Draws Out run
  drawHostChallenges coeff)
open BinaryJoltQed.Verifier.Sumcheck (rounds)

/-! ## Soundness error -/

/-- For $b$ bytecode address variables, the errors of `bytecodeRoundError` along any execution of
batch `memory.bytecode` sum to at most $(2 + 2b)/2^{128}$: $1/q$ for the 17 coefficients, $1/q$
for the batching coefficient and $2/q$ for each of the $b$ rounds, with $q = 2^{128}$
(`docs/arklib-model/ledger.md`, row `memory.bytecode`). An execution (a `Path`) is one sequence of
prover messages and verifier challenges, so the bound holds whatever an adaptive prover sends. -/
def BytecodePathErrorLe : Prop :=
  ∀ (logKBytecode : ℕ) (path : PFunctor.FreeM.Path (bytecodeProtocolSpec logKBytecode)),
    ∑ node ∈ challengeNodesOn oracleRoles (bytecodeProtocolSpec logKBytecode) path,
        bytecodeRoundError logKBytecode node
      ≤ (2 + 2 * (logKBytecode : ℝ≥0∞)) / (2 : ℝ≥0∞) ^ 128

/-! ## The summand and the languages -/

/-- With every address coordinate fixed, the claim about `addressSummand` holds exactly when the
claimed sum is `terminalValue` at the true address claim (`addressClaimAt`): the summand $g$ at
$a_{\mathrm{bc}}$ is
$\beta (z_{\mathrm{bc}} + \kappa \, \mathrm{eq}(a_{\mathrm{bc}}, f)
\sum_{y < 45} \mathrm{col}_y(a_{\mathrm{bc}}))$. This is the step from the last round to the
verifier's check, and it uses that the multilinear extension of each fold table at
$a_{\mathrm{bc}}$ is the fold `EvalContext.bytecodeFolds`. -/
def TerminalClaimIff : Prop :=
  ∀ (admitted : Admitted) (points : Points admitted) (coefficients : Fin 17 → F128) (β : F128)
      (claimedSum : F128) (point : AddressCoordinates admitted 0) (bits : BitTable admitted),
    ((claimedSum, point), bits) ∈
        (addressSummand admitted points coefficients β).language ![0, 1] 0 ↔
      terminalValue admitted coefficients β
        (addressClaimAt admitted points coefficients (addressPoint point) bits)
        (addressPoint point) = claimedSum

/-- The address claim of the output language is the catalogue's value of the opening
`bytecodeAddressClaim` of relation `bytecodeReadAddress` at $a_{\mathrm{bc}}$
(`openingValue`), which batch `reduce.cycles` reads as an input claim. -/
def AddressClaimAtEqOpening : Prop :=
  ∀ (admitted : Admitted) (points : Points admitted) (coefficients : Fin 17 → F128)
      (aBc : Fin admitted.logKBytecode → F128) (bits : BitTable admitted),
    addressClaimAt admitted points coefficients aBc bits =
      openingValue (bytecodeContext admitted points coefficients aBc) (fieldTable bits) aBc
        ⟨.virtual .bytecodeAddressClaim, .bytecodeReadAddress⟩

/-- **The input language is the tested identity.** A record and a witness table are in the input
language exactly when the final row halts and, for every choice of the 17 coefficients, the input
claim equals the sum of the summand over the bytecode rows (`ReadAddressIdentity`). The identity
is affine in the coefficients: the coefficient of each claim is the claim minus its true value,
the entry coefficient multiplies the entry residual at $p$, and $\kappa$ multiplies one minus the
lane sum at the final row, which the halt check makes zero (`FinalLaneSumOfHaltCheck`). The next
coefficient multiplies the `NextPC` claim minus its true value, by `PcSuccessor`, which holds for
every table. -/
def InputLanguageIffIdentity : Prop :=
  ∀ (admitted : Admitted) (record : InputStatement admitted) (bits : BitTable admitted),
    (record, bits) ∈ inputLanguage admitted ↔
      haltCheck admitted = true ∧ ReadAddressIdentity admitted record bits

/-- Under the halt check, the final row exists and its 45 variant columns sum to one: the row is
valid and selects exactly one variant, the halt variant. This makes the $\kappa$ term of the input
claim match the summand. -/
def FinalLaneSumOfHaltCheck : Prop :=
  ∀ admitted : Admitted, haltCheck admitted = true →
    ∃ f, admitted.pub.finalRow = some f ∧ laneSumTable admitted f = 1

/-- **What the input language means for the machine tables.** If the final row halts and the
entry residual vanishes at every Boolean word-bit point, then the machine equations of batch
`memory.bytecode` hold on the witness table: the PC fetched at cycle zero is the entry PC
(`EntryPc`), and the final row is a halt row of the kind the panic bit selects
(`FinalRowHalts`). No one-hot premise is needed.

The input language holds the entry residual only at the point $p = x_{0:6}$ that batch
`router.slots` drew. The residual is multilinear in $p$, so the composition passes from $p$ to
every Boolean point by the shared-draw rule (`docs/arklib-model/obligations.md`, "Deferred
residuals"); the halt check is in the relation until this batch checks it.

The mirror residuals of the bytecode chunks, which batch `reduce.cycles` tests at the address
point that this batch binds, are carried by `BytecodeMirrorRoundByRoundSound`. -/
def MemoryBytecodeEntriesOfResiduals : Prop :=
  ∀ (admitted : Admitted) (bits : BitTable admitted), haltCheck admitted = true →
    (∀ i : Fin (2 ^ 6), entryResidualAt admitted bits (Protocol.bits i) = 0) →
    Protocol.MemoryBytecodeEntries admitted.widths (fieldTable bits) admitted.pub
      admitted.statement.panic

/-! ## Agreement with the executable stage -/

/-- **The executable stage refines the protocol.** If replaying
`Verifier.Stages.Memory.Bytecode.run admitted input message` on the challenge list `drawList`
accepts with draws `draws`, output `output` and leftover challenges `unused`, and the protocol's
input record `record` holds the same claims and points (`InputMatches`), then the verifier of
`protocol`, on the same message and draws (`bytecodeTranscript`) and for every attached witness
table, passes every check, outputs the same coefficients, address point and address claim
(`protocolOutput`), and leaves the table unchanged. -/
def BytecodeRefines : Prop :=
  ∀ (admitted : Admitted) (record : InputStatement admitted)
      (input : In admitted.logKRam admitted.logT) (message : Msg admitted.logKBytecode)
      (drawList : List F128) (draws : Draws admitted.logKBytecode)
      (output : Out admitted.logKBytecode) (bits : BitTable admitted) (unused : List F128),
    InputMatches admitted record input →
    (run admitted input message).runReplay drawList = .ok ((draws, output), unused) →
    let evaluation := (protocol admitted record).eval bits (bytecodeTranscript message draws)
    (∀ check ∈ evaluation.1, check.holds = true) ∧
      evaluation.2.1 = protocolOutput admitted record.points draws output ∧ evaluation.2.2 = bits

/-- **The executable stage and the protocol make the same decision.** Suppose the three groups of
draws of the replay of `run admitted input message` on `drawList` succeed in turn: the halt check
and the 17 coefficients (`drawHostChallenges`), the batching coefficient $\beta$, and the $b$
Sum-check rounds from $\beta c_{\mathrm{in}}$, ending with the claim `finalClaim`. Then for every
attached witness table the replay accepts exactly when every check of the protocol's verifier on
the same message and draws passes, and returns the draws, `stageOutput` and the leftover
challenges; otherwise it rejects at the terminal check with `outputMismatch 6`. In both cases the
protocol's output is `protocolOutput` of `stageOutput`.

This comparison assumes that the halt check passes, the replay list supplies every draw and
the grinding nonces have the required shape. It covers both outcomes of the terminal check.
`BytecodeHaltRejection` covers rejection before the first draw when the halt check fails. -/
def BytecodeDecisionAgreement : Prop :=
  ∀ (admitted : Admitted) (record : InputStatement admitted)
      (input : In admitted.logKRam admitted.logT) (message : Msg admitted.logKBytecode)
      (bits : BitTable admitted) (draws : Draws admitted.logKBytecode) (finalClaim : F128)
      (drawList afterCoefficients afterβ unused : List F128),
    InputMatches admitted record input →
    (drawHostChallenges admitted).runReplay drawList = .ok (draws.γ, afterCoefficients) →
    (challenge (ε := StageError)).runReplay afterCoefficients = .ok (draws.β, afterβ) →
    (rounds (ε := StageError) admitted.logKBytecode 2
      (draws.β * Verifier.Stages.Memory.Bytecode.inputClaim admitted input (coeff draws.γ))
      message.rounds message.nonces).runReplay afterβ =
      .ok ((finalClaim, draws.rounds), unused) →
    let evaluation := (protocol admitted record).eval bits (bytecodeTranscript message draws)
    (run admitted input message).runReplay drawList =
        (if evaluation.1.all (fun check => check.holds) then
          .ok ((draws, stageOutput admitted input message draws), unused)
        else .error (.stage (.outputMismatch 6))) ∧
      evaluation.2.1 =
        protocolOutput admitted record.points draws (stageOutput admitted input message draws)

/-- **Both verifiers reject a final row that does not halt.** When the halt check fails, every
replay of the executable stage rejects with `finalPcNotHalt` before any draw, and on every
transcript and witness table some check of the protocol's verifier fails. -/
def BytecodeHaltRejection : Prop :=
  ∀ admitted : Admitted, haltCheck admitted = false →
    (∀ (input : In admitted.logKRam admitted.logT) (message : Msg admitted.logKBytecode)
        (drawList : List F128),
      (run admitted input message).runReplay drawList = .error (.stage .finalPcNotHalt)) ∧
    ∀ (record : InputStatement admitted) (bits : BitTable admitted)
        (transcript : OracleTranscript (bytecodeProtocolSpec admitted.logKBytecode)),
      ∃ check ∈ ((protocol admitted record).eval bits transcript).1, check.holds = false

/-- **The carried columns and folds are the protocol's.** On an accepting replay with an input
that matches the record, the executable output is `stageOutput`, its 256 columns are the values
`columnAt` at the round point, and its five folds are the folds `EvalContext.bytecodeFolds` of
the batch context, in `CycleWeight` order. The protocol stores neither and computes both from
the output statement, so later batches may read either. -/
def BytecodeCarriedAgree : Prop :=
  ∀ (admitted : Admitted) (record : InputStatement admitted)
      (input : In admitted.logKRam admitted.logT) (message : Msg admitted.logKBytecode)
      (drawList : List F128) (draws : Draws admitted.logKBytecode)
      (output : Out admitted.logKBytecode) (unused : List F128),
    InputMatches admitted record input →
    (run admitted input message).runReplay drawList = .ok ((draws, output), unused) →
    let aBc : Fin admitted.logKBytecode → F128 := fun index => output.aBc[index]
    let context := bytecodeContext admitted record.points (fun index => draws.γ[index]) aBc
    output = stageOutput admitted input message draws ∧
      (∀ y : Fin 256, output.columns[y] = columnAt admitted aBc y) ∧
      output.folds = #v[context.bytecodeFolds .router, context.bytecodeFolds .read,
        context.bytecodeFolds .value, context.bytecodeFolds .entry, context.bytecodeFolds .next]

/-! ## Security -/

/-- **Completeness of batch `memory.bytecode`**, ArkLib's `OracleReduction.completeness` of the
reduction of `protocol` (its honest prover and verifier) from `inputRelation` to
`outputRelation`, with error 0, for every oracle that answers the challenges. The batch samples no
prime, so the error is 0 and this is also the ideal statement. Completeness uses the halt check
through `FinalLaneSumOfHaltCheck` and the true address claim through `TerminalClaimIff`. -/
def BytecodeComplete : Prop :=
  ∀ (admitted : Admitted)
      (oracle : StatefulOracle unifSpec
        (challengeSpec oracleRoles (bytecodeProtocolSpec admitted.logKBytecode))),
    (Choreo.oracleReduction (protocol admitted)).completeness oracle (inputRelation admitted)
      (outputRelation admitted) 0

/-- **Round-by-round soundness of batch `memory.bytecode`.** For every admitted configuration, the
verifier of `protocol` with uniform challenges is round-by-round sound from `inputLanguage` (the
final row halts, the 15 claims are true and the entry residual vanishes at $p$) to
`outputLanguage` (the address claim is true at the output point), with the error of each challenge
given by `bytecodeRoundError`: $1/q$ for the coefficients, $1/q$ for $\beta$ and $2/q$ for each
round challenge. A false halt check makes the verifier reject with certainty. -/
def BytecodeRoundByRoundSound : Prop :=
  ∀ admitted : Admitted, (Choreo.oracleVerifier (protocol admitted)).rbrSoundness
    (inputLanguage admitted) (outputLanguage admitted)
    (bytecodeRoundError admitted.logKBytecode)

/-- **Round-by-round knowledge soundness of batch `memory.bytecode`**, with the same uniform
challenges and errors as `BytecodeRoundByRoundSound`. The relations are the two languages with an
empty auxiliary witness: the witness table is attached to every claim as oracle data, so there is
nothing left to extract, and this is no stronger than round-by-round soundness. -/
def BytecodeKnowledgeSound : Prop :=
  ∀ admitted : Admitted,
    (Choreo.oracleVerifier (protocol admitted)).rbrKnowledgeSoundness
      (fun input (_ : Unit) => input ∈ inputLanguage admitted)
      (fun _ _ output (_ : Unit) => output ∈ outputLanguage admitted)
      (bytecodeRoundError admitted.logKBytecode)

/-! ## Mirror residuals of the bytecode chunks -/

/-- With the cycle coordinates at $r_3$, the mirror residual of each covered bytecode chunk has
degree at most two in each digit coordinate: it multiplies the mirror of a restored vector by the
vector itself (`OneHotMirror.degreeOf_batchedResidual_right_le`). This is the bound of the round
polynomials, so one round challenge charges both at $2/q$. -/
def BytecodeMirrorDegreeLe : Prop :=
  ∀ (admitted : Admitted) (bits : BitTable admitted)
      (c : Fin (Layout.constraintChunks admitted.widths).length) (r₃ : Fin admitted.logT → F128)
      (h : Fin ((Layout.constraintChunks admitted.widths)[c]).2),
    (mirrorResidualAtCycle admitted bits c r₃).degreeOf h ≤ 2

/-- **Completeness with the mirror residuals.** `BytecodeComplete` with both relations
strengthened: if the covered bytecode chunks' mirror residuals vanish at $r_3$ as polynomials in
their digit coordinates, the honest run ends with them vanishing at $r_3$ and the chunk slices of
$a_{\mathrm{bc}}$. The error is 0. -/
def BytecodeMirrorComplete : Prop :=
  ∀ (admitted : Admitted)
      (oracle : StatefulOracle unifSpec
        (challengeSpec oracleRoles (bytecodeProtocolSpec admitted.logKBytecode))),
    (Choreo.oracleReduction (protocol admitted)).completeness oracle
      (mirrorInputRelation admitted) (mirrorOutputRelation admitted) 0

/-- **Round-by-round soundness with the mirror residuals.** The verifier of `protocol` is
round-by-round sound from `mirrorInputLanguage` to `mirrorOutputLanguage`, with the unchanged
errors `bytecodeRoundError`. Round $i$ binds coordinate $i$ of $a_{\mathrm{bc}}$, which is a digit
coordinate of one chunk, and the restricted residual has degree at most two in it
(`BytecodeMirrorDegreeLe`). A false statement stays false unless the claim and every residual all
become true, so the round charges the larger of the two errors, $2/q$, not their sum
(`docs/arklib-model/obligations.md`, "Deferred residuals"). -/
def BytecodeMirrorRoundByRoundSound : Prop :=
  ∀ admitted : Admitted, (Choreo.oracleVerifier (protocol admitted)).rbrSoundness
    (mirrorInputLanguage admitted) (mirrorOutputLanguage admitted)
    (bytecodeRoundError admitted.logKBytecode)

/-- **Round-by-round knowledge soundness with the mirror residuals**, with the languages of
`BytecodeMirrorRoundByRoundSound` and an empty auxiliary witness. -/
def BytecodeMirrorKnowledgeSound : Prop :=
  ∀ admitted : Admitted,
    (Choreo.oracleVerifier (protocol admitted)).rbrKnowledgeSoundness
      (fun input (_ : Unit) => input ∈ mirrorInputLanguage admitted)
      (fun _ _ output (_ : Unit) => output ∈ mirrorOutputLanguage admitted)
      (bytecodeRoundError admitted.logKBytecode)

/-! ## The native configuration -/

/-- **The configured batch at the base configuration is `protocol` with the mirror residuals.**
With RV64I, the admitted rows and every family empty, on every input record, witness table and
transcript, `configuredProtocol` makes the same checks with the same results as `protocol`, gives
the same output statement and table, and has the input and output languages of
`BytecodeMirrorRoundByRoundSound`. The statement types differ (the added claims and coefficients),
so this is stated through the embeddings `⟨record, (), ()⟩` and the same output fields, not
as an equality of protocols. -/
def ConfiguredBaseAgrees : Prop :=
  ∀ (admitted : Admitted) (record : InputStatement admitted) (bits : BitTable admitted)
      (transcript : OracleTranscript (bytecodeProtocolSpec admitted.logKBytecode)),
    let configured :=
      (configuredProtocol admitted (.base admitted) Occupancy.base ⟨record, (), ()⟩).eval
        bits transcript
    let native := (protocol admitted record).eval bits transcript
    configured.1.map (fun check => check.holds) = native.1.map (fun check => check.holds) ∧
      configured.2.1 = ⟨native.2.1.points, native.2.1.coefficients, native.2.1.aBc,
        native.2.1.addressClaim⟩ ∧
      configured.2.2 = native.2.2 ∧
      ((⟨record, (), ()⟩, bits) ∈
          configuredInputLanguage admitted (.base admitted) Occupancy.base ↔
        (record, bits) ∈ mirrorInputLanguage admitted) ∧
      ∀ output : OutputStatement admitted,
        (⟨output.points, output.coefficients, output.aBc, output.addressClaim⟩, bits) ∈
            configuredOutputLanguage admitted (.base admitted) Occupancy.base ↔
          (output, bits) ∈ mirrorOutputLanguage admitted

/-- **The configured tables at the base configuration are the RV64I ones.** With RV64I, the
admitted rows and every family empty, the configured folds are `foldTable`, the configured lane
sum is `laneSumTable`, the configured halt check is `haltCheck`, and the configured terminal value
is `terminalValue`. This ties the restated fold formula of `configuredFoldTable` to
`EvalContext.bytecodeFolds`. -/
def ConfiguredFoldsAtBase : Prop :=
  ∀ (admitted : Admitted) (points : Points admitted) (coefficients : Fin 17 → F128),
    (∀ e, configuredFoldTable admitted (.base admitted) Occupancy.base points coefficients e =
      foldTable admitted points coefficients e) ∧
    configuredLaneSumTable admitted (.base admitted) = laneSumTable admitted ∧
    configuredHaltCheck admitted (.base admitted) = haltCheck admitted ∧
    ∀ (β addressClaim : F128) (aBc : Fin admitted.logKBytecode → F128),
      configuredTerminalValue admitted (.base admitted) Occupancy.base coefficients β addressClaim
          aBc =
        terminalValue admitted coefficients β addressClaim aBc

/-- **The added claims are the fetched values.** When the configured identity holds, the `Advice`
claim (zero when absent) is the value at $r_3$ of the fetched `Advice` row values,
$\sum_k \mathrm{adv}(k) R_{\mathrm{router}}[k]$ with
$R_{\mathrm{router}}[k] = \sum_j \mathrm{eq}(r_3, j) \mathrm{BcRa}[k, j]$, whenever the consumer
exists; so an empty `Advice` family needs that value to be zero. Likewise the straddle value is
the fetched value of the straddle row values whenever some straddle family is occupied. Each
follows from the identity's coefficient of the added coefficient. -/
def ConfiguredAddedClaimsFetched : Prop :=
  ∀ (admitted : Admitted) (native : NativeConfiguration admitted) (occupancy : Occupancy)
      (record : ConfiguredInput admitted native occupancy) (bits : BitTable admitted),
    ConfiguredReadAddressIdentity admitted native occupancy record bits →
      (native.configuration.adv = true →
        record.adviceClaim.value =
          ∑ k, adviceRowTable native k * readTable admitted record.base.points bits .router k) ∧
      (occupancy.straddle = true →
        record.straddleValue.value =
          ∑ k, straddleRowTable native k * readTable admitted record.base.points bits .router k)

/-- **The configured identity tests each opening and the entry residual.** Once the final row
passes the halt check, its variant columns sum to one, so the membership term agrees for every
coefficient. The other coefficients separate the fifteen fetched fields, the entry residual
and the added claims. The entry residual reads only the PC base and the entry PC, both of
which `configuredRows` takes from the admitted statement.
`crates/binary-jolt-verifier/src/claims/bytecode_read.rs::BytecodeReadAddressSymbolic::input_expression` -/
def ConfiguredIdentityIffOpenings : Prop :=
  ∀ (admitted : Admitted) (native : NativeConfiguration admitted) (occupancy : Occupancy)
      (record : ConfiguredInput admitted native occupancy) (bits : BitTable admitted),
    configuredHaltCheck admitted native = true →
      (ConfiguredReadAddressIdentity admitted native occupancy record bits ↔
        ConfiguredClaimsHold admitted native occupancy record bits ∧
          entryResidualAt admitted bits (EvalContext.slice record.base.points.x 0 6) = 0)

/-- **The configured lookup gives the machine's entry and halt equations.** Vanishing at every
Boolean bit point identifies the entire PC at cycle zero. The halt check selects the variant
of the public panic bit with `Configured.SelectsVariant`. The PC range check ensures that the
selected row has the final PC of the header.
`crates/binary-jolt-verifier/src/stages/memory/bytecode/verify.rs::check_public_halt` -/
def ConfiguredEntriesOfResiduals : Prop :=
  ∀ (admitted : Admitted) (native : NativeConfiguration admitted) (bits : BitTable admitted),
    configuredHaltCheck admitted native = true →
    (∀ bit : Fin (2 ^ 6), entryResidualAt admitted bits (Protocol.bits bit) = 0) →
    Protocol.EntryPc admitted.widths (fieldTable bits) native.pub ∧
      Constraints.Run.FinalRowHalts native.configuration admitted.widths native.pub
        admitted.statement.panic

/-- **Each reconstructed fold is the extension of its configured row table.** This holds at
every address point, including points outside the Boolean cube where the verifier evaluates
the packed columns. The five groups use the same coefficients as the native summand.
`crates/binary-jolt-verifier/src/public/bytecode.rs::BytecodeWeights::from_columns` -/
def ConfiguredFoldsAgree : Prop :=
  ∀ (admitted : Admitted) (native : NativeConfiguration admitted) (occupancy : Occupancy)
      (output : ConfiguredOutput admitted native occupancy),
    let fold := fun group => EvalContext.mleAt output.aBc
      (configuredFoldTable admitted native occupancy output.points output.coefficients group)
    output.folds = #v[fold .router, fold .read, fold .value, fold .entry, fold .next]

/-- The address claim sent to the cycle reduction is the opening of its weighted bytecode
table. The reduction uses the folds reconstructed from the public columns and the cycle
points of the router, read and value batches.
`crates/binary-jolt-verifier/src/stages/reduce/cycles/verify.rs::from_upstream` -/
def ConfiguredAddressClaimEqOpening : Prop :=
  ∀ (admitted : Admitted) (native : NativeConfiguration admitted) (occupancy : Occupancy)
      (points : Points admitted) (coefficients : Fin (17 + addedDraws native occupancy) → F128)
      (aBc : Fin admitted.logKBytecode → F128) (bits : BitTable admitted),
    configuredAddressClaimAt admitted native occupancy points coefficients aBc bits =
      EvalContext.mleAt aBc (Tables.bytecodeAddressClaim admitted.widths (fieldTable bits)
        (configuredFoldsAt admitted native occupancy points coefficients aBc)
        (Tables.bytecodeCycleWeight points.r₃ points.r₄ points.r₅))

/-- **Completeness of the configured batch**, for every native configuration and occupancy:
ArkLib completeness of `configuredProtocol` from `configuredInputRelation` to
`configuredOutputRelation` with error 0. -/
def ConfiguredComplete : Prop :=
  ∀ (admitted : Admitted) (native : NativeConfiguration admitted) (occupancy : Occupancy)
      (oracle : StatefulOracle unifSpec
        (challengeSpec oracleRoles
          (configuredProtocolSpec (addedDraws native occupancy) admitted.logKBytecode))),
    (Choreo.oracleReduction (configuredProtocol admitted native occupancy)).completeness oracle
      (configuredInputRelation admitted native occupancy)
      (configuredOutputRelation admitted native occupancy) 0

/-- **Round-by-round soundness of the configured batch**, for every native configuration and
occupancy, from `configuredInputLanguage` to `configuredOutputLanguage` with the errors
`configuredRoundError`: the added claims enter the combined claim affinely in their
coefficients, so the coefficient draw still charges $1/q$, and a mirror residual that does not
vanish survives each round except with probability $2/q$. -/
def ConfiguredRoundByRoundSound : Prop :=
  ∀ (admitted : Admitted) (native : NativeConfiguration admitted) (occupancy : Occupancy),
    (Choreo.oracleVerifier (configuredProtocol admitted native occupancy)).rbrSoundness
      (configuredInputLanguage admitted native occupancy)
      (configuredOutputLanguage admitted native occupancy)
      (configuredRoundError (addedDraws native occupancy) admitted.logKBytecode)

/-- **Round-by-round knowledge soundness of the configured batch**, with the languages and errors
of `ConfiguredRoundByRoundSound` and an empty auxiliary witness. -/
def ConfiguredKnowledgeSound : Prop :=
  ∀ (admitted : Admitted) (native : NativeConfiguration admitted) (occupancy : Occupancy),
    (Choreo.oracleVerifier
        (configuredProtocol admitted native occupancy)).rbrKnowledgeSoundness
      (fun input (_ : Unit) => input ∈ configuredInputLanguage admitted native occupancy)
      (fun _ _ output (_ : Unit) => output ∈ configuredOutputLanguage admitted native occupancy)
      (configuredRoundError (addedDraws native occupancy) admitted.logKBytecode)

/-! ## The bytecode claim in the shared host -/

/-- The configured identity holds exactly when the host's native claim is the sum of its
summand for every draw of the bytecode coefficients. The projection `trace` identifies the
trace sheet among the oracles that also hold the records. -/
def BytecodeNativeInputIff : Prop :=
  ∀ (admitted : Admitted) (bundle : OracleBundle) (trace : bundle.Data → BitTable admitted)
      (native : NativeConfiguration admitted) (occupancy : Occupancy)
      (record : ConfiguredInput admitted native occupancy) (data : bundle.Data),
    ConfiguredReadAddressIdentity admitted native occupancy record (trace data) ↔
      ∀ coefficients : Fin (17 + addedDraws native occupancy) → F128,
        configuredInputClaim admitted native occupancy record coefficients =
          Hosted.cubeSum ((bytecodeNative (bundle := bundle) trace native occupancy
            record.base.points coefficients).summand (0 : Fin 1) data)

/-- At every native point, the true address claim plus the membership term is the unscaled
bytecode summand. This is the host's terminal obligation on the native part, before it applies
the batching weight and the idle scale.
`crates/binary-jolt-verifier/src/stages/hosted.rs::HostedRounds::check_terminal` -/
def BytecodeNativeTermsAgree : Prop :=
  ∀ (admitted : Admitted) (bundle : OracleBundle) (trace : bundle.Data → BitTable admitted)
      (native : NativeConfiguration admitted) (occupancy : Occupancy) (points : Points admitted)
      (coefficients : Fin (17 + addedDraws native occupancy) → F128),
    Hosted.NativeTermsAgree (bytecodeNative (bundle := bundle) trace native occupancy points
      coefficients)

/-- With no members the host runs the configured bytecode batch for the same configuration
and occupancy. An empty member list alone does not remove the Advice coefficient. -/
def HostedProtocolEmpty : Prop :=
  ∀ (admitted : Admitted) (native : NativeConfiguration admitted) (occupancy : Occupancy),
    hostedProtocol native occupancy none = configuredProtocol admitted native occupancy

/-- **The schedule with M records alone.** When no port family is occupied, the verifier
draws the joint coefficients immediately after $\gamma$. Each live M record contributes one
member in order, even a record with no rounds.
`crates/binary-jolt-verifier/src/stages/reduce/ports/batch/pipeline.rs::prepare_ports`,
`crates/binary-jolt-verifier/src/hosting.rs::Hosting::before_bigint_records` -/
def HostedProtocolSpecWithoutPorts : Prop :=
  ∀ (admitted : Admitted) (native : NativeConfiguration admitted) (occupancy : Occupancy)
      (members : BytecodeMembers admitted),
    Reduce.Ports.occupiedFamilies members.geometry = [] →
      hostedProtocolSpec native occupancy (some members) =
        OracleProtocolSpec.challenge (Fin (17 + addedDraws native occupancy) → F128)
          (PFunctor.FreeM.append (Hosted.hostProtocolSpec (bytecodeShape admitted)
            (members.records.map fun member => member.1)) fun _ => OracleProtocolSpec.done)

/-- **Completeness of the hosted bytecode batch.** For every challenge oracle, true bytecode,
M and port claims give true endpoints and vanishing mirrors at the native address. Each member
checked at the terminal must give its summand on honest outputs. The verifier rejects a second
deferral, so completeness requires at most one.
`crates/binary-jolt-verifier/src/stages/hosted.rs::HostedRounds::check_terminal` -/
def HostedComplete : Prop :=
  ∀ (admitted : Admitted) (native : NativeConfiguration admitted) (occupancy : Occupancy)
      (members : BytecodeMembers admitted),
    HostedMemberTermsAgree native occupancy members →
    Hosted.deferralCount (members.first :: members.rest) ≤ 1 →
    ∀ oracle : StatefulOracle unifSpec
        (challengeSpec oracleRoles (hostedProtocolSpec native occupancy (some members))),
      (Choreo.oracleReduction (hostedProtocol native occupancy (some members))).completeness oracle
        {pair | pair.1 ∈ hostedInputLanguage native occupancy members}
        {pair | pair.1 ∈ hostedOutputLanguage native occupancy members} 0

/-- **Round-by-round soundness of the hosted bytecode batch.** The verifier charges the
bytecode draw, the port parameters when present, joint batching and the scheduled rounds.
In the native window each round also restricts the mirror residuals at the same challenge.
Terminal agreement connects the member checks to their summands. The verifier checks the
deferral count itself.
`crates/binary-jolt-verifier/src/stages/memory/bytecode/verify.rs::Inputs::reduce_stream`,
`crates/binary-jolt-verifier/src/stages/memory/bytecode/verify.rs::Inputs::finish_stream` -/
def HostedRoundByRoundSound : Prop :=
  ∀ (admitted : Admitted) (native : NativeConfiguration admitted) (occupancy : Occupancy)
      (members : BytecodeMembers admitted),
    HostedMemberTermsAgree native occupancy members →
    (Choreo.oracleVerifier (hostedProtocol native occupancy (some members))).rbrSoundness
      (hostedInputLanguage native occupancy members)
      (hostedOutputLanguage native occupancy members)
      (hostedRoundError native occupancy members)

/-- **Round-by-round knowledge soundness of the hosted bytecode batch.** The premise,
languages and errors are those of `HostedRoundByRoundSound`. The trace and record oracles
already accompany the claims, so the auxiliary witness is empty. -/
def HostedKnowledgeSound : Prop :=
  ∀ (admitted : Admitted) (native : NativeConfiguration admitted) (occupancy : Occupancy)
      (members : BytecodeMembers admitted),
    HostedMemberTermsAgree native occupancy members →
    (Choreo.oracleVerifier
        (hostedProtocol native occupancy (some members))).rbrKnowledgeSoundness
      (fun input (_ : Unit) => input ∈ hostedInputLanguage native occupancy members)
      (fun _ _ output (_ : Unit) => output ∈ hostedOutputLanguage native occupancy members)
      (hostedRoundError native occupancy members)

/-! ## The interface record -/

/-- The record after the batch keeps the record before it as its first component, so every
earlier claim, including the seven that `reduce.cycles` reads, passes through unchanged. -/
def UpdateOutputKeepsRecord : Prop :=
  ∀ (admitted : Admitted) (Record : Type) (record : Record) (output : OutputStatement admitted),
    (updateOutput record output).1 = record

/-- On every input record, witness table and transcript, the output statement of `protocol`
carries the input's points, so `updateOutput` may drop the output's points and keep the
record's. -/
def ProtocolKeepsPoints : Prop :=
  ∀ (admitted : Admitted) (record : InputStatement admitted) (bits : BitTable admitted)
      (transcript : OracleTranscript (bytecodeProtocolSpec admitted.logKBytecode)),
    ((protocol admitted record).eval bits transcript).2.1.points = record.points

/-- **The update law.** For an output whose points are those projected from the record, the
output is in `outputLanguage` exactly when the updated record is in `recordOutputLanguage`. -/
def UpdateOutputLanguage : Prop :=
  ∀ (admitted : Admitted) (Record : Type) (view : UpstreamView admitted Record)
      (record : Record) (output : OutputStatement admitted) (bits : BitTable admitted),
    output.points = (projectInput view record).points →
      ((output, bits) ∈ outputLanguage admitted ↔
        (updateOutput record output, bits) ∈ recordOutputLanguage view)

end BinaryJoltQed.Piop.Memory.Bytecode
