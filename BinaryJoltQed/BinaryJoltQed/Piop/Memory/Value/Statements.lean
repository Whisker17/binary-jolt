import BinaryJoltQed.Piop.Memory.Value.Defs.Bridge
import BinaryJoltQed.Piop.Memory.Value.Defs.Languages

/-!
# Statements about the value evaluation

This file states, without proof, the properties of `Value.protocol`, the protocol of the value
evaluation (batch `memory.value`), and of `Value.recordProtocol`, the same protocol on an interface
record. The security statements hold for every configuration (`ValueConfig`), including mask 3
with port write tables. The executable bridge is stated for the RV64I configuration
(`ValueConfig.native`). The proofs are in `Proofs/`.

Soundness here is round-by-round soundness of the interactive protocol with uniform challenges.
The Fiat–Shamir transform, the hash sponge, grinding and the commitment to the witness table are
outside these statements.

## Main statements

* `ValueEvaluationPathErrorLe`: the errors of `valueEvaluationRoundError` along any execution
  sum to at most $(2 + 4t)/2^{128}$.
* `ValueEvaluationComplete`: the honest prover passes from true input claims to true output
  claims with error zero.
* `ValueEvaluationRoundByRoundSound`, `ValueEvaluationKnowledgeSound`: round-by-round soundness
  and knowledge soundness from `inputLanguage` to `outputLanguage`.
* `RecordEvaluationKeepsRecord`: on an interface record, the protocol makes the same checks,
  keeps the record and the oracle data, and appends exactly the protocol's output.
* `RecordComplete`, `RecordRoundByRoundSound`: completeness and round-by-round soundness on
  interface records, for every carried predicate, with the same errors.
* `ValueEvaluationRefines`: every accepting replay of the executable verifier passes every check
  of the protocol's verifier with the same outputs.
* `ValueEvaluationDecisionAgreement`: once the executable verifier has drawn all its challenges,
  it accepts exactly when the protocol's verifier does.
* `InputLanguageIffValueClaims`: on the RV64I configuration, the input language says that the
  three input claims are the true openings of the machine's register value, protected RAM value
  and final RAM tables.
* `InputLanguageIffPortValueClaims`: on every configuration, the same with the port writes added
  to the RAM tables.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Memory.Value

open scoped ENNReal NNReal
open Interactive Interaction OracleComp PFunctor FreeM Sumcheck
open BinaryJoltQed.Protocol BinaryJoltQed.Verifier BinaryJoltQed.Verifier.Transcript
open BinaryJoltQed.Verifier.Stages BinaryJoltQed.Verifier.Stages.Memory.Value
open BinaryJoltQed.Verifier.Sumcheck (rounds)

/-- For a trace of $2^t$ cycles and any number of port write tables, the errors of
`valueEvaluationRoundError` along any execution of the value evaluation sum to at most
$(2 + 4t)/2^{128}$: $1/q$ for each of the two coefficient pairs and $4/q$ for each of the $t$
rounds. An execution (a `Path`) is one sequence of prover messages and verifier challenges. The
bound holds for each one, so it holds whatever messages an adaptive prover sends. -/
def ValueEvaluationPathErrorLe : Prop :=
  ∀ (logCycles portCount : ℕ) (path : Path (valueEvaluationProtocolSpec logCycles portCount)),
    ∑ node ∈ challengeNodesOn oracleRoles (valueEvaluationProtocolSpec logCycles portCount) path,
        valueEvaluationRoundError logCycles portCount node
      ≤ (2 + 4 * (logCycles : ℝ≥0∞)) / (2 : ℝ≥0∞) ^ 128

/-- **Completeness of the value evaluation**, in ArkLib's sense with error zero, for every
configuration and every challenge oracle. If the three identities of `inputLanguage` hold on the
attached oracle data, the honest prover's run
passes every check, and its output claims are in `outputLanguage`: the reported values are the
true openings at $(a_{\rm ram}, p, r_5)$. The error is zero because the verifier samples no
prime and every check is an identity of the honest values. -/
def ValueEvaluationComplete : Prop :=
  ∀ (config : ValueConfig)
    (oracle : StatefulOracle unifSpec
      (challengeSpec oracleRoles (valueEvaluationProtocolSpec config.logT config.portCount))),
    (Choreo.oracleReduction (Value.protocol config)).completeness oracle
      {claim | claim.1 ∈ inputLanguage config} {claim | claim.1 ∈ outputLanguage config} 0

/-- **Round-by-round soundness of the value evaluation.** For every configuration, the verifier of
`Value.protocol` with uniform challenges is round-by-round sound from `inputLanguage` (the three
history identities hold on the attached oracle data) to `outputLanguage` (the reported values are
the true openings at the reported point), with the error of each challenge given by `valueEvaluationRoundError`: $1/q$ for each
coefficient pair and $4/q$ for each Sum-check challenge, $q = 2^{128}$. Informally: if one of the
three input claims is false, the verifier accepts with true output values only if some
challenge is bad, and each challenge is bad with probability at most its error. Acceptance alone
does not make the values true: `memory.bytecode` checks `rdWa` and `store`, and `reduce/cycles`
checks `inc` and `ramRa`. -/
def ValueEvaluationRoundByRoundSound : Prop :=
  ∀ config : ValueConfig,
    (Choreo.oracleVerifier (Value.protocol config)).rbrSoundness
      (inputLanguage config) (outputLanguage config)
      (valueEvaluationRoundError config.logT config.portCount)

/-- **Round-by-round knowledge soundness of the value evaluation**, with the same uniform
challenges and the same error of each challenge (`valueEvaluationRoundError`) as
`ValueEvaluationRoundByRoundSound`. The input and output relations are the languages with an
empty auxiliary witness (`Unit`): the committed data is attached to every claim as oracle data,
so there is nothing left to extract. This is therefore no stronger than
`ValueEvaluationRoundByRoundSound`. It does not say that a witness can be extracted from a
commitment. -/
def ValueEvaluationKnowledgeSound : Prop :=
  ∀ config : ValueConfig,
    (Choreo.oracleVerifier (Value.protocol config)).rbrKnowledgeSoundness
      (fun input (_ : Unit) => input ∈ inputLanguage config)
      (fun _ _ output (_ : Unit) => output ∈ outputLanguage config)
      (valueEvaluationRoundError config.logT config.portCount)

/-- **On an interface record, the value evaluation keeps the record and appends its output.** Let
`R` be the type of the preceding interface record and `view` what the batch reads from it. For
every record, oracle data and transcript, `Value.recordProtocol` makes the same checks as
`Value.protocol` on the projected input (`projectInput`). Its output is the whole record,
unchanged, with the protocol's claims appended (`updateOutput`), the oracle data is unchanged, and
the pending output that the updated record asserts (`pendingOutput`) is the protocol's output.
So `recordOutputLanguage` holds of the updated record exactly when the protocol's output is in
`outputLanguage` and the carried predicate holds of the record. -/
def RecordEvaluationKeepsRecord : Prop :=
  ∀ (config : ValueConfig) (R : Type) (view : UpstreamView config R) (record : R)
    (witness : config.Oracle.Data)
    (transcript : OracleTranscript (valueEvaluationProtocolSpec config.logT config.portCount)),
    let inner := (Value.protocol config (projectInput view record)).eval witness transcript
    let outer := (recordProtocol config view record).eval witness transcript
    outer.1 = inner.1 ∧ outer.2.1 = updateOutput record inner.2.1 ∧ outer.2.2 = witness ∧
      pendingOutput view outer.2.1 = inner.2.1

/-- **Completeness on interface records**, in ArkLib's sense with error zero, for every
configuration, record type `R`, view `view`, carried predicate `Carried` and challenge oracle. If
the projected input is in `inputLanguage` and `Carried` holds of the record and the oracle data,
the honest prover's run passes every check, its appended claims are the true openings, and
`Carried` still holds. -/
def RecordComplete : Prop :=
  ∀ (config : ValueConfig) (R : Type) (view : UpstreamView config R)
    (Carried : R → config.Oracle.Data → Prop)
    (oracle : StatefulOracle unifSpec
      (challengeSpec oracleRoles (valueEvaluationProtocolSpec config.logT config.portCount))),
    (Choreo.oracleReduction (recordProtocol config view)).completeness oracle
      {claim | claim.1 ∈ recordInputLanguage config view Carried}
      {claim | claim.1 ∈ recordOutputLanguage config view Carried} 0

/-- **Round-by-round soundness on interface records**, with the same uniform challenges and the
same error of each challenge (`valueEvaluationRoundError`) as `ValueEvaluationRoundByRoundSound`.
For every configuration, record type `R`, view `view` and carried predicate `Carried`, the
verifier of `Value.recordProtocol` is round-by-round sound from `recordInputLanguage` to
`recordOutputLanguage`. `Carried` stands for the pending claims of earlier batches that this batch
does not consume, the deferred residuals and `haltCheck`: the batch keeps the record and the
oracle data, so a record outside `Carried` never reaches the output language. This is the
statement that `Choreo.rbrSoundnessUsing_bind` composes, with the same intermediate language on both
sides (`docs/reader-path.md`). -/
def RecordRoundByRoundSound : Prop :=
  ∀ (config : ValueConfig) (R : Type) (view : UpstreamView config R)
    (Carried : R → config.Oracle.Data → Prop),
    (Choreo.oracleVerifier (recordProtocol config view)).rbrSoundness
      (recordInputLanguage config view Carried) (recordOutputLanguage config view Carried)
      (valueEvaluationRoundError config.logT config.portCount)

/-- **The executable verifier of the value evaluation refines the protocol's verifier.** Let the
executable input `executableInput` match the protocol input `input` (`InputMatches`: the same
claims and points, with the input-word evaluation and the protection weight computed as
`memory.read` computes them). If replaying `Verifier.Stages.Memory.Value.run admitted
executableInput message` on the challenge list `challenges` accepts with draws `draws`, output
`output` and leftover challenges `unusedChallenges`, then the verifier of `Value.protocol` on the
RV64I configuration (`ValueConfig.native`), on the same message and draws (`valueTranscript`)
and for every attached witness table `witness`, passes every check, outputs the same points and values
(`protocolOutput`), and leaves the table unchanged. The leftover challenges belong to later
stages. -/
def ValueEvaluationRefines : Prop :=
  ∀ (admitted : Admitted) (input : ValueInput (ValueConfig.native admitted))
      (executableInput : In admitted.logKRam admitted.logT) (message : Msg admitted.logT)
      (challenges : List F128) (draws : Draws admitted.logT)
      (output : Out admitted.logKRam admitted.logT) (witness : BitTable admitted)
      (unusedChallenges : List F128),
    InputMatches admitted input executableInput →
    (run admitted executableInput message).runReplay challenges =
      .ok ((draws, output), unusedChallenges) →
    let evaluation := (Value.protocol (ValueConfig.native admitted) input).eval witness
        (valueTranscript message draws)
    (∀ check ∈ evaluation.1, check.holds = true) ∧
      evaluation.2.1 = protocolOutput admitted output ∧ evaluation.2.2 = witness

/-- **The executable verifier of the value evaluation and the protocol's verifier make the same
decision.** Let `executableInput` match `input` (`InputMatches`). Replay
`Verifier.Stages.Memory.Value.run admitted executableInput message` on the challenge list
`challenges`, and suppose that its draws succeed in turn: $\gamma_v$, $\gamma_f$, $\beta_R$,
$\beta_M$, then the $t$ Sum-check rounds from the starting claim
$\beta_R \mathrm{in}_R + \beta_M \mathrm{in}_M$, ending with the claim `finalClaim` and the round
challenges. Then for every attached witness table `witness`, the replay accepts exactly when
every check of the protocol's verifier on the RV64I configuration, on the same message and
draws, passes. On acceptance it returns the draws, the protocol's output (`replayOutput`) and the
leftover challenges `unusedChallenges`. Otherwise it rejects with the terminal mismatch
`outputMismatch 5`.

The premises say only that the replay supplies every required draw, with the shape of each
grinding nonce enforced. None of them mentions the terminal check, so the statement covers both
acceptance and rejection at that check. Replay does not check the proof of work: only
`runDuplex` does. -/
def ValueEvaluationDecisionAgreement : Prop :=
  ∀ (admitted : Admitted) (input : ValueInput (ValueConfig.native admitted))
      (executableInput : In admitted.logKRam admitted.logT) (message : Msg admitted.logT)
      (witness : BitTable admitted) (draws : Draws admitted.logT) (finalClaim : F128)
      (challenges afterγv afterγf afterβR afterβM unusedChallenges : List F128),
    InputMatches admitted input executableInput →
    (challenge (ε := StageError)).runReplay challenges = .ok (draws.γv, afterγv) →
    (challenge (ε := StageError)).runReplay afterγv = .ok (draws.γf, afterγf) →
    (challenge (ε := StageError)).runReplay afterγf = .ok (draws.βR, afterβR) →
    (challenge (ε := StageError)).runReplay afterβR = .ok (draws.βM, afterβM) →
    (rounds (ε := StageError) admitted.logT 4
        (draws.βR * executableInput.registersVal + draws.βM *
          ramInput executableInput (ramInitialImage admitted executableInput) draws.γv draws.γf)
        message.rounds message.nonces).runReplay afterβM =
      .ok ((finalClaim, draws.rounds), unusedChallenges) →
    let evaluation := (Value.protocol (ValueConfig.native admitted) input).eval witness
        (valueTranscript message draws)
    (run admitted executableInput message).runReplay challenges =
      if evaluation.1.all (fun check => check.holds) then
        .ok ((draws, replayOutput admitted evaluation.2.1), unusedChallenges)
      else .error (.stage (.outputMismatch 5))

/-- **The input language as claims about the machine tables.** On the RV64I configuration
(`ValueConfig.native`), the three identities of `inputLanguage` hold exactly when the three input
claims are the true openings of the machine model's tables on the attached witness table:
* `registersVal` is the multilinear extension of `Tables.regVal` at $(a_{\rm reg}, p, r_4)$;
* `ramVal` is the multilinear extension of `Tables.protectedRamVal`, with the admitted protected
  words and the draw $\gamma_p$, at $(a_{\rm ram}, p, r_4)$. The pending value claim keeps the
  protection term $\gamma_p C(k) \mathrm{Store}(j) \mathrm{Inc}(i, j)$ that `memory.read` adds;
* `ramFinal` is the multilinear extension of `Tables.ramFinal` at $(a_{\rm ram}, p)$.

The statement has no premise: each table is a sum over earlier cycles, and its multilinear
extension in the cycle index is the sum weighted by $\mathrm{lt}(j, r_4)$. The value evaluation
binds only fresh cycle coordinates, so the deferred residuals of the interface record (the chunk
mirror, the entry and output conditions, and the protected-write residual) are carried through it
unchanged and do not appear here. -/
def InputLanguageIffValueClaims : Prop :=
  ∀ (admitted : Admitted) (input : ValueInput (ValueConfig.native admitted))
    (witness : BitTable admitted),
    (input, witness) ∈ inputLanguage (ValueConfig.native admitted) ↔
      (input.registersVal = EvalContext.mleAt input.aReg fun register =>
          EvalContext.mleAt input.p fun bit => EvalContext.mleAt input.r₄ fun cycle =>
            Tables.regVal admitted.widths (fieldTable witness) admitted.pub register bit cycle) ∧
        (input.ramVal = EvalContext.mleAt input.aRam fun word =>
          EvalContext.mleAt input.p fun bit => EvalContext.mleAt input.r₄ fun cycle =>
            Tables.protectedRamVal admitted.widths (fieldTable witness) admitted.pub
              admitted.protectedWords input.γp word bit cycle) ∧
        input.ramFinal = EvalContext.mleAt input.aRam fun word =>
          EvalContext.mleAt input.p fun bit =>
            Tables.ramFinal admitted.widths (fieldTable witness) admitted.pub word bit

/-- **The input language as claims about the port-aware tables.** For every configuration, the
three identities of `inputLanguage` hold exactly when the three input claims are the true
openings of the trace columns' tables with the port writes added:
* `registersVal` is the multilinear extension of `Tables.regVal` at $(a_{\rm reg}, p, r_4)$, since
  port writes do not touch registers;
* `ramVal` is the multilinear extension of `portRamValTable` at $(a_{\rm ram}, p, r_4)$: the
  protected value table plus the port writes of earlier cycles;
* `ramFinal` is the multilinear extension of `portRamFinalTable` at $(a_{\rm ram}, p)$: the final
  table plus every port write.

RAM before cycle $j$ is then
$M_j = M_0 + \sum_{j' < j} (\mathrm{RamRa} \cdot \mathrm{Store} \cdot \mathrm{Inc} +
\sum_P \mathrm{WA}_P)[\cdot, j']$ (`docs/arklib-model/mask3-ports.md`, memory identities). With
no port write table the port sums are empty and the statement is `InputLanguageIffValueClaims`. -/
def InputLanguageIffPortValueClaims : Prop :=
  ∀ (config : ValueConfig) (input : ValueInput config) (witness : config.Oracle.Data),
    (input, witness) ∈ inputLanguage config ↔
      (input.registersVal = EvalContext.mleAt input.aReg fun register =>
          EvalContext.mleAt input.p fun bit => EvalContext.mleAt input.r₄ fun cycle =>
            Tables.regVal config.widths (config.trace witness) config.pub register bit cycle) ∧
        (input.ramVal = EvalContext.mleAt input.aRam fun word =>
          EvalContext.mleAt input.p fun bit => EvalContext.mleAt input.r₄ fun cycle =>
            portRamValTable config input.γp witness word bit cycle) ∧
        input.ramFinal = EvalContext.mleAt input.aRam fun word =>
          EvalContext.mleAt input.p fun bit => portRamFinalTable config witness word bit

end BinaryJoltQed.Piop.Memory.Value
