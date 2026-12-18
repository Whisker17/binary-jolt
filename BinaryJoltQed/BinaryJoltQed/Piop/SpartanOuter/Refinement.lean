import BinaryJoltQed.Piop.CubicRounds
import BinaryJoltQed.Piop.SpartanOuter.Protocol

/-!
# Agreement with the executable verifier of Spartan's outer Sum-check

The executable verifier `Verifier.Stages.SpartanOuter.run` mirrors the Rust stage. Replayed on a
list of challenges, it either accepts with its draws and outputs, or rejects. This file shows that
it makes the same decision and returns the same outputs as the verifier of `spartanOuter` on the
same messages and challenges.

The executable verifier also draws the equality point through the vector schedule and reads a
grinding nonce in each Sum-check round. Replay checks only the shape of each nonce: present
exactly when the difficulty is nonzero, and in range. Only `runDuplex`, which runs the hash sponge, checks the proof of work. These steps
belong to the Fiat–Shamir and grinding layers and have no counterpart in the protocol.

## Main definitions

* `spartanOuterTranscript`: the protocol's transcript built from the executable verifier's
  messages and draws.
* `protocolOutput`, `replayOutput`: the conversions between the two verifiers' outputs.
* `SpartanOuterRefines`: every accepting replay of the executable verifier passes every check of
  the interactive verifier with the same outputs.
* `SpartanOuterDecisionAgreement`: once the executable verifier has drawn all its challenges, it
  accepts exactly when the interactive verifier does, with the same outputs, and otherwise rejects at
  the final check.

## Main results

* `spartanOuter_refines`: proof of `SpartanOuterRefines`.
* `spartanOuter_decision_agreement`: proof of `SpartanOuterDecisionAgreement`.
* `run_replay_draws`, `spartanOuter_decision_agreement_of_run_replay`: an accepting replay
  supplies the three premises of `SpartanOuterDecisionAgreement`.
-/

noncomputable section

namespace BinaryJoltQed.Piop.SpartanOuter

open Interactive Interaction Sumcheck
open BinaryJoltQed.Verifier BinaryJoltQed.Verifier.Transcript BinaryJoltQed.Verifier.Stages
open BinaryJoltQed.Verifier.Stages.SpartanOuter
open BinaryJoltQed.Verifier.Sumcheck (rounds)

/-- The transcript of `spartanOuter` built from the executable verifier's message `message` and
draws `draws`: the equality point $\tau$, the batching coefficient $\beta$, the compressed round
messages paired with the round challenges (`roundTranscript`), and the three factor values.
`crates/binary-jolt-verifier/src/verifier/outer.rs::verify_outer_stream` -/
def spartanOuterTranscript {logCycles : ℕ} (message : SpartanOuter.Msg logCycles)
    (draws : Draws logCycles) : OracleTranscript (spartanOuterProtocolSpec logCycles) :=
  Generic.Transcript.append (eqPointProtocolSpec F128 (6 + logCycles))
    (fun _ => PFunctor.FreeM.append (scaleProtocolSpec F128) fun _ =>
      PFunctor.FreeM.append (cubicCodec.sumcheckProtocolSpec (6 + logCycles)) fun _ =>
        factorProtocolSpec F128)
    ⟨(fun index => draws.τ[index]), ⟨⟩⟩ <|
  Generic.Transcript.append (scaleProtocolSpec F128)
    (fun _ => PFunctor.FreeM.append (cubicCodec.sumcheckProtocolSpec (6 + logCycles)) fun _ =>
      factorProtocolSpec F128) ⟨draws.β, ⟨⟩⟩ <|
    Generic.Transcript.append (cubicCodec.sumcheckProtocolSpec (6 + logCycles))
      (fun _ => factorProtocolSpec F128) (roundTranscript message.rounds draws.rounds)
      ⟨message.values.az, message.values.bz, message.values.cz, ⟨⟩⟩

/-- The executable verifier's output as an output of `spartanOuter`: the point of round
challenges and the three factor values. The vector schedule in the executable output has no
counterpart in the protocol and is dropped. -/
def protocolOutput (admitted : Admitted) (output : Out admitted.logT) :
    FixedCoordinates admitted 0 × F128 × F128 × F128 :=
  (⟨output.outerPoint.toList, by simp⟩, factorTriple output.values)

/-- Substitution appends the remaining challenges in draw order after the fixed coordinates.
The length of the challenge vector equals the number of free variables. -/
private theorem fixed_point (admitted : Admitted) {remaining : ℕ}
    (challenges : Fin remaining → F128) (fixed : FixedCoordinates admitted remaining) :
    ((constraintSummand admitted).fixStmts challenges fixed).val =
      fixed.val ++ List.ofFn challenges := by
  induction remaining with
  | zero => simp only [List.ofFn_zero, List.append_nil]; rfl
  | succ remaining inductionHypothesis =>
    refine (inductionHypothesis (Fin.tail challenges) ⟨fixed.val ++ [challenges 0],
      Spartan.length_append_singleton_add _ _ fixed.property⟩).trans ?_
    simp only [List.ofFn_succ, List.append_assoc, List.singleton_append]
    rfl

/-- Each substitution changes the point alone, leaving the attached witness table unchanged. -/
private theorem fixed_table (admitted : Admitted) {remaining : ℕ}
    (challenges : Fin remaining → F128) (bits : BitTable admitted) :
    ((constraintSummand admitted).fixOracles challenges).f bits = bits := by
  induction remaining with
  | zero => rfl
  | succ remaining inductionHypothesis => exact inductionHypothesis (Fin.tail challenges)

/-- Over the binary field, the executable equality weight on two points of length $n$
equals the product of the affine equality factors used in Sum-check. -/
private theorem equality_weight {n : ℕ} (point challenges : Vector F128 n) :
    eqPoint point challenges = ∏ index : Fin n,
      (point[index] * challenges[index] + (1 - point[index]) * (1 - challenges[index])) := by
  rw [eqPoint, ← ofFn_getElem_eq_toList point, ← ofFn_getElem_eq_toList challenges,
    Exec.ltEqFast_eq, Protocol.eq_eq_eqTilde, MvPolynomial.eqTilde_eq_prod]

/-- Distributing the equality weight turns the protocol's check $s = \beta e (a b + c)$ into the
executable verifier's form $s = \beta (e a b + e c)$. -/
private theorem factor_equation_iff {F : Type} [Field F]
    (coefficient equalityWeight claimedSum first second third : F) :
    claimedSum = coefficient * equalityWeight * (first * second + third) ↔
    claimedSum = coefficient * (equalityWeight * first * second + equalityWeight * third) := by
  have hExpand : coefficient * equalityWeight * (first * second + third) =
      coefficient * (equalityWeight * first * second + equalityWeight * third) := by
    rw [mul_assoc, mul_add equalityWeight, ← mul_assoc equalityWeight]
  rw [hExpand]

/-- After the equality point and the coefficient, Sum-check starts at zero with the
coefficient as its scalar weight. The final messages do not change the table. -/
private theorem protocol_evaluation (admitted : Admitted)
    (message : SpartanOuter.Msg admitted.logT) (draws : Draws admitted.logT)
    (bits : BitTable admitted) :
    let evaluation := (spartanOuter admitted (initialStatement admitted)).eval bits
      (spartanOuterTranscript message draws)
    ((∀ check ∈ evaluation.1, check.holds = true) ↔
      claims message draws (Fin.last _) = expected draws.β draws.τ draws.rounds message.values) ∧
    evaluation.2 = ((⟨draws.rounds.toList, by simp⟩, factorTriple message.values), bits) := by
  let summand := constraintSummand admitted
  let count := 6 + admitted.logT
  let weighted : summand.eqWeighted.Stmt count :=
    (initialStatement admitted, draws.β * 1, fun index => draws.τ[index])
  have hRounds := cubic_rounds_agree summand.eqWeighted (draws.β * 0) weighted bits
    message.rounds draws.rounds
  have hPoint : summand.fixStmts (fun index => draws.rounds[index]) (initialStatement admitted) =
      (⟨draws.rounds.toList, by simp⟩ : FixedCoordinates admitted 0) := by
    apply Subtype.ext
    erw [fixed_point admitted, ofFn_getElem_eq_toList]
    rfl
  generalize hRoundEvaluation :
    (summand.eqWeighted.sumcheckWith ![0, 1] cubicCodec count Unit (draws.β * 0, weighted)).eval
      bits (roundTranscript message.rounds draws.rounds) = result at hRounds
  obtain ⟨checks, finalClaim, table⟩ := result
  obtain ⟨hChecks, hOutput⟩ := hRounds
  dsimp only at hOutput hChecks
  unfold weighted at hOutput
  rw [summand.eqWeighted_fixStmts, summand.fixOracles_eqWeighted, hPoint, mul_one,
    ← equality_weight, fixed_table] at hOutput
  cases hOutput
  dsimp only
  rw [eval_spartanOuter]
  dsimp only [spartanOuterTranscript]
  erw [Choreo.eval_bind, Summand.eval_drawEqPoint]
  dsimp only
  erw [Choreo.eval_bind, eval_scaleClaim]
  dsimp only
  erw [Choreo.eval_bind, hRoundEvaluation]
  dsimp only
  have hFactors := eval_reportFactors summand "spartan outer" (factorTripleAt admitted)
    (claims message draws (Fin.last _)) ⟨draws.rounds.toList, by simp⟩
    (draws.β * eqPoint draws.τ draws.rounds) Fin.elim0 bits
    message.values.az message.values.bz message.values.cz
  refine ⟨?_, hFactors.2⟩
  rw [List.nil_append, List.nil_append, List.forall_mem_append, and_iff_right hChecks]
  exact hFactors.1.trans (factor_equation_iff _ _ _ _ _ _)

/-- **The executable verifier of Spartan's outer Sum-check refines the interactive verifier.** If
replaying `SpartanOuter.run admitted input message` on the challenge list `challenges` accepts
with draws `draws`, output `output` and leftover challenges `unused`, then the interactive verifier,
on the same message and the same draws (`spartanOuterTranscript`) and for every attached witness
table `bits`, passes every check, outputs the same point and factor values (`protocolOutput`), and
leaves the table unchanged. The one premise is the accepting replay. The leftover challenges
belong to later stages. -/
def SpartanOuterRefines : Prop :=
  ∀ (admitted : Admitted) (input : In) (message : SpartanOuter.Msg admitted.logT)
      (challenges : List F128) (draws : Draws admitted.logT) (output : Out admitted.logT)
      (bits : BitTable admitted) (unusedChallenges : List F128),
    (run admitted input message).runReplay challenges = .ok ((draws, output), unusedChallenges) →
    let evaluation :=
      (spartanOuter admitted (initialStatement admitted)).eval bits
        (spartanOuterTranscript message draws)
    (∀ check ∈ evaluation.1, check.holds = true) ∧
      evaluation.2.1 = protocolOutput admitted output ∧ evaluation.2.2 = bits

/-- Every accepting replay of the executable verifier of Spartan's outer Sum-check passes every
check of the interactive verifier with the same outputs, for every attached witness table. Acceptance
does not show that the reported values are true. Later batches must check the three reported
values. For a false input zero-check, acceptance with three true values requires a bad challenge,
with the per-challenge bounds of `SpartanOuterRoundByRoundSound`. -/
theorem spartanOuter_refines : SpartanOuterRefines := by
  intro admitted input message challenges draws output bits unused hReplay
  obtain ⟨⟨_, _, hRounds⟩, hValues, hPoint⟩ := run_replay hReplay
  obtain ⟨hDecision, hResult⟩ := protocol_evaluation admitted message draws bits
  refine ⟨hDecision.mpr (rounds_claimChain hRounds), ?_⟩
  dsimp only [protocolOutput]
  rw [hResult]
  exact ⟨Prod.ext (Subtype.ext (congrArg Vector.toList hPoint.symm))
    (congrArg factorTriple hValues.symm), rfl⟩

/-- An output of `spartanOuter` as an output of the executable verifier: the point and the three
factor values, with the vector schedule `schedule`, which the protocol does not have and the
caller supplies. -/
def replayOutput (admitted : Admitted) (schedule : Grinding.VectorVerifier)
    (reported : FixedCoordinates admitted 0 × F128 × F128 × F128) : Out admitted.logT :=
  let (point, first, second, third) := reported
  ⟨⟨first, second, third⟩, ⟨point.val.toArray, by simpa using point.property⟩, schedule⟩

/-- **The executable verifier of Spartan's outer Sum-check and the interactive verifier make the same
decision.** Replay `SpartanOuter.run admitted input message` on the challenge list `challenges`.
Suppose that its three groups of draws succeed in turn: the equality point $\tau$ through the vector
schedule, leaving the schedule `schedule`; the batching coefficient $\beta$; and the Sum-check
rounds, ending with the claim `finalClaim` and the round challenges. Then for every attached witness
table `bits`,
the replay accepts exactly when every check of the interactive verifier on the same message and draws
passes. On acceptance it returns the draws, the protocol's output (`replayOutput`) and the leftover
challenges `unusedChallenges`. Otherwise it rejects with the final-check mismatch
`outputMismatch 1`.

The three premises say that the vector schedule and the replay supply every required draw, with
the shape of each grinding nonce enforced. They exclude only the rejections that the protocol cannot
express: a failure of the vector schedule, a grinding nonce of the wrong shape, or a draw that the
challenge list cannot supply. Replay does not check the proof of work: only `runDuplex` does, so
the agreement covers the final decision after these draws and says nothing about the proof of
work. None of the premises mentions the final check $s = \beta \, \mathrm{eq}(\tau, r) (a b + c)$,
so the statement covers both acceptance and rejection at that check. -/
def SpartanOuterDecisionAgreement : Prop :=
  ∀ (admitted : Admitted) (input : In) (message : SpartanOuter.Msg admitted.logT)
      (bits : BitTable admitted) (draws : Draws admitted.logT)
      (schedule : Grinding.VectorVerifier) (finalClaim : F128)
      (challenges challengesAfterPoint challengesAfterCoefficient unusedChallenges : List F128),
    (input.vectors.draw StageError.grinding .f2 (6 + admitted.logT)).runReplay challenges =
      .ok ((draws.τ, schedule), challengesAfterPoint) →
    (challenge (ε := StageError)).runReplay challengesAfterPoint =
      .ok (draws.β, challengesAfterCoefficient) →
    (rounds (ε := StageError) (6 + admitted.logT) 3 (draws.β * inputClaim) message.rounds
      message.nonces).runReplay challengesAfterCoefficient =
      .ok ((finalClaim, draws.rounds), unusedChallenges) →
    let evaluation :=
      (spartanOuter admitted (initialStatement admitted)).eval bits
        (spartanOuterTranscript message draws)
    (run admitted input message).runReplay challenges =
      if evaluation.1.all (fun check => check.holds) then
        .ok ((draws, replayOutput admitted schedule evaluation.2.1), unusedChallenges)
      else .error (.stage (.outputMismatch 1))

/-- Once the executable verifier of Spartan's outer Sum-check has drawn all its challenges, it
accepts exactly when the interactive verifier does, with the same outputs, and otherwise rejects at the
final check. -/
theorem spartanOuter_decision_agreement : SpartanOuterDecisionAgreement := by
  intro admitted input message bits draws schedule finalSum challenges afterPoint afterCoefficient
    unused hPoint hCoefficient hRounds
  obtain ⟨hDecision, hResult⟩ := protocol_evaluation admitted message draws bits
  have hFinal : claims message draws (Fin.last _) = finalSum := rounds_claimChain hRounds
  rw [hFinal] at hDecision
  dsimp only
  simp only [List.all_eq_true, hDecision, hResult, replayOutput, factorTriple,
    Vector.toArray_toList]
  unfold run
  simp only [FS.runReplay_bind, absorbMsg, FS.runReplay, hPoint, hCoefficient, hRounds]
  split <;> rfl

/-- **An accepting replay splits into its three groups of draws.** If replaying
`SpartanOuter.run admitted input message` on the challenge list `challenges` accepts with draws
`draws`, output `output` and leftover challenges `unusedChallenges`, then the three groups of draws
succeed in turn: the equality point $\tau$ through the input vector schedule, leaving the output
schedule `output.vectors`; the batching coefficient $\beta$; and the Sum-check rounds, ending at the
claim `expected draws.β draws.τ draws.rounds message.values` with the round challenges
`draws.rounds`
and leaving the same `unusedChallenges`. These are the three premises of
`SpartanOuterDecisionAgreement`. -/
theorem run_replay_draws {admitted : Admitted} {input : In}
    {message : SpartanOuter.Msg admitted.logT} {draws : Draws admitted.logT}
    {output : Out admitted.logT} {challenges unusedChallenges : List F128}
    (hReplay : (run admitted input message).runReplay challenges =
      .ok ((draws, output), unusedChallenges)) :
    ∃ challengesAfterPoint challengesAfterCoefficient,
      (input.vectors.draw StageError.grinding .f2 (6 + admitted.logT)).runReplay challenges =
          .ok ((draws.τ, output.vectors), challengesAfterPoint) ∧
        (challenge (ε := StageError)).runReplay challengesAfterPoint =
          .ok (draws.β, challengesAfterCoefficient) ∧
        (rounds (ε := StageError) (6 + admitted.logT) 3 (draws.β * inputClaim) message.rounds
          message.nonces).runReplay challengesAfterCoefficient =
          .ok ((expected draws.β draws.τ draws.rounds message.values, draws.rounds),
            unusedChallenges) := by
  unfold run at hReplay
  simp only [FS.runReplay_bind, absorbMsg, FS.runReplay] at hReplay
  split at hReplay
  · rename_i pointDraw afterPoint hPoint
    obtain ⟨τ, schedule⟩ := pointDraw
    dsimp only at hReplay
    split at hReplay
    · rename_i β afterCoefficient hCoefficient
      split at hReplay
      · rename_i roundsResult tail hRounds
        obtain ⟨finalClaim, roundChallenges⟩ := roundsResult
        dsimp only at hReplay
        split at hReplay
        · rename_i hFinal
          cases hReplay
          exact ⟨afterPoint, afterCoefficient, hPoint, hCoefficient, hFinal ▸ hRounds⟩
        · cases hReplay
      · cases hReplay
    · cases hReplay
  · cases hReplay

/-- **The decision agreement at an accepting replay.** If replaying
`SpartanOuter.run admitted input message` on `challenges` accepts with draws `draws`, output
`output` and leftover challenges `unusedChallenges`, then `run_replay_draws` discharges the three
premises of `SpartanOuterDecisionAgreement` with the schedule `output.vectors`. Hence for every
attached witness table `bits`, the replay accepts with the protocol's output (`replayOutput`) when
every check of the interactive verifier on the same message and draws passes, and rejects with
`outputMismatch 1` otherwise. -/
theorem spartanOuter_decision_agreement_of_run_replay {admitted : Admitted} {input : In}
    {message : SpartanOuter.Msg admitted.logT} {draws : Draws admitted.logT}
    {output : Out admitted.logT} {challenges unusedChallenges : List F128}
    (hReplay : (run admitted input message).runReplay challenges =
      .ok ((draws, output), unusedChallenges))
    (bits : BitTable admitted) :
    let evaluation :=
      (spartanOuter admitted (initialStatement admitted)).eval bits
        (spartanOuterTranscript message draws)
    (run admitted input message).runReplay challenges =
      if evaluation.1.all (fun check => check.holds) then
        .ok ((draws, replayOutput admitted output.vectors evaluation.2.1), unusedChallenges)
      else .error (.stage (.outputMismatch 1)) := by
  obtain ⟨afterPoint, afterCoefficient, hPoint, hCoefficient, hRounds⟩ :=
    run_replay_draws hReplay
  exact spartanOuter_decision_agreement admitted input message bits draws output.vectors
    (expected draws.β draws.τ draws.rounds message.values) challenges afterPoint afterCoefficient
    unusedChallenges hPoint hCoefficient hRounds

end BinaryJoltQed.Piop.SpartanOuter
