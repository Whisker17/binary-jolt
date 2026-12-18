import BinaryJoltQed.Piop.Integer.Proofs.Stage.Planned
import BinaryJoltQed.Piop.Integer.Proofs.Stage.Checks
import BinaryJoltQed.Piop.Integer.Proofs.Stage.Split
import BinaryJoltQed.Piop.Integer.Proofs.Stage.Prefix
import BinaryJoltQed.Piop.Integer.StageStatements

/-!
# Proofs for the configured front and its intermediate claims

## Main definitions

The propositions are in `Piop/Integer/StageStatements.lean`.

## Main results

* `prefix_complete`: `PrefixComplete`.
* `prefix_round_by_round_sound`: `PrefixRoundByRoundSound`.
* `prefix_knowledge_sound`: `PrefixKnowledgeSound`.
* `partials_complete`: `PartialsComplete`.
* `partials_round_by_round_sound`: `PartialsRoundByRoundSound`.
* `partials_knowledge_sound`: `PartialsKnowledgeSound`.
* `exponentChecks_complete`: `ExponentChecksComplete`.
* `exponentChecks_round_by_round_sound`: `ExponentChecksRoundByRoundSound`.
* `exponentChecks_knowledge_sound`: `ExponentChecksKnowledgeSound`.
* `idealStage_perfectly_complete`: `IdealStagePerfectlyComplete`.
* `idealStage_round_by_round_sound`: `IdealStageRoundByRoundSound`.
* `idealStage_knowledge_sound`: `IdealStageKnowledgeSound`.
* `plannedReplay_refines`: `PlannedReplayRefines`.
* `primitive_source_value`: `PrimitiveSourceValue`.
* `sourceSplit_reconstructs`: `SourceSplitReconstructs`.
* `configuredFront_agrees_ideal`: `ConfiguredFrontAgreesIdeal`.
-/

namespace BinaryJoltQed.Piop.Integer

open Interactive Interaction OracleComp
open scoped ENNReal

/-- The modular prefix supplies an admissible query. -/
theorem prefix_complete : PrefixComplete := by
  exact StageProof.complete_prefix

/-- The modular prefix is round-by-round sound into the admissible query language. -/
theorem prefix_round_by_round_sound : PrefixRoundByRoundSound := by
  intro stage source large
  exact StageProof.restrict_output _ (frontContext_bitzFront_round_by_round_sound _
    (StageProof.context stage) source large) (StageProof.query_sub stage)

/-- Knowledge soundness of the prefix. -/
theorem prefix_knowledge_sound : PrefixKnowledgeSound := by
  intro stage source large
  exact Choreo.rbrKnowledgeSoundnessUsing_of_rbrSoundnessUsing (prefix_round_by_round_sound stage source large)

/-- The honest auxiliary message contains the partials of the pending query. -/
theorem partials_complete : PartialsComplete := by
  rintro stage ⟨statement, data⟩ ⟨⟩ valid obs possible
  simp only [Choreo.jointRun, IntegerStage.sendPartials, auxiliarySend, Choreo.withInputOracles,
    Choreo.jointRunAux, mem_support_bind_iff, Choreo.support_liftUnif,
    Choreo.support_simulateQ_liftChalOracle, mem_support_pure_iff] at possible
  obtain ⟨_, rfl, _, rfl, rfl⟩ := possible
  exact ⟨rfl, valid, rfl⟩

/-- The auxiliary message alone cannot repair a false query. -/
theorem partials_round_by_round_sound : PartialsRoundByRoundSound := by
  intro stage
  rw [Choreo.rbrSoundness_iff_uniformDraw, OracleVerifier.rbrSoundnessUsing_iff]
  refine ⟨{
    toFun := fun _ _ input => input ∈ stage.queryLanguage
    emptyTranscript := fun _ h => h
    proverMove := fun _ _ _ _ h _ => h
    fullTranscript := ?_ }, ?_⟩
  · rintro path history ⟨statement, data⟩ outside accepted
    rw [Choreo.oracleVerifier_validAcceptance_iff] at accepted
    exact outside accepted.2
  · intro input outside move next path receiver history
    exact le_of_eq (prEvent_eq_zero_of_forall_not _ _ fun _ h => outside h.2)

/-- Knowledge soundness of the auxiliary send. -/
theorem partials_knowledge_sound : PartialsKnowledgeSound := by
  intro stage
  exact Choreo.rbrKnowledgeSoundnessUsing_of_rbrSoundnessUsing (partials_round_by_round_sound stage)

/-- The exponent checks are perfectly complete on the honest partial sums. -/
theorem exponentChecks_complete : ExponentChecksComplete := by
  apply StageProof.complete_of_binding
  intro stage query data pos fit valid tables outcome run
  obtain ⟨verdict, _, claims⟩ := StageChecks.complete stage data query pos fit valid
    ((), stage.bits data, tables) () rfl outcome run
  have kept : outcome.2.1.1.2 = (stage.bits data, tables) :=
    (congrArg Prod.snd (Choreo.jointRunAux_claim_eq_evalClaim _ _ _ _ _ run)).trans
      (StageProof.keep_argument stage query _ outcome.1)
  rw [kept] at claims
  exact ⟨verdict, claims⟩

/-- A sound script that preserves its oracles yields bounded events for each false input. -/
private theorem events_of_sound {B : OracleBundle} {T : Type} {p : OracleProtocolSpec}
    {script : StageProof.Script B T p} {input : Set (Unit × B.Data)}
    {output : Set (T × B.Data)} {draw : QueryImpl (challengeSpec oracleRoles p) ProbComp}
    {err : ChallengeNode oracleRoles p → ℝ≥0∞} {d : B.Data} {P : T → Prop}
    (sound : (Choreo.oracleVerifier fun _ : Unit => script).rbrSoundnessUsing input output draw err)
    (outside : ((), d) ∉ input) (keeps : StageProof.Keeps script)
    (holds : ∀ x, P x → (x, d) ∈ output) :
    ∃ bad : BadEventTree oracleRoles p, bad.Bounded draw err ∧
      ∀ tr, StageProof.Valid script d P tr → bad.Occurs tr := by
  obtain ⟨state, bounded⟩ := (OracleVerifier.rbrSoundnessUsing_iff _ _ _ _ _).mp sound
  obtain ⟨bad, events⟩ := StageProof.events p state (bounded ((), d) outside)
  obtain ⟨budget, terminal⟩ := events (fun h => outside (state.emptyTranscript _ h))
  refine ⟨bad, budget, fun tr valid => terminal tr ?_⟩
  rw [Choreo.oracleVerifier_validAcceptance_iff, keeps]
  exact ⟨valid.1, holds _ valid.2⟩

/-- The exponent checks are round-by-round sound on arbitrary partial tables. -/
theorem exponentChecks_round_by_round_sound : ExponentChecksRoundByRoundSound := by
  apply StageProof.sound_of_binding
  intro stage query data tables pos fit outside
  exact events_of_sound (B := logicalOracles stage.plan.system stage.levels)
    (p := logicalArgumentProtocolSpec stage.levels stage.sources)
    (script := IntegerStage.bindRecordLeaves stage.plan.system stage.levels stage.catalogue.binding query)
    (P := StageProof.SplitCorrect stage data tables) (d := (stage.bits data, tables))
    (StageChecks.sound stage data query pos fit) outside (StageProof.keep_argument stage query)
    (fun _ correct => ⟨rfl, correct⟩)

/-- Knowledge soundness of the exponent checks. -/
theorem exponentChecks_knowledge_sound : ExponentChecksKnowledgeSound := by
  intro stage
  exact Choreo.rbrKnowledgeSoundnessUsing_of_rbrSoundnessUsing (exponentChecks_round_by_round_sound stage)

/-- The ideal front is perfectly complete. -/
theorem idealStage_perfectly_complete : IdealStagePerfectlyComplete := by
  intro stage interval fit
  exact (StageProof.ideal_complete stage interval fit).bind
    ((partials_complete stage).bind (exponentChecks_complete stage))

section
open Choreo PFunctor FreeM
variable {Mid Out : OracleBundle} {Q R B C : Type} {t : OracleProtocolSpec}

/-- The uniform sampler of a composition uses the two component samplers in sequence. -/
private theorem sound_bind_uniform {In : OracleBundle} {A P : Type}
    {p : OracleProtocolSpec} [HasUniformChallenges p] [HasUniformChallenges t]
    (s : A → Choreo .oracle (.base In) Mid P Q B p)
    (tail : B → Choreo .oracle (.base Mid) Out Q R C t)
    {input : Set (A × In.Data)} {mid : Set (B × Mid.Data)} {out : Set (C × Out.Data)}
    {firstError : ChallengeNode oracleRoles p → ℝ≥0∞}
    {lastError : ChallengeNode oracleRoles t → ℝ≥0∞}
    (first : (oracleVerifier s).rbrSoundnessUsing input mid ⟨uniformDraw p⟩ firstError)
    (last : (oracleVerifier tail).rbrSoundnessUsing mid out ⟨uniformDraw t⟩ lastError) :
    (oracleVerifier fun a => (s a).bind tail).rbrSoundnessUsing input out
      ⟨uniformDraw (p.append fun _ => t)⟩
      (combineDraw (m := fun _ => ℝ≥0∞) oracleRoles p (fun _ => t)
        firstError fun _ => lastError) := by
  rw [uniformDraw_append]
  exact rbrSoundnessUsing_bind s tail first last

end

/-- The ideal front is round-by-round sound. -/
theorem idealStage_round_by_round_sound : IdealStageRoundByRoundSound := by
  intro stage interval
  have first := StageProof.restrict_output _
    (frontContext_idealBitzFront_round_by_round_sound _ (StageProof.context stage) interval)
    (StageProof.query_sub stage)
  have last := sound_bind_uniform stage.sendPartials stage.openPartials
    (partials_round_by_round_sound stage) (exponentChecks_round_by_round_sound stage)
  exact sound_bind_uniform ((StageProof.context stage).idealBitzFront interval)
    stage.finishFront first last

/-- Knowledge soundness of the ideal front. -/
theorem idealStage_knowledge_sound : IdealStageKnowledgeSound := by
  intro stage interval
  exact Choreo.rbrKnowledgeSoundnessUsing_of_rbrSoundnessUsing (idealStage_round_by_round_sound stage interval)

/-- The configured replay agrees with the planned front. -/
theorem plannedReplay_refines : PlannedReplayRefines := by
  exact StageProof.planned

/-- Each bound source has its primitive value. -/
theorem primitive_source_value : PrimitiveSourceValue := by
  exact StageProof.primitive

/-- The live pieces and public padding reconstruct the logical claim. -/
theorem sourceSplit_reconstructs : SourceSplitReconstructs := by
  exact StageProof.reconstruct

/-- The configured fronts agree on an allowed sampled prime. -/
theorem configuredFront_agrees_ideal : ConfiguredFrontAgreesIdeal := by
  intro stage interval work draws prime sampled earlier data modular exponent
  let source := PrimeSource.sampled interval work
  let left := Generic.Transcript.append (primeProtocolSpec source)
    (fun _ => modularFrontProtocolSpec stage.plan.system)
    (primeTranscript source draws) modular
  let right := Generic.Transcript.append (roles := oracleRoles) (idealPrimeProtocolSpec interval)
    (fun _ => modularFrontProtocolSpec stage.plan.system) ⟨prime, ⟨⟩⟩ modular
  let idealPrefix := Choreo.liftContext
    (idealBitzFrontOn stage.plan.system stage.bundle stage.bits interval) stage.prefixLift
  have eq : (stage.modularPrefix source earlier).eval data left =
      (⟨"prime sampled", true⟩ :: ((idealPrefix earlier).eval data right).1,
        ((idealPrefix earlier).eval data right).2) := by
    unfold IntegerStage.modularPrefix idealPrefix
    simp only [Choreo.eval_liftContext]
    dsimp only [IntegerStage.prefixLift, StageProof.context, FrontContext.lift, OracleMap.id,
      bitzFrontOn, idealBitzFrontOn, left, right]
    erw [Choreo.eval_bind, Choreo.eval_bind]
    have choice : (choosePrimeOn stage.bundle source ()).eval data (primeTranscript source draws) =
        ([⟨"prime sampled", true⟩], prime.val, data) := by
      change ([(⟨"prime sampled", (drawPrime interval work draws).toOption.isSome⟩ :
        Choreo.VerifierCheck)], sampledPrime interval work draws, data) = _
      simp [sampledPrime, sampled, Except.toOption]
    erw [choice]
    rfl
  have join := Choreo.eval_bind (stage.modularPrefix source earlier) stage.finishFront data left exponent
  have join' := Choreo.eval_bind (idealPrefix earlier) stage.finishFront data right exponent
  rw [eq] at join
  dsimp only [IntegerStage.bitzFront, IntegerStage.idealBitzFront]
  dsimp only [left, right, source, idealPrefix, primeTranscript] at join join'
  simp only [join, join']
  simp only [List.cons_append, List.forall_mem_cons, true_and, iff_self, and_self]

end BinaryJoltQed.Piop.Integer
