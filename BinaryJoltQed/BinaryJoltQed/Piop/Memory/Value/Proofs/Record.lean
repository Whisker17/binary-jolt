import ArkLib.Interactive.Choreo.CompletenessError
import BinaryJoltQed.Piop.Memory.Value.Proofs.Soundness

/-!
# Proofs about the value evaluation on interface records

## Main definitions

This file defines nothing.

## Main statements

* `record_evaluation_keeps_record`: proof of `RecordEvaluationKeepsRecord`.
* `record_complete`: proof of `RecordComplete`.
* `record_round_by_round_sound`: proof of `RecordRoundByRoundSound`.
-/

namespace BinaryJoltQed.Piop.Memory.Value

open scoped ENNReal
open Interactive Interaction OracleComp PFunctor FreeM Sumcheck
open BinaryJoltQed.Verifier.Transcript

/-- Fixing cycle coordinates leaves the shared oracle data unchanged. -/
private theorem value_fixOracles (config : ValueConfig) {n : ℕ} (point : Fin n → F128)
    (witness : config.Oracle.Data) :
    ((valueSummand config).fixOracles point).f witness = witness := by
  induction n with
  | zero => rfl
  | succ n ih => exact ih (Fin.tail point)

/-- The quartic rounds return the original witness even when a check fails. -/
private theorem rounds_keep_witness (config : ValueConfig)
    (claim : F128 × (valueSummand config).Stmt config.logT) (witness : config.Oracle.Data)
    (rounds : OracleTranscript (quarticCodec.sumcheckProtocolSpec config.logT)) :
    (((valueSummand config).sumcheckWith ![0, 1] quarticCodec config.logT Unit claim).eval
      witness rounds).2.2 = witness := by
  erw [Summand.eval_sumcheckWith, Summand.eval_sumcheck_data]
  exact value_fixOracles config _ witness

/-- The output uses the input address and bit points and the same oracle data on every transcript. -/
private theorem evaluation_keeps_points (config : ValueConfig) (input : ValueInput config)
    (witness : config.Oracle.Data)
    (transcript : OracleTranscript (valueEvaluationProtocolSpec config.logT config.portCount)) :
    let result := (Value.protocol config input).eval witness transcript
    result.2.1.aRam = input.aRam ∧ result.2.1.p = input.p ∧ result.2.2 = witness := by
  obtain ⟨⟨γ, ⟨⟩⟩, afterRam, rfl⟩ : ∃ first rest,
      transcript = Generic.Transcript.append _ _ first rest :=
    ⟨_, _, (Generic.Transcript.append_split _ _ transcript).symm⟩
  obtain ⟨⟨β, ⟨⟩⟩, afterBatch, rfl⟩ : ∃ second rest,
      afterRam = Generic.Transcript.append coefficientPairProtocolSpec
        (fun _ => FreeM.append (quarticCodec.sumcheckProtocolSpec config.logT)
          fun _ => valuesProtocolSpec config.portCount) second rest :=
    ⟨_, _, (Generic.Transcript.append_split _ _ afterRam).symm⟩
  obtain ⟨rounds, ⟨rdWa, store, inc, ramRa, wa, ⟨⟩⟩, rfl⟩ : ∃ rounds messages,
      afterBatch = Generic.Transcript.append (quarticCodec.sumcheckProtocolSpec config.logT)
        (fun _ => valuesProtocolSpec config.portCount) rounds messages :=
    ⟨_, _, (Generic.Transcript.append_split _ _ afterBatch).symm⟩
  unfold Value.protocol
  dsimp only
  erw [Choreo.eval_bind, Batching.eval_combineClaims]
  dsimp only
  erw [Choreo.eval_bind, Batching.eval_combineClaims]
  dsimp only
  erw [Choreo.eval_bind]
  dsimp only
  exact ⟨rfl, rfl, rounds_keep_witness config _ witness rounds⟩

/-- Reconstructing the pending output recovers both points omitted by the record update. -/
private theorem pending_after_evaluation (config : ValueConfig) {R : Type}
    (view : UpstreamView config R) (record : R) (witness : config.Oracle.Data)
    (transcript : OracleTranscript (valueEvaluationProtocolSpec config.logT config.portCount)) :
    let result := (Value.protocol config (projectInput view record)).eval witness transcript
    pendingOutput view (updateOutput record result.2.1) = result.2.1 ∧ result.2.2 = witness := by
  have ⟨hAddress, hBit, hData⟩ :=
    evaluation_keeps_points config (projectInput view record) witness transcript
  refine ⟨?_, hData⟩
  dsimp only [pendingOutput, updateOutput]
  rw [← hAddress, ← hBit]

/-- On an interface record, the value evaluation makes the protocol's checks, keeps the record and
the oracle data, and appends the protocol's output. -/
theorem record_evaluation_keeps_record : RecordEvaluationKeepsRecord := by
  intro config R view record witness transcript
  have ⟨hPending, hData⟩ := pending_after_evaluation config view record witness transcript
  dsimp only [recordProtocol, Choreo.OracleScript.liftContext]
  rw [Choreo.eval_liftContext]
  simp only [recordLift, OracleMap.id, hData, hPending, and_self]

/-- Completeness lifts when the output implication holds on claims computed by evaluation. -/
private theorem lift_complete_of_eval {p : OracleProtocolSpec} {In Out : OracleBundle}
    {X Y A B : Type} (s : Choreo.OracleScript X In Y Out p Unit Unit)
    (L : Choreo.ContextLift A X B Y In In Unit Unit Unit Unit)
    (oracle : StatefulOracle unifSpec (challengeSpec oracleRoles p))
    {innerIn : Set (X × In.Data)} {innerOut : Set (Y × Out.Data)}
    {outerIn : Set (A × In.Data)} {outerOut : Set (B × Out.Data)} {ε : ℝ≥0∞}
    (complete : (Choreo.oracleReduction s).completeness oracle
      {c | c.1 ∈ innerIn} {c | c.1 ∈ innerOut} ε)
    (project : ∀ x d, (x, d) ∈ outerIn → (L.proj x, (L.oracles x).f d) ∈ innerIn)
    (lift : ∀ x d, (x, d) ∈ outerIn → ∀ tr : OracleTranscript p,
      let result := (s (L.proj x)).evalClaim ((L.oracles x).f d) tr
      result ∈ innerOut → (L.lift x result.1, result.2) ∈ outerOut) :
    (Choreo.oracleReduction (Choreo.liftContext s L)).completeness oracle
      {c | c.1 ∈ outerIn} {c | c.1 ∈ outerOut} ε := by
  let : MeasurableSpace (Outcome oracleRoles p (fun _ => (Y × Out.Data) × Unit)
    (Y × Out.Data)) := ⊤
  let : MeasurableSpace (Outcome oracleRoles p (fun _ => (B × Out.Data) × Unit)
    (B × Out.Data)) := ⊤
  rintro ⟨x, d⟩ w hInput
  have hInner := complete (L.proj x, (L.oracles x).f d) (L.get x w) (project x d hInput)
  dsimp only at hInner ⊢
  rw [Choreo.oracleReduction_runOutcome_eq_jointRun, ← prEvent_eq_evalDist_of_discrete] at hInner
  rw [Choreo.oracleReduction_runOutcome_eq_jointRun, Choreo.jointRun_liftContext,
    StatefulOracle.experiment_map, ← prEvent_eq_evalDist_of_discrete]
  refine le_trans hInner (prEvent_le_map_of_support _ _ _ _ fun obs hSupport hHonest => ?_)
  have hClaim := Choreo.jointRunAux_claim_eq_evalClaim (s (L.proj x)) (L.get x w)
    ((L.oracles x).f d) true obs (StatefulOracle.support_experiment_subset _ _ hSupport)
  obtain ⟨out, hVerdict, hProver, hOutput⟩ := OutputJudgement.ofPair_honest_iff.mp hHonest
  subst out
  refine OutputJudgement.ofPair_honest_iff.mpr ⟨_, ?_, rfl, ?_⟩
  · exact congrArg (Option.map fun r => (L.lift x r.1, r.2)) hVerdict
  · change (L.lift x obs.2.1.1.1, obs.2.1.1.2) ∈ outerOut
    rw [hClaim]
    exact lift x d hInput obs.1 (hClaim ▸ (show obs.2.1.1 ∈ innerOut from hOutput))

/-- The value evaluation on interface records is complete with error zero for every carried
predicate. -/
theorem record_complete : RecordComplete := by
  intro config R view Carried oracle
  refine lift_complete_of_eval (Value.protocol config) (recordLift config view) oracle
    (valueEvaluation_complete config oracle) (fun _ _ h => h.1) ?_
  intro record witness hInput transcript
  have ⟨hPending, hData⟩ := pending_after_evaluation config view record witness transcript
  dsimp only [recordLift, OracleMap.id, Choreo.evalClaim]
  intro hOutput
  constructor
  · rw [hPending]
    exact hOutput
  · rw [hData]
    exact hInput.2

/-- A projected state conjoined with a carried predicate has the same challenge bounds. -/
private theorem carry_rbrSoundness {p : OracleProtocolSpec} {X Y : Type}
    {language : Set Y} {accepts : Y → OracleTranscript p → Prop}
    {outerAccepts : X → OracleTranscript p → Prop}
    {draw : QueryImpl (challengeSpec oracleRoles p) ProbComp}
    {error : ChallengeNode oracleRoles p → ℝ≥0∞}
    (project : X → Y) (carried : X → Prop)
    (sound : rbrSoundnessUsing oracleRoles p language accepts draw error)
    (preserves : ∀ x tr, outerAccepts x tr → accepts (project x) tr ∧ carried x) :
    rbrSoundnessUsing oracleRoles p {x | project x ∈ language ∧ carried x} outerAccepts draw error := by
  obtain ⟨state, bound⟩ := sound
  refine ⟨{ toFun := fun path history x => state.toFun path history (project x) ∧ carried x
            emptyTranscript := fun x h => ⟨state.emptyTranscript (project x) h.1, h.2⟩
            proverMove := ?_
            fullTranscript := ?_ }, ?_⟩
  · intro a next path history x hSender hFalse message hAfter
    exact state.proverMove path history (project x) hSender
      (fun h => hFalse ⟨h, hAfter.2⟩) message hAfter.1
  · intro path history x hFalse hAccept
    obtain ⟨hInner, hCarried⟩ := preserves x _ hAccept
    exact state.fullTranscript path history (project x) (fun h => hFalse ⟨h, hCarried⟩) hInner
  · intro x hOutside a next path hReceiver history
    by_cases hCarried : carried x
    · have hInvalid : project x ∉ language := fun h => hOutside ⟨h, hCarried⟩
      simpa only [hCarried, and_true] using bound (project x) hInvalid a next path hReceiver history
    · exact (prEvent_eq_zero_of_forall_not _ _ fun _ h => hCarried h.2.2).le.trans zero_le

/-- The value evaluation on interface records is round-by-round sound for every carried
predicate, with the error of each challenge given by `valueEvaluationRoundError`. -/
theorem record_round_by_round_sound : RecordRoundByRoundSound := by
  intro config R view Carried
  have hInner := valueEvaluation_round_by_round_sound config
  rw [Choreo.rbrSoundness_iff_uniformDraw, OracleVerifier.rbrSoundnessUsing_iff] at hInner ⊢
  refine carry_rbrSoundness (fun x : R × config.Oracle.Data => (projectInput view x.1, x.2))
    (fun x => Carried x.1 x.2) hInner ?_
  rintro ⟨record, witness⟩ transcript hAccept
  rw [Choreo.oracleVerifier_validAcceptance_iff] at hAccept
  have ⟨hChecks, hUpdate, hData, hPending⟩ :=
    record_evaluation_keeps_record config R view record witness transcript
  have hInnerData :=
    (evaluation_keeps_points config (projectInput view record) witness transcript).2.2
  obtain ⟨hPassed, hOutput, hCarried⟩ := hAccept
  rw [hChecks] at hPassed
  dsimp only at hOutput hCarried
  rw [hPending, hData] at hOutput
  rw [hUpdate, hData] at hCarried
  refine ⟨(Choreo.oracleVerifier_validAcceptance_iff _ _ _ _ _).mpr ⟨hPassed, ?_⟩, hCarried⟩
  simpa only [hInnerData] using hOutput

end BinaryJoltQed.Piop.Memory.Value
