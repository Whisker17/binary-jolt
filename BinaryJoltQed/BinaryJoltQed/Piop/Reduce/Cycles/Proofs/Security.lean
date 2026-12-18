import BinaryJoltQed.Piop.Hosted.Proofs.Statements
import BinaryJoltQed.Piop.Reduce.Cycles.Proofs.HostInput
import BinaryJoltQed.Piop.Reduce.Cycles.Proofs.PathError

/-!
# Proofs of completeness and soundness of the final cycle reduction

## Main definitions

* `runHost` attaches the family claims and coefficients to the table.
* `projectHost` returns the trace columns and the optional family endpoint.

## Main statements

* `reduceCycles_summands_within_degree`: proof of `ReduceCyclesSummandsWithinDegree`.
* `reduceCycles_host_premises`: proof of `ReduceCyclesHostPremises`.
* `reduceCycles_complete`: proof of `ReduceCyclesComplete`.
* `reduceCycles_round_by_round_sound`: proof of `ReduceCyclesRoundByRoundSound`.
* `reduceCycles_knowledge_sound`: proof of `ReduceCyclesKnowledgeSound`, from round-by-round
  soundness.
* `reduceCycles_path_error_le`: proof of `ReduceCyclesPathErrorLe`.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Reduce.Cycles

open Interactive Interaction OracleComp Hosted PFunctor FreeM
open BinaryJoltQed.Verifier BinaryJoltQed.Verifier.Transcript

variable {admitted : Admitted} {O : OracleBundle} {view : TableView admitted O}
  {shape : BatchShape admitted}

/-- Every summand of the batch meets its degree bound. -/
theorem reduceCycles_summands_within_degree : ReduceCyclesSummandsWithinDegree := by
  intro admitted O view shape input c data round
  exact ⟨fun i => native_degree input c data i round, family_degree _ _ _ _ round⟩

/-- The native part and the hosted members meet the premises of the host statements. -/
theorem reduceCycles_host_premises : ReduceCyclesHostPremises := by
  intro admitted O view shape input c
  exact host_premises input c

/-- The host runs with the sampled family context attached to the original oracles. -/
private def runHost (input : ConfiguredInput view shape) (c : MemberCoefficients shape) :
    Choreo .oracle (.base O) (HostOracle view (familySize shape)) Unit Unit
      (HostOutput (nativeShape view shape) (familyShapes view shape))
      (hostProtocolSpec (nativeShape view shape) (familyShapes view shape)) :=
  (hostedBatch view shape input c (hostClaims view shape input c)).mapBundle
    (OracleMap.weaken (c₀ := .base O) (c := .base O)
      ((attachContext O (input.family, c.2.2.2.2)).comp (OracleMap.id O)))

/-- The final computation retains the table and projects the host statement. -/
private def projectHost (input : ConfiguredInput view shape) (c : MemberCoefficients shape) :
    Choreo.OracleScript (HostOutput (nativeShape view shape) (familyShapes view shape))
      (HostOracle view (familySize shape)) (CyclesOutput view shape) O OracleProtocolSpec.done :=
  fun host => Choreo.withInputOracles fun table =>
    .finish ((OracleMap.fst O (contextBundle (FamilyContext view (familySize shape)))).comp
      table).weaken (pure (cycleOutput input c host))

/-- An honest host run accepts and produces true cycle claims after projection. -/
private theorem honest_host (input : ConfiguredInput view shape) (data : O.Data)
    (h : InputClaimsHold view shape input data) (c : MemberCoefficients shape) :
    ∀ o ∈ support (((runHost input c).bind (projectHost input c)).jointRunAux () data true),
      o.2.2 = some o.2.1.1 ∧ o.2.1.1 ∈ outputLanguage view shape := by
  intro o ho
  obtain ⟨first, hf, last, hl, he⟩ := Choreo.support_jointRunAux_bindPath
    (p₂ := fun _ => OracleProtocolSpec.done) (runHost input c) (fun _ => projectHost input c)
    () data true o ho
  unfold runHost hostedBatch at hf
  rw [Choreo.jointRunAux_mapBundle] at hf
  let d : (HostOracle view (familySize shape)).Data := (data, input.family, c.2.2.2.2)
  let native := nativePart view shape input c
  let members := familyMembers view shape
  let claims := hostClaims view shape input c
  obtain ⟨_, hDeferrals, hTerms⟩ := reduceCycles_host_premises view shape input c
  have complete := perfect_of_complete (host_complete native members hTerms hDeferrals)
  obtain ⟨hAccept, hout⟩ := complete (claims, d) () (afterDraw_of_input input data h c) first hf
  have horacle : first.2.1.1.2 = d := by
    rw [Choreo.jointRunAux_claim_eq_evalClaim (hostProtocol native members claims) () d true first hf]
    exact host_data native members claims d first.1
  change (first.2.1.1.1, first.2.1.1.2) ∈ hostOutputLanguage native members at hout
  rw [horacle] at hout
  rw [hAccept, Option.isSome_some, horacle, projectHost, Choreo.withInputOracles,
    Choreo.jointRunAux_finish, mem_support_pure_iff] at hl
  subst last
  rw [he]
  exact ⟨rfl, (output_iff input c data _).mp hout⟩

/-- The final cycle reduction is complete with error 0. -/
theorem reduceCycles_complete : ReduceCyclesComplete := by
  intro admitted O view shape oracle
  refine Choreo.oracleReduction_completeness_of_jointRun _ _ _ ?_ oracle
  rintro ⟨input, data⟩ ⟨⟩ h o ho
  change o ∈ support ((Choreo.challenge (MemberCoefficients shape)
    (fun c => (runHost input c).bind (projectHost input c))).jointRunAux () data true) at ho
  simp only [Choreo.jointRunAux_challenge, mem_support_bind_iff,
    Choreo.support_simulateQ_liftChalChallenge, mem_support_pure_iff] at ho
  obtain ⟨c, _, res, hr, rfl⟩ := ho
  exact honest_host input data h c res hr

/-- Acceptance with true cycle outputs implies host acceptance with all host outputs true. -/
private theorem host_accepts (input : ConfiguredInput view shape) (data : O.Data)
    (c : MemberCoefficients shape)
    (tr : OracleTranscript (hostProtocolSpec (nativeShape view shape) (familyShapes view shape)))
    (h : (Choreo.oracleVerifier (reduceCycles view shape)).validAcceptance (input, data)
      ⟨c, Generic.Transcript.append _ (fun _ => OracleProtocolSpec.done) tr ⟨⟩⟩
      (outputLanguage view shape)) :
    (Choreo.oracleVerifier (hostedBatch view shape input c)).validAcceptance
      (hostClaims view shape input c, data, input.family, c.2.2.2.2) tr
      (hostOutputLanguage (nativePart view shape input c) (familyMembers view shape)) := by
  rw [Choreo.oracleVerifier_validAcceptance_iff] at h ⊢
  let d : (HostOracle view (familySize shape)).Data := (data, input.family, c.2.2.2.2)
  let run := hostedBatch view shape input c (hostClaims view shape input c)
  have hd : (run.eval d tr).2.2 = d := host_data _ _ _ _ _
  obtain ⟨checks, output, evaluation⟩ :
      ∃ checks output, run.eval d tr = (checks, output, d) :=
    ⟨_, _, Prod.ext rfl (Prod.ext rfl hd)⟩
  have step := Choreo.eval_bind (runHost input c) (projectHost input c) data tr ⟨⟩
  unfold runHost at step
  rw [Choreo.eval_mapBundle] at step
  erw [evaluation] at step
  erw [step] at h
  rw [evaluation]
  exact ⟨fun check member => h.1 check (List.mem_append_left _ member),
    (output_iff input c data output).mpr h.2⟩

/-- The final cycle reduction is round-by-round sound with the errors of
`reduceCyclesRoundError`. -/
theorem reduceCycles_round_by_round_sound : ReduceCyclesRoundByRoundSound := by
  intro admitted O view shape
  rw [Choreo.rbrSoundness_iff_uniformDraw, OracleVerifier.rbrSoundnessUsing_iff]
  unfold reduceCyclesRoundError
  refine sound_draw _ (afterDraw view shape) _ _ _ draw_bound ?_
  intro c
  have hostSound (x : ConfiguredInput view shape × O.Data) :=
    host_round_by_round_sound (nativePart view shape x.1 c) (familyMembers view shape)
      (reduceCycles_host_premises view shape x.1 c).2.2
  simp only [Choreo.rbrSoundness_iff_uniformDraw, OracleVerifier.rbrSoundnessUsing_iff] at hostSound
  refine sound_project hostSound (fun x =>
    (hostClaims view shape x.1 c, x.2, x.1.family, c.2.2.2.2)) _ ?_
  rintro ⟨input, data⟩ tr h
  exact host_accepts input data c tr h

/-- The final cycle reduction is round-by-round knowledge sound with an empty auxiliary witness,
since round-by-round soundness gives it. -/
theorem reduceCycles_knowledge_sound : ReduceCyclesKnowledgeSound :=
  fun view shape =>
    Choreo.rbrKnowledgeSoundnessUsing_of_rbrSoundnessUsing (reduceCycles_round_by_round_sound view shape)

/-- The errors along one execution of the final cycle reduction sum to at most
$(2 + tD)/2^{128}$. -/
theorem reduceCycles_path_error_le : ReduceCyclesPathErrorLe := by
  exact pathErrorBound

end BinaryJoltQed.Piop.Reduce.Cycles
