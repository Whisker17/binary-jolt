import BinaryJoltQed.Piop.Composition.Defs.Flow
import ArkLib.Interactive.Choreo.Soundness

/-!
# Carrying earlier claims across a batch

The continuation reads both the old record and the new claims. Its input language
may still constrain fields of the old record that the current batch never reads.

## Main definitions

`Batches.applyBatch` and `Batches.run` are in `Defs/Flow.lean`.

## Main results

* `perfect_of_uniform` converts the zero-error completeness statements of the batches.
* `carry_rbrSoundness` keeps a residual alongside the projected statement.
* `applyBatch_complete` and `applyBatch_sound` compose the two interfaces.
-/

namespace BinaryJoltQed.Piop.Composition

open Interactive Interaction OracleComp PFunctor.FreeM
open scoped ENNReal

variable {bundle next : OracleBundle} {Input Output Record : Type}
  {spec tail : OracleProtocolSpec}

/-- The uniform sampler at each node supports every answer of its challenge type. -/
private theorem uniformDraw_support : {p : OracleProtocolSpec} →
    (uniform : Choreo.UniformChallenges p) → ∀ node, support (uniform.draw node) = Set.univ
  | _, .done, node => node.val.elim
  | _, .message _ _, ⟨.inl _, h⟩ => nomatch h
  | _, .message _ rest, ⟨.inr ⟨x, n⟩, h⟩ => uniformDraw_support (rest x) ⟨n, h⟩
  | _, .oracle _ _ _, ⟨.inl _, h⟩ => nomatch h
  | _, .oracle _ _ rest, ⟨.inr ⟨⟨⟩, n⟩, h⟩ => uniformDraw_support rest ⟨n, h⟩
  | _, @Choreo.UniformChallenges.challenge C inst _ _, ⟨.inl _, _⟩ => @support_uniformSample C inst
  | _, @Choreo.UniformChallenges.challenge _ _ _ rest, ⟨.inr ⟨⟨⟩, n⟩, h⟩ =>
    uniformDraw_support rest ⟨n, h⟩

-- CHECK: crates/binary-jolt-verifier/src/verifier.rs::verify_body
/-- The uniform draw supports every challenge. Zero error with this draw therefore
gives perfect completeness for the batch at every supported transcript. -/
theorem perfect_of_uniform [Choreo.HasUniformChallenges spec]
    (batch : Choreo.OracleScript Input bundle Output next spec)
    (before : Set ((Input × bundle.Data) × Unit)) (after : Set ((Output × next.Data) × Unit))
    (complete : (Choreo.oracleReduction batch).completeness
      (.ofStateless ⟨Choreo.uniformDraw spec⟩) before after 0) :
    Choreo.PerfectlyComplete batch before after := by
  let draw : QueryImpl (challengeSpec oracleRoles spec) ProbComp := ⟨Choreo.uniformDraw spec⟩
  have full : ∀ q, support ((QueryImpl.id' unifSpec + draw) q) = Set.univ := by
    rintro (coin | node)
    · exact OracleComp.support_query _
    · exact uniformDraw_support (Choreo.HasUniformChallenges.uniform (p := spec)) node
  let : MeasurableSpace (Outcome oracleRoles spec (fun _ => (Output × next.Data) × Unit)
    (Output × next.Data)) := ⊤
  intro stmt witness valid obs supported
  have success := complete stmt witness valid
  change 1 - 0 ≤ 𝒟[(StatefulOracle.ofStateless draw).experiment
    ((Choreo.oracleReduction batch).runOutcome stmt.1 stmt.2 witness)] _ at success
  rw [tsub_zero, Choreo.oracleReduction_runOutcome_eq_jointRun, experiment_ofStateless,
    ← prEvent_eq_evalDist_of_discrete] at success
  have certain := le_antisymm (prEvent_le_one _) success
  rw [prEvent_eq_one_iff, support_simulateQ_of_support_eq_univ _ full] at certain
  obtain ⟨_, verdict, rfl, validOut⟩ := OutputJudgement.ofPair_honest_iff.mp (certain obs supported)
  exact ⟨verdict, validOut⟩

-- CHECK: crates/binary-jolt-verifier/src/verifier/memory/stream.rs::verify
/-- If acceptance retains a residual on the old record, the same node errors suffice
for the projected batch and that residual together. -/
theorem carry_rbrSoundness {language : Set Input} {accepts : Input → OracleTranscript spec → Prop}
    {accepted : Record → OracleTranscript spec → Prop}
    {draw : QueryImpl (challengeSpec oracleRoles spec) ProbComp}
    {error : ChallengeNode oracleRoles spec → ℝ≥0∞}
    (project : Record → Input) (carried : Record → Prop)
    (sound : rbrSoundnessUsing oracleRoles spec language accepts draw error)
    (preserves : ∀ record transcript,
      accepted record transcript → accepts (project record) transcript ∧ carried record) :
    rbrSoundnessUsing oracleRoles spec {record | project record ∈ language ∧ carried record}
      accepted draw error := by
  obtain ⟨state, bound⟩ := sound
  refine ⟨{
    toFun := fun path history record => state.toFun path history (project record) ∧ carried record
    emptyTranscript := fun record h => ⟨state.emptyTranscript (project record) h.1, h.2⟩
    proverMove := ?_
    fullTranscript := ?_
  }, ?_⟩
  · intro a next path history record sender hFalse message hAfter
    exact state.proverMove path history (project record) sender
      (fun h => hFalse ⟨h, hAfter.2⟩) message hAfter.1
  · intro path history record hFalse hAccept
    obtain ⟨inner, kept⟩ := preserves record _ hAccept
    exact state.fullTranscript path history (project record) (fun h => hFalse ⟨h, kept⟩) inner
  · intro record outside a next path receiver history
    by_cases kept : carried record
    · have invalid : project record ∉ language := fun h => outside ⟨h, kept⟩
      simpa only [kept, and_true] using bound (project record) invalid a next path receiver history
    · exact (prEvent_eq_zero_of_forall_not _ _ fun _ h => kept h.2.2).le.trans zero_le

/-- Following a path to a leaf recovers the common suffix of two equal schedules. -/
private theorem tail_eq_of_append_eq {left right : OracleProtocolSpec} (path : Path spec)
    (same : spec.append (fun _ => left) = spec.append (fun _ => right)) : left = right := by
  induction spec with
  | pure => exact same
  | liftBind move rest ih =>
    rw [append_liftBind, append_liftBind] at same
    obtain ⟨_, children⟩ := (liftBind_inj _ _ _ _).mp same
    exact ih path.1 path.2 (congrFun children path.1)

variable (batch : Choreo.OracleScript Input bundle Output next spec)
  (project : Record → Input) (phases : PhaseMap spec) (rest : Record → Output → Batches next)
  (follows : ∀ record output, (rest record output).Follows tail)
  (joined : ∀ record, (Batches.applyBatch batch (project record) phases (rest record)).Follows
    (spec.append fun _ => tail))
  (before : Set (Record × bundle.Data)) (after : Record → Set (Output × next.Data))

/-- A full transcript identifies the tail chosen by `run` with the specified continuation. -/
private theorem run_applyBatch (record : Record)
    (transcript : OracleTranscript (spec.append fun _ => tail)) :
    (Batches.applyBatch batch (project record) phases (rest record)).run _ (joined record) =
      (batch (project record)).bind
        (fun output => (rest record output).run tail (follows record output)) := by
  have path := (Generic.Transcript.split spec (fun _ => tail) transcript).1.path
  unfold Batches.applyBatch at joined ⊢
  rw [Batches.run]
  suffices ∀ (chosen : OracleProtocolSpec)
      (same : spec.append (fun _ => tail) = spec.append (fun _ => chosen))
      (runs : ∀ output, (rest record output).Follows chosen),
      (same.symm ▸ (batch (project record)).bind
        (fun output => (rest record output).run chosen (runs output))) =
      (batch (project record)).bind
        (fun output => (rest record output).run tail (follows record output)) from
    this _ (joined record).choose_spec.1 (joined record).choose_spec.2
  intro chosen same runs
  obtain rfl := tail_eq_of_append_eq path same
  rfl

-- CHECK: crates/binary-jolt-verifier/src/verifier/memory/stream.rs::verify
/-- The old record fixes the next batch's input. Perfect completeness of that batch
and of the continuation on its output gives perfect completeness of the bound script. -/
theorem applyBatch_complete
    (first : ∀ record, Choreo.PerfectlyComplete (fun _ : Unit => batch (project record))
      {input | (record, input.1.2) ∈ before} {output | output.1 ∈ after record})
    (second : ∀ record, Choreo.PerfectlyComplete
      (fun output => (rest record output).run tail (follows record output))
      {input | input.1 ∈ after record} Set.univ) :
    Choreo.PerfectlyComplete (fun record =>
      (Batches.applyBatch batch (project record) phases (rest record)).run _ (joined record))
      {input | input.1 ∈ before} Set.univ := by
  rintro ⟨record, data⟩ witness valid obs supported
  have composed := Choreo.PerfectlyComplete.bind (first record) (second record)
  apply composed ((), data) witness valid obs
  unfold Choreo.jointRun at supported
  dsimp only at supported
  rw [run_applyBatch batch project phases rest follows joined record obs.1] at supported
  exact supported

-- CHECK: crates/binary-jolt-verifier/src/verifier/reduce.rs::verify_stream
/-- The output obligations include the claims retained from the old record. The
continuation must start at these very obligations. Each node keeps its own error. -/
theorem applyBatch_sound [Choreo.HasUniformChallenges spec] [Choreo.HasUniformChallenges tail]
    (charge : ChallengeNode oracleRoles spec → ℝ≥0∞)
    (later : ChallengeNode oracleRoles tail → ℝ≥0∞)
    (first : ∀ record, (Choreo.oracleVerifier (fun _ : Unit => batch (project record))).rbrSoundnessUsing
      {input | (record, input.2) ∈ before} (after record) ⟨Choreo.uniformDraw spec⟩ charge)
    (second : ∀ record, (Choreo.oracleVerifier
      (fun output => (rest record output).run tail (follows record output))).rbrSoundnessUsing
      (after record) Set.univ ⟨Choreo.uniformDraw tail⟩ later) :
    (Choreo.oracleVerifier (fun record =>
      (Batches.applyBatch batch (project record) phases (rest record)).run _ (joined record))).rbrSoundnessUsing
      before Set.univ ⟨Choreo.uniformDraw (spec.append fun _ => tail)⟩
      (combineDraw (m := fun _ => ℝ≥0∞) oracleRoles spec (fun _ => tail) charge fun _ => later) := by
  have composed := fun record => Choreo.rbrSoundnessUsing_bind _ _ (first record) (second record)
  rw [Choreo.uniformDraw_append, OracleVerifier.rbrSoundnessUsing_iff]
  simp only [OracleVerifier.rbrSoundnessUsing_iff, Interactive.rbrSoundnessUsing] at composed
  choose state bound using composed
  refine ⟨{
    toFun := fun path history x => (state x.1).toFun path history ((), x.2)
    emptyTranscript := fun x => (state x.1).emptyTranscript ((), x.2)
    proverMove := fun path history x => (state x.1).proverMove path history ((), x.2)
    fullTranscript := ?_
  }, fun x outside => bound x.1 ((), x.2) outside⟩
  rintro path history ⟨record, data⟩ hFalse hAccept
  apply (state record).fullTranscript path history ((), data) hFalse
  rw [Choreo.oracleVerifier_validAcceptance_iff] at hAccept ⊢
  rw [run_applyBatch batch project phases rest follows joined record
    (PartialTranscriptAt.complete oracleRoles path history)] at hAccept
  exact hAccept

end BinaryJoltQed.Piop.Composition
