import BinaryJoltQed.Piop.Composition.Configured.Proofs.Base
import BinaryJoltQed.Piop.Ledger.Proofs.Statements
import BinaryJoltQed.Piop.Memory.Bytecode.Proofs.Host.Composition

/-!
# Soundness of a sequence of labelled batches

At fixed oracle data, the predicate checked by a suffix may depend on the whole earlier
transcript. This file composes these predicates at the actual outputs of each script and
identifies the error of each challenge with the price of its phase in the configured ledger.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Composition

open Interactive Interaction OracleComp PFunctor FreeM Ledger Memory.Bytecode.HostComposition
open scoped ENNReal

namespace Batches

variable {p q : OracleProtocolSpec} {B D : OracleBundle} {X Y : Type} {s : Spec.Shape}
  {P Q : Prop} {d : B.Data} {b : Batches B}

/-- An individual challenge uses a uniform sampler of its answer type. -/
private theorem sampled : {p : OracleProtocolSpec} → (u : Choreo.UniformChallenges p) →
    ∀ n, ∃ i : SampleableType ((challengeSpec oracleRoles p).Range n),
      u.draw n = @uniformSample _ i
  | _, .done, n => n.val.elim
  | _, .message _ _, ⟨.inl _, h⟩ => nomatch h
  | _, .message _ k, ⟨.inr ⟨x, n⟩, h⟩ => sampled (k x) ⟨n, h⟩
  | _, .oracle _ _ _, ⟨.inl _, h⟩ => nomatch h
  | _, .oracle _ _ k, ⟨.inr ⟨⟨⟩, n⟩, h⟩ => sampled k ⟨n, h⟩
  | _, @Choreo.UniformChallenges.challenge C i _ _, ⟨.inl _, _⟩ => ⟨i, rfl⟩
  | _, @Choreo.UniformChallenges.challenge _ _ _ k, ⟨.inr ⟨⟨⟩, n⟩, h⟩ => sampled k ⟨n, h⟩

theorem changeSampler {u v : Choreo.HasUniformChallenges p}
    {e f : ChallengeNode oracleRoles p → ℝ≥0∞} {A : OracleTranscript p → Prop}
    (h : @SoundAt p u e P A) (le : ∀ n, e n ≤ f n) : @SoundAt p v f P A := by
  obtain ⟨F, bound⟩ := h
  refine ⟨F, ?_⟩
  intro x hx a k path hr history
  refine le_trans ?_ (le _)
  have h := bound x hx a k path hr history
  let n := spineChallenge oracleRoles path hr
  obtain ⟨i, hi⟩ := sampled u.uniform n
  obtain ⟨j, hj⟩ := sampled v.uniform n
  simp only [sampleAt, Choreo.uniformDraw] at h ⊢
  erw [prEvent_map] at h ⊢
  erw [hj, SampleableType.prEvent_uniformSample_inst_irrel j i, ← hi]
  exact h

/-- The verifier has accepted the checks so far. -/
def Passed (batch : Choreo .oracle (.base B) D Unit Unit X p) (d : B.Data)
    (tr : OracleTranscript p) : Prop :=
  ∀ test ∈ (batch.eval d tr).1, test.holds = true

/-- A suffix checks a predicate of the data with the prices given by its labels. -/
def Proves (b : Batches B) (s : Spec.Shape) (d : B.Data) (P : Prop) : Prop :=
  ∀ (p : OracleProtocolSpec) (runs : b.Follows p) (l : PhaseMap p), b.Labels runs l →
    ∃ u : Choreo.HasUniformChallenges p,
      @SoundAt p u (bridgeCharge s ∘ l) P (Passed (b.run p runs) d)

theorem Proves.mono (h : b.Proves s d P) (imp : P → Q) : b.Proves s d Q := by
  intro p runs l labels
  obtain ⟨u, h⟩ := h p runs l labels
  exact ⟨u, h.mono imp fun _ => id⟩

theorem Proves.and (h : b.Proves s d P) (k : b.Proves s d Q) : b.Proves s d (P ∧ Q) := by
  by_cases hp : P
  · exact k.mono fun hq => ⟨hp, hq⟩
  · exact h.mono fun hp' => (hp hp').elim

theorem proves_finish (h : P) : (finish (bundle := B)).Proves s d P := by
  intro p runs l _
  have eq : p = OracleProtocolSpec.done := runs
  subst p
  exact ⟨inferInstance, SoundAt.direct fun _ _ => h⟩

private theorem charges (s : Spec.Shape) (a : PhaseMap p) (b : PhaseMap q) :
    bridgeCharge s ∘ PhaseMap.append p q a b =
      errors (bridgeCharge s ∘ a) (bridgeCharge s ∘ b) := by
  induction p with
  | pure => rfl
  | liftBind m k ih =>
    funext n
    rcases n with ⟨_ | ⟨x, n⟩, h⟩
    · rfl
    · exact congrFun (ih x (fun node => a ⟨.inr ⟨x, node.val⟩, node.property⟩)) ⟨n,h⟩

private theorem transcript [u : Choreo.HasUniformChallenges p]
    (batch : Choreo .oracle (.base B) D Unit Unit X p) (d : B.Data) :
    Nonempty (OracleTranscript p) := by
  have : ∀ n, Nonempty ((unifSpec + challengeSpec Choreo.Mode.oracle.roles p).Range n) := by
    rintro (k | n)
    · exact ⟨(0 : Fin (k + 1))⟩
    obtain ⟨i, _⟩ := sampled u.uniform n
    exact (inferInstance : Nonempty ((challengeSpec oracleRoles p).Range n))
  obtain ⟨obs, _⟩ := OracleComp.support_nonempty (batch.jointRunAux () d true)
  exact ⟨obs.1⟩

private theorem castProves {p q : OracleProtocolSpec}
    (eq : p = q) (l : PhaseMap p) (batch : Choreo .oracle (.base B) .empty Unit Unit Unit p)
    (h : ∃ u : Choreo.HasUniformChallenges p, @SoundAt p u (bridgeCharge s ∘ l) P (Passed batch d)) :
    ∃ u : Choreo.HasUniformChallenges q, @SoundAt q u
      (bridgeCharge s ∘ (eq ▸ l : PhaseMap q)) P
      (Passed (eq ▸ batch : Choreo .oracle (.base B) .empty Unit Unit Unit q) d) := by
  subst q
  exact h

theorem proves_step [Choreo.HasUniformChallenges p]
    {batch : Choreo .oracle (.base B) D Unit Unit X p} {a : PhaseMap p}
    {rest : X → Batches D} {M : OracleTranscript p → Prop}
    (first : SoundAt (bridgeCharge s ∘ a) P (fun tr => Passed batch d tr ∧ M tr))
    (tail : ∀ tr, let r := (batch.eval d tr).2
      (rest r.1).Proves s r.2 (M tr)) : (step batch a rest).Proves s d P := by
  intro schedule runs labels named
  rw [Labels] at named
  obtain ⟨_, later, rfl, hl⟩ := named
  rw [run]
  apply castProves
  have suffix := fun tr => tail tr _ _ _ (hl _)
  obtain ⟨tr₀⟩ := transcript batch d
  obtain ⟨u, _⟩ := suffix tr₀
  refine ⟨inferInstance, ?_⟩
  rw [charges]
  apply first.append
  intro tr
  by_cases ok : Passed batch d tr
  · refine (changeSampler (v := u) (suffix tr).choose_spec (fun _ => le_rfl)).mono
      (fun m => ⟨ok, m⟩) ?_
    intro tr' h
    unfold Passed at h
    erw [Choreo.eval_bind] at h
    exact fun _ hm => h _ (List.mem_append_right _ hm)
  · apply SoundAt.direct
    intro tr' h
    unfold Passed at h
    erw [Choreo.eval_bind] at h
    exact (ok fun _ hm => h _ (List.mem_append_left _ hm)).elim



theorem proves_apply [Choreo.HasUniformChallenges p]
    {batch : Choreo.OracleScript X B Y D p} {a : PhaseMap p}
    {e : ChallengeNode oracleRoles p → ℝ≥0∞} {L : Set (X × B.Data)} {K : Set (Y × D.Data)}
    {x : X} {rest : Y → Batches D}
    (sound : (Choreo.oracleVerifier batch).rbrSoundnessUsing L K ⟨Choreo.uniformDraw p⟩ e)
    (price : ∀ n, e n ≤ bridgeCharge s (a n))
    (tail : ∀ tr, let r := ((batch x).eval d tr).2
      (rest r.1).Proves s r.2 (r ∈ K)) :
    (applyBatch batch x a rest).Proves s d ((x,d) ∈ L) := by
  refine proves_step (M := fun tr => ((batch x).eval d tr).2 ∈ K) ?_ tail
  refine changeSampler (u := inferInstance) ?_ price
  obtain ⟨F, hF⟩ := (OracleVerifier.rbrSoundnessUsing_iff ..).mp sound
  exact ⟨F.comap (fun _ : Unit => (x, d)) (fun _ tr hv =>
    (Choreo.oracleVerifier_validAcceptance_iff batch x d tr K).mpr hv), fun _ => hF (x, d)⟩

end Batches

namespace Configured

open private phasePrice_of_mem from BinaryJoltQed.Piop.Ledger.Proofs.Statements

theorem charge_of_mem {s : Spec.Shape} {phase : Phase}
    (h : phase ∈ ledger s (ScheduleInputs.ofShape s)) :
    bridgeCharge s (some phase.id) = phase.error := by
  simp [bridgeCharge, phasePrice_of_mem h, Phase.error]

theorem price_labels {s : Spec.Shape} {scope : s.configuration.InScope = true}
    {l : PhaseMap (binaryJoltSpec s scope)} (hl : PhaseCorrespondence s scope l)
    (n : ChallengeNode oracleRoles (binaryJoltSpec s scope)) :
    bridgeCharge s (l n) = binaryJoltNodeError s scope n := by
  unfold binaryJoltNodeError phaseAt
  by_cases h : Subsingleton ((challengeSpec oracleRoles (binaryJoltSpec s scope)).Range n)
  · rw [dite_eq_left h, (hl.omitted n).mpr h]
    rfl
  · rw [dite_eq_right h]
    obtain ⟨someInst, path, hp⟩ := hl.reachable n h
    obtain ⟨pos, hpos⟩ := hl.ordered someInst path
    obtain ⟨idx, name⟩ := hpos ⟨n, hp, h⟩
    change l n = _ at name
    rw [name, charge_of_mem (List.get_mem ..)]
    change (pos ⟨n, hp, h⟩).val = phasePosition (binaryJoltUniform s scope).uniform n at idx
    simp only [← idx, List.getElem?_eq_getElem (pos ⟨n, hp, h⟩).isLt]
    rfl

theorem sound_of_suffix (s : Spec.Shape) (scope : s.configuration.InScope = true)
    (P : Spec.Instance s → Witness s → Prop)
    (h : ∀ inst d, (afterCommit inst scope).Proves s d (P inst d)) :
    (Choreo.oracleVerifier (remaining s scope)).rbrSoundness {x | P x.1 x.2.2} Set.univ
      (remainingError s scope) := by
  obtain ⟨l, hl⟩ := base_ledger s scope
  have point (i : Spec.Instance s) (d : (OracleBundle.sum .empty (original s)).Data) :
      SoundAt (remainingError s scope) (P i d.2) (Batches.Passed (remaining s scope i) d) := by
    have valid := (h i d.2 _ _ _ (hl.batches i)).choose_spec
    have price (node : ChallengeNode oracleRoles (remainingSpec s scope)) :
        bridgeCharge s (l ⟨.inr ⟨⟨⟩, node.val⟩, node.property⟩) ≤ remainingError s scope node :=
      (price_labels hl _).le
    refine (Batches.changeSampler (v := remainingUniform s scope) valid price).mono id ?_
    intro tr checks
    unfold Batches.Passed remaining at checks
    erw [Choreo.eval_mapBundle] at checks
    exact checks
  rw [Choreo.rbrSoundness_iff_uniformDraw, OracleVerifier.rbrSoundnessUsing_iff]
  unfold SoundAt Interactive.rbrSoundnessUsing at point
  choose F bound using point
  refine ⟨{ toFun := fun path history x => (F x.1 x.2).toFun path history ()
            emptyTranscript := fun x => (F x.1 x.2).emptyTranscript ()
            proverMove := fun path hist x => (F x.1 x.2).proverMove path hist ()
            fullTranscript := fun path hist x hn ha =>
              (F x.1 x.2).fullTranscript path hist () hn
                ((Choreo.oracleVerifier_validAcceptance_iff _ _ _ _ _).mp ha).1 }, ?_⟩
  exact fun x => bound x.1 x.2 ()

end Configured
end BinaryJoltQed.Piop.Composition
