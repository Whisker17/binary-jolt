import ArkLib.Interactive.Choreo.CompletenessError
import ArkLib.Interactive.Choreo.Soundness
import ArkLib.Interactive.Security.RoundByRound.Tree

/-!
# Composing scripts at a fixed input and oracle assignment

Round-by-round soundness and honest acceptance compose when the second stage starts from the
statement and oracle data that the first stage returns.
-/

namespace BinaryJoltQed.Piop.Memory.Bytecode

open Interactive Interaction OracleComp PFunctor FreeM
open scoped ENNReal

namespace HostComposition

variable {p q : OracleProtocolSpec} {B : OracleBundle} {X Y : Type}

/-- A script with the same oracle bundle on both sides and no auxiliary witness. -/
abbrev Stage (B : OracleBundle) (X : Type) (p : OracleProtocolSpec) :=
  Choreo .oracle (.base B) B Unit Unit X p

/-- The verifier accepts and the output of the script satisfies the postcondition. -/
def Valid (s : Stage B X p) (d : B.Data) (post : X → B.Data → Prop)
    (tr : OracleTranscript p) : Prop :=
  let result := s.eval d tr
  (∀ chk ∈ result.1, chk.holds = true) ∧ post result.2.1 result.2.2

/-- Error assignment of two consecutive stages. -/
abbrev errors (e : ChallengeNode oracleRoles p → ℝ≥0∞)
    (f : ChallengeNode oracleRoles q → ℝ≥0∞) :=
  combineDraw (m := fun _ => ℝ≥0∞) oracleRoles p (fun _ => q) e fun _ => f

section Sound

variable [Choreo.HasUniformChallenges p] [Choreo.HasUniformChallenges q]
  {e : ChallengeNode oracleRoles p → ℝ≥0∞} {f : ChallengeNode oracleRoles q → ℝ≥0∞}
  {P P' : Prop} {A A' : OracleTranscript p → Prop}

/-- Round-by-round soundness at one fixed statement. The only remaining input is a unit. -/
def SoundAt {p : OracleProtocolSpec} [Choreo.HasUniformChallenges p]
    (e : ChallengeNode oracleRoles p → ℝ≥0∞) (P : Prop) (A : OracleTranscript p → Prop) : Prop :=
  Interactive.rbrSoundnessUsing oracleRoles p { _u : Unit | P } (fun _ => A) ⟨Choreo.uniformDraw p⟩ e

/-- A deterministic implication needs no bad challenge. -/
theorem SoundAt.direct (h : ∀ tr, A tr → P) : SoundAt e P A := by
  refine ⟨{ toFun := fun _ _ _ => P
            emptyTranscript := fun _ => id
            proverMove := fun _ _ _ _ hn _ => hn
            fullTranscript := fun _ _ _ hn ha => hn (h _ ha) }, ?_⟩
  intro _ _ a next path hrec history
  exact le_of_eq_of_le (prEvent_eq_zero_of_forall_not _ _ fun _ h => h.1 h.2) zero_le

/-- Restrict the accepting transcripts and weaken the conclusion at the root. -/
theorem SoundAt.mono (h : SoundAt e P A) (hin : P → P') (hout : ∀ tr, A' tr → A tr) :
    SoundAt e P' A' := by
  obtain ⟨F, hF⟩ := h
  refine ⟨{ toFun := F.toFun
            emptyTranscript := fun u hu => hin (F.emptyTranscript u hu)
            proverMove := F.proverMove
            fullTranscript := fun path hist u hn ha =>
              F.fullTranscript path hist u hn (hout _ ha) }, ?_⟩
  exact fun u hn => hF u (fun hp => hn (hin hp))

/-- Specialize a verifier's soundness theorem to one input. -/
theorem soundAt_of_verifier {s : X → Stage B Y p} {L : Set (X × B.Data)}
    {K : Set (Y × B.Data)}
    (h : (Choreo.oracleVerifier s).rbrSoundnessUsing L K ⟨Choreo.uniformDraw p⟩ e)
    (x : X) (d : B.Data) :
    SoundAt e ((x, d) ∈ L) (Valid (s x) d fun y d' => (y, d') ∈ K) := by
  obtain ⟨F, hF⟩ := (OracleVerifier.rbrSoundnessUsing_iff ..).mp h
  exact ⟨F.comap (fun _ : Unit => (x, d)) (fun _ tr hv =>
    (Choreo.oracleVerifier_validAcceptance_iff s x d tr K).mpr hv), fun _ => hF (x, d)⟩

/-- Assemble the state functions chosen separately for each input. -/
theorem verifier_of_soundAt {s : X → Stage B Y p} {L : Set (X × B.Data)}
    {K : Set (Y × B.Data)}
    (h : ∀ x d, SoundAt e ((x, d) ∈ L) (Valid (s x) d fun y d' => (y, d') ∈ K)) :
    (Choreo.oracleVerifier s).rbrSoundnessUsing L K ⟨Choreo.uniformDraw p⟩ e := by
  rw [OracleVerifier.rbrSoundnessUsing_iff]
  unfold SoundAt Interactive.rbrSoundnessUsing at h
  choose F hF using h
  refine ⟨{ toFun := fun path hist x => (F x.1 x.2).toFun path hist ()
            emptyTranscript := fun x => (F x.1 x.2).emptyTranscript ()
            proverMove := fun path hist x => (F x.1 x.2).proverMove path hist ()
            fullTranscript := fun path hist x hn ha =>
              (F x.1 x.2).fullTranscript path hist () hn
                ((Choreo.oracleVerifier_validAcceptance_iff s x.1 x.2 _ K).mp ha) }, ?_⟩
  exact fun x => hF x.1 x.2 ()

/-- The intermediate predicate may depend on the whole prefix transcript. -/
theorem SoundAt.append {final : OracleTranscript (p.append fun _ => q) → Prop}
    (h : SoundAt e P A) (tail : ∀ tr, SoundAt f (A tr)
      (fun rest => final (Generic.Transcript.append p (fun _ => q) tr rest))) :
    SoundAt (errors e f) P final := by
  unfold SoundAt
  rw [Choreo.uniformDraw_append]
  exact rbrSoundnessUsing_append oracleRoles (protocol₂ := fun _ => q)
    (draw₂ := fun _ => ⟨Choreo.uniformDraw q⟩) (ε₂ := fun _ => f)
    (Lmid := fun tr => {_u | A tr}) h tail (fun _ _ => id)

/-- Compose at the actual first output, retaining every check made before the second stage. -/
theorem sound_bind {s : Stage B X p} {t : X → Stage B Y q} {d : B.Data}
    {mid : X → B.Data → Prop} {post : Y → B.Data → Prop}
    (hs : SoundAt e P (Valid s d mid))
    (ht : ∀ tr : OracleTranscript p, let r := (s.eval d tr).2
      SoundAt f (mid r.1 r.2) (Valid (t r.1) r.2 post)) :
    SoundAt (errors e f) P (Valid (s.bind t) d post) := by
  refine hs.append ?_
  intro tr
  by_cases hc : ∀ chk ∈ (s.eval d tr).1, chk.holds = true
  · refine (ht tr).mono (fun hm => ⟨hc, hm⟩) ?_
    intro tr' h
    unfold Valid at h
    erw [Choreo.eval_bind] at h
    exact ⟨fun _ hm => h.1 _ (List.mem_append_right _ hm), h.2⟩
  · apply SoundAt.direct
    intro tr' h
    unfold Valid at h
    erw [Choreo.eval_bind] at h
    exact (hc fun _ hm => h.1 _ (List.mem_append_left _ hm)).elim

end Sound

/-- Uniform challenges give positive probability to every possible reply. -/
private theorem full_draw : {p : OracleProtocolSpec} → (u : Choreo.UniformChallenges p) →
    ∀ c, support (u.draw c) = Set.univ
  | _, .done, c => c.val.elim
  | _, .message _ _, ⟨.inl _, h⟩ => nomatch h
  | _, .message _ next, ⟨.inr ⟨x, n⟩, h⟩ => full_draw (next x) ⟨n, h⟩
  | _, .oracle _ _ _, ⟨.inl _, h⟩ => nomatch h
  | _, .oracle _ _ next, ⟨.inr ⟨⟨⟩, n⟩, h⟩ => full_draw next ⟨n, h⟩
  | _, @Choreo.UniformChallenges.challenge C inst _ _, ⟨.inl _, _⟩ => @support_uniformSample C inst
  | _, @Choreo.UniformChallenges.challenge _ _ _ next, ⟨.inr ⟨⟨⟩, n⟩, h⟩ => full_draw next ⟨n, h⟩

/-- Recover the support formulation of perfect completeness from a uniform full-support run. -/
theorem perfect_of_complete [u : Choreo.HasUniformChallenges p] {s : X → Stage B Y p}
    {L : Set ((X × B.Data) × Unit)} {K : Set ((Y × B.Data) × Unit)}
    (h : ∀ oracle, (Choreo.oracleReduction s).completeness oracle L K 0) :
    Choreo.PerfectlyComplete s L K := by
  let draw : QueryImpl (challengeSpec oracleRoles p) ProbComp := ⟨Choreo.uniformDraw p⟩
  let : MeasurableSpace (Outcome oracleRoles p (fun _ => (Y × B.Data) × Unit) (Y × B.Data)) := ⊤
  intro x w hx obs hobs
  have hprob := h (.ofStateless draw) x w hx
  change 1 - 0 ≤ 𝒟[(StatefulOracle.ofStateless draw).experiment
    ((Choreo.oracleReduction s).runOutcome x.1 x.2 w)] _ at hprob
  rw [Choreo.oracleReduction_runOutcome_eq_jointRun, ← prEvent_eq_evalDist_of_discrete,
    experiment_ofStateless, tsub_zero] at hprob
  have hfull : ∀ t, support ((QueryImpl.id' unifSpec + draw) t) = Set.univ := by
    rintro (coin | c)
    · exact OracleComp.support_query _
    · exact full_draw u.uniform c
  have hone := le_antisymm (prEvent_le_one _) hprob
  rw [prEvent_eq_one_iff, support_simulateQ_of_support_eq_univ _ hfull] at hone
  obtain ⟨out, hv, ho, hk⟩ := OutputJudgement.ofPair_honest_iff.mp (hone obs hobs)
  subst out
  exact ⟨hv, hk⟩

/-- Every possible honest execution accepts and satisfies the postcondition. -/
def HonestAt (s : Stage B X p) (d : B.Data) (post : X → B.Data → Prop) : Prop :=
  ∀ obs ∈ support (s.jointRunAux () d true),
    obs.2.2 = some obs.2.1.1 ∧ post obs.2.1.1.1 obs.2.1.1.2

/-- Chain two honest executions at the particular statement produced by the first one. -/
theorem honest_bind {s : Stage B X p} {t : X → Stage B Y q} {d : B.Data}
    {mid : X → B.Data → Prop} {post : Y → B.Data → Prop}
    (hs : HonestAt s d mid)
    (ht : ∀ x d', mid x d' → HonestAt (t x) d' post) :
    HonestAt (s.bind t) d post := by
  intro obs hobs
  obtain ⟨o₁, ho₁, o₂, ho₂, he⟩ :=
    Choreo.support_jointRunAux_bindPath s (fun _ => t) () d true obs hobs
  obtain ⟨hv, hm⟩ := hs o₁ ho₁
  rw [hv, Option.isSome_some] at ho₂
  rw [he]
  exact ht _ _ hm o₂ ho₂

end HostComposition
end BinaryJoltQed.Piop.Memory.Bytecode
