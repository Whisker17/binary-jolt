import BinaryJoltQed.Piop.Router.Slots.Statements
import ArkLib.Interactive.Security.RoundByRound.Tree

/-!
# Composing certificates for additional checks

The extra check depends on the verifier's draws. Its soundness proof can ignore the
script's checks and reason directly about the output of the script on each transcript.
-/

namespace BinaryJoltQed.Piop.Router.Slots

open Interactive Interaction OracleComp PFunctor
open scoped ENNReal

noncomputable section

/-- Per-node errors of one oracle protocol. -/
abbrev Errors (p : OracleProtocolSpec) := ChallengeNode oracleRoles p → ℝ≥0∞

/-- Graft a certificate for the continuation onto each leaf of a certificate. -/
private def graft {q : OracleProtocolSpec} (dq : Choreo.Draw q) (eq : Errors q) :
    {p : OracleProtocolSpec} → {state : Prop} → {accept : OracleTranscript p → Prop} →
    {draw : QueryImpl (challengeSpec oracleRoles p) ProbComp} → {err : Errors p} →
    RBRSoundnessTree oracleRoles p state accept draw err →
    (result : OracleTranscript (FreeM.append p fun _ => q) → Prop) →
    (∀ tr, RBRSoundnessTree oracleRoles q (accept tr)
      (fun tail => result (Generic.Transcript.append p (fun _ => q) tr tail)) ⟨dq⟩ eq) →
    RBRSoundnessTree oracleRoles (FreeM.append p fun _ => q) state result
      ⟨combineDraw oracleRoles p (fun _ => q) draw fun _ => dq⟩
      (combineDraw (m := fun _ => ℝ≥0∞) oracleRoles p (fun _ => q) err fun _ => eq)
  | _, _, _, _, _, .done closing, _, next =>
      (next ⟨⟩).weaken closing (fun _ h => h)
  | _, _, _, _, _, .proverMove hs fresh step sub, result, next =>
      .proverMove hs fresh step fun x =>
        graft dq eq (sub x) (fun tr => result ⟨x, tr⟩) (fun tr => next ⟨x, tr⟩)
  | _, _, _, _, _, .challenge hr fresh bound sub, result, next =>
      .challenge hr fresh bound fun x =>
        graft dq eq (sub x) (fun tr => result ⟨x, tr⟩) (fun tr => next ⟨x, tr⟩)

/-- A tree starting at a true state has no obligation, even for an arbitrary continuation. -/
private def vacuous : {p : OracleProtocolSpec} → {state : Prop} → {accept : OracleTranscript p → Prop} →
    {draw : QueryImpl (challengeSpec oracleRoles p) ProbComp} → {err : Errors p} →
    state → RBRSoundnessTree oracleRoles p state accept draw err
  | .pure _, _, _, _, _, h => .done fun hn => (hn h).elim
  | .liftBind (.message _) _, _, _, _, _, h => .messageKeep fun _ => vacuous h
  | .liftBind (.oracle _ _) _, _, _, _, _, h => .proverMove rfl (fun _ => _) (fun hn => (hn h).elim) fun _ => vacuous h
  | .liftBind (.challenge _) _, state, _, _, _, h =>
      .challenge rfl (fun _ => state) (fun hn => (hn h).elim) fun _ => vacuous h

variable {O M N : OracleBundle} {A B : Type} {p q : OracleProtocolSpec}

/-- A soundness tree whose leaf predicate sees the output of the script. -/
def Tracks [Choreo.HasUniformChallenges p]
    (s : Choreo .oracle (.base O) M Unit Unit A p) (data : O.Data)
    (state : Prop) (post : A → M.Data → Prop) (err : Errors p) : Prop :=
  Nonempty (RBRSoundnessTree oracleRoles p state
    (fun tr => post (s.eval data tr).2.1 (s.eval data tr).2.2) ⟨Choreo.uniformDraw p⟩ err)

variable [Choreo.HasUniformChallenges p] [Choreo.HasUniformChallenges q]

/-- A true initial state certifies any postcondition. -/
theorem Tracks.of_true {s : Choreo .oracle (.base O) M Unit Unit A p} {data : O.Data}
    {state : Prop} {post : A → M.Data → Prop} {err : Errors p} (h : state) :
    Tracks s data state post err := ⟨vacuous h⟩

/-- A script and its continuation use disjoint nodes, so each keeps its own errors. -/
theorem Tracks.bind {s : Choreo .oracle (.base O) M Unit Unit A p}
    {k : A → Choreo .oracle (.base M) N Unit Unit B q} {data : O.Data} {state : Prop}
    {mid : A → M.Data → Prop} {post : B → N.Data → Prop} {err : Errors p} {cost : Errors q}
    (hs : Tracks s data state mid err)
    (hk : ∀ a d, Tracks (k a) d (mid a d) post cost) :
    Tracks (s.bind k) data state post
      (combineDraw (m := fun _ => ℝ≥0∞) oracleRoles p (fun _ => q) err fun _ => cost) := by
  classical
  unfold Tracks
  rw [Choreo.uniformDraw_append]
  obtain ⟨tree⟩ := hs
  refine ⟨graft (Choreo.uniformDraw q) cost tree _ (fun tr => ?_)⟩
  have he : (fun tail => post
      ((s.bind k).eval data (Generic.Transcript.append p (fun _ => q) tr tail)).2.1
      ((s.bind k).eval data (Generic.Transcript.append p (fun _ => q) tr tail)).2.2) =
      (fun tail => post ((k (s.eval data tr).2.1).eval (s.eval data tr).2.2 tail).2.1
        ((k (s.eval data tr).2.1).eval (s.eval data tr).2.2 tail).2.2) := by
    funext tail
    rw [Choreo.eval_bind]
  rw [he]
  exact Classical.choice (hk _ _)

/-- A certificate for every input yields soundness when the verifier adds its checks. -/
theorem sound_of_tracks {s : Choreo.OracleScript A O B M p Unit Unit}
    (before : A → O.Data → Prop) (after : B → M.Data → Prop) (err : Errors p)
    (cert : ∀ a d, Tracks (s a) d (before a d) after err) :
    (Choreo.oracleVerifier s).rbrSoundnessUsing {x | before x.1 x.2} {y | after y.1 y.2}
      ⟨Choreo.uniformDraw p⟩ err := by
  classical
  apply RBRSoundnessTree.oracleVerifier_rbrSoundnessUsing
  rintro ⟨a, d⟩ hn
  exact (Classical.choice (cert a d)).weaken (fun _ => hn) fun tr h =>
    ((Choreo.oracleVerifier_validAcceptance_iff s a d tr _).mp h).2

/-- Conjoining checks at the same draws costs only the error of one false input check. -/
theorem sound_forall {s : Choreo.OracleScript A O B M p Unit Unit}
    {I : Type} {err : Errors p} {before : Set (A × O.Data)} {after : Set (B × M.Data)}
    (inputs : I → Set (A × O.Data)) (outputs : I → Set (B × M.Data))
    (choose : ∀ a ∉ before, ∃ i, a ∉ inputs i)
    (finish : ∀ b ∈ after, ∀ i, b ∈ outputs i)
    (sound : ∀ i, (Choreo.oracleVerifier s).rbrSoundnessUsing (inputs i) (outputs i)
      ⟨Choreo.uniformDraw p⟩ err) :
    (Choreo.oracleVerifier s).rbrSoundnessUsing before after ⟨Choreo.uniformDraw p⟩ err := by
  classical
  simp only [OracleVerifier.rbrSoundnessUsing_iff, Interactive.rbrSoundnessUsing] at sound ⊢
  choose F bound using sound
  let selected (a) (h : a ∉ before) := Classical.choose (choose a h)
  refine ⟨{
    toFun := fun path hist a =>
      if h : a ∈ before then True else (F (selected a h)).toFun path hist a
    emptyTranscript := by
      intro a ha
      by_contra hn
      simp only [hn, ↓reduceDIte] at ha
      exact Classical.choose_spec (choose a hn) ((F (selected a hn)).emptyTranscript a ha)
    proverMove := by
      intro a next path hist stmt hs hn move
      by_cases h : stmt ∈ before
      · simp [h] at hn
      simp only [h, ↓reduceDIte] at hn ⊢
      exact (F (selected stmt h)).proverMove path hist stmt hs hn move
    fullTranscript := by
      rintro path hist ⟨a, d⟩ hn hv
      by_cases h : (a, d) ∈ before
      · simp [h] at hn
      simp only [h, ↓reduceDIte] at hn
      apply (F (selected _ h)).fullTranscript path hist _ hn
      rw [Choreo.oracleVerifier_validAcceptance_iff] at hv ⊢
      exact ⟨hv.1, finish _ hv.2 _⟩
  }, ?_⟩
  intro a ha pos next path hr hist
  simp only [ha, ↓reduceDIte]
  exact bound (selected a ha) a (Classical.choose_spec (choose a ha)) pos next path hr hist

end

end BinaryJoltQed.Piop.Router.Slots
