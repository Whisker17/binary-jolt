import ArkLib.Interactive.Security.RoundByRound.Tree

/-!
# Recovering a soundness tree from a state function

A verifier's state function gives a soundness tree for each false input by restriction to
successive transcript prefixes.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Integer.Bridge.HostProofs

open Interactive Interaction PFunctor FreeM Interaction.TwoParty.Lens OracleComp
open scoped ENNReal

/-- Restrict a state function to each successive child and read off its local obligations. -/
private theorem stateTree {P : PFunctor.{1, 0}} (roles : PFunctor.Lens P rolePoly0)
    (p : FreeM P Unit) (accepts : Generic.Transcript roles p → Prop)
    (draw : QueryImpl (challengeSpec roles p) ProbComp) (ε : ChallengeNode roles p → ℝ≥0∞)
    (state : ∀ {t}, (path : Cursor.Spine p t) → PartialTranscriptAt roles path → Prop)
    (hmove : ∀ {a next} (path : Cursor.Spine p (.liftBind a next)) history,
      owner roles a = .sender → ¬ state path history → ∀ x,
        ¬ state (path.comp (.down (roles.toFunB a x) (.root _)))
          (PartialTranscriptAt.snoc roles path history x))
    (hfull : ∀ (path : Cursor.Spine p (.pure ())) history, ¬ state path history →
      ¬ accepts (PartialTranscriptAt.complete roles path history))
    (hbound : ∀ {a next} (path : Cursor.Spine p (.liftBind a next))
        (h : owner roles a = .receiver) history, ¬ state path history →
      Pr{let x ← sampleAt roles draw path h}[
        state (path.comp (.down (roles.toFunB a x) (.root _)))
          (PartialTranscriptAt.snoc roles path history x)] ≤ ε (spineChallenge roles path h)) :
    Nonempty (RBRSoundnessTree roles p (state (.root _) ⟨⟩) accepts draw ε) := by
  induction p with
  | pure u =>
    cases u
    exact ⟨.done (hfull (.root _) ⟨⟩)⟩
  | lift_bind a next ih =>
    let successor (x : Move roles a) :=
      state (.down (roles.toFunB a x) (.root _)) (⟨x, rfl⟩, ())
    let child (x : Move roles a) :
        RBRSoundnessTree roles (next (roles.toFunB a x)) (successor x)
          (fun tr => accepts ⟨x, tr⟩) (drawChild roles draw x) (errChild roles ε x) :=
      Classical.choice <| ih (roles.toFunB a x) _ _ _
        (fun path history => state (.down (roles.toFunB a x) path) (⟨x, rfl⟩, history))
        (fun path history => hmove (.down _ path) (⟨x, rfl⟩, history))
        (fun path history => hfull (.down _ path) (⟨x, rfl⟩, history))
        (fun path h history => hbound (.down _ path) h (⟨x, rfl⟩, history))
    constructor
    cases h : owner roles a with
    | sender => exact .proverMove h successor (hmove (.root _) ⟨⟩ h) child
    | receiver =>
      refine .challenge h successor (fun hfalse => ?_) child
      have hs : sampleAt roles draw (.root _) h = rootDraw roles a next draw h :=
        LawfulFunctor.id_map _
      erw [← hs]
      exact hbound (.root _) h ⟨⟩ hfalse

/-- An oracle verifier's soundness proof yields a tree for each false input. -/
def soundnessTree {p : OracleProtocolSpec} {A B : Type} {In Out : OracleBundle}
    {V : OracleVerifier p A B In Out} {L : Set (A × In.Data)} {R : Set (B × Out.Data)}
    {draw : QueryImpl (challengeSpec oracleRoles p) ProbComp} {ε : ChallengeNode oracleRoles p → ℝ≥0∞}
    (hs : V.rbrSoundnessUsing L R draw ε) {x} (hx : x ∉ L) :
    RBRSoundnessTree oracleRoles p False (fun tr => V.validAcceptance x tr R) draw ε := by
  rw [OracleVerifier.rbrSoundnessUsing_iff] at hs
  let F := hs.choose
  refine RBRSoundnessTree.weaken (curState := F.toFun (.root _) ⟨⟩ x)
    (fun _ h => hx (F.emptyTranscript x h)) (fun _ h => h) ?_
  apply Classical.choice
  refine stateTree oracleRoles p _ draw ε (fun path history => F.toFun path history x)
    (fun path history => F.proverMove path history x)
    (fun path history => F.fullTranscript path history x) ?_
  intro a next path h history hfalse
  have hstep := hs.choose_spec x hx a next path h history
  rw [prEvent_congr _ _ _ (fun _ => and_iff_right hfalse)] at hstep
  exact hstep


/-- If acceptance implies the starting state, every move can preserve that state. -/
def staticTree {p : OracleProtocolSpec} {state : Prop} {accepts : OracleTranscript p → Prop}
    {draw : QueryImpl (challengeSpec oracleRoles p) ProbComp}
    {ε : ChallengeNode oracleRoles p → ℝ≥0∞} (h : ∀ tr, accepts tr → state) :
    RBRSoundnessTree oracleRoles p state accepts draw ε :=
  Classical.choice <| stateTree oracleRoles p accepts draw ε (fun _ _ => state)
    (fun _ _ _ hn => fun _ => hn) (fun _ _ hn ha => hn (h _ ha))
    (fun _ _ _ hn => by simp [show ¬state from hn])

end BinaryJoltQed.Piop.Integer.Bridge.HostProofs
