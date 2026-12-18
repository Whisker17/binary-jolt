import BinaryJoltQed.Piop.Hosted.Statements

/-! # Composing reductions with fixed public parameters

A continuation can use the weights or the prefix point even after the next reduction has
discarded them. We specialize its soundness certificate to those parameters at the input.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Hosted

open scoped ENNReal
open Interactive Interaction OracleComp PFunctor FreeM

variable {O : OracleBundle} {X Y Z : Type} {p q : OracleProtocolSpec}

/-- A reduction with the same attached oracles and no private auxiliary witness. -/
abbrev Step (O : OracleBundle) (X Y : Type) (p : OracleProtocolSpec) :=
  Choreo.OracleScript X O Y O p Unit Unit

/-- Perfect completeness under a side condition, and soundness for a possibly weaker output. -/
structure Secure (ok : Prop) (s : Step O X Y p) [Choreo.HasUniformChallenges p]
    (input : Set (X × O.Data)) (honest checked : Set (Y × O.Data))
    (err : ChallengeNode oracleRoles p → ℝ≥0∞) : Prop where
  /-- The honest prover establishes the full output. -/
  complete : ok → Choreo.PerfectlyComplete s {x | x.1 ∈ input} {y | y.1 ∈ honest}
  /-- Only the checked output is assumed true in the soundness direction. -/
  sound : (Choreo.oracleVerifier s).rbrSoundnessUsing input checked ⟨Choreo.uniformDraw p⟩ err

variable [Choreo.HasUniformChallenges p] [Choreo.HasUniformChallenges q] {ok : Prop}

/-- Compose two reductions when the intermediate language is the same in both directions. -/
theorem Secure.bind {s : Step O X Y p} {t : Step O Y Z q}
    {input : Set (X × O.Data)} {mid : Set (Y × O.Data)} {honest checked : Set (Z × O.Data)}
    {e : ChallengeNode oracleRoles p → ℝ≥0∞} {f : ChallengeNode oracleRoles q → ℝ≥0∞}
    (hs : Secure ok s input mid mid e) (ht : Secure ok t mid honest checked f) :
    Secure ok (fun x => (s x).bind t) input honest checked
      (combineDraw (m := fun _ => ℝ≥0∞) oracleRoles p (fun _ => q) e fun _ => f) where
  complete h := (hs.complete h).bind (ht.complete h)
  sound := by
    rw [Choreo.uniformDraw_append]
    exact Choreo.rbrSoundnessUsing_bind s t hs.sound ht.sound

/-- Choose the soundness certificate for the public input and pull it back along a statement map. -/
theorem specializeSound {s : X → Step O Y Z p} {input : Set (X × O.Data)}
    {mid : X → Set (Y × O.Data)} {checked : Set (Z × O.Data)}
    {e : ChallengeNode oracleRoles p → ℝ≥0∞}
    (f : X → Y) (hInput : ∀ x data, (f x, data) ∈ mid x → (x, data) ∈ input)
    (hs : ∀ x, (Choreo.oracleVerifier (s x)).rbrSoundnessUsing (mid x) checked
      ⟨Choreo.uniformDraw p⟩ e) :
    (Choreo.oracleVerifier fun x => s x (f x)).rbrSoundnessUsing input checked
      ⟨Choreo.uniformDraw p⟩ e := by
  simp only [OracleVerifier.rbrSoundnessUsing_iff, Interactive.rbrSoundnessUsing] at hs ⊢
  choose state bound using hs
  refine ⟨{
    toFun := fun path hist x => (state x.1).toFun path hist (f x.1, x.2)
    emptyTranscript := fun x hx => hInput x.1 x.2 ((state x.1).emptyTranscript _ hx)
    proverMove := fun path hist x => (state x.1).proverMove path hist (f x.1, x.2)
    fullTranscript := fun path hist x hfalse hacc => ?_
  }, ?_⟩
  · apply (state x.1).fullTranscript path hist (f x.1, x.2) hfalse
    rw [Choreo.oracleVerifier_validAcceptance_iff]
    exact (Choreo.oracleVerifier_validAcceptance_iff _ x.1 x.2 _ _).mp hacc
  · intro x hx
    exact bound x.1 (f x.1, x.2) (mt (hInput x.1 x.2) hx)

/-- Fix the public parameters of a reduction from the surrounding statement. -/
theorem Secure.specialize {s : X → Step O Y Z p} {input : Set (X × O.Data)}
    {mid : X → Set (Y × O.Data)} {honest checked : Set (Z × O.Data)}
    {e : ChallengeNode oracleRoles p → ℝ≥0∞}
    (f : X → Y) (hInput : ∀ x data, (f x, data) ∈ mid x ↔ (x, data) ∈ input)
    (hs : ∀ x, Secure ok (s x) (mid x) honest checked e) :
    Secure ok (fun x => s x (f x)) input honest checked e where
  complete h x w hx := (hs x.1).complete h (f x.1, x.2) w ((hInput _ _).mpr hx)
  sound := specializeSound (s := s) f (fun x d => (hInput x d).mp) fun x => (hs x).sound

omit [Choreo.HasUniformChallenges p] [Choreo.HasUniformChallenges q] in
/-- If the last block always rejects, the preceding block cannot change that verdict. -/
theorem rejectsBind {s : Step O X Y p} {t : Step O Y Z q}
    (rejects : ∀ y data tr, ((t y).eval data tr).1.all Choreo.VerifierCheck.holds = false)
    (x : X) (data : O.Data) (tr : OracleTranscript (p.append fun _ => q)) :
    (((s x).bind t).eval data tr).1.all Choreo.VerifierCheck.holds = false := by
  rw [← Generic.Transcript.append_split p (fun _ => q) tr, Choreo.eval_bind]
  simp only [List.all_append, rejects, Bool.and_false]

/-- A verifier that always rejects is sound for any input and output languages. -/
theorem soundOfRejects {s : Step O X Y p} {input : Set (X × O.Data)}
    {checked : Set (Y × O.Data)} {e : ChallengeNode oracleRoles p → ℝ≥0∞}
    (rejects : ∀ x data tr, ((s x).eval data tr).1.all Choreo.VerifierCheck.holds = false) :
    (Choreo.oracleVerifier s).rbrSoundnessUsing input checked ⟨Choreo.uniformDraw p⟩ e := by
  rw [OracleVerifier.rbrSoundnessUsing_iff]
  refine ⟨{
    toFun := fun _ _ _ => False
    emptyTranscript := fun _ h => h.elim
    proverMove := fun _ _ _ _ _ _ => id
    fullTranscript := fun path hist x _ hacc => ?_
  }, ?_⟩
  · have h := (Choreo.oracleVerifier_validAcceptance_iff s x.1 x.2 _ checked).mp hacc
    have hAll := List.all_eq_true.mpr h.1
    rw [rejects] at hAll
    contradiction
  · intros
    simp

/-- Prepend one prover message, with no error charge, to a reduction. -/
theorem Secure.send {t : Step O (X × Y) Z p} {input : Set (X × O.Data)}
    {mid : Set ((X × Y) × O.Data)} {honest checked : Set (Z × O.Data)}
    {e : ChallengeNode oracleRoles p → ℝ≥0∞}
    (msg : X → O.Data → Y)
    (honestMsg : ∀ x d, (x, d) ∈ input → ((x, msg x d), d) ∈ mid)
    (validMsg : ∀ x y d, ((x, y), d) ∈ mid → (x, d) ∈ input)
    (ht : Secure ok t mid honest checked e) :
    Secure ok (fun x => Choreo.send (P' := fun _ => Unit) Y
      (fun w d => pure ⟨msg x d, w⟩) (fun y => t (x, y))) input honest checked
      (combineDraw (m := fun _ => ℝ≥0∞) oracleRoles
        (OracleProtocolSpec.message Y fun _ => OracleProtocolSpec.done)
        (fun _ => p) (fun _ => 0) fun _ => e) := by
  let s : Step O X (X × Y) (OracleProtocolSpec.message Y fun _ => OracleProtocolSpec.done) :=
    fun x => Choreo.send (P' := fun _ => Unit) Y (fun w d => pure ⟨msg x d, w⟩)
      (fun y => Choreo.done (x, y) (OracleMap.id O))
  have hs : Secure ok s input mid mid (fun _ => 0) := by
    constructor
    · rintro _ ⟨x, d⟩ w hx obs hobs
      simp only [s, Choreo.jointRun, Choreo.jointRunAux_send, Choreo.liftUnif_pure,
        Choreo.done, Choreo.jointRunAux_finish, simulateQ_pure, mem_support_bind_iff,
        mem_support_pure_iff] at hobs
      obtain ⟨_, rfl, _, rfl, rfl⟩ := hobs
      exact ⟨rfl, honestMsg x d hx⟩
    · refine RBRSoundnessTree.oracleVerifier_rbrSoundnessUsing _ _ _ _ _ fun ⟨x,d⟩ hx =>
        .messageKeep fun y => .done fun _ hacc => hx (validMsg x y d ?_)
      exact ((Choreo.oracleVerifier_validAcceptance_iff s x d _ mid).mp hacc).2
  have h := hs.bind ht
  constructor
  · intro hok x w hx obs hobs
    apply h.complete hok x w hx obs
    simp only [s, Choreo.jointRun, Choreo.bind, Choreo.bindPath,
      Choreo.jointRunAux_send, Choreo.jointRunAux_verifierRun, Choreo.jointRunAux_mapBundle,
      Choreo.VerifierComp.eval_pure, List.all_nil, Bool.and_true] at hobs ⊢
    exact hobs
  · have sound := h.sound
    rw [OracleVerifier.rbrSoundnessUsing_iff] at sound ⊢
    convert sound using 1
    · rfl
    funext ⟨x,d⟩ ⟨y,tr⟩
    rw [Choreo.oracleVerifier_validAcceptance_iff, Choreo.oracleVerifier_validAcceptance_iff]
    simp only [s, Choreo.bind, Choreo.bindPath, Choreo.eval,
      Choreo.VerifierComp.eval_pure, Choreo.eval_mapBundle, List.nil_append]
    all_goals rfl

end BinaryJoltQed.Piop.Hosted
