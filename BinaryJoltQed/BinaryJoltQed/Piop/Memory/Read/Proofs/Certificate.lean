import BinaryJoltQed.Piop.Memory.Read.Statements

/-! Pointwise completeness and round-by-round soundness for scripts with fixed oracle data. -/

noncomputable section

namespace BinaryJoltQed.Piop.Memory.Read

open Interactive Interaction Sumcheck Matrix
open BinaryJoltQed.Protocol BinaryJoltQed.Verifier BinaryJoltQed.Verifier.Transcript
open BinaryJoltQed.Protocol.EvalContext (mleAt)
open PFunctor FreeM OracleComp
open scoped ENNReal NNReal

namespace Certificate

/-- Keep a condition fixed throughout a soundness tree. -/
private def guardTree (G : Prop) {p : OracleProtocolSpec} {A : Prop}
    {B : OracleTranscript p → Prop} {draw ε}
    (t : RBRSoundnessTree oracleRoles p A B draw ε) :
    RBRSoundnessTree oracleRoles p (G ∧ A) (fun tr => G ∧ B tr) draw ε := by
  induction t with
  | done h => exact .done fun hn h' => h (fun a => hn ⟨h'.1, a⟩) h'.2
  | proverMove hs next h _ ih =>
    exact .proverMove hs (fun x => G ∧ next x)
      (fun hn x hx => h (fun a => hn ⟨hx.1, a⟩) x hx.2) ih
  | challenge hr next h _ ih =>
    refine .challenge hr (fun x => G ∧ next x) (fun hn => ?_) ih
    by_cases hg : G
    · exact (prEvent_mono _ _ _ fun _ hx => hx.2).trans (h fun a => hn ⟨hg, a⟩)
    · exact (prEvent_eq_zero_of_forall_not _ _ fun _ hx => hg hx.1).trans_le bot_le

/-- At each leaf, continue with the tree for the remaining transcript. -/
private def graft {q : OracleProtocolSpec} {draw' : QueryImpl (challengeSpec oracleRoles q) ProbComp}
    {δ : ChallengeNode oracleRoles q → ℝ≥0∞}
    {p : OracleProtocolSpec} {A : Prop} {B : OracleTranscript p → Prop} {draw ε}
    (t : RBRSoundnessTree oracleRoles p A B draw ε)
    (C : OracleTranscript (p.append fun _ => q) → Prop)
    (k : ∀ tr, RBRSoundnessTree oracleRoles q (B tr)
      (fun rest => C (Generic.Transcript.append p (fun _ => q) tr rest)) draw' δ) :
    RBRSoundnessTree oracleRoles (p.append fun _ => q) A C
      ⟨combineDraw oracleRoles p (fun _ => q) draw fun _ => draw'⟩
      (combineDraw (m := fun _ => ℝ≥0∞) oracleRoles p (fun _ => q) ε fun _ => δ) := by
  induction t with
  | done h => exact (k ⟨⟩).weaken h (fun _ => id)
  | proverMove hs next h _ ih =>
    exact .proverMove hs next h fun x => ih x (fun tr => C ⟨x, tr⟩) (fun tr => k ⟨x, tr⟩)
  | challenge hr next h _ ih =>
    exact .challenge hr next h fun x => ih x (fun tr => C ⟨x, tr⟩) (fun tr => k ⟨x, tr⟩)

end Certificate

/-- Fixed oracle data give a common postcondition for honest runs and soundness trees. -/
structure Certificate {I O : OracleBundle} {X : Type} {p : OracleProtocolSpec}
    [Choreo.HasUniformChallenges p]
    (s : Choreo .oracle (.base I) O Unit Unit X p) (d : I.Data) (e : O.Data)
    (P : Prop) (Q : X → Prop) (ε : ChallengeNode oracleRoles p → ℝ≥0∞) : Prop where
  stable : ∀ tr, (s.eval d tr).2.2 = e
  honest : P → ∀ obs ∈ support (s.jointRunAux () d true),
    obs.2.2 = some obs.2.1.1 ∧ obs.2.1.1.2 = e ∧ Q obs.2.1.1.1
  sound : Nonempty (RBRSoundnessTree oracleRoles p P
    (fun tr => (∀ c ∈ (s.eval d tr).1, c.holds = true) ∧ Q (s.eval d tr).2.1)
    ⟨Choreo.uniformDraw p⟩ ε)

namespace Certificate

variable {I J O : OracleBundle} {X Y : Type} {p q : OracleProtocolSpec}
    {d : I.Data} {e : O.Data} {m : J.Data} {P : Prop} {Q : X → Prop} {R : Y → Prop}
    {ε : ChallengeNode oracleRoles p → ℝ≥0∞} {δ : ChallengeNode oracleRoles q → ℝ≥0∞}
    [Choreo.HasUniformChallenges p] [Choreo.HasUniformChallenges q]

/-- Equivalent predicates give the same certificate. -/
theorem congr {s : Choreo .oracle (.base I) O Unit Unit X p} {P' : Prop} {Q' : X → Prop}
    (h : Certificate s d e P Q ε) (hp : P' ↔ P) (hq : ∀ x, Q x ↔ Q' x) :
    Certificate s d e P' Q' ε := by
  rw [hp, ← funext fun x => propext (hq x)]
  exact h

/-- Transport a certificate along the input oracle map. -/
theorem mapped {s : Choreo .oracle (.base J) O Unit Unit X p} (f : OracleMap I J)
    (h : Certificate s (f.f d) e P Q ε) :
    Certificate (s.mapBundle (c' := .base I) f) d e P Q ε := by
  constructor
  · intro tr
    rw [Choreo.eval_mapBundle]
    exact h.stable tr
  · rw [Choreo.jointRunAux_mapBundle]
    exact h.honest
  · simp only [Choreo.eval_mapBundle]
    exact h.sound

/-- Compose certificates at the intermediate statement and oracle data. -/
theorem bindWhere {s : Choreo .oracle (.base I) J Unit Unit Y p}
    {k : Y → Choreo .oracle (.base J) O Unit Unit X q}
    (h : Certificate s d m P R ε) {H : Y → Prop}
    (eval : ∀ tr, H (s.eval d tr).2.1) (valid : ∀ y, R y → H y)
    (hk : ∀ y, H y → Certificate (k y) m e (R y) Q δ) :
    Certificate (s.bind k) d e P Q
      (combineDraw (m := fun _ => ℝ≥0∞) oracleRoles p (fun _ => q) ε fun _ => δ) := by
  constructor
  · intro tr
    rw [← Generic.Transcript.append_split p (fun _ => q) tr, Choreo.eval_bind]
    dsimp only
    rw [h.stable]
    exact (hk _ (eval _)).stable _
  · intro hp obs hobs
    obtain ⟨a, ha, b, hb, he⟩ :=
      Choreo.support_jointRunAux_bindPath s (fun _ => k) () d true obs hobs
    obtain ⟨ok, hd, hr⟩ := h.honest hp a ha
    rw [ok, Option.isSome_some, hd] at hb
    rw [he]
    exact (hk _ (valid _ hr)).honest hr b hb
  · rw [Choreo.uniformDraw_append]
    refine ⟨graft h.sound.some _ fun tr => ?_⟩
    refine RBRSoundnessTree.weaken (fun hn => hn) ?_ (guardTree _ (hk (s.eval d tr).2.1 (eval tr)).sound.some)
    intro rest
    rw [Choreo.eval_bind]
    dsimp only
    rw [h.stable]
    exact fun ⟨checks, out⟩ =>
      ⟨fun c hc => checks c (List.mem_append_left _ hc),
       fun c hc => checks c (List.mem_append_right _ hc), out⟩

/-- Without a reachability constraint the second script may start at any output. -/
theorem bind {s : Choreo .oracle (.base I) J Unit Unit Y p}
    {k : Y → Choreo .oracle (.base J) O Unit Unit X q}
    (h : Certificate s d m P R ε) (hk : ∀ y, Certificate (k y) m e (R y) Q δ) :
    Certificate (s.bind k) d e P Q
      (combineDraw (m := fun _ => ℝ≥0∞) oracleRoles p (fun _ => q) ε fun _ => δ) :=
  bindWhere (H := fun _ => True) h (fun _ => trivial) (fun _ _ => trivial) (fun y _ => hk y)

/-- A challenge carries truth pointwise and can hide a false premise only within its budget. -/
theorem challenge {C : Type} [SampleableType C]
    {k : C → Choreo .oracle (.base I) O Unit Unit X p}
    {err : ChallengeNode oracleRoles (OracleProtocolSpec.challenge C p) → ℝ≥0∞}
    (next : C → Prop) (keep : P → ∀ x, next x)
    (bound : ¬P → Pr{let x ← $ᵗ C}[next x] ≤ err ⟨.inl ⟨⟩, rfl⟩)
    (hk : ∀ x, Certificate (k x) d e (next x) Q (errChild oracleRoles err x)) :
    Certificate (.challenge C k) d e P Q err := by
  constructor
  · rintro ⟨x, tr⟩
    exact (hk x).stable tr
  · intro hp obs hobs
    simp only [Choreo.jointRunAux_challenge, mem_support_bind_iff,
      Choreo.support_simulateQ_liftChalChallenge, mem_support_pure_iff] at hobs
    obtain ⟨x, _, res, hres, rfl⟩ := hobs
    exact (hk x).honest (keep hp x) res hres
  · exact ⟨.oracleChallenge next bound fun x => (hk x).sound.some⟩

/-- An honest message may be recorded in the invariant because the output checks it. -/
theorem send {C : Type} {msg : Unit → I.Data → ProbComp ((_: C) × Unit)}
    {k : C → Choreo .oracle (.base I) O Unit Unit X p}
    {err : ChallengeNode oracleRoles (OracleProtocolSpec.message C fun _ => p) → ℝ≥0∞}
    (value : C) (correct : msg () d = pure ⟨value, ()⟩)
    (hk : ∀ x, Certificate (k x) d e (P ∧ x = value) Q (errChild oracleRoles err x)) :
    Certificate (.send C (P' := fun _ => Unit) msg k) d e P Q err := by
  constructor
  · rintro ⟨x, tr⟩
    exact (hk x).stable tr
  · intro hp obs hobs
    simp only [Choreo.jointRunAux_send, correct, Choreo.liftUnif_pure,
      mem_support_bind_iff, Choreo.support_simulateQ_liftChalMessage, mem_support_pure_iff] at hobs
    obtain ⟨_, rfl, res, hres, rfl⟩ := hobs
    exact (hk value).honest ⟨hp, rfl⟩ res hres
  · exact ⟨.message (fun x => P ∧ x = value) (fun hn _ hx => hn hx.1)
      fun x => (hk x).sound.some⟩

/-- At a terminal step, checks and output truth together must characterize the premise. -/
theorem finish {f : OracleMap I O} {decision : Choreo.VerifierComp (.base I) X}
    {err : ChallengeNode oracleRoles OracleProtocolSpec.done → ℝ≥0∞}
    (hd : f.f d = e)
    (spec : P ↔ (∀ c ∈ (Choreo.VerifierComp.eval (c := .base I) d decision).1, c.holds = true) ∧
      Q (Choreo.VerifierComp.eval (c := .base I) d decision).2) :
    Certificate (.finish f decision) d e P Q err := by
  constructor
  · exact fun _ => hd
  · intro hp obs hobs
    rw [Choreo.jointRunAux_finish, mem_support_pure_iff] at hobs
    subst obs
    obtain ⟨checks, out⟩ := spec.mp hp
    have passed : (Choreo.VerifierComp.eval (c := .base I) d decision).1.all Choreo.VerifierCheck.holds = true :=
      List.all_eq_true.mpr checks
    simp only [passed, Bool.and_self, ite_true]
    exact ⟨trivial, hd, out⟩
  · exact ⟨.done fun hn h => hn (spec.mpr h)⟩

end Certificate
end BinaryJoltQed.Piop.Memory.Read
