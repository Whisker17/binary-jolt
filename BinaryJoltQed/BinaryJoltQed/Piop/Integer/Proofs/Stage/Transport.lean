import BinaryJoltQed.Piop.Integer.StageStatements

/-!
# Comparing oracle scripts with a different final message

Two oracle scripts can use different final messages and still have the same
challenge events. The transfer lemmas compare their honest runs and accepting transcripts.
-/

namespace BinaryJoltQed.Piop.Integer.StageProof

open Interactive Interaction OracleComp PFunctor FreeM TwoParty.Lens Choreo
open scoped ENNReal

/-- A bounded state function supplies bad events at the first false-to-true transition. -/
theorem events {S : Type} (p : OracleProtocolSpec) {L : Set S}
    {accept : S → OracleTranscript p → Prop}
    (state : StateFunction oracleRoles p S L accept)
    {draw : QueryImpl (challengeSpec oracleRoles p) ProbComp}
    {err : ChallengeNode oracleRoles p → ℝ≥0∞} {x : S}
    (bound : state.BoundedAt draw err x) :
    ∃ bad : BadEventTree oracleRoles p, ¬ state.toFun (.root _) ⟨⟩ x →
      bad.Bounded draw err ∧ ∀ tr, accept x tr → bad.Occurs tr := by
  induction p generalizing L with
  | pure u =>
    cases u
    exact ⟨.done, fun outside => ⟨trivial, fun _ h =>
      (state.fullTranscript (.root _) ⟨⟩ x outside h).elim⟩⟩
  | liftBind a next ih =>
    have step (m : Move oracleRoles a) := ih (oracleRoles.toFunB a m) (state.child m) (bound.child m)
    choose k hk using step
    cases h : owner oracleRoles a with
    | sender =>
      refine ⟨.proverMove h k, fun outside => ?_⟩
      have child (m) := hk m (state.proverMove (.root _) ⟨⟩ x h outside m)
      exact ⟨fun m => (child m).1, fun ⟨m, tr⟩ => (child m).2 tr⟩
    | receiver =>
      let bad := fun m => (state.child m).toFun (.root _) ⟨⟩ x
      refine ⟨.challenge h bad k, fun outside => ?_⟩
      rw [BadEventTree.bounded_challenge]
      refine ⟨⟨?_, fun m good => (hk m good).1⟩, ?_⟩
      · have root := bound a next (.root _) h ⟨⟩
        rw [show sampleAt oracleRoles draw (.root _) h = rootDraw oracleRoles a next draw h
          from LawfulFunctor.id_map _] at root
        refine le_trans ?_ root
        exact prEvent_mono _ _ _ fun _ yes => ⟨outside, yes⟩
      · rintro ⟨m, tr⟩ accepted
        exact or_iff_not_imp_left.mpr fun good => (hk m good).2 tr accepted

/-- Changing a final sender move leaves every challenge event unchanged. -/
def SameEvents {p : OracleProtocolSpec} (a b : OracleTranscript p) : Prop :=
  ∀ e : BadEventTree oracleRoles p, e.Occurs a → e.Occurs b

/-- Common prefix moves preserve the implication between suffix events. -/
theorem SameEvents.prepend {q : OracleProtocolSpec} {a b : OracleTranscript q}
    (same : SameEvents a b) (p : OracleProtocolSpec) (tr : OracleTranscript p) :
    SameEvents (Generic.Transcript.append p (fun _ => q) tr a)
      (Generic.Transcript.append p (fun _ => q) tr b) := by
  induction p with
  | pure u => cases u; exact same
  | liftBind m next ih =>
    obtain ⟨x, rest⟩ := tr
    intro e
    cases e with
    | proverMove _ k => exact ih _ rest (k x)
    | challenge _ bad k => exact Or.imp_right (ih _ rest (k x))

/-- Retaining an earlier bundle changes only the data component of the result. -/
theorem keep_eval {B : OracleBundle} :
    {m : Mode} → {c : OracleScope} → {A : OracleBundle} → {P Q T : Type} → {p : m.Tree} →
    (s : Choreo m c A P Q T p) → (f : OracleMap c.bundle B) → (d : c.bundle.Data) →
    (tr : Generic.Transcript m.roles p) →
    (keepOracles s f).eval d tr = ((s.eval d tr).1, (s.eval d tr).2.1, f.f d)
  | _, _, _, _, _, _, _, .finish .., _, _, _ => rfl
  | .plain, _, _, _, _, _, _, .send _ _ k, f, d, ⟨x, tr⟩ => keep_eval (k x) f d tr
  | .oracle, _, _, _, _, _, _, .send _ _ k, f, d, ⟨x, tr⟩ => keep_eval (k x) f d tr
  | .oracle, c, _, _, _, _, _, .sendOracle X I _ k, f, d, ⟨x, tr⟩ =>
    keep_eval (k (OracleMap.snd c.bundle (OracleBundle.of X I)))
      (f.comp (OracleMap.fst c.bundle (OracleBundle.of X I))) (d, x) tr
  | .plain, _, _, _, _, _, _, .challenge _ k, f, d, ⟨x, tr⟩ => keep_eval (k x) f d tr
  | .oracle, _, _, _, _, _, _, .challenge _ k, f, d, ⟨x, tr⟩ => keep_eval (k x) f d tr
  | _, _, _, _, _, _, _, .proverUpdate _ k, f, d, tr => keep_eval k f d tr
  | _, _, _, _, _, _, _, .verifierRun prog k, f, d, tr => by
    simp only [keepOracles, eval, keep_eval (k _) f d tr]

/-- The joint run also replaces the output data in both the claim and the verdict. -/
theorem keep_run {B : OracleBundle} :
    {m : Mode} → {c : OracleScope} → {A : OracleBundle} → {P Q T : Type} → {p : m.Tree} →
    (s : Choreo m c A P Q T p) → (f : OracleMap c.bundle B) → (w : P) → (d : c.bundle.Data) →
    (ok : Bool) → (keepOracles s f).jointRunAux w d ok =
      (fun o => ⟨o.1, ((o.2.1.1.1, f.f d), o.2.1.2), o.2.2.map fun r => (r.1, f.f d)⟩) <$>
        s.jointRunAux w d ok
  | _, _, _, _, _, _, _, .finish .., _, _, _, _ => by
    simp only [keepOracles, jointRunAux, LawfulApplicative.map_pure]
    split <;> rfl
  | .plain, _, _, _, _, _, _, .send _ _ k, f, w, d, ok
  | .oracle, _, _, _, _, _, _, .send _ _ k, f, w, d, ok => by
    simp only [keepOracles, jointRunAux, _root_.map_bind]
    refine bind_congr fun ⟨x, w'⟩ => ?_
    simp only [keep_run (k x) f w' d ok, simulateQ_map, bind_map_left, LawfulApplicative.map_pure]
  | .oracle, c, _, _, _, _, _, .sendOracle X I _ k, f, w, d, ok => by
    simp only [keepOracles, jointRunAux, _root_.map_bind]
    refine bind_congr fun ⟨x, w'⟩ => ?_
    rw [keep_run (k (OracleMap.snd c.bundle (OracleBundle.of X I)))]
    simp only [simulateQ_map, bind_map_left, LawfulApplicative.map_pure]
    rfl
  | .plain, _, _, _, _, _, _, .challenge _ k, f, w, d, ok
  | .oracle, _, _, _, _, _, _, .challenge _ k, f, w, d, ok => by
    simp only [keepOracles, jointRunAux, _root_.map_bind]
    refine bind_congr fun x => ?_
    simp only [keep_run (k x) f w d ok, simulateQ_map, bind_map_left, LawfulApplicative.map_pure]
  | _, _, _, _, _, _, _, .proverUpdate _ k, f, w, d, ok => by
    simp only [keepOracles, jointRunAux, _root_.map_bind]
    exact bind_congr fun w' => keep_run k f w' d ok
  | _, _, _, _, _, _, _, .verifierRun prog k, f, w, d, ok =>
    keep_run (k (prog.eval d).2) f w d _

variable {A : OracleBundle} {T U X : Type} {p q : OracleProtocolSpec}

/-- A script on a fixed bundle with no additional witness. -/
abbrev Script (A : OracleBundle) (T : Type) (p : OracleProtocolSpec) :=
  Choreo .oracle (.base A) A Unit Unit T p

/-- Every transcript returns the input data. -/
def Keeps (s : Script A T p) : Prop :=
  ∀ (d : A.Data) (tr : OracleTranscript p), (s.eval d tr).2.2 = d

/-- Data preservation is closed under sequential composition. -/
theorem Keeps.bind {s : Script A T p} {t : T → Script A U q}
    (first : Keeps s) (last : ∀ x, Keeps (t x)) : Keeps (s.bind t) := by
  intro d tr
  obtain ⟨l, r, rfl⟩ : ∃ l r, Generic.Transcript.append p (fun _ => q) l r = tr :=
    ⟨_, _, Generic.Transcript.append_split _ _ tr⟩
  rw [eval_bind]
  dsimp only
  rw [last, first]

/-- Loops of data-preserving steps return the same bundle. -/
theorem keeps_loop {S : ℕ → Type} {round : ℕ → OracleProtocolSpec} {n : ℕ}
    {body : (i : Fin n) → S i → Script A (S (i + 1)) (round i)}
    {tail : S n → Script A T p} (step : ∀ i x, Keeps (body i x))
    (endStep : ∀ x, Keeps (tail x)) (x : S 0) :
    Keeps (repeatUp (T := S) (B := fun _ => A) (W := fun _ => Unit)
      (p := round) n body tail x) := by
  induction n generalizing p with
  | zero => exact endStep x
  | succ n ih =>
    rw [repeatUp_succ]
    exact ih (body := fun i => body i.castSucc) (fun i => step i.castSucc)
      (fun y => (step (Fin.last n) y).bind endStep)

/-- Acceptance with an output satisfying a predicate on the statement. -/
def Valid (s : Script A T p) (d : A.Data) (P : T → Prop) (tr : OracleTranscript p) :=
  (∀ c ∈ (s.eval d tr).1, c.holds = true) ∧ P (s.eval d tr).2.1

/-- Compare an implementation with a reference on fixed input data. Honest acceptance
transfers back, and a successful transcript transfers forward with the same challenge events. -/
structure Transfer (d : A.Data) (P : T → Prop) (Q : U → Prop)
    (s : Script A T p) (t : Script A U p) : Prop where
  honest : ∀ ok, ∀ o ∈ support (s.jointRunAux () d ok),
    ∃ v ∈ support (t.jointRunAux () d ok), v.2.2 = some v.2.1.1 →
      o.2.2 = some o.2.1.1 ∧ P o.2.1.1.1
  sound : ∀ tr, Valid s d P tr → ∃ tr', Valid t d Q tr' ∧ SameEvents tr' tr

namespace Transfer

variable {s : Script A T p} {t : Script A U p} {d : A.Data} {P : T → Prop} {Q : U → Prop}

/-- A common deterministic check does not change the comparison. -/
theorem check {name : String} {ok : Bool} (h : Transfer d P Q s t) :
    Transfer d P Q (Choreo.check name ok s) (Choreo.check name ok t) where
  honest flag := by rw [jointRunAux_check, jointRunAux_check]; exact h.honest _
  sound tr good := by
    simp only [Valid, eval_check, List.forall_mem_cons] at good ⊢
    obtain ⟨tr', ⟨checks, result⟩, same⟩ := h.sound tr ⟨good.1.2, good.2⟩
    exact ⟨tr', ⟨⟨good.1.1, checks⟩, result⟩, same⟩

/-- A common prover message selects corresponding continuations. -/
theorem send {msg : Unit → A.Data → ProbComp ((_ : X) × Unit)}
    {u : X → Script A T p} {v : X → Script A U p}
    (h : ∀ x, Transfer d P Q (u x) (v x)) :
    Transfer d P Q (.send X msg u) (.send X msg v) where
  honest ok o possible := by
    simp only [jointRunAux, mem_support_bind_iff, support_liftUnif,
      support_simulateQ_liftChalMessage, mem_support_pure_iff] at possible ⊢
    obtain ⟨⟨x, w⟩, sent, res, run, rfl⟩ := possible
    obtain ⟨other, run', accept⟩ := (h x).honest ok res run
    exact ⟨_, ⟨⟨x, w⟩, sent, other, run', rfl⟩, accept⟩
  sound := by
    rintro ⟨x, tr⟩ good
    obtain ⟨tr', valid, same⟩ := (h x).sound tr good
    refine ⟨⟨x, tr'⟩, valid, fun e => ?_⟩
    cases e with
    | proverMove _ k => exact same (k x)
    | challenge h => cases h

/-- A common challenge preserves the local bad event as well as all later events. -/
theorem challenge {u : X → Script A T p} {v : X → Script A U p}
    (h : ∀ x, Transfer d P Q (u x) (v x)) :
    Transfer d P Q (.challenge X u) (.challenge X v) where
  honest ok o possible := by
    simp only [jointRunAux, mem_support_bind_iff, support_drawRootChal,
      support_simulateQ_liftChalChallenge, mem_support_pure_iff] at possible ⊢
    obtain ⟨x, drawn, res, run, rfl⟩ := possible
    obtain ⟨other, run', accept⟩ := (h x).honest ok res run
    exact ⟨_, ⟨x, drawn, other, run', rfl⟩, accept⟩
  sound := by
    rintro ⟨x, tr⟩ good
    obtain ⟨tr', valid, same⟩ := (h x).sound tr good
    refine ⟨⟨x, tr'⟩, valid, fun e => ?_⟩
    cases e with
    | challenge _ _ k => exact Or.imp_right (same (k x))
    | proverMove h => cases h

/-- Bind a common prefix, keeping the same honest prefix run and transcript. -/
theorem bind {first : Script A X q} {u : X → Script A T p} {v : X → Script A U p}
    (keep : Keeps first) (h : ∀ x, Transfer d P Q (u x) (v x)) :
    Transfer d P Q (first.bind u) (first.bind v) where
  honest ok o possible := by
    obtain ⟨left, hl, right, hr, rfl⟩ :=
      (mem_support_jointRunAux_bindPath_iff first (fun _ => u) () d ok o).mp possible
    have data : left.2.1.1.2 = d :=
      (congrArg Prod.snd (jointRunAux_claim_eq_evalClaim first () d ok left hl)).trans (keep d _)
    rw [data] at hr
    obtain ⟨other, run, accept⟩ := (h _).honest _ right hr
    refine ⟨⟨Generic.Transcript.append q (fun _ => p) left.1 other.1, other.2⟩, ?_, accept⟩
    apply (mem_support_jointRunAux_bindPath_iff first (fun _ => v) () d ok _).mpr
    exact ⟨left, hl, other, by rw [data]; exact run, rfl⟩
  sound tr good := by
    obtain ⟨l, r, rfl⟩ : ∃ l r, Generic.Transcript.append q (fun _ => p) l r = tr :=
      ⟨_, _, Generic.Transcript.append_split _ _ tr⟩
    rw [Valid, eval_bind] at good
    simp only [keep d l, List.forall_mem_append] at good
    obtain ⟨r', ⟨checks, result⟩, same⟩ := (h (first.eval d l).2.1).sound r ⟨good.1.2, good.2⟩
    refine ⟨Generic.Transcript.append q (fun _ => p) l r', ?_, same.prepend q l⟩
    rw [Valid, eval_bind]
    simp only [keep d l, List.forall_mem_append]
    exact ⟨⟨good.1.1, checks⟩, result⟩

/-- Each iteration of the common loop may be moved into the tail. -/
theorem loop {S : ℕ → Type} {round : ℕ → OracleProtocolSpec} {n : ℕ}
    {body : (i : Fin n) → S i → Script A (S (i + 1)) (round i)}
    {u : S n → Script A T p} {v : S n → Script A U p}
    (step : ∀ i x, Keeps (body i x)) (tail : ∀ x, Transfer d P Q (u x) (v x)) (x : S 0) :
    Transfer d P Q
      (repeatUp (T := S) (B := fun _ => A) (W := fun _ => Unit) (p := round) n body u x)
      (repeatUp (T := S) (B := fun _ => A) (W := fun _ => Unit) (p := round) n body v x) := by
  induction n generalizing p with
  | zero => exact tail x
  | succ n ih =>
    rw [repeatUp_succ, repeatUp_succ]
    exact ih (body := fun i => body i.castSucc) (fun i => step i.castSucc)
      (fun y => bind (step (Fin.last n) y) tail)

end Transfer

end BinaryJoltQed.Piop.Integer.StageProof
