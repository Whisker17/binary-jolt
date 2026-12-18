import BinaryJoltQed.Piop.Integer.Exponent.Proofs.Full.Eval
import BinaryJoltQed.Piop.Integer.Proofs.Security

/-!
# Projecting the configured run onto the bit oracle

Each honest record or bit round uses the configured data only through the committed bits.
The same prover messages therefore occur in the run over the bit oracle. This allows the
modular perfect-completeness theorem to apply even when the sampler returns a composite.
-/

namespace BinaryJoltQed.Piop.Integer.FullFront

open Interactive Interaction Choreo OracleComp

variable {B D : OracleBundle} {X Y : Type} {p q : OracleProtocolSpec}

/-- Each honest outcome has a projected outcome with the same statement and acceptance bit. -/
def Projects (f : B.Data → D.Data) (s : Choreo .oracle (.base B) B Unit Unit X p)
    (t : Choreo .oracle (.base D) D Unit Unit X p) : Prop :=
  ∀ d ok o, o ∈ support (s.jointRunAux () d ok) →
    ∃ u ∈ support (t.jointRunAux () (f d) ok),
      u.2.1.1 = (o.2.1.1.1, f o.2.1.1.2) ∧ u.2.2.isSome = o.2.2.isSome

/-- Projection commutes with composition, including the cumulative verdict. -/
theorem Projects.bind {f : B.Data → D.Data}
    {s : Choreo .oracle (.base B) B Unit Unit X p}
    {t : Choreo .oracle (.base D) D Unit Unit X p}
    {s' : OracleScript X B Y B q} {t' : OracleScript X D Y D q}
    (h : Projects f s t) (h' : ∀ x, Projects f (s' x) (t' x)) :
    Projects f (s.bind s') (t.bind t') := by
  intro d ok o ho
  obtain ⟨v, hv, w, hw, hout⟩ :=
    support_jointRunAux_bindPath (p₂ := fun _ => q) s (fun _ => s') () d ok o ho
  obtain ⟨v', hv', hclaim, hok⟩ := h d ok v hv
  obtain ⟨w', hw', hc, hb⟩ := h' v.2.1.1.1 _ _ w hw
  refine ⟨⟨Generic.Transcript.append p (fun _ => q) v'.1 w'.1, w'.2⟩, ?_, ?_⟩
  · apply (mem_support_jointRunAux_bindPath_iff (p₂ := fun _ => q) t (fun _ => t') () _ _ _).mpr
    refine ⟨v', hv', w', ?_, rfl⟩
    rw [hclaim, hok]
    exact hw'
  · rw [hout]
    exact ⟨hc, hb⟩

/-- The same projection works throughout a loop with dependent statements. -/
theorem Projects.loop {T : ℕ → Type} {spec : ℕ → OracleProtocolSpec} {f : B.Data → D.Data}
    {n : ℕ} {s : (i : Fin n) → OracleScript (T i) B (T (i+1)) B (spec i)}
    {t : (i : Fin n) → OracleScript (T i) D (T (i+1)) D (spec i)}
    {s' : OracleScript (T n) B X B p} {t' : OracleScript (T n) D X D p}
    (hb : ∀ i x, Projects f (s i x) (t i x))
    (ht : ∀ x, Projects f (s' x) (t' x)) (x : T 0) :
    Projects f
      (repeatUp (T := T) (B := fun _ => B) (W := fun _ => Unit) (p := spec) n s s' x)
      (repeatUp (T := T) (B := fun _ => D) (W := fun _ => Unit) (p := spec) n t t' x) := by
  induction n generalizing p with
  | zero => exact ht x
  | succ n ih =>
    exact ih (s := fun i => s i.castSucc) (t := fun i => t i.castSucc)
      (s' := fun y => (s (Fin.last n) y).bind s') (t' := fun y => (t (Fin.last n) y).bind t')
      (fun i => hb i.castSucc)
      (fun y => Projects.bind (s' := s') (t' := t') (hb (Fin.last n) y) ht)

/-- Projection through deterministic prover messages that read the same projected data. -/
theorem Projects.send {f : B.Data → D.Data} {msg : D.Data → X} {rest : X → OracleProtocolSpec}
    {k : ∀ x, Choreo .oracle (.base B) B Unit Unit Y (rest x)}
    {l : ∀ x, Choreo .oracle (.base D) D Unit Unit Y (rest x)}
    (h : ∀ x, Projects f (k x) (l x)) :
    Projects f (.send X (fun w d => pure ⟨msg (f d), w⟩) k)
      (.send X (fun w d => pure ⟨msg d, w⟩) l) := by
  intro d ok o ho
  simp only [jointRunAux, mem_support_bind_iff, support_liftUnif, mem_support_pure_iff,
    support_simulateQ_liftChalMessage, exists_eq_left] at ho ⊢
  obtain ⟨v, hv, rfl⟩ := ho
  obtain ⟨u, hu, hc⟩ := h _ d ok v hv
  exact ⟨_, ⟨u, hu, rfl⟩, hc⟩

/-- Projection through a public random challenge. -/
theorem Projects.draw {f : B.Data → D.Data}
    {k : X → Choreo .oracle (.base B) B Unit Unit Y p}
    {l : X → Choreo .oracle (.base D) D Unit Unit Y p}
    (h : ∀ x, Projects f (k x) (l x)) : Projects f (.challenge X k) (.challenge X l) := by
  intro d ok o ho
  simp only [jointRunAux, mem_support_bind_iff, support_drawRootChal,
    support_simulateQ_liftChalChallenge, mem_support_pure_iff] at ho ⊢
  obtain ⟨x, hx, v, hv, rfl⟩ := ho
  obtain ⟨u, hu, hc⟩ := h x d ok v hv
  exact ⟨_, ⟨x, hx, u, hu, rfl⟩, hc⟩

/-- A check of public data updates both verdicts identically. -/
theorem Projects.check {f : B.Data → D.Data}
    {k : Choreo .oracle (.base B) B Unit Unit Y p}
    {l : Choreo .oracle (.base D) D Unit Unit Y p} {name : String} {test : Bool}
    (h : Projects f k l) : Projects f (k.check name test) (l.check name test) := by
  intro d ok o ho
  rw [jointRunAux_check] at ho ⊢
  exact h d (ok && test) o ho

/-- At a leaf the statement and check results suffice to project the run. -/
theorem Projects.finish {f : B.Data → D.Data}
    {prog : VerifierComp (.base B) X} {prog' : VerifierComp (.base D) X}
    (he : ∀ d, VerifierComp.eval (c := .base B) d prog =
      VerifierComp.eval (c := .base D) (f d) prog') :
    Projects f (.finish (OracleMap.id B) prog) (.finish (OracleMap.id D) prog') := by
  intro d ok o ho
  simp only [jointRunAux, mem_support_pure_iff] at ho ⊢
  subst o
  refine ⟨_, rfl, ?_⟩
  rw [he]
  split <;> exact ⟨rfl, rfl⟩

variable (sys : IntegerSystem) (bits : B.Data → sys.Bits)

/-- The optional first challenge is independent of the oracle bundle. -/
theorem joint_projects (n prime : ℕ) :
    Projects (D := integerBitsOracle sys) bits (drawJointOn B n prime)
      (drawJointOn (integerBitsOracle sys) n prime) := by
  cases n
  · apply Projects.finish
    intro d
    rfl
  · apply Projects.draw
    intro x
    apply Projects.finish
    intro d
    rfl

/-- Both loops and all their boundary checks project to the bit-only script. -/
theorem modular_projects (prime : ℕ) :
    Projects (D := integerBitsOracle sys) bits (modularFrontOn sys B bits prime)
      (modularFront sys prime) := by
  unfold modularFront modularFrontOn
  apply Projects.bind (joint_projects sys bits _ _)
  rintro ⟨p, joint⟩
  apply Projects.loop (T := RecordRoundState sys p) (spec := fun _ => outerRoundProtocolSpec)
  · intro i x
    unfold recordRoundOn
    apply Projects.send (B := B) (D := integerBitsOracle sys) (f := bits)
      (msg := fun d => encodeResidue p (recordRoundCoefficients sys d x).1)
    intro linear
    apply Projects.send (B := B) (D := integerBitsOracle sys) (f := bits)
      (msg := fun d => encodeResidue p (recordRoundCoefficients sys d x).2)
    intro quadratic
    apply Projects.check
    apply Projects.draw
    intro challenge
    apply Projects.finish
    intro d
    rfl
  intro recState
  apply Projects.send (B := B) (D := integerBitsOracle sys) (f := bits)
      (msg := fun d equation side =>
    encodeResidue p (sys.formAt p d equation side recState.challenges))
  intro claims
  apply Projects.check
  apply Projects.check
  apply Projects.draw
  intro weights
  apply Projects.loop (T := BitRoundState sys p) (spec := fun _ => innerRoundProtocolSpec)
  · intro i x
    unfold bitRoundOn
    apply Projects.send (B := B) (D := integerBitsOracle sys) (f := bits)
      (msg := fun d => encodeResidue p (bitRoundCoefficients sys d x).1)
    intro constant
    apply Projects.send (B := B) (D := integerBitsOracle sys) (f := bits)
      (msg := fun d => encodeResidue p (bitRoundCoefficients sys d x).2)
    intro quadratic
    apply Projects.check
    apply Projects.draw
    intro challenge
    apply Projects.finish
    intro d
    rfl
  intro bitState
  apply Projects.send (B := B) (D := integerBitsOracle sys) (f := bits)
      (msg := fun d => encodeResidue p
    (multilinearAt bitState.challenges (sys.bitTable p d)))
  intro value
  apply Projects.finish
  intro d
  rfl

/-- The modular front on configured data returns the same prime and a true query. -/
theorem modular_complete (prime : ℕ) (d : B.Data) (hsmall : prime < 2 ^ 128)
    (hpos : 0 < prime) (heqs : IntegerEquationsHold sys (bits d))
    (o) (ho : o ∈ support ((modularFrontOn sys B bits prime).jointRunAux () d true)) :
    o.2.2.isSome ∧ o.2.1.1.2 = d ∧ o.2.1.1.1.prime = prime ∧
      (o.2.1.1.1, bits d) ∈ bitQueryLanguage sys := by
  obtain ⟨v, hv, hout, hok⟩ := modular_projects sys bits prime d true o ho
  have hmod : ModularEquationsHold sys prime (bits d) := by
    intro eqn recIdx
    rw [heqs eqn recIdx, Int.cast_zero]
  obtain ⟨haccept, hquery⟩ := modularFront_perfectly_complete sys (prime, bits d) ()
    ⟨hpos, hsmall, hmod⟩ v hv
  have hdata : o.2.1.1.2 = d ∧ o.2.1.1.1.prime = prime := by
    rw [jointRunAux_claim_eq_evalClaim _ _ _ _ _ ho]
    exact modular_keeps sys bits prime d o.1
  change v.2.1.1 ∈ bitQueryLanguage sys at hquery
  rw [hout, hdata.1] at hquery
  exact ⟨by rw [← hok, haccept]; rfl, hdata.1, hdata.2, hquery⟩

/-- Recording the public transcript maps both outputs of an honest run in the same way. -/
theorem run_view : {m : Mode} → {c : OracleScope} → {O : OracleBundle} →
    {P Q : Type} → {p : m.Tree} → (s : Choreo m c O P Q X p) →
    (f : PublicMoves m p → X → Y) → (w : P) → (d : c.bundle.Data) → (ok : Bool) →
    (withVerifierView s f).jointRunAux w d ok =
      (fun o => ⟨o.1, ((f (publicTrace m p o.1) o.2.1.1.1, o.2.1.1.2), o.2.1.2),
        o.2.2.map fun r => (f (publicTrace m p o.1) r.1, r.2)⟩) <$> s.jointRunAux w d ok
  | .plain, _, _, _, _, _, .finish _ _, _, _, _, _
  | .oracle, _, _, _, _, _, .finish _ _, _, _, _, _ => by
      simp only [withVerifierView, jointRunAux, VerifierComp.eval_map, LawfulApplicative.map_pure]
      split <;> rfl
  | .plain, _, _, _, _, _, .send _ _ k, f, w, d, ok
  | .oracle, _, _, _, _, _, .send _ _ k, f, w, d, ok => by
      simp only [withVerifierView, jointRunAux, _root_.map_bind]
      refine bind_congr fun ⟨x, w'⟩ => ?_
      simp only [run_view (k x) (fun t => f ⟨x,t⟩) w' d ok, simulateQ_map, bind_map_left,
        LawfulApplicative.map_pure]
      rfl
  | .oracle, c, _, _, _, _, .sendOracle X I _ k, f, w, d, ok => by
      simp only [withVerifierView, jointRunAux, _root_.map_bind]
      refine bind_congr fun ⟨x, w'⟩ => ?_
      simp only [run_view (k (OracleMap.snd c.bundle (OracleBundle.of X I)))
        (fun t => f ⟨(), t⟩) w' (d, x) ok, simulateQ_map, bind_map_left, LawfulApplicative.map_pure]
      rfl
  | .plain, _, _, _, _, _, .challenge _ k, f, w, d, ok
  | .oracle, _, _, _, _, _, .challenge _ k, f, w, d, ok => by
      simp only [withVerifierView, jointRunAux, _root_.map_bind]
      refine bind_congr fun x => ?_
      simp only [run_view (k x) (fun t => f ⟨x,t⟩) w d ok, simulateQ_map, bind_map_left,
        LawfulApplicative.map_pure]
      rfl
  | _, _, _, _, _, _, .proverUpdate _ k, f, w, d, ok => by
      simp only [withVerifierView, jointRunAux, _root_.map_bind]
      exact bind_congr fun w' => run_view k f w' d ok
  | _, _, _, _, _, _, .verifierRun _ k, f, w, d, ok => by
      simp only [withVerifierView, jointRunAux]
      exact run_view _ f w d _

end BinaryJoltQed.Piop.Integer.FullFront
