import BinaryJoltQed.Piop.Integer.Exponent.Statements
import BinaryJoltQed.Piop.Integer.Proofs.Composition

/-!
# Evaluation of the integer front

The verifier view exposes the record draws without changing any checks. Every round leaves
the configured oracle data in place, even on transcripts that fail a check.
-/

namespace BinaryJoltQed.Piop.Integer.FullFront

open Interactive Interaction Choreo OracleComp BF128Ghash

/-- Keep precisely the moves visible to the verifier. -/
def publicTrace : (m : Mode) → (p : m.Tree) → Generic.Transcript m.roles p → PublicMoves m p
  | .plain, _, tr => tr
  | .oracle, p, tr => toView p tr

/-- Mapping a final decision leaves its checks and output oracles in place. -/
private theorem finish_map {X Y : Type} {c : OracleScope} {O : OracleBundle}
    (oracles : OracleMap c.bundle O) (decision : VerifierComp c X) (f : X → Y)
    (d : c.bundle.Data) :
    (((f <$> decision).eval d).1, ((f <$> decision).eval d).2, oracles.f d) =
      ((decision.eval d).1, f (decision.eval d).2, oracles.f d) := by
  rw [VerifierComp.eval_map]

/-- Reading public moves only changes the final statement. -/
theorem eval_view {X Y : Type} : {m : Mode} → {c : OracleScope} → {O : OracleBundle} →
    {P Q : Type} → {p : m.Tree} → (s : Choreo m c O P Q X p) →
    (f : PublicMoves m p → X → Y) → (d : c.bundle.Data) → (tr : Generic.Transcript m.roles p) →
    (withVerifierView s f).eval d tr =
      ((s.eval d tr).1, f (publicTrace m p tr) (s.eval d tr).2.1, (s.eval d tr).2.2)
  | .plain, _, _, _, _, _, .finish oracles decision, f, d, ⟨⟩
  | .oracle, _, _, _, _, _, .finish oracles decision, f, d, ⟨⟩ =>
      finish_map oracles decision (f ⟨⟩) d
  | .plain, _, _, _, _, _, .send _ _ k, f, d, ⟨x,tr⟩ =>
      eval_view (k x) (fun t => f ⟨x,t⟩) d tr
  | .oracle, _, _, _, _, _, .send _ _ k, f, d, ⟨x,tr⟩ =>
      eval_view (k x) (fun t => f ⟨x,t⟩) d tr
  | .oracle, c, _, _, _, _, .sendOracle X I _ k, f, d, ⟨x,tr⟩ =>
      eval_view (k (OracleMap.snd c.bundle (OracleBundle.of X I))) (fun t => f ⟨(),t⟩) (d,x) tr
  | .plain, _, _, _, _, _, .challenge _ k, f, d, ⟨x,tr⟩ =>
      eval_view (k x) (fun t => f ⟨x,t⟩) d tr
  | .oracle, _, _, _, _, _, .challenge _ k, f, d, ⟨x,tr⟩ =>
      eval_view (k x) (fun t => f ⟨x,t⟩) d tr
  | _, _, _, _, _, _, .proverUpdate _ k, f, d, tr => by
      simp only [withVerifierView, eval, eval_view k f d tr]
  | _, _, _, _, _, _, .verifierRun prog k, f, d, tr => by
      simp only [withVerifierView, eval, eval_view (k (prog.eval d).2) f d tr]

variable {B : OracleBundle} {X Y : Type} {p q : OracleProtocolSpec}

/-- An evaluation invariant on the output, quantified over all transcripts. -/
def Ensures (s : Choreo .oracle (.base B) B Unit Unit X p)
    (post : X → Prop) : Prop :=
  ∀ (d : B.Data) (tr : OracleTranscript p), (s.eval d tr).2.2 = d ∧ post (s.eval d tr).2.1

/-- Compose two evaluations through an intermediate invariant. -/
theorem Ensures.bind {s : Choreo .oracle (.base B) B Unit Unit X p}
    {t : OracleScript X B Y B q} {post : Y → Prop}
    {mid : X → Prop}
    (hs : Ensures s mid) (ht : ∀ x, mid x → Ensures (t x) post) :
    Ensures (s.bind t) post := by
  intro d tr
  rw [← Generic.Transcript.append_split p (fun _ => q) tr, eval_bind]
  dsimp only
  rw [(hs d _).1]
  exact ht _ (hs d _).2 _ _

/-- Iterating data-preserving rounds retains the tail's postcondition. -/
theorem Ensures.loop {T : ℕ → Type} {spec : ℕ → OracleProtocolSpec}
    {n : ℕ} {body : (i : Fin n) → OracleScript (T i) B (T (i+1)) B (spec i)}
    {tail : OracleScript (T n) B X B p} {post : X → Prop}
    (hb : ∀ i x, Ensures (body i x) (fun _ => True)) (ht : ∀ x, Ensures (tail x) post)
    (x : T 0) :
    Ensures (repeatUp (T := T) (B := fun _ => B) (W := fun _ => Unit) (p := spec)
      n body tail x) post := by
  induction n generalizing p with
  | zero => exact ht x
  | succ n ih =>
    exact ih (body := fun i => body i.castSucc)
      (tail := fun y => (body (Fin.last n) y).bind tail)
      (fun i => hb i.castSucc) (fun y => Ensures.bind (s := body (Fin.last n) y) (t := tail)
        (hb (Fin.last n) y) (fun x _ => ht x))

/-- Fixing the variables of a symbolic layer never changes the underlying bundle. -/
theorem fix_layer (B : OracleBundle) {n : ℕ} (r : Fin n → ConcreteBF128Ghash) (d : B.Data) :
    ((layerSummand B).eqFactored.fixOracles r).f d = d := by
  induction n with
  | zero => rfl
  | succ n ih => exact ih (Fin.tail r)

/-- Every layer keeps the full bundle through the weighted loop and selector. -/
theorem layer_keeps (s : LeafSources) (a : ExponentSchedule s.system.logBits) {prime : ℕ}
    (point : Fin s.system.logBits → ZMod prime) (i : ℕ) (x : LayerState a i) :
    Ensures (exponentLayer s a point i x) (fun _ => True) := by
  unfold exponentLayer
  apply Ensures.bind (mid := fun _ => True)
  · intro d tr
    constructor
    · unfold layerRounds
      erw [eval_mapStmt]
      dsimp only
      erw [Sumcheck.WeightedSummand.eval_sumcheckWith,
        Sumcheck.WeightedSummand.eval_sumcheckWith_data]
      exact fix_layer _ _ _
    · trivial
  · intro _ _ d tr
    exact ⟨rfl, trivial⟩

/-- A point draw leaves all oracles unchanged, including the empty draw. -/
theorem point_keeps (n : ℕ) (x : X) : Ensures (drawPoint X B n x) (fun _ => True) := by
  cases n <;> exact fun _ _ => ⟨rfl, trivial⟩

/-- A vector message leaves all oracles unchanged, including an omitted message. -/
theorem send_keeps (n : ℕ) (msg : B.Data → Fin n → ConcreteBF128Ghash) (x : X) :
    Ensures (sendFieldValues X B n msg x) (fun _ => True) := by
  cases n <;> exact fun _ _ => ⟨rfl, trivial⟩

variable (s : LeafSources) (a : ExponentSchedule s.system.logBits)

/-- The final split check leaves the bundle untouched. -/
theorem splits_keep (weight target leaf) :
    Ensures (bindSplits s a weight target leaf) (fun _ => True) := by
  unfold bindSplits
  apply Ensures.bind (send_keeps _ _ _)
  exact fun _ _ _ _ => ⟨rfl, trivial⟩

/-- The argument after the optional commitment only reads its bundled oracles. -/
theorem argument_keeps (query : BitQuery s.system) :
    Ensures (exponentArgument s a query) (fun _ => True) := by
  unfold exponentArgument
  apply Ensures.bind (mid := fun _ => True)
  · exact fun _ _ => ⟨rfl, trivial⟩
  intro partials _
  apply Ensures.bind (point_keeps _ _)
  intro column _
  apply Ensures.bind (send_keeps _ _ _)
  intro roots _
  apply Ensures.bind (point_keeps _ _)
  intro slots _
  apply Ensures.loop (T := LayerState a) (spec := layerProtocolSpec a)
  · exact fun i => layer_keeps s a query.point i
  · intro leaf d tr
    obtain ⟨leaves, coeffs, rest⟩ := tr
    exact splits_keep s a (a.tableWeight query.point leaf.point coeffs)
      (splitTarget s (a.tableWeight query.point leaf.point coeffs)
        (a.combinedValue leaf.point coeffs leaves partials)) leaf d rest

/-- The optional oracle extends the bundle without replacing the original data. -/
theorem payload_keeps (b : Bool) (query : BitQuery s.system) (d : s.bundle.Data)
    (tr : OracleTranscript (payloadProtocolSpec a b)) :
    configuredData s a b ((sendPayload s a b query).eval d tr).2.2 = d := by
  cases b <;> rfl

/-- The configured data pass through the exponent front on every transcript. -/
theorem exponent_keeps (query : BitQuery s.system) (d : s.bundle.Data)
    (tr : OracleTranscript (exponentFrontProtocolSpec a s)) :
    configuredData s a a.hasAuxiliary ((exponentFront s a query).eval d tr).2.2 = d := by
  unfold exponentFront
  rw [← Generic.Transcript.append_split (payloadProtocolSpec a a.hasAuxiliary)
    (fun _ => exponentArgumentProtocolSpec a s) tr]
  erw [eval_bind]
  dsimp only
  rw [(argument_keeps s a _ _ _).1]
  exact payload_keeps _ _ _ _ _ _

/-- The initial joint draw keeps the modulus and the input oracles. -/
theorem joint_keeps (n prime : ℕ) :
    Ensures (drawJointOn B n prime) (fun result => result.1 = prime) := by
  cases n <;> exact fun _ _ => ⟨rfl, rfl⟩

/-- The two modular Sum-checks retain their input prime and oracle data. -/
theorem modular_keeps (system : IntegerSystem) (bits : B.Data → system.Bits) (prime : ℕ) :
    Ensures (modularFrontOn system B bits prime) (fun query => query.prime = prime) := by
  unfold modularFrontOn
  apply Ensures.bind (joint_keeps _ _)
  rintro ⟨p, joint⟩ hp
  change p = prime at hp
  subst p
  apply Ensures.loop (T := RecordRoundState system _) (spec := fun _ => outerRoundProtocolSpec)
  · exact fun _ _ _ _ => ⟨rfl, trivial⟩
  · intro state d tr
    obtain ⟨claims, weights, rest⟩ := tr
    dsimp only [withInputOracles, eval, eval_check]
    apply Ensures.loop (T := BitRoundState system prime) (B := B)
      (post := fun output : BitQuery system => output.prime = prime)
      (n := system.logBits) (spec := fun _ => innerRoundProtocolSpec)
    · exact fun _ _ _ _ => ⟨rfl, trivial⟩
    · exact fun _ _ _ => ⟨rfl, rfl⟩

/-- A prefix with no stage data can run in a context carrying an arbitrary predicate. -/
noncomputable def prefixContext (ctx : FullFrontContext s) : FrontContext s.system where
  Stage := ctx.Stage
  StageOut := ctx.Stage × BitQuery s.system
  bundle := s.bundle
  bitsOf := s.bitsOf
  updateOutput := Prod.mk
  restOf := Prod.fst
  pendingQuery := Prod.snd
  restOf_updateOutput _ _ := rfl
  pendingQuery_updateOutput _ _ := rfl
  carried := ctx.carried

variable (ctx : FullFrontContext s)

/-- The first script collects the record challenges from the verifier's view. -/
def recordView (p : OracleProtocolSpec) (front : OracleScript Unit s.bundle (BitQuery s.system)
    s.bundle (PFunctor.FreeM.append p fun _ => modularFrontProtocolSpec s.system)) :
    OracleScript Unit s.bundle (FrontPoints s.system) s.bundle
      (PFunctor.FreeM.append p fun _ => modularFrontProtocolSpec s.system) :=
  fun x => withVerifierView (front x) (frontPoints s.system p)

/-- The exponent suffix attaches the claims to the previous statement. -/
noncomputable def attach (stage : ctx.Stage) :
    OracleScript (FrontPoints s.system) s.bundle (FullFrontOutput s a ctx) (exponentOracles s a)
      (exponentFrontProtocolSpec a s) :=
  fun points => (exponentFront s a points.query).mapStmt
    (FullFrontContext.update s a ctx stage points)

/-- Evaluation of the composite is evaluation of the two scripts on their transcript pieces. -/
theorem eval_accumulate (p : OracleProtocolSpec)
    (front : OracleScript Unit s.bundle (BitQuery s.system) s.bundle
      (PFunctor.FreeM.append p fun _ => modularFrontProtocolSpec s.system))
    (stage : ctx.Stage) (d : s.bundle.Data)
    (prefixTr : OracleTranscript
      (PFunctor.FreeM.append p fun _ => modularFrontProtocolSpec s.system))
    (suffixTr : OracleTranscript (exponentFrontProtocolSpec a s)) :
    (accumulateFront s a ctx p front stage).eval d
      (Generic.Transcript.append _ (fun _ => exponentFrontProtocolSpec a s) prefixTr suffixTr) =
    let first := (recordView s p front ()).eval d prefixTr
    let last := (attach s a ctx stage first.2.1).eval first.2.2 suffixTr
    (first.1 ++ last.1, last.2) := by
  exact eval_bind (recordView s p front ()) (attach s a ctx stage) d prefixTr suffixTr

/-- The accumulated statement and the original oracle data pass through any preserving prefix. -/
theorem accumulate_keeps (p : OracleProtocolSpec)
    (front : OracleScript Unit s.bundle (BitQuery s.system) s.bundle
      (PFunctor.FreeM.append p fun _ => modularFrontProtocolSpec s.system))
    (stage : ctx.Stage) (d : s.bundle.Data)
    (tr : OracleTranscript (PFunctor.FreeM.append
      (PFunctor.FreeM.append p fun _ => modularFrontProtocolSpec s.system)
      fun _ => exponentFrontProtocolSpec a s))
    (h : ∀ t, ((front ()).eval d t).2.2 = d) :
    let result := (accumulateFront s a ctx p front stage).eval d tr
    result.2.1.previous = stage ∧ configuredData s a a.hasAuxiliary result.2.2 = d := by
  rw [← Generic.Transcript.append_split (PFunctor.FreeM.append p fun _ =>
      modularFrontProtocolSpec s.system) (fun _ => exponentFrontProtocolSpec a s) tr,
      eval_accumulate]
  dsimp only [attach, recordView]
  erw [eval_view, eval_mapStmt]
  exact ⟨rfl, (exponent_keeps s a _ _ _).trans (h _)⟩

/-- The sampled or fixed prime prefix preserves the configured data. -/
theorem preserves : FullBitzFrontPreserves := by
  intro s a ctx source stage d tr
  apply accumulate_keeps
  intro t
  unfold bitzFrontOn
  rw [← Generic.Transcript.append_split (primeProtocolSpec source)
    (fun _ => modularFrontProtocolSpec s.system) t]
  erw [eval_bind]
  dsimp only
  rw [(modular_keeps s.system s.bitsOf _ _ _).1]
  cases source <;> rfl

/-- The ideal prime prefix also preserves the configured data. -/
theorem ideal_preserves : IdealFullBitzFrontPreserves := by
  intro s a ctx interval stage d tr
  apply accumulate_keeps
  intro t
  unfold idealBitzFrontOn
  rw [← Generic.Transcript.append_split (idealPrimeProtocolSpec interval)
    (fun _ => modularFrontProtocolSpec s.system) t]
  erw [eval_bind]
  dsimp only
  exact (modular_keeps s.system s.bitsOf _ _ _).1

/-- Matching prime draws leave the same modular challenges and the same suffix input. -/
theorem eval_agrees : FullBitzFrontEvalAgreesIdeal := by
  intro s a ctx interval work draws prime hprime stage d modular exponent
  unfold fullBitzFront idealFullBitzFront
  erw [eval_accumulate, eval_accumulate]
  dsimp only [recordView]
  simp only [eval_view]
  unfold bitzFrontOn idealBitzFrontOn
  erw [eval_bind, eval_bind]
  simp only [choosePrimeOn, chooseIdealPrimeOn, withInputOracles, eval,
    VerifierComp.eval_monadBind, VerifierComp.eval_monadPure, VerifierComp.eval_check,
    sampledPrime, hprime, Except.toOption, Option.getD_some, Option.isSome_some,
    List.nil_append, List.cons_append, List.mem_cons, forall_eq_or_imp, decide_true,
    true_and]
  exact ⟨rfl, Iff.rfl⟩

end BinaryJoltQed.Piop.Integer.FullFront
