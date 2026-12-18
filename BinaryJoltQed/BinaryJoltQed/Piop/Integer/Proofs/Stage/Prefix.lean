import BinaryJoltQed.Piop.Integer.StageStatements
import BinaryJoltQed.Piop.Integer.Proofs.Composition
import BinaryJoltQed.Piop.Integer.Proofs.Sampler
import BinaryJoltQed.Piop.Integer.Proofs.Refinement

/-!
# Transport of the modular front to the configured query language

The modular front carries the earlier statement through the prime draw and the
Sum-check rounds. Its output is an admissible query on the configured bits.
-/

namespace BinaryJoltQed.Piop.Integer.StageProof

open Interactive Interaction OracleComp Verifier.Transcript
open scoped ENNReal

/-- The prefix context just pairs each pending query with the old statement. -/
noncomputable def context (stage : IntegerStage) : FrontContext stage.plan.system where
  Stage := stage.Stage
  StageOut := stage.Stage × BitQuery stage.plan.system
  bundle := stage.bundle
  bitsOf := stage.bits
  updateOutput := Prod.mk
  restOf := Prod.fst
  pendingQuery := Prod.snd
  restOf_updateOutput _ _ := rfl
  pendingQuery_updateOutput _ _ := rfl
  carried := stage.carried

/-- Two evaluations agree on checks and result, preserve data and satisfy a postcondition. -/
private def Agree {A B : OracleBundle} {T : Type} {p : OracleProtocolSpec}
    (a : A.Data) (b : B.Data) (P : T → Prop)
    (s : Choreo .oracle (.base A) A Unit Unit T p)
    (t : Choreo .oracle (.base B) B Unit Unit T p) : Prop :=
  ∀ tr : OracleTranscript p, (s.eval a tr).1 = (t.eval b tr).1 ∧
    (s.eval a tr).2.1 = (t.eval b tr).2.1 ∧ (s.eval a tr).2.2 = a ∧ (t.eval b tr).2.2 = b ∧
    P (s.eval a tr).2.1

/-- Identical evaluations of a prefix allow the same state in both continuations. -/
private theorem agree_bind {A B : OracleBundle} {T X : Type} {p q : OracleProtocolSpec}
    {a : A.Data} {b : B.Data} {P : T → Prop} {Q : X → Prop}
    {s : Choreo .oracle (.base A) A Unit Unit X p}
    {t : Choreo .oracle (.base B) B Unit Unit X p}
    {u : Choreo.OracleScript X A T A q} {v : Choreo.OracleScript X B T B q}
    (first : Agree a b Q s t) (tail : ∀ x, Q x → Agree a b P (u x) (v x)) :
    Agree a b P (s.bind u) (t.bind v) := by
  intro tr
  obtain ⟨l, r, rfl⟩ : ∃ l r, Generic.Transcript.append p (fun _ => q) l r = tr :=
    ⟨_, _, Generic.Transcript.append_split _ _ tr⟩
  obtain ⟨checks, state, left, right, valid⟩ := first l
  rw [Choreo.eval_bind, Choreo.eval_bind]
  dsimp only
  rw [checks, ← state, left, right]
  obtain ⟨eq, rest⟩ := tail _ valid r
  exact ⟨by rw [eq], rest⟩

/-- A loop of matching steps preserves agreement of its tails. -/
private theorem agree_loop {A B : OracleBundle} {T : Type} {S : ℕ → Type}
    {p q : OracleProtocolSpec} {n : ℕ} {a : A.Data} {b : B.Data} {P : T → Prop}
    {s : (i : Fin n) → Choreo.OracleScript (S i) A (S (i + 1)) A p}
    {t : (i : Fin n) → Choreo.OracleScript (S i) B (S (i + 1)) B p}
    {u : Choreo.OracleScript (S n) A T A q} {v : Choreo.OracleScript (S n) B T B q}
    (step : ∀ i x, Agree a b (fun _ => True) (s i x) (t i x))
    (tail : ∀ x, Agree a b P (u x) (v x)) (x : S 0) :
    Agree a b P
      (Choreo.repeatUp (T := S) (B := fun _ => A) (W := fun _ => Unit) (p := fun _ => p) n s u x)
      (Choreo.repeatUp (T := S) (B := fun _ => B) (W := fun _ => Unit) (p := fun _ => p) n t v x) := by
  induction n generalizing q with
  | zero => exact tail x
  | succ n ih =>
    rw [Choreo.repeatUp_succ, Choreo.repeatUp_succ]
    exact ih (s := fun i => s i.castSucc) (t := fun i => t i.castSucc)
      (fun i => step i.castSucc) (fun y => agree_bind (step (Fin.last n) y) fun z _ => tail z)

section Moves

variable {A B : OracleBundle} {T X : Type} {p : OracleProtocolSpec}
    {a : A.Data} {b : B.Data} {P : T → Prop}

/-- The same message is read from both transcripts. -/
private theorem agree_send {u : Unit → A.Data → ProbComp ((_ : X) × Unit)}
    {v : Unit → B.Data → ProbComp ((_ : X) × Unit)}
    {s : Choreo.OracleScript X A T A p} {t : Choreo.OracleScript X B T B p}
    (next : ∀ x, Agree a b P (s x) (t x)) :
    Agree a b P (.send X u s) (.send X v t) := by
  rintro ⟨x, tr⟩
  exact next x tr

/-- Both verifiers prepend the same check. -/
private theorem agree_check {s : Choreo .oracle (.base A) A Unit Unit T p}
    {t : Choreo .oracle (.base B) B Unit Unit T p} {name : String} {ok : Bool}
    (next : Agree a b P s t) :
    Agree a b P (Choreo.check name ok s) (Choreo.check name ok t) := by
  intro tr
  obtain ⟨checks, rest⟩ := next tr
  exact ⟨by simp only [Choreo.eval_check, checks], rest⟩

/-- A challenge chooses the same branch in both scripts. -/
private theorem agree_challenge {s : Choreo.OracleScript X A T A p}
    {t : Choreo.OracleScript X B T B p}
    (next : ∀ x, Agree a b P (s x) (t x)) :
    Agree a b P (.challenge X s) (.challenge X t) := by
  rintro ⟨x, tr⟩
  exact next x tr

end Moves

variable (stage : IntegerStage) (data : stage.bundle.Data)

/-- Both Sum-checks retain the chosen modulus and ignore the bundle in verification. -/
private theorem modular_agree (prime : ℕ) :
    Agree data (stage.bits data) (fun q => q.prime = prime)
      (modularFrontOn stage.plan.system stage.bundle stage.bits prime)
      (modularFront stage.plan.system prime) := by
  have joint (n : ℕ) : Agree data (stage.bits data) (fun x => x.1 = prime)
      (drawJointOn stage.bundle n prime)
      (drawJointOn (integerBitsOracle stage.plan.system) n prime) := by
    cases n <;> intro tr <;> exact ⟨rfl, rfl, rfl, rfl, rfl⟩
  apply agree_bind (joint stage.plan.system.jointDrawCount)
  rintro ⟨q, draws⟩ (eq : q = prime)
  subst q
  apply agree_loop (S := RecordRoundState stage.plan.system prime) (p := outerRoundProtocolSpec)
  · intro i x tr
    exact ⟨rfl, rfl, rfl, rfl, trivial⟩
  intro recordState
  refine agree_send fun claims => ?_
  apply agree_check
  apply agree_check
  refine agree_challenge fun weights => ?_
  apply agree_loop (S := BitRoundState stage.plan.system prime) (p := innerRoundProtocolSpec)
  · intro i x tr
    exact ⟨rfl, rfl, rfl, rfl, trivial⟩
  intro x tr
  exact ⟨rfl, rfl, rfl, rfl, rfl⟩

/-- Successful sampler transcripts give a positive modulus in the source range. -/
private theorem choice_bounds (source : PrimeSource) (tr : OracleTranscript (primeProtocolSpec source))
    (passed : ∀ c ∈ ((choosePrimeOn stage.bundle source ()).eval data tr).1, c.holds = true) :
    let q := ((choosePrimeOn stage.bundle source ()).eval data tr).2.1
    0 < q ∧ (stage.levels.AdmitsSource source → stage.levels.AdmitsModulus q) := by
  cases source with
  | fixed q h _ _ => exact ⟨h.pos, id⟩
  | sampled i w =>
    obtain ⟨raw, _⟩ := tr
    have ok : (drawPrime i w raw).toOption.isSome = true := passed _ (List.mem_cons_self ..)
    change 0 < sampledPrime i w raw ∧
      (i.high ≤ _ → stage.levels.AdmitsModulus (sampledPrime i w raw))
    unfold sampledPrime
    cases h : drawPrime i w raw with
    | error => rw [h] at ok; cases ok
    | ok q =>
      obtain ⟨lo, hi, _⟩ := drawPrime_mem_interval i w raw q h
      exact ⟨lt_of_lt_of_le (Nat.two_pow_pos 64) (i.low_ge.trans lo), fun fit => hi.trans_le fit⟩

/-- A configured prefix reads exactly the bare checks and returns its query on the old bundle. -/
theorem prefix_eval (source : PrimeSource) (earlier : stage.Stage)
    (tr : OracleTranscript (bitzFrontProtocolSpec source stage.plan.system)) :
    let bare := (bitzFront stage.plan.system source ()).eval (stage.bits data) tr
    let actual := (stage.modularPrefix source earlier).eval data tr
    actual = (bare.1, (earlier, bare.2.1), data) ∧
      ((∀ c ∈ actual.1, c.holds = true) → 0 < actual.2.1.2.prime ∧
        (stage.levels.AdmitsSource source → stage.levels.AdmitsModulus actual.2.1.2.prime)) := by
  obtain ⟨l, r, rfl⟩ : ∃ l r, Generic.Transcript.append (primeProtocolSpec source)
      (fun _ => modularFrontProtocolSpec stage.plan.system) l r = tr :=
    ⟨_, _, Generic.Transcript.append_split _ _ tr⟩
  let chosen := (choosePrimeOn stage.bundle source ()).eval data l
  have routed : chosen.2.2 = data := by cases source <;> rfl
  have bare : (choosePrimeOn (integerBitsOracle stage.plan.system) source ()).eval
      (stage.bits data) l = (chosen.1, chosen.2.1, stage.bits data) := by cases source <;> rfl
  obtain ⟨checks, query, returned, _, prime⟩ := modular_agree stage data chosen.2.1 r
  dsimp only [IntegerStage.modularPrefix]
  erw [Choreo.eval_liftContext]
  dsimp only [IntegerStage.prefixLift,
    OracleMap.id, bitzFront, bitzFrontOn]
  erw [Choreo.eval_bind, Choreo.eval_bind, bare]
  dsimp only
  erw [routed]
  constructor
  · exact Prod.ext (congrArg (chosen.1 ++ ·) checks)
      (Prod.ext (congrArg (Prod.mk earlier) query) returned)
  · intro ok
    rw [prime]
    exact choice_bounds stage data source l fun c hc => ok c (List.mem_append_left _ hc)

/-- Every ideal choice is positive and below the interval ceiling. -/
private theorem ideal_bounds (interval : SamplingInterval) (earlier : stage.Stage)
    (tr : OracleTranscript (idealBitzFrontProtocolSpec interval stage.plan.system)) :
    let q := (((context stage).idealBitzFront interval earlier).eval data tr).2.1.2.prime
    0 < q ∧ q < interval.high := by
  obtain ⟨⟨q, t⟩, r, rfl⟩ : ∃ l r, Generic.Transcript.append (idealPrimeProtocolSpec interval)
      (fun _ => modularFrontProtocolSpec stage.plan.system) l r = tr :=
    ⟨_, _, Generic.Transcript.append_split _ _ tr⟩
  have eq := (modular_agree stage data q.val r).2.2.2.2
  dsimp only [FrontContext.idealBitzFront]
  erw [Choreo.eval_liftContext]
  dsimp only [FrontContext.lift,
    context, OracleMap.id, idealBitzFrontOn]
  erw [Choreo.eval_bind]
  change 0 < ((modularFrontOn _ _ stage.bits q.val).eval data r).2.1.prime ∧
    ((modularFrontOn _ _ stage.bits q.val).eval data r).2.1.prime < _
  rw [eq]
  exact ⟨q.property.1.pos, q.property.2.2⟩

/-- An accepting joint run passed every check in the transcript. -/
theorem accepted_checks {A B : OracleBundle} {T : Type} {p : OracleProtocolSpec}
    (s : Choreo .oracle (.base A) B Unit Unit T p) (a : A.Data)
    (o : Outcome oracleRoles p (fun _ => (T × B.Data) × Unit) (T × B.Data))
    (possible : o ∈ support (s.jointRunAux () a true)) (ok : o.2.2 = some o.2.1.1) :
    ∀ c ∈ (s.eval a o.1).1, c.holds = true := by
  rw [← Choreo.run_toProverStrategy_eq_jointRunAux] at possible
  simp only [mem_support_bind_iff, mem_support_pure_iff] at possible
  obtain ⟨⟨tr, out, _⟩, _, rfl⟩ := possible
  dsimp only at ok ⊢
  split at ok
  · rename_i h
    exact List.all_eq_true.mp (Bool.and_eq_true_iff.mp h).2
  · cases ok

/-- Strengthening the output language can only remove valid acceptances. -/
theorem restrict_output {A B : OracleBundle} {S T : Type} {p : OracleProtocolSpec}
    (s : Choreo.OracleScript S A T B p) {input : Set (S × A.Data)}
    {weak strong : Set (T × B.Data)} {draw : QueryImpl (challengeSpec oracleRoles p) ProbComp}
    {error : ChallengeNode oracleRoles p → ℝ≥0∞}
    (sound : (Choreo.oracleVerifier s).rbrSoundnessUsing input weak draw error)
    (sub : strong ⊆ weak) :
    (Choreo.oracleVerifier s).rbrSoundnessUsing input strong draw error := by
  rw [OracleVerifier.rbrSoundnessUsing_iff] at sound ⊢
  obtain ⟨state, bound⟩ := sound
  refine ⟨{state with fullTranscript := ?_}, bound⟩
  rintro path history ⟨x, d⟩ bad accepted
  apply state.fullTranscript path history (x, d) bad
  rw [Choreo.oracleVerifier_validAcceptance_iff] at accepted ⊢
  exact ⟨accepted.1, sub accepted.2⟩

/-- The projected language forgets precisely the modulus bounds. -/
theorem query_sub : stage.queryLanguage ⊆ (context stage).outputLanguage :=
  fun _ h => ⟨h.1, h.2.2.2⟩

/-- A transcript invariant on accepted runs strengthens completeness at no extra cost. -/
private theorem strengthen_complete {A B : OracleBundle} {S T : Type} {p : OracleProtocolSpec}
    (s : Choreo.OracleScript S A T B p) {input : Set (S × A.Data)}
    {weak strong : Set (T × B.Data)} {oracle : StatefulOracle unifSpec (challengeSpec oracleRoles p)}
    {err : ℝ≥0∞}
    (complete : (Choreo.oracleReduction s).completeness oracle
      {x | x.1 ∈ input} {x | x.1 ∈ weak} err)
    (post : ∀ x d tr, (∀ c ∈ ((s x).eval d tr).1, c.holds = true) →
      ((s x).eval d tr).2 ∈ weak → ((s x).eval d tr).2 ∈ strong) :
    (Choreo.oracleReduction s).completeness oracle
      {x | x.1 ∈ input} {x | x.1 ∈ strong} err := by
  rintro ⟨x, d⟩ ⟨⟩ valid
  let : MeasurableSpace (Outcome oracleRoles p (fun _ => (T × B.Data) × Unit) (T × B.Data)) := ⊤
  have success := complete (x, d) () valid
  dsimp only at success ⊢
  rw [Choreo.oracleReduction_runOutcome_eq_jointRun, ← prEvent_eq_evalDist_of_discrete] at success ⊢
  refine le_trans success (prEvent_mono_of_support _ _ _ fun o possible honest => ?_)
  obtain ⟨_, verdict, rfl, validOut⟩ := OutputJudgement.ofPair_honest_iff.mp honest
  have run := StatefulOracle.support_experiment_subset _ _ possible
  have checks := accepted_checks (s x) d o run verdict
  have claim := Choreo.jointRunAux_claim_eq_evalClaim (s x) () d true o run
  refine OutputJudgement.ofPair_honest_iff.mpr ⟨_, verdict, rfl, ?_⟩
  change o.2.1.1 ∈ weak at validOut
  change o.2.1.1 ∈ strong
  dsimp only [Choreo.evalClaim] at claim
  rw [claim] at validOut ⊢
  exact post x d o.1 checks validOut

/-- An output of the front is an admissible query once its prime is positive and
fits the exponent schedule. -/
private theorem query_of_bounds (result : (stage.Stage × BitQuery stage.plan.system) × stage.bundle.Data)
    (valid : result ∈ (context stage).outputLanguage)
    (positive : 0 < result.1.2.prime) (bound : stage.levels.AdmitsModulus result.1.2.prime) :
    result ∈ stage.queryLanguage :=
  ⟨valid.1, positive, bound, valid.2⟩

/-- A successful honest run in the context also has an admitted modulus. -/
theorem complete_prefix (source : PrimeSource) (fit : stage.levels.AdmitsSource source) :
    (Choreo.oracleReduction (stage.modularPrefix source)).completeness
      (.ofStateless ⟨Choreo.uniformDraw (bitzFrontProtocolSpec source stage.plan.system)⟩)
      {x | x.1 ∈ stage.inputLanguage} {x | x.1 ∈ stage.queryLanguage}
      (primeAbortProbability source) := by
  refine strengthen_complete (stage.modularPrefix source)
    (frontContext_bitzFront_complete _ (context stage) source) ?_
  intro earlier d tr passed valid
  obtain ⟨positive, bound⟩ := (prefix_eval stage d source earlier tr).2 passed
  exact query_of_bounds stage ((stage.modularPrefix source earlier).eval d tr).2
    valid positive (bound fit)

/-- The interval bounds give the required admission for every ideal run. -/
theorem ideal_complete (interval : SamplingInterval) (fit : stage.levels.AdmitsInterval interval) :
    Choreo.PerfectlyComplete ((context stage).idealBitzFront interval)
      {x | x.1 ∈ stage.inputLanguage} {x | x.1 ∈ stage.queryLanguage} := by
  rintro ⟨earlier, d⟩ ⟨⟩ valid o run
  obtain ⟨verdict, carried, query⟩ := frontContext_idealBitzFront_perfectly_complete _
    (context stage) interval (earlier, d) () valid o run
  obtain ⟨positive, high⟩ := ideal_bounds stage d interval earlier o.1
  have claim := Choreo.jointRunAux_claim_eq_evalClaim
    ((context stage).idealBitzFront interval earlier) () d true o run
  have prime := congrArg (fun result => result.1.2.prime) claim
  dsimp only [Choreo.evalClaim] at prime
  have bounds := And.intro positive (Nat.lt_of_lt_of_le high fit)
  rw [← prime] at bounds
  exact ⟨verdict, carried, bounds.1, bounds.2, query⟩

end BinaryJoltQed.Piop.Integer.StageProof
