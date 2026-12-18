import BinaryJoltQed.Piop.Integer.Proofs.Stage
import BinaryJoltQed.Piop.Integer.Statements

/-!
# Security of the scheduled integer front

The modular prefix is the only stage with a completeness error. The auxiliary send
and exponent checks preserve its success probability. For soundness the intermediate
language allows arbitrary auxiliary data.
-/

namespace BinaryJoltQed.Piop.Integer

open Interactive Interaction OracleComp
open scoped ENNReal

section Composition

open Choreo PFunctor FreeM

/-- Private coins do not use the challenge handler. -/
private theorem simulate_coins {p : OracleProtocolSpec} (draw : Draw p) {α : Type}
    (coins : ProbComp α) :
    simulateQ (QueryImpl.id' unifSpec + (⟨draw⟩ : QueryImpl (challengeSpec oracleRoles p) ProbComp))
      (liftUnif (m := .oracle) (p := p) coins) = coins := by
  unfold liftUnif
  rw [QueryImpl.simulateQ_simulateQ_eq_of_apply (impl := QueryImpl.id' _), simulateQ_id']
  intro q
  simp only [liftUnifImpl, simulateQ_spec_query]
  rfl

/-- Simulating the lifted child run restricts the challenge handler to that child. -/
private theorem simulate_child {a : OraclePoly.A} {next : OraclePoly.B a → OracleProtocolSpec}
    (draw : Draw (.liftBind a next)) (b : OraclePoly.B a) {α : Type}
    (run : OracleComp (unifSpec + challengeSpec oracleRoles (next b)) α) :
    simulateQ (QueryImpl.id' unifSpec + (⟨draw⟩ :
      QueryImpl (challengeSpec oracleRoles (.liftBind a next)) ProbComp))
        (simulateQ (liftChalChild oracleRoles b) run) =
      simulateQ (QueryImpl.id' unifSpec + (⟨childDraw oracleRoles a next draw b⟩ :
        QueryImpl (challengeSpec oracleRoles (next b)) ProbComp)) run := by
  apply QueryImpl.simulateQ_simulateQ_eq_of_apply
  let impl := QueryImpl.id' unifSpec + (⟨draw⟩ :
    QueryImpl (challengeSpec oracleRoles (.liftBind a next)) ProbComp)
  rintro (q | q)
  · exact simulateQ_spec_query impl (.inl q)
  · exact simulateQ_spec_query impl (.inr (ChallengeNode.child b q))

variable {Mid Out : OracleBundle} {Q R B C : Type} {t : OracleProtocolSpec}

/-- The probability that the verdict agrees with the prover and the output relation holds. -/
private noncomputable def success {c : OracleScope} {P : Type} {p : OracleProtocolSpec}
    (s : Choreo .oracle c Mid P Q B p) (draw : Draw p)
    (w : P) (d : c.bundle.Data) (ok : Bool) (rel : Set ((B × Mid.Data) × Q)) : ℝ≥0∞ :=
  Pr{let o ← simulateQ (QueryImpl.id' unifSpec + (⟨draw⟩ :
    QueryImpl (challengeSpec oracleRoles p) ProbComp)) (s.jointRunAux w d ok)}[
      o.2.2 = some o.2.1.1 ∧ o.2.1 ∈ rel]

/-- The induction statement for the oracle-mode constructors of a script. -/
private def PreservesSuccess :
    {mode : Mode} → {c : OracleScope} → {Mid : OracleBundle} → {P Q B : Type} →
    {p : mode.Tree} → Choreo mode c Mid P Q B p → Prop
  | .plain, _, _, _, _, _, _, _ => True
  | .oracle, c, Mid, P, Q, B, p, s =>
    ∀ {mid : Set ((B × Mid.Data) × Q)} {out : Set ((C × Out.Data) × R)}
      {tail : B → Choreo .oracle (.base Mid) Out Q R C t},
      PerfectlyComplete tail mid out → ∀ (suffix : Draw t) (draw : Draw p)
        (w : P) (d : c.bundle.Data) (ok : Bool),
      success s draw w d ok mid ≤ success (s.bind tail)
        (combineDraw oracleRoles p (fun _ => t) draw fun _ => suffix) w d ok out

/-- A perfectly complete continuation preserves success after every prefix step. -/
private theorem success_le_bind :
    {mode : Mode} → {c : OracleScope} → {Mid : OracleBundle} → {P Q B : Type} →
    {p : mode.Tree} → (s : Choreo mode c Mid P Q B p) →
      PreservesSuccess (Out := Out) (C := C) (R := R) (t := t) s
  | .plain, _, _, _, _, _, _, _ => trivial
  | .oracle, _, _, _, _, _, _, .finish f decision => by
    intro perfect suffix draw w d ok
    classical
    simp only [success, Choreo.bind, Choreo.bindPath, jointRunAux_finish, jointRunAux_verifierRun,
      jointRunAux_mapBundle, simulateQ_pure, prEvent_pure]
    cases (ok && (decision.eval d).1.all VerifierCheck.holds)
    · simp
    simp only [↓reduceIte, eq_self, true_and]
    split_ifs with honest
    · refine le_of_eq (prEvent_eq_one_of_forall_mem_support _ _ ?_).symm
      intro result possible
      exact perfect ((decision.eval d).2, f.f d) w honest result
        (support_simulateQ_subset _ _ possible)
    · exact bot_le
  | .oracle, _, _, _, _, _, _, .send X msg k => by
    intro perfect suffix draw w d ok
    simp only [success, Choreo.bind, Choreo.bindPath, jointRunAux_send, simulateQ_bind,
      simulate_coins, simulateQ_pure]
    refine prEvent_bind_mono_of_forall_le _ _ _ _ _ fun ⟨x, w'⟩ => ?_
    simp only [LawfulMonad.bind_pure_comp, prEvent_map, liftChalMessage, simulate_child]
    erw [simulate_child]
    exact success_le_bind (k x) perfect suffix (childDraw oracleRoles (.message X) _ draw x)
      w' d ok
  | .oracle, c, _, _, _, _, _, .sendOracle X I msg k => by
    intro perfect suffix draw w d ok
    simp only [success, Choreo.bind, Choreo.bindPath, jointRunAux_sendOracle, simulateQ_bind,
      simulate_coins, simulateQ_pure]
    refine prEvent_bind_mono_of_forall_le _ _ _ _ _ fun ⟨x, w'⟩ => ?_
    simp only [LawfulMonad.bind_pure_comp, prEvent_map, liftChalOracle, simulate_child]
    erw [simulate_child]
    exact success_le_bind (k (OracleMap.snd c.bundle (OracleBundle.of X I))) perfect suffix
      (childDraw oracleRoles (.oracle X I) _ draw ()) w' (d, x) ok
  | .oracle, _, _, _, _, _, _, .challenge X k => by
    intro perfect suffix draw w d ok
    simp only [success, Choreo.bind, Choreo.bindPath, jointRunAux_challenge]
    erw [simulateQ_bind, simulateQ_bind]
    simp only [drawRootChal, rootDraw, simulateQ_pure, simulateQ_bind]
    erw [simulateQ_spec_query]
    refine prEvent_bind_mono_of_forall_le _ _ _ _ _ fun x => ?_
    simp only [LawfulMonad.bind_pure_comp, prEvent_map, liftChalChallenge, simulate_child]
    erw [simulate_child]
    exact success_le_bind (k x) perfect suffix (childDraw oracleRoles (.challenge X) _ draw ())
      w d ok
  | .oracle, _, _, _, _, _, _, .proverUpdate step k => by
    intro perfect suffix draw w d ok
    simp only [success, Choreo.bind, Choreo.bindPath, jointRunAux_proverUpdate,
      simulateQ_bind, simulate_coins]
    exact prEvent_bind_mono_of_forall_le _ _ _ _ _ fun w' =>
      success_le_bind k perfect suffix draw w' d ok
  | .oracle, _, _, _, _, _, _, .verifierRun prog k => by
    intro perfect suffix draw w d ok
    simp only [success, Choreo.bind, Choreo.bindPath, jointRunAux_verifierRun]
    exact success_le_bind (k (prog.eval d).2) perfect suffix draw w d _

/-- Projected completeness is the bound on the honest joint run with the same draws. -/
private theorem complete_iff_success {In : OracleBundle} {A P : Type}
    {p : OracleProtocolSpec} (s : A → Choreo .oracle (.base In) Mid P Q B p)
    (draw : Draw p) (input : Set ((A × In.Data) × P)) (mid : Set ((B × Mid.Data) × Q))
    (err : ℝ≥0∞) :
    (oracleReduction s).completeness (.ofStateless ⟨draw⟩) input mid err ↔
      ∀ stmt w, (stmt, w) ∈ input → 1 - err ≤ success (s stmt.1) draw w stmt.2 true mid := by
  let : MeasurableSpace (Outcome oracleRoles p
    (fun _ => (B × Mid.Data) × Q) (B × Mid.Data)) := ⊤
  unfold OracleReduction.completeness Interactive.completeness
  refine forall_congr' fun stmt => forall_congr' fun w => forall_congr' fun _ => ?_
  dsimp only
  rw [oracleReduction_runOutcome_eq_jointRun, ← prEvent_eq_evalDist_of_discrete,
    experiment_ofStateless]
  unfold success
  apply iff_of_eq
  apply congrArg (fun x : ℝ≥0∞ => 1 - err ≤ x)
  refine prEvent_congr _ _ _ fun obs => ?_
  exact OutputJudgement.ofPair_honest_iff.trans <| by simp

/-- Binding a perfectly complete script leaves the prefix's completeness error unchanged. -/
private theorem complete_bind_perfect {In : OracleBundle} {A P : Type}
    {p : OracleProtocolSpec} [HasUniformChallenges p] [HasUniformChallenges t]
    {s : A → Choreo .oracle (.base In) Mid P Q B p}
    {tail : B → Choreo .oracle (.base Mid) Out Q R C t}
    {input : Set ((A × In.Data) × P)} {mid : Set ((B × Mid.Data) × Q)}
    {out : Set ((C × Out.Data) × R)} {err : ℝ≥0∞}
    (first : (oracleReduction s).completeness (.ofStateless ⟨uniformDraw p⟩) input mid err)
    (last : PerfectlyComplete tail mid out) :
    (oracleReduction fun a => (s a).bind tail).completeness
      (.ofStateless ⟨uniformDraw (p.append fun _ => t)⟩) input out err := by
  rw [complete_iff_success, uniformDraw_append]
  intro stmt w valid
  exact ((complete_iff_success ..).mp first stmt w valid).trans
    (success_le_bind (s stmt.1) last (uniformDraw t) (uniformDraw p) w stmt.2 true)

/-- The uniform sampler of a composition uses the two component samplers in sequence. -/
private theorem sound_bind_uniform {In : OracleBundle} {A P : Type}
    {p : OracleProtocolSpec} [HasUniformChallenges p] [HasUniformChallenges t]
    (s : A → Choreo .oracle (.base In) Mid P Q B p)
    (tail : B → Choreo .oracle (.base Mid) Out Q R C t)
    {input : Set (A × In.Data)} {mid : Set (B × Mid.Data)} {out : Set (C × Out.Data)}
    {firstError : ChallengeNode oracleRoles p → ℝ≥0∞}
    {lastError : ChallengeNode oracleRoles t → ℝ≥0∞}
    (first : (oracleVerifier s).rbrSoundnessUsing input mid ⟨uniformDraw p⟩ firstError)
    (last : (oracleVerifier tail).rbrSoundnessUsing mid out ⟨uniformDraw t⟩ lastError) :
    (oracleVerifier fun a => (s a).bind tail).rbrSoundnessUsing input out
      ⟨uniformDraw (p.append fun _ => t)⟩
      (combineDraw (m := fun _ => ℝ≥0∞) oracleRoles p (fun _ => t)
        firstError fun _ => lastError) := by
  rw [uniformDraw_append]
  exact rbrSoundnessUsing_bind s tail first last

end Composition

/-- The planner's rank gives the exact modulus threshold of the scheduled exponent levels. -/
private theorem planned_admits_source (hFits : PrimeScheduleModulusFits)
    {stage : IntegerStage} {schedule : PrimeSchedule}
    (rank : stage.levels.maxRowLog = schedule.rowExponent) (hProth : ProthPrimesPrime)
    (hCount : PublishedPrimeCountBound) :
    stage.levels.AdmitsSource (schedule.source hProth hCount) := by
  cases source : schedule.source hProth hCount with
  | fixed q hPrime hLarge hBound =>
    have output : q ∈ (schedule.source hProth hCount).Outputs := by
      rw [source]
      exact Set.mem_singleton q
    have bound := (hFits schedule hProth hCount q output).2.2
    rw [← rank] at bound
    exact bound
  | sampled interval work =>
    have high : interval.high = modulusHighAt schedule.rank := by
      unfold PrimeSchedule.source at source
      split at source <;> cases source
      rfl
    change interval.high ≤ 2 ^ (128 - stage.levels.maxRowLog)
    rw [high, rank]
    exact le_rfl

/-- The suffix preserves the scheduled modular prefix's completeness bound. -/
theorem plannedFront_complete (hFits : PrimeScheduleModulusFits) : PrimeScheduleFrontComplete := by
  intro stage schedule hProth hCount rank
  have prefixSuccess := prefix_complete stage (schedule.source hProth hCount)
    (planned_admits_source hFits (stage := stage) (schedule := schedule) rank hProth hCount)
  have suffixSuccess := (partials_complete stage).bind (exponentChecks_complete stage)
  exact complete_bind_perfect prefixSuccess suffixSuccess

private theorem front_sound_of_large (stage : IntegerStage) (source : PrimeSource)
    (large : ∀ prime hPrime hLarge hFits, source = .fixed prime hPrime hLarge hFits →
      2 ^ stage.plan.system.logBound ≤ prime) :
    (Choreo.oracleVerifier (stage.bitzFront source)).rbrSoundness
      stage.inputLanguage stage.outputLanguage
      (configuredError stage.levels stage.sources (bitzFrontProtocolSpec source stage.plan.system)
        (bitzFrontRoundError source stage.plan.system)) := by
  refine (Choreo.rbrSoundness_iff_uniformDraw _ _ _ _).2 ?_
  have suffixSound := sound_bind_uniform stage.sendPartials stage.openPartials
    (partials_round_by_round_sound stage) (exponentChecks_round_by_round_sound stage)
  exact sound_bind_uniform (stage.modularPrefix source) stage.finishFront
    (prefix_round_by_round_sound stage source large) suffixSound

/-- The fixed-prime bound lets the three soundness proofs compose at the two claim languages. -/
theorem plannedFront_round_by_round_sound (hLift : PrimeScheduleFixedLifts) :
    PrimeScheduleFrontRoundByRoundSound := by
  intro stage schedule hProth hCount sameSystem
  let source := schedule.source hProth hCount
  have large : ∀ prime hPrime hLarge hFits, source = .fixed prime hPrime hLarge hFits →
      2 ^ stage.plan.system.logBound ≤ prime := by
    intro prime hPrime hLarge hFits fixed
    rw [← sameSystem]
    exact (hLift schedule hProth hCount prime hPrime hLarge hFits fixed).le
  exact front_sound_of_large stage source large

/-- The oracles already contain the witness, leaving a unit auxiliary witness. -/
theorem plannedFront_knowledge_sound (hLift : PrimeScheduleFixedLifts) :
    PrimeScheduleFrontKnowledgeSound := by
  intro stage schedule hProth hCount sameSystem
  exact Choreo.rbrKnowledgeSoundnessUsing_of_rbrSoundnessUsing
    (plannedFront_round_by_round_sound hLift stage schedule hProth hCount sameSystem)

end BinaryJoltQed.Piop.Integer
