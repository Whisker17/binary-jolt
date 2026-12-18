import BinaryJoltQed.Piop.Integer.Proofs.Front.Sound

/-!
# Proofs of the security statements of the integer front

This file proves completeness, round-by-round soundness and round-by-round knowledge soundness
for the modular, sampled, ideal and empty fronts stated in `Piop/Integer/Statements.lean`.

## Main statements

* `modularFront_perfectly_complete`: `ModularFrontPerfectlyComplete`.
* `bitzFront_complete`: `BitzFrontComplete`.
* `idealBitzFront_perfectly_complete`: `IdealBitzFrontPerfectlyComplete`.
* `modularFront_round_by_round_sound`: `ModularFrontRoundByRoundSound`.
* `bitzFront_round_by_round_sound`: `BitzFrontRoundByRoundSound`.
* `bitzFront_knowledge_sound`: `BitzFrontKnowledgeSound`.
* `idealBitzFront_round_by_round_sound`: `IdealBitzFrontRoundByRoundSound`.
* `idealBitzFront_knowledge_sound`: `IdealBitzFrontKnowledgeSound`.
* `emptyFront_perfectly_complete`: `EmptyFrontPerfectlyComplete`.
* `emptyFront_round_by_round_sound`: `EmptyFrontRoundByRoundSound`.
* `modularFront_knowledge_sound`: `ModularFrontKnowledgeSound`.
* `emptyFront_knowledge_sound`: `EmptyFrontKnowledgeSound`.
-/

namespace BinaryJoltQed.Piop.Integer

open Interactive Interaction OracleComp PFunctor FreeM
open scoped ENNReal

namespace Front

variable {s : IntegerSystem}

/-- Integer equality implies equality modulo every candidate, prime or composite. -/
private theorem reduce_equations {b : s.Bits} (valid : IntegerEquationsHold s b) (q : ℕ) :
    ModularEquationsHold s q b := by
  intro e a
  rw [valid e a, Int.cast_zero]

/-- The only bad event for an honest prover is the sampler failing to return a candidate. -/
private def abort : (src : PrimeSource) → BadEventTree oracleRoles (primeProtocolSpec src)
  | .fixed .. => .done
  | .sampled i w => .oracleChallenge (fun g => (drawPrime i w g).toOption.isNone) fun _ => .done

/-- Every non-aborting run produces a modulus in the canonical encoding range. -/
private theorem choose_complete (s : IntegerSystem) (src : PrimeSource) :
    Choreo.CompleteOutside (choosePrime s src) {x | x.1 ∈ integerLanguage s}
      (modularRelation s) (fun _ => abort src) := by
  cases src with
  | fixed q prime large fits =>
    simp only [choosePrime, choosePrimeOn, primeProtocolSpec]
    rintro ⟨_, b⟩ w valid obs ho _
    simp only [Choreo.jointRun, Choreo.jointRunAux, mem_support_pure_iff] at ho
    subst obs
    exact ⟨rfl, prime.pos, fits, reduce_equations valid q⟩
  | sampled i w =>
    simp only [choosePrime, choosePrimeOn, primeProtocolSpec]
    rintro ⟨_, b⟩ state valid obs ho
    simp only [Choreo.jointRun, Choreo.jointRunAux, mem_support_bind_iff,
      Choreo.support_simulateQ_liftChalChallenge, mem_support_pure_iff] at ho
    obtain ⟨g, -, _, rfl, rfl⟩ := ho
    intro clean
    have returned : (drawPrime i w g).toOption.isNone ≠ true := fun h => clean (.inl h)
    cases result : drawPrime i w g with
    | error => simp [result, Except.toOption] at returned
    | ok q =>
      obtain ⟨lo, hi, _⟩ := drawPrime_mem_interval i w g q result
      have pos := i.low_ge
      simp only [sampledPrime, result]
      exact ⟨rfl, show 0 < q by omega, hi.trans i.high_lt, reduce_equations valid q⟩

/-- The prime prefix has at most one challenge, with exactly the advertised abort mass. -/
private theorem abort_bound (src : PrimeSource) :
    (abort src).Bounded ⟨Choreo.uniformDraw (primeProtocolSpec src)⟩
      (fun _ => primeAbortProbability src) := by
  cases src with
  | fixed => exact trivial
  | sampled => exact ⟨le_rfl, fun _ _ => trivial⟩

/-- Appending a zero-error continuation charges at most one sampler abort along any path. -/
private theorem abort_sum (src : PrimeSource) (p : OracleProtocolSpec)
    (path : Path (FreeM.append (primeProtocolSpec src) fun _ => p)) :
    ∑ c ∈ challengeNodesOn oracleRoles _ path,
      combineDraw (m := fun _ => ℝ≥0∞) oracleRoles (primeProtocolSpec src) (fun _ => p)
        (fun _ => primeAbortProbability src) (fun _ => 0) c ≤ primeAbortProbability src := by
  rw [sum_challengeNodesOn_combineDraw]
  simp only [Pi.zero_apply, Finset.sum_const_zero, add_zero]
  cases src with
  | fixed => exact (Finset.sum_empty).trans_le zero_le
  | sampled i w =>
    have cost (t : Path (primeProtocolSpec (.sampled i w))) (a : ℝ≥0∞) :
        ∑ _ ∈ challengeNodesOn oracleRoles _ t, a = a := by
      obtain ⟨u, rest⟩ := t
      erw [sum_challengeNodesOn_receiver (roles := oracleRoles) (a := OraclePos.challenge RawDraws)
        (next := fun _ => OracleProtocolSpec.done) rfl, Finset.sum_empty, add_zero]
    exact (cost _ _).le

/-- The ideal sampler always returns a positive prime within the word range. -/
private theorem ideal_complete (s : IntegerSystem) (i : SamplingInterval) :
    Choreo.PerfectlyComplete (chooseIdealPrime s i)
      {x | x.1 ∈ integerLanguage s} (modularRelation s) := by
  rintro ⟨_, b⟩ state valid obs ho
  simp only [Choreo.jointRun, chooseIdealPrime, chooseIdealPrimeOn, Choreo.withInputOracles,
    Choreo.jointRunAux, mem_support_bind_iff, Choreo.support_simulateQ_liftChalChallenge,
    mem_support_pure_iff] at ho
  obtain ⟨p, -, _, rfl, rfl⟩ := ho
  exact ⟨rfl, p.property.1.pos, p.property.2.2.trans i.high_lt, reduce_equations valid _⟩

/-- A false system can hold modulo an ideal prime only if it divides a fixed nonzero residual. -/
private theorem ideal_loss (i : SamplingInterval) (b : s.Bits) (wrong : ¬ IntegerEquationsHold s b) :
    Pr{let p ← $ᵗ AllowedPrime i}[ModularEquationsHold s p.val b] ≤
      (primeFactorCap i.low s.logBound : ℝ≥0∞) / i.primeCountLower := by
  unfold IntegerEquationsHold at wrong
  push Not at wrong
  obtain ⟨e, a, ne⟩ := wrong
  exact (prEvent_mono _ _ _ fun p h =>
    (ZMod.intCast_zmod_eq_zero_iff_dvd _ _).mp (h e a)).trans
    (idealPrime_dvd_le i s.logBound (s.residual b e a) ne (s.residual_lt b e a))

/-- Successful draws that hide a false equation are either genuine hits or composites. -/
private theorem sampled_loss (i : SamplingInterval) (w : SamplerWork)
    (b : s.Bits) (wrong : ¬ IntegerEquationsHold s b) :
    Pr{let g ← $ᵗ RawDraws}[∃ p, drawPrime i w g = .ok p ∧ (p, b) ∈ soundModularLanguage s i.low] ≤
      (primeFactorCap i.low s.logBound : ℝ≥0∞) / i.primeCountLower + ((2 : ℝ≥0∞) ^ 128)⁻¹ := by
  have genuine := (sampledPrime_dominated_by_ideal i w {p | ModularEquationsHold s p b}).trans
    (ideal_loss i b wrong)
  refine (prEvent_mono _ _ _ ?_).trans ((prEvent_or_le _ _ _).trans
    (add_le_add genuine (drawPrime_composite_le i w)))
  rintro g ⟨p, returned, good⟩
  by_cases hp : p.Prime
  · have lo := (drawPrime_mem_interval i w g p returned).1
    exact .inl ⟨p, Or.resolve_left good (fun bad => bad ⟨hp, lo⟩), hp, returned⟩
  exact .inr ⟨p, hp, returned⟩

/-- The success flag witnesses a returned candidate carrying the output property. -/
private theorem returned_candidate (r : Except SamplerAbort ℕ) (P : ℕ → Prop)
    (success : r.toOption.isSome = true) (valid : P (r.toOption.getD 0)) :
    ∃ p, r = .ok p ∧ P p := by
  cases r with
  | error => contradiction
  | ok p => exact ⟨p, rfl, valid⟩

/-- The sampler records its success flag and passes the modulus and bits through. -/
private theorem sampled_eval (s : IntegerSystem) (i : SamplingInterval) (w : SamplerWork)
    (u : Unit) (b : s.Bits) (g : RawDraws) :
    (choosePrime s (.sampled i w) u).eval b ⟨g, ⟨⟩⟩ =
      ([⟨"prime sampled", (drawPrime i w g).toOption.isSome⟩], sampledPrime i w g, b) := rfl

/-- Valid acceptance of the sampled prefix implies that the sampler returned a candidate. -/
private theorem sampled_accept (s : IntegerSystem) (i : SamplingInterval) (w : SamplerWork)
    (u : Unit) (b : s.Bits) (g : RawDraws)
    (accepted : (Choreo.oracleVerifier (choosePrime s (.sampled i w))).validAcceptance
      (u, b) ⟨g, ⟨⟩⟩ (soundModularLanguage s i.low)) :
    ∃ p, drawPrime i w g = .ok p ∧ (p, b) ∈ soundModularLanguage s i.low := by
  erw [Choreo.oracleVerifier_validAcceptance_iff] at accepted
  erw [sampled_eval] at accepted
  simp only [sampledPrime, List.forall_mem_singleton] at accepted
  exact returned_candidate (drawPrime i w g) (fun p => (p, b) ∈ soundModularLanguage s i.low)
    accepted.1 accepted.2

/-- A one-challenge verifier is sound when valid acceptance requires a bounded event. -/
private theorem challenge_sound {C X Y : Type} [SampleableType C] {B D : OracleBundle}
    (V : OracleVerifier (OracleProtocolSpec.challenge C OracleProtocolSpec.done) X Y B D)
    (L : Set (X × B.Data)) (M : Set (Y × D.Data)) (ε : ℝ≥0∞)
    (event : X × B.Data → C → Prop)
    (loss : ∀ x ∉ L, Pr{let g ← $ᵗ C}[event x g] ≤ ε)
    (required : ∀ x g, V.validAcceptance x ⟨g, ⟨⟩⟩ M → event x g) :
    V.rbrSoundnessUsing L M ⟨Choreo.uniformDraw _⟩ (fun _ => ε) :=
  RBRSoundnessTree.oracleVerifier_rbrSoundnessUsing _ _ _ _ _ fun x wrong =>
    .oracleChallenge (event x) (fun _ => loss x wrong) fun g => .done fun clean accepted =>
      clean (required x g accepted)

/-- The sampled node is charged only for successful draws giving a true modular output. -/
private theorem sampled_sound (s : IntegerSystem) (i : SamplingInterval) (w : SamplerWork) :
    (Choreo.oracleVerifier (choosePrime s (.sampled i w))).rbrSoundnessUsing
      (integerLanguage s) (soundModularLanguage s i.low)
      ⟨Choreo.uniformDraw (OracleProtocolSpec.challenge RawDraws OracleProtocolSpec.done)⟩
      (fun _ => (primeFactorCap i.low s.logBound : ℝ≥0∞) / i.primeCountLower + ((2 : ℝ≥0∞) ^ 128)⁻¹) := by
  exact challenge_sound (C := RawDraws) _ _ _ _
    (fun x g => ∃ p, drawPrime i w g = .ok p ∧ (p, x.2) ∈ soundModularLanguage s i.low)
    (fun x => sampled_loss i w x.2) (fun x => sampled_accept s i w x.1 x.2)

/-- A fixed modulus lifts the equations. A sampled modulus charges genuine hits and composites. -/
private theorem choose_sound (s : IntegerSystem) (src : PrimeSource)
    (large : ∀ p hp hl hf, src = .fixed p hp hl hf → 2 ^ s.logBound ≤ p) :
    (Choreo.oracleVerifier (choosePrime s src)).rbrSoundnessUsing
      (integerLanguage s) (soundModularLanguage s src.primeLow)
      ⟨Choreo.uniformDraw (primeProtocolSpec src)⟩ (primeError src s.logBound) := by
  cases src with
  | fixed q prime hl hf =>
    refine RBRSoundnessTree.oracleVerifier_rbrSoundnessUsing _ _ _ _ _ fun ⟨u, b⟩ wrong =>
      .done fun _ accepted => wrong ?_
    erw [Choreo.oracleVerifier_validAcceptance_iff] at accepted
    have h : (q, b) ∈ soundModularLanguage s q := accepted.2
    exact modularEquations_lift_of_large s q b (large q prime hl hf rfl)
      (Or.resolve_left h (fun bad => bad ⟨prime, le_rfl⟩))
  | sampled i w => exact sampled_sound s i w

/-- A uniform prime has no composite error. -/
private theorem ideal_sound (s : IntegerSystem) (i : SamplingInterval) :
    (Choreo.oracleVerifier (chooseIdealPrime s i)).rbrSoundnessUsing (integerLanguage s)
      (soundModularLanguage s i.low) ⟨Choreo.uniformDraw (idealPrimeProtocolSpec i)⟩
      (fun _ => (primeFactorCap i.low s.logBound : ℝ≥0∞) / i.primeCountLower) := by
  refine RBRSoundnessTree.oracleVerifier_rbrSoundnessUsing _ _ _ _ _ fun ⟨u, b⟩ wrong =>
    .oracleChallenge (fun p => ModularEquationsHold s p.val b) (fun _ => ideal_loss i b wrong)
      fun p => .done fun clean accepted => clean ?_
  rw [Choreo.oracleVerifier_validAcceptance_iff] at accepted
  exact Or.resolve_left accepted.2 (fun bad => bad ⟨p.property.1, p.property.2.1⟩)

end Front

open Front

/-- The front modulo $q$ is perfectly complete. -/
theorem modularFront_perfectly_complete : ModularFrontPerfectlyComplete := by
  exact modular_complete

/-- The front with Rust's prime source is complete with the sampler's abort probability as error. -/
theorem bitzFront_complete : BitzFrontComplete := by
  intro s src
  have complete := (choose_complete s src).bind (modularFront_perfectly_complete s).completeOutside
  unfold bitzFrontProtocolSpec
  rw [Choreo.uniformDraw_append]
  refine OracleReduction.completeness_mono (complete.completeness
    (ε := combineDraw (m := fun _ => ℝ≥0∞) oracleRoles (primeProtocolSpec src)
      (fun _ => modularFrontProtocolSpec s) (fun _ => primeAbortProbability src) (fun _ => 0)) ?_)
    (iSup_le (abort_sum src _))
  intro stmt w _
  exact BadEventTree.bounded_append (p₂ := fun _ => modularFrontProtocolSpec s)
    (abort src) (fun _ => .none _) ⟨Choreo.uniformDraw _⟩ (fun _ => ⟨Choreo.uniformDraw _⟩)
    _ (fun _ => 0) (abort_bound src) (fun _ _ => BadEventTree.bounded_none _)

/-- The front with the ideal sampler is perfectly complete. -/
theorem idealBitzFront_perfectly_complete : IdealBitzFrontPerfectlyComplete := by
  intro s i
  exact (ideal_complete s i).bind (modularFront_perfectly_complete s)

/-- The front modulo $q$ is round-by-round sound. -/
theorem modularFront_round_by_round_sound : ModularFrontRoundByRoundSound := by
  exact modular_sound

/-- The front with Rust's prime source is round-by-round sound. -/
theorem bitzFront_round_by_round_sound : BitzFrontRoundByRoundSound := by
  intro s src large
  rw [Choreo.rbrSoundness_iff_uniformDraw]
  unfold bitzFrontProtocolSpec
  rw [Choreo.uniformDraw_append]
  exact Choreo.rbrSoundnessUsing_bind _ _ (choose_sound s src large)
    (modularFront_round_by_round_sound s src.primeLow)

/-- The front with Rust's prime source is round-by-round knowledge sound. -/
theorem bitzFront_knowledge_sound : BitzFrontKnowledgeSound := by
  intro s src large
  exact Choreo.rbrKnowledgeSoundnessUsing_of_rbrSoundnessUsing (bitzFront_round_by_round_sound s src large)

/-- The front with the ideal sampler is round-by-round sound. -/
theorem idealBitzFront_round_by_round_sound : IdealBitzFrontRoundByRoundSound := by
  intro s i
  rw [Choreo.rbrSoundness_iff_uniformDraw]
  unfold idealBitzFrontProtocolSpec
  rw [Choreo.uniformDraw_append]
  exact Choreo.rbrSoundnessUsing_bind _ _ (ideal_sound s i) (modularFront_round_by_round_sound s i.low)

/-- The front with the ideal sampler is round-by-round knowledge sound. -/
theorem idealBitzFront_knowledge_sound : IdealBitzFrontKnowledgeSound := by
  intro s i
  exact Choreo.rbrKnowledgeSoundnessUsing_of_rbrSoundnessUsing (idealBitzFront_round_by_round_sound s i)

/-- The empty front is perfectly complete. -/
theorem emptyFront_perfectly_complete : EmptyFrontPerfectlyComplete := by
  rintro Stmt bundle relation ⟨x, b⟩ w valid obs ho
  simp only [Choreo.jointRun, emptyFront, Choreo.withInputOracles, Choreo.jointRunAux,
    mem_support_pure_iff] at ho
  subst obs
  exact ⟨rfl, valid⟩

/-- The empty front is round-by-round sound with error zero. -/
theorem emptyFront_round_by_round_sound : EmptyFrontRoundByRoundSound := by
  intro Stmt bundle language
  refine RBRSoundnessTree.oracleVerifier_rbrSoundnessUsing _ _ _ _ _ fun ⟨x, b⟩ wrong =>
    .done fun _ accepted => wrong ?_
  rw [Choreo.oracleVerifier_validAcceptance_iff] at accepted
  exact accepted.2

/-- The front modulo $q$ is round-by-round knowledge sound. -/
theorem modularFront_knowledge_sound : ModularFrontKnowledgeSound := by
  intro s low
  exact Choreo.rbrKnowledgeSoundnessUsing_of_rbrSoundnessUsing (modularFront_round_by_round_sound s low)

/-- The front of a proof with no M records is round-by-round knowledge sound with error zero. -/
theorem emptyFront_knowledge_sound : EmptyFrontKnowledgeSound := by
  intro Stmt bundle language
  exact Choreo.rbrKnowledgeSoundnessUsing_of_rbrSoundnessUsing
    (emptyFront_round_by_round_sound Stmt bundle language)

end BinaryJoltQed.Piop.Integer
