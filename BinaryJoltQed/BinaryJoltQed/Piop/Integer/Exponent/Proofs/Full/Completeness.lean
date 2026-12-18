import BinaryJoltQed.Piop.Integer.Exponent.Proofs.Full.Projection
import BinaryJoltQed.Piop.Integer.Proofs.Sampler

/-!
# Completeness of the integer front

All three prime choices lead to the same two reductions. On success the modulus is
positive and admitted, even if a sampled composite passes the primality tests. Only the
first challenge can contribute a completeness error.
-/

namespace BinaryJoltQed.Piop.Integer.FullFront

open Interactive Interaction Choreo OracleComp PFunctor FreeM
open scoped ENNReal

/-- Charge a possible failure at the root challenge only. -/
noncomputable def rootCost {C : Type} {rest : OracleProtocolSpec} (e : ℝ≥0∞) :
    ChallengeNode oracleRoles (OracleProtocolSpec.challenge C rest) → ℝ≥0∞
  | ⟨.inl _, _⟩ => e
  | ⟨.inr _, _⟩ => 0

/-- A script that succeeds outside a predicate on its first draw loses at most that probability. -/
theorem complete_of_first_draw {C : Type} [SampleableType C] {rest : OracleProtocolSpec}
    [HasUniformChallenges rest] {B D : OracleBundle} {X Y : Type}
    (s : OracleScript X B Y D (OracleProtocolSpec.challenge C rest))
    (bad : C → Prop)
    {L : Set ((X × B.Data) × Unit)} {M : Set ((Y × D.Data) × Unit)}
    (h : ∀ x w, (x, w) ∈ L → ∀ o ∈ support (jointRun s x.1 x.2 w),
      ¬ bad o.1.1 → o.2.2 = some o.2.1.1 ∧ o.2.1 ∈ M) :
    (oracleReduction s).completeness
      (.ofStateless ⟨uniformDraw (OracleProtocolSpec.challenge C rest)⟩) L M
      Pr{let c ← $ᵗ C}[bad c] := by
  let e := Pr{let c ← $ᵗ C}[bad c]
  have hc : CompleteOutside s L M
      (fun _ => BadEventTree.oracleChallenge bad (fun _ => .none rest)) := by
    intro x w hx o ho hclean
    exact h x w hx o ho (fun hb => hclean (.inl hb))
  refine OracleReduction.completeness_mono
    (hc.completeness (ε := rootCost e) (fun x w hx => ?_)) ?_
  · exact ⟨le_rfl, fun _ _ => BadEventTree.bounded_none _⟩
  · apply iSup_le
    rintro ⟨b, path⟩
    erw [sum_challengeNodesOn_receiver (a := OraclePos.challenge C) (next := fun _ => rest)
      (roles := oracleRoles) rfl]
    simp only [rootCost, Finset.sum_const_zero, add_zero, e, le_refl]

variable (s : LeafSources) (a : ExponentSchedule s.system.logBits) (ctx : FullFrontContext s)

/-- The exponent suffix preserves the carried obligations and establishes all pending claims. -/
theorem attach_complete (h : ExponentFrontPerfectlyComplete) (stage : ctx.Stage)
    (d : s.bundle.Data) (hcarry : (stage, d) ∈ ctx.carried)
    (points : FrontPoints s.system) (hpoints : ((points.query, d), ()) ∈ exponentRelation s a)
    (o) (ho : o ∈ support ((attach s a ctx stage points).jointRunAux () d true)) :
    o.2.2 = some o.2.1.1 ∧ o.2.1.1 ∈ FullFrontContext.outputLanguage s a ctx := by
  unfold attach at ho
  rw [jointRunAux_mapStmt, _root_.support_map] at ho
  obtain ⟨u, hu, rfl⟩ := ho
  obtain ⟨hv, hout⟩ := h s a (points.query, d) () hpoints u hu
  have hdata : configuredData s a a.hasAuxiliary u.2.1.1.2 = d := by
    rw [jointRunAux_claim_eq_evalClaim _ _ _ _ _ hu]
    exact exponent_keeps s a points.query d u.1
  refine ⟨?_, ?_, hout⟩
  · simp only [hv, Option.map_some]
  · exact hdata.symm ▸ hcarry

/-- Any successful prime source producing a positive admitted modulus suffices. -/
theorem accumulate_complete (h : ExponentFrontPerfectlyComplete)
    (p : OracleProtocolSpec) (choose : OracleScript Unit s.bundle ℕ s.bundle p)
    (good : OracleTranscript p → Prop)
    (hchoose : ∀ d o, o ∈ support ((choose ()).jointRunAux () d true) → good o.1 →
      o.2.2.isSome ∧ o.2.1.1.2 = d ∧ 0 < o.2.1.1.1 ∧ o.2.1.1.1 < 2 ^ 128 ∧
      a.AdmitsModulus o.2.1.1.1)
    (input : ctx.Stage × s.bundle.Data) (w : Unit)
    (hin : input ∈ FullFrontContext.inputLanguage s ctx)
    (o) (ho : o ∈ support (jointRun (accumulateFront s a ctx p
      (fun _ => (choose ()).bind (modularFrontOn s.system s.bundle s.bitsOf))) input.1 input.2 w))
    (hgood : good (Generic.Transcript.split p (fun _ => modularFrontProtocolSpec s.system)
      (Generic.Transcript.split (FreeM.append p fun _ => modularFrontProtocolSpec s.system)
        (fun _ => exponentFrontProtocolSpec a s) o.1).1).1) :
    o.2.2 = some o.2.1.1 ∧ o.2.1.1 ∈ FullFrontContext.outputLanguage s a ctx := by
  let modRun := modularFrontOn s.system s.bundle s.bitsOf
  let front := fun _ : Unit => (choose ()).bind modRun
  obtain ⟨first, hfirst, last, hlast, htr, hout⟩ :=
    support_jointRunAux_bindPath_append (p₂ := fun _ => exponentFrontProtocolSpec a s)
      (recordView s p front ()) (fun _ => attach s a ctx input.1) w input.2 true o ho
  unfold recordView at hfirst
  rw [run_view, _root_.support_map] at hfirst
  obtain ⟨u, hu, rfl⟩ := hfirst
  obtain ⟨prime, hprime, modular, hmod, hmt, hmo⟩ :=
    support_jointRunAux_bindPath_append (p₂ := fun _ => modularFrontProtocolSpec s.system)
      (choose ()) (fun _ => modRun) w input.2 true u hu
  rw [htr, Generic.Transcript.split_append] at hgood
  dsimp only at hgood
  rw [hmt, Generic.Transcript.split_append] at hgood
  obtain ⟨hv, hd, hpos, hsmall, hadm⟩ := hchoose _ _ hprime hgood
  rw [hv, hd] at hmod
  obtain ⟨hmv, hmd, hmp, hmq⟩ :=
    modular_complete s.system s.bitsOf _ input.2 hsmall hpos hin.2 modular hmod
  dsimp only at hlast
  rw [hmo, Option.isSome_map, hmv, hmd] at hlast
  rw [hout]
  apply attach_complete s a ctx h input.1 input.2 hin.1 _ _ _ hlast
  exact ⟨hmp.symm ▸ hpos, hmp.symm ▸ hadm, hmq⟩

/-- The ideal sampler always returns an admitted prime. -/
theorem ideal_complete (h : ExponentFrontPerfectlyComplete) :
    IdealFullBitzFrontPerfectlyComplete := by
  intro s a ctx interval hadm x w hx o ho
  refine accumulate_complete s a ctx h (idealPrimeProtocolSpec interval)
    (chooseIdealPrimeOn s.bundle interval) (fun _ => True) ?_ x w hx o ho trivial
  intro d u hu _
  simp only [chooseIdealPrimeOn, withInputOracles, jointRunAux, mem_support_bind_iff,
    support_simulateQ_liftChalChallenge, mem_support_pure_iff] at hu
  obtain ⟨prime, _, _, rfl, rfl⟩ := hu
  exact ⟨rfl, rfl, prime.property.1.pos, prime.property.2.2.trans interval.high_lt,
    prime.property.2.2.trans_le hadm⟩

/-- A fixed prime needs no draw or work budget. -/
theorem fixed_complete (h : ExponentFrontPerfectlyComplete)
    (q : ℕ) (hq : q.Prime) (hlarge : 2 ^ 64 < q) (hfits : q < 2 ^ 128)
    (hadm : a.AdmitsModulus q) :
    PerfectlyComplete (fullBitzFront s a ctx (.fixed q hq hlarge hfits))
      {x | x.1 ∈ FullFrontContext.inputLanguage s ctx}
      {y | y.1 ∈ FullFrontContext.outputLanguage s a ctx} := by
  intro x w hx o ho
  refine accumulate_complete s a ctx h (primeProtocolSpec (.fixed q hq hlarge hfits))
    (choosePrimeOn s.bundle (.fixed q hq hlarge hfits)) (fun _ => True) ?_ x w hx o ho trivial
  intro d u hu _
  change Outcome Mode.oracle.roles OracleProtocolSpec.done
    (fun _ => (ℕ × s.bundle.Data) × Unit) (ℕ × s.bundle.Data) at u
  change u ∈ support ((Choreo.finish (m := .oracle) (c := .base s.bundle)
    (OracleMap.id s.bundle) (pure q)).jointRunAux () d true) at hu
  simp only [jointRunAux, mem_support_pure_iff] at hu
  subst u
  exact ⟨rfl, rfl, hq.pos, hfits, hadm⟩

/-- A successful Rust draw returns a positive modulus below the interval's high endpoint. -/
theorem sampled_success (interval : SamplingInterval) (work : SamplerWork)
    (hadm : a.AdmitsInterval interval) (d : s.bundle.Data)
    (u) (hu : u ∈ support ((choosePrimeOn s.bundle (.sampled interval work) ()).jointRunAux
      () d true)) (hclean : ¬ (drawPrime interval work u.1.1).toOption.isNone) :
    u.2.2.isSome ∧ u.2.1.1.2 = d ∧ 0 < u.2.1.1.1 ∧ u.2.1.1.1 < 2 ^ 128 ∧
      a.AdmitsModulus u.2.1.1.1 := by
  change Outcome Mode.oracle.roles (OracleProtocolSpec.challenge RawDraws OracleProtocolSpec.done)
    (fun _ => (ℕ × s.bundle.Data) × Unit) (ℕ × s.bundle.Data) at u
  change u ∈ support ((Choreo.challenge (m := .oracle) (c := .base s.bundle)
    RawDraws (fun draws => .finish (OracleMap.id s.bundle) (do
      VerifierComp.check "prime sampled"
        (decide ((drawPrime interval work draws).toOption.isSome = true))
      pure (sampledPrime interval work draws)))).jointRunAux () d true) at hu
  simp only [jointRunAux, mem_support_bind_iff,
    support_simulateQ_liftChalChallenge, mem_support_pure_iff] at hu
  obtain ⟨draws, _, _, rfl, rfl⟩ := hu
  change ¬ (drawPrime interval work draws).toOption.isNone at hclean
  cases hdraw : drawPrime interval work draws with
  | error err => simp [hdraw, Except.toOption] at hclean
  | ok q =>
    obtain ⟨hlo, hhi, _⟩ := drawPrime_mem_interval interval work draws q hdraw
    have hpos := lt_of_lt_of_le (show 0 < 2 ^ 64 by decide) (interval.low_ge.trans hlo)
    simp only [sampledPrime, hdraw, Except.toOption, Option.getD_some, Option.isSome_some,
      VerifierComp.eval_monadBind, VerifierComp.eval_monadPure, VerifierComp.eval_check,
      decide_true]
    exact ⟨rfl, rfl, hpos, hhi.trans interval.high_lt, hhi.trans_le hadm⟩

/-- The full Rust front loses only the probability that its sampler aborts. -/
theorem complete (h : ExponentFrontPerfectlyComplete) : FullBitzFrontComplete := by
  intro s a ctx source hadm
  cases source with
  | fixed q hq hlarge hfits =>
    exact (fixed_complete s a ctx h q hq hlarge hfits hadm).completeness _
  | sampled interval work =>
    let rest := FreeM.append (modularFrontProtocolSpec s.system)
      (fun _ => exponentFrontProtocolSpec a s)
    refine complete_of_first_draw (C := RawDraws) (rest := rest)
      (fullBitzFront s a ctx (.sampled interval work))
      (fun draws => (drawPrime interval work draws).toOption.isNone) ?_
    intro x w hx o ho hclean
    exact accumulate_complete s a ctx h (primeProtocolSpec (.sampled interval work))
      (choosePrimeOn s.bundle (.sampled interval work))
      (fun tr => ¬ (drawPrime interval work tr.1).toOption.isNone)
      (sampled_success s a interval work hadm) x w hx o ho hclean

end BinaryJoltQed.Piop.Integer.FullFront
