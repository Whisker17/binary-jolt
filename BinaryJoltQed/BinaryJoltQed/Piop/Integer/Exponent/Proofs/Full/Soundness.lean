import BinaryJoltQed.Piop.Integer.Exponent.Proofs.Full.Eval

/-!
# Composing the two soundness bounds

The modular soundness theorem carries the previous statement together with the bit query.
At the next boundary the state function conjoins the carried obligations with the exponent
state. The verifier's record point does not occur in either language.
-/

namespace BinaryJoltQed.Piop.Integer.FullFront

open Interactive Interaction Choreo OracleComp
open scoped ENNReal

/-- A state function pulls back along a projection if acceptance implies the carried predicate. -/
theorem pull_sound {X Y : Type} {p : OracleProtocolSpec}
    {L : Set X} {M : Set Y} {accept : X → OracleTranscript p → Prop}
    {accept' : Y → OracleTranscript p → Prop}
    {draw : QueryImpl (challengeSpec oracleRoles p) ProbComp}
    {cost : ChallengeNode oracleRoles p → ℝ≥0∞}
    (proj : Y → X) (carry : Y → Prop)
    (hL : ∀ y, y ∈ M ↔ carry y ∧ proj y ∈ L)
    (haccept : ∀ y tr, accept' y tr → carry y ∧ accept (proj y) tr)
    (h : Interactive.rbrSoundnessUsing oracleRoles p L accept draw cost) :
    Interactive.rbrSoundnessUsing oracleRoles p M accept' draw cost := by
  obtain ⟨F, hF⟩ := h
  refine ⟨{ toFun := fun path history y => carry y ∧ F.toFun path history (proj y)
            emptyTranscript := fun y hy => (hL y).2 ⟨hy.1, F.emptyTranscript _ hy.2⟩
            proverMove := ?_
            fullTranscript := ?_ }, ?_⟩
  · intro a next path history y hsender hfalse x hx
    exact F.proverMove path history (proj y) hsender
      (fun ht => hfalse ⟨hx.1, ht⟩) x hx.2
  · intro path history y hfalse hy
    obtain ⟨hc, ha⟩ := haccept y _ hy
    exact F.fullTranscript path history (proj y) (fun ht => hfalse ⟨hc, ht⟩) ha
  · intro y hy a next path hrecv history
    by_cases hc : carry y
    · have hbad : proj y ∉ L := fun hx => hy ((hL y).2 ⟨hc, hx⟩)
      simpa only [hc, true_and] using hF (proj y) hbad a next path hrecv history
    · simp [hc]

variable (s : LeafSources) (a : ExponentSchedule s.system.logBits)
    (ctx : FullFrontContext s)

/-- The exponent suffix with the preceding statement made explicit. -/
noncomputable def suffix :
    OracleScript (ctx.Stage × BitQuery s.system) s.bundle (ctx.Stage × ExponentClaims s a)
      (exponentOracles s a) (exponentFrontProtocolSpec a s) :=
  fun x => (exponentFront s a x.2).mapStmt (Prod.mk x.1)

/-- The output with the unused public points erased. -/
def reducedOutput : Set ((ctx.Stage × ExponentClaims s a) × (exponentOracles s a).Data) :=
  {y | (y.1.1, configuredData s a a.hasAuxiliary y.2) ∈ ctx.carried ∧
    (y.1.2, y.2) ∈ exponentClaimsLanguage s a}

/-- Soundness of the suffix follows by keeping the previous obligations in the state. -/
theorem suffix_sound (h : ExponentFrontRoundByRoundSound) :
    (oracleVerifier (suffix s a ctx)).rbrSoundnessUsing (prefixContext s ctx).outputLanguage
      (reducedOutput s a ctx) ⟨uniformDraw (exponentFrontProtocolSpec a s)⟩
      (exponentFrontRoundError a s) := by
  have hh := h s a
  rw [Choreo.rbrSoundness_iff_uniformDraw] at hh
  erw [OracleVerifier.rbrSoundnessUsing_iff] at hh ⊢
  refine pull_sound (fun y => (y.1.2, y.2)) (fun y => (y.1.1, y.2) ∈ ctx.carried)
    (fun _ => Iff.rfl) ?_ hh
  rintro ⟨⟨stage, query⟩, d⟩ tr ha
  erw [oracleVerifier_validAcceptance_iff] at ha
  unfold suffix at ha
  erw [eval_mapStmt] at ha
  refine ⟨?_, (oracleVerifier_validAcceptance_iff _ _ _ _ _).mpr ⟨ha.1, ha.2.2⟩⟩
  exact (exponent_keeps s a query d tr) ▸ ha.2.1

/-- The actual front has the same acceptance event as the composition with the points erased. -/
theorem accumulate_sound (h : ExponentFrontRoundByRoundSound) (p : OracleProtocolSpec)
    (front : OracleScript Unit s.bundle (BitQuery s.system) s.bundle
      (PFunctor.FreeM.append p fun _ => modularFrontProtocolSpec s.system))
    [HasUniformChallenges (PFunctor.FreeM.append p fun _ => modularFrontProtocolSpec s.system)]
    (cost : ChallengeNode oracleRoles
      (PFunctor.FreeM.append p fun _ => modularFrontProtocolSpec s.system) → ℝ≥0∞)
    (hp : (oracleVerifier (liftContext front (prefixContext s ctx).lift)).rbrSoundnessUsing
      (prefixContext s ctx).inputLanguage (prefixContext s ctx).outputLanguage
      ⟨uniformDraw _⟩ cost) :
    (oracleVerifier (accumulateFront s a ctx p front)).rbrSoundnessUsing
      (FullFrontContext.inputLanguage s ctx) (FullFrontContext.outputLanguage s a ctx)
      ⟨uniformDraw _⟩
      (combineDraw (m := fun _ => ℝ≥0∞) oracleRoles
        (PFunctor.FreeM.append p fun _ => modularFrontProtocolSpec s.system)
        (fun _ => exponentFrontProtocolSpec a s) cost (fun _ => exponentFrontRoundError a s)) := by
  have hc := rbrSoundnessUsing_bind (liftContext front (prefixContext s ctx).lift)
    (suffix s a ctx) hp (suffix_sound s a ctx h)
  erw [OracleVerifier.rbrSoundnessUsing_iff] at hc ⊢
  rw [uniformDraw_append]
  refine pull_sound id (fun _ => True) (fun _ => ⟨fun h => ⟨trivial, h⟩, And.right⟩) ?_ hc
  rintro ⟨stage, d⟩ tr ha
  refine ⟨trivial, ?_⟩
  rw [← Generic.Transcript.append_split (PFunctor.FreeM.append p fun _ =>
    modularFrontProtocolSpec s.system) (fun _ => exponentFrontProtocolSpec a s) tr] at ha ⊢
  erw [oracleVerifier_validAcceptance_iff, eval_accumulate] at ha
  apply (oracleVerifier_validAcceptance_iff _ _ _ _ _).mpr
  dsimp only [recordView, attach] at ha
  erw [eval_view, eval_mapStmt] at ha
  erw [eval_bind, eval_liftContext]
  dsimp only [suffix]
  erw [eval_mapStmt]
  exact ha

/-- Soundness with Rust's prime source, followed by the exponent challenges. -/
theorem sound (h : ExponentFrontRoundByRoundSound) : FullBitzFrontRoundByRoundSound := by
  intro s a ctx source hlarge
  exact accumulate_sound s a ctx h (primeProtocolSpec source)
    (bitzFrontOn s.system s.bundle s.bitsOf source) (bitzFrontRoundError source s.system)
    (frontContext_bitzFront_round_by_round_sound s.system (prefixContext s ctx) source hlarge)

/-- Soundness with an ideal prime, followed by the exponent challenges. -/
theorem ideal_sound (h : ExponentFrontRoundByRoundSound) : IdealFullBitzFrontRoundByRoundSound := by
  intro s a ctx interval
  exact accumulate_sound s a ctx h (idealPrimeProtocolSpec interval)
    (idealBitzFrontOn s.system s.bundle s.bitsOf interval)
    (idealBitzFrontRoundError interval s.system)
    (frontContext_idealBitzFront_round_by_round_sound s.system (prefixContext s ctx) interval)

end BinaryJoltQed.Piop.Integer.FullFront
