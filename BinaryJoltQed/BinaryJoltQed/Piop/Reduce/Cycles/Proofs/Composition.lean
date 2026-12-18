import BinaryJoltQed.Piop.Reduce.Cycles.Statements
import ArkLib.Interactive.Choreo.CompletenessError
import ArkLib.Data.Probability.Instances

/-!
# Security under a preliminary challenge and a deterministic output map

A preliminary challenge adds its own soundness error to the protocol, while a deterministic
projection adds none.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Reduce.Cycles

open scoped ENNReal
open Interactive Interactive.Choreo Interaction OracleComp PFunctor FreeM
open Interaction.TwoParty.Lens

variable {X Y C : Type} {In Out : OracleBundle} {p : OracleProtocolSpec}

/-- Uniform sampling has full support at every challenge node. -/
private theorem draw_support : {q : OracleProtocolSpec} → (u : UniformChallenges q) →
    ∀ c, support (u.draw c) = Set.univ
  | _, .done, c => c.val.elim
  | _, .message _ _, ⟨.inl _, h⟩ => nomatch h
  | _, .message _ next, ⟨.inr ⟨x, n⟩, h⟩ => draw_support (next x) ⟨n, h⟩
  | _, .oracle _ _ _, ⟨.inl _, h⟩ => nomatch h
  | _, .oracle _ _ next, ⟨.inr ⟨⟨⟩, n⟩, h⟩ => draw_support next ⟨n, h⟩
  | _, @UniformChallenges.challenge C inst _ _, ⟨.inl ⟨⟩, _⟩ => by
    change support ($ᵗ C) = _
    simp
    rfl
  | _, @UniformChallenges.challenge _ _ _ next, ⟨.inr ⟨⟨⟩, n⟩, h⟩ => draw_support next ⟨n, h⟩

/-- Zero error against the uniform oracle implies acceptance on the entire honest support. -/
theorem perfect_of_complete [u : HasUniformChallenges p] {P Q : Type}
    {s : OracleScript X In Y Out p P Q} {L : Set ((X × In.Data) × P)}
    {R : Set ((Y × Out.Data) × Q)}
    (h : ∀ oracle, (oracleReduction s).completeness oracle L R 0) :
    PerfectlyComplete s L R := by
  let : MeasurableSpace (Outcome oracleRoles p (fun _ => OracleVerifier.Output Y Out × Q)
    (OracleVerifier.Output Y Out)) := ⊤
  let draw : QueryImpl (challengeSpec oracleRoles p) ProbComp := ⟨uniformDraw p⟩
  have hall : ∀ t, support ((QueryImpl.id' unifSpec + draw) t) = Set.univ := by
    rintro (t | t)
    · simp
    · exact draw_support u.uniform t
  intro stmt w hL obs hobs
  have hp := h (.ofStateless draw) stmt w hL
  change 1 - 0 ≤ 𝒟[(StatefulOracle.ofStateless draw).experiment
    ((oracleReduction s).runOutcome stmt.1 stmt.2 w)] _ at hp
  rw [tsub_zero, oracleReduction_runOutcome_eq_jointRun, experiment_ofStateless,
    ← prEvent_eq_evalDist_of_discrete] at hp
  have hs := (prEvent_eq_one_iff _ _).mp (le_antisymm (prEvent_le_one _) hp)
  rw [support_simulateQ_of_support_eq_univ _ hall] at hs
  obtain ⟨_, hv, he, hr⟩ := OutputJudgement.ofPair_honest_iff.mp (hs obs hobs)
  rw [← he] at hv hr
  exact ⟨hv, hr⟩

/-- A nonzero linear functional on any finite coefficient space vanishes with probability $1/q$. -/
theorem linear_zero_bound {F V : Type} [Field F] [Fintype F] [SampleableType F]
    [AddCommGroup V] [Module F V] [Fintype V] [SampleableType V]
    (l : V →ₗ[F] F) (hne : ∃ v, l v ≠ 0) :
    Pr{let v ← $ᵗ V}[l v = 0] ≤ (Fintype.card F : ℝ≥0∞)⁻¹ := by
  classical
  let e := (Module.finBasis F V).equivFun.symm
  let f := l.comp e.toLinearMap
  let d := fun i => f (fun j => if i = j then 1 else 0)
  have he (x) : l (e x) = ∑ i, d i * x i := by
    change f x = _
    rw [LinearMap.pi_apply_eq_sum_univ]
    exact Finset.sum_congr rfl fun i _ => mul_comm _ _
  have hd : d ≠ 0 := by
    obtain ⟨v, hv⟩ := hne
    obtain ⟨x, rfl⟩ := e.surjective v
    intro hz
    exact hv (by simp [he, hz])
  rw [← SampleableType.prEvent_uniformSample_equiv e.toEquiv (fun v => l v = 0)]
  simp only [LinearEquiv.coe_toEquiv, he]
  exact Probability.prob_dotProduct_eq_zero_le d hd

/-- A soundness claim with the uniform sampler and an explicit leaf predicate. -/
abbrev Sound (p : OracleProtocolSpec) [HasUniformChallenges p]
    (L : Set X) (accept : X → OracleTranscript p → Prop)
    (ε : ChallengeNode oracleRoles p → ℝ≥0∞) :=
  Interactive.rbrSoundnessUsing oracleRoles p L accept ⟨uniformDraw p⟩ ε

/-- The inner verifier and its claim may both depend on the outer statement. -/
theorem sound_project [HasUniformChallenges p] {L : X → Set Y}
    {A : X → Y → OracleTranscript p → Prop} {ε : ChallengeNode oracleRoles p → ℝ≥0∞}
    (hs : ∀ x, Sound p (L x) (A x) ε) (f : X → Y)
    (accept : X → OracleTranscript (p.append fun _ => OracleProtocolSpec.done) → Prop)
    (h : ∀ x tr, accept x (Generic.Transcript.append p (fun _ => OracleProtocolSpec.done)
      tr ⟨⟩) → A x (f x) tr) :
    Sound (p.append fun _ => OracleProtocolSpec.done) {x | f x ∈ L x} accept
      (combineDraw (m := fun _ => ℝ≥0∞) oracleRoles p (fun _ => OracleProtocolSpec.done) ε
        fun _ _ => 0) := by
  choose F hF using hs
  have first : Sound p {x | f x ∈ L x} (fun x tr => A x (f x) tr) ε := by
    refine ⟨{ toFun := fun path history x => (F x).toFun path history (f x)
              emptyTranscript := fun x => (F x).emptyTranscript (f x)
              proverMove := fun path history x => (F x).proverMove path history (f x)
              fullTranscript := fun path history x => (F x).fullTranscript path history (f x) },
      fun x hx => hF x (f x) hx⟩
  unfold Sound
  rw [uniformDraw_append]
  refine rbrSoundnessUsing_append oracleRoles (protocol₂ := fun _ => OracleProtocolSpec.done)
    (draw₂ := fun _ => ⟨uniformDraw OracleProtocolSpec.done⟩)
    (Lmid := fun tr => {x | A x (f x) tr}) first ?_ (fun _ _ ha => ha)
  intro tr
  exact RBRSoundnessTree.toRbrSoundnessUsing oracleRoles _ _ _ _ fun x hx =>
    .done fun _ ha => hx (h x tr ha)

/-- The initial challenge charges only the probability of a false claim entering the next language. -/
theorem sound_draw [SampleableType C] [HasUniformChallenges p]
    (L : Set X) (next : C → Set X) (e : ℝ≥0∞) (ε : ChallengeNode oracleRoles p → ℝ≥0∞)
    (accept : X → OracleTranscript (OracleProtocolSpec.challenge C p) → Prop)
    (bound : ∀ x ∉ L, Pr{let c ← $ᵗ C}[x ∈ next c] ≤ e)
    (suffix : ∀ c, Sound p (next c) (fun x tr => accept x ⟨c, tr⟩) ε) :
    Sound (FreeM.append (OracleProtocolSpec.challenge C OracleProtocolSpec.done) fun _ => p) L accept
      (combineDraw (m := fun _ => ℝ≥0∞) oracleRoles
        (OracleProtocolSpec.challenge C OracleProtocolSpec.done)
        (fun _ => p) (fun _ => e) fun _ => ε) := by
  have first : Sound (OracleProtocolSpec.challenge C OracleProtocolSpec.done) L
      (fun x tr => x ∈ next tr.1) (fun _ => e) := by
    refine RBRSoundnessTree.toRbrSoundnessUsing oracleRoles _ _ _ _ fun x hx => ?_
    exact .oracleChallenge (fun c => x ∈ next c) (fun _ => bound x hx)
      fun _ => .done fun hn ha => hn ha
  unfold Sound
  rw [uniformDraw_append]
  refine rbrSoundnessUsing_append oracleRoles (protocol₂ := fun _ => p)
    (draw₂ := fun _ => ⟨uniformDraw p⟩)
    (Lmid := fun tr => next tr.1) first ?_ (fun _ _ ha => ha)
  rintro ⟨c, ⟨⟩⟩
  exact suffix c

end BinaryJoltQed.Piop.Reduce.Cycles
