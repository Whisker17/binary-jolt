import BinaryJoltQed.Piop.Memory.Read.Proofs.Certificate
import BinaryJoltQed.Piop.Memory.Read.Proofs.DrawBounds
import BinaryJoltQed.Piop.Memory.Read.Proofs.FoldForm

/-!
# Comparison and register draws

A comparison draw restricts every discrepancy to the current point and coefficients.
If any discrepancy was nonzero, fix one such discrepancy and one honest completion
of the later phases to bound the error. A sent target remains a claim on the output.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Memory.Read

open Interactive Interaction Matrix OracleComp
open BinaryJoltQed.Verifier.Transcript
open scoped ENNReal

/-- Without comparison phases the first challenge already includes the register coefficients. -/
def registerTest {a : ℕ} :
    (shapes : List ComparisonShape) → OutputDraw a shapes → (Fin 3 → F128) → (Fin 3 → F128) → Prop
  | [], draw, u, v => draw.2 ⬝ᵥ u = draw.2 ⬝ᵥ v
  | _ :: _, _, u, v => u = v

variable {config : ReadConfig} {oracle : OracleBundle} {plan : PortPlan}
  (hooks : PortHooks config oracle plan) (data : oracle.Data) (p : Fin 6 → F128)

/-- All honest completions make all the remaining tests zero. -/
private def remainingTests {D : Type} (offset : ℕ) (shapes : List ComparisonShape)
    (f : D → PhasesOutcome shapes → F128) : Prop :=
  ∀ out, PhasesHonest hooks data p offset shapes out → ∀ d, f d out = 0

/-- One nonzero honest completion bounds the chance of passing every remaining test. -/
private theorem comparison_bound {D : Type} (offset : ℕ) (s : ComparisonShape)
    (rest : List ComparisonShape) (P : Prop) (u v : Fin 3 → F128)
    (f : D → PhasesOutcome (s :: rest) → F128)
    (form : ∀ d, PhaseForm hooks data p offset (s :: rest) (f d))
    (bad : ¬(P ∧ remainingTests hooks data p offset (s :: rest) f ∧ u = v)) :
    Pr{let x ← $ᵗ (ComparisonDraw s)}[
      P ∧ remainingTests hooks data p (offset + 1) rest
        (fun d tail => f d ((x, hooks.target offset s x p data), tail)) ∧ u = v] ≤
      ((s.pointBits + 1 : ℕ) : ℝ≥0∞) / Fintype.card F128 := by
  by_cases tests : remainingTests hooks data p offset (s :: rest) f
  · exact (prEvent_eq_zero_of_forall_not _ _
      fun _ h => bad ⟨h.1, tests, h.2.2⟩).trans_le bot_le
  unfold remainingTests at tests
  obtain ⟨⟨⟨draw, z⟩, tail⟩, honest, d, fail⟩ := by
    push Not at tests
    exact tests
  have hz : z = hooks.target offset s draw p data := honest.1
  subst z
  let gap := fun x => f d ((x, hooks.target offset s x p data), tail)
  have nonzero : ¬ ∀ x, gap x = 0 := fun all => fail (all draw)
  refine le_trans ?_ (prob_comparison_zero s gap ((form d).1 tail) nonzero)
  exact prEvent_mono _ _ _ fun _ h => h.2.1 tail honest.2 d

/-- The comparison phases preserve the other obligations and end with the register draw. -/
private theorem phases_certificate {D : Type} (offset : ℕ) (shapes : List ComparisonShape)
    (P : Prop) (u v : Fin 3 → F128) (f : D → PhasesOutcome shapes → F128)
    (form : ∀ d, PhaseForm hooks data p offset shapes (f d)) :
    letI := phasesUniformChallenges shapes
    Certificate (comparisonPhasesProtocol oracle hooks.target p offset shapes ()) data data
      (P ∧ remainingTests hooks data p offset shapes f ∧ u = v)
      (fun out => P ∧ PhasesHonest hooks data p offset shapes out ∧ (∀ d, f d out = 0) ∧
        phasesRegister shapes out ⬝ᵥ u = phasesRegister shapes out ⬝ᵥ v) (phasesError shapes) := by
  induction shapes generalizing offset P with
  | nil =>
    refine Certificate.challenge (fun γ : Fin 3 → F128 =>
      P ∧ (∀ d, f d γ = 0) ∧ γ ⬝ᵥ u = γ ⬝ᵥ v) ?_ ?_ ?_
    · exact fun h γ => ⟨h.1, h.2.1 γ trivial, congrArg (γ ⬝ᵥ ·) h.2.2⟩
    · intro bad
      by_cases same : u = v
      · refine (prEvent_eq_zero_of_forall_not _ _ ?_).trans_le bot_le
        intro γ h
        exact bad ⟨h.1, fun out _ d => ((form d) out γ).trans (h.2.1 d), same⟩
      · exact (prEvent_mono _ _ _ fun _ h => h.2.2).trans (prob_dot_eq u v same)
    · intro γ
      refine Certificate.finish rfl ?_
      erw [Choreo.VerifierComp.eval_pure]
      simp [PhasesHonest, phasesRegister]
  | cons s rest ih =>
    let _ := phasesUniformChallenges rest
    let target := fun x => hooks.target offset s x p data
    refine Certificate.challenge (fun x : ComparisonDraw s =>
      P ∧ remainingTests hooks data p (offset + 1) rest
        (fun d tail => f d ((x, target x), tail)) ∧ u = v) ?_
      (comparison_bound hooks data p offset s rest P u v f form) ?_
    · intro h x
      exact ⟨h.1, fun tail ht => h.2.1 ((x, target x), tail) ⟨rfl, ht⟩, h.2.2⟩
    · intro x
      refine Certificate.send (target x) rfl ?_
      intro z
      have suffix := ih (offset + 1) (P ∧ z = target x)
        (fun d tail => f d ((x, z), tail)) (fun d => (form d).2 (x, z))
      refine Certificate.bind (δ := fun _ => 0) (suffix.congr ?_ (fun _ => Iff.rfl)) ?_
      · by_cases hz : z = target x <;> simp [hz]
      · intro tail
        refine Certificate.finish rfl ?_
        erw [Choreo.VerifierComp.eval_pure]
        simp [PhasesHonest, phasesRegister, target, and_assoc]

/-- Comparison phases restrict each family and carry its target into the output. -/
theorem comparison_certificate (shapes : List ComparisonShape)
    (τ : OutputDraw config.logKRam shapes) (P : Prop) (u v : Fin 3 → F128)
    {D : Type} (f : D → ComparisonOutcome shapes → F128)
    (form : ∀ d, ComparisonForm hooks data p shapes (f d)) :
    letI := comparisonsUniformChallenges shapes
    Certificate (comparisonsProtocol oracle hooks.target p shapes ()) data data
      (P ∧ (∀ out, ComparisonsHonest hooks data p shapes out → ∀ d, f d out = 0) ∧
        registerTest shapes τ u v)
      (fun out => P ∧ ComparisonsHonest hooks data p shapes out ∧ (∀ d, f d out = 0) ∧
        registerCoefficients shapes τ out ⬝ᵥ u = registerCoefficients shapes τ out ⬝ᵥ v)
      (comparisonsError shapes) := by
  cases shapes with
  | nil =>
    refine Certificate.finish rfl ?_
    simp [ComparisonsHonest, registerTest, registerCoefficients, ComparisonOutcome]
    intro _ _
    exact ⟨fun h => h (), fun h _ => h⟩
  | cons s rest =>
    exact phases_certificate hooks data p 0 (s :: rest) P u v f form

end BinaryJoltQed.Piop.Memory.Read
