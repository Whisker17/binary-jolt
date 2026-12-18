module

public import ArkLib.ProofSystem.Spartan.SecondSumcheck

/-!
# Soundness at a fixed input and binding multilinear tables with a shared challenge

Fixing one more coordinate uniformly at random makes a nonzero multilinear table vanish with
probability at most the reciprocal of the field size.
-/

@[expose] public section

namespace BinaryJoltQed.Piop.Router.Cycles

open scoped ENNReal NNReal
open Interactive Interaction OracleComp

section Transfer

variable {p : OracleProtocolSpec} {A B : OracleBundle} {X Y : Type}
  {draw : QueryImpl (challengeSpec oracleRoles p) ProbComp}
  {err : ChallengeNode oracleRoles p → ℝ≥0∞}

/-- The round-by-round game at a single false statement, with a given terminal event. -/
def SoundAt (draw : QueryImpl (challengeSpec oracleRoles p) ProbComp)
    (err : ChallengeNode oracleRoles p → ℝ≥0∞) (event : OracleTranscript p → Prop) : Prop :=
  Interactive.rbrSoundnessUsing oracleRoles p (∅ : Set Unit) (fun _ => event) draw err

/-- At a false input, any event implying valid acceptance inherits the verifier's bound. -/
theorem soundAt_of_verifier {V : OracleVerifier p X Y A B} {L : Set (X × A.Data)}
    {M : Set (Y × B.Data)} (sound : V.rbrSoundnessUsing L M draw err)
    (x : X × A.Data) (hx : x ∉ L) {event : OracleTranscript p → Prop}
    (implies : ∀ tr, event tr → V.validAcceptance x tr M) :
    SoundAt draw err event := by
  obtain ⟨state, bound⟩ := (V.rbrSoundnessUsing_iff ..).mp sound
  refine ⟨{ toFun := fun path history _ => state.toFun path history x
            emptyTranscript := fun _ h => (hx (state.emptyTranscript x h)).elim
            proverMove := fun path history _ => state.proverMove path history x
            fullTranscript := fun path history _ h acc =>
              state.fullTranscript path history x h (implies _ acc) }, ?_⟩
  exact fun _ _ => bound x hx

/-- Choose a state function separately for each false input, using a true state on true inputs. -/
theorem sound_of_pointwise {V : OracleVerifier p X Y A B} {L : Set (X × A.Data)}
    {M : Set (Y × B.Data)}
    (sound : ∀ x ∉ L, SoundAt draw err (fun tr => V.validAcceptance x tr M)) :
    V.rbrSoundnessUsing L M draw err := by
  classical
  apply (V.rbrSoundnessUsing_iff ..).mpr
  let state (x : X × A.Data) (hx : x ∉ L) := Classical.choose (sound x hx)
  refine ⟨{ toFun := fun path history x => ∀ hx : x ∉ L, (state x hx).toFun path history ()
            emptyTranscript := ?_
            proverMove := ?_
            fullTranscript := ?_ }, ?_⟩
  · intro x h
    by_contra hx
    exact (state x hx).emptyTranscript () (h hx)
  · intro a next path history x sender hfalse msg hnext
    apply hfalse
    intro hx
    exact of_not_not fun h => (state x hx).proverMove path history () sender h msg (hnext hx)
  · intro path history x hfalse acc
    apply hfalse
    intro hx
    exact of_not_not fun h => (state x hx).fullTranscript path history () h acc
  · intro x hx a next path receiver history
    have bound := Classical.choose_spec (sound x hx) () (by simp) a next path receiver history
    exact (prEvent_mono _ _ _ fun _ h => ⟨fun hOld => h.1 (fun _ => hOld), h.2 hx⟩).trans bound

end Transfer

section Residuals

variable {F : Type} [Field F] [Fintype F] [SampleableType F] {n : ℕ}

/-- Only one field element can zero a nonzero affine function. -/
private theorem prob_affine_zero (a b t : F) (hne : (1 - t) * a + t * b ≠ 0) :
    Pr{let r ← $ᵗ F}[(1 - r) * a + r * b = 0] ≤ (Fintype.card F : ℝ≥0∞)⁻¹ := by
  classical
  rw [← one_div, ← Nat.cast_one (R := ℝ≥0∞), SampleableType.prEvent_uniformSample_le_div_iff]
  apply Finset.card_le_one.mpr
  intro x hx y hy
  have hdiff : (x - y) * (b - a) = 0 := by
    linear_combination (Finset.mem_filter.mp hx).2 - (Finset.mem_filter.mp hy).2
  rcases mul_eq_zero.mp hdiff with h | h
  · exact sub_eq_zero.mp h
  · have heq := sub_eq_zero.mp h
    exfalso
    apply hne
    subst b
    linear_combination (Finset.mem_filter.mp hx).2

/-- Vanishing on every suffix after fixing the first coordinates of a table. -/
def VanishesAfter (table : Fin (2 ^ n) → F) (pre : List F) (k : ℕ) : Prop :=
  ∀ y : Fin k → F, CompPoly.CMlPolynomialEval.eval (Vector.ofFn table)
    (Vector.ofFn (Spartan.columnPoint pre y)) = 0

/-- A nonzero restriction becomes zero after one more draw with probability at most one over q. -/
theorem prob_vanishesAfter (table : Fin (2 ^ n) → F) (pre : List F) (k : ℕ)
    (hne : ¬ VanishesAfter table pre (k + 1)) :
    Pr{let r ← $ᵗ F}[VanishesAfter table (pre ++ [r]) k] ≤ (Fintype.card F : ℝ≥0∞)⁻¹ := by
  obtain ⟨y, hy⟩ := not_forall.mp hne
  rw [← Fin.cons_self_tail y, Spartan.eval_columnPoint_cons] at hy
  refine (prEvent_mono _ _ _ fun r h => ?_).trans (prob_affine_zero _ _ _ hy)
  have hTail := h (Fin.tail y)
  rwa [Spartan.columnPoint_append_singleton, Spartan.eval_columnPoint_cons] at hTail

end Residuals

end BinaryJoltQed.Piop.Router.Cycles
