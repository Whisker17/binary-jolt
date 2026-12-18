import BinaryJoltQed.Piop.Router.Slots.Statements
import ArkLib.ToMathlib.MvPolynomial.UnivariateSpecialization
import ArkLib.Data.Polynomial.SpecializationAvoidance
import ArkLib.Interactive.Security.RoundByRound.Tree

/-!
# Restricting polynomials at the slot draws

Keep later variables symbolic. A bad draw is a root of a univariate polynomial
whose coefficients are themselves polynomials in the remaining variables.
-/

namespace BinaryJoltQed.Piop.Router.Slots

open Interactive Interaction OracleComp MvPolynomial
open BinaryJoltQed.Verifier BinaryJoltQed.Verifier.Transcript
open scoped ENNReal NNReal
noncomputable section

/-- Substitution for one unassigned variable can erase a nonzero polynomial only at roots. -/
private theorem root_count {σ F : Type} [DecidableEq σ] [Field F]
    (p : MvPolynomial σ F) (i : σ) (x : σ → MvPolynomial σ F)
    (hn : bind₁ x p ≠ 0) (s : Finset F)
    (hz : ∀ a ∈ s, bind₁ (Function.update x i (C a)) p = 0) :
    s.card ≤ p.degreeOf i := by
  let q := (map (C : F →+* MvPolynomial σ F) p).univariateSpecialization i x
  have he (a : MvPolynomial σ F) : q.eval a = bind₁ (Function.update x i a) p := by
    unfold q
    rw [eval_univariateSpecialization, eval_map]
    rfl
  have hq : q ≠ 0 := by
    intro h
    have := he (x i)
    rw [h, Polynomial.eval_zero, Function.update_eq_self] at this
    exact hn this.symm
  have count := Polynomial.card_le_natDegree_of_injOn_of_eval_eq_zero hq
    (s := s) (C_injective σ F).injOn (fun a ha => (he (C a)).trans (hz a ha))
  refine count.trans ((natDegree_univariateSpecialization_le _ _ _).trans ?_)
  rw [degreeOf_def, degreeOf_def, degrees_map_of_injective _ (C_injective σ F)]

/-- Assign the slot prefix, leaving all further coordinates as indeterminates. -/
def assignSlots {m : ℕ} (xs : List F128) :
    Fin slotCount ⊕ Fin m → MvPolynomial (Fin slotCount ⊕ Fin m) F128
  | .inl i => if h : i.val < xs.length then C xs[i.val] else X (.inl i)
  | .inr j => X (.inr j)

/-- Vanishing as a formal polynomial after just the recorded draws. -/
def vanished {m : ℕ} (p : MvPolynomial (Fin slotCount ⊕ Fin m) F128) (xs : List F128) : Prop :=
  bind₁ (assignSlots xs) p = 0

/-- No slot has been substituted at the beginning of the batch. -/
theorem vanished_nil {m : ℕ} (p : MvPolynomial (Fin slotCount ⊕ Fin m) F128) :
    vanished p [] ↔ p = 0 := by
  have he : assignSlots (m := m) [] = X := by
    funext i
    cases i <;> simp [assignSlots]
  rw [vanished, he, ← aeval_eq_bind₁, aeval_X_left]
  rfl

/-- The next draw changes exactly the first still-symbolic slot. -/
private theorem assign_append {m : ℕ} (xs : List F128) (a : F128) (h : xs.length < slotCount) :
    assignSlots (m := m) (xs ++ [a]) =
      Function.update (assignSlots xs) (.inl ⟨xs.length, h⟩) (C a) := by
  funext j
  cases j with
  | inr j => simp [assignSlots]
  | inl i =>
    by_cases e : i.val = xs.length
    · have hi : i = ⟨xs.length, h⟩ := Fin.ext e
      subst i
      simp [assignSlots]
    · have hi : Sum.inl i ≠ (Sum.inl ⟨xs.length, h⟩ : Fin slotCount ⊕ Fin m) :=
        fun he => e (congrArg Fin.val (Sum.inl.inj he))
      rw [Function.update_of_ne hi]
      by_cases lt : i.val < xs.length
      · simp [assignSlots, lt, List.getElem_append_left, Nat.lt_succ_of_lt lt]
      · have gt : ¬i.val < xs.length + 1 := by omega
        simp [assignSlots, lt, gt]

/-- The degree in the next slot bounds the cost of losing a nonzero residual. -/
theorem vanished_step {m : ℕ} (p : MvPolynomial (Fin slotCount ⊕ Fin m) F128)
    (deg : ∀ i, p.degreeOf (.inl i) ≤ 2) (xs : List F128) (h : xs.length < slotCount)
    (hn : ¬ vanished p xs) (d : ℕ) (hd : 2 ≤ d) :
    Pr{let a ← $ᵗ F128}[vanished p (xs ++ [a])] ≤
      (((d : ℝ≥0) / Fintype.card F128 : ℝ≥0) : ℝ≥0∞) := by
  classical
  rw [SampleableType.prEvent_uniformSample, ENNReal.coe_div (by positivity), ENNReal.coe_natCast,
    ENNReal.coe_natCast]
  apply ENNReal.div_le_div_right
  apply Nat.cast_le.mpr
  refine (root_count p (.inl ⟨xs.length, h⟩) (assignSlots xs) hn _ ?_).trans
    ((deg _).trans hd)
  intro a ha
  rw [← assign_append]
  exact (Finset.mem_filter.mp ha).2

/-- Once all slots are assigned, only the renaming of the surviving variables remains. -/
theorem vanished_full {m : ℕ} (p : MvPolynomial (Fin slotCount ⊕ Fin m) F128)
    (xs : List F128) (x : Fin slotCount → F128) (len : xs.length = slotCount)
    (hx : ∀ i, xs.getD i.val 0 = x i) (hz : restrictSlots p x = 0) : vanished p xs := by
  have he : assignSlots (m := m) xs = (rename Sum.inr) ∘ (Sum.elim (fun i => C (x i)) X) := by
    funext j
    cases j with
    | inl i =>
      have hi : i.val < xs.length := len.symm ▸ i.isLt
      simp [assignSlots, hi, ← hx i, List.getD]
    | inr j => simp [assignSlots]
  have hh := congrArg (rename (Sum.inr : Fin m → Fin slotCount ⊕ Fin m)) hz
  rw [restrictSlots, ← aeval_eq_bind₁, comp_aeval_apply, map_zero] at hh
  rwa [vanished, he, ← aeval_eq_bind₁]

end

end BinaryJoltQed.Piop.Router.Slots
