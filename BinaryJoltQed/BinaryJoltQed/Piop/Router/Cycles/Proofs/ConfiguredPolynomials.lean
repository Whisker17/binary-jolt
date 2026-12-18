import ArkLib.Data.MvPolynomial.RestrictDegreeVar
import ArkLib.Data.MvPolynomial.Interpolation
import ArkLib.ToMathlib.MvPolynomial.UnivariateSpecialization
import BinaryJoltQed.Piop.Router.Cycles.Proofs.OpeningValues

/-!
# Binding the two sets of variables of a deferred polynomial

Fixing the first block of variables preserves the degree bounds on the remaining variables. A
nonzero coefficient bounds the probability that the restriction vanishes.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Router.Cycles.Residual

open scoped ENNReal NNReal
open MvPolynomial OracleComp Verifier.Transcript

section Restriction

variable {F : Type} [Field F] {m n : ℕ}

/-- Substitute the first block of variables, keeping the second block formal. -/
def restrict (p : MvPolynomial (Fin m ⊕ Fin n) F) (r : Fin m → F) :=
  bind₁ (Sum.elim (fun i => C (r i)) X) p

/-- After currying, substitution evaluates each coefficient in the first block. -/
private theorem restrict_eq_map (p : MvPolynomial (Fin m ⊕ Fin n) F) (r : Fin m → F) :
    restrict p r = MvPolynomial.map (eval r)
      (sumAlgEquiv F (Fin n) (Fin m) (rename (Equiv.sumComm _ _) p)) := by
  unfold restrict
  induction p using MvPolynomial.induction_on with
  | C a => simp
  | add p q hp hq => simp only [map_add, hp, hq]
  | mul_X p i hp => cases i <;> simp [hp]

/-- Fixing the first block does not raise any individual degree in the second. -/
theorem degree_restrict (p : MvPolynomial (Fin m ⊕ Fin n) F) (r : Fin m → F) (i : Fin n) :
    (restrict p r).degreeOf i ≤ p.degreeOf (.inr i) := by
  have h := sumAlgEquiv_mem_restrictDegreeVar _ (rename_equiv_mem_restrictDegreeVar
    (Equiv.sumComm _ _) p
    ((mem_restrictDegreeVar_iff_degreeOf_le (b := fun j => p.degreeOf j) p).mpr fun _ => le_rfl))
  rw [restrict_eq_map]
  exact degreeOf_le_iff.mpr fun s hs =>
    (mem_restrictDegreeVar _).mp h s (support_map_subset _ _ hs) i

/-- Each coefficient has total degree at most the sum of the first block's degrees. -/
private theorem coeff_degree (p : MvPolynomial (Fin m ⊕ Fin n) F) (s : Fin n →₀ ℕ) :
    ((sumAlgEquiv F (Fin n) (Fin m) (rename (Equiv.sumComm _ _) p)).coeff s).totalDegree ≤
      ∑ i, p.degreeOf (.inl i) := by
  rw [MvPolynomial.totalDegree]
  refine Finset.sup_le fun t ht => ?_
  let exponent := Finsupp.sumFinsuppAddEquivProdFinsupp.symm (s, t)
  have h : exponent ∈ (rename (Equiv.sumComm _ _) p).support := by
    rw [mem_support_iff, ← coeff_coeff_sumAlgEquiv]
    simp only [exponent, AddEquiv.apply_symm_apply]
    exact mem_support_iff.mp ht
  rw [Finsupp.sum_fintype _ _ (fun _ => rfl)]
  refine Finset.sum_le_sum fun i _ => ?_
  exact (monomial_le_degreeOf (Sum.inr i) h).trans_eq
    (degreeOf_rename_of_injective (p := p) (Equiv.sumComm _ _).injective (Sum.inl i))

/-- If the restriction vanishes, a fixed nonzero coefficient must vanish at the draw. -/
theorem prob_restrict [Fintype F] [SampleableType F] (p : MvPolynomial (Fin m ⊕ Fin n) F)
    (hp : p ≠ 0) :
    Pr{let r ← $ᵗ (Fin m → F)}[restrict p r = 0] ≤
      ((∑ i, p.degreeOf (.inl i) : ℕ) : ℝ≥0∞) / Fintype.card F := by
  let q := sumAlgEquiv F (Fin n) (Fin m) (rename (Equiv.sumComm _ _) p)
  have hq : q ≠ 0 := by
    intro h
    apply hp
    apply (rename_eq_zero_iff_of_injective p (Equiv.sumComm _ _).injective).mp
    apply (sumAlgEquiv F (Fin n) (Fin m)).injective
    rwa [map_zero]
  obtain ⟨s, hs⟩ := support_nonempty.mpr hq
  refine (prEvent_mono _ _ _ fun r h => ?_).trans
    (prEvent_eval_eq_zero_univ_le_div (q.coeff s) (mem_support_iff.mp hs) (coeff_degree p s))
  rw [restrict_eq_map] at h
  rw [← coeff_map, h]
  rfl

/-- Substitution in an empty first block is injective. -/
theorem empty_restrict (p : MvPolynomial (Fin 0 ⊕ Fin n) F) (h : restrict p Fin.elim0 = 0) :
    p = 0 := by
  have h' := congrArg (rename (R := F) (Sum.inr : Fin n → Fin 0 ⊕ Fin n)) h
  rw [restrict, rename_bind₁, map_zero] at h'
  have recover : (fun i : Fin 0 ⊕ Fin n => rename Sum.inr
      (Sum.elim (fun j => C (Fin.elim0 j)) (X (R := F)) i)) = (X (R := F) (σ := Fin 0 ⊕ Fin n)) := by
    funext i
    cases i with
    | inl i => exact Fin.elim0 i
    | inr i => simp
  rwa [recover, bind₁_X_left, AlgHom.id_apply] at h'

end Restriction

/-- A residual vanishes after the prefix if it vanishes for all remaining coordinates. -/
def Vanishes {n : ℕ} (p : MvPolynomial (Fin n) F128) (pre : List F128) (k : ℕ) : Prop :=
  ∀ y : Fin k → F128, eval (Spartan.columnPoint pre y) p = 0

/-- The full field grid detects a polynomial of individual degree at most two. -/
theorem initial {n : ℕ} (p : MvPolynomial (Fin n) F128)
    (degree : ∀ i, p.degreeOf i ≤ 2) (h : Vanishes p [] n) : p = 0 := by
  apply eq_zero_of_degreeOf_lt_card_of_eval_eq_zero_of_fin (fun _ => Finset.univ)
  · intro i
    refine (degree i).trans_lt ?_
    rw [Finset.card_univ, field_card_eq_two_pow_128]
    norm_num
  · intro y _
    simpa only [Spartan.columnPoint_nil] using h y

/-- A failed suffix gives a nonzero univariate specialization in the next coordinate. -/
theorem step {n : ℕ} (p : MvPolynomial (Fin n) F128) (degree : ∀ i, p.degreeOf i ≤ 2)
    (pre : List F128) (k : ℕ) (failed : ¬ Vanishes p pre (k + 1)) :
    Pr{let r ← $ᵗ F128}[Vanishes p (pre ++ [r]) k] ≤
      (((5 : ℝ≥0) / Fintype.card F128 : ℝ≥0) : ℝ≥0∞) := by
  obtain ⟨y, hy⟩ := not_forall.mp failed
  rw [← Fin.cons_self_tail y] at hy
  by_cases hlen : pre.length < n
  · let i : Fin n := ⟨pre.length, hlen⟩
    let x : Fin n → F128 := Spartan.columnPoint pre (Fin.cons 0 (Fin.tail y))
    have heval (r : F128) : (p.univariateSpecialization i x).eval r =
        eval (Spartan.columnPoint pre (Fin.cons r (Fin.tail y))) p := by
      rw [eval_univariateSpecialization, Spartan.columnPoint_cons_of_lt _ r _ hlen]
    have hne : p.univariateSpecialization i x ≠ 0 := by
      intro h
      apply hy
      rw [← heval, h, Polynomial.eval_zero]
    have bound := Probability.prob_polynomial_eval_eq_le (d := 5) hne
      ((natDegree_univariateSpecialization_le p i x).trans ((degree i).trans (by decide)))
      (by simp)
    rw [ENNReal.coe_div (by simp), ENNReal.coe_natCast]
    refine (prEvent_mono _ _ _ fun r h => ?_).trans (bound.trans_eq ?_)
    · rw [heval, Polynomial.eval_zero, ← Spartan.columnPoint_append_singleton]
      exact h (Fin.tail y)
    · norm_num
  · rw [Spartan.columnPoint_cons_of_le _ _ _ (not_lt.mp hlen)] at hy
    refine (prEvent_eq_zero_of_forall_not _ _ fun r h => hy ?_).trans_le bot_le
    have hr := h (Fin.tail y)
    rwa [Spartan.columnPoint_append_singleton,
      Spartan.columnPoint_cons_of_le _ _ _ (not_lt.mp hlen)] at hr

end BinaryJoltQed.Piop.Router.Cycles.Residual
