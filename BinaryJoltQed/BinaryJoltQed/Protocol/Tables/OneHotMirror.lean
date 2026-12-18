module

public import ArkLib.Data.MvPolynomial.Multilinear
public import Mathlib.Algebra.CharP.Two
public import Mathlib.RingTheory.MvPolynomial.Tower

/-!
# Mirror test for one-hot vectors

`mirror_iff` characterizes one-hot tables over any field of characteristic two using
ArkLib's multilinear extension. A table
$e$ on $\{0,1\}^k$ is the indicator of one point exactly when
$\tilde e(X)\,\tilde e(1+X)=\prod_h X_h(1+X_h)$ as polynomials, where $\tilde e$ is the
multilinear extension of $e$. See `docs/book/src/protocol/piop.md`. `mirrorResidual` is the residual for one table.
`batchedResidual` sums the residuals of a family of tables weighted by the multilinear equality
kernel.
-/

@[expose] public section

open MvPolynomial
open scoped BigOperators

namespace BinaryJoltQed.OneHotMirror

variable {F : Type*} [Field F] [CharP F 2] {k : ℕ}

/-- Substitute `1 + X` in every variable. -/
noncomputable def flip : MvPolynomial (Fin k) F →ₐ[F] MvPolynomial (Fin k) F :=
  MvPolynomial.aeval fun h => 1 + X h

/-- The product of the two Boolean linear factors in each variable. -/
noncomputable def target : MvPolynomial (Fin k) F := ∏ h, X h * (1 + X h)

/-- The indicator vector of `u`. -/
def indicator (u : Fin k → Fin 2) : (Fin k → Fin 2) → F :=
  fun v => if v = u then 1 else 0

private theorem flip_flip (p : MvPolynomial (Fin k) F) : flip (flip p) = p := by
  have h : (flip (F := F) (k := k)).comp flip = AlgHom.id F _ := by
    ext1 i
    simp [flip, CharTwo.add_cancel_left]
  exact DFunLike.congr_fun h p

omit [CharP F 2] in
private theorem flip_rename {n : ℕ} (f : Fin n → Fin k) (p : MvPolynomial (Fin n) F) :
    flip (rename f p) = rename f (flip p) := by
  have h : (flip (F := F)).comp (rename f) = (rename f).comp flip := by
    ext1 i
    simp [flip]
  exact DFunLike.congr_fun h p

omit [CharP F 2] in
private theorem MLE_indicator (u : Fin k → Fin 2) :
    MLE (indicator u : _ → F) = eqPolynomial (u : Fin k → F) := by
  classical
  simp [MLE, indicator]

private theorem indicator_mirror (u : Fin k → Fin 2) :
    MLE (indicator u : _ → F) * flip (MLE (indicator u)) = target := by
  rw [MLE_indicator]
  unfold target
  rw [eqPolynomial_zeroOne]
  simp only [flip, map_prod]
  rw [← Finset.prod_mul_distrib]
  apply Finset.prod_congr rfl
  intro i _
  by_cases hi : u i = 0 <;>
    simp [hi, CharTwo.sub_eq_add, CharTwo.add_cancel_left, mul_comm]

omit [CharP F 2] in
private theorem split_rename (p : MvPolynomial (Fin k) F) :
    finSuccEquiv F k (rename Fin.succ p) = Polynomial.C p := by
  have h : (finSuccEquiv F k).toAlgHom.comp (rename Fin.succ) =
      (Polynomial.CAlgHom (R := F) (A := MvPolynomial (Fin k) F)) := by
    ext1 i
    simp [finSuccEquiv_X_succ]
  exact DFunLike.congr_fun h p

omit [CharP F 2] in
private theorem split_target :
    finSuccEquiv F k (target (k := k + 1)) =
      Polynomial.X * (1 + Polynomial.X) * Polynomial.C (target (F := F) (k := k)) := by
  simp only [target, Fin.prod_univ_succ, map_mul, map_add, map_one,
    finSuccEquiv_X_zero, map_prod, finSuccEquiv_X_succ]

omit [CharP F 2] in
private theorem split_eqPolynomial (b : Fin 2) (u : Fin k → Fin 2) :
    finSuccEquiv F k (eqPolynomial ((Fin.cons b u : Fin (k + 1) → Fin 2) : Fin (k + 1) → F)) =
      (if b = 0 then 1 - Polynomial.X else Polynomial.X) *
        Polynomial.C (eqPolynomial (u : Fin k → F)) := by
  rw [eqPolynomial_zeroOne, eqPolynomial_zeroOne]
  simp only [Fin.prod_univ_succ, Fin.cons_zero, Fin.cons_succ, map_mul, map_prod]
  congr 1
  · split_ifs <;> simp_all [finSuccEquiv_X_zero]
  · apply Finset.prod_congr rfl
    intro i _
    split_ifs <;> simp [finSuccEquiv_X_succ]

/-- In the first variable, the quadratic coefficient gives the mirror identity for the
linear coefficient. The constant coefficient gives the two possible constant terms. -/
private theorem mirror_coefficients {R : Type*} [CommRing R] (a b aFlip bFlip rest : R)
    (mirror : (Polynomial.C b * Polynomial.X + Polynomial.C a) *
      (Polynomial.C bFlip * (1 + Polynomial.X) + Polynomial.C aFlip) =
      Polynomial.X * (1 + Polynomial.X) * Polynomial.C rest) :
    b * bFlip = rest ∧ a * (bFlip + aFlip) = 0 := by
  constructor
  · have hX : (Polynomial.X : Polynomial R).coeff 2 = 0 :=
      Polynomial.coeff_X_of_ne_one (by decide)
    simpa only [mul_add, add_mul, mul_assoc, mul_one, Polynomial.coeff_add,
      Polynomial.coeff_C_mul, Polynomial.coeff_mul_C, Polynomial.coeff_X_mul,
      Polynomial.coeff_mul_X, Polynomial.coeff_C_succ, Polynomial.coeff_C_zero, hX,
      Polynomial.coeff_X_one, zero_mul, mul_zero, add_zero, zero_add, one_mul] using
      congrArg (fun p : Polynomial R => p.coeff 2) mirror
  · simpa only [Polynomial.mul_coeff_zero, Polynomial.coeff_add, Polynomial.coeff_X_zero,
      Polynomial.coeff_C_zero, Polynomial.coeff_one, ite_true, mul_zero, zero_add, add_zero,
      mul_one, zero_mul] using congrArg (fun p : Polynomial R => p.coeff 0) mirror

/-- A multilinear polynomial with the mirror identity is an equality basis polynomial.
The induction uses the quadratic and constant coefficients in the first variable. -/
private theorem eq_eqPolynomial_of_mirror :
    ∀ {n : ℕ} (p : MvPolynomial (Fin n) F),
      (∀ i, p.degreeOf i ≤ 1) → p * flip p = target →
      ∃ u : Fin n → Fin 2, p = eqPolynomial (u : Fin n → F) := by
  intro n
  induction n with
  | zero =>
      intro p _ hp
      have hc : p = C (p.coeff 0) := eq_C_of_isEmpty p
      rw [hc] at hp
      have hs : p.coeff 0 * p.coeff 0 = 1 := by
        apply C_injective (σ := Fin 0)
        simpa only [flip, aeval_C, algebraMap_eq, C_mul, map_one, target,
          Finset.univ_eq_empty, Finset.prod_empty] using hp
      have hsq : (p.coeff 0 + 1) ^ 2 = 0 := by
        rw [add_sq, pow_two, hs]
        simp [CharTwo.two_eq_zero, CharTwo.add_self_eq_zero]
      have hone : p.coeff 0 = 1 := by
        exact CharTwo.add_eq_zero.mp (sq_eq_zero_iff.mp hsq)
      refine ⟨fun i => Fin.elim0 i, ?_⟩
      rw [hc, hone]
      simp only [map_one, eqPolynomial, Finset.univ_eq_empty, Finset.prod_empty]
  | succ n ih =>
      intro p hd hp
      let f := finSuccEquiv F n p
      let A := f.coeff 0
      let B := f.coeff 1
      have hf : f = Polynomial.C B * Polynomial.X + Polynomial.C A :=
        Polynomial.eq_X_add_C_of_natDegree_le_one (by
          simpa [f, natDegree_finSuccEquiv] using hd 0)
      have hsplit : p = rename Fin.succ B * X 0 + rename Fin.succ A := by
        apply (finSuccEquiv F n).injective
        simpa only [map_add, map_mul, split_rename, finSuccEquiv_X_zero] using hf
      have hflip : finSuccEquiv F n (flip p) =
          Polynomial.C (flip B) * (1 + Polynomial.X) + Polynomial.C (flip A) := by
        rw [hsplit]
        simp only [map_add, map_mul, flip_rename]
        simp only [flip, aeval_X, map_add, map_one, finSuccEquiv_X_zero, split_rename]
      have heq := congrArg (finSuccEquiv F n) hp
      rw [map_mul, hflip, split_target] at heq
      change f * _ = _ at heq
      rw [hf] at heq
      obtain ⟨hB, hz⟩ := mirror_coefficients A B (flip A) (flip B) target heq
      obtain ⟨u, hu⟩ := ih B (fun i =>
        (degreeOf_coeff_finSuccEquiv p i 1).trans (hd i.succ)) hB
      have hA : A = 0 ∨ A = B := by
        rcases mul_eq_zero.mp hz with ha | ha
        · exact Or.inl ha
        · right
          have ha' : flip B = flip A := CharTwo.add_eq_zero.mp ha
          simpa only [flip_flip] using congrArg flip ha'.symm
      rcases hA with ha | ha
      · refine ⟨Fin.cons 1 u, ?_⟩
        apply (finSuccEquiv F n).injective
        rw [split_eqPolynomial]
        change f = _
        rw [hf, ha, hu]
        simp [mul_comm]
      · refine ⟨Fin.cons 0 u, ?_⟩
        apply (finSuccEquiv F n).injective
        rw [split_eqPolynomial]
        change f = _
        rw [hf, ha, hu]
        simp only [CharTwo.sub_eq_add, ite_true]
        ring

/-- The mirror identity $\tilde e\cdot\mathrm{flip}(\tilde e)=\prod_h X_h(1+X_h)$ holds exactly
for indicator vectors. -/
theorem mirror_iff (e : (Fin k → Fin 2) → F) :
    MLE e * flip (MLE e) = target ↔ ∃ u, e = indicator u := by
  constructor
  · intro h
    obtain ⟨u, hu⟩ := eq_eqPolynomial_of_mirror (MLE e) (MLE_degreeOf e) h
    refine ⟨u, ?_⟩
    funext v
    have he := congrArg (eval (v : Fin k → F)) hu
    rw [MLE_eval_zeroOne, eqPolynomial_eval_zeroOne] at he
    exact he
  · rintro ⟨u, rfl⟩
    exact indicator_mirror u

/-- The mirror identity's polynomial residual. -/
noncomputable def mirrorResidual (e : (Fin k → Fin 2) → F) : MvPolynomial (Fin k) F :=
  MLE e * flip (MLE e) - target

private theorem flip_eqPolynomial (r : Fin k → F) :
    flip (eqPolynomial r) = eqPolynomial (fun i => 1 - r i) := by
  simp only [eqPolynomial, map_prod]
  apply Finset.prod_congr rfl
  intro i _
  simp only [singleEqPolynomial, flip, map_add, map_mul, map_sub, map_one, aeval_C,
    aeval_X, algebraMap_eq]
  ring_nf
  simp [CharTwo.two_eq_zero, CharTwo.sub_eq_add]

private theorem degreeOf_flip_MLE_le (e : (Fin k → Fin 2) → F) (h : Fin k) :
    (flip (MLE e)).degreeOf h ≤ 1 := by
  classical
  simp only [MLE, map_sum, map_mul, flip_eqPolynomial]
  apply (degreeOf_sum_le h _ _).trans
  apply Finset.sup_le
  intro u _
  simp only [flip, aeval_C, algebraMap_eq]
  exact (degreeOf_mul_C_le _ _ _).trans (eqPolynomial_degreeOf _ _)

omit [CharP F 2] in
private theorem degreeOf_target_le (h : Fin k) : (target (F := F)).degreeOf h ≤ 2 := by
  unfold target
  apply (degreeOf_prod_le h _ _).trans
  calc
    _ ≤ ∑ i : Fin k, (if h = i then 2 else 0) := by
      apply Finset.sum_le_sum
      intro i _
      apply (degreeOf_mul_le h _ _).trans
      have hi := degreeOf_add_le h (1 : MvPolynomial (Fin k) F) (X i)
      simp only [degreeOf_one, degreeOf_X, zero_le, max_eq_right] at hi
      by_cases he : h = i <;> simp_all [degreeOf_X]
      omega
    _ = 2 := by simp

/-- Each residual has individual degree at most two. -/
theorem degreeOf_mirrorResidual_le (e : (Fin k → Fin 2) → F) (h : Fin k) :
    (mirrorResidual e).degreeOf h ≤ 2 := by
  apply (degreeOf_sub_le h _ _).trans
  apply max_le
  · exact (degreeOf_mul_le h _ _).trans
      (add_le_add (MLE_degreeOf e h) (degreeOf_flip_MLE_le e h))
  · exact degreeOf_target_le h

/-- Digit zero is `1 + ∑ v ≠ 0, e' v`; the other digits are stored directly. -/
def affine (e' : {v : Fin k → Fin 2 // v ≠ 0} → F) : (Fin k → Fin 2) → F :=
  fun v => if hv : v = 0 then 1 + ∑ w, e' w else e' ⟨v, hv⟩

/-- The mirror identity also characterizes tables whose digit zero is affine in the other
digits (`affine`), as the restored chunk vectors are. -/
theorem mirror_affine_iff (e' : {v : Fin k → Fin 2 // v ≠ 0} → F) :
    MLE (affine e') * flip (MLE (affine e')) = target ↔ ∃ u, affine e' = indicator u :=
  mirror_iff (affine e')

/-- Batch residuals with the multilinear equality kernel in the left variables.
A bad table gives a nonzero polynomial, with individual degree at most one on the left
and at most two on the right. -/
noncomputable def batchedResidual {m : ℕ}
    (e : (Fin m → Fin 2) → (Fin k → Fin 2) → F) : MvPolynomial (Fin m ⊕ Fin k) F :=
  ∑ j : Fin m → Fin 2, rename Sum.inl (eqPolynomial (j : Fin m → F)) *
    rename Sum.inr (mirrorResidual (e j))

omit [CharP F 2] in
private theorem degreeOf_rename_outside {σ τ : Type*} (f : σ → τ) (p : MvPolynomial σ F)
    (i : τ) (hi : ∀ j, f j ≠ i) : (rename f p).degreeOf i = 0 := by
  classical
  by_contra hn
  obtain ⟨j, _, hj⟩ := mem_vars_rename f p (mem_vars_iff_degreeOf_ne_zero.mpr hn)
  exact hi j hj

omit [CharP F 2] in
/-- Batching preserves multilinearity in the table-index variables. -/
theorem degreeOf_batchedResidual_left_le {m : ℕ}
    (e : (Fin m → Fin 2) → (Fin k → Fin 2) → F) (j : Fin m) :
    (batchedResidual e).degreeOf (.inl j) ≤ 1 := by
  unfold batchedResidual
  apply (degreeOf_sum_le _ _ _).trans
  apply Finset.sup_le
  intro u _
  apply (degreeOf_mul_le _ _ _).trans
  rw [degreeOf_rename_of_injective Sum.inl_injective,
    degreeOf_rename_outside Sum.inr _ _ (fun _ => Sum.inr_ne_inl), add_zero]
  exact eqPolynomial_degreeOf _ _

/-- Batching preserves the residuals' degree bound in the table variables. -/
theorem degreeOf_batchedResidual_right_le {m : ℕ}
    (e : (Fin m → Fin 2) → (Fin k → Fin 2) → F) (h : Fin k) :
    (batchedResidual e).degreeOf (.inr h) ≤ 2 := by
  unfold batchedResidual
  apply (degreeOf_sum_le _ _ _).trans
  apply Finset.sup_le
  intro u _
  apply (degreeOf_mul_le _ _ _).trans
  rw [degreeOf_rename_of_injective Sum.inr_injective,
    degreeOf_rename_outside Sum.inl _ _ (fun _ => Sum.inl_ne_inr), zero_add]
  exact degreeOf_mirrorResidual_le _ _

omit [CharP F 2] in
private theorem specialize_batchedResidual {m : ℕ}
    (e : (Fin m → Fin 2) → (Fin k → Fin 2) → F) (j : Fin m → Fin 2) :
    aeval (Sum.elim (fun i => C (j i : F)) X) (batchedResidual e) =
      mirrorResidual (e j) := by
  classical
  change aeval (Sum.elim (C ∘ (j : Fin m → F)) X) _ = _
  unfold batchedResidual
  simp only [map_sum, map_mul, aeval_rename, Sum.elim_comp_inl, Sum.elim_comp_inr,
    aeval_X_left_apply, aeval_C_comp_left, aeval_eq_eval, eqPolynomial_eval_zeroOne]
  simp

/-- The batched residual vanishes exactly when every table is an indicator vector. -/
theorem batchedResidual_eq_zero_iff {m : ℕ}
    (e : (Fin m → Fin 2) → (Fin k → Fin 2) → F) :
    batchedResidual e = 0 ↔ ∀ j, ∃ u, e j = indicator u := by
  constructor
  · intro hz j
    apply (mirror_iff (e j)).mp
    apply sub_eq_zero.mp
    change mirrorResidual (e j) = 0
    rw [← specialize_batchedResidual e j, hz, map_zero]
  · intro h
    unfold batchedResidual
    apply Finset.sum_eq_zero
    intro j _
    have hr : mirrorResidual (e j) = 0 := sub_eq_zero.mpr ((mirror_iff (e j)).mpr (h j))
    rw [hr, map_zero, mul_zero]

/-- A family containing a table that is not one-hot has nonzero batched residual. -/
theorem batchedResidual_ne_zero {m : ℕ}
    (e : (Fin m → Fin 2) → (Fin k → Fin 2) → F)
    (h : ∃ j, ∀ u, e j ≠ indicator u) : batchedResidual e ≠ 0 := by
  intro hz
  obtain ⟨j, hj⟩ := h
  obtain ⟨u, hu⟩ := (batchedResidual_eq_zero_iff e).mp hz j
  exact hj u hu

end BinaryJoltQed.OneHotMirror
