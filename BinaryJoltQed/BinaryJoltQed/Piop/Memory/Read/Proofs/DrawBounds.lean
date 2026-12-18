import ArkLib.Data.CodingTheory.ProximityGenerator.ZeroEvading
import BinaryJoltQed.Exec.Bridge
import BinaryJoltQed.Exec.SparseIo
import BinaryJoltQed.Piop.Memory.Read.Proofs.Factors

/-!
# Error bounds for memory read challenges

ArkLib's equality and independent generators handle table evaluation and batching.
A comparison draw uses both a table point and affine coefficients.
-/

namespace BinaryJoltQed.Piop.Memory.Read

open scoped ENNReal
open Matrix OracleComp CoreDefinitions
open BinaryJoltQed.Protocol BinaryJoltQed.Verifier.Transcript
open BinaryJoltQed.Protocol.EvalContext (mleAt)

/-- A nonzero multilinear table in n variables vanishes with probability at most n/q. -/
theorem prob_mle_zero {n : ℕ} (f : Fin (2 ^ n) → F128) (h : ¬ ∀ i, f i = 0) :
    Pr{let x ← $ᵗ (Fin n → F128)}[mleAt x f = 0] ≤ (n : ℝ≥0∞) / Fintype.card F128 := by
  let v := f ∘ (finFunctionFinEquiv : (Fin n → Fin 2) ≃ _)
  have hNonzero : v ≠ 0 := by
    intro hZero
    apply h
    intro i
    simpa [v] using congrFun hZero (finFunctionFinEquiv.symm i)
  have hEval (x : Fin n → F128) : mleAt x f = eqGenerator F128 n x ⬝ᵥ v := by
    rw [mleAt, ← finFunctionFinEquiv.sum_comp]
    refine Finset.sum_congr rfl fun b _ => ?_
    have hDigits : (Protocol.bits (finFunctionFinEquiv b) : Fin n → F128) =
        (b : Fin n → F128) := funext (Exec.bits_finFunctionFinEquiv b)
    rw [hDigits, eq_eq_eqTilde, MvPolynomial.eqTilde_eq_prod]
    rfl
  simp_rw [hEval]
  exact prob_dotProduct_eqGenerator_eq_zero_le v hNonzero

/-- Independent coefficients hide a vector discrepancy with probability at most 1/q. -/
theorem prob_dot_eq {n : ℕ} (v w : Fin n → F128) (h : v ≠ w) :
    Pr{let x ← $ᵗ (Fin n → F128)}[x ⬝ᵥ v = x ⬝ᵥ w] ≤ (Fintype.card F128 : ℝ≥0∞)⁻¹ := by
  have hProb := prob_dotProduct_independentGenerator_eq_zero (v - w) (sub_ne_zero.mpr h)
  simpa only [independentGenerator, dotProduct_sub, sub_eq_zero, one_div] using hProb.le

/-- A nonzero affine function has at most one zero per line in any direction of nonzero slope. -/
theorem prob_affine_zero {V : Type} [AddCommGroup V] [Module F128 V] [SampleableType V]
    [Fintype V] (f : V → F128) (aff : ∀ x y t, f (x + t • y) = f x + t * (f y - f 0))
    (h : ¬ ∀ x, f x = 0) :
    Pr{let x ← $ᵗ V}[f x = 0] ≤ (Fintype.card F128 : ℝ≥0∞)⁻¹ := by
  by_cases hConst : ∀ y, f y = f 0
  · have hNever (x : V) : f x ≠ 0 := fun hx => h fun y =>
      (hConst y).trans ((hConst x).symm.trans hx)
    exact (prEvent_eq_zero_of_forall_not _ _ hNever).trans_le bot_le
  obtain ⟨y, hy⟩ := not_forall.mp hConst
  let shift : V × F128 ≃ V × F128 :=
    { toFun := fun z => (z.1 + z.2 • y, z.2)
      invFun := fun z => (z.1 - z.2 • y, z.2)
      left_inv := by intro z; simp
      right_inv := by intro z; simp }
  rw [← SampleableType.prEvent_uniformSample_fst (β := F128) (fun x => f x = 0),
    ← SampleableType.prEvent_uniformSample_equiv shift (fun z => f z.1 = 0)]
  apply SampleableType.prEvent_uniformSample_prod_le_of_forall_fst
  intro x
  have hInj : Function.Injective (fun t : F128 => f (x + t • y)) := by
    intro a b hab
    change f (x + a • y) = f (x + b • y) at hab
    rw [aff, aff] at hab
    exact mul_right_cancel₀ (sub_ne_zero.mpr hy) (add_left_cancel hab)
  have hBound := SampleableType.prEvent_uniformSample_apply_eq_le hInj 0
  rw [Nat.card_eq_fintype_card] at hBound
  exact hBound

/-- Interpolation preserves the constant term of an affine comparison. -/
private theorem mleAt_add_const {n : ℕ} (x : Fin n → F128) (c : F128)
    (g : Fin (2 ^ n) → F128) :
    mleAt x (fun i => c + g i) = c + mleAt x g := by
  have hOne := Exec.mleAt_one x
  simp only [mleAt, mul_one] at hOne
  simp only [mleAt, mul_add, Finset.sum_add_distrib, ← Finset.sum_mul, hOne, one_mul]

/-- A comparison costs one degree for the port coefficients in addition to its point coordinates. -/
theorem prob_comparison_zero (shape : ComparisonShape) (f : ComparisonDraw shape → F128)
    (form : ∃ c : F128, ∃ v : Fin (2 ^ shape.pointBits) → Fin shape.ports → F128,
      ∀ d : ComparisonDraw shape, f d = c + mleAt d.1 (fun i => d.2 ⬝ᵥ v i))
    (h : ¬ ∀ d, f d = 0) :
    Pr{let d ← $ᵗ (ComparisonDraw shape)}[f d = 0] ≤
      ((shape.pointBits + 1 : ℕ) : ℝ≥0∞) / Fintype.card F128 := by
  obtain ⟨c, v, hForm⟩ := form
  obtain ⟨⟨x₀, y₀⟩, hWitness⟩ := not_forall.mp h
  let g := fun i => c + y₀ ⬝ᵥ v i
  have hPoint (x) : f (x, y₀) = mleAt x g := by rw [hForm]; exact (mleAt_add_const _ _ _).symm
  have hTable : ¬ ∀ i, g i = 0 := by
    intro hZero
    apply hWitness
    simp [hPoint, mleAt, hZero]
  let bad := fun d : ComparisonDraw shape => f (d.1, y₀) = 0
  rw [Nat.cast_add, Nat.cast_one, ENNReal.add_div, one_div]
  refine (prEvent_le_prEvent_add_prEvent_and_not _ _ bad).trans (add_le_add ?_ ?_)
  · unfold bad
    simp_rw [hPoint]
    rw [SampleableType.prEvent_uniformSample_fst (fun x => mleAt x g = 0)]
    exact prob_mle_zero g hTable
  · apply SampleableType.prEvent_uniformSample_prod_le_of_forall_fst
    intro x
    by_cases hBad : f (x, y₀) = 0
    · exact (prEvent_eq_zero_of_forall_not _ _ fun _ hGood => hGood.2 hBad).trans_le bot_le
    have hAffine (y z : Fin shape.ports → F128) (t : F128) :
        f (x, y + t • z) = f (x, y) + t * (f (x, z) - f (x, 0)) := by
      simp only [hForm, mleAt, add_dotProduct, smul_dotProduct, smul_eq_mul, zero_dotProduct,
        mul_zero, Finset.sum_const_zero, add_zero, add_sub_cancel_left, mul_add,
        Finset.sum_add_distrib, Finset.mul_sum, add_assoc]
      apply congrArg (c + ·)
      apply congrArg (_ + ·)
      exact Finset.sum_congr rfl fun _ _ => by ring
    refine le_trans ?_ (prob_affine_zero (fun y => f (x, y)) hAffine (fun hZero => hBad (hZero y₀)))
    exact prEvent_mono _ _ _ fun _ hGood => hGood.1

end BinaryJoltQed.Piop.Memory.Read
