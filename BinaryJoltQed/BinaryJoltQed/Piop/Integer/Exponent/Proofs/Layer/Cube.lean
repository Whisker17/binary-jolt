import BinaryJoltQed.Piop.Integer.Exponent.Statements
import ArkLib.Data.CodingTheory.ProximityGenerator.ZeroEvading

/-!
# Low-first indexing of the layer polynomials

The ArkLib equality generator and the integer argument give the same Boolean weights.
This also identifies their multilinear extensions and collision probabilities.
-/

namespace BinaryJoltQed.Piop.Integer.LayerProof

open CPoly BF128Ghash OracleComp CoreDefinitions
open scoped ENNReal

local notation "F" => ConcreteBF128Ghash

/-- CompPoly uses the Boolean equality induced by decidable equality here. -/
@[reducible] local instance fieldComparison : BEq F := instBEqOfDecidableEq
/-- This comparison agrees with field equality. -/
local instance lawfulFieldComparison : LawfulBEq F where
  rfl := by intro value; exact decide_eq_true rfl
  eq_of_beq := by intro left right hEqual; exact of_decide_eq_true hEqual

variable {n : ℕ} (r : Fin n → F)

/-- The Boolean coordinates in ArkLib enumerate the bits from low to high. -/
theorem weight_vertex (v : Fin n → Fin 2) :
    cubeWeight r (finFunctionFinEquiv v) = ∏ i, ![1 - r i, r i] (v i) := by
  refine Finset.prod_congr rfl fun i _ => ?_
  have h := finFunctionFinEquiv_symm_apply_val (finFunctionFinEquiv v) i
  rw [Equiv.symm_apply_apply] at h
  rw [Nat.testBit_eq_decide_div_mod_eq, ← h]
  rcases Fin.exists_fin_two.mp ⟨v i, rfl⟩ with h0 | h1
  · simp [h0]
  · simp [h1]

/-- The integer argument interpolates a table with ArkLib's equality generator. -/
theorem mle_generator (a : Fin (2 ^ n) → F) :
    multilinearAt r a = eqGenerator F n r ⬝ᵥ (a ∘ finFunctionFinEquiv) := by
  rw [multilinearAt, ← Equiv.sum_comp finFunctionFinEquiv, dotProduct]
  refine Finset.sum_congr rfl fun v _ => ?_
  rw [weight_vertex, Function.comp_apply]
  congr 1
  refine Finset.prod_congr rfl fun i _ => ?_
  rcases Fin.exists_fin_two.mp ⟨v i, rfl⟩ with h0 | h1
  · simp [h0]
  · simp [h1]

/-- Evaluating a child factor gives the multilinear extension of the child table. -/
theorem eval_factor (a : Fin (2 ^ n) → F) :
    (layerFactor a).val.eval r = multilinearAt r a := by
  rw [mle_generator, dotProduct_eqGenerator, eval_equiv]
  exact congrArg (MvPolynomial.eval r) (CMvPolynomial.fromCMvPolynomial_MLE _)

/-- Distinct tables collide with probability at most one field atom per dimension. -/
theorem mle_collision (a b : Fin (2 ^ n) → F) (h : a ≠ b) :
    Pr{let r ← $ᵗ (Fin n → F)}[multilinearAt r a = multilinearAt r b] ≤
      (n : ℝ≥0∞) * fieldAtom := by
  have hn : (a ∘ finFunctionFinEquiv) - (b ∘ finFunctionFinEquiv) ≠ 0 := by
    intro he
    apply h
    funext i
    simpa using congrFun (sub_eq_zero.mp he) (finFunctionFinEquiv.symm i)
  have hc : Fintype.card F = 2 ^ 128 := field_card_eq_two_pow_128
  rw [_root_.mul_comm]
  simpa only [mle_generator, dotProduct_sub, sub_eq_zero, hc, Nat.cast_pow, Nat.cast_ofNat,
    ENNReal.div_eq_inv_mul, fieldAtom] using prob_dotProduct_eqGenerator_eq_zero_le _ hn

end BinaryJoltQed.Piop.Integer.LayerProof
