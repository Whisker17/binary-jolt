import BinaryJoltQed.Piop.Integer.Exponent.Proofs.Layer.Rounds
import BinaryJoltQed.Piop.Integer.Exponent.Proofs.Interpolation

/-!
# Parent and child evaluations in an arity-four forest

The weighted sum of the products of four child values equals the multilinear extension of the
parent table.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Integer.LayerProof

open Interactive Interaction Sumcheck BF128Ghash ExponentModel

local notation "F" => ConcreteBF128Ghash

attribute [local instance] fieldComparison lawfulFieldComparison

variable {m q : ℕ} (s : ExponentSchedule m) (p : Fin m → ZMod q)
  (t : ℕ → ℕ → F) (l : ℕ)

/-- Inserting the selector after the columns leaves the column point unchanged. -/
theorem columns_childPoint (x : Fin (s.parentVars l) → F) (u : Fin 2 → F) :
    pointSegment (s.childPoint l x u) 0 s.maxColumnLog = pointSegment x 0 s.maxColumnLog := by
  funext i
  have hi := i.isLt
  have hj : i.val < s.parentVars (l+1) := by unfold ExponentSchedule.parentVars; omega
  simp [pointSegment, pointAt, ExponentSchedule.childPoint, hi, hj]

/-- Above the columns, selector coordinates precede the parent's row and slot points. -/
private theorem upper_childPoint (x : Fin (s.parentVars l) → F) (u : Fin 2 → F) :
    let k := 2*l + s.slotLog
    let upper := pointSegment (s.childPoint l x u) s.maxColumnLog (2+k)
    pointSegment upper 0 2 = u ∧ pointSegment upper 2 k = pointSegment x s.maxColumnLog k := by
  constructor
  · funext i
    have hj : s.maxColumnLog + i.val < s.parentVars (l+1) := by
      unfold ExponentSchedule.parentVars; omega
    simp [pointSegment, pointAt, ExponentSchedule.childPoint, i.isLt, hj,
      show i.val < 2 + (2*l + s.slotLog) by omega]
  · funext i
    have hj : s.maxColumnLog + (2 + i.val) < s.parentVars (l+1) := by
      unfold ExponentSchedule.parentVars; omega
    have hk : ¬s.maxColumnLog + (2 + i.val) < s.maxColumnLog + 2 := by omega
    have he : s.maxColumnLog + (2 + i.val) - 2 = s.maxColumnLog + i.val := by omega
    simp [pointSegment, pointAt, ExponentSchedule.childPoint, i.isLt, hj, hk, he]

/-- The next-depth value on a pair of selector bits selects the corresponding child. -/
private theorem child_index (j k h : ℕ) (hh : h < 4) :
    forestValue s p t (s.layerCount - (l + 1)) j
        ((h + 2^2*k) % 2^(2*(l+1))) ((h + 2^2*k) / 2^(2*(l+1))) =
      forestValue s p t (s.layerCount - l - 1) j
        (4 * (k % 2^(2*l)) + h) (k / 2^(2*l)) := by
  have he : 2^(2*(l+1)) = 4 * 2^(2*l) := by
    rw [Nat.mul_succ, pow_add, Nat.mul_comm]; rfl
  rw [he, show 2^2 = (4:ℕ) by rfl, Nat.mod_eq_sub_div_mul, ← Nat.div_div_eq_div_mul,
    Nat.add_mul_div_left _ _ (by decide), Nat.div_eq_of_lt hh, Nat.zero_add,
    Nat.mod_eq_sub_div_mul, Nat.mul_left_comm (k / 2^(2*l)) 4]
  have := Nat.div_mul_le_self k (2^(2*l))
  congr 1; omega

/-- Insert the low row bits of the child after all column coordinates. -/
theorem child_interpolation (x : Fin (s.parentVars l) → F) (u : Fin 2 → F) :
    multilinearAt (s.childPoint l x u) (nodeTable s p t (l+1)) =
      multilinearAt u (fun h => multilinearAt x (childTable s p t l h)) := by
  let k := 2*l + s.slotLog
  let a := s.maxColumnLog
  let child := fun h j z => forestValue s p t (s.layerCount - l - 1) j
      (4 * (z % 2 ^ (2*l)) + h) (z / 2 ^ (2*l))
  let next := fun j z => forestValue s p t (s.layerCount - (l+1)) j
      (z % 2 ^ (2*(l+1))) (z / 2 ^ (2*(l+1)))
  have he (h : Fin 4) : multilinearAt x (childTable s p t l h) =
      ev (pointSegment x a k) (fun z => ev (pointSegment x 0 a) (fun j => child h j z)) := by
    rw [← ev_product x (show s.parentVars l = a + k by
      unfold ExponentSchedule.parentVars; dsimp [a, k]; omega) (child h)]
    unfold childTable
    simp only [pow_add, ← Nat.div_div_eq_div_mul]
    exact multilinear_range x (fun i => child h (i % 2^a) (i / 2^a))
  have hs : s.parentVars (l+1) = a + (2+k) := by
    unfold ExponentSchedule.parentVars; dsimp [a, k]; omega
  let y := s.childPoint l x u
  trans ev y (fun i => next (i % 2^a) (i / 2^a))
  · unfold nodeTable
    simp only [pow_add, ← Nat.div_div_eq_div_mul]
    exact multilinear_range y (fun i => next (i % 2^a) (i / 2^a))
  rw [ev_product y hs next, columns_childPoint]
  have h := upper_childPoint s l x u
  simp_rw [he]
  rw [multilinearAt]
  unfold ev
  rw [pow_add 2 2 k, sum_blocks, Finset.sum_comm]
  rw [← Fin.sum_univ_eq_sum_range]
  refine Finset.sum_congr rfl fun i _ => ?_
  rw [Finset.mul_sum]
  refine Finset.sum_congr rfl fun z _ => ?_
  rw [cubeWeight_split _ (r:=2) (c:=k) rfl _ _ i.isLt, h.1, h.2, mul_assoc]
  simp only [next, child, child_index s p t l _ _ _ i.isLt]
  rfl

/-- The degree-four polynomial for a table with arbitrary field entries. -/
def product : Sumcheck.Input F 4 (s.parentVars l) :=
  let g := fun h => layerFactor (childTable s p t l h)
  multiplyLayerFactors (multiplyLayerFactors (g 0) (g 1))
    (multiplyLayerFactors (g 2) (g 3))

/-- At the drawn point the summand is the product of the four child evaluations. -/
theorem eval_product (x : Fin (s.parentVars l) → F) :
    (product s p t l).val.eval x = ∏ h : Fin 4, multilinearAt x (childTable s p t l h) := by
  simp only [product, multiplyLayerFactors, CPoly.CMvPolynomial.eval_mul, eval_factor]
  simp [Fin.prod_univ_succ, mul_assoc]

/-- The Boolean values of the polynomial are precisely the parent entries. -/
theorem product_at_vertex (hl : l < s.layerCount) (v : Fin (s.parentVars l) → Fin 2) :
    (product s p t l).val.eval ((![0,1] : Fin 2 → F) ∘ v) =
      nodeTable s p t l (finFunctionFinEquiv v) := by
  have hv : ((![0,1] : Fin 2 → F) ∘ v) = fun i => ((v i : ℕ) : F) := by
    funext i
    rcases Fin.exists_fin_two.mp ⟨v i, rfl⟩ with h | h <;> simp [h]
  rw [hv, eval_product]
  simp only [← eval_factor, layerFactor, CPoly.CMvPolynomial.eval_MLE_boolean]
  unfold nodeTable
  rw [show s.layerCount - l = (s.layerCount - l - 1) + 1 by omega, forestValue]
  rfl

/-- The weighted Sum-check language at the start is exactly the parent claim. -/
theorem parent_iff (hl : l < s.layerCount) (B : OracleBundle)
    (table : B.Data → ℕ → ℕ → F) (x : LayerState s l) (d : B.Data) :
    ((x.claim, (fun data => product s p (table data) l, []), x.point), d) ∈
        (layerSummand B).eqFactored.language (s.parentVars l) ↔
      x.claim = multilinearAt x.point (nodeTable s p (table d) l) := by
  erw [Summand.mem_eqFactored_language]
  rw [multilinearAt, ← Equiv.sum_comp finFunctionFinEquiv, eq_comm]
  simp_rw [weight_vertex, ← product_at_vertex s p (table d) l hl]
  rfl

/-- On Boolean entries the prover uses exactly this polynomial. -/
theorem product_bits (b : ℕ → ℕ → Bool) :
    product s p (fun i j => bitValue (b i j)) l = layerProduct s p b l := by
  simp only [product, layerProduct, childTable_bits]

end BinaryJoltQed.Piop.Integer.LayerProof
