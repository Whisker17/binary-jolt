import BinaryJoltQed.Piop.Reduce.Ports.Proofs.HostPorts
import BinaryJoltQed.Piop.Reduce.Ports.Proofs.DegreeBounds
import BinaryJoltQed.Piop.Reduce.Ports.Proofs.Plan

/-!
# Recovering a column from a shared endpoint

The verifier restores the public constant after looking up a linear part. The vertex
weights sum to one, so this gives the same evaluation as interpolating the full read.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Reduce.Ports

open Interactive Verifier.Transcript MvPolynomial

variable {O : OracleBundle} {g : PortGeometry} {f : StraddleFamily} {n : ℕ}

open Hosted (tailPoint)

namespace Terminal

/-- Reading the record suffix after splitting the lane gives the original record point. -/
theorem tail_suffix {m : ℕ} (p : Fin n → F128) (h : m + 1 ≤ n) :
    Fin.tail (tailPoint (m+1) p) = tailPoint m p := by
  funext j
  simp only [Fin.tail_def, tailPoint, Fin.val_succ,
    show n - (m+1) + (j.val+1) = n - m + j.val by omega]

/-- A multilinear extension evaluates as a weighted sum of its entries. -/
theorem row_sum (x : Fin n → F128) (t : Vertex n → F128) :
    eval x (recordColumn t) = ∑ s, equalityWeight x (vertexPoint s) * t s := by
  simp only [recordColumn, tableExtension, map_sum, map_mul, eval_equality, eval_C]
  refine Finset.sum_congr rfl fun s _ => ?_
  rw [mul_comm]
  congr 1
  unfold equalityWeight Protocol.eq
  refine Finset.prod_congr rfl fun i _ => ?_
  rw [add_right_comm]

/-- The vertex weights form a partition of unity at arbitrary field points. -/
theorem weights_sum (x : Fin n → F128) : ∑ s, equalityWeight x (vertexPoint s) = 1 := by
  have h : (1 : MvPolynomial (Fin n) F128) = MLE (fun _ => 1) :=
    eq_MLE_of_degreeOf_le_one_of_eval_zeroOne_eq _ _ (by simp) (by simp)
  have h1 := row_sum x (fun _ => 1)
  simpa only [recordColumn, extension_eq, ← h, map_one, mul_one] using h1.symm

/-- At a non-Boolean lane the column interpolates its two words before the records. -/
theorem lane_sum (x : Fin (n+1) → F128) (t : Fin 2 → Vertex n → F128) :
    eval x (laneColumn t) = ∑ s, equalityWeight (Fin.tail x) (vertexPoint s) *
      ((1 - x 0) * t 0 s + x 0 * t 1 s) := by
  rw [laneColumn, ← recordColumn, row_sum, sum_slots]
  refine Finset.sum_congr rfl fun s _ => ?_
  rw [Fin.sum_univ_two]
  simp only [Fin.cons_zero, Fin.tail_cons, lane_eq, Straddle.laneWeight, ↓reduceIte,
    show (1 : Fin 2) ≠ 0 by decide, CharTwo.sub_eq_add]
  ring

section Endpoint

variable (u : PortInput g) (p : FamilyParameters g f) (t : PortTables g)
  (x : Fin (g.recordBits f + 1) → F128) (values : ℕ → F128)

/-- Each used read evaluates its lane column at the common point. -/
def Correct (read : PortRead g f → F128) : Prop :=
  ∀ r, Used r → read r = eval x (laneColumn fun l s => r.atLane u p (t f s) l)

/-- The plan lookup restores the read's constant after selecting its linear part. -/
theorem restore
    (halias : ∀ (row : RecordRow f (g.shape f)) (r : PortRead g f), Used r →
      r.field.atPoint u p (x 0) row - r.field.constant u p (x 0) =
        r.atPoint u p (x 0) row - r.constant u p (x 0))
    (honest : ∀ i : Fin (endpointPlan g f).length, values i = endpointOutputs u p t x i) :
    Correct u p t x (endpointRead u p (x 0) values) := by
  intro r hr
  rw [endpointRead, lane_sum]
  have linear :
      (((endpointPlan g f).idxOf? r.field).map values).getD 0 =
        ∑ s, equalityWeight (Fin.tail x) (vertexPoint s) *
          (r.atPoint u p (x 0) (t f s) - r.constant u p (x 0)) := by
    cases h : (endpointPlan g f).idxOf? r.field with
    | none =>
      have hc := (plan_or_constant r hr).resolve_left (List.idxOf?_eq_none_iff.mp h)
      simp [hc]
    | some i =>
      obtain ⟨hi, he, _⟩ := List.idxOf?_eq_some_iff.mp h
      change values i = _
      rw [honest ⟨i,hi⟩]
      simp only [endpointOutputs, List.get_eq_getElem, he, halias _ _ hr]
  rw [linear]
  simp only [mul_sub, Finset.sum_sub_distrib, ← Finset.sum_mul, weights_sum, one_mul,
    sub_add_cancel, PortRead.atPoint]

end Endpoint

variable {u : PortInput g} {p : FamilyParameters g f} {t : PortTables g}
  {x : Fin (g.recordBits f + 1) → F128} {read : PortRead g f → F128}

/-- An invariant read can also be used in a window that omits the lane. -/
theorem Correct.row (h : Correct u p t x read) {r : PortRead g f} (hr : Used r)
    {a : Vertex (g.recordBits f) → F128}
    (ha : ∀ l s, r.atLane u p (t f s) l = a s) :
    read r = eval (Fin.tail x) (recordColumn a) := by
  rw [h r hr]
  simp only [ha, constant_lane, eval_rename]
  rfl

/-- Lane-dependent columns are evaluated on the full window. -/
theorem Correct.lane (h : Correct u p t x read) {r : PortRead g f} (hr : Used r)
    {a : Fin 2 → Vertex (g.recordBits f) → F128}
    (ha : ∀ l s, r.atLane u p (t f s) l = a l s) :
    read r = eval x (laneColumn a) := by
  rw [h r hr]
  simp only [ha]

/-- Evaluation commutes with substituting the column polynomials into a formula. -/
theorem eval_formula {R : Type} (c : R → MvPolynomial (Fin n) F128) (a : R → F128)
    (z : Fin n → F128) (q : MvPolynomial (R ⊕ Fin n) F128)
    (hc : ∀ r, a r = eval z (c r)) :
    eval (Sum.elim a z) q = eval z (formulaPolynomial c q) := by
  induction q using MvPolynomial.induction_on with
  | C => simp [formulaPolynomial]
  | add _ _ h₁ h₂ => simp only [formulaPolynomial, map_add] at *; rw [h₁, h₂]
  | mul_X q r ih =>
    simp only [formulaPolynomial, map_mul, aeval_X, eval_X] at *
    rw [ih]
    cases r <;> simp [hc]

end Terminal

end BinaryJoltQed.Piop.Reduce.Ports
