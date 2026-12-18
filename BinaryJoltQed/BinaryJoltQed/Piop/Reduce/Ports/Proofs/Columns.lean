import BinaryJoltQed.Piop.Reduce.Ports.Statements

/-!
# Multilinear columns on the hosted grid

The host grid agrees with ArkLib’s Boolean cube. Removing a constant lane amounts to
renaming the remaining variables, which makes the degree in the lane zero.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Reduce.Ports

open Interactive Verifier.Transcript MvPolynomial

variable {O : OracleBundle} {g : PortGeometry} {f : StraddleFamily} {n : ℕ}

/-- Use the named Boolean point when evaluating a host sum. -/
theorem cube_eval (a : MvPolynomial (Fin n) F128) :
    Hosted.cubeSum a = ∑ s, eval (vertexPoint s) a := rfl

/-- The host grid casts each Boolean coordinate into the field. -/
theorem vertex_cast (v : Vertex n) : vertexPoint v = (v : Fin n → F128) := by
  funext i
  unfold vertexPoint
  generalize v i = b
  fin_cases b <;> simp

/-- The public equality factors are ArkLib's characteristic-two basis polynomials. -/
theorem equality_eq (p : Fin n → F128) : equalityPolynomial p = eqPolynomial p := by
  unfold equalityPolynomial Protocol.eq eqPolynomial
  apply Finset.prod_congr rfl
  intro i _
  rw [singleEqPolynomial_nf, CharTwo.two_eq_zero]
  simp [CharTwo.sub_eq_add, add_comm]

/-- Record interpolation is the Boolean multilinear extension. -/
theorem extension_eq (t : Vertex n → F128) : tableExtension t = MLE t := by
  simp only [tableExtension, equality_eq, vertex_cast, MLE, mul_comm]

/-- At a vertex the column recovers the original entry. -/
theorem eval_column (t : Vertex n → F128) (v : Vertex n) :
    eval (vertexPoint v) (recordColumn t) = t v := by
  rw [recordColumn, extension_eq, vertex_cast, MLE_eval_zeroOne]

/-- Evaluation of the public factor gives exactly the equality weight. -/
theorem eval_equality (p x : Fin n → F128) :
    eval x (equalityPolynomial p) = equalityWeight p x := by
  simp [equalityPolynomial, equalityWeight, Protocol.eq, map_prod]

/-- Reindex a Boolean sum by record first and low lane second. -/
theorem sum_slots {M : Type} [AddCommMonoid M] (a : Vertex (n + 1) → M) :
    ∑ v, a v = ∑ s : Vertex n, ∑ l : Fin 2, a (Fin.cons l s) := by
  rw [Finset.sum_comm, ← Fintype.sum_prod_type']
  exact (Fintype.sum_equiv (Fin.consEquiv fun _ => Fin 2) _ _ fun _ => rfl).symm

/-- The first coordinate determines just the lane weight. -/
theorem lane_eq (p : Fin (n + 1) → F128) (s : Vertex n) (l : Fin 2) :
    equalityWeight p (vertexPoint (Fin.cons l s)) =
      Straddle.laneWeight (p 0) l * equalityWeight (Fin.tail p) (vertexPoint s) := by
  unfold equalityWeight Protocol.eq
  rw [Fin.prod_univ_succ]
  congr 1
  · fin_cases l <;> simp [Straddle.laneWeight, vertexPoint, add_right_comm,
      CharTwo.add_self_eq_zero]

/-- A lane-independent table extends without using the first variable. -/
theorem constant_lane (t : Vertex n → F128) :
    laneColumn (fun _ => t) = rename Fin.succ (recordColumn t) := by
  unfold laneColumn recordColumn tableExtension
  rw [sum_slots, map_sum]
  refine Finset.sum_congr rfl fun s _ => ?_
  rw [Fin.sum_univ_two, map_mul, rename_C]
  simp only [Fin.tail_cons, equalityPolynomial, Protocol.eq, Fin.prod_univ_succ,
    map_prod, map_add, map_one, rename_C, rename_X, vertexPoint, Fin.cons_zero, Fin.cons_succ,
    Matrix.cons_val_zero, Matrix.cons_val_one]
  simp [CharTwo.add_self_eq_zero, ← mul_add, ← add_mul, add_right_comm]
  simp [add_assoc, CharTwo.add_self_eq_zero]

/-- The lane has degree zero in a polynomial on the record suffix. -/
theorem rename_lane (p : MvPolynomial (Fin n) F128) :
    (rename Fin.succ p).degreeOf 0 = 0 := by
  by_contra h
  obtain ⟨i, _, hi⟩ := mem_vars_rename _ _ (mem_vars_iff_degreeOf_ne_zero.mpr h)
  exact Fin.succ_ne_zero i hi

/-- Substitution leaves the public polynomial unchanged. -/
theorem public_subst {R : Type} (c : R → MvPolynomial (Fin n) F128)
    (p : MvPolynomial (Fin n) F128) :
    aeval (Sum.elim c X) (publicFactor p) = p := by
  rw [publicFactor, aeval_rename]
  exact aeval_X_left_apply p

/-- A substituted read is the corresponding column. -/
theorem read_subst {R : Type} (c : R → MvPolynomial (Fin n) F128) (r : R) :
    aeval (Sum.elim c X) (readVariable r) = c r := by
  rw [readVariable, aeval_X]
  rfl

/-- A lane column recovers its selected record and word on the grid. -/
theorem eval_lane (t : Fin 2 → Vertex n → F128) (s : Vertex n) (l : Fin 2) :
    eval (vertexPoint (Fin.cons l s)) (laneColumn t) = t l s := by
  rw [laneColumn, extension_eq, vertex_cast, MLE_eval_zeroOne, Fin.cons_zero, Fin.tail_cons]

end BinaryJoltQed.Piop.Reduce.Ports
