import BinaryJoltQed.Piop.Integer.Exponent.Proofs.Layer.Checks

/-!
# Testing parity with the last layer's draws

The same draws that bind a layer bind a multilinear parity discrepancy. At a round
where the discrepancy is still nonzero, at most one draw can make it vanish identically.
This is within the layer's degree-four error budget.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Integer.LayerProof

open Interactive Interaction Sumcheck BF128Ghash ExponentModel OracleComp
open scoped ENNReal NNReal

local notation "F" => ConcreteBF128Ghash

attribute [local instance] fieldComparison lawfulFieldComparison

variable {n : ℕ}

/-- The table after binding the first variable to a scalar. -/
private def fold (v : (Fin (n+1) → Fin 2) → F) (r : F) (y : Fin n → Fin 2) :=
  (1-r) * v (Fin.cons 0 y) + r * v (Fin.cons 1 y)

/-- Two distinct roots of every affine entry force both slices to vanish. -/
private theorem fold_unique (v : (Fin (n+1) → Fin 2) → F) (hv : v ≠ 0)
    {r s : F} (hr : fold v r = 0) (hs : fold v s = 0) : r = s := by
  by_contra h
  apply hv
  funext x
  let y := Fin.tail x
  let a := v (Fin.cons 0 y)
  let b := v (Fin.cons 1 y)
  have h1 : (1-r)*a + r*b = 0 := congrFun hr y
  have h2 : (1-s)*a + s*b = 0 := congrFun hs y
  have he : (r-s)*(b-a) = 0 := by linear_combination h1 - h2
  have hb := sub_eq_zero.mp ((mul_eq_zero.mp he).resolve_left (sub_ne_zero.mpr h))
  rw [hb] at h1
  have ha : a = 0 := by linear_combination h1
  change v x = 0
  rw [← Fin.cons_self_tail x]
  rcases Fin.exists_fin_two.mp ⟨x 0, rfl⟩ with h0 | h1'
  · rw [h0]; exact ha
  · rw [h1']; exact hb.trans ha

/-- A single parity fold costs at most one atom, hence at most four. -/
private theorem fold_error (v : (Fin (n+1) → Fin 2) → F) (hv : v ≠ 0) :
    Pr{let r ← $ᵗ F}[fold v r = 0] ≤ (((4 : ℝ≥0) / Fintype.card F : ℝ≥0) : ℝ≥0∞) := by
  by_cases h : ∃ s, fold v s = 0
  · obtain ⟨s,hs⟩ := h
    refine (prEvent_mono _ _ _ fun _ hr => fold_unique v hv hr hs).trans ?_
    rw [SampleableType.prEvent_uniformSample_eq_singleton,
      ENNReal.coe_div (by simp : (Fintype.card F : ℝ≥0) ≠ 0), ENNReal.coe_natCast,
      ENNReal.div_eq_inv_mul]
    exact le_mul_of_one_le_right (by exact bot_le) (by norm_num)
  · exact (prEvent_eq_zero_of_forall_not _ _ fun r hr => h ⟨r,hr⟩).trans_le bot_le

/-- Track whether all remaining coefficients vanish after the bound coordinates. -/
private def parityTree : (k : ℕ) → (v : (Fin k → Fin 2) → F) →
    RBRSoundnessTree oracleRoles (layerCodec.sumcheckProtocolSpec k) (v = 0)
      (fun tr => (CPoly.CMvPolynomial.MLE v).eval (challenges k tr) = 0)
      ⟨Choreo.uniformDraw (layerCodec.sumcheckProtocolSpec k)⟩ (layerCodec.sumcheckRbrError k)
  | 0, v => .done fun h hv => h (by
      funext y
      change v y = 0
      rw [← CPoly.CMvPolynomial.eval_MLE_boolean v y,
        Subsingleton.elim (α := Fin 0 → F) (fun i => ((y i : ℕ) : F)) (challenges 0 ⟨⟩)]
      exact hv)
  | k+1, v => by
      refine .messageKeep fun msg => ?_
      refine .oracleChallenge (fun r => fold v r = 0) (fold_error v) fun r => ?_
      refine (parityTree k (fold v r)).weaken (fun h => h) fun tr ht => ?_
      rw [challenges, ← CPoly.CMvPolynomial.partialEvalFirst_eval,
        CPoly.CMvPolynomial.partialEvalFirst_MLE] at ht
      exact ht

/-- Extend the parity table by ignoring the non-column coordinates. -/
private def extend {m : ℕ} (a : Fin (2 ^ m) → F) (k : ℕ) (v : Fin k → Fin 2) : F :=
  pointAt a ((finFunctionFinEquiv v).val % 2^m)

/-- The extended interpolation reads precisely the prefix of column draws. -/
private theorem eval_extend {m k : ℕ} (a : Fin (2 ^ m) → F) (h : m ≤ k) (x : Fin k → F) :
    (CPoly.CMvPolynomial.MLE (extend a k)).eval x = multilinearAt (pointSegment x 0 m) a := by
  let f := fun i => pointAt a (i % 2^m)
  trans multilinearAt x (fun i => f i)
  · exact eval_factor x (fun i => f i)
  rw [multilinear_range x f, repeat_columns x h (pointAt a), ← Fin.sum_univ_eq_sum_range]
  simp [multilinearAt, pointAt]

/-- A nonzero parity table stays nonzero under extension. -/
private theorem extend_nonzero {m k : ℕ} (a : Fin (2 ^ m) → F) (h : m ≤ k)
    (ha : ¬∀ i, a i = 0) : extend a k ≠ 0 := by
  intro hz
  apply ha
  intro i
  let j : Fin (2^k) := ⟨i.val, i.isLt.trans_le (Nat.pow_le_pow_right (by decide) h)⟩
  have he := congrFun hz (finFunctionFinEquiv.symm j)
  simpa [extend, j, Nat.mod_eq_of_lt i.isLt, pointAt] using he

variable (s : LeafSources) (a : ExponentSchedule s.system.logBits) {q : ℕ}
    (p : Fin s.system.logBits → ZMod q) (l : ℕ)
    (v : (exponentOracles s a).Data → Fin (2 ^ a.maxColumnLog) → F)

/-- A nonzero parity table passes the column test only after a bad draw. -/
private theorem parity_rounds :
    (Choreo.oracleVerifier (layerRounds a (exponentOracles s a) (frontTables s a) p l)).rbrSoundnessUsing
      {x | ∀ i, v x.2 i = 0}
      {x | multilinearAt (pointSegment x.1.point 0 a.maxColumnLog) (v x.2) = 0}
      ⟨Choreo.uniformDraw (layerCodec.sumcheckProtocolSpec (a.parentVars l))⟩
      (layerCodec.sumcheckRbrError (a.parentVars l)) := by
  refine RBRSoundnessTree.oracleVerifier_rbrSoundnessUsing _ _ _ _ _ fun ⟨x,d⟩ hx => ?_
  have h : a.maxColumnLog ≤ a.parentVars l := by unfold ExponentSchedule.parentVars; omega
  refine (parityTree _ (extend (v d) _)).weaken (fun _ => extend_nonzero (v d) h hx) ?_
  intro tr ht
  have ho := ((Choreo.oracleVerifier_validAcceptance_iff _ x d tr _).mp ht).2
  have hr := rounds_info (exponentOracles s a) a (frontTables s a) p l x d tr
  rw [eval_extend _ h]
  simp only [Set.mem_ofPred_eq] at ho
  erw [hr.1,hr.2] at ho
  exact ho

/-- The selector only inserts row bits, so it leaves the tested parity unchanged. -/
theorem parity_sound :
    (Choreo.oracleVerifier (exponentLayer s a p l)).rbrSoundnessUsing
      {x | ∀ i, v x.2 i = 0}
      {x | multilinearAt (pointSegment x.1.point 0 a.maxColumnLog) (v x.2) = 0}
      ⟨Choreo.uniformDraw (layerProtocolSpec a l)⟩ (layerRoundError a l) := by
  unfold layerProtocolSpec layerRoundError
  erw [Choreo.uniformDraw_append]
  refine Choreo.rbrSoundnessUsing_bind _ (children s a p l) (parity_rounds s a p l v) ?_
  refine RBRSoundnessTree.oracleVerifier_rbrSoundnessUsing _ _ _ _ _ fun ⟨x,d⟩ hx => ?_
  refine .messageKeep fun msg => ?_
  refine .oracleChallenge (fun _ => False) (fun _ => ?_) fun u => .done fun _ ha => hx ?_
  · exact (prEvent_eq_zero_of_forall_not _ _ fun _ ht => ht).trans_le bot_le
  · have ho := ((Choreo.oracleVerifier_validAcceptance_iff _ x d _ _).mp ha).2
    change multilinearAt (pointSegment (a.childPoint l x.point u) 0 a.maxColumnLog) (v d) = 0 at ho
    rw [columns_childPoint] at ho
    exact ho

end BinaryJoltQed.Piop.Integer.LayerProof
