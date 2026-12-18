import BinaryJoltQed.Piop.Integer.Proofs.Front.Draws

/-! # The joint draw and claim batching of the integer front

The joint draw projects a weighted residual table. The inner batching challenge tests
the reported form values against their true multilinear extensions.
-/

namespace BinaryJoltQed.Piop.Integer.Front

open Finset OracleComp
open scoped ENNReal

set_option exponentiation.threshold 320

variable {s : IntegerSystem} {q low : ℕ}

/-- Entry of the batched residual table selected by the guard weights. -/
def guard (b : s.Bits) (q : ℕ) (g : Fin s.jointDrawCount → WideDraw)
    (a : Fin (2 ^ s.logRecords)) : ZMod q :=
  ∑ e, (initialRecordState s q g).equationWeight e * (s.residual b e a : ZMod q)

/-- A nonzero residual outside the constant term determines one guard coordinate.
If only the constant term is nonzero, no draw can cancel it. -/
private theorem guard_loss [Fact q.Prime] (lo : low ≤ q) (b : s.Bits)
    (a : Fin (2 ^ s.logRecords)) (e : Fin s.equationCount)
    (ne : (s.residual b e a : ZMod q) ≠ 0) :
    Pr{let g ← $ᵗ (Fin s.jointDrawCount → WideDraw)}[guard b q g a = 0] ≤
      ((if 1 < s.equationCount then 1 else 0 : ℕ) : ℝ≥0∞) * wideDrawAtom low := by
  by_cases other : ∃ j : Fin s.equationCount, j.val ≠ 0 ∧ (s.residual b j a : ZMod q) ≠ 0
  · obtain ⟨j, hj, nz⟩ := other
    have more : 1 < s.equationCount := by omega
    rw [ite_eq_left more, Nat.cast_one, one_mul]
    let slot : Fin s.jointDrawCount := ⟨s.logRecords + (j.val - 1), by
      unfold IntegerSystem.jointDrawCount; omega⟩
    apply one_coordinate lo slot
    intro g u v hu hv
    have diff := sub_eq_zero.mpr (hu.trans hv.symm)
    unfold guard at diff
    rw [← sum_sub_distrib, sum_eq_single j] at diff
    · apply mul_right_cancel₀ nz
      apply sub_eq_zero.mp
      simpa only [initialRecordState, hj, ↓reduceDIte, slot, Function.update_self] using diff
    · intro k _ hk
      have neval : k.val ≠ j.val := fun he => hk (Fin.ext he)
      simp only [initialRecordState]
      split
      · exact sub_self _
      · have disj : ∀ h, (⟨s.logRecords + (k.val - 1), h⟩ : Fin s.jointDrawCount) ≠ slot :=
          fun h he => by have := congrArg Fin.val he; dsimp [slot] at this; omega
        rw [Function.update_of_ne (disj _), Function.update_of_ne (disj _), sub_self]
    · simp
  refine (prEvent_eq_zero_of_forall_not _ _ ?_).trans_le zero_le
  intro g hg
  have first : e.val = 0 := Classical.byContradiction fun h => other ⟨e, h, ne⟩
  unfold guard at hg
  rw [sum_eq_single e] at hg
  · exact ne (by simpa [initialRecordState, first] using hg)
  · intro k _ hk
    have z : (s.residual b k a : ZMod q) = 0 := by
      by_contra hn
      exact other ⟨k, fun h => hk (Fin.ext (h.trans first.symm)), hn⟩
    rw [z, mul_zero]
  · simp

/-- The first coordinates of the joint vector are independent of the guard table. -/
theorem joint_loss [Fact q.Prime] (lo : low ≤ q) (b : s.Bits)
    (wrong : ¬ ModularEquationsHold s q b) :
    Pr{let g ← $ᵗ (Fin s.jointDrawCount → WideDraw)}[0 = recordSum b (initialRecordState s q g)] ≤
      ((s.logRecords + if 1 < s.equationCount then 1 else 0 : ℕ) : ℝ≥0∞) * wideDrawAtom low := by
  unfold ModularEquationsHold at wrong
  push Not at wrong
  obtain ⟨e, a, ne⟩ := wrong
  let embed (k : Fin s.logRecords) : Fin s.jointDrawCount :=
    ⟨k.val, by unfold IntegerSystem.jointDrawCount; omega⟩
  have inj : Function.Injective embed := fun _ _ h => Fin.ext (congrArg (Fin.val (n := s.jointDrawCount)) h)
  have stable (g : Fin s.jointDrawCount → WideDraw) (k : Fin s.logRecords) (u : WideDraw) :
      guard b q (Function.update g (embed k) u) = guard b q g := by
    funext r
    apply sum_congr rfl
    intro j _
    simp only [initialRecordState]
    split
    · rfl
    · have disj : ∀ h, (⟨s.logRecords + (j.val - 1), h⟩ : Fin s.jointDrawCount) ≠ embed k :=
        fun h he => by have := congrArg Fin.val he; dsimp [embed] at this; omega
      rw [Function.update_of_ne (disj _)]
  rw [Nat.cast_add, add_mul, add_comm]
  refine (prEvent_mono _ _ _ ?_).trans ((projection lo embed inj a (guard b q) stable).trans
    (add_le_add (guard_loss lo b a e ne) le_rfl))
  intro g hg
  rw [record_start] at hg
  exact hg.symm

/-- No joint draw means there is just one record and one equation, with unit weight. -/
theorem no_joint (b : s.Bits) (empty : s.jointDrawCount = 0)
    (g : Fin s.jointDrawCount → WideDraw) (eq : 0 = recordSum b (initialRecordState s q g)) :
    ModularEquationsHold s q b := by
  intro e a
  unfold IntegerSystem.jointDrawCount at empty
  have m : s.logRecords = 0 := by omega
  have same (j : Fin s.equationCount) : j = e := Fin.ext (by omega)
  have point : (initialRecordState s q g).recordPoint = vertex a := by
    funext k
    have := k.isLt
    omega
  rw [record_start, point, at_vertex, sum_eq_single e] at eq
  · have first : e.val = 0 := by omega
    simpa only [initialRecordState, first, ↓reduceDIte, one_mul] using eq.symm
  · exact fun j _ h => (h (same j)).elim
  · simp

/-- An honest initial equation holds for every choice of the joint vector. -/
theorem joint_valid (b : s.Bits) (valid : ModularEquationsHold s q b)
    (g : Fin s.jointDrawCount → WideDraw) : 0 = recordSum b (initialRecordState s q g) := by
  rw [record_start]
  unfold ModularEquationsHold at valid
  simp only [valid, mul_zero, sum_const_zero, multilinearAt]

/-- Distinct claims occupy distinct entries of the weight vector. -/
private theorem claim_inj (e j : Fin s.equationCount) (l r : FormSide)
    (h : s.claimIndex e l = s.claimIndex j r) : e = j ∧ l = r := by
  have he := congrArg Fin.val h
  dsimp only [IntegerSystem.claimIndex] at he
  have := l.index.isLt
  have := r.index.isLt
  exact ⟨Fin.ext (by omega), by cases l <;> cases r <;> simp [FormSide.index] at he ⊢ <;> omega⟩

/-- One false form value determines one decoded batching coordinate. -/
theorem batch_loss [Fact q.Prime] (lo : low ≤ q) (b : s.Bits)
    (p : Fin s.logRecords → ZMod q) (v : Fin s.equationCount → FormSide → ZMod q)
    (wrong : ¬ ∀ e l, v e l = s.formAt q b e l p) :
    Pr{let g ← $ᵗ (Fin (3 * s.equationCount) → WideDraw)}[
      (initialBitState s p v g).claim = bitSum b (initialBitState s p v g)] ≤ wideDrawAtom low := by
  push Not at wrong
  obtain ⟨e, l, ne⟩ := wrong
  let diff (j : Fin s.equationCount) (r : FormSide) := v j r - s.formAt q b j r p
  have zero (g : Fin (3 * s.equationCount) → WideDraw)
      (h : (initialBitState s p v g).claim = bitSum b (initialBitState s p v g)) :
      ∑ j, ∑ r, decodeWide q (g (s.claimIndex j r)) * diff j r = 0 := by
    rw [bit_start] at h
    have he := sub_eq_zero.mpr h
    simpa only [initialBitState, batchedQueryClaim, ← sum_sub_distrib, ← mul_sub,
      sub_sub_sub_cancel_right, diff] using he
  apply one_coordinate lo (s.claimIndex e l)
  intro g u w hu hw
  have eq := sub_eq_zero.mpr ((zero _ hu).trans (zero _ hw).symm)
  simp only [← sum_sub_distrib] at eq
  rw [sum_eq_single e] at eq
  · rw [sum_eq_single l] at eq
    · apply mul_right_cancel₀ (show diff e l ≠ 0 from sub_ne_zero.mpr ne)
      simpa only [Function.update_self, sub_eq_zero] using eq
    · intro r _ hr
      have disj : s.claimIndex e r ≠ s.claimIndex e l := fun h => hr (claim_inj _ _ _ _ h).2
      rw [Function.update_of_ne disj, Function.update_of_ne disj, sub_self]
    · simp
  · intro j _ hj
    refine sum_eq_zero fun r _ => ?_
    have disj : s.claimIndex j r ≠ s.claimIndex e l := fun h => hj (claim_inj _ _ _ _ h).1
    rw [Function.update_of_ne disj, Function.update_of_ne disj, sub_self]
  · simp

end BinaryJoltQed.Piop.Integer.Front
