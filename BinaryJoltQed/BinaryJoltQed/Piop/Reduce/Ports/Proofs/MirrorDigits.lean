import BinaryJoltQed.Piop.Reduce.Ports.Proofs.Columns
import BinaryJoltQed.Piop.Reduce.Ports.Proofs.DigitLayout
import Mathlib.FieldTheory.Finite.Polynomial

/-!
# Decoding mirrored digits

The direct read is the multilinear extension of the digit's indicators after restoring
the missing zero entry. The pointwise mirror check implies a polynomial identity since
its residual has degree at most two in each variable.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Reduce.Ports

open Verifier.Transcript MvPolynomial Protocol

variable {bits k : ℕ}

/-- The inverse of the integer indexing equivalence casts to the integer's bits. -/
private theorem bits_symm (d : Fin (2^k)) :
    (finFunctionFinEquiv.symm d : Fin k → F128) = Protocol.bits d := by
  rw [← vertex_cast]
  funext j
  simp only [vertexPoint, vertex_test, Protocol.bits]
  split <;> rfl

/-- The polynomial obtained by restoring the coefficient of digit zero. -/
private def chunkPoly (a : Fin (2^k - 1) → Bool) : MvPolynomial (Fin k) F128 :=
  equalityPolynomial (Protocol.bits (chunkZero k)) +
    ∑ j, (equalityPolynomial (Protocol.bits (chunkDigit j)) +
      equalityPolynomial (Protocol.bits (chunkZero k))) * C (bitValue (a j))

/-- Restoring zero preserves multilinearity. -/
private theorem chunk_degree (a : Fin (2^k - 1) → Bool) (j : Fin k) :
    (chunkPoly a).degreeOf j ≤ 1 := by
  simp only [chunkPoly, equality_eq]
  apply (degreeOf_add_le j _ _).trans
  refine max_le (eqPolynomial_degreeOf _ _) ((degreeOf_sum_le _ _ _).trans ?_)
  apply Finset.sup_le
  intro i _
  exact (degreeOf_mul_C_le _ _ _).trans ((degreeOf_add_le j _ _).trans
    (max_le (eqPolynomial_degreeOf _ _) (eqPolynomial_degreeOf _ _)))

/-- Evaluating the restored polynomial gives the affine read. -/
private theorem chunk_eval (a : Fin (2^k - 1) → Bool) (p : Fin k → F128) :
    eval p (chunkPoly a) = chunkEval (fun j => bitValue (a j)) p := by
  simp only [chunkPoly, map_add, map_sum, map_mul, eval_C, eval_equality,
    equalityWeight, chunkEval]
  simp [Protocol.eq, add_right_comm]

/-- The nonzero Boolean evaluations of the restored polynomial are the stored bits. -/
private theorem chunk_stored (a : Fin (2^k - 1) → Bool) (j : Fin (2^k - 1)) :
    eval (Protocol.bits (chunkDigit j)) (chunkPoly a) = bitValue (a j) := by
  have hNe : chunkDigit j ≠ chunkZero k := by simp [chunkDigit, chunkZero]
  have hEq (i : Fin (2^k - 1)) : chunkDigit j = chunkDigit i ↔ j = i := by
    simp [chunkDigit, Fin.ext_iff]
  simp [chunk_eval, chunkEval, Protocol.eq_bits, hNe, hEq]

/-- The mirror check at all points forces an indicator table. -/
private theorem indicator_of_mirror (a : Fin (2^k - 1) → Bool)
    (h : ∀ p, eval p (chunkPoly a) * eval (fun j => 1 + p j) (chunkPoly a) =
      mirrorTarget p) :
    ∃ d : Fin (2^k), ∀ j, a j = decide (d.val = j.val + 1) := by
  let e := (chunkPoly a).toEvalsZeroOne
  have hMLE : chunkPoly a = MLE e :=
    eq_MLE_of_degreeOf_le_one_of_eval_zeroOne_eq e _ (chunk_degree a) (fun _ => rfl)
  have hFlip (p : Fin k → F128) :
      eval p (OneHotMirror.flip (chunkPoly a)) = eval (fun i => 1 + p i) (chunkPoly a) := by
    change aeval p (bind₁ (fun i => 1 + X i) (chunkPoly a)) = _
    rw [aeval_bind₁]
    simp only [map_add, map_one, aeval_X, aeval_eq_eval]
  have hZero : OneHotMirror.mirrorResidual e = 0 := by
    apply eq_zero_of_eval_eq_zero
    · intro p
      rw [OneHotMirror.mirrorResidual, ← hMLE, map_sub, map_mul, hFlip, h,
        Protocol.mirrorTarget_eq_eval_target, sub_self]
    · rw [mem_restrictDegree_iff_degreeOf_le]
      intro j
      have hCard : Fintype.card F128 = 2^128 := field_card_eq_two_pow_128
      exact (OneHotMirror.degreeOf_mirrorResidual_le e j).trans (by rw [hCard]; decide)
  obtain ⟨u, hu⟩ := (OneHotMirror.mirror_iff e).mp (sub_eq_zero.mp hZero)
  refine ⟨finFunctionFinEquiv u, fun j => ?_⟩
  have he := congrFun hu (finFunctionFinEquiv.symm (chunkDigit j))
  change eval _ (chunkPoly a) = (if finFunctionFinEquiv.symm (chunkDigit j) = u then 1 else 0) at he
  rw [bits_symm, chunk_stored] at he
  simp only [Equiv.symm_apply_eq, Fin.ext_iff, chunkDigit] at he
  split at he
  · rename_i heq
    rw [decide_eq_true heq.symm]
    simpa [bitValue] using he
  · rename_i hne
    rw [decide_eq_false (Ne.symm hne)]
    simpa [bitValue] using he

/-- A canonical digit's direct read is its equality weight. -/
private theorem chunk_encoded (d : Fin (2^k)) (p : Fin k → F128) :
    chunkEval (fun j => bitValue (decide (d.val = j.val + 1))) p = Protocol.eq p (Protocol.bits d) := by
  by_cases h : d.val = 0
  · have he : d = chunkZero k := Fin.ext h
    subst d
    simp [chunkEval, bitValue, chunkZero]
  let j : Fin (2^k - 1) := ⟨d.val - 1, by omega⟩
  have he : d = chunkDigit j := Fin.ext (by simp [chunkDigit, j]; omega)
  rw [he]
  simp [chunkEval, chunkDigit, bitValue, ← Fin.ext_iff]
  rw [add_comm _ (Protocol.eq _ _), CharTwo.add_cancel_left]

/-- Complementary points give the mirror target for a single digit. -/
private theorem indicator_product (d : Fin (2^k)) (p : Fin k → F128) :
    Protocol.eq p (Protocol.bits d) * Protocol.eq (fun j => 1 + p j) (Protocol.bits d) =
      mirrorTarget p := by
  unfold Protocol.eq mirrorTarget
  rw [← Finset.prod_mul_distrib]
  refine Finset.prod_congr rfl fun i _ => ?_
  simp only [Protocol.bits]
  split <;> simp [CharTwo.add_cancel_left, mul_comm]
  rw [add_comm 1 (p i), CharTwo.add_cancel_right, add_comm (p i)]
  exact mul_comm _ _

/-- The digit function is a restriction to a contiguous block of coordinates. -/
private theorem digit_point_eq (p : Fin bits → F128) (i : Fin (pointerChunks bits)) :
    digitPoint p i = p ∘ bitCell i := by
  funext j
  unfold digitPoint
  rw [dite_eq_left (show digitStart bits i + j.val < bits from (bitCell i j).isLt)]
  rfl

/-- A challenge can prescribe every coordinate of any selected digit. -/
private theorem digit_point_surj (i : Fin (pointerChunks bits)) :
    Function.Surjective (fun p : Fin bits → F128 => digitPoint p i) := by
  intro q
  have h : Function.Injective (bitCell i) := fun x y he =>
    Fin.ext (Nat.add_left_cancel (congrArg Fin.val he))
  refine ⟨Function.extend (bitCell i) q 0, ?_⟩
  dsimp only
  rw [digit_point_eq]
  exact Function.extend_comp h q 0

/-- Restricting the pointer read to one block gives the restored digit polynomial. -/
private theorem direct_eval (p : Fin bits → F128) (i : Fin (pointerChunks bits))
    (a : Fin (pointerWidth bits) → Bool) :
    (directRead p i).apply a = eval (digitPoint p i) (chunkPoly (a ∘ digitCell i)) := by
  rw [directRead, digit_apply, chunk_eval]
  have hBound (j : Fin (2^digitWidth bits i - 1)) : j.val + 1 < 2^digitWidth bits i := by omega
  simp only [chunkEval, chunkDigit, chunkZero, indexPoint, Nat.zero_mod,
    Nat.mod_eq_of_lt (hBound _), equalityWeight, Function.comp_apply]

/-- A one-bit digit has only one stored bit and needs no mirror check. -/
private theorem one_bit_digit (a : Fin (2^k - 1) → Bool) (hk : k = 1) :
    ∃ d : Fin (2^k), ∀ j, a j = decide (d.val = j.val + 1) := by
  subst k
  change Fin 1 → Bool at a
  cases ha : a 0
  · refine ⟨⟨0, by decide⟩, fun j => ?_⟩
    fin_cases j
    exact ha
  · refine ⟨⟨1, by decide⟩, fun j => ?_⟩
    fin_cases j
    exact ha

/-- The mirror checks characterize precisely the canonical bounded pointers. -/
theorem mirror_digits_iff {bits : ℕ} (a : Fin (pointerWidth bits) → Bool) :
    (∀ (p : Fin bits → F128) (i : Fin (pointerChunks bits)), digitWidth bits i ≠ 1 →
      (directRead p i).apply a * (directRead (fun j => 1 + p j) i).apply a =
        Protocol.mirrorTarget (digitPoint p i)) ↔ ∃ x < 2^bits, a = encodedPointer bits x := by
  have hFlip (p : Fin bits → F128) (i : Fin (pointerChunks bits)) :
      digitPoint (fun j => 1 + p j) i = fun j => 1 + digitPoint p i j := by
    rw [digit_point_eq, digit_point_eq]
    rfl
  constructor
  · intro h
    have hDigits (i : Fin (pointerChunks bits)) :
        ∃ d : Fin (2^digitWidth bits i), ∀ j, a (digitCell i j) = decide (d.val = j.val + 1) := by
      by_cases hk : digitWidth bits i = 1
      · exact one_bit_digit (a ∘ digitCell i) hk
      apply indicator_of_mirror (a ∘ digitCell i)
      intro q
      obtain ⟨p, rfl⟩ := digit_point_surj i q
      simpa only [direct_eval, hFlip] using h p i hk
    choose d hd using hDigits
    obtain ⟨x, hx, hVal⟩ := digits_surj d
    refine ⟨x, hx, ?_⟩
    funext column
    obtain ⟨i, j, rfl⟩ := cell_cover column
    rw [encoded_cell, hVal, hd]
  · rintro ⟨x, _, rfl⟩ p i _
    simp only [direct_eval, hFlip, chunk_eval, Function.comp_apply, encoded_cell, chunk_encoded]
    exact indicator_product (digitVal x i) _
end BinaryJoltQed.Piop.Reduce.Ports
