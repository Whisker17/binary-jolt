import BinaryJoltQed.Piop.Router.Slots.Proofs.Interpolation

/-!
# Proofs about the residuals carried through the router slots batch

## Main results

* `deferredResiduals_degreeOf_le`: proof of `DeferredResidualsDegreeLe`.
* `deferredResiduals_iff_machine`: proof of `DeferredResidualsIffMachine`.
* `deferredResiduals_at_slotPoint`: proof of `DeferredResidualsAtSlotPoint`.
-/

namespace BinaryJoltQed.Piop.Router.Slots

open MvPolynomial
open BinaryJoltQed.Verifier BinaryJoltQed.Verifier.Transcript

/-- The first six slots preserve the word-bit index. -/
private theorem bitSlot_injective : Function.Injective bitSlot :=
  Fin.castLE_injective (by decide)

/-- The position digit uses distinct slots, disjoint from the cycle coordinates. -/
private theorem posEmbedding_injective {m k : ℕ} (d : Fin 2) (width : k = 3) :
    Function.Injective (Sum.elim (Sum.inr : Fin m → Fin slotCount ⊕ Fin m)
      fun h => Sum.inl (posSlot d (Fin.cast width h))) := by
  have distinct : Function.Injective (posSlot d) :=
    fun _ _ h => Fin.ext (Nat.add_left_cancel (congrArg Fin.val h))
  exact Sum.elim_injective.mpr ⟨Sum.inr_injective,
    Sum.inl_injective.comp (distinct.comp (Fin.cast_injective width)), fun _ _ => Sum.inr_ne_inl⟩

/-- Each of the two equality factors contributes at most one degree after renaming. -/
private theorem tableResidual_degreeOf_le {w m : ℕ} {slot : Fin w → Fin slotCount}
    (distinct : Function.Injective slot) (table : Fin (2 ^ w) → Fin (2 ^ m) → F128)
    (i : Fin slotCount) : (tableResidual slot table).degreeOf (.inl i) ≤ 2 := by
  have left : Function.Injective (fun h => (Sum.inl (slot h) : Fin slotCount ⊕ Fin m)) :=
    Sum.inl_injective.comp distinct
  unfold tableResidual
  apply (degreeOf_sum_le _ _ _).trans
  refine Finset.sup_le fun u _ => (degreeOf_sum_le _ _ _).trans ?_
  refine Finset.sup_le fun v _ => (degreeOf_mul_le _ _ _).trans ?_
  exact Nat.add_le_add
    ((degreeOf_C_mul_le _ _ _).trans (degree_rename_le left _ (eqPolynomial_degreeOf _) _))
    (degree_rename_le Sum.inr_injective _ (eqPolynomial_degreeOf _) _)

/-- The five residuals have degree at most two in each slot coordinate. -/
theorem deferredResiduals_degreeOf_le : DeferredResidualsDegreeLe := by
  intro admitted bits i
  refine ⟨tableResidual_degreeOf_le bitSlot_injective (entryTable admitted bits) i,
    tableResidual_degreeOf_le bitSlot_injective (outputTable admitted bits) i,
    tableResidual_degreeOf_le bitSlot_injective (protectedWriteTable admitted bits) i, ?_⟩
  intro d
  unfold posMirrorResidual
  apply degree_rename_le (posEmbedding_injective d (posChunk_width admitted.widths d))
  rintro (cycle | digit)
  · exact (OneHotMirror.degreeOf_batchedResidual_left_le _ cycle).trans (by decide)
  · exact OneHotMirror.degreeOf_batchedResidual_right_le _ digit

/-- Evaluating after slot substitution is evaluation at the combined point. -/
private theorem eval_restrictSlots {m : ℕ} (p : MvPolynomial (Fin slotCount ⊕ Fin m) F128)
    (x : Fin slotCount → F128) (z : Fin m → F128) :
    eval z (restrictSlots p x) = eval (Sum.elim x z) p := by
  unfold restrictSlots
  rw [← aeval_eq_eval, aeval_bind₁, aeval_eq_eval]
  have point : (fun i => aeval z (Sum.elim (fun j => C (x j)) X i)) = Sum.elim x z := by
    funext i
    cases i <;> simp
  rw [point]

/-- Only the slots selected for the first index enter the table extension. -/
private theorem eval_tableResidual {w m : ℕ} (slot : Fin w → Fin slotCount)
    (table : Fin (2 ^ w) → Fin (2 ^ m) → F128) (x : Fin slotCount → F128) (z : Fin m → F128) :
    eval z (restrictSlots (tableResidual slot table) x) = tableValue table (x ∘ slot) z := by
  rw [eval_restrictSlots]
  simp only [tableResidual, tableValue, map_sum, map_mul, eval_C, eval_rename,
    Function.comp_def, Sum.elim_inl, Sum.elim_inr]

/-- With distinct slots, Boolean evaluations recover every cell of the table. -/
private theorem tableResidual_eq_zero_iff {w m : ℕ} {slot : Fin w → Fin slotCount}
    (distinct : Function.Injective slot) (table : Fin (2 ^ w) → Fin (2 ^ m) → F128) :
    tableResidual slot table = 0 ↔ ∀ u v, table u v = 0 := by
  constructor
  · intro vanish u v
    let x := Function.extend slot (Protocol.bits u : Fin w → F128) (fun _ => 0)
    have projection : x ∘ slot = Protocol.bits u :=
      funext (distinct.extend_apply (Protocol.bits u : Fin w → F128) (fun _ => 0))
    have cell := eval_tableResidual slot table x (Protocol.bits v)
    rw [vanish, projection, restrictSlots, map_zero, map_zero] at cell
    have kernel {n : ℕ} (a b : Fin (2 ^ n)) :
        eval (Protocol.bits b) (eqPolynomial (Protocol.bits a : Fin n → F128)) =
          if a = b then 1 else 0 :=
      (Protocol.eq_eq_eqTilde _ _).symm.trans (Protocol.eq_bits a b)
    simpa [tableValue, kernel, mul_ite] using cell.symm
  · intro zero
    simp [tableResidual, zero]

/-- Each of the five residuals is zero exactly when its machine constraint holds. -/
theorem deferredResiduals_iff_machine : DeferredResidualsIffMachine := by
  intro admitted bits
  refine ⟨?_, ?_, tableResidual_eq_zero_iff bitSlot_injective (protectedWriteTable admitted bits), ?_⟩
  · rw [entryResidual, tableResidual_eq_zero_iff bitSlot_injective]
    exact ⟨fun h i => CharTwo.add_eq_zero.mp (h i 0),
      fun h i _ => CharTwo.add_eq_zero.mpr (h i)⟩
  · rw [outputResidual, tableResidual_eq_zero_iff bitSlot_injective]
    exact ⟨fun h k i => h i k, fun h i k => h k i⟩
  · intro d
    rw [posMirrorResidual, rename_eq_zero_iff_of_injective _
      (posEmbedding_injective d (posChunk_width admitted.widths d)),
      OneHotMirror.batchedResidual_eq_zero_iff]

/-- Placing the right block on slots leaves the left block for the later point. -/
private theorem eval_rightSlots {m k : ℕ} (slot : Fin k → Fin slotCount)
    (p : MvPolynomial (Fin m ⊕ Fin k) F128) (x : Fin slotCount → F128) (z : Fin m → F128) :
    eval z (restrictSlots (rename (Sum.elim Sum.inr fun i => Sum.inl (slot i)) p) x) =
      eval (Sum.elim z (x ∘ slot)) p := by
  have point : Sum.elim x z ∘ Sum.elim Sum.inr (fun i => Sum.inl (slot i)) =
      Sum.elim z (x ∘ slot) := by
    funext i
    cases i <;> rfl
  rw [eval_restrictSlots, eval_rename, point]

/-- At a slot point, the five residuals read only the slot coordinates of their indices. -/
theorem deferredResiduals_at_slotPoint : DeferredResidualsAtSlotPoint := by
  intro admitted bits x
  refine ⟨eval_tableResidual bitSlot (entryTable admitted bits) x,
    eval_tableResidual bitSlot (outputTable admitted bits) x,
    eval_tableResidual bitSlot (protectedWriteTable admitted bits) x, ?_⟩
  intro d z
  unfold posMirrorResidual
  exact eval_rightSlots (fun h => posSlot d (Fin.cast (posChunk_width admitted.widths d) h)) _ x z

end BinaryJoltQed.Piop.Router.Slots
