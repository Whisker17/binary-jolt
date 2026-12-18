import BinaryJoltQed.Piop.Keccak.Defs.Rounds
import Mathlib.Data.ZMod.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
import Mathlib.Algebra.BigOperators.Group.Finset.Piecewise
import Mathlib.Algebra.BigOperators.Group.Finset.Sigma
import Mathlib.Logic.Equiv.Fin.Basic

/-!
# The packed form of a layer claim

Regroup the instances by pack and segment, and identify the Boolean evaluations of the
multilinear extensions, including the zero padding of the position table.
-/

namespace BinaryJoltQed.Piop.Keccak

variable {F : Type} [Field F] {shape : Shape}

/-- The inclusion of the prime field used for the bit tables. -/
noncomputable def bitValueHom (F : Type) [Field F] [CharP F 2] : ZMod 2 →+* F :=
  ZMod.castHom (dvd_refl 2) F

/-- Reading a bit in characteristic two agrees with the prime field inclusion. -/
theorem bitValue_eq [CharP F 2] (b : ZMod 2) : (bitValue b : F) = bitValueHom F b := by
  have h : b = 0 ∨ b = 1 := by revert b; decide
  rcases h with rfl | rfl <;> simp [bitValue]

/-- Sum over the low index first and the high index second. -/
theorem sum_low_high {n low high : ℕ} (size : n = high * low) (f : Fin n → F) :
    ∑ j, f j = ∑ a : Fin low, ∑ b : Fin high,
      f (finCongr size.symm (finProdFinEquiv (b, a))) := by
  let e : Fin high × Fin low ≃ Fin n := finProdFinEquiv.trans (finCongr size.symm)
  rw [← e.sum_comp, Fintype.sum_prod_type, Finset.sum_comm]
  rfl

/-- Group the terms of a claim into the sixteen instances of each pack. -/
theorem claim_packed (claim : Claim shape F) (table : States) :
    claim.Holds table ↔ claim.value = ∑ y : Fin (2 ^ shape.yVars), eqAt claim.point y.val *
      ∑ j : Fin 1600, claim.weights j * ∑ i : Fin 16, claim.mu i *
        bitValue (table (16 * (y.val % 2 ^ shape.packVars) + i.val) (y.val / 2 ^ shape.packVars) j) := by
  have inst : 2 ^ shape.nLog = 2 ^ shape.packVars * 16 := by
    rw [show 16 = 2 ^ 4 by decide, ← pow_add, Shape.packVars, Nat.sub_add_cancel shape.pack_le]
  have ys : 2 ^ shape.yVars = 2 ^ shape.segLog * 2 ^ shape.packVars := by
    rw [Shape.yVars, pow_add, mul_comm]
  unfold Claim.Holds
  rw [sum_low_high inst, sum_low_high ys, Finset.sum_comm]
  apply iff_of_eq
  apply congrArg (claim.value = ·)
  refine Finset.sum_congr rfl fun pack _ => ?_
  rw [Finset.sum_comm]
  refine Finset.sum_congr rfl fun seg _ => ?_
  rw [Finset.sum_comm]
  simp only [finCongr_apply, Fin.val_cast, finProdFinEquiv_apply_val, Nat.add_mul_mod_self_left,
    Nat.mod_eq_of_lt pack.isLt, Nat.add_mul_div_left _ _ (by decide : 0 < 16),
    Nat.add_mul_div_left _ _ (by exact Nat.two_pow_pos shape.packVars),
    Nat.div_eq_of_lt pack.isLt, Nat.zero_add, Finset.mul_sum]
  refine Finset.sum_congr rfl fun j _ => Finset.sum_congr rfl fun i _ => ?_
  simp only [Nat.mod_eq_of_lt i.isLt, Nat.div_eq_of_lt i.isLt, Nat.zero_add, Fin.eta,
    Nat.add_comm i.val, mul_assoc]

/-- At a Boolean point exactly its own equality weight survives. -/
theorem eqAt_boolPoint {n : ℕ} (a b : Fin (2 ^ n)) :
    eqAt (boolPoint (F := F) (n := n) a.val) b.val = if a = b then 1 else 0 := by
  unfold eqAt boolPoint
  split
  · subst b
    apply Finset.prod_eq_one
    intro i _
    cases a.val.testBit i.val <;> simp
  · rename_i h
    have diff : ∃ i : Fin n, a.val.testBit i.val ≠ b.val.testBit i.val := by
      by_contra! heq
      apply h
      apply Fin.ext
      apply Nat.eq_of_testBit_eq
      intro i
      by_cases hi : i < n
      · exact heq ⟨i, hi⟩
      have le := Nat.pow_le_pow_right (by decide : 0 < 2) (le_of_not_gt hi)
      rw [Nat.testBit_lt_two_pow (a.isLt.trans_le le), Nat.testBit_lt_two_pow (b.isLt.trans_le le)]
    obtain ⟨i, hi⟩ := diff
    apply Finset.prod_eq_zero (Finset.mem_univ i)
    cases ha : a.val.testBit i.val <;> cases hb : b.val.testBit i.val <;> simp_all

/-- Discard the zero extension above the last Keccak position. -/
theorem sum_positions (f : ℕ → F) (h : ∀ j, 1600 ≤ j → f j = 0) :
    ∑ j : Fin (2 ^ localVars), f j.val = ∑ j : Fin 1600, f j.val := by
  let pad : Fin 1600 → Fin (2 ^ localVars) := Fin.castLE (by decide)
  symm
  refine Fintype.sum_of_injective pad (Fin.castLE_injective _) _ _ ?_ (fun _ => rfl)
  intro v hv
  exact h v.val (le_of_not_gt fun lt => hv ⟨⟨_, lt⟩, rfl⟩)

/-- The multilinear extension reads the packed linear table on Boolean inputs. -/
theorem linearAt_boolPoint (frame : LayerFrame shape F) (shift : ℕ)
    (y : Fin (2 ^ shape.yVars)) (j : Fin (2 ^ localVars)) :
    frame.linearAt shift (boolPoint y.val) (boolPoint j.val) =
      frame.linearTable shift y.val j.val := by
  simp [LayerFrame.linearAt, eqAt_boolPoint, ite_mul]

end BinaryJoltQed.Piop.Keccak
