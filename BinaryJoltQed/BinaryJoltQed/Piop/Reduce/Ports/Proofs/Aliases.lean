import BinaryJoltQed.Piop.Reduce.Ports.Proofs.DigitReads
import BinaryJoltQed.Piop.Reduce.Ports.Proofs.Plan

/-!
# Sharing linear reads at the family endpoint

A direct read of a one-bit digit always has coefficient one on the stored bit. For larger
digits, two head factors with equal incoming and outgoing carries have the same affine read.
These facts allow the endpoint to share the linear part and restore each public constant.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Reduce.Ports

open Verifier.Transcript

section DigitAliases

variable {n : ℕ}

/-- Only coefficients at nonzero values of the digit enter its linear part. -/
private theorem difference_eq (i : Fin (pointerChunks n)) (a b : Fin (pointerWidth n) → Bool)
    (c d : ℕ → F128) (h : ∀ k, 0 < k → k < 2 ^ digitWidth n i → c k + c 0 = d k + d 0) :
    (digitRead i c).apply a - (digitRead i c).apply b =
      (digitRead i d).apply a - (digitRead i d).apply b := by
  simp only [digit_apply, add_sub_add_left_eq_sub]
  refine congrArg₂ (· - ·) ?_ ?_ <;> refine Finset.sum_congr rfl fun k _ => ?_
  all_goals rw [h _ (by omega) (by omega)]

/-- A one-bit digit has coefficient one at every challenge. -/
private theorem single_coefficient {width : ℕ} (p : Fin width → F128) (hw : width = 1) :
    equalityWeight p (indexPoint width 1) + equalityWeight p (indexPoint width 0) = 1 := by
  subst width
  simp [equalityWeight, Protocol.eq, index_bit, add_right_comm, CharTwo.add_self_eq_zero]
  rw [add_left_comm, CharTwo.add_self_eq_zero, add_zero]

/-- The linear part of a one-bit direct read does not depend on its point. -/
private theorem direct_difference (i : Fin (pointerChunks n)) (hw : digitWidth n i = 1)
    (p q : Fin n → F128) (a b : Fin (pointerWidth n) → Bool) :
    (directRead p i).apply a - (directRead p i).apply b =
      (directRead q i).apply a - (directRead q i).apply b := by
  apply difference_eq
  intro k hk hlt
  rw [hw] at hlt
  have : k = 1 := by omega
  rw [this, single_coefficient _ hw, single_coefficient _ hw]

/-- For a one-bit digit, the carry and direct read have the same linear part. -/
private theorem carry_difference (i : Fin (pointerChunks n)) (hw : digitWidth n i = 1)
    (p : Fin n → F128) (a b : Fin (pointerWidth n) → Bool) :
    (directRead p i).apply a - (directRead p i).apply b =
      (digitRead i (fun d => if d + 1 = 2 ^ digitWidth n i then 1 else 0)).apply a -
        (digitRead i (fun d => if d + 1 = 2 ^ digitWidth n i then 1 else 0)).apply b := by
  apply difference_eq
  intro k hk hlt
  rw [hw] at hlt
  have : k = 1 := by omega
  rw [this, single_coefficient _ hw]
  simp [hw]

end DigitAliases

section Lane

variable {g : PortGeometry} {f : StraddleFamily} (u : PortInput g) (p : FamilyParameters g f)
  (row other : RecordRow f (g.shape f)) (lane : Fin 2)

/-- In-range head indices select the specified head factor. -/
private theorem head_at {t k : ℕ} (ht : t < pointerChunks g.logRamWords)
    (hk : k < pointerChunks g.logRamWords) :
    (PortRead.head t k).atLane u p row lane =
      ((pointerReads g f).headFactor u.shared.address ⟨t, ht⟩ ⟨k, hk⟩ lane).apply row.baseAux := by
  simp only [PortRead.atLane, PointerReads.headTermCount, PointerReads.headFactorCount,
    StraddleShape.baseChunks, PortGeometry.shape, ht, hk, dite_true]

/-- The canonical head path has exactly the same carries at this digit. -/
private theorem canonical_head {t k : ℕ} (ht : t < pointerChunks g.logRamWords)
    (hk : k < pointerChunks g.logRamWords) :
    (PortRead.head t k).field.atLane u p row lane = (PortRead.head t k).atLane u p row lane := by
  let t' := if t < k then 0 else min t (k + 1)
  have ht' : t' < pointerChunks g.logRamWords := by unfold t'; split <;> omega
  have hin : headIncoming t' k = headIncoming t k := by
    unfold headIncoming t'
    apply decide_eq_decide.mpr
    split <;> omega
  have hout : headOutgoing t' k = headOutgoing t k := by
    unfold headOutgoing t'
    apply decide_eq_decide.mpr
    split <;> omega
  change (PortRead.head t' k).atLane u p row lane = _
  rw [head_at _ _ _ _ ht' hk, head_at _ _ _ _ ht hk]
  simp only [PointerReads.headFactor, PointerReads.headUsesLane, hin, hout]
  rfl

/-- Above the lane digit, a path with no carry reads the unshifted digit. -/
private theorem upper_head (k : Fin (pointerChunks g.logRamWords)) (hk : k.val ≠ 0) :
    (PortRead.head 0 k.val).atLane u p row lane =
      (directRead u.shared.address k).apply row.baseAux := by
  rw [head_at _ _ _ _ (by omega) k.isLt]
  simp only [PointerReads.headFactor, headIncoming, headOutgoing, PointerReads.headUsesLane,
    Nat.not_lt_zero, Nat.le_zero, hk, and_false, decide_false, Bool.toNat_false,
    beq_iff_eq, ite_false, Nat.add_zero, directRead, digit_apply]
  have hp := Nat.two_pow_pos (digitWidth g.logRamWords k)
  simp only [Nat.zero_div, ite_true]
  refine congrArg₂ (· + ·) rfl ?_
  refine Finset.sum_congr rfl fun j _ => ?_
  rw [Nat.div_eq_of_lt (show j.val + 1 < 2 ^ digitWidth g.logRamWords k by omega), ite_eq_left rfl]

/-- Unmirrored cycle reads have identical linear parts at every public point. -/
private theorem cycle_alias (k : Fin (g.shape f).cycleChunks)
    (h : ¬ (g.shape f).cycleMirrored k = true) (v : Fin g.logCycles → F128) :
    ((pointerReads g f).cycleRead u.shared.read k).apply row.cycleAux -
      ((pointerReads g f).cycleRead u.shared.read k).apply other.cycleAux =
      ((pointerReads g f).cycleRead v k).apply row.cycleAux -
        ((pointerReads g f).cycleRead v k).apply other.cycleAux := by
  have hw : digitWidth g.logCycles k = 1 := by simpa [StraddleShape.cycleMirrored] using h
  exact direct_difference k hw _ _ _ _

/-- At either lane the difference between two records is unchanged by a field alias. -/
private theorem lane_alias (r : PortRead g f) (hr : Used r) :
    r.field.atLane u p row lane - r.field.atLane u p other lane =
      r.atLane u p row lane - r.atLane u p other lane := by
  cases r with
  | head t k =>
    rw [canonical_head u p row lane hr.1 hr.2, canonical_head u p other lane hr.1 hr.2]
  | carry t k =>
    obtain ⟨ht, hk⟩ := hr
    rw [PortRead.field]
    split
    · rename_i h
      let i : Fin (pointerChunks g.logRamWords) := ⟨k, hk⟩
      refine Eq.trans (congrArg₂ (· - ·) (upper_head u p row lane i h.1)
        (upper_head u p other lane i h.1)) ?_
      simp only [PortRead.atLane, PointerReads.carryFactorCount, PointerReads.carryProductCount,
        StraddleShape.baseChunks, PortGeometry.shape, ht, hk, dite_true]
      exact carry_difference i h.2 u.shared.address row.baseAux other.baseAux
    · rfl
  | baseDirect k =>
    rw [PortRead.field]
    split
    · rfl
    · rename_i hk
      rw [upper_head u p row lane k hk, upper_head u p other lane k hk]
      rfl
  | cycleValue k | cycleLink k =>
    rw [PortRead.field]
    split
    · rfl
    · rename_i h
      exact cycle_alias u row other k h _
  | value j =>
    rw [PortRead.field]
    split
    · rename_i h
      subst f
      rfl
    · rfl
  | _ => rfl

end Lane

/-- A shared field recovers exactly the linear part of the requested read at the lane point. -/
theorem alias_same {g : PortGeometry} {f : StraddleFamily} (u : PortInput g)
    (p : FamilyParameters g f) (row : RecordRow f (g.shape f)) (l : F128)
    (r : PortRead g f) (hr : Used r) :
    r.field.atPoint u p l row - r.field.constant u p l =
      r.atPoint u p l row - r.constant u p l := by
  simp only [PortRead.constant, PortRead.atPoint, add_sub_add_comm, ← mul_sub,
    lane_alias u p row _ _ r hr]

end BinaryJoltQed.Piop.Reduce.Ports
