import BinaryJoltQed.Piop.Integer.Exponent.Proofs.Tensor

/-!
# Evaluating the compiler on unit weights

On projected records, assigning weight one to a single logical bit and zero elsewhere recovers
that bit from the source reads.
-/

namespace BinaryJoltQed.Piop.Integer

open Records AdvicePlacement
open BF128Ghash (ConcreteBF128Ghash)
local notation "F" => ConcreteBF128Ghash

section Expansion

variable {n : ℕ}

/-- Expansion on the coordinate vectors of the weight space. -/
private def Expands (f : (Fin n → F) → F) : Prop :=
  ∀ w, f w = ∑ i, w i * f (fun j => if j.val = i.val then 1 else 0)

/-- A zero contribution has zero expansion. -/
private theorem expands_zero : Expands (n := n) (fun _ => 0) := by
  intro w
  simp

/-- Expansion commutes with evaluation against a fixed cell. -/
private theorem expands_mul {f : (Fin n → F) → F} (a : F) (hf : Expands f) :
    Expands (fun w => f w * a) := by
  intro w
  dsimp only
  rw [hf w, Finset.sum_mul]
  simp only [mul_assoc]

/-- Expansion commutes with summation over a finite set. -/
private theorem expands_sum {α : Type} (t : Finset α) {f : (Fin n → F) → α → F}
    (h : ∀ i, Expands (fun w => f w i)) : Expands (fun w => ∑ i ∈ t, f w i) := by
  intro w
  simp only [Finset.mul_sum]
  rw [Finset.sum_comm (s := Finset.univ)]
  exact Finset.sum_congr rfl fun i _ => h i w

/-- List sums retain multiplicities under expansion. -/
private theorem expands_list {α : Type} (l : List α) {f : (Fin n → F) → α → F}
    (h : ∀ i, Expands (fun w => f w i)) : Expands (fun w => (l.map (f w)).sum) := by
  intro w
  simp only [← List.sum_map_mul_left, sum_list_swap]
  exact congrArg List.sum (List.map_congr_left fun i _ => h i w)

end Expansion

variable (s : LeafSources) (d : s.bundle.Data)

/-- Unplaced coordinates contribute zero and placed ones select a single unit weight. -/
private theorem expands_slot (slot i : ℕ) : Expands (fun w => s.slotWeight w slot i) := by
  intro w
  unfold LeafSources.slotWeight
  cases s.layout.bitPosition slot i with
  | none => simp
  | some j =>
    unfold pointAt
    by_cases hj : j < 2 ^ s.layout.logBits
    · simp only [hj, ↓reduceDIte, ← Fin.ext_iff (a := (⟨j, hj⟩ : Fin _))]
      simp
    · simp [hj]

/-- The public dummy term is linear in the logical weight. -/
private theorem expands_constant : Expands s.constant := by
  unfold LeafSources.constant
  apply expands_sum
  intro slot
  cases s.layout.slotRecord slot with
  | none => exact expands_zero
  | some pair =>
    rcases pair with ⟨op, r⟩
    by_cases hr : r < s.layout.counts op
    · simp only [hr, ↓reduceIte]; exact expands_zero
    · simp only [hr, ↓reduceIte]
      exact expands_sum _ fun i => expands_mul _ (expands_slot s slot i)

/-- All occurrences of a primitive coordinate contribute linearly. -/
private theorem expands_source (p : PieceClass) (r b : ℕ) :
    Expands (fun w => s.sourceWeight w p r b) := by
  unfold LeafSources.sourceWeight
  by_cases hr : r < s.layout.counts p.opcode
  · simp only [hr, ↓reduceIte]
    apply expands_sum
    intro slot
    by_cases hs : s.layout.slotRecord slot = some (p.opcode, r)
    · simp only [hs, ↓reduceIte]
      apply expands_list
      intro e
      apply expands_list
      intro c
      by_cases he : c = (p.source, b)
      · simp only [he, ↓reduceIte]; exact expands_slot s slot e.2
      · simp only [he, ↓reduceIte]; exact expands_zero
    · simp only [hs, ↓reduceIte]; exact expands_zero
  · simp only [hr, ↓reduceIte]; exact expands_zero

/-- The value at one class with its weight compiled from the given vector. -/
def contribution (a : AdvicePlacement s) (k : Fin s.classes.length)
    (w : Fin (2 ^ s.layout.logBits) → F) : F :=
  let p := s.classes.get k
  if p.source = .word .advice then
    a.endpointValue ⟨k, s.sourceWeight w p, s.honestSplit d w k⟩ d
  else s.honestSplit d w k

/-- Both the tiled endpoint and the ordinary local sum expand on unit weights. -/
private theorem expands_contribution (a : AdvicePlacement s) (k : Fin s.classes.length) :
    Expands (contribution s d a k) := by
  unfold contribution
  dsimp only
  by_cases ha : (s.classes.get k).source = .word .advice
  · simp only [ha, ↓reduceIte, endpointValue, Bridge.virtualClaim, OriginalClaim.endpointWeight,
      OriginalClaim.onTiles, OriginalClaim.piece]
    apply expands_sum
    intro r
    apply expands_sum
    intro b
    apply expands_mul
    apply expands_list
    intro t
    by_cases ht : t.opcode = (s.classes.get k).opcode ∧ t.offset ≤ r.val ∧
        r.val < t.offset + 2 ^ t.logSize
    · simp only [ht, true_and, ↓reduceIte]; exact expands_source s _ _ _
    · simp only [ht, ↓reduceIte]; exact expands_zero
  · simp only [ha, ↓reduceIte, LeafSources.honestSplit, LeafSources.sourceSum]
    exact expands_sum _ fun r => expands_sum _ fun b => expands_mul _ (expands_source s _ r b)

/-- The physical compiler is determined by its values on unit weights. -/
theorem physical_total (a : AdvicePlacement s) (w : Fin (2 ^ s.layout.logBits) → F) :
    ∑ k, contribution s d a k w =
      (∑ i, w i * a.logicalEntry d i) + s.constant w := by
  have h := expands_sum Finset.univ (f := fun v k => contribution s d a k v)
    (expands_contribution s d a) w
  dsimp only at h
  rw [h, expands_constant s w]
  unfold logicalEntry
  simp only [mul_add, Finset.sum_add_distrib, Finset.mul_sum]
  rw [add_comm, ← add_assoc, BF128Ghash.add_self_cancel, zero_add]
  rfl

/-- Split values themselves do not enter the physical functional. -/
theorem physical_piece (a : AdvicePlacement s) {sch : ExponentSchedule s.system.logBits}
    (c : ExponentClaims s sch) (k : Fin s.classes.length) :
    a.sourceValue (c.boundPiece k) d = contribution s d a k c.weight := by
  unfold sourceValue contribution
  rw [tensor_endpoint]
  rfl

/-- On projected records each advice piece contributes its honest split value. -/
theorem projected_piece (a : AdvicePlacement s) (hp : a.ProjectsAdvice d) (k : Fin s.classes.length)
    (w : Fin (2 ^ s.layout.logBits) → F) :
    contribution s d a k w = s.honestSplit d w k := by
  unfold contribution
  dsimp only
  split
  · rename_i ha
    apply endpoint_on_support _ _ _ a.admitted
    intro t ht he r b hl hu hw
    dsimp only [OriginalClaim.piece] at he hw ⊢
    have hb : b.val < (s.classes.get k).opcode.width :=
      lt_of_not_ge fun h => hw (source_weight_zero s w _ _ _ h)
    have hb' : b.val < t.opcode.width := by rwa [he]
    have hoff : r.val - t.offset < 2 ^ t.logSize := by omega
    have hv := hp t ht _ hoff b hb'
    dsimp only at hv
    rw [Nat.add_sub_of_le hl, he] at hv
    simp only [AdvicePlacement.read, hb, ↓reduceIte, PieceClass.read, ha, MRecord.word, hv]
    rfl
  · rfl

/-- On projected records, a logical unit weight recovers precisely one Boolean entry. -/
theorem projected_entry (a : AdvicePlacement s) (hp : a.ProjectsAdvice d)
    (i : Fin (2 ^ s.layout.logBits)) :
    a.logicalEntry d i = bitValue (s.bitsOf d i) := by
  let w := fun j : Fin (2 ^ s.layout.logBits) => if j.val = i.val then (1 : F) else 0
  change s.constant w + (∑ k, contribution s d a k w) = _
  simp_rw [projected_piece s d a hp]
  rw [split_total, add_left_comm, BF128Ghash.add_self_cancel, add_zero]
  rw [Finset.sum_eq_single i]
  · simp [w]
  · intro j _ hj
    simp [w, show j.val ≠ i.val from fun he => hj (Fin.ext he)]
  · simp

end BinaryJoltQed.Piop.Integer
