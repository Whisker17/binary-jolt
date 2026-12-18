import BinaryJoltQed.Piop.Integer.Defs.Protocol

/-! # Boolean tails of the two integer Sum-checks

The remaining Boolean sum splits into the two endpoints of the next round, with arbitrary
per-coordinate weights. The same identity works for both integer Sum-checks.
-/

namespace BinaryJoltQed.Piop.Integer.Front

open Finset

variable {R : Type} [CommRing R] {n j : ℕ}

/-- Boolean coordinates in the same bit order as the tables. -/
def vertex (a : Fin (2 ^ n)) : Fin n → R :=
  fun k => if a.val.testBit k then 1 else 0

/-- Boolean evaluation selects exactly the indexed table entry. -/
theorem at_vertex (a : Fin (2 ^ n)) (f : Fin (2 ^ n) → R) :
    multilinearAt (vertex a) f = f a := by
  unfold multilinearAt
  rw [sum_eq_single a]
  · have one : cubeWeight (vertex a : Fin n → R) a = 1 := by
      apply prod_eq_one
      intro k _
      by_cases h : a.val.testBit k <;> simp [vertex, h]
    rw [one, one_mul]
  · intro b _ hba
    have diff : ∃ k : Fin n, b.val.testBit k ≠ a.val.testBit k := by
      by_contra! same
      apply hba
      apply Fin.ext
      apply Nat.eq_of_testBit_eq
      intro k
      by_cases h : k < n
      · exact same ⟨k, h⟩
      · have le := Nat.pow_le_pow_right (by decide : 0 < 2) (le_of_not_gt h)
        rw [Nat.testBit_eq_false_of_lt (b.isLt.trans_le le),
          Nat.testBit_eq_false_of_lt (a.isLt.trans_le le)]
    obtain ⟨k, hk⟩ := diff
    have zero : cubeWeight (vertex a : Fin n → R) b = 0 := by
      apply prod_eq_zero (mem_univ k)
      cases hb : b.val.testBit k <;> cases ha : a.val.testBit k <;> simp_all [vertex]
    rw [zero, zero_mul]
  · simp

/-- Interpolation in one free coordinate of the equality-weight expansion. -/
theorem at_affine (x : R → Fin n → R) (k : Fin n)
    (free : ∀ t, x t k = t) (fixed : ∀ t i, i ≠ k → x t i = x 0 i)
    (f : Fin (2 ^ n) → R) (t : R) :
    multilinearAt (x t) f = multilinearAt (x 0) f +
      (multilinearAt (x 1) f - multilinearAt (x 0) f) * t := by
  simp only [multilinearAt, ← sum_sub_distrib, sum_mul, ← sum_add_distrib]
  refine sum_congr rfl fun a _ => ?_
  let rest := ∏ i ∈ univ.erase k, if a.val.testBit i then x 0 i else 1 - x 0 i
  have factor (u : R) : cubeWeight (x u) a = (if a.val.testBit k then u else 1 - u) * rest := by
    unfold cubeWeight
    rw [← mul_prod_erase _ _ (mem_univ k), free]
    congr 1
    exact prod_congr rfl fun i hi => by rw [fixed u i (mem_erase.mp hi).1]
  simp only [factor]
  split <;> ring

/-- A table is affine at every round point. -/
theorem round_affine (i : Fin n) (r : Fin i → R) (a : ℕ) (f : Fin (2 ^ n) → R) (t : R) :
    multilinearAt (roundPoint r t a) f = multilinearAt (roundPoint r 0 a) f +
      (multilinearAt (roundPoint r 1 a) f - multilinearAt (roundPoint r 0 a) f) * t := by
  apply at_affine (fun z => roundPoint r z a) i
  · simp [roundPoint]
  · intro u l h
    simp [roundPoint, show l.val ≠ i.val from fun e => h (Fin.ext e)]

/-- Representatives of tails after binding the first `j` coordinates. -/
def tails (n j : ℕ) : Finset (Fin (2 ^ n)) :=
  univ.filter fun a => ∀ k : Fin n, k.val < j → a.val.testBit k = false

/-- Flip just the first remaining bit. -/
private def flip (i : Fin n) (a : Fin (2 ^ n)) : Fin (2 ^ n) :=
  ⟨a.val ^^^ 2 ^ i.val, Nat.xor_lt_two_pow a.isLt
    (Nat.pow_lt_pow_right (by decide) i.isLt)⟩

/-- Flipping the same bit twice restores the tail. -/
private theorem flip_flip (i : Fin n) (a : Fin (2 ^ n)) : flip i (flip i a) = a := by
  apply Fin.ext
  simp [flip]

/-- Split a sum over tails into its two endpoint sums. -/
private theorem split_tails (i : Fin n) (f : Fin (2 ^ n) → R) :
    ∑ a ∈ tails n i, f a = (∑ a ∈ tailIndices n i, f a) +
      ∑ a ∈ tailIndices n i, f (flip i a) := by
  have keep (a : Fin (2 ^ n)) : flip i a ∈ tails n i ↔ a ∈ tails n i := by
    simp only [tails, mem_filter, mem_univ, true_and]
    constructor <;> intro h k hk <;>
      simpa [flip, Nat.testBit_two_pow_of_ne hk.ne'] using h k hk
  have low : tailIndices n i = (tails n i).filter (fun a => a.val.testBit i = false) := by
    ext a
    simp only [tails, tailIndices, mem_filter, mem_univ, true_and]
    refine ⟨fun h => ⟨fun k hk => h k hk.le, h i le_rfl⟩, ?_⟩
    rintro ⟨h, hi⟩ k hk
    rcases hk.eq_or_lt with he | hl
    · exact Fin.ext he ▸ hi
    exact h k hl
  rw [low, ← sum_filter_add_sum_filter_not (tails n i) (fun a => a.val.testBit i = false) f]
  congr 1
  symm
  apply sum_bij' (fun a _ => flip i a) (fun a _ => flip i a)
  · intro a ha
    obtain ⟨ht, hb⟩ := mem_filter.mp ha
    exact mem_filter.mpr ⟨(keep a).mpr ht, by simp [flip, hb, Nat.testBit_two_pow_self]⟩
  · intro a ha
    obtain ⟨ht, hb⟩ := mem_filter.mp ha
    exact mem_filter.mpr ⟨(keep a).mpr ht, by simp [flip, hb, Nat.testBit_two_pow_self]⟩
  · exact fun a _ => flip_flip i a
  · exact fun a _ => flip_flip i a
  · exact fun _ _ => rfl

/-- Weighted sum over the remaining cube, with arbitrary per-bit weights. -/
def remaining (w : Fin n → Bool → R) (f : (Fin n → R) → R) (r : Fin j → R) : R :=
  ∑ a ∈ tails n j, (∏ k : Fin n, if j ≤ k.val then w k (a.val.testBit k) else 1) *
    f (roundPoint r (if a.val.testBit j then 1 else 0) a)

/-- Before the first challenge the whole cube remains. -/
theorem start (w : Fin n → Bool → R) (f : (Fin n → R) → R) (r : Fin 0 → R) :
    remaining w f r = ∑ a : Fin (2 ^ n), (∏ k : Fin n, w k (a.val.testBit k)) *
      f (vertex a) := by
  simp only [remaining, tails, Nat.not_lt_zero, IsEmpty.forall_iff, implies_true, filter_true,
    Nat.zero_le, ↓reduceIte]
  refine sum_congr rfl fun a _ => ?_
  have he : roundPoint r (if a.val.testBit 0 then 1 else 0) a = (vertex a : Fin n → R) := by
    funext k
    by_cases h : k.val = 0 <;> simp [vertex, roundPoint, h]
  rw [he]

/-- At the end the only representative is zero and every coordinate is bound. -/
theorem finish (w : Fin n → Bool → R) (f : (Fin n → R) → R) (r : Fin n → R) :
    remaining w f r = f r := by
  have last : tails n n = {⟨0, by positivity⟩} := by
    ext a
    simp only [tails, mem_filter, mem_univ, true_and, mem_singleton]
    refine ⟨fun h => ?_, by rintro rfl; simp⟩
    apply Fin.ext
    apply Nat.eq_of_testBit_eq
    intro k
    by_cases hk : k < n
    · simpa using h ⟨k, hk⟩ hk
    · simp [Nat.testBit_eq_false_of_lt (a.isLt.trans_le
        (Nat.pow_le_pow_right (by decide) (le_of_not_gt hk)))]
  simp [remaining, last, not_le_of_gt]
  congr 1
  funext k
  simp [roundPoint, k.isLt]

/-- Appending one challenge evaluates the tail polynomial at that challenge. -/
theorem step (i : Fin n) (w : Fin n → Bool → R) (f : (Fin n → R) → R)
    (r : Fin i → R) (t : R) :
    remaining w f (Fin.snoc r t) =
      ∑ a ∈ tailIndices n i, (∏ k : Fin n, if i.val < k.val then w k (a.val.testBit k) else 1) *
        f (roundPoint r t a) := by
  have he : tails n (i.val + 1) = tailIndices n i := by simp [tails, tailIndices]
  unfold remaining
  rw [he]
  refine sum_congr rfl fun a _ => ?_
  congr 2
  funext k
  by_cases h : k.val < i.val
  · simp [roundPoint, h, show k.val < i.val + 1 by omega]
    exact Fin.snoc_castSucc (α := fun _ => R) t r ⟨_, h⟩
  by_cases e : k.val = i.val
  · obtain rfl := Fin.ext e
    simp [roundPoint]
    exact Fin.snoc_last (α := fun _ => R) t r
  simp only [roundPoint, h, e, show ¬ k.val < i.val + 1 by omega, ↓reduceDIte, ↓reduceIte]
  split <;> simp_all

/-- The old claim is the weighted sum of the two endpoints of the next one. -/
theorem endpoints (i : Fin n) (w : Fin n → Bool → R) (f : (Fin n → R) → R)
    (r : Fin i → R) :
    remaining w f r = w i false * remaining w f (Fin.snoc r 0) +
      w i true * remaining w f (Fin.snoc r 1) := by
  rw [step i, step i, remaining, split_tails i, mul_sum, mul_sum]
  have factor (a : Fin (2 ^ n)) :
      (∏ k : Fin n, if i.val ≤ k.val then w k (a.val.testBit k) else 1) =
      w i (a.val.testBit i) * ∏ k : Fin n, if i.val < k.val then w k (a.val.testBit k) else 1 := by
    rw [← mul_prod_erase _ _ (mem_univ i), ← mul_prod_erase _ (fun k : Fin n =>
      if i.val < k.val then w k (a.val.testBit k) else 1) (mem_univ i)]
    simp only [le_refl, lt_self_iff_false, ↓reduceIte, one_mul]
    congr 1
    apply prod_congr rfl
    intro k hk
    have ne : k.val ≠ i.val := fun h => (mem_erase.mp hk).1 (Fin.ext h)
    split_ifs <;> first | rfl | omega
  congr 1
  · refine sum_congr rfl fun a ha => ?_
    have hb := (mem_filter.mp ha).2 i le_rfl
    rw [factor, hb, mul_assoc]
    rfl
  · refine sum_congr rfl fun a ha => ?_
    have hb := (mem_filter.mp ha).2 i le_rfl
    have he (k : Fin n) (hk : i.val < k.val) :
        (flip i a).val.testBit k = a.val.testBit k := by
      simp [flip, Nat.testBit_two_pow_of_ne hk.ne]
    have hi : (flip i a).val.testBit i = true := by simp [flip, hb, Nat.testBit_two_pow_self]
    rw [factor, hi, mul_assoc]
    simp only [↓reduceIte]
    congr 2
    · apply prod_congr rfl
      intro k _
      split <;> simp_all only
    · congr 1
      funext k
      unfold roundPoint
      split <;> [rfl; split <;> [rfl; rw [he k (by omega)]]]

end BinaryJoltQed.Piop.Integer.Front
