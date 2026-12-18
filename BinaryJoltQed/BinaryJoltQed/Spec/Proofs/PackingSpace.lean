import BinaryJoltQed.Spec.Proofs.Rectangles

/-!
# Space for the largest-first allocation

At the last allowed doubling there are sixteen new sheets. Every remaining segment
fits in the new block. Cutting out a segment leaves strips at least as large as
that segment, so their entire area remains usable by every later request.
-/

namespace BinaryJoltQed.Spec.Packing

open Verifier

/-- The best currently available rectangle, or none if the allocator must grow. -/
def best (s : Allocation) (size : ℕ) :=
  ((s.free.filter fun rect => size ≤ rect.logCells).mergeSort fun left right =>
    !(keyLt right.preference left.preference)).head?

/-- The parts of one successful cut, keeping the original segment index. -/
def cut (placed : List (ℕ × Rect)) (seg : ℕ × ℕ) (r : Rect) (free : List Rect) (rows : ℕ) :
    Allocation :=
  let width := min seg.2 r.logColumns
  let height := seg.2 - width
  let rect := {r with logColumns := width, logRows := height}
  ⟨rows, r.remainders width height ++ free, (seg.1, rect) :: placed⟩

/-- Split the allocator into the existing-space, growth and rejection cases. -/
theorem assign_eq (s : Allocation) (i size : ℕ) :
    s.assign (i, size) =
      match best s size with
      | some r => some (cut s.placed (i, size) r (s.free.erase r) s.logRows)
      | none =>
        let height := max s.logRows (size - 8)
        if height + 1 ≤ maxLogRows then
          some (cut s.placed (i, size) (sheet height)
            ((List.range' s.logRows (height - s.logRows)).map sheet ++ s.free) (height + 1))
        else none := by
  unfold Allocation.assign
  simp only [← best.eq_def, Option.bind_eq_bind]
  cases chosen : best s size with
  | some r => rfl
  | none => simp only [guard]; split <;> rfl

/-- The chosen rectangle belongs to the free list and has sufficient area. -/
theorem bestFits {s : Allocation} {size : ℕ} {r : Rect} (chosen : best s size = some r) :
    r ∈ s.free ∧ size ≤ r.logCells := by
  obtain ⟨mem, fits⟩ := List.mem_filter.mp (List.mem_mergeSort.mp (List.mem_of_head? chosen))
  exact ⟨mem, of_decide_eq_true fits⟩

/-- Sum the areas of all free rectangles large enough to hold a request. -/
private def usable (size : ℕ) (free : List Rect) :=
  (free.map fun r => if size ≤ r.logCells then 2 ^ r.logCells else 0).sum

/-- If no rectangle fits, the usable area is zero. -/
private theorem exhausted {s : Allocation} {size : ℕ} (empty : best s size = none) :
    usable size s.free = 0 := by
  have noneFit : ∀ r ∈ s.free, ¬ size ≤ r.logCells := by
    intro r mem fits
    unfold best at empty
    have h := List.head?_eq_none_iff.mp empty
    have inside : r ∈ ((s.free.filter fun x => size ≤ x.logCells).mergeSort fun l r =>
        !(keyLt r.preference l.preference)) :=
      List.mem_mergeSort.mpr (List.mem_filter.mpr ⟨mem, decide_eq_true fits⟩)
    rw [h] at inside
    contradiction
  unfold usable
  rw [List.map_congr_left (g := fun _ => (0 : ℕ)) (fun r hr => ite_eq_right (noneFit r hr))]
  simp

/-- The strips between two exponents have the difference of their dyadic areas. -/
private theorem stripArea (a b c : ℕ) (le : a ≤ b) :
    2 ^ (c + a) + ((List.range' a (b - a)).map fun i => 2 ^ (c + i)).sum = 2 ^ (c + b) := by
  induction b, le using Nat.le_induction with
  | base => simp
  | succ b le ih =>
    rw [show b + 1 - a = b - a + 1 by omega, List.range'_concat, List.map_append,
      List.sum_append, ← Nat.add_assoc, ih, List.map_singleton, List.sum_singleton]
    simp [Nat.add_sub_of_le le, ← Nat.add_assoc, pow_succ, Nat.mul_two]

/-- All the remainders of a cut still contribute to every smaller request. -/
private theorem cutArea {r : Rect} {w h size : ℕ} (wc : w ≤ r.logColumns) (hr : h ≤ r.logRows)
    (small : size ≤ w + h) :
    2 ^ (w + h) + usable size (r.remainders w h) = 2 ^ r.logCells := by
  have below := stripArea h r.logRows r.logColumns hr
  have side := stripArea w r.logColumns h wc
  unfold usable Rect.remainders
  rw [List.map_append, List.sum_append, List.map_map, List.map_map]
  have first := List.map_congr_left (l := List.range' h (r.logRows - h))
    (f := fun i => if size ≤ r.logColumns + i then 2 ^ (r.logColumns + i) else 0)
    (g := fun i => 2 ^ (r.logColumns + i)) (by
      intro i hi; obtain ⟨_, _, rfl⟩ := List.mem_range'.mp hi; rw [ite_eq_left (by omega)])
  have second := List.map_congr_left (l := List.range' w (r.logColumns - w))
    (f := fun i => if size ≤ i + h then 2 ^ (i + h) else 0)
    (g := fun i => 2 ^ (h + i)) (by
      intro i hi; obtain ⟨_, _, rfl⟩ := List.mem_range'.mp hi; rw [ite_eq_left (by omega), Nat.add_comm _ h])
  simp only [Function.comp_def, Rect.logCells]
  erw [first, second]
  rw [Nat.add_comm w h, Nat.add_comm _ (List.sum _), ← Nat.add_assoc, side, Nat.add_comm h]
  exact below

/-- The area requested by a list of indexed segments. -/
def demand (todo : List (ℕ × ℕ)) := (todo.map fun x => 2 ^ x.2).sum

/-- At the sheet limit each remaining size can still use enough free area for the whole tail. -/
private def Room (t : ℕ) (s : Allocation) (todo : List (ℕ × ℕ)) :=
  s.logRows ≤ t + 5 ∧ (s.logRows = t + 5 →
    ∀ seg ∈ todo, demand todo ≤ usable seg.2 s.free)

/-- Cutting an eligible rectangle spends exactly the current request's area. -/
private theorem roomCut {t : ℕ} {todo : List (ℕ × ℕ)} {i size rows : ℕ}
    {r : Rect} {free : List Rect} {placed : List (ℕ × Rect)}
    (room : Room t ⟨rows, r :: free, placed⟩ ((i, size) :: todo))
    (fits : size ≤ r.logCells) (sorted : ∀ x ∈ todo, x.2 ≤ size) :
    Room t (cut placed (i, size) r free rows) todo := by
  refine ⟨room.1, ?_⟩
  intro top seg mem
  let w := min size r.logColumns
  let h := size - w
  have eq : w + h = size := Nat.add_sub_of_le (min_le_left _ _)
  have small := sorted seg mem
  have height : h ≤ r.logRows := by unfold Rect.logCells at fits; unfold h w; omega
  have area := cutArea (min_le_right size r.logColumns) height (small.trans_eq eq.symm)
  rw [eq] at area
  have before := room.2 top seg (List.mem_cons_of_mem _ mem)
  change demand ((i, size) :: todo) ≤ usable seg.2 (r :: free) at before
  change demand todo ≤ usable seg.2 (r.remainders w h ++ free)
  simp only [demand, usable, List.map_cons, List.sum_cons, List.map_append, List.sum_append,
    w, small.trans fits, ↓reduceIte] at before area ⊢
  omega

/-- Largest-first packing needs at most five doublings for 4096 columns of segments. -/
theorem packingFits {t used : ℕ} {todo : List (ℕ × ℕ)} (limit : t ≤ 26)
    (sorted : todo.Pairwise fun x y => y.2 ≤ x.2)
    (budget : demand todo ≤ 2 ^ (8 + (t + 4))) :
    ∃ s, todo.foldlM Allocation.assign ⟨t, spareRectangles t used, []⟩ = some s ∧
      s.logRows ≤ t + 5 := by
  suffices ∀ initial, Room t initial todo →
      ∃ s, todo.foldlM Allocation.assign initial = some s ∧ s.logRows ≤ t + 5 from
    this _ ⟨by dsimp; omega, by dsimp; omega⟩
  induction todo with
  | nil => exact fun s h => ⟨s, rfl, h.1⟩
  | cons seg todo ih =>
    obtain ⟨i, size⟩ := seg
    intro s room
    obtain ⟨smaller, tail⟩ := List.pairwise_cons.mp sorted
    have cost : 2 ^ size + demand todo ≤ 2 ^ (8 + (t + 4)) := budget
    have next := ih tail ((Nat.le_add_left _ _).trans cost)
    rw [List.foldlM_cons, assign_eq]
    cases chosen : best s size with
    | some r =>
      obtain ⟨mem, fits⟩ := bestFits chosen
      apply next
      apply roomCut _ fits smaller
      refine ⟨room.1, fun top x hx => ?_⟩
      exact (room.2 top x hx).trans_eq (((List.perm_cons_erase mem).map _).sum_eq)
    | none =>
      have current := room.1
      have below : s.logRows < t + 5 := by
        by_contra! atTop
        have no := room.2 (le_antisymm current atTop) (i, size) List.mem_cons_self
        change 2 ^ size + demand todo ≤ usable size s.free at no
        rw [exhausted chosen] at no
        have := Nat.two_pow_pos size
        omega
      have sizeLe := (Nat.pow_le_pow_iff_right (by decide : 1 < 2)).mp
        ((Nat.le_add_right _ _).trans cost)
      let k := max s.logRows (size - 8)
      have height : k + 1 ≤ t + 5 := by unfold k; omega
      dsimp only
      rw [ite_eq_left (show k + 1 ≤ maxLogRows by unfold maxLogRows; omega)]
      apply next
      have fits : size ≤ (sheet k).logCells := by simp only [sheet, Rect.logCells, k]; omega
      apply roomCut _ fits smaller
      refine ⟨height, ?_⟩
      intro top x hx
      have le : x.2 ≤ size := by
        rcases List.mem_cons.mp hx with rfl | hx
        · exact le_rfl
        · exact smaller _ hx
      change k + 1 = t + 5 at top
      have area : (sheet k).logCells = 8 + (t + 4) := by simp only [sheet, Rect.logCells]; omega
      simp only [usable, List.map_cons, List.sum_cons, le.trans sizeLe, ↓reduceIte, area]
      exact budget.trans (Nat.le_add_right _ _)

end BinaryJoltQed.Spec.Packing
