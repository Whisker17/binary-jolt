import BinaryJoltQed.Spec.Proofs.Blocks

/-!
# Aligned free rectangles, splitting and growth

The initial spare rectangles avoid the native columns, and splitting or growing the
available space preserves alignment.
-/

namespace BinaryJoltQed.Spec.Packing

open Protocol

/-- The sheet positions available to the allocator exclude the native prefix. -/
def Available (t used rows : ℕ) (r : Rect) :=
  r.Inside rows ∧ (used ≤ r.column ∨ 2 ^ t ≤ r.row)

/-- Free and already assigned rectangles form one disjoint collection. -/
def Packed (t used rows : ℕ) (rs : List Rect) :=
  (∀ r ∈ rs, Available t used rows r) ∧ rs.Pairwise Rect.Disjoint

variable {t used rows : ℕ} {rs : List Rect}

/-- Disjointness is symmetric because either interval can precede the other. -/
theorem disjointSymm {x y : Rect} (h : x.Disjoint y) : y.Disjoint x := by
  unfold Rect.Disjoint at *
  tauto

/-- Reordering rectangles preserves the packing invariant. -/
theorem Packed.perm {ss : List Rect} (ok : Packed t used rows rs) (order : rs.Perm ss) :
    Packed t used rows ss :=
  ⟨fun _ hr => ok.1 _ (order.mem_iff.mpr hr), ok.2.perm order disjointSymm⟩

/-- A smaller power of two divides every multiple of a larger one. -/
private theorem aligned {a n m : ℕ} (h : a % 2 ^ n = 0) (le : m ≤ n) : a % 2 ^ m = 0 :=
  Nat.mod_eq_zero_of_dvd ((pow_dvd_pow 2 le).trans (Nat.dvd_of_mod_eq_zero h))

/-- Doubling a smaller dyadic interval still fits the containing length. -/
private theorem twice {i j : ℕ} (lt : i < j) : 2 ^ i + 2 ^ i ≤ (2 : ℕ) ^ j := by
  rw [← Nat.mul_two, ← pow_succ]
  exact Nat.pow_le_pow_right (by decide) lt

/-- Exponents of the leftover strips lie between the cut and the old endpoint. -/
private theorem strip {a b i : ℕ} (h : i ∈ List.range' a (b - a)) : a ≤ i ∧ i < b := by
  obtain ⟨_, _, rfl⟩ := List.mem_range'.mp h
  omega

/-- Removing a top-left block leaves aligned, mutually disjoint strips inside the old block. -/
theorem carve {r : Rect} (ok : Packed t used rows (r :: rs)) {w h : ℕ}
    (width : w ≤ r.logColumns) (height : h ≤ r.logRows) :
    Packed t used rows ({r with logColumns := w, logRows := h} :: (r.remainders w h ++ rs)) := by
  obtain ⟨⟨root, tail⟩, outside, disjoint⟩ := by
    simpa only [Packed, List.forall_mem_cons, List.pairwise_cons] using ok
  obtain ⟨⟨wc, ac, ar, ec, er⟩, reserved⟩ := root
  have ew := Nat.pow_le_pow_right (by decide : 0 < 2) width
  have eh := Nat.pow_le_pow_right (by decide : 0 < 2) height
  have cross {x : Rect} (left : r.column ≤ x.column) (top : r.row ≤ x.row)
      (right : x.column + 2 ^ x.logColumns ≤ r.column + 2 ^ r.logColumns)
      (bottom : x.row + 2 ^ x.logRows ≤ r.row + 2 ^ r.logRows) :
      ∀ y ∈ rs, x.Disjoint y := by
    intro y hy
    have := outside y hy
    unfold Rect.Disjoint at *
    omega
  let below := fun i => {r with row := r.row + 2 ^ i, logRows := i}
  let side := fun i => {r with column := r.column + 2 ^ i, logColumns := i, logRows := h}
  have belowPairs : ((List.range' h (r.logRows - h)).map below).Pairwise Rect.Disjoint := by
    apply List.pairwise_map.mpr
    apply (List.pairwise_lt_range' 1).imp
    intro i j lt
    exact Or.inr (Or.inr (Or.inl (by dsimp [below]; have := twice lt; omega)))
  have sidePairs : ((List.range' w (r.logColumns - w)).map side).Pairwise Rect.Disjoint := by
    apply List.pairwise_map.mpr
    apply (List.pairwise_lt_range' 1).imp
    intro i j lt
    exact Or.inl (by dsimp [side]; have := twice lt; omega)
  refine ⟨?_, List.pairwise_cons.mpr ⟨?_, ?_⟩⟩
  · simp only [List.forall_mem_cons, Rect.remainders, List.forall_mem_append, List.forall_mem_map]
    refine ⟨⟨⟨width.trans wc, aligned ac width, aligned ar height, by dsimp; omega,
      by dsimp; omega⟩, reserved⟩, ⟨?_, ?_⟩, tail⟩
    · intro i hi
      have lt := (strip hi).2
      have := twice lt
      have pos := Nat.two_pow_pos i
      exact ⟨⟨wc, ac, by simp [aligned ar lt.le], ec, by dsimp; omega⟩,
        by dsimp; omega⟩
    · intro i hi
      have lt := (strip hi).2
      have := twice lt
      have pos := Nat.two_pow_pos i
      exact ⟨⟨lt.le.trans wc, by simp [aligned ac lt.le], aligned ar height,
        by dsimp; omega, by dsimp; omega⟩, by dsimp; omega⟩
  · simp only [Rect.remainders, List.forall_mem_append, List.forall_mem_map]
    refine ⟨⟨?_, ?_⟩, cross le_rfl le_rfl (Nat.add_le_add_left ew _) (Nat.add_le_add_left eh _)⟩
    · intro i hi
      exact Or.inr (Or.inr (Or.inl (Nat.add_le_add_left
        (Nat.pow_le_pow_right (by decide) (strip hi).1) _)))
    · intro i hi
      exact Or.inl (Nat.add_le_add_left (Nat.pow_le_pow_right (by decide) (strip hi).1) _)
  · rw [Rect.remainders, List.pairwise_append, List.pairwise_append]
    refine ⟨⟨belowPairs, sidePairs, ?_⟩, disjoint, ?_⟩
    · simp only [List.forall_mem_map]
      intro i hi j _
      exact Or.inr (Or.inr (Or.inr (Nat.add_le_add_left
        (Nat.pow_le_pow_right (by decide) (strip hi).1) _)))
    · simp only [List.forall_mem_append, List.forall_mem_map]
      constructor <;> intro i hi <;> have := twice (strip hi).2 <;>
        have pos := Nat.two_pow_pos i <;>
        apply cross <;> dsimp <;> omega

/-- The new sheet at height k starts immediately after the previous sheets. -/
def sheet (k : ℕ) : Rect := ⟨0, 2 ^ k, 8, k⟩

/-- Growth preserves old rectangles and all skipped sheets as disjoint free blocks. -/
theorem grow (ok : Packed t used rows rs) (low : t ≤ rows) {k : ℕ} (high : rows ≤ k) :
    Packed t used (k + 1) (sheet k :: ((List.range' rows (k - rows)).map sheet ++ rs)) := by
  have fits (i : ℕ) (a : rows ≤ i) (b : i ≤ k) : Available t used (k + 1) (sheet i) := by
    refine ⟨⟨le_rfl, rfl, Nat.mod_self _, by change 0 + 2 ^ 8 ≤ Layout.width; decide, twice (Nat.lt_succ_of_le b)⟩,
      Or.inr (Nat.pow_le_pow_right (by decide) (low.trans a))⟩
  have apart (i : ℕ) (a : rows ≤ i) (r : Rect) (hr : r ∈ rs) : (sheet i).Disjoint r :=
    Or.inr (Or.inr (Or.inr ((ok.1 r hr).1.2.2.2.2.trans (Nat.pow_le_pow_right (by decide) a))))
  simp only [Packed, List.forall_mem_cons, List.forall_mem_append, List.forall_mem_map,
    List.pairwise_cons, List.pairwise_append, List.pairwise_map]
  refine ⟨⟨fits _ high le_rfl, fun i hi => fits i (strip hi).1 (strip hi).2.le, ?_⟩,
    ⟨?_, apart k high⟩, ?_, ok.2, fun i hi => apart i (strip hi).1⟩
  · intro r hr
    obtain ⟨⟨w, c, a, e, b⟩, reserved⟩ := ok.1 r hr
    exact ⟨⟨w, c, a, e, b.trans (Nat.pow_le_pow_right (by decide) (by omega))⟩, reserved⟩
  · exact fun i hi => Or.inr (Or.inr (Or.inr (twice (strip hi).2)))
  · exact (List.pairwise_lt_range' 1).imp fun lt => Or.inr (Or.inr (Or.inl (twice lt)))

/-- Summing the set-bit weights recovers the original size. -/
theorem dyadicSum (n : ℕ) : ((dyadicSpans n).map (2 ^ ·)).sum = n := by
  simpa only [List.length_flatMap, List.length_map, List.length_range]
    using congrArg List.length (spanIndices n)

/-- Processing widths in descending order places the next block at a multiple of its width. -/
private theorem spareFold (xs : List ℕ) (sorted : xs.Pairwise (· > ·)) (free : List Rect)
    (start : ℕ) (head : (free.head?.map Rect.column).getD Layout.width = start)
    (right : ∀ r ∈ free, start ≤ r.column) (ok : Packed t used t free)
    (room : used + (xs.map (2 ^ ·)).sum ≤ start) (limit : start ≤ Layout.width)
    (align : ∀ i ∈ xs, start % 2 ^ i = 0) :
    Packed t used t (xs.foldl (fun free w =>
      let endCol := (free.head?.map Rect.column).getD Layout.width
      ⟨endCol - 2 ^ w, 0, w, t⟩ :: free) free) := by
  induction xs generalizing free start with
  | nil => exact ok
  | cons w xs ih =>
    rw [List.foldl_cons, head]
    rw [List.map_cons, List.sum_cons] at room
    obtain ⟨lt, tail⟩ := List.pairwise_cons.mp sorted
    have div := Nat.dvd_of_mod_eq_zero (align w List.mem_cons_self)
    have width : w ≤ 8 := (Nat.pow_le_pow_iff_right (by decide : 1 < 2)).mp
      (show 2 ^ w ≤ Layout.width by omega)
    have cut : (start - 2 ^ w) % 2 ^ w = 0 := Nat.mod_eq_zero_of_dvd (Nat.dvd_sub div (dvd_refl _))
    refine ih tail _ (start - 2 ^ w) rfl ?_ ?_ (by omega) (by omega)
      (fun i hi => aligned cut (lt i hi).le)
    · exact List.forall_mem_cons.mpr ⟨le_rfl, fun r hr => (Nat.sub_le _ _).trans (right _ hr)⟩
    · refine ⟨List.forall_mem_cons.mpr ⟨⟨⟨width, cut, by simp, by dsimp; omega,
        by simp⟩, Or.inl (by dsimp; omega)⟩, ok.1⟩, List.pairwise_cons.mpr ⟨?_, ok.2⟩⟩
      intro r hr
      exact Or.inl (by dsimp; have := right r hr; omega)

/-- The initial spare rectangles are aligned and avoid the native columns. -/
theorem spare (t : ℕ) (fits : used ≤ Layout.width) : Packed t used t (spareRectangles t used) := by
  have sorted : (dyadicSpans (Layout.width - used)).Pairwise (· > ·) := by
    rw [dyadicSpans, List.pairwise_reverse]
    exact List.pairwise_lt_range.filter _
  refine spareFold _ sorted [] Layout.width rfl (by simp) (by simp [Packed])
    (by rw [dyadicSum]; omega) le_rfl ?_
  intro i hi
  have le : 2 ^ i ≤ Layout.width := by
    have h : 2 ^ i ≤ ((dyadicSpans (Layout.width - used)).map (2 ^ ·)).sum :=
      List.single_le_sum (fun _ _ => Nat.zero_le _) _ (List.mem_map_of_mem hi)
    rw [dyadicSum] at h
    omega
  exact aligned (show Layout.width % 2 ^ 8 = 0 by decide)
    ((Nat.pow_le_pow_iff_right (by decide : 1 < 2)).mp le)

end BinaryJoltQed.Spec.Packing
