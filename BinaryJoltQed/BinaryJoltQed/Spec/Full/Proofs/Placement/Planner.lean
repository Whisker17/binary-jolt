import BinaryJoltQed.Spec.Full.Proofs.Placement
import BinaryJoltQed.Spec.Full.Defs.Placement.Epoch1

/-!
# The epoch-1 planner placement of a binary family

Each planner tile has the width its exponent names, and reading the tiles in order, skipping the
empty cells, gives every stored word and affine pointer column exactly once and in order. The
retained placement has its own facts in `Spec/Full/Proofs/Placement/Epoch1.lean`.

## Main results

* `plannerSources_length`: the tile widths.
* `plannerSources_kept`: the stored columns in the tiles.
-/

namespace BinaryJoltQed.Full.Epoch1

/-- When the tile widths sum to the input length, every cut is full and the cuts
concatenate to the input. -/
private theorem cutTiles_exact {α : Type} (items : List α) (exponents : List ℕ)
    (size : items.length = (exponents.map (2 ^ ·)).sum) :
    (cutTiles items exponents).map List.length = exponents.map (2 ^ ·) ∧
      (cutTiles items exponents).flatten = items := by
  induction exponents generalizing items with
  | nil =>
    have empty := List.eq_nil_of_length_eq_zero size
    subst items
    exact ⟨rfl, rfl⟩
  | cons e es ih =>
    rw [List.map_cons, List.sum_cons] at size
    obtain ⟨lengths, flat⟩ := ih (items.drop (2 ^ e)) (by
      rw [List.length_drop, size, Nat.add_sub_cancel_left])
    rw [cutTiles, List.map_cons, List.length_take, size, min_eq_left (Nat.le_add_right _ _),
      lengths, List.flatten_cons, flat, List.take_append_drop]
    exact ⟨rfl, rfl⟩

/-- The compact tiles have one cell per stored column. -/
private theorem compact_size (bits count : ℕ) :
    ((plannerKept bits count).map some).length =
      ((plannerTiles bits count .compact).map (2 ^ ·)).sum := by
  simp [plannerKept, plannerTiles, capacitySpans_sum]

/-- Each planner tile has `2^e` cells for its exponent `e`. -/
theorem plannerSources_length (bits count : ℕ) (mode : PlannerMode) :
    (plannerSources bits count mode).map List.length =
      (plannerTiles bits count mode).map (2 ^ ·) := by
  cases mode with
  | natural =>
    simp only [plannerSources, plannerTiles, List.map_cons, List.map_map, Function.comp_def,
      List.length_cons, List.length_map, List.length_range]
    refine congrArg (List.cons 64) ?_
    change (affineColumns bits count).zipIdx.map (Nat.succ ∘ Prod.fst) = _
    rw [← List.map_map, List.zipIdx_map_fst, affineColumns, List.map_map]
    exact List.map_congr_left fun w _ => Nat.sub_add_cancel (Nat.two_pow_pos w)
  | compact => exact (cutTiles_exact _ _ (compact_size bits count)).1

/-- Offsetting each digit by the sum of the preceding sizes gives one consecutive range. -/
private theorem digitRanges {α : Type} (sizes : List ℕ) (f : ℕ → α) :
    (sizes.zipIdx.map fun digit =>
      (List.range digit.1).map fun i => f ((sizes.take digit.2).sum + i)).flatten =
      (List.range sizes.sum).map f := by
  induction sizes generalizing f with
  | nil => rfl
  | cons n ns ih =>
    simp only [List.zipIdx_cons, List.zipIdx_succ, List.map_cons, List.map_map,
      Function.comp_def, List.take_zero, List.sum_nil, Nat.zero_add, List.take_succ_cons,
      List.sum_cons, Nat.add_assoc, List.flatten_cons]
    rw [List.range_add, List.map_append, List.map_map]
    exact congrArg ((List.range n).map f ++ ·) (ih fun i => f (n + i))

/-- The nonempty cells of the planner tiles, in order, are the stored columns. -/
theorem plannerSources_kept (bits count : ℕ) (mode : PlannerMode) :
    (plannerSources bits count mode).flatten.filterMap id = plannerKept bits count := by
  cases mode with
  | natural =>
    rw [plannerSources, plannerKept, List.filterMap_flatten, List.map_cons, List.flatten_cons,
      List.map_map]
    simp only [Function.comp_def, List.filterMap_cons, id_eq, List.filterMap_map,
      List.filterMap_eq_map']
    exact congrArg ((List.range 64).map (0, ·) ++ ·)
      (digitRanges (affineColumns bits count) (1, ·))
  | compact =>
    rw [plannerSources, (cutTiles_exact _ _ (compact_size bits count)).2]
    simp

end BinaryJoltQed.Full.Epoch1
