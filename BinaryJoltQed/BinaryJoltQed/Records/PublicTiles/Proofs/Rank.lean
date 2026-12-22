import BinaryJoltQed.Records.PublicTiles.Rank

/-!
# The rank bijection of public tiles

The tiles translate the live records of all classes one to one onto the live prefix $[0, L)$ of
shared ranks. The search for a record's tile and the search for a rank's tile invert each other.
Ranks from $L$ on hold no record: those below the reservation are stored inactive, the rest are
the implicit suffix.

## Main results

* `Census.rank_isSome_iff`, `Census.unrank_isSome_iff`: the domains of the two searches.
* `Census.unrank_rank`, `Census.rank_unrank`: the searches invert each other.
* `Census.tiles_eq_nil_iff`: an empty family has no tile.
* `Census.region_eq_live_iff`: the live region is the domain of `unrank`.
-/

namespace BinaryJoltQed.Records.PublicTiles

variable {α : Type} [DecidableEq α] (c : Census α)

namespace Census

private theorem local_hit (a : α) (i : ℕ) (t : Tile α) :
    (t.classId == a && t.localStart ≤ i && i < t.localStart + 2 ^ t.logSize) = true ↔
      (a, i) ∈ t.records := by
  simp only [Bool.and_eq_true, beq_iff_eq, decide_eq_true_eq, Tile.records, List.mem_map,
    List.mem_range, Prod.mk.injEq]
  constructor
  · rintro ⟨⟨ha, lo⟩, hi⟩
    exact ⟨i - t.localStart, by omega, ha, by omega⟩
  · rintro ⟨j, hj, ha, eq⟩
    exact ⟨⟨ha, by omega⟩, by omega⟩

omit [DecidableEq α] in
private theorem global_hit (g : ℕ) (t : Tile α) :
    (t.offset ≤ g && g < t.offset + 2 ^ t.logSize) = true ↔ g ∈ t.ranks := by
  simp only [Bool.and_eq_true, decide_eq_true_eq, Tile.ranks, List.mem_map, List.mem_range]
  constructor
  · intro h
    exact ⟨g - t.offset, by omega, by omega⟩
  · rintro ⟨j, hj, eq⟩
    omega

omit [DecidableEq α] in
private theorem find_span_iff {β : Type} {f : Tile α → List β} {x : β}
    {p : Tile α → Bool} (nd : (c.tiles.flatMap f).Nodup)
    (hit : ∀ t, p t ↔ x ∈ f t) (t : Tile α) :
    c.tiles.find? p = some t ↔ t ∈ c.tiles ∧ p t := by
  constructor
  · exact fun h => ⟨List.mem_of_find?_eq_some h, List.find?_some h⟩
  · rintro ⟨ht, hp⟩
    exact find_unique ht hp fun u hu h =>
      unique_span nd hu ht ((hit u).mp h) ((hit t).mp hp)

private theorem rank_iff_unrank (a : α) (i g : ℕ) :
    c.rank a i = some g ↔ c.unrank g = some (a, i) := by
  have nd : (c.tiles.flatMap Tile.ranks).Nodup := by rw [c.cover]; exact List.nodup_range
  simp only [rank, localTile, unrank, globalTile, Option.map_eq_some_iff,
    c.find_span_iff c.records_nodup (local_hit a i), c.find_span_iff nd (global_hit g),
    Bool.and_eq_true, beq_iff_eq, decide_eq_true_eq, Prod.mk.injEq]
  apply exists_congr
  intro t
  constructor
  · rintro ⟨⟨ht, ⟨ha, lo⟩, hi⟩, eq⟩
    exact ⟨⟨ht, by omega, by omega⟩, ha, by omega⟩
  · rintro ⟨⟨ht, lo, hi⟩, ha, eq⟩
    exact ⟨⟨ht, ⟨ha, by omega⟩, by omega⟩, by omega⟩

/-- A record has a shared rank exactly when it is below its class's live count. -/
theorem rank_isSome_iff (a : α) (i : ℕ) : (c.rank a i).isSome ↔ i < c.count a := by
  simp only [rank, localTile, Option.isSome_map, List.find?_isSome, local_hit]
  rw [← List.mem_flatMap, c.records_perm.mem_iff]
  simp [c.complete]

/-- A shared rank names a record exactly when it is in the live prefix. -/
theorem unrank_isSome_iff (g : ℕ) : (c.unrank g).isSome ↔ g < c.live := by
  simp only [unrank, globalTile, Option.isSome_map, List.find?_isSome, global_hit]
  rw [← List.mem_flatMap, c.cover, List.mem_range]

/-- Every shared rank of a record is in the live prefix. -/
theorem rank_lt {a : α} {i g : ℕ} (h : c.rank a i = some g) : g < c.live := by
  exact (c.unrank_isSome_iff g).mp (Option.isSome_iff_exists.mpr
    ⟨(a, i), (c.rank_iff_unrank a i g).mp h⟩)

/-- The record that a rank names lies below its class's live count. -/
theorem unrank_lt {g : ℕ} {a : α} {i : ℕ} (h : c.unrank g = some (a, i)) : i < c.count a := by
  exact (c.rank_isSome_iff a i).mp (Option.isSome_iff_exists.mpr
    ⟨g, (c.rank_iff_unrank a i g).mpr h⟩)

/-- Unranking the rank of a record returns that record. -/
theorem unrank_rank {a : α} {i g : ℕ} (h : c.rank a i = some g) : c.unrank g = some (a, i) := by
  exact (c.rank_iff_unrank a i g).mp h

/-- Ranking the record that a rank names returns that rank. -/
theorem rank_unrank {g : ℕ} {a : α} {i : ℕ} (h : c.unrank g = some (a, i)) :
    c.rank a i = some g := by
  exact (c.rank_iff_unrank a i g).mpr h

/-- A family has a tile exactly when it has a live record. A reserved class with a zero count
contributes no tile. -/
theorem tiles_eq_nil_iff : c.tiles = [] ↔ c.live = 0 := by
  rw [← c.tile_total]
  cases c.tiles with
  | nil => simp
  | cons t ts =>
    simp only [List.map_cons, List.sum_cons, List.cons_ne_nil, false_iff]
    have := Nat.two_pow_pos t.logSize
    omega

/-- The live region is exactly the domain of `unrank`, whatever the reservation. -/
theorem region_eq_live_iff (reserved g : ℕ) :
    c.region reserved g = .live ↔ (c.unrank g).isSome := by
  rw [unrank_isSome_iff, region]
  split_ifs <;> simp_all

end Census

end BinaryJoltQed.Records.PublicTiles
