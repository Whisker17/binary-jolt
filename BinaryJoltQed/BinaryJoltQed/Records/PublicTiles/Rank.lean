import BinaryJoltQed.Records.PublicTiles.Class
import Mathlib.Algebra.Divisibility.Basic
import Mathlib.Logic.Equiv.Defs

/-!
# Ranks of public records

`Census.rank` and `Census.unrank` translate between class-local records and shared ranks.
Both searches inspect tiles directly. Expanding a tile into individual records serves only to
prove coverage and uniqueness. `Census.region` separates the live prefix $[0, L)$, the stored
inactive ranks $[L, R)$ of a table with $R$ physical ranks, and the implicit suffix $[R, 2^m)$.
The physical count $R$ can exceed the declared reservation $B$.
-/

namespace BinaryJoltQed.Records.PublicTiles

variable {α : Type}

/-- Placing powers of two in descending order preserves alignment. -/
theorem pack_sorted (off lg : α → ℕ) (place : ℕ → List α → List α)
    (put : α → ℕ → α) (empty : ∀ n, place n [] = [])
    (step : ∀ n a xs, place n (a :: xs) = put a n :: place (n + 2 ^ lg a) xs)
    (hoff : ∀ a n, off (put a n) = n) (hlg : ∀ a n, lg (put a n) = lg a)
    (xs : List α) :
    let ys := place 0 (xs.mergeSort fun a b => decide (lg b ≤ lg a))
    ys.flatMap (fun x => (List.range (2 ^ lg x)).map (off x + ·)) =
      List.range (ys.map fun x => 2 ^ lg x).sum ∧
    ∀ a ∈ ys, 2 ^ lg a ∣ off a := by
  have go (ys : List α) (sorted : ys.Pairwise fun a b => lg b ≤ lg a)
      (n : ℕ) (div : ∀ a ∈ ys, 2 ^ lg a ∣ n) :
      (List.range n ++ (place n ys).flatMap fun a => (List.range (2 ^ lg a)).map (off a + ·)) =
        List.range (n + ((place n ys).map fun a => 2 ^ lg a).sum) ∧
      ∀ a ∈ place n ys, 2 ^ lg a ∣ off a := by
    induction ys generalizing n with
    | nil => simp [empty]
    | cons a ys ih =>
      obtain ⟨smaller, sorted⟩ := List.pairwise_cons.mp sorted
      obtain ⟨cover, aligned⟩ := ih sorted (n + 2 ^ lg a) fun b hb =>
        Nat.dvd_add (div b (by simp [hb])) (pow_dvd_pow _ (smaller b hb))
      rw [step, List.flatMap_cons, List.map_cons, List.sum_cons, hoff, hlg,
        ← List.append_assoc, ← Nat.add_assoc, List.forall_mem_cons]
      rw [hoff, hlg]
      exact ⟨by simpa [List.range_add, List.append_assoc] using cover,
        div a (by simp), aligned⟩
  have sorted := List.pairwise_mergeSort (le := fun a b => decide (lg b ≤ lg a))
    (by simp; intros; omega) (by simp; intros; omega) xs
  obtain ⟨cover, aligned⟩ := go _ (sorted.imp fun h => of_decide_eq_true h) 0
    (fun _ _ => Nat.dvd_zero _)
  exact ⟨by simpa using cover, aligned⟩

/-- Disjoint flattened ranges give a unique containing entry. -/
theorem unique_span {β : Type} {xs : List α} {f : α → List β} (h : (xs.flatMap f).Nodup)
    {a b : α} (ha : a ∈ xs) (hb : b ∈ xs) {i : β} (hia : i ∈ f a) (hib : i ∈ f b) :
    a = b := by
  by_contra ne
  have pair := (List.nodup_flatMap.mp h).2
  let : Std.Symm (fun x y => List.Disjoint (f x) (f y)) := ⟨fun _ _ d _ hx hy => d hy hx⟩
  exact pair.forall ha hb ne hia hib

/-- The unique matching entry is the result of the search. -/
theorem find_unique {xs : List α} {p : α → Bool} {x : α} (hx : x ∈ xs) (hit : p x)
    (uniq : ∀ y ∈ xs, p y → y = x) : xs.find? p = some x := by
  cases h : xs.find? p with
  | none => exact False.elim (List.find?_eq_none.mp h x hx hit)
  | some y => exact congrArg some (uniq _ (List.mem_of_find?_eq_some h) (List.find?_some h))

/-- Class-local records in order within one tile. -/
def Tile.records (t : Tile α) : List (α × ℕ) :=
  (List.range (2 ^ t.logSize)).map fun i => (t.classId, t.localStart + i)

/-- The global interval of a tile. -/
def Tile.ranks (t : Tile α) : List ℕ :=
  (List.range (2 ^ t.logSize)).map (t.offset + ·)

namespace Census

variable (c : Census α)

/-- Placing the sorted tiles permutes the list of live records. -/
theorem records_perm : (c.tiles.flatMap Tile.records).Perm
    (c.order.flatMap fun a => (List.range (c.count a)).map (Prod.mk a)) := by
  have place (ts : List (Tile α)) (n : ℕ) :
      (placeTiles n ts).flatMap Tile.records = ts.flatMap Tile.records := by
    induction ts generalizing n with
    | nil => rfl
    | cons t ts ih => rw [placeTiles, List.flatMap_cons, ih, List.flatMap_cons]; rfl
  rw [tiles, place]
  refine (List.Perm.flatMap_right _ (List.mergeSort_perm _ _)).trans ?_
  rw [localTiles, List.flatMap_assoc]
  apply List.Perm.flatMap (List.Perm.refl _)
  intro a _
  rw [List.flatMap_map]
  exact List.Perm.of_eq (by
    simpa [List.map_flatMap, List.map_map, Function.comp_def, Tile.records] using
      congrArg (List.map (Prod.mk a)) (dyadic_ranges (c.count a)))

/-- Each class-local record occurs at most once. -/
theorem records_nodup : (c.tiles.flatMap Tile.records).Nodup := by
  apply c.records_perm.nodup_iff.mpr
  refine List.nodup_flatMap.mpr ⟨fun a _ => List.nodup_range.map (by
    intro i j equal
    exact congrArg Prod.snd equal), ?_⟩
  apply c.distinct.imp
  intro a b different record first second
  obtain ⟨i, _, rfl⟩ := List.mem_map.mp first
  obtain ⟨j, _, equal⟩ := List.mem_map.mp second
  exact different (congrArg Prod.fst equal.symm)

/-- The tiles of a class cover exactly the indices below its count. -/
theorem tile_mem (a : α) (i : ℕ) :
    (∃ t ∈ c.tiles, ∃ j < 2 ^ t.logSize, t.classId = a ∧ t.localStart + j = i) ↔
      i < c.count a := by
  simpa [Tile.records, c.complete] using c.records_perm.mem_iff (a := (a, i))

/-- A class with zero records contributes no tile. -/
theorem no_tile {a : α} (empty : c.count a = 0) {t : Tile α} (ht : t ∈ c.tiles) :
    t.classId ≠ a := by
  intro eq
  have := (c.tile_mem a t.localStart).mp ⟨t, ht, 0, Nat.two_pow_pos _, eq, rfl⟩
  omega

/-- Local intervals of the same class are pairwise disjoint. -/
theorem tile_intervals : c.tiles.Pairwise (fun a b => a.classId = b.classId →
    a.localStart + 2 ^ a.logSize ≤ b.localStart ∨ b.localStart + 2 ^ b.logSize ≤ a.localStart) := by
  apply (List.nodup_flatMap.mp c.records_nodup).2.imp
  intro a b disjoint same
  by_contra overlap
  have sizeA := Nat.two_pow_pos a.logSize
  have sizeB := Nat.two_pow_pos b.logSize
  let i := max a.localStart b.localStart
  have first : (a.classId, i) ∈ a.records := by
    refine List.mem_map.mpr ⟨i - a.localStart, List.mem_range.mpr ?_, ?_⟩
    · unfold i
      omega
    · exact Prod.ext rfl (Nat.add_sub_of_le (le_max_left _ _))
  apply disjoint first
  rw [same]
  refine List.mem_map.mpr ⟨i - b.localStart, List.mem_range.mpr ?_, ?_⟩
  · unfold i
    omega
  · exact Prod.ext rfl (Nat.add_sub_of_le (le_max_right _ _))

/-- The tile sizes sum to the live count. -/
theorem tile_total : (c.tiles.map fun t => 2 ^ t.logSize).sum = c.live := by
  simpa [List.length_flatMap, Tile.records, live] using c.records_perm.length_eq

/-- The packed global intervals enumerate the live prefix once, in order.
`crates/binary-jolt-arith/src/family/dyadic_tiles.rs::DyadicTiledTable::tile` -/
theorem cover : c.tiles.flatMap Tile.ranks = List.range c.live := by
  rw [← c.tile_total]
  exact (pack_sorted Tile.offset Tile.logSize placeTiles (fun t n => { t with offset := n })
    (fun _ => rfl) (fun _ _ _ => rfl) (fun _ _ => rfl) (fun _ _ => rfl) c.localTiles).1

/-- Both starts of every tile are multiples of its length. -/
theorem aligned {t : Tile α} (ht : t ∈ c.tiles) :
    2 ^ t.logSize ∣ t.localStart ∧ 2 ^ t.logSize ∣ t.offset := by
  refine ⟨?_, (pack_sorted Tile.offset Tile.logSize placeTiles (fun t n => { t with offset := n })
    (fun _ => rfl) (fun _ _ _ => rfl) (fun _ _ => rfl) (fun _ _ => rfl) c.localTiles).2 t ht⟩
  have before (ts : List (Tile α)) (n : ℕ) (h : t ∈ placeTiles n ts) :
      ∃ u ∈ ts, t.logSize = u.logSize ∧ t.localStart = u.localStart := by
    induction ts generalizing n with
    | nil => contradiction
    | cons u ts ih =>
      rcases List.mem_cons.mp h with rfl | tail
      · exact ⟨u, List.mem_cons_self, rfl, rfl⟩
      obtain ⟨v, hv, eq⟩ := ih _ tail
      exact ⟨v, List.mem_cons_of_mem _ hv, eq⟩
  obtain ⟨u, hu, size, start⟩ := before _ _ ht
  obtain ⟨a, _, mem⟩ := List.mem_flatMap.mp ((List.mergeSort_perm _ _).mem_iff.mp hu)
  obtain ⟨j, _, rfl⟩ := List.mem_map.mp mem
  rw [size, start]
  exact dvd_mul_of_dvd_right (pow_dvd_pow 2 (Nat.le_succ j)) _

/-- Exactly the ranks below the total lie in a tile. -/
theorem rank_mem (g : ℕ) :
    (∃ t ∈ c.tiles, ∃ j < 2 ^ t.logSize, t.offset + j = g) ↔ g < c.live := by
  have h : g ∈ c.tiles.flatMap Tile.ranks ↔ g < c.live := by rw [cover, List.mem_range]
  simpa [Tile.ranks] using h

/-- Every tile ends within the reservation precisely when the counts fit in sum. -/
theorem fits_iff (B : ℕ) :
    (∀ t ∈ c.tiles, t.offset + 2 ^ t.logSize ≤ B) ↔ (c.order.map c.count).sum ≤ B := by
  change _ ↔ c.live ≤ B
  constructor
  · intro fits
    by_contra! small
    obtain ⟨t, ht, j, hj, rfl⟩ := (c.rank_mem B).mpr small
    have := fits t ht
    omega
  · intro bound t ht
    have pos := Nat.two_pow_pos t.logSize
    have := (c.rank_mem _).mp ⟨t, ht, 2 ^ t.logSize - 1, by omega, rfl⟩
    omega

/-- Every live tile fits inside a single dyadic span of the reservation. -/
theorem capacity_span {B : ℕ} (fits : c.live ≤ B) {t : Tile α} (ht : t ∈ c.tiles) :
    ∃ j ∈ dyadicExponents B, dyadicStart B j ≤ t.offset ∧
      t.offset + 2 ^ t.logSize ≤ dyadicStart B j + 2 ^ j := by
  have stop := (c.fits_iff B).mpr fits t ht
  have pos := Nat.two_pow_pos t.logSize
  have hit : t.offset ∈ List.range B := List.mem_range.mpr (by omega)
  rw [← dyadic_ranges] at hit
  obtain ⟨j, hj, mem⟩ := List.mem_flatMap.mp hit
  obtain ⟨i, hi, eq⟩ := List.mem_map.mp mem
  have := List.mem_range.mp hi
  refine ⟨j, hj, by omega, ?_⟩
  have bound : B < dyadicStart B j + 2 ^ (j + 1) := by
    unfold dyadicStart
    have rem := Nat.mod_lt B (Nat.two_pow_pos (j + 1))
    have div := Nat.div_add_mod' B (2 ^ (j + 1))
    omega
  have align := (c.aligned ht).2
  have start : 2 ^ (j + 1) ∣ dyadicStart B j := Nat.dvd_mul_left _ _
  have le : t.logSize ≤ j := by
    by_contra! gt
    have := Nat.le_of_dvd pos (pow_dvd_pow 2 gt)
    rw [pow_succ] at bound
    omega
  have ends := Nat.dvd_add ((pow_dvd_pow 2 (le.trans (Nat.le_succ _))).trans start)
    (pow_dvd_pow 2 le)
  have := Nat.le_of_dvd (by omega : 0 < dyadicStart B j + 2 ^ j - t.offset)
    (Nat.dvd_sub ends align)
  omega

/-- The tile holding record `i` of class `a`, if that record is live. -/
def localTile [DecidableEq α] (a : α) (i : ℕ) : Option (Tile α) :=
  c.tiles.find? fun t => t.classId == a && t.localStart ≤ i && i < t.localStart + 2 ^ t.logSize

/-- The shared rank of record `i` of class `a`: a tile maps `localStart + j` to `offset + j`.
It is `none` from the class's live count on.
`crates/binary-jolt-arith/src/family/dyadic_tiles.rs::DyadicTile` -/
def rank [DecidableEq α] (a : α) (i : ℕ) : Option ℕ :=
  (c.localTile a i).map fun t => t.offset + (i - t.localStart)

/-- The tile covering shared rank `g`, if `g` is live. -/
def globalTile (g : ℕ) : Option (Tile α) :=
  c.tiles.find? fun t => t.offset ≤ g && g < t.offset + 2 ^ t.logSize

/-- The class and local record of shared rank `g`, `none` from the live count on. -/
def unrank (g : ℕ) : Option (α × ℕ) :=
  (c.globalTile g).map fun t => (t.classId, t.localStart + (g - t.offset))

end Census

/-- The three kinds of shared rank in a table of $2^m$ ranks that stores $R$ physical ranks:
live records, stored inactive ranks below $R$, and the implicit suffix from $R$ on. The physical
count $R$ is at least the declared reservation $B$ and at most $2^m$. Rust can pad M placement
beyond $B$, and those padded ranks are stored and inactive.
`crates/binary-jolt-arith/src/integer/placement.rs::RecordPlacement::ranks`,
`crates/binary-jolt-arith/src/integer/placement.rs::RecordPlacement::padding`,
`crates/binary-jolt-arith/src/integer/placement.rs::RecordPlacement::virtual_suffix` -/
inductive RankRegion
  /-- A rank below the live count $L$. -/
  | live
  /-- A rank in $[L, R)$, stored but inactive. -/
  | inactive
  /-- A rank in $[R, 2^m)$, which no table stores. -/
  | suffix
  deriving DecidableEq, Repr

/-- The region of shared rank `g` in a table that stores `ranks` physical ranks. Pass the
physical count $R$, not the declared reservation $B$. -/
def Census.region (c : Census α) (ranks g : ℕ) : RankRegion :=
  if g < c.live then .live else if g < ranks then .inactive else .suffix

/-- The padded M case of `padded_pointer_covers_the_entire_physical_tail`: MUL and MULH declare
capacities 4 and 1, so $B = 5$, and live counts 3 and 1, so $L = 4$. The placement stores
$R = 8$ ranks, the padding is $[4, 8)$ and the suffix is empty. -/
def paddedMul : Census (Fin 2) where
  order := [0, 1]
  distinct := by decide
  complete := by decide
  count := fun i => if i = 0 then 3 else 1

#guard paddedMul.live == 4 && paddedMul.reserved (fun i => if i = 0 then 4 else 1) == 5 &&
  (List.range 9).map (paddedMul.region 8) ==
    [.live, .live, .live, .live, .inactive, .inactive, .inactive, .inactive, .suffix]

end BinaryJoltQed.Records.PublicTiles
