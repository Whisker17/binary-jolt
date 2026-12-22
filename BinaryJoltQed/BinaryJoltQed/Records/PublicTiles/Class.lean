import Mathlib.Algebra.Ring.Nat
import Mathlib.Data.List.Nodup
import Mathlib.Order.Basic
import Mathlib.Tactic.ByContra
import Mathlib.Data.List.Pairwise
import Mathlib.Data.List.Perm.Basic
import Mathlib.Data.Nat.Log
import Mathlib.Algebra.BigOperators.Group.List.Basic

/-!
# Public class counts and dyadic tiles

Each family supplies its own class order. The live counts determine the tiles.
The capacities determine how many ranks the family reserves, even for an empty table.
-/

namespace BinaryJoltQed.Records.PublicTiles

variable {α : Type}

/-- One count per class in the order supplied to
`crates/binary-jolt-arith/src/family/dyadic_tiles.rs::DyadicTiledTable::from_counts`. -/
structure Census (α : Type) where
  /-- The family order for equal sizes. -/
  order : List α
  /-- A class occurs at most once. -/
  distinct : order.Nodup
  /-- The class type contains exactly the classes of this family. -/
  complete : ∀ a, a ∈ order
  /-- The number of live records in each class. -/
  count : α → ℕ

/-- An omitted class has capacity and count zero. A reserved class may have count zero.
`crates/binary-jolt-verifier/src/format.rs::RecordBlock::read_entry` -/
def Census.Bounded (c : Census α) (capacity : α → ℕ) : Prop :=
  ∀ a, c.count a ≤ capacity a ∧ capacity a < 2 ^ 32

/-- The live prefix length in `crates/binary-jolt-arith/src/family/dyadic_tiles.rs::DyadicTiledTable::live`. -/
def Census.live (c : Census α) : ℕ := (c.order.map c.count).sum

/-- The reservation includes the unused part of every class capacity.
`crates/binary-jolt-arith/src/family/capacity.rs::capacity_charge` -/
def Census.reserved (c : Census α) (capacity : α → ℕ) : ℕ := (c.order.map capacity).sum

/-- Class bounds imply the family bound. -/
theorem Census.live_le_reserved {c : Census α} {capacity : α → ℕ} (h : c.Bounded capacity) :
    c.live ≤ c.reserved capacity := by
  unfold live reserved
  induction c.order with
  | nil => exact le_rfl
  | cons a xs ih => simpa only [List.map_cons, List.sum_cons] using Nat.add_le_add (h a).1 ih

/-- Set bits from largest to smallest, as in
`crates/binary-jolt-arith/src/family/capacity.rs::spans`. -/
def dyadicExponents (n : ℕ) : List ℕ :=
  ((List.range (n.log2 + 1)).filter n.testBit).reverse

/-- The larger set bits give the starting rank for exponent `j`.
`crates/binary-jolt-arith/src/family/capacity.rs::ranges` -/
def dyadicStart (n j : ℕ) : ℕ := n / 2 ^ (j + 1) * 2 ^ (j + 1)

/-- Reading the set bits from high to low enumerates consecutive intervals. -/
theorem dyadic_ranges (n : ℕ) :
    (dyadicExponents n).flatMap (fun j =>
      (List.range (2 ^ j)).map (dyadicStart n j + ·)) = List.range n := by
  let cut := fun k : ℕ => n / 2 ^ k * 2 ^ k
  have cover (k : ℕ) :
      List.range (cut k) ++
        (((List.range k).filter n.testBit).reverse.flatMap fun j =>
          (List.range (2 ^ j)).map (dyadicStart n j + ·)) = List.range n := by
    induction k with
    | zero => simp [cut]
    | succ k ih =>
      have step : cut k = cut (k + 1) + n / 2 ^ k % 2 * 2 ^ k := by
        unfold cut
        rw [pow_succ, ← Nat.div_div_eq_div_mul, mul_comm (2 ^ k) 2, ← mul_assoc,
          ← add_mul, Nat.div_add_mod' (n / 2 ^ k) 2]
      rw [List.range_succ, List.filter_append, List.reverse_append, List.flatMap_append,
        ← List.append_assoc]
      by_cases h : n / 2 ^ k % 2 = 1
      · rw [h, one_mul] at step
        rw [step, List.range_add] at ih
        simpa [Nat.testBit_eq_decide_div_mod_eq, h, dyadicStart, cut] using ih
      · have hz : n / 2 ^ k % 2 = 0 := by omega
        rw [hz, zero_mul, add_zero] at step
        rw [step] at ih
        simpa [Nat.testBit_eq_decide_div_mod_eq, h] using ih
  simpa [cut, Nat.div_eq_of_lt (Nat.lt_log2_self (n := n)), dyadicExponents] using
    cover (n.log2 + 1)

/-- A tile translates a local interval to an equally long global interval.
`crates/binary-jolt-arith/src/family/dyadic_tiles.rs::DyadicTile` -/
structure Tile (α : Type) where
  /-- The class of every record in the tile. -/
  classId : α
  /-- The first rank within the class. -/
  localStart : ℕ
  /-- The tile contains `2 ^ logSize` records. -/
  logSize : ℕ
  /-- The first global rank. -/
  offset : ℕ
  deriving DecidableEq

/-- Consecutive global starts from the running total in
`crates/binary-jolt-arith/src/family/dyadic_tiles.rs::DyadicTiledTable::tile`. -/
def placeTiles (start : ℕ) : List (Tile α) → List (Tile α)
  | [] => []
  | t :: ts => { t with offset := start } :: placeTiles (start + 2 ^ t.logSize) ts

/-- The offset accumulated before each item is the total size of the preceding items. -/
theorem place_prefix {Item : Type} (size : Item → ℕ) (write : Item → ℕ → Item)
    (place : ℕ → List Item → List Item) (empty : ∀ start, place start [] = [])
    (step : ∀ start item rest, place start (item :: rest) =
      write item start :: place (start + size item) rest) (items : List Item) :
    (items.zipIdx.map fun (item, index) => write item ((items.take index).map size).sum) =
      place 0 items := by
  suffices placed : ∀ start, (items.zipIdx.map fun (item, index) =>
      write item (start + ((items.take index).map size).sum)) = place start items by
    simpa using placed 0
  induction items with
  | nil => simp [empty]
  | cons item rest previous =>
    intro start
    simp only [step, List.zipIdx_cons, List.zipIdx_succ, List.map_cons, List.map_map,
      Function.comp_def, List.take_zero, List.map_nil, List.sum_nil, Nat.add_zero,
      List.take_succ_cons, List.sum_cons, ← Nat.add_assoc]
    rw [previous]

/-- The tiles before sorting, in family order and then local rank order. -/
def Census.localTiles (c : Census α) : List (Tile α) :=
  c.order.flatMap fun a => (dyadicExponents (c.count a)).map fun j =>
    ⟨a, dyadicStart (c.count a) j, j, 0⟩

/-- Sort by decreasing size, keeping equal sizes in family order, then pack from zero.
`crates/binary-jolt-arith/src/family/dyadic_tiles.rs::DyadicTiledTable::from_counts` -/
def Census.tiles (c : Census α) : List (Tile α) :=
  placeTiles 0 (c.localTiles.mergeSort fun a b => decide (b.logSize ≤ a.logSize))

namespace Census

variable (c : Census α)

/-- The size and class of each placed tile in order. -/
private theorem keys :
    c.tiles.map (fun t => (t.logSize, t.classId)) =
      (c.localTiles.map fun t => (t.logSize, t.classId)).mergeSort
        (fun a b => decide (b.1 ≤ a.1)) := by
  unfold tiles
  rw [← List.map_mergeSort (f := fun t : Tile α => (t.logSize, t.classId))
    (r := fun a b => decide (b.logSize ≤ a.logSize))
    (fun _ _ _ _ => rfl)]
  generalize List.mergeSort _ _ = ts
  suffices ∀ n, (placeTiles n ts).map (fun t => (t.logSize, t.classId)) =
      ts.map (fun t => (t.logSize, t.classId)) from this 0
  induction ts with
  | nil => intro n; rfl
  | cons t ts ih => intro n; rw [placeTiles, List.map_cons, ih, List.map_cons]

/-- Larger tiles precede smaller ones. -/
theorem decreasing : c.tiles.Pairwise (fun a b => b.logSize ≤ a.logSize) := by
  apply (List.pairwise_map (f := fun t : Tile α => (t.logSize, t.classId))
    (R := fun a b => b.1 ≤ a.1)).mp
  rw [keys]
  exact (List.pairwise_mergeSort (le := fun a b : ℕ × α => decide (b.1 ≤ a.1))
    (by simp; intros; omega) (by simp; intros; omega) _).imp
    fun h => of_decide_eq_true h

private theorem filter_exponent (n k : ℕ) :
    ((dyadicExponents n).filter (· == k)) = if n.testBit k then [k] else [] := by
  have once (xs : List ℕ) (h : xs.Nodup) :
      xs.filter (· == k) = if k ∈ xs then [k] else [] := by
    induction xs with
    | nil => simp
    | cons a xs ih =>
      obtain ⟨absent, nd⟩ := List.nodup_cons.mp h
      by_cases eq : a = k
      · subst a; simp [ih nd, absent]
      · simp [ih nd, eq, Ne.symm eq]
  rw [once (dyadicExponents n) (List.nodup_reverse.mpr (List.nodup_range.filter _))]
  have bit : n.testBit k → k < n.log2 + 1 := by
    intro h
    by_contra! high
    have small := (Nat.lt_log2_self (n := n)).trans_le
      (Nat.pow_le_pow_right (by decide) high)
    simp [Nat.testBit_lt_two_pow small] at h
  simp [dyadicExponents, and_iff_right_of_imp bit]

/-- For each size, the classes occur exactly in the supplied order, skipping
classes whose counts lack that bit. -/
theorem stable_ties (k : ℕ) :
    (c.tiles.filter (fun t => t.logSize == k)).map Tile.classId =
      c.order.filter (fun a => (c.count a).testBit k) := by
  let key := fun t : Tile α => (t.logSize, t.classId)
  let keep := fun x : ℕ × α => x.1 == k
  let le := fun x y : ℕ × α => decide (y.1 ≤ x.1)
  have stable (xs : List (ℕ × α)) : (xs.mergeSort le).filter keep = xs.filter keep := by
    have ties : (xs.filter keep).Pairwise (fun x y => le x y) := by
      apply List.pairwise_of_forall_mem_list
      intro x hx y hy
      have ex := (List.mem_filter.mp hx).2
      have ey := (List.mem_filter.mp hy).2
      simp only [keep, beq_iff_eq] at ex ey
      simp [le, ex, ey]
    have sub := List.sublist_mergeSort (le := le) (by simp [le]; intros; omega)
      (by simp [le]; intros; omega) ties (List.filter_sublist (p := keep) (l := xs))
    have h := sub.filter keep
    rw [List.filter_eq_self.mpr (fun _ m => (List.mem_filter.mp m).2)] at h
    exact (h.eq_of_length ((List.mergeSort_perm xs le).filter keep).length_eq.symm).symm
  have sorted : ((c.tiles.map key).filter keep).map Prod.snd =
      ((c.localTiles.map key).filter keep).map Prod.snd := by
    rw [show c.tiles.map key = (c.localTiles.map key).mergeSort le from c.keys, stable]
  simp only [List.filter_map, List.map_map, Function.comp_def, key, keep] at sorted
  rw [sorted, localTiles]
  induction c.order with
  | nil => rfl
  | cons a as ih =>
    rw [List.flatMap_cons, List.filter_append, List.map_append, ih, List.filter_map]
    cases h : (c.count a).testBit k <;>
      simp [Function.comp_def, filter_exponent, h]

end Census

end BinaryJoltQed.Records.PublicTiles
