import BinaryJoltQed.Spec.Proofs.Selection

/-!
# Shared ranks and the census of wide advice words

Grouping records by opcode preserves their multiset and gives the allocator the exact
number of wide advice words.
-/

namespace BinaryJoltQed.Spec

open Verifier
open Constraints.Run (MOp MRecord)
open Piop.Integer.Records (MOpcode SharedTile)

variable {shape : Shape}

/-- The opcode catalogue contains each opcode exactly once. -/
private theorem catalogue (op : MOp) :
    (MOpcode.all.filter fun x => decide (op = x)) = [op] := by
  rcases op with op | op <;> cases op <;> decide

/-- Filtering into disjoint, exhaustive classes preserves a list up to permutation. -/
theorem regroup {α β : Type} [DecidableEq β] (classes : List β)
    (unique : ∀ b, (classes.filter fun x => decide (b = x)) = [b])
    (key : α → β) (items : List α) :
    (classes.flatMap fun b => items.filter fun x => key x = b).Perm items := by
  induction items with
  | nil => simp
  | cons x xs ih =>
    have singleton : (classes.flatMap fun b => [x].filter fun y => key y = b) = [x] := by
      have eq : ∀ l : List β, (l.flatMap fun b => [x].filter fun y => key y = b) =
          (l.filter fun b => key x = b).map (fun _ => x) := by
        intro l
        induction l with
        | nil => rfl
        | cons b bs step =>
          rw [List.flatMap_cons, step]
          by_cases h : key x = b <;> simp [h]
      rw [eq, unique]; rfl
    have perm := List.flatMap_append_perm classes (fun b => [x].filter fun y => key y = b)
      (fun b => xs.filter fun y => key y = b)
    simp only [singleton, ← List.filter_append, List.singleton_append] at perm
    exact perm.symm.trans (ih.cons _)

/-- The ranks contributed by a tile ignore its global offset after sorting. -/
private def tileRanks (tile : SharedTile) : List (MOp × ℕ) :=
  (List.range (2 ^ tile.logSize)).map fun i => (tile.opcode, tile.localStart + i)

/-- Sorting and attaching offsets permutes the expanded tiles. -/
private theorem sortedRanks (tiles : List SharedTile) :
    let ordered := tiles.mergeSort fun left right => decide (right.logSize ≤ left.logSize)
    ((ordered.zipIdx.map fun (tile, index) =>
      { tile with offset := ((ordered.take index).map fun prior => 2 ^ prior.logSize).sum }).flatMap
        tileRanks).Perm (tiles.flatMap tileRanks) := by
  intro ordered
  refine List.Perm.trans ?_ ((List.mergeSort_perm tiles (fun x y => decide (y.logSize ≤ x.logSize))).flatMap_right tileRanks)
  rw [List.flatMap_map]
  exact List.Perm.of_eq (show _ = ordered.flatMap tileRanks from by
    conv_rhs => rw [← List.zipIdx_map_fst 0 ordered, List.flatMap_map]
    rfl)

/-- The rank list differs from the simple per-opcode enumeration only by order. -/
theorem rankOrder (inst : Instance shape) :
    inst.integerRanks.Perm (MOpcode.all.flatMap fun op =>
      (List.range (inst.header.integerCount (MOpcode.index op))).map (Prod.mk op)) := by
  unfold Instance.integerRanks mTiles
  apply (sortedRanks _).trans
  rw [List.flatMap_assoc]
  apply List.Perm.of_eq
  apply List.flatMap_congr
  intro op _
  rw [List.flatMap_map, ← spanIndices (inst.header.integerCount (MOpcode.index op)), List.map_flatMap]
  apply List.flatMap_congr
  intro k _
  rw [List.map_map]
  rfl

/-- Filtering the rank list by opcode recovers its header count. -/
theorem rankCapacity (inst : Instance shape) (op : MOp) :
    (inst.integerRanks.filter fun x => x.1 = op).length = inst.header.integerCount (MOpcode.index op) := by
  rw [((rankOrder inst).filter (fun x => x.1 = op)).length_eq, List.filter_flatMap]
  let group := fun a : MOp => (List.range (inst.header.integerCount (MOpcode.index a))).map (Prod.mk a)
  have eq : ∀ l : List MOp, (l.flatMap fun a => (group a).filter fun x => x.1 = op) =
      (l.filter fun a => op = a).flatMap group := by
    intro l
    induction l with
    | nil => rfl
    | cons a as ih =>
      rw [List.flatMap_cons, ih]
      by_cases h : op = a
      · subst a; simp [group, List.filter_map, Function.comp_def]
      · simp [group, List.filter_map, h, Ne.symm h]
  rw [eq, catalogue]
  simp [group]

/-- Summing over the opcode catalogue sums over every M class once. -/
theorem catalogueSum (counts : Fin mClassCount → ℕ) :
    (MOpcode.all.map fun op => counts (MOpcode.index op)).sum = ∑ i, counts i := by
  let index : MOp → Fin mClassCount := MOpcode.index
  have indices : MOpcode.all.map index = List.finRange mClassCount := by decide
  have total : ((List.finRange mClassCount).map counts).sum = ∑ i, counts i := by
    rw [← List.sum_toFinset _ (List.nodup_finRange _)]
    simp
  rw [← total, ← indices, List.map_map]
  rfl

/-- The narrow and wide class counts together give the number of ranks. -/
theorem rankCount (inst : Instance shape) :
    inst.integerRanks.length = ∑ op, inst.header.integerCount op := by
  rw [(rankOrder inst).length_eq, List.length_flatMap]
  simp only [List.length_map, List.length_range]
  exact catalogueSum _

/-- The number of ranks requiring a full 64-bit word. -/
def wideCount (counts : Fin mClassCount → ℕ) : ℕ :=
  (MOpcode.all.map fun op => if MOpcode.width op = 64 then counts (MOpcode.index op) else 0).sum

/-- The wide records are among all records. -/
theorem wideCount_le (counts : Fin mClassCount → ℕ) : wideCount counts ≤ ∑ i, counts i := by
  rw [← catalogueSum, wideCount]
  exact List.sum_le_sum fun op _ => by split <;> omega

/-- Larger class counts have at least as many wide records. -/
theorem wideCount_mono {counts capacities : Fin mClassCount → ℕ}
    (bound : ∀ i, counts i ≤ capacities i) : wideCount counts ≤ wideCount capacities := by
  unfold wideCount
  exact List.sum_le_sum fun op _ => by split <;> first | exact bound _ | exact le_rfl

/-- Counting the wide ranks gives exactly the active wide census of the header. The advice
allocator instead uses the reserved wide capacity, which is at least this count. -/
theorem wideRanks (inst : Instance shape) :
    ((inst.integerRanks.map Prod.fst).zipIdx.filter fun x => 32 < MOp.width x.1).length =
      wideCount inst.header.integerCount := by
  have eraseIndex (ops : List MOp) (start : ℕ) :
      ((ops.zipIdx start).filter fun x => 32 < MOp.width x.1).length =
      (ops.filter fun op => 32 < MOp.width op).length := by
    induction ops generalizing start with
    | nil => rfl
    | cons op ops ih => simp only [List.zipIdx_cons, List.filter_cons]; split <;> simp [ih]
  rw [eraseIndex, (((rankOrder inst).map Prod.fst).filter (fun op => 32 < MOp.width op)).length_eq,
    List.map_flatMap, List.filter_flatMap, List.length_flatMap]
  unfold wideCount
  congr 1
  apply List.map_congr_left
  rintro (op | op) _
  all_goals simp [Function.comp_def, MOp.width, MOpcode.width]

/-- Reordering the records by opcode preserves their multiset. -/
theorem groupedInteger (integer : List MRecord) :
    (MOpcode.all.flatMap fun op => integer.filter fun r => r.op = op).Perm integer :=
  regroup MOpcode.all catalogue MRecord.op integer

end BinaryJoltQed.Spec
