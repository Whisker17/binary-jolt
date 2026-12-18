import BinaryJoltQed.Piop.Integer.Records.Defs.Layout

/-!
# The offsets of the shared tiles

The shared layout packs the dyadic tiles in order, and each tile starts after the ranks of the
earlier tiles.

## Main results

* `place_tiles` identifies the global offsets in the shared layout.
-/

namespace BinaryJoltQed.Piop.Integer.Records.Admission

/-- The offset accumulated before each item is the total size of the preceding items. -/
private theorem place_prefix {Item : Type} (size : Item → ℕ) (write : Item → ℕ → Item)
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

-- CHECK: crates/binary-jolt-arith/src/family/dyadic_tiles.rs::DyadicTiledTable::from_counts
-- advances the global start by the current tile's rank count.
/-- The global start of each ordered tile counts precisely the ranks in earlier tiles. -/
theorem place_tiles (tiles : List SharedTile) :
    (tiles.zipIdx.map fun (tile, index) =>
      { tile with offset := ((tiles.take index).map fun prior => 2 ^ prior.logSize).sum }) =
      placeTiles 0 tiles :=
  place_prefix (fun tile => 2 ^ tile.logSize) (fun tile start => { tile with offset := start })
    placeTiles (fun _ => rfl) (fun _ _ _ => rfl) tiles

end BinaryJoltQed.Piop.Integer.Records.Admission
