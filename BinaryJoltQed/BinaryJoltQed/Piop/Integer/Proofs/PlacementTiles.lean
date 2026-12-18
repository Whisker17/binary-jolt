import BinaryJoltQed.Piop.Integer.Defs.Configured

/-!
# Agreement of the two enumerations of live M tiles

## Main definitions

`Records.canonicalTiles` enumerates the set bits of each count.
`recordTiles` scans all 32 bits of each admitted header count.

## Main results

* `canonicalTiles_eq_recordTiles` identifies the tile lists, including all global offsets.
-/

namespace BinaryJoltQed.Piop.Integer

open Records

-- CHECK: crates/binary-jolt-arith/src/family/dyadic_tiles.rs::DyadicTiledTable::rv64m
-- checks the count bound in `TilesAdmitted` before splitting the class into tiles.
/-- Scanning all 32 bits visits the same set bits as starting at the highest set bit. -/
private theorem class_exponents (count : ℕ) (bound : count < 2 ^ 32) :
    dyadicExponents count = (List.range 32).reverse.filter count.testBit := by
  have extend (width extra : ℕ) (fits : count < 2 ^ width) :
      (List.range (width + extra)).filter count.testBit = (List.range width).filter count.testBit := by
    induction extra with
    | zero => rfl
    | succ extra ih =>
      have high : count < 2 ^ (width + extra) :=
        fits.trans_le (Nat.pow_le_pow_right (by decide) (Nat.le_add_right _ _))
      rw [Nat.add_succ, List.range_succ, List.filter_append, ih]
      simp [Nat.testBit_eq_false_of_lt high]
  have reverse (width : ℕ) :
      (List.range width).reverse.filter count.testBit =
        ((List.range width).filter count.testBit).reverse := by
    induction width with
    | zero => rfl
    | succ width ih =>
      cases bit : count.testBit width <;>
        simp [List.range_succ, List.filter_append, bit, ih]
  rw [dyadicExponents, reverse, ← extend _ 32 (Nat.lt_log2_self (n := count)),
    Nat.add_comm (count.log2 + 1) 32, extend _ _ bound]

-- CHECK: crates/binary-jolt-arith/src/family/dyadic_tiles.rs::DyadicTiledTable::from_counts
-- takes the 32-bit counts checked by `TilesAdmitted` and assigns consecutive global starts.
/-- The bridge and the configured placement give every live record the same rank.
The 32-bit bound keeps every set bit in the header scan. -/
theorem canonicalTiles_eq_recordTiles (counts : MOpcode → ℕ) (bound : ∀ op, counts op < 2 ^ 32) :
    canonicalTiles counts = recordTiles counts := by
  have start (count height : ℕ) : dyadicStart count height = count - count % 2 ^ (height + 1) := by
    unfold dyadicStart
    have split := Nat.div_add_mod count (2 ^ (height + 1))
    rw [Nat.mul_comm] at split
    omega
  have classes : (fun op => (dyadicExponents (counts op)).map fun height =>
      (⟨op, dyadicStart (counts op) height, height, 0⟩ : SharedTile)) =
      fun op => classTiles op (counts op) := by
    funext op
    simp only [class_exponents _ (bound op), start, classTiles]
  have place (offset : ℕ) (tiles : List SharedTile) :
      Records.placeTiles offset tiles = placeTiles offset tiles := by
    induction tiles generalizing offset with
    | nil => rfl
    | cons tile tiles ih => rw [Records.placeTiles, placeTiles, ih]
  unfold canonicalTiles recordTiles
  rw [classes, place]

end BinaryJoltQed.Piop.Integer
