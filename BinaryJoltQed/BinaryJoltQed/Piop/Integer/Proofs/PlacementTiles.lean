import BinaryJoltQed.Piop.Integer.Defs.Configured
import BinaryJoltQed.Records.PublicTiles.Mass
import BinaryJoltQed.Records.PublicTiles.Proofs.Rank
import BinaryJoltQed.Spec.Defs.Plan
import Mathlib.Data.Nat.Size

/-!
# Agreement of the two enumerations of live M tiles

## Main definitions

`Records.canonicalTiles` enumerates the set bits of each count.
`recordTiles` scans all 32 bits of each admitted header count.
`mCensus` presents the M counts as a public census in opcode order.

## Main results

* `canonicalTiles_eq_recordTiles` identifies the tile lists, including all global offsets.
* `canonicalTiles_eq_census`, `recordTiles_eq_census`, `mTiles_eq_canonicalTiles`: the three M
  tile lists are the public tiles of the M census.
* `canonicalTiles_zero`: zero counts give no tile.
* `sharedMass_eq_classMass`: the M class mass is the public class mass.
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

/-! ### The M tiles as public tiles -/

open BinaryJoltQed.Records

/-- The M counts as a public census in opcode order.
`crates/binary-jolt-arith/src/family/dyadic_tiles.rs::DyadicTiledTable::rv64m` -/
def mCensus (counts : MOpcode → ℕ) : BinaryJoltQed.Records.PublicTiles.Census MOpcode where
  order := MOpcode.all
  distinct := by decide
  complete := by intro op; rcases op with op | op <;> cases op <;> decide
  count := counts

/-- A public tile of the M census as a tile of the shared M layout. -/
def toSharedTile (t : BinaryJoltQed.Records.PublicTiles.Tile MOpcode) : SharedTile :=
  ⟨t.classId, t.localStart, t.logSize, t.offset⟩

/-- The canonical M tiles are the public tiles of the M census, for every count including zero. -/
theorem canonicalTiles_eq_census (counts : MOpcode → ℕ) :
    canonicalTiles counts = (mCensus counts).tiles.map toSharedTile := by
  have place (start : ℕ) (tiles : List (PublicTiles.Tile MOpcode)) :
      (PublicTiles.placeTiles start tiles).map toSharedTile =
        Records.placeTiles start (tiles.map toSharedTile) := by
    induction tiles generalizing start with
    | nil => rfl
    | cons tile tiles ih =>
      rw [PublicTiles.placeTiles, List.map_cons, ih, List.map_cons, Records.placeTiles]
      rfl
  rw [PublicTiles.Census.tiles, place, List.map_mergeSort (f := toSharedTile)
    (r := fun a b => decide (b.logSize ≤ a.logSize))
    (s := fun a b : SharedTile => decide (b.logSize ≤ a.logSize)) (fun _ _ _ _ => rfl)]
  simp only [PublicTiles.Census.localTiles, List.map_flatMap, List.map_map, Function.comp_def]
  rfl

/-- The bridge's M tiles are the public tiles of the M census. -/
theorem recordTiles_eq_census (counts : MOpcode → ℕ) (bound : ∀ op, counts op < 2 ^ 32) :
    recordTiles counts = (mCensus counts).tiles.map toSharedTile := by
  rw [← canonicalTiles_eq_recordTiles counts bound, canonicalTiles_eq_census]

/-- The planner's M tiles are the canonical tiles of the same counts. -/
theorem mTiles_eq_canonicalTiles (counts : Fin Verifier.mClassCount → ℕ) :
    Spec.mTiles counts = canonicalTiles fun op => counts op.index := by
  have spans (n : ℕ) : Spec.dyadicSpans n = dyadicExponents n := by
    by_cases zero : n = 0
    · subst n; decide
    have width : n.size = n.log2 + 1 := by
      apply Nat.le_antisymm (Nat.size_le.mpr Nat.lt_log2_self)
      exact Nat.lt_of_not_ge fun h => (Nat.log2_self_le zero).not_gt (Nat.size_le.mp h)
    rw [Spec.dyadicSpans, dyadicExponents, width]
  simp only [Spec.mTiles, canonicalTiles, spans]
  exact PublicTiles.place_prefix (fun t : SharedTile => 2 ^ t.logSize)
    (fun t start => { t with offset := start }) Records.placeTiles
    (fun _ => rfl) (fun _ _ _ => rfl) _

/-- Zero counts give no M tile. -/
theorem canonicalTiles_zero : canonicalTiles (fun _ => 0) = [] := by
  rw [canonicalTiles_eq_census, List.map_eq_nil_iff,
    BinaryJoltQed.Records.PublicTiles.Census.tiles_eq_nil_iff]
  simp [BinaryJoltQed.Records.PublicTiles.Census.live, mCensus]

/-- The one-point mass of an M tile is its public high weight. -/
theorem sharedTileMass_none {R : Type} [CommRing R] {m : ℕ} (x : Fin m → R)
    (t : BinaryJoltQed.Records.PublicTiles.Tile MOpcode) :
    Records.sharedTileMass x none (toSharedTile t) = t.mass x :=
  rfl

/-- The two-point mass of an M tile is its public two-point mass. -/
theorem sharedTileMass_some {R : Type} [CommRing R] {m : ℕ} (x y : Fin m → R)
    (t : BinaryJoltQed.Records.PublicTiles.Tile MOpcode) :
    Records.sharedTileMass x (some y) (toSharedTile t) = t.pairMass x y :=
  rfl

/-- The M class mass of the canonical tiles is the public class mass of the M census. -/
theorem sharedMass_eq_classMass {R : Type} [CommRing R] {m : ℕ} (counts : MOpcode → ℕ)
    (x y : Fin m → R) (op : MOpcode) :
    Records.sharedMass (canonicalTiles counts) x (some y) op = (mCensus counts).classMass x y op := by
  rw [canonicalTiles_eq_census, Records.sharedMass, PublicTiles.Census.classMass,
    List.filter_map, List.map_map]
  rfl

end BinaryJoltQed.Piop.Integer
