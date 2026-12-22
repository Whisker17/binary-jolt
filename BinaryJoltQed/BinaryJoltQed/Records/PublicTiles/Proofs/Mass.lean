import BinaryJoltQed.Records.PublicTiles.Mass
import BinaryJoltQed.Records.PublicTiles.Proofs.Rank
import Mathlib.Algebra.Field.Rat
import Mathlib.Tactic.NormNum

/-!
# Restricting weighted sums to public tiles

An aligned tile of $2^k$ ranks fixes the high coordinates of its ranks, so its part of a
weighted sum factors as the equality weight of those coordinates times the low-coordinate table.
Summing over the tiles recovers the weighted sum over the live prefix.

## Main results

* `Tile.restrict`: the factorization on one aligned tile.
* `Census.prefixSum_eq`: the weighted sum over the live prefix, tile by tile.
* `Census.liveMass_eq`, `Census.classMass_eq`: the masses as sums over ranks.
* `separate_extensions_ne`: the extension of a product is not the product of extensions.
-/

namespace BinaryJoltQed.Records.PublicTiles

open scoped BigOperators

variable {α : Type} {R : Type} [CommRing R]

private theorem Tile.cubeWeight_eq {m : ℕ} (x : Fin m → R) (t : Tile α)
    (aligned : 2 ^ t.logSize ∣ t.offset) (fits : t.offset + 2 ^ t.logSize ≤ 2 ^ m)
    {i : ℕ} (hi : i < 2 ^ t.logSize) :
    cubeWeight x (t.offset + i) = t.highWeight x * cubeWeight (subPoint x 0 t.logSize) i := by
  have le : t.logSize ≤ m :=
    (Nat.pow_le_pow_iff_right (by decide : 1 < 2)).mp (by omega)
  obtain ⟨n, rfl⟩ := Nat.exists_eq_add_of_le le
  rw [highWeight, Nat.add_sub_cancel_left, mul_comm, cubeWeight, Fin.prod_univ_add]
  have bits := Nat.testBit_two_pow_mul_add (t.offset / 2 ^ t.logSize) hi
  rw [Nat.mul_div_cancel' aligned] at bits
  congr 1
  · refine Finset.prod_congr rfl fun j _ => ?_
    have hj : j.val < t.logSize + n := by omega
    simp only [Fin.val_castAdd, bits, ite_eq_left j.isLt, subPoint, Nat.zero_add,
      dite_eq_left hj]
    rfl
  · refine Finset.prod_congr rfl fun j _ => ?_
    have hj : t.logSize + j.val < t.logSize + n := by omega
    simp only [Fin.val_natAdd, bits, ite_eq_right (Nat.not_lt.mpr (Nat.le_add_right _ _)),
      Nat.add_sub_cancel_left, subPoint, dite_eq_left hj]
    rfl

/-- On an aligned tile inside the table, the weighted sum over the tile's ranks is the high
weight times the low-coordinate sum. -/
theorem Tile.restrict {m : ℕ} (x : Fin m → R) (weight : ℕ → R) (t : Tile α)
    (aligned : 2 ^ t.logSize ∣ t.offset) (fits : t.offset + 2 ^ t.logSize ≤ 2 ^ m) :
    ∑ i ∈ Finset.range (2 ^ t.logSize), cubeWeight x (t.offset + i) * weight (t.offset + i) =
      t.weightedMass x weight := by
  rw [weightedMass, lowSum, Finset.mul_sum]
  refine Finset.sum_congr rfl fun i hi => ?_
  rw [t.cubeWeight_eq x aligned fits (Finset.mem_range.mp hi), mul_assoc]

private theorem sum_bitFactors {k : ℕ} (f : Fin k → Bool → R) :
    (∑ i ∈ Finset.range (2 ^ k), ∏ j, f j (i.testBit j)) =
      ∏ j, (f j true + f j false) := by
  let g (j : Fin k) (b : Fin 2) := f j (decide (b.val = 1))
  calc
    _ = ∑ i : Fin (2 ^ k), ∏ j, g j (finFunctionFinEquiv.symm i j) := by
      rw [← Fin.sum_univ_eq_sum_range (fun i => ∏ j, f j (i.testBit j))]
      simp only [g, Nat.testBit_eq_decide_div_mod_eq, finFunctionFinEquiv_symm_apply_val]
    _ = ∏ j, ∑ b, g j b := by
      rw [Fintype.prod_sum]
      exact finFunctionFinEquiv.symm.sum_comp (fun b => ∏ j, g j (b j))
    _ = _ := by simp [g, Fin.sum_univ_two, add_comm]

/-- The equality weights of a cube of $2^k$ ranks sum to one. -/
theorem sum_cubeWeight {k : ℕ} (x : Fin k → R) :
    ∑ i ∈ Finset.range (2 ^ k), cubeWeight x i = 1 := by
  simpa [cubeWeight] using sum_bitFactors (fun j b => if b then x j else 1 - x j)

private theorem sum_cubeWeight_mul {k : ℕ} (x y : Fin k → R) :
    (∑ i ∈ Finset.range (2 ^ k), cubeWeight x i * cubeWeight y i) = pointEq x y := by
  simp only [cubeWeight, ← Finset.prod_mul_distrib]
  simpa [pointEq] using sum_bitFactors (fun j b =>
    (if b then x j else 1 - x j) * (if b then y j else 1 - y j))

/-- On an aligned tile inside the table, the two-point mass is the sum of the products of the
two equality weights over the tile's ranks. -/
theorem Tile.pairMass_eq {m : ℕ} (x y : Fin m → R) (t : Tile α)
    (aligned : 2 ^ t.logSize ∣ t.offset) (fits : t.offset + 2 ^ t.logSize ≤ 2 ^ m) :
    t.pairMass x y =
      ∑ i ∈ Finset.range (2 ^ t.logSize), cubeWeight x (t.offset + i) * cubeWeight y (t.offset + i) := by
  rw [pairMass, ← sum_cubeWeight_mul, Finset.mul_sum]
  refine Finset.sum_congr rfl fun i hi => ?_
  have lt := Finset.mem_range.mp hi
  rw [t.cubeWeight_eq x aligned fits lt, t.cubeWeight_eq y aligned fits lt, mul_mul_mul_comm]

private theorem Tile.weightedMass_one {m : ℕ} (x : Fin m → R) (t : Tile α) :
    t.weightedMass x (fun _ => 1) = t.mass x := by
  simp [mass, weightedMass, lowSum, sum_cubeWeight]

namespace Census

variable (c : Census α)

private theorem sum_tiles (f : ℕ → R) :
    (∑ g ∈ Finset.range c.live, f g) =
      (c.tiles.map fun t => ∑ i ∈ Finset.range (2 ^ t.logSize), f (t.offset + i)).sum := by
  rw [← List.toFinset_range, List.sum_toFinset _ List.nodup_range, ← c.cover]
  induction c.tiles with
  | nil => rfl
  | cons t ts ih =>
    rw [List.flatMap_cons, List.map_append, List.sum_append, ih, List.map_cons, List.sum_cons,
      Tile.ranks, List.map_map, ← List.sum_toFinset _ List.nodup_range, List.toFinset_range]
    rfl

private theorem unrank_tile {t : Tile α} (ht : t ∈ c.tiles) {i : ℕ} (hi : i < 2 ^ t.logSize) :
    c.unrank (t.offset + i) = some (t.classId, t.localStart + i) := by
  have hit : c.globalTile (t.offset + i) = some t := by
    apply find_unique ht
    · simp [hi]
    intro u hu h
    simp only [Bool.and_eq_true, decide_eq_true_eq] at h
    have nd : (c.tiles.flatMap Tile.ranks).Nodup := by rw [c.cover]; exact List.nodup_range
    refine unique_span nd hu ht (i := t.offset + i) ?_ ?_
    · exact List.mem_map.mpr ⟨t.offset + i - u.offset, List.mem_range.mpr (by omega), by omega⟩
    · exact List.mem_map.mpr ⟨i, List.mem_range.mpr hi, rfl⟩
  simp [unrank, hit]

/-- When the live prefix fits the table, its weighted sum is the sum of the tiles' parts. -/
theorem prefixSum_eq {m : ℕ} (fits : c.live ≤ 2 ^ m) (x : Fin m → R) (weight : ℕ → R) :
    prefixSum x weight c.live = (c.tiles.map (Tile.weightedMass x weight)).sum := by
  rw [prefixSum, c.sum_tiles]
  congr 1
  exact List.map_congr_left fun t ht =>
    t.restrict x weight (c.aligned ht).2 ((c.fits_iff _).mpr fits t ht)

/-- The live mass is the weighted sum of the live prefix under the weight one. -/
theorem liveMass_eq {m : ℕ} (fits : c.live ≤ 2 ^ m) (x : Fin m → R) :
    c.liveMass x = prefixSum x (fun _ => 1) c.live := by
  rw [liveMass, c.prefixSum_eq fits]
  congr 1
  exact List.map_congr_left fun t _ => (t.weightedMass_one x).symm

/-- The mass of a class sums the products of the two equality weights over the ranks that
`unrank` assigns to that class. -/
theorem classMass_eq [DecidableEq α] {m : ℕ} (fits : c.live ≤ 2 ^ m) (x y : Fin m → R) (a : α) :
    c.classMass x y a =
      ∑ g ∈ Finset.range c.live,
        if ((c.unrank g).map Prod.fst) = some a then cubeWeight x g * cubeWeight y g else 0 := by
  rw [classMass, c.sum_tiles]
  have filter : ((c.tiles.filter (·.classId == a)).map (Tile.pairMass x y)).sum =
      (c.tiles.map fun t => if t.classId = a then t.pairMass x y else 0).sum := by
    induction c.tiles with
    | nil => rfl
    | cons t ts ih => by_cases h : t.classId = a <;> simp [h, ih]
  rw [filter]
  congr 1
  refine List.map_congr_left fun t ht => ?_
  rw [t.pairMass_eq x y (c.aligned ht).2 ((c.fits_iff _).mpr fits t ht), Finset.ite_sum_zero]
  refine Finset.sum_congr rfl fun i hi => ?_
  simp [c.unrank_tile ht (Finset.mem_range.mp hi)]

/-- The class-code-weighted mass sums the code of each live rank's class against its weight. -/
theorem codeMass_eq [DecidableEq α] {m : ℕ} (fits : c.live ≤ 2 ^ m) (x : Fin m → R)
    (code : α → R) :
    c.codeMass x code =
      ∑ g ∈ Finset.range c.live, ((c.unrank g).map fun p => code p.1).getD 0 * cubeWeight x g := by
  rw [codeMass, c.sum_tiles]
  congr 1
  refine List.map_congr_left fun t ht => ?_
  rw [← t.weightedMass_one x, ← t.restrict x _ (c.aligned ht).2 ((c.fits_iff _).mpr fits t ht),
    Finset.mul_sum]
  refine Finset.sum_congr rfl fun i hi => ?_
  simp [c.unrank_tile ht (Finset.mem_range.mp hi)]

end Census

/-- Masking and weighting do not commute with extension. On one coordinate at the point 2, the
extension of the product of the selector of rank 0 and the indicator of rank 1 is zero, while
the product of their two extensions is $-2$. -/
theorem separate_extensions_ne :
    prefixSum (fun _ : Fin 1 => (2 : ℚ)) (fun g => if g = 1 then 1 else 0) 1 ≠
      prefixSum (fun _ : Fin 1 => (2 : ℚ)) (fun _ => 1) 1 *
        prefixSum (fun _ : Fin 1 => (2 : ℚ)) (fun g => if g = 1 then 1 else 0) 2 := by
  norm_num [prefixSum, cubeWeight, Finset.sum_range_succ, Fin.prod_univ_one, Nat.testBit_zero,
    Nat.zero_testBit]

end BinaryJoltQed.Records.PublicTiles
