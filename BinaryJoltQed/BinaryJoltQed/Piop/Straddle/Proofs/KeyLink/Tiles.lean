import BinaryJoltQed.Piop.Straddle.KeyLink
import BinaryJoltQed.Records.PublicTiles.Proofs.Mass

/-!
# The record side of the key link by tiles

The record members evaluate the record side of the key link from the public tiles: one mass per
tile for the class part and the committed base word on the live ranks. The joint tile mass is
the extension of the pointwise product of the live selector and the equality weight; at a
Boolean point it reads the equality weight of a live rank and zero elsewhere.

## Main results

* `cubeWeight_rankPoint`: the equality weight at a Boolean point is the indicator of its rank.
* `jointTileMass_eq`, `jointTileMass_rankPoint`: **joint tile evaluation**.
* `classKeySum_eq`: the public class sum as a rank sum.
* `keyRecordSum_eq_linkTableTarget`: the record side of the key link is the `LinkTable` target.
-/

namespace BinaryJoltQed.Piop.Straddle

open scoped BigOperators
open BinaryJoltQed.Records.PublicTiles
open BinaryJoltQed.Verifier.Transcript (F128)

section Ring

variable {F : Type} [CommRing F]

/-- The equality weight at the Boolean point of rank `g` is the indicator of `g` on the cube. -/
theorem cubeWeight_rankPoint {m g h : ℕ} (hg : g < 2 ^ m) (hh : h < 2 ^ m) :
    cubeWeight (rankPoint m g : Fin m → F) h = if g = h then 1 else 0 := by
  unfold cubeWeight
  split
  · subst h
    apply Finset.prod_eq_one
    intro k _
    cases bit : g.testBit k <;> simp [rankPoint, bit]
  · rename_i ne
    have different : ∃ k : Fin m, g.testBit k ≠ h.testBit k := by
      by_contra! same
      apply ne
      apply Nat.eq_of_testBit_eq
      intro i
      by_cases hi : i < m
      · exact same ⟨i, hi⟩
      · have le := Nat.pow_le_pow_right (by decide : 0 < 2) (le_of_not_gt hi)
        rw [Nat.testBit_lt_two_pow (hg.trans_le le), Nat.testBit_lt_two_pow (hh.trans_le le)]
    obtain ⟨k, hk⟩ := different
    apply Finset.prod_eq_zero (Finset.mem_univ k)
    cases a : g.testBit k <;> cases b : h.testBit k <;> simp [rankPoint, a, b] at hk ⊢

/-- **Joint tile evaluation.** The joint tile mass is the sum over the live ranks of the product
of the two equality weights.
`crates/binary-jolt-verifier/src/bitz/bridge/weights/tiles.rs::weighted_tile_mass` -/
theorem jointTileMass_eq {α : Type} [DecidableEq α] {m : ℕ} (census : Census α)
    (fits : census.live ≤ 2 ^ m) (u τ : Fin m → F) :
    jointTileMass census u τ =
      ∑ g ∈ Finset.range census.live, cubeWeight u g * cubeWeight τ g := by
  rw [jointTileMass, ← List.toFinset_range, List.sum_toFinset _ List.nodup_range,
    ← census.cover, List.map_flatMap, List.flatMap_def, List.sum_flatten, List.map_map]
  refine congrArg List.sum (List.map_congr_left fun t ht => ?_)
  simp only [Function.comp_apply, Tile.ranks, List.map_map]
  rw [← List.sum_toFinset _ List.nodup_range, List.toFinset_range]
  exact t.pairMass_eq u τ (census.aligned ht).2 ((census.fits_iff _).mpr fits t ht)

/-- At the Boolean point of rank `g`, the joint tile mass is $\mathrm{eq}(u, g)$ on a live rank
and zero elsewhere: the extension of the product of the selector and the weight. -/
theorem jointTileMass_rankPoint {α : Type} [DecidableEq α] {m g : ℕ} (census : Census α)
    (fits : census.live ≤ 2 ^ m) (u : Fin m → F) (hg : g < 2 ^ m) :
    jointTileMass census u (rankPoint m g) = if g < census.live then cubeWeight u g else 0 := by
  rw [jointTileMass_eq census fits]
  trans ∑ h ∈ Finset.range census.live, if g = h then cubeWeight u h else 0
  · refine Finset.sum_congr rfl fun h hh => ?_
    rw [cubeWeight_rankPoint hg ((Finset.mem_range.mp hh).trans_le fits), mul_ite, mul_one,
      mul_zero]
  · simp only [Finset.sum_ite_eq, Finset.mem_range]

end Ring

variable {family : Family}

/-- The public class sum is the class key of each live rank's class against its weight. -/
theorem classKeySum_eq {m : ℕ} (census : Census (Fin family.flagCount))
    (fits : census.live ≤ 2 ^ m) (α : KeyCoefficients F128) (b : Fin 6 → F128)
    (u : Fin m → F128) :
    classKeySum census α b u =
      ∑ g ∈ Finset.range census.live,
        cubeWeight u g * ((census.unrank g).map fun p => classKey family α b p.1).getD 0 := by
  rw [classKeySum, census.codeMass_eq fits]
  exact Finset.sum_congr rfl fun _ _ => mul_comm _ _

/-- **The record side is the `LinkTable` target.** The key link's record side of a decoded table
is the public class sum plus $\alpha_A$ times the base sum, as the record members compute it.
`crates/binary-jolt-verifier/src/stages/reduce/ports/straddle.rs::StraddleReads::bind` -/
theorem keyRecordSum_eq_linkTableTarget (table : Table family)
    (fits : table.census.live ≤ 2 ^ table.logRecords) (α : KeyCoefficients F128)
    (b : Fin 6 → F128) (u : Fin table.logRecords → F128) :
    keyRecordSum table.records table.recordCode (table.recordAddress b) α u =
      linkTableTarget table α b u := by
  change (∑ g ∈ Finset.range table.census.live,
    cubeWeight u g * α.combine (table.recordCode g) (table.recordAddress b g)) = _
  rw [linkTableTarget, classKeySum_eq table.census fits, baseKeySum, Finset.mul_sum,
    ← Finset.sum_add_distrib]
  refine Finset.sum_congr rfl fun g hg => ?_
  obtain ⟨p, hp⟩ := Option.isSome_iff_exists.mp
    ((table.census.unrank_isSome_iff g).mpr (Finset.mem_range.mp hg))
  simp only [Table.recordCode, Table.recordAddress, Table.pairAt, hp, Option.map_some,
    Option.getD_some, classKey, KeyCoefficients.combine]
  ring

end BinaryJoltQed.Piop.Straddle
