import BinaryJoltQed.Piop.Straddle.Projection
import BinaryJoltQed.Records.PublicTiles.Proofs.Rank

/-!
# Facts about the committed projection of crossing records

The honest arrangement fills exactly the live ranks, and the record at a live rank has the class
of the tile that covers it. Read in rank order, the live rows are the projections of the honest
records up to order, each paired with its own class. The stored inactive ranks hold the blank
row. A projected row with the record's class, old words and source lifts back to the record, and
the committed increment holds each lane's increment bits.

## Main results

* `arrange_isSome_iff`, `arrange_pair`: the arrangement and the class of each rank.
* `arrange_perm`: the arranged records are the records up to order.
* `honestRow_live`, `honestRow_of_live_le`: the honest rows on and above the live prefix.
* `honest_live_perm`, `live_perm_of_rows`: the live rows of the honest table and of any table
  that agrees with it on the live ranks.
* `Projected.lift_project`, `deltaPair_getLsbD`: the projection keeps the pointers and increment.
-/

namespace BinaryJoltQed.Piop.Straddle

open BinaryJoltQed.Rv64i BinaryJoltQed.Bytecode
open BinaryJoltQed.Records.PublicTiles

variable {family : Family} {census : Census (Fin family.flagCount)}
  {records : List StraddleRecord}

/-- Every record of class `h` has the pair of `h`. -/
theorem classRecords_pair {h : Fin family.flagCount} {record : StraddleRecord}
    (mem : record ∈ classRecords family h records) : record.pair = family.pair h :=
  of_decide_eq_true (List.mem_filter.mp mem).2

/-- The record at a rank has the class of the tile covering that rank. -/
theorem arrange_pair {g i : ℕ} {h : Fin family.flagCount} {record : StraddleRecord}
    (tile : census.unrank g = some (h, i)) (found : arrange family census records g = some record) :
    record.pair = family.pair h := by
  rw [arrange, tile, Option.bind_some] at found
  exact classRecords_pair (List.mem_of_getElem? found)

/-- With matching counts, a rank holds a record exactly when it is live. -/
theorem arrange_isSome_iff (counts : CountsMatch family census records) (g : ℕ) :
    (arrange family census records g).isSome ↔ g < census.live := by
  rw [← census.unrank_isSome_iff, arrange]
  cases tile : census.unrank g with
  | none => simp
  | some p =>
    obtain ⟨h, i⟩ := p
    simp [counts.2 h, census.unrank_lt tile]

private theorem unrank_perm (census : Census (Fin family.flagCount)) :
    ((List.range census.live).filterMap census.unrank).Perm
      (census.order.flatMap fun h => (List.range (census.count h)).map (Prod.mk h)) := by
  have distinct := census.records_perm.nodup_iff.mp census.records_nodup
  apply List.Perm.symm
  refine (List.subperm_of_subset distinct ?_).perm_of_length_le ?_
  · rintro ⟨h, i⟩ mem
    have bound : i < census.count h := by simpa [census.complete] using mem
    obtain ⟨g, rank⟩ := Option.isSome_iff_exists.mp ((census.rank_isSome_iff h i).mpr bound)
    have tile := census.unrank_rank rank
    have live := (census.unrank_isSome_iff g).mp (Option.isSome_iff_exists.mpr ⟨_, tile⟩)
    exact List.mem_filterMap.mpr ⟨g, List.mem_range.mpr live, tile⟩
  · apply (List.length_filterMap_le _ _).trans
    simp [List.length_flatMap, Census.live]

private theorem classRecords_perm (counts : CountsMatch family census records) :
    (census.order.flatMap fun h => classRecords family h records).Perm records := by
  classical
  have distinct : family.pairs.Nodup := by cases family <;> decide
  apply List.perm_iff_count.mpr
  intro record
  by_cases mem : record ∈ records
  · obtain ⟨h, pair⟩ : ∃ h, family.pair h = record.pair :=
      List.mem_iff_get.mp (counts.1 record mem)
    rw [List.count_flatMap, ← List.sum_toFinset _ census.distinct]
    simp only [Function.comp_def]
    rw [Finset.sum_eq_single_of_mem h (List.mem_toFinset.mpr (census.complete h))]
    · apply List.count_filter
      exact decide_eq_true pair.symm
    · intro k _ ne
      apply List.count_eq_zero.mpr
      intro hk
      exact ne (distinct.get_inj_iff.mp ((classRecords_pair hk).symm.trans pair.symm))
  · rw [List.count_eq_zero.mpr mem, List.count_eq_zero]
    intro hit
    obtain ⟨_, _, found⟩ := List.mem_flatMap.mp hit
    exact mem (List.mem_filter.mp found).1

/-- With matching counts, the records at the live ranks, in rank order, are the records up to
order. Each record has exactly one class, and the ranks of that class enumerate its records. -/
theorem arrange_perm (counts : CountsMatch family census records) :
    ((List.range census.live).filterMap (arrange family census records)).Perm records := by
  let lookup := fun (p : Fin family.flagCount × ℕ) => (classRecords family p.1 records)[p.2]?
  have perm := (unrank_perm (family := family) census).filterMap lookup
  rw [List.filterMap_filterMap, List.filterMap_flatMap] at perm
  refine perm.trans ((List.Perm.of_eq ?_).trans (classRecords_perm counts))
  apply List.flatMap_congr
  intro h _
  rw [List.filterMap_map, ← counts.2 h]
  exact List.filterMap_range_getElem? (xs := classRecords family h records)

/-- At a live rank the honest row is the projection of the record of that rank's class. -/
theorem honestRow_live (counts : CountsMatch family census records) {g i : ℕ}
    {h : Fin family.flagCount} (tile : census.unrank g = some (h, i)) :
    ∃ record ∈ classRecords family h records,
      arrange family census records g = some record ∧
        honestRow family census records g = project family record := by
  have bound : i < (classRecords family h records).length := by
    rw [counts.2 h]
    exact census.unrank_lt tile
  have found : arrange family census records g = some (classRecords family h records)[i] := by
    rw [arrange, tile, Option.bind_some]
    exact getElem?_pos (classRecords family h records) i bound
  exact ⟨_, List.getElem_mem bound, found, by rw [honestRow, found]; rfl⟩

/-- From the live count on, the honest row is blank: the stored inactive ranks and the suffix. -/
theorem honestRow_of_live_le (counts : CountsMatch family census records) {g : ℕ}
    (high : census.live ≤ g) : honestRow family census records g = Projected.blank family := by
  have empty := Option.not_isSome_iff_eq_none.mp
    (mt (arrange_isSome_iff counts g).mp (Nat.not_lt.mpr high))
  rw [honestRow, empty]
  rfl

/-- **The honest live rows**: each live row of the honest table, with its public class, is the
projection of one honest record with that record's class, and every honest record appears once. -/
theorem honest_live_perm (counts : CountsMatch family census records) (ranks logRecords : ℕ) :
    (Table.live ⟨census, ranks, logRecords, honestRow family census records⟩).Perm
      (records.map fun record => (record.pair, project family record)) := by
  refine List.Perm.trans (List.Perm.of_eq ?_)
    ((arrange_perm counts).map fun record => (record.pair, project family record))
  rw [Table.live, List.map_filterMap]
  apply List.filterMap_congr
  intro g hg
  obtain ⟨⟨h, i⟩, tile⟩ := Option.isSome_iff_exists.mp
    ((census.unrank_isSome_iff g).mpr (List.mem_range.mp hg))
  obtain ⟨record, mem, found, row⟩ := honestRow_live counts tile
  simp only [tile, Option.map_some, found, row, classRecords_pair mem]

/-- A table whose live rows are the honest rows has the projected records as its live rows. -/
theorem live_perm_of_rows {table : Table family}
    (counts : CountsMatch family table.census records)
    (rows : ∀ g < table.census.live, table.row g = honestRow family table.census records g) :
    table.live.Perm (records.map fun record => (record.pair, project family record)) := by
  have same : table.live =
      Table.live ⟨table.census, table.ranks, table.logRecords,
        honestRow family table.census records⟩ := by
    unfold Table.live
    apply List.filterMap_congr
    intro g hg
    simp only [rows g (List.mem_range.mp hg)]
  rw [same]
  exact honest_live_perm counts _ _

/-- Lifting the projection with the record's class, old words and source gives the record back. -/
theorem Projected.lift_project (record : StraddleRecord) :
    (project family record).lift record.pair record.straddling record.oldLow record.oldHigh
      record.source = record := by
  cases record
  rfl

/-- Bit $64\ell + z$ of the committed increment pair is bit $z$ of lane $\ell$. -/
theorem deltaPair_getLsbD (record : StraddleRecord) (lane : Fin 2) {z : ℕ} (hz : z < 64) :
    (deltaPair record).getLsbD (64 * lane.val + z) = (record.increment lane).getLsbD z := by
  rw [deltaPair, BitVec.getLsbD_append]
  fin_cases lane <;> simp [hz]

end BinaryJoltQed.Piop.Straddle
