import BinaryJoltQed.Piop.Integer.Records.Proofs.Bridge

/-!
# Ranks in the separate upper advice segment

Counting the preceding wide tiles gives each active upper word a unique compact slot within the
separate upper segment. The slot then selects one of its dyadic rectangles.
-/

namespace BinaryJoltQed.Piop.Integer.Records

open private tileRecords records_perm mem_records placed_index from
  BinaryJoltQed.Piop.Integer.Records.Proofs.Bridge

/-- The list for the upper segment discards the narrow records from the shared order. -/
private def wideRecords (tiles : List SharedTile) : List (MOpcode × ℕ) :=
  (tiles.flatMap tileRecords).filter fun entry => entry.1.width == 64

/-- A tile contributes either all of its local records or none. -/
private theorem wide_cons (t : SharedTile) (ts : List SharedTile) :
    wideRecords (t :: ts) =
      (if t.opcode.width = 64 then tileRecords t else []) ++ wideRecords ts := by
  unfold wideRecords
  by_cases width : t.opcode.width = 64 <;>
    simp [List.filter_append, tileRecords, List.filter_map, Function.comp_def, width]

/-- The number of retained records fits the allocated number of upper halves. -/
private theorem wide_length (p : RecordPlacement) (ha : p.Admitted) :
    (wideRecords (canonicalTiles p.counts)).length ≤ p.wideCount := by
  unfold wideRecords
  rw [((records_perm p.counts).filter _).length_eq]
  apply le_trans _ (show ((MOpcode.all.filter fun op => op.width == 64).map p.counts).sum ≤
      p.wideCount from List.sum_le_sum fun op _ => ha.2.2.2.2.2.2.1.1 op)
  induction MOpcode.all with
  | nil => simp
  | cons op ops ih =>
    cases width : (op.width == 64) <;>
      simp [List.filter_append, List.filter_map, Function.comp_def, width, ih]

/-- Counting preceding wide tiles gives the index in the filtered list. -/
private theorem wide_index (tiles : List SharedTile) (start : ℕ) (t : SharedTile)
    (mem : t ∈ placeTiles start tiles) (wide : t.opcode.width = 64)
    (j : ℕ) (hj : j < 2 ^ t.logSize) :
    let earlier := ((placeTiles start tiles).takeWhile fun u => u.offset < t.offset).filter
      fun u => u.opcode.width == 64
    (wideRecords (placeTiles start tiles))[(earlier.map fun u => 2 ^ u.logSize).sum + j]? =
      some (t.opcode, t.localStart + j) := by
  induction tiles generalizing start with
  | nil => simp [placeTiles] at mem
  | cons head rest ih =>
    rw [placeTiles, List.mem_cons] at mem
    rw [placeTiles, wide_cons]
    rcases mem with rfl | mem
    · change head.opcode.width = 64 at wide
      change j < 2 ^ head.logSize at hj
      simp only [lt_self_iff_false, decide_false, List.takeWhile_cons, Bool.false_eq_true,
        ↓reduceIte, List.filter_nil, List.map_nil, List.sum_nil, zero_add, wide]
      rw [List.getElem?_append_left (by simpa [tileRecords] using hj)]
      simp [tileRecords, List.getElem?_range hj]
    · have later := (placed_index _ _ t mem j hj).1
      have lt : start < t.offset := by have := Nat.two_pow_pos head.logSize; omega
      specialize ih _ mem
      by_cases keep : head.opcode.width = 64
      · simp only [List.takeWhile_cons, lt, decide_true, ↓reduceIte, List.filter_cons, keep,
          beq_self_eq_true, List.map_cons, List.sum_cons, add_assoc]
        rw [List.getElem?_append_right (by simp [tileRecords])]
        simpa only [tileRecords, List.length_map, List.length_range, Nat.add_sub_cancel_left]
          using ih
      · simp [lt, keep, ih]

/-- The separate upper rank is in bounds and uniquely identifies a wide live record. -/
theorem upper_lookup (p : RecordPlacement) (ha : p.Admitted) :
    ∃ lookup : ℕ → Option (MOpcode × ℕ), ∀ op i, i < p.counts op → op.width = 64 →
      (p.recordRanks op i).2 < p.wideCount ∧ lookup (p.recordRanks op i).2 = some (op, i) := by
  let entries := wideRecords (canonicalTiles p.counts)
  refine ⟨fun r => entries[r]?, ?_⟩
  intro op i hi wide
  suffices get : entries[(p.recordRanks op i).2]? = some (op, i) from
    ⟨(List.getElem?_eq_some_iff.mp get).choose.trans_le (wide_length p ha), get⟩
  dsimp only [RecordPlacement.recordRanks]
  split
  · rename_i miss
    obtain ⟨t, ht, hit⟩ := List.mem_flatMap.mp ((mem_records _ _ _).mpr hi)
    obtain ⟨j, hj, heq⟩ := List.mem_map.mp hit
    simp only [Prod.mk.injEq] at heq
    have bound := List.mem_range.mp hj
    exact False.elim (List.find?_eq_none.mp miss t ht (by simp [heq.1]; omega))
  · rename_i t found
    have hit := List.find?_some found
    simp only [decide_eq_true_eq] at hit
    obtain ⟨opcode, lo, high⟩ := hit
    have get := wide_index _ 0 t (List.mem_of_find?_eq_some found)
      ((congrArg MOpcode.width opcode).trans wide) (i - t.localStart) (by omega)
    rw [Nat.add_sub_of_le lo, opcode] at get
    exact get

end BinaryJoltQed.Piop.Integer.Records
