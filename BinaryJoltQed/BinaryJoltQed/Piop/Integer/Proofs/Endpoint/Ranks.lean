import BinaryJoltQed.Piop.Integer.EndpointStatements

/-!
# Reindexing native claims by the dyadic record tiles

A sum over record ranks equals the local evaluation for the selected opcode when the bits with
nonzero weight agree.
-/

namespace BinaryJoltQed.Piop.Integer

open Interactive Hosted Records Bridge Verifier.Transcript

namespace Endpoints

/-- The local indices covered by a tile, in increasing order. -/
private def tileRecords (tile : SharedTile) : List (MOpcode × ℕ) :=
  (List.range' tile.localStart (2 ^ tile.logSize)).map (Prod.mk tile.opcode)

/-- The low set bits of a count tile the corresponding suffix of its records. -/
private theorem classSuffix (op : MOpcode) (count n : ℕ) :
    (((List.range n).reverse.filter fun h => count.testBit h).map
      fun h => (⟨op, count - count % 2 ^ (h + 1), h, 0⟩ : SharedTile)).flatMap tileRecords =
    (List.range' (count - count % 2 ^ n) (count % 2 ^ n)).map (Prod.mk op) := by
  induction n with
  | zero => simp [Nat.mod_one]
  | succ n ih =>
    have rem := Nat.mod_le count (2 ^ (n + 1))
    rw [pow_succ, Nat.mod_mul] at rem
    rw [List.range_succ, List.reverse_append, List.reverse_singleton, List.singleton_append,
      List.filter_cons]
    by_cases bit : count / 2 ^ n % 2 = 1
    · have start : count - count % 2 ^ n = count - count % 2 ^ (n + 1) + 2 ^ n := by
        rw [bit, mul_one] at rem
        rw [pow_succ, Nat.mod_mul, bit, mul_one]
        omega
      simp only [Nat.testBit_eq_decide_div_mod_eq (x := count) (i := n), bit, decide_true,
        ↓reduceIte, List.map_cons, List.flatMap_cons, ih]
      unfold tileRecords
      dsimp only
      rw [start, ← List.map_append, List.range'_append_1]
      have len : 2 ^ n + count % 2 ^ n = count % 2 ^ (n + 1) := by
        rw [pow_succ, Nat.mod_mul, bit, mul_one, add_comm]
      rw [len]
    · have zero : count / 2 ^ n % 2 = 0 := by omega
      have len : count % 2 ^ (n + 1) = count % 2 ^ n := by
        rw [pow_succ, Nat.mod_mul, zero, mul_zero, add_zero]
      simp only [Nat.testBit_eq_decide_div_mod_eq (x := count) (i := n), bit,
        decide_false, Bool.false_eq_true, ↓reduceIte, ih, len]

/-- Placement changes offsets only, so a rank looks up its entry in the expanded tiles. -/
private theorem lookupPlaced (tiles : List SharedTile) (start rank : ℕ) (hr : start ≤ rank) :
    (((placeTiles start tiles).find? fun tile =>
      decide (tile.offset ≤ rank ∧ rank < tile.offset + 2 ^ tile.logSize)).map fun tile =>
        (tile.opcode, tile.localStart + (rank - tile.offset))) =
      (tiles.flatMap tileRecords)[rank - start]? := by
  induction tiles generalizing start with
  | nil => simp [placeTiles]
  | cons tile tiles ih =>
    rw [placeTiles, List.find?_cons, List.flatMap_cons]
    by_cases hit : rank < start + 2 ^ tile.logSize
    · have bound : rank - start < 2 ^ tile.logSize := by omega
      rw [List.getElem?_append_left (by simpa [tileRecords] using bound)]
      simp [hr, hit, tileRecords, List.getElem?_range' bound]
    · rw [List.getElem?_append_right (by simp [tileRecords]; omega)]
      simp only [hr, hit, and_false, decide_false, tileRecords, List.length_map,
        List.length_range', Nat.sub_sub]
      exact ih _ (by omega)

/-- The expanded tiles in the order in which the bridge looks up ranks. -/
private def placedRecords (plan : ConfiguredLayout) :=
  ((MOpcode.all.flatMap fun op => classTiles op (plan.layout.counts op)).mergeSort
    fun a b => decide (b.logSize ≤ a.logSize)).flatMap tileRecords

/-- Sorting by tile height permutes the concatenated local ranges. -/
private theorem recordsPerm (plan : ConfiguredLayout) :
    (placedRecords plan).Perm (MOpcode.all.flatMap fun op =>
      (List.range (plan.layout.counts op)).map (Prod.mk op)) := by
  unfold placedRecords
  refine (List.Perm.flatMap_right tileRecords (List.mergeSort_perm _ _)).trans ?_
  rw [List.flatMap_assoc]
  suffices h : ∀ op, (classTiles op (plan.layout.counts op)).flatMap tileRecords =
      (List.range (plan.layout.counts op)).map (Prod.mk op) by
    simp only [h, List.Perm.refl]
  intro op
  have bound : plan.layout.counts op < 2 ^ 32 := by
    rw [plan.census]
    cases plan.header.integer.toOption with
    | none => exact Nat.two_pow_pos _
    | some counts => exact UInt32.toNat_lt _
  rw [classTiles, classSuffix, Nat.mod_eq_of_lt bound, Nat.sub_self, List.range_eq_range']

/-- The contribution of a record to a claim vanishes outside its own opcode. -/
private noncomputable def contribution (claim : MEndpoint) (records : MOpcode → ℕ → MRecord)
    (entry : MOpcode × ℕ) : F128 :=
  if entry.1 = claim.opcode then
    ∑ bit, claim.weight entry.2 bit * claim.source.read (records claim.opcode entry.2) bit
  else 0

/-- Summation over the unsorted class ranges selects the endpoint's local sum. -/
private theorem sumRecords (plan : ConfiguredLayout) (claim : MEndpoint)
    (records : MOpcode → ℕ → MRecord) :
    ((placedRecords plan).map (contribution claim records)).sum = claim.evaluate plan records := by
  rw [((recordsPerm plan).map _).sum_eq, List.map_flatMap, List.flatMap_def, List.sum_flatten,
    List.map_map]
  have present : claim.opcode ∈ MOpcode.all := by
    rcases claim.opcode with op | op <;> cases op <;> decide
  rw [← List.sum_toFinset _ (show MOpcode.all.Nodup by decide), Finset.sum_eq_single_of_mem
    claim.opcode (List.mem_toFinset.mpr present)]
  · simp only [Function.comp_apply, List.map_map]
    rw [← List.sum_toFinset _ List.nodup_range, List.toFinset_range]
    simp [Function.comp_def, contribution, MEndpoint.evaluate]
  · intro op _ different
    simp [Function.comp_def, contribution, different]

/-- A weighted lookup over a padded domain sums precisely the entries of the list. -/
private theorem sumLookup {α : Type} (xs : List α) (f : α → F128) (capacity : ℕ)
    (fits : xs.length ≤ capacity) :
    (∑ i : Fin capacity, (xs[i.val]?.map f).getD 0) = (xs.map f).sum := by
  rw [Fin.sum_univ_eq_sum_range (fun i => (xs[i]?.map f).getD 0)]
  rw [← Finset.sum_subset (Finset.range_mono fits), ← Fin.sum_univ_eq_sum_range]
  · rw [← List.sum_ofFn, ← List.ofFn_get xs, List.map_ofFn]
    simp [Function.comp_def]
  · intro i _ outside
    simp only [Finset.mem_range, not_lt] at outside
    simp [List.getElem?_eq_none outside]

/-- A virtual claim over ranks is the local evaluation when the weighted bits agree. -/
theorem virtualEvaluationOfSize (logRecords live : ℕ) (live_le : live ≤ 2 ^ logRecords)
    (layout : ConfiguredLayout) (claim : MEndpoint)
    (records : MOpcode → ℕ → MRecord)
    (table : Fin (2 ^ logRecords) → Fin (2 ^ wordBits) → F128)
    (count : live = (MOpcode.all.map layout.layout.counts).sum)
    (agree : ∀ rank : Fin (2 ^ logRecords), rank.val < live →
      ∀ index, layout.rankRecord rank.val = some (claim.opcode, index) →
      ∀ bit, claim.weight index bit ≠ 0 →
        table rank bit = claim.source.read (records claim.opcode index) bit) :
    virtualClaim (fun rank => claim.onTiles layout rank) table = claim.evaluate layout records := by
  have len : (placedRecords layout).length = live := by
    rw [(recordsPerm layout).length_eq, List.length_flatMap, count]
    simp
  have lookup (rank : ℕ) : layout.rankRecord rank = (placedRecords layout)[rank]? := by
    unfold ConfiguredLayout.rankRecord recordTiles placedRecords
    rw [lookupPlaced _ _ _ (Nat.zero_le _), Nat.sub_zero]
  rw [← sumRecords, ← sumLookup _ _ _ (len.le.trans live_le)]
  refine Finset.sum_congr rfl fun rank _ => ?_
  rw [← lookup]
  unfold MEndpoint.onTiles
  cases found : layout.rankRecord rank with
  | none => simp [found]
  | some entry =>
    obtain ⟨op, index⟩ := entry
    by_cases same : op = claim.opcode
    · subst op
      have hr : rank.val < live := by
        by_contra! outside
        rw [lookup, List.getElem?_eq_none (len.le.trans outside)] at found
        contradiction
      simp only [found, ↓reduceIte, Option.map_some, Option.getD_some, contribution]
      refine Finset.sum_congr rfl fun bit _ => ?_
      by_cases zero : claim.weight index bit = 0
      · simp [zero]
      · rw [agree rank hr index found bit zero]
    · simp [found, same, contribution]

/-- A virtual claim over ranks is the local evaluation when the weighted bits agree. -/
theorem virtualEvaluation {bundle : OracleBundle} (view : BridgeView bundle)
    (layout : ConfiguredLayout) (claim : MEndpoint)
    (records : MOpcode → ℕ → MRecord)
    (table : Fin (2 ^ view.logRecords) → Fin (2 ^ wordBits) → F128)
    (live : view.live = (MOpcode.all.map layout.layout.counts).sum)
    (agree : ∀ rank : Fin (2 ^ view.logRecords), rank.val < view.live →
      ∀ index, layout.rankRecord rank.val = some (claim.opcode, index) →
      ∀ bit, claim.weight index bit ≠ 0 →
        table rank bit = claim.source.read (records claim.opcode index) bit) :
    virtualClaim (fun rank => claim.onTiles layout rank) table = claim.evaluate layout records :=
  virtualEvaluationOfSize view.logRecords view.live view.live_le layout claim records table live agree

end Endpoints

end BinaryJoltQed.Piop.Integer
