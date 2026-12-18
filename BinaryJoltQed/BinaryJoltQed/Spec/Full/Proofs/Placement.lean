import BinaryJoltQed.Spec.Full.Proofs.Header
import BinaryJoltQed.Spec.Full.Defs.Placement

/-!
# Facts about the dyadic placement

The spans of a capacity `B` strictly decrease, have total size `B`, and their ranges are aligned and
tile `[0, B)`. The domain height is the least power of two at least `B`. For positive `B` it is
below `2B`. Every rank below the height is occupied, padding or virtual, and the occupied ranks come
first. The M reservation holds every M capacity, and the M records in use fit the reserved ones.

## Main results

* `capacitySpans_sorted`, `capacitySpans_sum`: the spans of a capacity.
* `capacityRanges_aligned`, `capacityRanges_cover`: the ranges tile the reserved ranks.
* `le_domainHeight`, `domainHeight_lt`: the domain height.
* `rankRole_eq_live_iff`, `rankRole_eq_virtual_iff`: the rank roles.
* `IntegerReservation.sum_le_ranks`: the M reservation.
* `integerLive_le_integerReserved`: the M records in use.
-/

namespace BinaryJoltQed.Full

/-- The span exponents of a capacity strictly decrease. -/
theorem capacitySpans_sorted (count : ℕ) : (capacitySpans count).Pairwise (· > ·) := by
  rw [capacitySpans, List.pairwise_reverse]
  exact List.pairwise_lt_range.filter _

/-- The spans of a capacity hold exactly `count` items. -/
theorem capacitySpans_sum (count : ℕ) : ((capacitySpans count).map (2 ^ ·)).sum = count := by
  have lowBits (k : ℕ) :
      (((List.range k).filter count.testBit).map (2 ^ ·)).sum = count % 2 ^ k := by
    induction k with
    | zero => simp [Nat.mod_one]
    | succ k ih =>
      rw [List.range_succ, List.filter_append, List.map_append, List.sum_append, ih,
        Nat.mod_pow_succ]
      rcases Nat.mod_two_eq_zero_or_one (count / 2 ^ k) with digit | digit <;>
        simp [Nat.testBit_eq_decide_div_mod_eq, digit]
  rw [capacitySpans, List.map_reverse, List.sum_reverse, lowBits, bitWidth_eq_size,
    Nat.mod_eq_of_lt (Nat.lt_size_self _)]

/-- Consecutive ranges with the given exponents, beginning at `start`. -/
private def rangesFrom (start : ℕ) : List ℕ → List (ℕ × ℕ)
  | [] => []
  | e :: es => (start, e) :: rangesFrom (start + 2 ^ e) es

/-- The accumulator of the placement fold is a prefix of the consecutive ranges. -/
private theorem capacityRanges_eq_rangesFrom (count : ℕ) :
    capacityRanges count = rangesFrom 0 (capacitySpans count) := by
  have fold (es : List ℕ) (start : ℕ) (acc : List (ℕ × ℕ)) :
      (es.foldl (fun state e => (state.1 + 2 ^ e, state.2 ++ [(state.1, e)]))
        (start, acc)).2 = acc ++ rangesFrom start es := by
    induction es generalizing start acc with
    | nil => simp [rangesFrom]
    | cons e es ih => simp [rangesFrom, ih]
  exact fold _ 0 []

/-- Each step preserves alignment for all smaller spans that remain. -/
private theorem rangesFrom_aligned (es : List ℕ) (sorted : es.Pairwise (· > ·))
    (start : ℕ) (aligned : ∀ e ∈ es, 2 ^ e ∣ start) :
    ∀ range ∈ rangesFrom start es, 2 ^ range.2 ∣ range.1 := by
  induction es generalizing start with
  | nil => simp [rangesFrom]
  | cons e es ih =>
    obtain ⟨smaller, sortedTail⟩ := List.pairwise_cons.mp sorted
    obtain ⟨head, tail⟩ := List.forall_mem_cons.mp aligned
    rw [rangesFrom, List.forall_mem_cons]
    exact ⟨head, ih sortedTail _ fun i hi =>
      dvd_add (tail i hi) (pow_dvd_pow 2 (smaller i hi).le)⟩

/-- Each range starts at a multiple of its size. -/
theorem capacityRanges_aligned (count : ℕ) :
    ∀ range ∈ capacityRanges count, 2 ^ range.2 ∣ range.1 := by
  rw [capacityRanges_eq_rangesFrom]
  exact rangesFrom_aligned _ (capacitySpans_sorted count) 0 (by simp)

/-- Consecutive ranges partition the interval from their initial offset to their total endpoint. -/
private theorem rangesFrom_cover (es : List ℕ) (start : ℕ) :
    (∀ r ∈ rangesFrom start es, start ≤ r.1 ∧ r.1 + 2 ^ r.2 ≤ start + (es.map (2 ^ ·)).sum) ∧
      ∀ rank, start ≤ rank → rank < start + (es.map (2 ^ ·)).sum →
        ∃! r, r ∈ rangesFrom start es ∧ r.1 ≤ rank ∧ rank < r.1 + 2 ^ r.2 := by
  induction es generalizing start with
  | nil => simp [rangesFrom]
  | cons e es ih =>
    obtain ⟨bounds, cover⟩ := ih (start + 2 ^ e)
    rw [rangesFrom, List.map_cons, List.sum_cons, ← Nat.add_assoc]
    constructor
    · rw [List.forall_mem_cons]
      exact ⟨⟨le_rfl, Nat.le_add_right _ _⟩, fun r hr =>
        ⟨le_trans (Nat.le_add_right _ _) (bounds r hr).1, (bounds r hr).2⟩⟩
    intro rank lo hi
    by_cases first : rank < start + 2 ^ e
    · refine ⟨(start, e), ⟨List.mem_cons_self, lo, first⟩, ?_⟩
      rintro r ⟨hr, left, _⟩
      exact (List.mem_cons.mp hr).resolve_right fun tail =>
        first.not_ge ((bounds r tail).1.trans left)
    · obtain ⟨r, ⟨hr, left, right⟩, unique⟩ := cover rank (le_of_not_gt first) hi
      refine ⟨r, ⟨List.mem_cons_of_mem _ hr, left, right⟩, ?_⟩
      rintro s ⟨hs, sl, sr⟩
      rcases List.mem_cons.mp hs with rfl | tail
      · exact (first sr).elim
      · exact unique s ⟨tail, sl, sr⟩

/-- Each rank below the capacity lies in exactly one range, and no range reaches past it. -/
theorem capacityRanges_cover (count : ℕ) :
    (∀ range ∈ capacityRanges count, range.1 + 2 ^ range.2 ≤ count) ∧
      ∀ rank < count, ∃! range, range ∈ capacityRanges count ∧
        range.1 ≤ rank ∧ rank < range.1 + 2 ^ range.2 := by
  rw [capacityRanges_eq_rangesFrom]
  have cover := rangesFrom_cover (capacitySpans count) 0
  rw [capacitySpans_sum, Nat.zero_add] at cover
  exact ⟨fun range hr => (cover.1 range hr).2, fun rank => cover.2 rank (Nat.zero_le _)⟩

/-- The domain holds every reserved rank. -/
theorem le_domainHeight (capacity : ℕ) : capacity ≤ domainHeight capacity := by
  exact le_two_pow_clog2 capacity

/-- The domain is less than twice a positive capacity. -/
theorem domainHeight_lt {capacity : ℕ} (h : 0 < capacity) :
    domainHeight capacity < 2 * capacity := by
  rw [domainHeight, clog2_eq_clog]
  cases he : Nat.clog 2 capacity with
  | zero => simp; omega
  | succ e =>
    have lower := Nat.pow_lt_of_lt_clog (show e < Nat.clog 2 capacity by omega)
    rw [pow_succ', Nat.mul_lt_mul_left (by decide : 0 < 2)]
    exact lower

/-- A rank is occupied exactly when it is below the record count. -/
theorem rankRole_eq_live_iff (live reserved rank : ℕ) :
    rankRole live reserved rank = .live ↔ rank < live := by
  unfold rankRole; split_ifs <;> simp_all

/-- When the record count fits the reservation, a rank is virtual exactly when it is at or above
the reserved ranks. -/
theorem rankRole_eq_virtual_iff {live reserved : ℕ} (h : live ≤ reserved) (rank : ℕ) :
    rankRole live reserved rank = .virtual ↔ reserved ≤ rank := by
  unfold rankRole; split_ifs <;> simp_all; omega

/-- The shared M ranks hold every M capacity. -/
theorem IntegerReservation.sum_le_ranks (reservation : IntegerReservation) :
    ((List.finRange 13).map reservation.capacities).sum ≤ reservation.ranks := by
  unfold IntegerReservation.ranks
  split
  · exact le_two_pow_clog2 reservation.total
  · exact le_rfl

/-- Over valid entries, the M records in use fit the reserved M records. -/
theorem integerLive_le_integerReserved {entries : RecordEntries} (hvalid : entries.valid = true) :
    integerLive entries ≤ integerReserved entries := by
  unfold integerLive integerReserved
  refine List.sum_le_sum fun opcode _ => ?_
  unfold RecordEntries.liveCount RecordEntries.capacityOf
  cases he : entries.get (.m opcode) with
  | none => exact le_rfl
  | some entry =>
    have valid := RecordEntries.valid_of_get hvalid he
    simp only [RecordEntry.valid, Bool.and_eq_true, decide_eq_true_eq] at valid
    exact valid.2

end BinaryJoltQed.Full
