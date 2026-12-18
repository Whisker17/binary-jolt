import BinaryJoltQed.Piop.Integer.Records.Proofs.Selected.Layout

/-!
# The M suffix of the joint placement

The shared word uses one extra coordinate when the halves interleave. In a separate
layout the high halves occupy one rectangle per dyadic span of the reserved wide records,
between the words and the pointers.

## Main definitions

* `RecordPlacement.UsesSuffix` identifies the physical M rectangles.
* `Spec.integerSegments` gives their sizes in allocator order.

## Main results

* `selected_suffix` recovers the ranks, words and pointer rectangles in their original order.
-/

namespace BinaryJoltQed.Piop.Integer.Records

open Protocol.Layout

/-- The opcode order visits every class capacity once. -/
theorem census_sum (p : RecordPlacement) {capacities : Fin Verifier.mClassCount → ℕ}
    (capacity : p.capacity = fun op => capacities op.index) :
    (MOpcode.all.map p.capacity).sum = ∑ op, capacities op := by
  let index : MOpcode → Fin Verifier.mClassCount := MOpcode.index
  have indices : MOpcode.all.map index = List.finRange Verifier.mClassCount := by decide
  rw [capacity, show MOpcode.all.map (fun op => capacities op.index) =
      (MOpcode.all.map index).map capacities by rw [List.map_map]; rfl,
    indices, ← List.sum_toFinset _ (List.nodup_finRange _)]
  simp

/-- The opcode order visits every header count once. -/
theorem counts_sum (p : RecordPlacement) :
    (MOpcode.all.map p.counts).sum = ∑ op, p.header.integerCount op :=
  census_sum (capacities := p.header.integerCount) { p with capacity := p.counts } rfl

/-- The active records fit the reserved ranks. -/
theorem counts_le_ranks (p : RecordPlacement) (bound : ∀ op, p.counts op ≤ p.capacity op) :
    (MOpcode.all.map p.counts).sum ≤ p.ranks := by
  have le : (MOpcode.all.map p.counts).sum ≤ (MOpcode.all.map p.capacity).sum :=
    List.sum_le_sum fun op _ => bound op
  refine le.trans ?_
  rw [RecordPlacement.ranks]
  split
  · exact Nat.le_pow_clog (by decide) _
  · exact le_rfl

/-- The frontier bounds the widest digit and the total number of stored indicators. -/
private theorem pointer_bounds {t chunks : ℕ} (allowed : chunks ∈ Spec.pointerFrontier t) :
    1 ≤ chunks ∧ chunks ≤ min 12 t ∧
    (∀ width ∈ balancedWidths t chunks, 1 ≤ width ∧ width ≤ 12) ∧
    Spec.pointerCells t chunks ≤ 512 := by
  obtain ⟨member, bound⟩ := List.mem_filter.mp
    (List.mem_filter.mp (List.mem_reverse.mp allowed)).1
  simp only [Bool.and_eq_true, decide_eq_true_eq] at bound
  have limits : 1 ≤ chunks ∧ chunks ≤ min 12 t := by
    obtain ⟨i, limit, rfl⟩ := List.mem_range'.mp member
    omega
  refine ⟨limits.1, limits.2, ?_, bound.2⟩
  intro width member
  obtain ⟨i, _, rfl⟩ := List.mem_map.mp member
  have low := Nat.le_div_iff_mul_le limits.1 |>.mpr
    (show 1 * chunks ≤ t by rw [one_mul]; exact le_trans limits.2 (min_le_right _ _))
  have high : t / chunks < 13 := (Nat.div_lt_iff_lt_mul limits.1).mpr (by omega)
  split
  · rename_i digit
    have smaller : t / chunks < 12 := by
      apply (Nat.div_lt_iff_lt_mul limits.1).mpr
      have ne : t ≠ 12 * chunks := by
        intro he
        rw [he, Nat.mul_mod_left] at digit
        omega
      omega
    omega
  · omega

/-- Both span enumerations visit the set bits from high to low. -/
private theorem exponents (n : ℕ) : dyadicExponents n = Spec.dyadicSpans n := by
  by_cases zero : n = 0
  · subst n; decide
  have length : n.size = n.log2 + 1 := by
    apply Nat.le_antisymm (Nat.size_le.mpr Nat.lt_log2_self)
    exact Nat.lt_of_not_ge fun h =>
      (Nat.not_lt_of_ge (Nat.log2_self_le zero)) (Nat.size_le.mp h)
  rw [dyadicExponents, Spec.dyadicSpans, length]

/-- The exponent of a rectangle is the sum of its two side exponents. -/
private theorem span_sizes (ranks cells : ℕ) :
    (recordSpans ranks cells).map (fun s => s.logRecords + s.logWidth) =
      (Spec.dyadicSpans cells).flatMap fun width =>
        (Spec.dyadicSpans ranks).map (· + width) := by
  simp [recordSpans, exponents, List.map_flatMap, Function.comp_def]

/-- A mixed allocation has at least one wide word and at least one narrow word. -/
private theorem width_counts (p : RecordPlacement) :
    p.wideCount ≤ (MOpcode.all.map p.capacity).sum ∧
    p.mixed = decide (0 < p.wideCount ∧ p.wideCount < (MOpcode.all.map p.capacity).sum) := by
  rw [Bool.eq_iff_iff]
  simp [RecordPlacement.mixed, RecordPlacement.wideCount, MOpcode.all, MOpcode.width,
    List.filter, List.any_cons]
  omega

/-- The two half-word conventions have the same physical stride. -/
private theorem word_format (p : RecordPlacement) {capacities : Fin Verifier.mClassCount → ℕ}
    (capacity : p.capacity = fun op => capacities op.index)
    (live : (∑ op, capacities op) ≠ 0) (interleave : Bool)
    (packed : p.interleaved = (Spec.adviceLayout capacities interleave p.pointerChunks).inWord) :
    let base := Spec.adviceLayout capacities interleave p.pointerChunks
    (base.adviceWidth + if base.inWord then 1 else 0) = p.wordLogStride ∧
    base.upper = (if p.mixed && !p.interleaved then some (p.wideCount, 5) else none) ∧
    (p.interleaved → p.mixed ∧ Nat.clog 2 p.wideCount = Nat.clog 2 p.ranks) := by
  have wide : (MOpcode.all.map fun op =>
      if op.width = 64 then capacities op.index else 0).sum = p.wideCount := by
    simp [RecordPlacement.wideCount, capacity, MOpcode.all, MOpcode.width, List.filter]
  have total := census_sum p capacity
  have ⟨le, mixed⟩ := width_counts p
  rw [total] at le mixed
  have height : Nat.clog 2 p.ranks = Nat.clog 2 (∑ op, capacities op) := by
    rw [RecordPlacement.ranks, total]
    split
    · exact Nat.clog_pow 2 _ (by decide)
    · rfl
  simp only [Spec.adviceLayout, wide, ← mixed] at packed ⊢
  rw [height, ← packed]
  have both : p.interleaved → p.mixed ∧
      Nat.clog 2 p.wideCount = Nat.clog 2 (∑ op, capacities op) := by
    simp only [packed, Bool.and_eq_true, beq_iff_eq]
    exact fun h => ⟨h.1.1, h.2⟩
  refine ⟨?_, rfl, both⟩
  rw [RecordPlacement.wordLogStride]
  by_cases h : p.interleaved
  · simp [h, (both h).1, show p.wideCount ≠ 0 by have := (both h).1; rw [mixed] at this; simp at this; omega,
      show p.wideCount ≠ ∑ op, capacities op by
        have := (both h).1; rw [mixed] at this; simp at this; omega]
  · simp [h, mixed]
    split_ifs <;> omega

set_option maxHeartbeats 600000 in
-- CHECK: crates/binary-jolt-arith/src/integer/placement.rs::RecordPlacement::m_rects
-- takes exactly the suffix after the two straddle families. `selected_packing` supplies the
-- header and rectangles, and `selected_parameters` recovers the allocator's choices.
/-- Reading back the selected descriptor recovers every span of the physical tables. The
descriptor reserves `capacities`, and the active counts fit them. -/
theorem selected_suffix (p : RecordPlacement) (a : Spec.Admitted p.registration p.logT)
    (header : p.header = a.header) {capacities : Fin Verifier.mClassCount → ℕ}
    (capacity : p.capacity = fun op => capacities op.index)
    (bound : ∀ op, p.counts op ≤ p.capacity op)
    (fits : (∑ op, capacities op) ≤ 2 ^ p.logT)
    (live : (∑ op, capacities op) ≠ 0)
    (allowed : p.pointerChunks ∈ Spec.pointerFrontier p.logT)
    (interleave : Bool)
    (selected : a.placement.integer =
      some (reservedLayout capacities interleave p.pointerChunks p.padded))
    (packed : p.interleaved = (Spec.adviceLayout capacities interleave p.pointerChunks).inWord)
    (rects : p.rectangles = a.placement.rects.drop p.prefixSegments.length) :
    p.UsesSuffix a := by
  let integer := reservedLayout capacities interleave p.pointerChunks p.padded
  have total := census_sum p capacity
  have ranks : integer.ranks = p.ranks := by
    have nonzero : ((MOpcode.all.map p.capacity).sum != 0) = true := by rw [total]; exact bne_iff_ne.mpr live
    rw [RecordPlacement.ranks, nonzero, Bool.and_true, total]
    simp only [integer, reservedLayout]
    split <;> rfl
  have positive : p.ranks ≠ 0 := by
    rw [RecordPlacement.ranks, total]
    split
    · exact (Nat.two_pow_pos _).ne'
    · exact live
  have descriptor : integer = { (Spec.adviceLayout capacities interleave
      p.pointerChunks) with ranks := p.ranks } := by
    rw [← ranks]
    generalize defeq : Spec.adviceLayout capacities interleave p.pointerChunks = base
    simp only [integer, reservedLayout, defeq]
    split <;> rfl
  obtain ⟨stride, upper, mixed⟩ := word_format p capacity live interleave packed
  have pointer : (Spec.adviceLayout capacities interleave p.pointerChunks).pointerChunks =
      p.pointerChunks := rfl
  generalize Spec.adviceLayout capacities interleave p.pointerChunks = base at packed stride upper pointer descriptor
  have stride' : (integer.adviceWidth + if integer.inWord then 1 else 0) = p.wordLogStride :=
    by rw [descriptor]; exact stride
  have upper' : integer.upper = (if p.mixed && !p.interleaved then
      some (p.wideCount, 5) else none) := by rw [descriptor]; exact upper
  have pointers : integer.pointerChunks = p.pointerChunks := by rw [descriptor]; exact pointer
  have spans : a.placement.rects.map Spec.Rect.logCells = p.prefixSegments ++
      Spec.integerSegments p.logT integer := by
    rw [a.placementValid.2.2.2.1, Spec.Placement.segments, ← header, selected]
    simp only [Option.toList_some, List.flatMap_cons, List.flatMap_nil, List.append_nil]
    rfl
  refine ⟨⟨bound, total.le.trans fits, mixed, ?_, ?_⟩, ?_, ?_,
    fun _ => ⟨integer, selected, pointers, stride', ranks, by rw [descriptor]; exact packed.symm, upper'⟩⟩
  · rw [ite_eq_right positive]
    exact pointer_bounds allowed
  · rw [rects, List.map_drop, spans, List.drop_left, Spec.integerSegments,
      Spec.IntegerPlacement.adviceSegments, stride', ranks, List.map_append, List.map_append,
      RecordPlacement.sharedSpans, RecordPlacement.pointerSpans, span_sizes, span_sizes]
    have word : Spec.dyadicSpans (2 ^ p.wordLogStride) = [p.wordLogStride] := by
      unfold RecordPlacement.wordLogStride
      split <;> decide
    have upperEq : integer.upperSegments =
        p.upperSpans.map (fun span => span.logRecords + span.logWidth) := by
      rw [Spec.IntegerPlacement.upperSegments, upper', RecordPlacement.upperSpans]
      split
      · rw [span_sizes, show Spec.dyadicSpans (2 ^ 5) = [5] by decide]
        simp
      · rfl
    rw [word, pointers, upperEq]
    simp only [List.flatMap_cons, List.flatMap_nil, List.append_nil,
      Spec.pointerCells, RecordPlacement.pointerWidths, Nat.add_comm]
  · rw [RecordPlacement.prefixRects, List.map_take, spans, List.take_left]
  · rw [rects, RecordPlacement.prefixRects, List.take_append_drop]

end BinaryJoltQed.Piop.Integer.Records
