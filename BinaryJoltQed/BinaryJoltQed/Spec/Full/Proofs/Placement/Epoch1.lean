import BinaryJoltQed.Spec.Full.Proofs.Placement
import BinaryJoltQed.Spec.Full.Defs.Placement.Epoch1

/-!
# Facts about the epoch-1 placement geometry

The pointer of a binary family is a power of two at least the total width of its chunks and below
twice that total. A binary family's segments are its two groups, the 64-bit word and the pointer,
each split over the spans of the family capacity, so they hold `(64 + aux)` cells per reserved
record. Their cell map names each `(group, column, rank)` of a reserved rank exactly once. A
crossing family holds 128 Delta bits per reserved store and the committed bits of its cycle and
base pointers per reserved record.

## Main results

* `binaryPointerColumns_ge`, `binaryPointerColumns_lt`: the pointer chunks fit their columns.
* `BinaryFamily.segments_length`, `BinaryFamily.segments_area`: the binary segments.
* `BinaryFamily.cell_isSome`, `BinaryFamily.cell_injective`: the binary cell map.
* `straddleOffsetsOn_area`, `straddleSegments_area`: the crossing segments.
-/

namespace BinaryJoltQed.Full.Epoch1

/-- The pointer columns hold the indicator columns of every digit. -/
theorem binaryPointerColumns_ge (bits count : ℕ) :
    ((Protocol.Layout.balancedWidths bits count).map (2 ^ ·)).sum ≤
      binaryPointerColumns bits count :=
  le_two_pow_clog2 _

/-- Rounding up to a power of two less than doubles a positive total width. -/
theorem binaryPointerColumns_lt {bits count : ℕ}
    (h : 0 < ((Protocol.Layout.balancedWidths bits count).map (2 ^ ·)).sum) :
    binaryPointerColumns bits count <
      2 * ((Protocol.Layout.balancedWidths bits count).map (2 ^ ·)).sum :=
  domainHeight_lt h

/-- A binary family has one segment per group and span of its capacity. -/
theorem BinaryFamily.segments_length (family : BinaryFamily) (aux : ℕ) :
    (family.segments aux).length = 2 * (capacitySpans family.capacity).length := by
  simp [BinaryFamily.segments, BinaryFamily.groupWidths]
  omega

/-- With a power-of-two pointer width, a binary family's segments hold `64 + aux` cells per
reserved record. -/
theorem BinaryFamily.segments_area (family : BinaryFamily) (k : ℕ) :
    ((family.segments (2 ^ k)).map (2 ^ ·)).sum = (64 + 2 ^ k) * family.capacity := by
  simp only [BinaryFamily.segments, BinaryFamily.groupWidths, List.flatMap_cons, List.flatMap_nil,
    List.append_nil, List.map_append, List.sum_append, List.map_map, Function.comp_def, pow_add,
    List.sum_map_mul_left, capacitySpans_sum, Nat.log2_two_pow, Nat.add_mul]
  rfl

/-- The range construction records the span exponents in order. -/
private theorem rangeExponents (capacity : ℕ) :
    (capacityRanges capacity).map Prod.snd = capacitySpans capacity := by
  have fold (spans : List ℕ) (start : ℕ) (acc : List (ℕ × ℕ)) :
      ((spans.foldl (fun state e => (state.1 + 2 ^ e, state.2 ++ [(state.1, e)]))
        (start, acc)).2.map Prod.snd) = acc.map Prod.snd ++ spans := by
    induction spans generalizing start acc with
    | nil => simp
    | cons e es ih => simp [ih]
  exact fold _ 0 []

/-- The rectangle for a group and range holds one cell per column and rank. -/
private theorem segmentRect (family : BinaryFamily) {k group width i : ℕ} {rects : List Rect}
    (shape : rects.map Rect.logCells = family.segments (2 ^ k))
    (hg : (family.groupWidths (2 ^ k))[group]? = some width) {range : ℕ × ℕ}
    (hr : (capacityRanges family.capacity)[i]? = some range) :
    ∃ rect, rects[group * (capacityRanges family.capacity).length + i]? = some rect ∧
      2 ^ rect.logCells = width * 2 ^ range.2 := by
  have span : (capacitySpans family.capacity)[i]? = some range.2 := by
    rw [← rangeExponents, List.getElem?_map, hr]
    rfl
  have len := congrArg List.length (rangeExponents family.capacity)
  rw [List.length_map] at len
  have size : (rects.map Rect.logCells)[group * (capacityRanges family.capacity).length + i]? =
      some (Nat.log2 width + range.2) := by
    rw [shape, len]
    simp only [BinaryFamily.segments, BinaryFamily.groupWidths, List.flatMap_cons,
      List.flatMap_nil, List.append_nil]
    rcases group with _ | _ | g
    · simp [BinaryFamily.groupWidths] at hg
      subst width
      rw [Nat.zero_mul, Nat.zero_add, List.getElem?_append_left
        (by rw [List.length_map]; exact (List.getElem?_eq_some_iff.mp span).choose),
        List.getElem?_map, span]
      rfl
    · simp [BinaryFamily.groupWidths] at hg
      subst width
      rw [Nat.one_mul, List.getElem?_append_right (by rw [List.length_map]; omega),
        List.length_map, Nat.add_sub_cancel_left, List.getElem?_map, span]
      rfl
    · simp [BinaryFamily.groupWidths] at hg
  rw [List.getElem?_map] at size
  obtain ⟨rect, get, log⟩ := Option.map_eq_some_iff.mp size
  refine ⟨rect, get, ?_⟩
  rw [log, pow_add]
  have mem := List.mem_of_getElem? hg
  simp [BinaryFamily.groupWidths] at mem
  rcases mem with rfl | rfl
  · rfl
  · rw [Nat.log2_two_pow]

/-- When the rectangles have the sizes of the family's segments, every column of every group at
every reserved rank has a cell. -/
theorem BinaryFamily.cell_isSome (family : BinaryFamily) {k : ℕ} {rects : List Rect}
    (shape : rects.map Rect.logCells = family.segments (2 ^ k)) {group column rank width : ℕ}
    (hgroup : (family.groupWidths (2 ^ k))[group]? = some width) (hcolumn : column < width)
    (hrank : rank < family.capacity) :
    (family.cell (2 ^ k) rects group column rank).isSome := by
  obtain ⟨range, ⟨mem, lo, hi⟩, _⟩ := (capacityRanges_cover _).2 rank hrank
  have found : ((capacityRanges family.capacity).findIdx? fun r =>
      r.1 ≤ rank && rank < r.1 + 2 ^ r.2).isSome := by
    rw [List.findIdx?_isSome, List.any_eq_true]
    exact ⟨range, mem, by simp [lo, hi]⟩
  obtain ⟨i, search⟩ := Option.isSome_iff_exists.mp found
  obtain ⟨bound, _, _⟩ := List.findIdx?_eq_some_iff_getElem.mp search
  have get := List.getElem?_eq_getElem bound
  obtain ⟨rect, placed, _⟩ := segmentRect family shape hgroup get
  simp [BinaryFamily.cell, hgroup, search, get, placed, hcolumn]

/-- Two disjoint rectangles cannot contain the same cell. -/
private theorem separate {r s : Rect} {x y : ℕ} (apart : r.disjoint s)
    (hx : x < 2 ^ r.logCells) (hy : y < 2 ^ s.logCells) : r.cell x ≠ s.cell y := by
  have inside (rect : Rect) (i : ℕ) (bound : i < 2 ^ rect.logCells) :
      rect.column ≤ (rect.cell i).1 ∧ (rect.cell i).1 < rect.column + 2 ^ rect.logColumns ∧
      rect.row ≤ (rect.cell i).2 ∧ (rect.cell i).2 < rect.row + 2 ^ rect.logRows := by
    rw [Rect.logCells, pow_add, Nat.mul_comm] at bound
    have pos := Nat.two_pow_pos rect.logColumns
    exact ⟨Nat.le_add_right _ _, Nat.add_lt_add_left (Nat.mod_lt i pos) _,
      Nat.le_add_right _ _, Nat.add_lt_add_left ((Nat.div_lt_iff_lt_mul pos).mpr bound) _⟩
  intro eq
  have left := inside r x hx
  rw [eq] at left
  have right := inside s y hy
  simp only [Rect.disjoint, Bool.or_eq_true, decide_eq_true_eq] at apart
  omega

/-- A cell determines its rectangle index and the local index within that rectangle. -/
private theorem rectCell_injective {rects : List Rect} (disjoint : Rect.pairwiseDisjoint rects)
    {i j x y : ℕ} {r s : Rect} (hi : rects[i]? = some r) (hj : rects[j]? = some s)
    (hx : x < 2 ^ r.logCells) (hy : y < 2 ^ s.logCells) (eq : r.cell x = s.cell y) :
    i = j ∧ x = y := by
  induction rects generalizing i j with
  | nil => simp at hi
  | cons head tail ih =>
    simp only [Rect.pairwiseDisjoint, Bool.and_eq_true, List.all_eq_true] at disjoint
    cases i <;> cases j <;> simp only [List.getElem?_cons_zero, List.getElem?_cons_succ,
      Option.some.injEq] at hi hj
    · subst r s
      simp only [Rect.cell, Prod.mk.injEq, Nat.add_left_cancel_iff] at eq
      have h := Nat.mod_add_div x (2 ^ head.logColumns)
      rw [eq.1, eq.2, Nat.mod_add_div] at h
      exact ⟨rfl, h.symm⟩
    · subst r
      exact (separate (disjoint.1 s (List.mem_of_getElem? hj)) hx hy eq).elim
    · subst s
      exact (separate (disjoint.1 r (List.mem_of_getElem? hi)) hy hx eq.symm).elim
    · obtain ⟨rfl, h⟩ := ih disjoint.2 hi hj
      exact ⟨rfl, h⟩

/-- Both the rectangle index and the local cell index use a bounded low digit. -/
private theorem unpackIndex {a b i j n : ℕ} (hi : i < n) (hj : j < n)
    (eq : a * n + i = b * n + j) : a = b ∧ i = j := by
  have left := (Nat.mul_add_le_iff_of_lt hi hj).mp eq.le
  have right := (Nat.mul_add_le_iff_of_lt hj hi).mp eq.ge
  omega

/-- A successful lookup gives an in-bounds local index in the selected span. -/
private theorem locateCell (family : BinaryFamily) {k group column rank : ℕ} {rects : List Rect}
    (shape : rects.map Rect.logCells = family.segments (2 ^ k)) {cell : ℕ × ℕ}
    (h : family.cell (2 ^ k) rects group column rank = some cell) :
    ∃ width i range rect, (family.groupWidths (2 ^ k))[group]? = some width ∧
      (capacityRanges family.capacity)[i]? = some range ∧
      rects[group * (capacityRanges family.capacity).length + i]? = some rect ∧
      column < width ∧ range.1 ≤ rank ∧
      (rank - range.1) * width + column < 2 ^ rect.logCells ∧
      rect.cell ((rank - range.1) * width + column) = cell := by
  simp only [BinaryFamily.cell, Option.bind_eq_bind, Option.bind_eq_some_iff] at h
  obtain ⟨width, hg, i, search, range, hr, rect, get, result⟩ := h
  split at result
  next hc =>
    obtain ⟨_, hit, _⟩ := List.findIdx?_eq_some_iff_getElem.mp search
    rw [(List.getElem?_eq_some_iff.mp hr).choose_spec] at hit
    simp only [Bool.and_eq_true, decide_eq_true_eq] at hit
    obtain ⟨r, placed, size⟩ := segmentRect family shape hg hr
    obtain rfl := Option.some.inj (placed.symm.trans get)
    refine ⟨width, i, range, r, hg, hr, placed, hc, hit.1, ?_, Option.some.inj result⟩
    rw [size, Nat.mul_comm width]
    have row : rank - range.1 < 2 ^ range.2 := by omega
    have limit := Nat.mul_le_mul_right width row
    rw [Nat.succ_mul] at limit
    omega
  · contradiction

/-- On pairwise disjoint rectangles of the segment sizes, distinct `(group, column, rank)`
triples have distinct cells. -/
theorem BinaryFamily.cell_injective (family : BinaryFamily) {k : ℕ} {rects : List Rect}
    (shape : rects.map Rect.logCells = family.segments (2 ^ k))
    (disjoint : Rect.pairwiseDisjoint rects = true) {group column rank group' column' rank' : ℕ}
    {cell : ℕ × ℕ} (h : family.cell (2 ^ k) rects group column rank = some cell)
    (h' : family.cell (2 ^ k) rects group' column' rank' = some cell) :
    group = group' ∧ column = column' ∧ rank = rank' := by
  obtain ⟨w, i, range, r, hg, hi, hr, hc, lo, bound, eq⟩ := locateCell family shape h
  obtain ⟨w', j, range', s, hg', hj, hs, hc', lo', bound', eq'⟩ := locateCell family shape h'
  obtain ⟨index, offset⟩ := rectCell_injective disjoint hr hs bound bound' (eq.trans eq'.symm)
  obtain ⟨rfl, rfl⟩ := unpackIndex (List.getElem?_eq_some_iff.mp hi).choose
    (List.getElem?_eq_some_iff.mp hj).choose index
  obtain rfl := Option.some.inj (hg.symm.trans hg')
  obtain rfl := Option.some.inj (hi.symm.trans hj)
  obtain ⟨row, col⟩ := unpackIndex hc hc' offset
  exact ⟨rfl, col, by omega⟩

/-- The descending blocks of a digit contain all its nonzero indicators. -/
private theorem blocksArea (digits : List ℕ) :
    ((straddleBlocks digits).map (2 ^ ·)).sum = pointerCommittedBits digits := by
  have digit (w : ℕ) : ((List.range w).map (2 ^ ·)).sum = 2 ^ w - 1 := by
    induction w with
    | zero => simp
    | succ w ih =>
      rw [List.range_succ, List.map_append, List.sum_append, ih, pow_succ]
      simp only [List.map_singleton, List.sum_singleton]
      have := Nat.two_pow_pos w
      omega
  induction digits with
  | nil => rfl
  | cons w ws ih =>
    simp only [straddleBlocks, pointerCommittedBits, List.flatMap_cons, List.map_append,
      List.sum_append, List.map_reverse, List.sum_reverse, digit, List.map_cons, List.sum_cons]
    exact congrArg (_ + ·) ih

/-- One crossing record holds 128 Delta bits for a store, then the committed bits of the cycle
and base digits. -/
theorem straddleOffsetsOn_area (store : Bool) (cycle base : List ℕ) :
    ((straddleOffsetsOn store cycle base).map (2 ^ ·)).sum =
      (if store then 128 else 0) + pointerCommittedBits cycle + pointerCommittedBits base := by
  rw [straddleOffsetsOn, List.map_append, List.sum_append, List.map_append, List.sum_append,
    blocksArea, blocksArea]
  cases store <;> rfl

/-- The crossing segments hold one record's offsets for every reserved load and store. -/
theorem straddleSegments_area (logT logKRam : ℕ) (entries : RecordEntries) :
    ((straddleSegments logT logKRam entries).map (2 ^ ·)).sum =
      familyCapacity entries .straddleLoad *
          ((straddleOffsets false logT logKRam).map (2 ^ ·)).sum +
        familyCapacity entries .straddleStore *
          ((straddleOffsets true logT logKRam).map (2 ^ ·)).sum := by
  have pieces (capacity : ℕ) (offsets : List ℕ) :
      ((offsets.flatMap fun offset => (capacitySpans capacity).map (· + offset)).map
        (2 ^ ·)).sum = capacity * (offsets.map (2 ^ ·)).sum := by
    induction offsets with
    | nil => simp
    | cons offset offsets ih =>
      rw [List.flatMap_cons, List.map_append, List.sum_append, ih, List.map_cons, List.sum_cons,
        Nat.mul_add]
      simp only [List.map_map, Function.comp_def, pow_add, List.sum_map_mul_right, capacitySpans_sum]
  simp only [straddleSegments, List.flatMap_cons, List.flatMap_nil, List.append_nil,
    List.map_append, List.sum_append, pieces, straddleKind, Bool.false_eq_true, ↓reduceIte]

end BinaryJoltQed.Full.Epoch1
