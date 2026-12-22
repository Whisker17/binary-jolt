import BinaryJoltQed.Spec.Defs.Machine.Epoch1
import BinaryJoltQed.Spec.Proofs.Segments
import Batteries.Tactic.OpenPrivate

/-!
# Epoch-1 record cells in their rectangles

The named cells of an admitted epoch-1 placement fit their rectangles, which have the exponents
of the crossing prefix and then of the M segments. Each crossing piece has exactly the cell count
of its segment and rank span. Placing records writes each named cell's bit at its address and
leaves the native columns of sheet zero unchanged. Reading a named cell back from the placed
witness gives that bit, and a cell that is not named reads as zero in every witness.

## Main results

* `crossingCells_length`: the cell count of each crossing piece.
* `PlacedHeader.blocks_fit`: the named cells fit the admitted rectangles.
* `PlacedHeader.readPlaced`, `PlacedHeader.readRecord_of_not_mem`: readback.
* `PlacedHeader.placeRecords_native`: the native columns are the native table.
* `PlacedHeader.mem_cycle`, `PlacedHeader.mem_base`, `PlacedHeader.mem_delta`: the crossing cells of
  every stored rank are named, and `PlacedHeader.not_mem_of_ranks_le` states that no cell of a
  suffix rank is named.
-/

noncomputable section

namespace BinaryJoltQed.Spec.Epoch1

open Rv64i
open Constraints.Run (MRecord)

open private spanEnd from BinaryJoltQed.Spec.Proofs.Blocks
open private gridLength sharedFits upperFits pointerFits from BinaryJoltQed.Spec.Proofs.Segments
open private Contains coordinateInj coordinateInside pairedOrEqual from BinaryJoltQed.Spec.Proofs.Cells

private theorem spanLengths {α : Type} (items : List α) :
    (recordSpans items).map List.length = (dyadicSpans items.length).map (2 ^ ·) := by
  unfold recordSpans
  rw [List.map_map]
  apply List.map_congr_left
  intro k hk
  have bound := spanEnd hk
  change ((items.drop (boundary items.length (k + 1))).take (2 ^ k)).length = 2 ^ k
  rw [List.length_take, List.length_drop]
  omega

private theorem pieceLengths {α : Type} (ranks : ℕ) (cols : List α)
    (cell : ℕ → α → CrossingCell) :
    ((recordSpans (List.range ranks)).map fun span =>
      span.flatMap fun g => cols.map (cell g)).map List.length =
      (dyadicSpans ranks).map fun e => 2 ^ e * cols.length := by
  have sizes := congrArg (List.map (· * cols.length)) (spanLengths (List.range ranks))
  simpa only [List.length_range, List.map_map, Function.comp_def, gridLength] using sizes

private theorem indicatorLengths (bits ranks : ℕ) (cell : ℕ → PointerIndicator → CrossingCell) :
    ((straddleIndicators bits cell).flatMap fun segment =>
      (recordSpans (List.range ranks)).map segment).map List.length =
      (Full.straddleBlocks (straddleWidths bits)).flatMap fun offset =>
        (dyadicSpans ranks).map fun e => 2 ^ (e + offset) := by
  unfold straddleIndicators pointerIndicators Full.straddleBlocks
  rw [List.flatMap_assoc, List.flatMap_map, List.map_flatMap, List.flatMap_assoc]
  conv_rhs => rw [← List.zipIdx_map_fst 0 (straddleWidths bits), List.flatMap_map]
  apply List.flatMap_congr
  rintro ⟨width, index⟩ _
  let digit := digitChoices (((straddleWidths bits).take index).sum) width
  have sizes := spanLengths digit
  rw [show digit.length = Protocol.Layout.indicators width by simp [digit, digitChoices],
    indicatorSpans] at sizes
  have pieces := congrArg (List.flatMap fun n =>
    (dyadicSpans ranks).map fun e => 2 ^ e * n) sizes
  simpa only [List.flatMap_map, List.map_flatMap, pieceLengths, pow_add, digit, digitChoices,
    Function.comp_def] using pieces

/-- Each crossing piece of a segment with exponent offset `o` and a rank span of size $2^e$ has
exactly $2^{e+o}$ cells, in the order of `Full.Epoch1.straddleOffsets`. -/
theorem crossingCells_length (logT logKRam ranks : ℕ) (family : Piop.Straddle.Family) :
    (crossingCells logT logKRam ranks family).map List.length =
      ((Full.Epoch1.straddleOffsets (family == .store) logT logKRam).flatMap fun offset =>
        (dyadicSpans ranks).map fun exponent => 2 ^ (exponent + offset)) := by
  simp only [crossingCells, Full.Epoch1.straddleOffsets, Full.Epoch1.straddleOffsetsOn,
    List.flatMap_append, List.map_append, indicatorLengths]
  cases family <;> simp [Full.straddleDigits, straddleWidths, pow_add]
  simpa using pieceLengths ranks (List.range 128) CrossingCell.delta

namespace PlacedHeader

variable (frame : PlacedHeader)

private theorem fitsTagged {α : Type} {bs : List (List α)} {sizes : List ℕ}
    (tag : α → RecordCell) (fits : FitsBlocks bs sizes) :
    FitsBlocks (bs.map (·.map tag)) sizes := by
  induction fits with
  | nil => exact .nil
  | cons bound _ ih => exact .cons (by simpa only [List.length_map] using bound) ih

private theorem fitsExact {bs : List (List CrossingCell)} {sizes : List ℕ}
    (sizes_eq : bs.map List.length = sizes.map (2 ^ ·)) : FitsBlocks bs sizes := by
  induction bs generalizing sizes with
  | nil => cases sizes <;> simp at sizes_eq; exact .nil
  | cons b bs ih =>
    cases sizes with
    | nil => simp at sizes_eq
    | cons k ks =>
      obtain ⟨size, tail⟩ := List.cons.inj sizes_eq
      exact .cons size.le (ih tail)

/-- The named cells fit the admitted rectangles, one list per rectangle. -/
theorem blocks_fit : FitsBlocks frame.blocks (frame.placement.rects.map Rect.logCells) := by
  rw [frame.admitted.2.2.2.1]
  unfold blocks Placement.prefixedSegments
  apply fitsAppend
  · simp only [Header.prefix, Piop.Straddle.Family.all, StraddleFamily.all,
      List.flatMap_cons, List.flatMap_nil, List.append_nil]
    apply fitsAppend
    all_goals
      apply fitsTagged
      apply fitsExact
      rw [crossingCells_length, Header.straddlePrefix, straddleSegments, List.map_flatMap]
      simp only [List.map_map, Function.comp_def]
      rfl
  · apply fitsFlatMap
    intro layout _
    apply fitsTagged
    unfold integerCells integerSegments IntegerPlacement.adviceSegments
    exact fitsAppend (fitsAppend (sharedFits layout) (upperFits layout _
      (fun rank bit => Spec.RecordCell.advice rank (2 ^ layout.adviceWidth + bit))))
      (pointerFits _ layout)

/-- Placing records leaves the native columns of sheet zero equal to the native table. -/
theorem placeRecords_native (table : Fin (2 ^ frame.logT) → Fin 256 → Bool)
    (straddle : List StraddleRecord) (integer : List MRecord) (j : Fin (2 ^ frame.logT))
    (c : Fin 256) (native : c.val < frame.nativeColumns) :
    frame.placeRecords table straddle integer ⟨0, Nat.two_pow_pos _⟩ j c = table j c := by
  simp [placeRecords, native]

private theorem pairedBlocks {rs : List Rect} {bs : List (List RecordCell)}
    (fits : FitsBlocks bs (rs.map Rect.logCells)) :
    (rs.zip bs).map Prod.snd = bs ∧ (rs.zip bs).map Prod.fst = rs ∧
      ∀ pair ∈ rs.zip bs, pair.2.length ≤ 2 ^ pair.1.logCells := by
  induction rs generalizing bs with
  | nil => cases fits; simp
  | cons r rs ih =>
    cases fits with
    | cons len tail =>
      obtain ⟨h₁, h₂, h₃⟩ := ih tail
      simp only [List.zip_cons_cons, List.map_cons, h₁, h₂, List.forall_mem_cons]
      exact ⟨trivial, trivial, len, h₃⟩

private theorem named_iff (cell : RecordCell) :
    cell ∈ frame.blocks.flatten ↔ ∃ p, (p, cell) ∈ frame.recordCells := by
  have paired := (pairedBlocks frame.blocks_fit).1
  rw [← paired, List.mem_flatten]
  constructor
  · rintro ⟨block, member, inside⟩
    obtain ⟨pair, hp, rfl⟩ := List.mem_map.mp member
    obtain ⟨i, hi⟩ := List.mem_iff_getElem?.mp inside
    exact ⟨pair.1.coordinate i, List.mem_flatMap.mpr
      ⟨pair, hp, List.mem_map.mpr ⟨(cell, i), List.mem_zipIdx_iff_getElem?.mpr hi, rfl⟩⟩⟩
  · rintro ⟨p, member⟩
    obtain ⟨pair, hp, hin⟩ := List.mem_flatMap.mp member
    obtain ⟨⟨c, i⟩, hi, eq⟩ := List.mem_map.mp hin
    have same : c = cell := (Prod.mk.inj eq).2
    subst c
    exact ⟨pair.2, List.mem_map_of_mem hp,
      List.mem_of_getElem? (List.mem_zipIdx_iff_getElem?.mp hi)⟩

private theorem location {p : ℕ × ℕ} {cell : RecordCell} (mem : (p, cell) ∈ frame.recordCells) :
    p.1 < 256 ∧ p.2 < 2 ^ frame.placement.logSheets * 2 ^ frame.logT ∧
    (frame.nativeColumns ≤ p.1 ∨ 2 ^ frame.logT ≤ p.2) ∧
    ∀ other, (p, other) ∈ frame.recordCells → cell = other := by
  let pairs := frame.placement.rects.zip frame.blocks
  obtain ⟨_, rects, bound⟩ := pairedBlocks frame.blocks_fit
  have checks := frame.admitted.2.2.2.2
  have disj : pairs.Pairwise (fun x y => x.1.Disjoint y.1) :=
    List.pairwise_map.mp (rects.symm ▸ checks.2)
  have unpack {c : RecordCell} (hc : (p, c) ∈ frame.recordCells) :
      ∃ pair ∈ pairs, ∃ i, pair.2[i]? = some c ∧ pair.1.coordinate i = p ∧ Contains pair.1 p := by
    obtain ⟨pair, hp, hin⟩ := List.mem_flatMap.mp hc
    obtain ⟨⟨c', i⟩, hi, eq⟩ := List.mem_map.mp hin
    change (pair.1.coordinate i, c') = (p, c) at eq
    obtain ⟨rfl, rfl⟩ := Prod.mk.inj eq
    have get := List.mem_zipIdx_iff_getElem?.mp hi
    exact ⟨pair, hp, i, get, rfl, coordinateInside _ _
      ((List.getElem?_eq_some_iff.mp get).choose.trans_le (bound pair hp))⟩
  obtain ⟨x, hx, i, hi, eq, inside⟩ := unpack mem
  have rect : x.1 ∈ frame.placement.rects := rects ▸ List.mem_map_of_mem hx
  obtain ⟨⟨_, _, _, columns, rows⟩, spare⟩ := checks.1 x.1 rect
  rw [pow_add, mul_comm] at rows
  refine ⟨inside.2.1.trans_le columns, inside.2.2.2.trans_le rows,
    spare.imp (fun h => h.trans inside.1) (fun h => h.trans inside.2.2.1), ?_⟩
  intro other ho
  obtain ⟨y, hy, j, hj, eq', inside'⟩ := unpack ho
  rcases pairedOrEqual disj hx hy with rfl | sep | sep
  · obtain rfl := coordinateInj _ (eq.trans eq'.symm)
    exact Option.some.inj (hi.symm.trans hj)
  all_goals unfold Rect.Disjoint at sep; unfold Contains at inside inside'; omega

/-- A named cell reads back the bit that placement writes. -/
theorem readPlaced (table : Fin (2 ^ frame.logT) → Fin 256 → Bool)
    (straddle : List StraddleRecord) (integer : List MRecord) (cell : RecordCell)
    (mem : cell ∈ frame.blocks.flatten) :
    frame.readRecord (frame.placeRecords table straddle integer) cell =
      frame.recordBit straddle integer cell := by
  obtain ⟨addr, ha⟩ := (frame.named_iff cell).mp mem
  obtain ⟨⟨⟨col, row⟩, c⟩, found⟩ := Option.isSome_iff_exists.mp
    ((List.find?_isSome (xs := frame.recordCells) (p := fun entry => entry.2 == cell)).mpr
      ⟨(addr, cell), ha, by simp⟩)
  have hc : c = cell := by simpa using List.find?_some found
  subst c
  have hit := List.mem_of_find?_eq_some found
  obtain ⟨hc, hr, free, unique⟩ := frame.location hit
  let T := 2 ^ frame.logT
  have pos : 0 < T := Nat.two_pow_pos _
  have hs : row / T < 2 ^ frame.placement.logSheets := (Nat.div_lt_iff_lt_mul pos).mpr hr
  have hm := Nat.mod_lt row pos
  have spare : ¬(row / T = 0 ∧ col < frame.nativeColumns) := by
    change frame.nativeColumns ≤ col ∨ T ≤ row at free
    rw [Nat.div_eq_zero_iff_lt pos]
    omega
  have recover : row / T * T + row % T = row := Nat.div_add_mod' row T
  obtain ⟨⟨p, other⟩, entry⟩ := Option.isSome_iff_exists.mp
    ((List.find?_isSome (xs := frame.recordCells) (p := fun e => e.1 == (col, row))).mpr
      ⟨((col, row), cell), hit, by simp⟩)
  have hp : p = (col, row) := by simpa using List.find?_some entry
  subst p
  obtain rfl := unique _ (List.mem_of_find?_eq_some entry)
  dsimp only [T] at hs hm spare recover
  unfold readRecord
  rw [found]
  simp only [dite_eq_left (And.intro hs (And.intro hm hc)), placeRecords,
    ite_eq_right spare, recover, entry, Option.any_some]

/-- A cell that is not named has no address, so it reads as zero in every witness. -/
theorem readRecord_of_not_mem (witness : frame.Sheets) (cell : RecordCell)
    (absent : cell ∉ frame.blocks.flatten) : frame.readRecord witness cell = false := by
  have miss : (frame.recordCells.find? fun entry => entry.2 == cell) = none := by
    apply List.find?_eq_none.mpr
    rintro ⟨p, c⟩ mem eq
    have same : c = cell := by simpa using eq
    subst c
    exact absent ((frame.named_iff cell).mpr ⟨p, mem⟩)
  simp [readRecord, miss]

private theorem memPieces {α β : Type} {xs : List α} {f : α → List (List β)} {x : β} :
    x ∈ (xs.flatMap f).flatten ↔ ∃ a ∈ xs, x ∈ (f a).flatten := by
  simp only [List.mem_flatten, List.mem_flatMap]
  constructor
  · rintro ⟨block, ⟨a, ha, hb⟩, hx⟩
    exact ⟨a, ha, block, hb, hx⟩
  · rintro ⟨a, ha, block, hb, hx⟩
    exact ⟨block, ⟨a, ha, hb⟩, hx⟩

private theorem memGrid {α : Type} (ranks : ℕ) (cols : List α)
    (cell : ℕ → α → CrossingCell) (x : CrossingCell) :
    x ∈ ((recordSpans (List.range ranks)).map fun span =>
      span.flatMap fun g => cols.map (cell g)).flatten ↔
      ∃ g < ranks, ∃ col ∈ cols, cell g col = x := by
  rw [← List.flatMap_def]
  simp only [List.mem_flatMap, List.mem_map]
  constructor
  · rintro ⟨span, hs, g, hg, col, hc, rfl⟩
    have mem := List.mem_flatten.mpr ⟨span, hs, hg⟩
    rw [flattenSpans, List.mem_range] at mem
    exact ⟨g, mem, col, hc, rfl⟩
  · rintro ⟨g, hg, col, hc, rfl⟩
    rw [← List.mem_range, ← flattenSpans (List.range ranks)] at hg
    obtain ⟨span, hs, inside⟩ := List.mem_flatten.mp hg
    exact ⟨span, hs, g, inside, col, hc, rfl⟩

private theorem memIndicators (bits ranks : ℕ) (cell : ℕ → PointerIndicator → CrossingCell)
    (x : CrossingCell) :
    x ∈ ((straddleIndicators bits cell).flatMap fun segment =>
      (recordSpans (List.range ranks)).map segment).flatten ↔
      ∃ g < ranks, ∃ d ∈ (pointerIndicators (straddleWidths bits)).flatten, cell g d = x := by
  simp only [straddleIndicators, List.flatMap_assoc, List.flatMap_map, memPieces, memGrid]
  constructor
  · rintro ⟨digit, hd, block, hb, g, hg, d, mem, rfl⟩
    have inside := List.mem_flatten.mpr ⟨block, hb, mem⟩
    rw [flattenSpans] at inside
    exact ⟨g, hg, d, List.mem_flatten.mpr ⟨digit, hd, inside⟩, rfl⟩
  · rintro ⟨g, hg, d, mem, rfl⟩
    obtain ⟨digit, hd, inside⟩ := List.mem_flatten.mp mem
    rw [← flattenSpans digit] at inside
    obtain ⟨block, hb, entry⟩ := List.mem_flatten.mp inside
    exact ⟨digit, hd, block, hb, g, hg, d, entry, rfl⟩

private theorem memCrossing (x : CrossingCell) :
    RecordCell.crossing x ∈ frame.blocks.flatten ↔ ∃ f : Piop.Straddle.Family,
      ((f = .store ∧ ∃ g < frame.ranks f, ∃ bit < 128, CrossingCell.delta g bit = x) ∨
      (∃ g < frame.ranks f, ∃ d ∈ (pointerIndicators (straddleWidths frame.logT)).flatten,
        CrossingCell.cycle f g d = x)) ∨
      (∃ g < frame.ranks f, ∃ d ∈ (pointerIndicators (straddleWidths frame.logKRam)).flatten,
        CrossingCell.base f g d = x) := by
  have all (f : Piop.Straddle.Family) : f ∈ Piop.Straddle.Family.all := by cases f <;> decide
  have tagged (bs : List (List CrossingCell)) :
      RecordCell.crossing x ∈ (bs.map (·.map RecordCell.crossing)).flatten ↔ x ∈ bs.flatten := by
    rw [← List.flatMap_def, List.mem_flatMap, List.mem_flatten]
    simp
  have other (bs : List (List Spec.RecordCell)) :
      RecordCell.crossing x ∉ (bs.map (·.map RecordCell.integer)).flatten := by
    rw [← List.flatMap_def, List.mem_flatMap]
    simp
  simp only [blocks, List.flatten_append, List.mem_append, memPieces, tagged, other,
    all, true_and, and_false, exists_false, or_false]
  apply exists_congr
  intro f
  simp only [crossingCells, List.flatMap_append, List.flatten_append, List.mem_append,
    memIndicators]
  cases f <;> simp only [↓reduceIte, reduceCtorEq, List.flatMap_cons, List.flatMap_nil,
    List.append_nil, List.flatten_nil, List.not_mem_nil, memGrid, List.mem_range, true_and,
    false_and]

/-- Every cycle-pointer indicator of a stored rank is a named cell. -/
theorem mem_cycle {family : Piop.Straddle.Family} {g : ℕ} (stored : g < frame.ranks family)
    {indicator : PointerIndicator}
    (digit : indicator ∈ (pointerIndicators (straddleWidths frame.logT)).flatten) :
    RecordCell.crossing (.cycle family g indicator) ∈ frame.blocks.flatten := by
  exact (frame.memCrossing _).mpr ⟨family, .inl (.inr ⟨g, stored, indicator, digit, rfl⟩)⟩

/-- Every base-pointer indicator of a stored rank is a named cell. -/
theorem mem_base {family : Piop.Straddle.Family} {g : ℕ} (stored : g < frame.ranks family)
    {indicator : PointerIndicator}
    (digit : indicator ∈ (pointerIndicators (straddleWidths frame.logKRam)).flatten) :
    RecordCell.crossing (.base family g indicator) ∈ frame.blocks.flatten := by
  exact (frame.memCrossing _).mpr ⟨family, .inr ⟨g, stored, indicator, digit, rfl⟩⟩

/-- Every increment bit of a stored store rank is a named cell. -/
theorem mem_delta {g bit : ℕ} (stored : g < frame.ranks .store) (low : bit < 128) :
    RecordCell.crossing (.delta g bit) ∈ frame.blocks.flatten := by
  exact (frame.memCrossing _).mpr ⟨.store, .inl (.inl ⟨rfl, g, stored, bit, low, rfl⟩)⟩

/-- No crossing cell of a rank of the implicit suffix is named: the cycle and base indicators of
a rank from $R$ on, and the increment bits of a store rank from $R$ on. -/
theorem not_mem_of_ranks_le {family : Piop.Straddle.Family} {g : ℕ}
    (high : frame.ranks family ≤ g) :
    (∀ indicator, RecordCell.crossing (.cycle family g indicator) ∉ frame.blocks.flatten) ∧
      (∀ indicator, RecordCell.crossing (.base family g indicator) ∉ frame.blocks.flatten) ∧
      (family = .store → ∀ bit, RecordCell.crossing (.delta g bit) ∉ frame.blocks.flatten) := by
  refine ⟨?_, ?_, ?_⟩
  · intro indicator mem
    obtain ⟨f, (⟨_, _, _, _, _, eq⟩ | ⟨_, stored, _, _, eq⟩) | ⟨_, _, _, _, eq⟩⟩ :=
      (frame.memCrossing _).mp mem
    all_goals cases eq
    exact (Nat.not_lt.mpr high) stored
  · intro indicator mem
    obtain ⟨f, (⟨_, _, _, _, _, eq⟩ | ⟨_, _, _, _, eq⟩) | ⟨_, stored, _, _, eq⟩⟩ :=
      (frame.memCrossing _).mp mem
    all_goals cases eq
    exact (Nat.not_lt.mpr high) stored
  · rintro rfl bit mem
    obtain ⟨f, (⟨rfl, _, stored, _, _, eq⟩ | ⟨_, _, _, _, eq⟩) | ⟨_, _, _, _, eq⟩⟩ :=
      (frame.memCrossing _).mp mem
    all_goals cases eq
    exact (Nat.not_lt.mpr high) stored

end PlacedHeader

/-! ### Test cases -/

-- A store table of three ranks at cycle exponent 5 and RAM exponent 9: the increment segment has
-- offset 7, and each indicator block of the digits of 5 and 9 has its own offset.
#guard (crossingCells 5 9 3 .store).map List.length ==
  ((Full.Epoch1.straddleOffsets true 5 9).flatMap fun offset =>
    (dyadicSpans 3).map fun exponent => 2 ^ (exponent + offset))
#guard (crossingCells 5 9 3 .load).map List.length ==
  ((Full.Epoch1.straddleOffsets false 5 9).flatMap fun offset =>
    (dyadicSpans 3).map fun exponent => 2 ^ (exponent + offset))

end BinaryJoltQed.Spec.Epoch1
