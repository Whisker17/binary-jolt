import BinaryJoltQed.Piop.Composition.Proofs.Honest.Port.Rows
import BinaryJoltQed.Piop.Composition.Proofs.Honest.Segments
import BinaryJoltQed.Piop.Composition.Proofs.Pointer
import BinaryJoltQed.Piop.Integer.Records.Proofs.Witness.Packing

/-!
# Reading named cells through the packed integer rectangles

The physical reader and the writer split both axes at the same dyadic boundaries.
Within one rectangle the column index varies first.
-/

namespace BinaryJoltQed.Piop.Composition

open Integer.Records Spec Rv64i
open private exponents from BinaryJoltQed.Piop.Integer.Records.Proofs.Selected.Suffix
open private contains covered_span from BinaryJoltQed.Piop.Integer.Records.Proofs.Witness.Packing
open private spanEnd from BinaryJoltQed.Spec.Proofs.Blocks
open private grid_entry from BinaryJoltQed.Piop.Composition.Proofs.Honest.Port.Rows
open private familyBlocks family_sizes from BinaryJoltQed.Piop.Composition.Proofs.Honest.Segments

/-- A local index in a dyadic block selects the same entry as the original list. -/
private theorem slice_entry {α : Type} (items : List α) {k i : ℕ} {x : α}
    (entry : items[i]? = some x) (lo : dyadicStart items.length k ≤ i)
    (hi : i < dyadicStart items.length k + 2 ^ k) :
    ((items.drop (dyadicStart items.length k)).take (2 ^ k))[i - dyadicStart items.length k]? =
      some x := by
  rw [List.getElem?_take, ite_eq_left (by omega), List.getElem?_drop, Nat.add_sub_of_le lo, entry]

/-- The writer's rectangular blocks are the grids of the reader's spans in the same order. -/
theorem span_grids {α β γ : Type} (rows : List α) (cols : List β) (name : α → β → γ) :
    ((Spec.recordSpans cols).flatMap fun group =>
      (Spec.recordSpans rows).map fun block => block.flatMap fun x => group.map (name x)) =
    (Integer.Records.recordSpans rows.length cols.length).map fun span =>
      ((rows.drop span.first).take (2 ^ span.logRecords)).flatMap fun x =>
        ((cols.drop span.offset).take (2 ^ span.logWidth)).map (name x) := by
  simp only [Spec.recordSpans, Integer.Records.recordSpans, exponents, List.flatMap_map,
    List.map_flatMap, List.map_map, Function.comp_def, dyadicStart]

/-- The linear index of an entry uses the width of the block containing its column. -/
theorem span_entry {α β γ : Type} {rows : List α} {cols : List β} (name : α → β → γ)
    {i j : ℕ} {x : α} {y : β} (row : rows[i]? = some x) (col : cols[j]? = some y)
    {span : RecordSpan} (member : span ∈ Integer.Records.recordSpans rows.length cols.length)
    (inside : contains span i j) :
    (((rows.drop span.first).take (2 ^ span.logRecords)).flatMap fun a =>
      ((cols.drop span.offset).take (2 ^ span.logWidth)).map (name a))[(i - span.first) * 2 ^ span.logWidth + (j - span.offset)]? = some (name x y) := by
  obtain ⟨width, hw, group⟩ := List.mem_flatMap.mp member
  obtain ⟨height, _, rfl⟩ := List.mem_map.mp group
  rw [exponents] at hw
  have limit : dyadicStart cols.length width + 2 ^ width ≤ cols.length := spanEnd hw
  let xs := (rows.drop (dyadicStart rows.length height)).take (2 ^ height)
  let ys := (cols.drop (dyadicStart cols.length width)).take (2 ^ width)
  have size : ys.length = 2 ^ width := by
    simp only [ys, List.length_take, List.length_drop]
    omega
  have hit := grid_entry xs ys name (slice_entry (k := height) rows row inside.1 inside.2.1)
    (slice_entry (k := width) cols col inside.2.2.1 inside.2.2.2)
  rw [size, Nat.add_comm, Nat.mul_comm] at hit
  exact hit

/-- Active slots form a prefix, so a slot sits at its local rank within any block of slots. -/
private theorem slot_entry {α β : Type} (wide : List α) (g : α → List β) {w : ℕ}
    (len : ∀ a, (g a).length = w) {slot c : ℕ} {x : α} (found : wide[slot]? = some x)
    (hc : c < w) (a m : ℕ) (lo : a ≤ slot) (hi : slot < a + m) :
    ((List.range' a m).flatMap fun s => (wide[s]?).toList.flatMap g)[(slot - a) * w + c]? =
      (g x)[c]? := by
  induction m generalizing a with
  | zero => omega
  | succ m ih =>
    rw [List.range'_succ, List.flatMap_cons]
    rcases Nat.eq_or_lt_of_le lo with rfl | lt
    · rw [found, Nat.sub_self, Nat.zero_mul, Nat.zero_add]
      simp only [Option.toList_some, List.flatMap_cons, List.flatMap_nil, List.append_nil]
      rw [List.getElem?_append_left (by rw [len]; exact hc)]
    · have bound := (List.getElem?_eq_some_iff.mp found).choose
      rw [List.getElem?_eq_getElem (show a < wide.length by omega)]
      simp only [Option.toList_some, List.flatMap_cons, List.flatMap_nil, List.append_nil]
      have shift : (slot - a) * w + c = w + ((slot - (a + 1)) * w + c) := by
        rw [show slot - a = (slot - (a + 1)) + 1 by omega, Nat.add_mul, Nat.one_mul]
        omega
      rw [shift, List.getElem?_append_right (by rw [len]; omega), len, Nat.add_sub_cancel_left]
      exact ih (a + 1) (by omega) (by omega)

/-- A dyadic block of the slot numbers is a run of consecutive slots. -/
private theorem slot_block (n a m : ℕ) :
    ((List.range n).drop a).take m = List.range' a (min m (n - a)) := by
  apply List.ext_getElem
  · simp
  · intro i _ _
    simp [Nat.add_comm]

/-- The upper span list has one span per dyadic block of slots, each one word wide. -/
theorem upper_spans (n : ℕ) :
    Integer.Records.recordSpans n (2 ^ 5) =
      (Spec.dyadicSpans n).map fun height => ⟨dyadicStart n height, height, 0, 5⟩ := by
  have word : Spec.dyadicSpans (2 ^ 5) = [5] ∧ dyadicStart (2 ^ 5) 5 = 0 := by decide
  rw [Integer.Records.recordSpans, exponents, exponents, word.1]
  simp only [List.flatMap_cons, List.flatMap_nil, List.append_nil, word.2]

/-- The upper word of an active wide slot lies in the dyadic block of slots that contains it,
at the slot's local rank in that block.
`crates/binary-jolt-arith/src/integer/placement.rs::RecordPlacement::upper_span` -/
theorem upper_names (wide : List ℕ) (n sharedWidth : ℕ) {slot c rank : ℕ}
    (found : wide[slot]? = some rank) (hs : slot < n) (hc : c < 2 ^ 5) (i : ℕ)
    (span : RecordSpan) (present : (Integer.Records.recordSpans n (2 ^ 5))[i]? = some span) :
    ∃ names, ((Spec.recordSpans (List.range n)).map fun block => block.flatMap fun s =>
        (wide[s]?).toList.flatMap fun r =>
          (List.range (2 ^ 5)).map fun bit => RecordCell.advice r (sharedWidth + bit))[i]? =
        some names ∧ (contains span slot c →
          names[(slot - span.first) * 2 ^ span.logWidth + (c - span.offset)]? =
            some (RecordCell.advice rank (sharedWidth + c))) := by
  rw [upper_spans, List.getElem?_map] at present
  obtain ⟨height, entry, rfl⟩ := Option.map_eq_some_iff.mp present
  refine ⟨(((List.range n).drop (dyadicStart n height)).take (2 ^ height)).flatMap fun s =>
    (wide[s]?).toList.flatMap fun r =>
      (List.range (2 ^ 5)).map fun bit => RecordCell.advice r (sharedWidth + bit), ?_,
    fun inside => ?_⟩
  · simp [Spec.recordSpans, entry, dyadicStart]
  · obtain ⟨lo, hi, _, _⟩ := inside
    dsimp only at lo hi ⊢
    rw [slot_block, Nat.sub_zero,
      slot_entry wide _ (fun _ => by simp) found hc _ _ lo (by omega)]
    simp [List.getElem?_range (show c < 32 from hc)]

variable {shape : Spec.Shape} {inst : Instance shape} (live : LivePlan inst)

/-- Dropping the port prefix from the named blocks leaves precisely the integer blocks. -/
theorem LivePlan.integer_suffix :
    (blocks inst).drop (Spec.StraddleFamily.all.flatMap inst.header.straddlePrefix).length =
      integerCells shape.logT live.integer (inst.integerRanks.map Prod.fst) := by
  have sizes (family : Spec.StraddleFamily) :
      (inst.header.straddlePrefix family).length = (familyBlocks inst family).length := by
    simpa only [List.length_map] using (congrArg List.length (family_sizes inst family)).symm
  simp only [blocks, live.placed, Option.toList_some, List.flatMap_cons, List.flatMap_nil,
    Spec.StraddleFamily.all, List.append_nil, List.length_append, sizes]
  unfold familyBlocks
  rw [← List.length_append, List.drop_left]

/-- A hit in a named integer block reads the bit written there by the prover. -/
theorem LivePlan.packed_entry (table : Fin (2 ^ shape.logT) → Fin 256 → Bool)
    (straddles : List StraddleRecord) (integer : List Constraints.Run.MRecord)
    (spans : List RecordSpan) (start rank column : ℕ) (name : RecordCell)
    (cover : ∃ span ∈ spans, contains span rank column)
    (assigned : ∀ i span, spans[i]? = some span → ∃ names,
      (integerCells shape.logT live.integer (inst.integerRanks.map Prod.fst))[start + i]? =
        some names ∧ (contains span rank column →
          names[(rank - span.first) * 2 ^ span.logWidth + (column - span.offset)]? = some name)) :
    live.front.packing.placement.packedBit (inst.placeRecords table straddles integer)
      spans start rank column = inst.recordBit straddles integer name := by
  let p := live.front.packing.placement
  let portCount := (Spec.StraddleFamily.all.flatMap inst.header.straddlePrefix).length
  have located (i : ℕ) (span : RecordSpan) (found : spans[i]? = some span) :
      ∃ rect, (p.rectangles.drop start)[i]? = some rect ∧
        (contains span rank column →
          (rect.coordinate ((rank - span.first) * 2 ^ span.logWidth + (column - span.offset)),
            name) ∈ inst.recordCells) := by
    obtain ⟨names, block, entry⟩ := assigned i span found
    rw [← live.integer_suffix, List.getElem?_drop] at block
    have sizes := blockSizes inst
    rw [← (shapeLayout inst).2.2.2.1] at sizes
    have length := sizes.length_eq
    rw [List.length_map] at length
    have bound := (List.getElem?_eq_some_iff.mp block).choose
    have inside : portCount + (start + i) < shape.placement.rects.length :=
      lt_of_lt_of_eq bound length
    have rectangle := List.getElem?_eq_getElem inside
    refine ⟨_, ?_, fun hit => block_address rectangle block (entry hit)⟩
    change ((shape.placement.rects.drop portCount).drop start)[i]? = _
    rw [List.getElem?_drop, List.getElem?_drop, rectangle]
  let hit : RecordSpan × Rect → Bool := fun (span, _) =>
    decide (span.first ≤ rank ∧ rank < span.first + 2 ^ span.logRecords ∧
      span.offset ≤ column ∧ column < span.offset + 2 ^ span.logWidth)
  dsimp only [RecordPlacement.packedBit]
  cases found : (spans.zip (p.rectangles.drop start)).find? hit with
  | none =>
    obtain ⟨s, mem, inside⟩ := cover
    obtain ⟨i, hs⟩ := List.mem_iff_getElem?.mp mem
    obtain ⟨rect, hr, _⟩ := located i s hs
    have pair : (s, rect) ∈ spans.zip (p.rectangles.drop start) :=
      List.mem_iff_getElem?.mpr ⟨i, List.getElem?_zip_eq_some.mpr ⟨hs, hr⟩⟩
    exact False.elim (List.find?_eq_none.mp found _ pair (decide_eq_true inside))
  | some pair =>
    obtain ⟨s, rect⟩ := pair
    have bounds := List.find?_some found
    simp only [hit, decide_eq_true_eq] at bounds
    obtain ⟨i, hi⟩ := List.mem_iff_getElem?.mp (List.mem_of_find?_eq_some found)
    obtain ⟨hs, hr⟩ := List.getElem?_zip_eq_some.mp hi
    obtain ⟨other, ho, address⟩ := located i s hs
    cases Option.some.inj (ho.symm.trans hr)
    obtain ⟨hc, ht, written⟩ := placed_cell inst table straddles integer (address bounds)
    let index := (rank - s.first) * 2 ^ s.logWidth + (column - s.offset)
    let x := rect.column + index % 2 ^ rect.logColumns
    let y := rect.row + index / 2 ^ rect.logColumns
    change x < 256 at hc
    change y / 2 ^ shape.logT < 2 ^ shape.placement.logSheets at ht
    have divide : (y / 2 ^ shape.logT * 256 + x) / 256 = y / 2 ^ shape.logT := by
      rw [mul_comm, Nat.mul_add_div (by decide : 0 < 256), Nat.div_eq_of_lt hc, add_zero]
    have cycle : Fin.ofNat (2 ^ shape.logT) (y % 2 ^ shape.logT) =
        Fin.ofNat (2 ^ shape.logT) y := Fin.ext (Nat.mod_mod _ _)
    have sheet : Fin.ofNat (2 ^ shape.placement.logSheets) (y / 2 ^ shape.logT) =
        ⟨_, ht⟩ := Fin.ext (Nat.mod_eq_of_lt ht)
    have low : Fin.ofNat 256 (y / 2 ^ shape.logT * 256 + x) =
        ⟨_, hc⟩ := Fin.ext (Nat.mul_add_mod_of_lt hc)
    change (if hs : y / 2 ^ shape.logT < 2 ^ shape.placement.logSheets then
      if hcol : x < 256 then
        inst.placeRecords table straddles integer ⟨_, hs⟩ (Fin.ofNat _ y) ⟨_, hcol⟩
      else false else false) = _
    change cell (shape := shape) (inst.placeRecords table straddles integer)
      (y % 2 ^ shape.logT) (y / 2 ^ shape.logT * 256 + x) = _ at written
    rw [dite_eq_left ht, dite_eq_left hc]
    rw [cell, divide, sheet, cycle, low] at written
    exact written

end BinaryJoltQed.Piop.Composition
