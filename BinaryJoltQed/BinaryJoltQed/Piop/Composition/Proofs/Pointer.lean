import BinaryJoltQed.Piop.Composition.Proofs.Selection

/-!
# Physical addresses of the pointer certificate

The pointer spans follow the advice words. Their dyadic intervals cover exactly the
allocated ranks, including any ranks reserved for padding.

## Main definitions

`RecordPlacement.pointerLayout` reads those spans from the original commitment.

## Main results

* `pointer_placed` gives the bounds needed for every nonzero digit indicator.
-/

namespace BinaryJoltQed.Piop.Composition

open Interactive Integer Integer.Records Protocol.Layout
open private pointerLayout prefix_sum pointerRects locate packedSpan from
  BinaryJoltQed.Piop.Integer.Records.Proofs.Committed
open private contains covered_span unpack_cell cell_bounds offset from
  BinaryJoltQed.Piop.Integer.Records.Proofs.Witness.Packing
open private dyadic_ranges from BinaryJoltQed.Piop.Integer.Records.Proofs.Bridge

variable (placement : RecordPlacement) (admitted : placement.Admitted)

-- CHECK: crates/binary-jolt-arith/src/family/pointer/packed.rs::RecordRects::locate
/-- A hit in any pointer span lies in the reserved prefix of the ranks. -/
private theorem span_rank {span : RecordSpan} (member : span ∈ placement.pointerSpans)
    {rank cell : ℕ} (hit : contains span rank cell) : rank < placement.ranks := by
  obtain ⟨width, _, spans⟩ := List.mem_flatMap.mp member
  obtain ⟨height, present, rfl⟩ := List.mem_map.mp spans
  obtain ⟨low, high, _⟩ := hit
  change dyadicStart placement.ranks height ≤ rank at low
  change rank < dyadicStart placement.ranks height + 2 ^ height at high
  apply List.mem_range.mp
  rw [← dyadic_ranges]
  exact List.mem_flatMap.mpr ⟨height, present, List.mem_map.mpr
    ⟨rank - dyadicStart placement.ranks height, List.mem_range.mpr (by omega),
      Nat.add_sub_of_le low⟩⟩

include admitted in
-- CHECK: crates/binary-jolt-arith/src/integer/placement.rs::RecordPlacement::record_rects
/-- The pointer suffix has one rectangle of the right size for each span. -/
private theorem pointer_size {index : ℕ} {span : RecordSpan}
    (found : placement.pointerSpans[index]? = some span) :
    let start := placement.sharedSpans.length + placement.upperSpans.length
    (placement.rectangles.map Spec.Rect.logCells)[start + index]? =
      some (span.logRecords + span.logWidth) := by
  intro start
  simp only [start, admitted.2.2.2.2.2.2.1.2.2.2.2, List.map_append]
  rw [List.getElem?_append_right (by simp)]
  simp [found]

-- CHECK: crates/binary-jolt-arith/src/family/segments.rs::Rect::cell
/-- Splitting a row into cycle and sheet keeps its physical column inside the commitment. -/
private theorem column_bound (rect : Spec.Rect)
    (inside : rect.Inside (placement.logT + placement.logSheets))
    {index : ℕ} (bound : index < 2 ^ rect.logCells) :
    256 * ((rect.row + index / 2 ^ rect.logColumns) / 2 ^ placement.logT) +
      rect.column + index % 2 ^ rect.logColumns < 256 * 2 ^ placement.logSheets := by
  have row : index / 2 ^ rect.logColumns < 2 ^ rect.logRows := by
    rw [Nat.div_lt_iff_lt_mul (Nat.two_pow_pos _), mul_comm, ← pow_add]
    exact bound
  have sheet : (rect.row + index / 2 ^ rect.logColumns) / 2 ^ placement.logT <
      2 ^ placement.logSheets := by
    rw [Nat.div_lt_iff_lt_mul (Nat.two_pow_pos _), mul_comm, ← pow_add]
    exact lt_of_lt_of_le (Nat.add_lt_add_left row _) inside.2.2.2.2
  have column : rect.column + 2 ^ rect.logColumns ≤ 256 := inside.2.2.2.1
  have low := Nat.mod_lt index (Nat.two_pow_pos rect.logColumns)
  omega

-- CHECK: crates/binary-jolt-arith/src/family/pointer/packed.rs::Pointer::packed_cell
/-- Every allocated nonzero indicator has a cell, and every returned address is
in bounds. The widths are those of the selected placement. -/
theorem pointer_placed {bundle : OracleBundle} (read : bundle.Data → placement.Witness)
    (positive : 0 < placement.ranks) :
    let layout := pointerLayout placement read admitted positive
    ∀ rank digit entry, match layout.address rank digit entry with
    | none => placement.ranks ≤ rank.val
    | some (cycle, column) => rank.val < placement.ranks ∧ cycle < 2 ^ placement.logT ∧
        column < 256 * 2 ^ layout.committedSheetsLog := by
  intro layout rank digit entry
  have start : layout.offset digit =
      ((placement.pointerWidths.take digit.val).map indicators).sum :=
    prefix_sum placement.pointerWidths digit indicators
  unfold Bridge.PointerLayout.address
  rw [start]
  simp only [layout, pointerLayout, pointerRects, locate]
  let cell := ((placement.pointerWidths.take digit.val).map indicators).sum + entry.val
  let hit : RecordSpan × Spec.Rect → Bool := fun (span, _) =>
    decide (span.first ≤ rank.val ∧ rank.val < span.first + 2 ^ span.logRecords ∧
      span.offset ≤ cell ∧ cell < span.offset + 2 ^ span.logWidth)
  let first := placement.sharedSpans.length + placement.upperSpans.length
  cases found : (placement.pointerSpans.zip (placement.rectangles.drop first)).find? hit with
  | none =>
    apply le_of_not_gt
    intro allocated
    have bound : entry.val < 2 ^ placement.pointerWidths[digit] - 1 := entry.isLt
    have limit := (cell_bounds placement.pointerWidths digit (entry.val + 1)
      (by omega) (by omega)).2 _ digit.isLt
    change offset placement.pointerWidths digit.val + (entry.val + 1) - 1 <
      offset placement.pointerWidths placement.pointerWidths.length at limit
    simp only [offset, List.take_length, ← Nat.add_assoc, Nat.add_sub_cancel] at limit
    obtain ⟨span, member, bounds⟩ := covered_span allocated limit
    obtain ⟨index, present⟩ := List.mem_iff_getElem?.mp member
    have size := pointer_size placement admitted present
    simp only [List.getElem?_map] at size
    obtain ⟨rect, placed, _⟩ := Option.map_eq_some_iff.mp size
    have pair : (span, rect) ∈ placement.pointerSpans.zip (placement.rectangles.drop first) :=
      List.mem_iff_getElem?.mpr ⟨index, List.getElem?_zip_eq_some.mpr
        ⟨present, by rw [List.getElem?_drop]; exact placed⟩⟩
    have missed := List.find?_eq_none.mp found _ pair
    simp only [hit, decide_eq_true_eq] at missed
    exact missed bounds
  | some pair =>
    obtain ⟨span, rect⟩ := pair
    have bounds := List.find?_some found
    simp only [hit, decide_eq_true_eq] at bounds
    change contains span rank.val cell at bounds
    obtain ⟨index, present⟩ := List.mem_iff_getElem?.mp (List.mem_of_find?_eq_some found)
    obtain ⟨member, placed⟩ := List.getElem?_zip_eq_some.mp present
    rw [List.getElem?_drop] at placed
    dsimp only [first] at placed
    have size := pointer_size placement admitted member
    simp only [List.getElem?_map, placed, Option.map_some, Option.some.injEq] at size
    have inside := (admitted.2.2.2.2.2.2.2.1 rect (List.mem_of_getElem? placed)).1
    have fits := (unpack_cell (fun _ _ => false) span _ _ bounds).1
    rw [← size] at fits
    exact ⟨span_rank placement (List.mem_of_getElem? member) bounds,
      Nat.mod_lt _ (Nat.two_pow_pos _), column_bound placement rect inside fits⟩

namespace LivePlan

variable {shape : Spec.Shape} {inst : Spec.Instance shape} (live : LivePlan inst)

/-- A selected arithmetic plan needs positive capacity even when every live count is zero.
`crates/binary-jolt-verifier/src/bitz/plan/mod.rs::plan_selected` -/
theorem reserved_count :
    0 < (MOpcode.all.map live.front.packing.placement.capacity).sum := by
  let placed := live.front.packing.placement
  change 0 < (MOpcode.all.map placed.capacity).sum
  rw [census_sum placed (capacities := shape.placement.integerCapacity) rfl]
  exact Nat.pos_of_ne_zero (Spec.capacityReserved inst (recovered_reserved inst _ live.admitted_plan))

/-- Both padded and unpadded layouts allocate at least one rank for a nonempty reservation.
`crates/binary-jolt-arith/src/integer/advice.rs::AdviceLayout::ranks` -/
theorem allocated : 0 < live.front.packing.placement.ranks := by
  rw [RecordPlacement.ranks]
  split
  · exact Nat.two_pow_pos _
  · exact live.reserved_count

end LivePlan

end BinaryJoltQed.Piop.Composition
