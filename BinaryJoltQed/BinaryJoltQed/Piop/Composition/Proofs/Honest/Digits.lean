import BinaryJoltQed.Piop.Composition.Proofs.Honest.Grid
import BinaryJoltQed.Spec.Proofs.Integer

/-!
# Pointers of live integer records

The integer pointer is split across ranks and across the concatenation of all
nonzero digit indicators. The class index selects the record before this split.
-/

namespace BinaryJoltQed.Piop.Composition

open Integer Integer.Records Spec Rv64i Protocol
open private padding_of_ranks from BinaryJoltQed.Piop.Composition.Proofs.Front
open private exponents from BinaryJoltQed.Piop.Integer.Records.Proofs.Selected.Suffix
open private covered_span from BinaryJoltQed.Piop.Integer.Records.Proofs.Witness.Packing
open private flattened_entry from BinaryJoltQed.Piop.Composition.Proofs.Honest.Indicators
open private rankLocation from BinaryJoltQed.Spec.Proofs.Integer

variable {shape : Spec.Shape} {inst : Instance shape} (live : LivePlan inst)

-- Reconstructing the descriptor reduces the padded and unpadded layouts at the live counts.
set_option maxHeartbeats 700000 in
/-- The selected suffix fixes the shared stride, padded ranks and optional upper segment. -/
theorem LivePlan.integer_dimensions :
    let p := live.front.packing.placement
    (live.integer.adviceWidth + if live.integer.inWord then 1 else 0) = p.wordLogStride ∧
      live.integer.ranks = p.ranks ∧ live.integer.inWord = p.interleaved ∧
      live.integer.upper = (if p.mixed && !p.interleaved then
        some (p.wideCount, 5) else none) := by
  let physical : PhysicalLayout inst :=
    ⟨publicRows inst, decide ((∑ opcode, shape.placement.integerCapacity opcode) ≠ live.integer.ranks),
      live.integer.inWord, live.integer.pointerChunks⟩
  let placement := physical.placement inst
  have reserved := capacityReserved inst (recovered_reserved inst _ live.admitted_plan)
  obtain ⟨header, placed, _⟩ := acceptedFields inst
  obtain ⟨interleave, chunks, padded, allowed, chosen⟩ :=
    selected_parameters (shapeLayout inst).1 reserved
  have integer := Option.some.inj (live.placed.symm.trans chosen)
  have count : placement.pointerChunks = chunks := by
    change live.integer.pointerChunks = chunks
    rw [integer]
    cases padded <;> rfl
  have suffix : placement.UsesSuffix inst.admitted := by
    apply selected_suffix placement _ header.symm (capacities := shape.placement.integerCapacity)
      rfl (fun op => capacityBound inst op.index) (capacityFits inst) reserved
      (count.symm ▸ allowed) interleave
    · rw [placed, live.placed, count]
      change some live.integer = some (reservedLayout shape.placement.integerCapacity interleave chunks
        (decide ((∑ opcode, shape.placement.integerCapacity opcode) ≠ live.integer.ranks)))
      rw [integer]
      exact congrArg some (padding_of_ranks (adviceLayout shape.placement.integerCapacity interleave chunks)
        padded)
    · rw [count]
      change live.integer.inWord = (adviceLayout shape.placement.integerCapacity interleave chunks).inWord
      rw [integer]
      cases padded <;> rfl
    · rw [placed]; rfl
  obtain ⟨layout, selected, _, dimensions⟩ := suffix.2.2.2 live.allocated.ne'
  rw [placed, live.placed, Option.some.injEq] at selected
  subst layout
  exact dimensions

/-- One packed word span corresponds to each range of record ranks. -/
theorem shared_spans (p : RecordPlacement) :
    p.sharedSpans = (Spec.dyadicSpans p.ranks).map fun height =>
      ⟨dyadicStart p.ranks height, height, 0, p.wordLogStride⟩ := by
  have word : Spec.dyadicSpans (2 ^ p.wordLogStride) = [p.wordLogStride] ∧
      dyadicStart (2 ^ p.wordLogStride) p.wordLogStride = 0 := by
    unfold RecordPlacement.wordLogStride
    split <;> decide
  rw [RecordPlacement.sharedSpans, Integer.Records.recordSpans, exponents, exponents, word.1]
  simp only [List.flatMap_cons, List.flatMap_nil, List.append_nil, word.2]

/-- Flattening the packed digit list contributes one indicator per nonzero value. -/
private theorem indicator_sizes (widths : List ℕ) :
    (pointerIndicators widths).map List.length = widths.map Layout.indicators := by
  unfold pointerIndicators
  rw [List.map_map]
  simp only [Function.comp_def, List.length_map, List.length_range]
  conv_rhs => rw [← List.zipIdx_map_fst 0 widths, List.map_map]
  rfl

/-- The digit and its nonzero value determine the corresponding concatenated pointer column. -/
private theorem indicator_entry (widths : List ℕ) (i : Fin widths.length)
    (value : ℕ) (lo : 1 ≤ value) (hi : value < 2 ^ widths[i]) :
    (pointerIndicators widths).flatten[((widths.take i.val).map Layout.indicators).sum + value - 1]? =
      some ⟨(widths.take i.val).sum, widths[i], value⟩ := by
  let digit := (List.range (Layout.indicators widths[i])).map fun j =>
    PointerIndicator.mk (widths.take i.val).sum widths[i] (j + 1)
  have found : (pointerIndicators widths)[i.val]? = some digit := by
    simp only [pointerIndicators, List.getElem?_map, List.getElem?_zipIdx,
      List.getElem?_eq_getElem i.isLt, Option.map_some, Nat.zero_add]
    rfl
  have entry : digit[value - 1]? = some ⟨(widths.take i.val).sum, widths[i], value⟩ := by
    have inside : value - 1 < Layout.indicators widths[i] := by unfold Layout.indicators; omega
    simp only [digit, List.getElem?_map, List.getElem?_range inside, Option.map_some,
      Nat.sub_add_cancel lo]
  have start := flattened_entry _ found entry
  rw [List.length_flatten, List.map_take, indicator_sizes, ← List.map_take] at start
  rw [Nat.add_sub_assoc lo]
  exact start

/-- The first packed pointer rectangle follows the shared and optional upper words. -/
private theorem pointer_blocks :
    let p := live.front.packing.placement
    let start := p.sharedSpans.length + p.upperSpans.length
    let cols := (pointerIndicators p.pointerWidths).flatten
    (integerCells shape.logT live.integer (inst.integerRanks.map Prod.fst)).drop start =
      (Integer.Records.recordSpans p.ranks cols.length).map fun span =>
        (((List.range p.ranks).drop span.first).take (2 ^ span.logRecords)).flatMap fun rank =>
          ((cols.drop span.offset).take (2 ^ span.logWidth)).map (RecordCell.pointer rank) := by
  intro p start cols
  have dims := live.integer_dimensions
  have ranks : live.integer.ranks = p.ranks := dims.2.1
  have words : (Spec.recordSpans (List.range live.integer.ranks)).length =
      p.sharedSpans.length := by
    simp only [Spec.recordSpans, ranks, shared_spans, List.length_map, List.length_range]
  have upper {β : Type} (f : ℕ × ℕ → List β)
      (sized : ∀ x, (f x).length = (Spec.dyadicSpans x.1).length) :
      (live.integer.upper.toList.flatMap f).length = p.upperSpans.length := by
    rw [dims.2.2.2, RecordPlacement.upperSpans]
    change ((if p.mixed && !p.interleaved then some (p.wideCount, 5) else none).toList.flatMap
      f).length = _
    cases p.mixed && !p.interleaved
    · rfl
    · rw [upper_spans]
      simp [sized]
  have grid := span_grids (List.range p.ranks) cols RecordCell.pointer
  rw [List.length_range] at grid
  rw [← grid, integerCells, List.drop_left' (by
    simp only [start, List.length_append, List.length_map, words]
    rw [upper]
    rintro ⟨slots, stride⟩
    simp [Spec.recordSpans]), ranks]
  rfl

/-- An indicator reads its assigned column even when the rank is padding. -/
theorem LivePlan.pointer_bit (table : Fin (2 ^ shape.logT) → Fin 256 → Bool)
    (straddles : List StraddleRecord) (integer : List Constraints.Run.MRecord)
    (rank : ℕ) (inside : rank < live.front.packing.placement.ranks) :
    let p := live.front.packing.placement
    ∀ (i : Fin p.pointerWidths.length) (value : ℕ), 1 ≤ value → value < 2 ^ p.pointerWidths[i] →
      p.pointerBit (inst.placeRecords table straddles integer) rank i value =
        inst.recordBit straddles integer (.pointer rank
          ⟨(p.pointerWidths.take i.val).sum, p.pointerWidths[i], value⟩) := by
  intro p i value lo hi
  let cols := (pointerIndicators p.pointerWidths).flatten
  let column := ((p.pointerWidths.take i.val).map Layout.indicators).sum + value - 1
  let indicator := PointerIndicator.mk (p.pointerWidths.take i.val).sum p.pointerWidths[i] value
  have digit : cols[column]? = some indicator := indicator_entry p.pointerWidths i value lo hi
  have spans : p.pointerSpans = Integer.Records.recordSpans p.ranks cols.length := by
    have length : cols.length = (p.pointerWidths.map Layout.indicators).sum := by
      unfold cols
      rw [List.length_flatten, indicator_sizes]
    rw [RecordPlacement.pointerSpans, length]
  unfold RecordPlacement.pointerBit
  refine live.packed_entry table straddles integer _ _ _ _ (.pointer rank indicator)
    ?_ ?_
  · rw [spans]
    exact covered_span inside (List.getElem?_eq_some_iff.mp digit).choose
  · intro k span hs
    rw [spans] at hs
    rw [← List.getElem?_drop, pointer_blocks, List.getElem?_map, hs, Option.map_some]
    refine ⟨_, rfl, fun hit => ?_⟩
    have member := List.mem_iff_getElem?.mpr ⟨k, hs⟩
    exact span_entry RecordCell.pointer (List.getElem?_range inside) digit
      (by rw [List.length_range]; exact member) hit

/-- Each live rank points to its original execution cycle in the packed reader. -/
theorem LivePlan.points_to (table : Fin (2 ^ shape.logT) → Fin 256 → Bool)
    (straddles : List StraddleRecord) (integer : List Constraints.Run.MRecord)
    {op : MOpcode} {rank index : ℕ} {record : Constraints.Run.MRecord}
    (entry : inst.integerRanks[rank]? = some (op, index))
    (found : (integer.filter fun r => r.op = op)[index]? = some record)
    (bound : record.cycle < 2 ^ shape.logT) :
    let p := live.front.packing.placement
    p.PointsTo (inst.placeRecords table straddles integer) rank ⟨record.cycle, bound⟩ := by
  intro p i value lo hi
  have layout : LiveLayout shape.placement.integerCapacity live.integer := by
    have selected := selectedLayout inst
    rw [live.placed] at selected
    exact selected
  have inside : rank < p.ranks := by
    have member := (rankLocation inst layout entry).1
    rw [flattenSpans, List.mem_range, live.integer_dimensions.2.1] at member
    exact member
  rw [live.pointer_bit table straddles integer rank inside i value lo hi]
  simp only [Instance.recordBit, entry, Option.bind_some, found, Option.any_some]
  rfl

end BinaryJoltQed.Piop.Composition
