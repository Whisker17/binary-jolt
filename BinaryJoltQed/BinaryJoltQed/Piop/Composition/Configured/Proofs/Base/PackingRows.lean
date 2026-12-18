import BinaryJoltQed.Piop.Composition.Configured.Defs.Families
import BinaryJoltQed.Piop.Composition.Proofs.Honest.Packed
import BinaryJoltQed.Piop.Composition.Proofs.Honest.Trace
import BinaryJoltQed.Piop.Composition.Proofs.Honest.Widths

/-!
# Reading the configured integer placement

The chosen plan fixes the integer suffix of the committed sheets. The rank and width
identities locate each pointer and advice word in that suffix for either configuration
with M enabled.
-/

namespace BinaryJoltQed.Piop.Composition.Configured

section Trace

open Spec

variable {shape : Shape} {inst : Instance shape} {sheets : Witness shape}

/-- The selected logical layout reads the exact sheets supplied by the honest prover. -/
theorem LivePlan.honestPlacement (live : LivePlan inst)
    (input : HonestProverInput inst sheets) :
    ∃ execution : Integer.HonestPlacement (live.layout live.valid),
      execution.witness = sheets := by
  obtain ⟨valid, counts, capacities, state, premises, _⟩ := input.padded
  obtain ⟨table, straddles, integer, encoding, placed⟩ := input.table.encoding
  exact ⟨⟨inst.source, machineWindow inst, state, table, straddles, integer,
    valid, premises.windowFlag, premises.runs, encoding, Integer.Records.selected_lawful inst,
    (witnessGeometry_lawful shape inst).1,
    fun op => (counts op).trans (congrFun live.valid.population op), capacities⟩, placed.symm⟩

end Trace

section Grid

open Integer.Records Spec Rv64i
open private contains from BinaryJoltQed.Piop.Integer.Records.Proofs.Witness.Packing
open private familyBlocks family_sizes from BinaryJoltQed.Piop.Composition.Proofs.Honest.Segments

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

end Grid

section Digits

open Integer Integer.Records Spec Rv64i Protocol
open private padding_of_ranks from BinaryJoltQed.Piop.Composition.Proofs.Front
open private covered_span from BinaryJoltQed.Piop.Integer.Records.Proofs.Witness.Packing
open private rankLocation from BinaryJoltQed.Spec.Proofs.Integer
open private indicator_entry indicator_sizes from
  BinaryJoltQed.Piop.Composition.Proofs.Honest.Digits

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

end Digits

section Advice

open Integer Integer.Records Spec Rv64i
open private contains covered_span from BinaryJoltQed.Piop.Integer.Records.Proofs.Witness.Packing
open Integer.Records.Admission
open private shared_tiles from BinaryJoltQed.Piop.Integer.Records.Proofs.Admission.Plan
open private rank_record rank_lookup tileRecords mem_records records_nodup from
  BinaryJoltQed.Piop.Integer.Records.Proofs.Bridge
open private wideRecords wide_index from BinaryJoltQed.Piop.Integer.Records.Proofs.Witness.Ranks
open private rankLocation from BinaryJoltQed.Spec.Proofs.Integer
open private wordOffsets paired_column shared_entry wide_entry from
  BinaryJoltQed.Piop.Composition.Proofs.Honest.Advice

variable {shape : Spec.Shape} {inst : Instance shape} (live : LivePlan inst)

/-- Header tiles and the placement reader give the same rank to every class index. -/
theorem LivePlan.rank_entry {op : MOpcode} {index : ℕ}
    (active : index < live.front.packing.placement.counts op) :
    inst.integerRanks[(live.front.packing.placement.recordRanks op index).1]? =
      some (op, index) := by
  have entry := rank_record live.front.packing.placement op index active
  rw [rank_lookup] at entry
  rw [Instance.integerRanks, shared_tiles]
  exact entry

/-- Every live rank fits even when the allocator rounds the length up to a power of two. -/
theorem LivePlan.rank_bound {op : MOpcode} {index rank : ℕ}
    (entry : inst.integerRanks[rank]? = some (op, index)) :
    rank < live.front.packing.placement.ranks := by
  have layout := selectedLayout inst
  rw [live.placed] at layout
  have member := (rankLocation inst (layout := live.integer) layout entry).1
  rw [flattenSpans, List.mem_range, live.integer_dimensions.2.1] at member
  exact member

/-- The common advice width is 32 whenever the writer pairs or separates two halves. -/
theorem LivePlan.half_width (mixed : live.front.packing.placement.mixed) :
    2 ^ live.integer.adviceWidth = 32 := by
  let p := live.front.packing.placement
  have nz : p.wideCount ≠ 0 := by
    have h : p.mixed := mixed
    simp [RecordPlacement.mixed] at h
    exact h.1
  have stride : live.integer.adviceWidth + (if p.interleaved then 1 else 0) =
      p.wordLogStride := live.integer_dimensions.1
  change p.mixed = true at mixed
  cases h : p.interleaved <;>
    simp [RecordPlacement.wordLogStride, h, mixed, nz] at stride <;> rw [stride] <;> rfl

/-- The column order fills exactly one word of the stride selected at admission. -/
private theorem word_columns :
    let p := live.front.packing.placement
    let offsets := wordOffsets (2 ^ live.integer.adviceWidth) live.integer.inWord
    offsets.length = 2 ^ p.wordLogStride ∧
    ∀ cell < 2 ^ p.wordLogStride,
      offsets[cell]? = some (if p.interleaved then cell / 2 + cell % 2 * 32 else cell) := by
  intro p offsets
  have stride := live.integer_dimensions.1
  have paired : live.integer.inWord = p.interleaved := live.integer_dimensions.2.2.1
  unfold offsets
  rw [paired]
  rw [paired] at stride
  change live.integer.adviceWidth + (if p.interleaved then 1 else 0) = p.wordLogStride at stride
  rw [← stride]
  cases h : p.interleaved with
  | false =>
    have single (xs : List ℕ) : (xs.flatMap fun x => [x]) = xs := by
      induction xs with
      | nil => rfl
      | cons x xs ih => simp [ih]
    simp only [wordOffsets, Bool.false_eq_true, ↓reduceIte, Nat.add_zero, single,
      List.length_range]
    exact ⟨trivial, fun _ bound => List.getElem?_range bound⟩
  | true =>
    have width := live.half_width (live.placement_admitted.2.2.2.2.2.2.1.2.2.1 h).1
    simp only [↓reduceIte, pow_succ, width]
    exact ⟨by decide, paired_column⟩

variable (table : Fin (2 ^ shape.logT) → Fin 256 → Bool)
  (straddles : List StraddleRecord) (integer : List Constraints.Run.MRecord)

-- Matching the two block orders specializes both dyadic decompositions to the admitted ranks.
set_option maxHeartbeats 800000 in
/-- The packed shared reader returns the named bit, including the unused upper twins. -/
theorem LivePlan.shared_bit (rank cell : ℕ) (hr : rank < live.front.packing.placement.ranks)
    (hc : cell < 2 ^ live.front.packing.placement.wordLogStride) :
    let p := live.front.packing.placement
    p.packedBit (inst.placeRecords table straddles integer) p.sharedSpans 0 rank cell =
      inst.recordBit straddles integer
        (.advice rank (if p.interleaved then cell / 2 + cell % 2 * 32 else cell)) := by
  intro p
  have covered : ∃ s ∈ p.sharedSpans, contains s rank cell := by
    unfold RecordPlacement.sharedSpans
    exact covered_span hr hc
  refine live.packed_entry table straddles integer p.sharedSpans 0 rank cell
    (.advice rank (if p.interleaved then cell / 2 + cell % 2 * 32 else cell)) covered ?_
  exact shared_entry p shape.logT live.integer (inst.integerRanks.map Prod.fst)
    live.integer_dimensions.2.1 rank cell _ hr (word_columns live).1 ((word_columns live).2 cell hc)

/-- Retaining the original rank when filtering wide records locates the writer's upper row. -/
theorem LivePlan.upper_entry (op : MOpcode) (index : ℕ)
    (active : index < live.front.packing.placement.counts op) (wide : op.width = 64) :
    let p := live.front.packing.placement
    ((inst.integerRanks.map Prod.fst).zipIdx.filter fun pair =>
      decide (32 < Constraints.Run.MOp.width pair.1))[(p.recordRanks op index).2]? =
        some (op, (p.recordRanks op index).1) := by
  intro p
  let keep := fun pair : (MOpcode × ℕ) × ℕ => pair.1.1.width == 64
  let key := fun pair : (MOpcode × ℕ) × ℕ => (pair.1.1, pair.2)
  have mapped : (inst.integerRanks.map Prod.fst).zipIdx = inst.integerRanks.zipIdx.map key := by
    apply List.ext_getElem <;> simp [key]
  have agrees : (fun pair => decide (32 < Constraints.Run.MOp.width (key pair).1)) = keep := by
    funext pair
    rcases pair with ⟨⟨op, _⟩, _⟩
    cases op <;> rfl
  have entries : (inst.integerRanks.zipIdx.filter keep).map Prod.fst =
      wideRecords (canonicalTiles p.counts) := by
    unfold wideRecords
    have order : inst.integerRanks = (canonicalTiles p.counts).flatMap tileRecords := by
      rw [Instance.integerRanks, shared_tiles]
      rfl
    rw [← order]
    conv_rhs => rw [← List.zipIdx_map_fst 0 inst.integerRanks, List.filter_map]
    rfl
  have found := wide_entry p op index active wide
  rw [← entries, List.getElem?_map] at found
  obtain ⟨⟨⟨a, i⟩, rank⟩, hit, eq⟩ := Option.map_eq_some_iff.mp found
  change (a, i) = (op, index) at eq
  obtain ⟨ha, hi⟩ := Prod.mk.inj eq
  subst a i
  have member := (List.mem_filter.mp (List.mem_of_getElem? hit)).1
  have entry : inst.integerRanks[rank]? = some (op, index) := List.mem_zipIdx_iff_getElem?.mp member
  have same := live.rank_entry active
  have unique : inst.integerRanks.Nodup := by
    rw [Instance.integerRanks, shared_tiles]
    exact records_nodup _
  obtain ⟨_, left⟩ := List.getElem?_eq_some_iff.mp entry
  obtain ⟨_, right⟩ := List.getElem?_eq_some_iff.mp same
  have atRank := unique.getElem_inj_iff.mp (left.trans right.symm)
  rw [mapped, List.filter_map, Function.comp_def, agrees, List.getElem?_map, hit, Option.map_some]
  exact congrArg (fun r => some (op, r)) atRank

end Advice

section Widths

open Integer Integer.Records Spec
open Integer.Records.Admission
open private shared_tiles from BinaryJoltQed.Piop.Integer.Records.Proofs.Admission.Plan
open private tileRecords rank_lookup records_length opcode_mem from
  BinaryJoltQed.Piop.Integer.Records.Proofs.Bridge
open private filtered_range_index from
  BinaryJoltQed.Piop.Composition.Proofs.Honest.Widths

variable {shape : Spec.Shape} {inst : Instance shape} (live : LivePlan inst)

/-- Both counts are the same header projection, including classes with no active records. -/
private theorem counts_eq :
    live.front.packing.placement.counts = live.front.stage.plan.layout.counts :=
  funext fun op => (live.valid.census op).symm

/-- The 32-bit scan visits exactly the nonzero dyadic tiles used by the writer. -/
theorem tiles_eq :
    recordTiles live.front.stage.plan.layout.counts =
      canonicalTiles live.front.packing.placement.counts := by
  rw [← counts_eq live]
  symm
  let p := live.front.packing.placement
  apply canonicalTiles_eq_recordTiles
  intro op
  have admitted : p.Admitted := live.placement_admitted
  have allocation := admitted.2.2.2.2.2.2.1
  have time := admitted.2.2.2.1
  have capacity : p.capacity op ≤ (MOpcode.all.map p.capacity).sum :=
    List.le_sum_of_mem (List.mem_map.mpr ⟨_, opcode_mem _, rfl⟩)
  exact lt_of_le_of_lt ((allocation.1 op).trans (capacity.trans allocation.2.1))
    (Nat.pow_lt_pow_right (by decide) (by omega))

/-- The public record list expands the canonical tiles in their packed order. -/
private theorem records_eq :
    inst.integerRanks = (canonicalTiles live.front.packing.placement.counts).flatMap tileRecords := by
  rw [Instance.integerRanks, shared_tiles]
  rfl

/-- The arithmetic and placement readers agree at every rank, including padding. -/
theorem LivePlan.rank_record_eq (rank : ℕ) :
    live.front.stage.plan.rankRecord rank = live.front.packing.placement.atRank rank := by
  unfold ConfiguredLayout.rankRecord RecordPlacement.atRank
  rw [tiles_eq live]

/-- Every reserved record is wide exactly when the placement reserves no narrow records. -/
theorem LivePlan.shared_width :
    live.physical.sharedWidth = 2 ^ live.integer.adviceWidth := by
  let p := live.front.packing.placement
  have selected := selectedLayout inst
  rw [live.placed] at selected
  have layout : LiveLayout shape.placement.integerCapacity live.integer := selected
  have capacity : p.capacity = fun op => shape.placement.integerCapacity op.index := rfl
  have high : wideCount shape.placement.integerCapacity = p.wideCount := by
    simp [wideCount, RecordPlacement.wideCount, capacity, MOpcode.all, MOpcode.width,
      List.filter]
  have total : (MOpcode.all.map p.capacity).sum = ∑ op, shape.placement.integerCapacity op :=
    census_sum p capacity
  change (if p.wideCount = (MOpcode.all.map p.capacity).sum then 64 else 32) = _
  rw [(adviceProperties layout).1, high, total]
  split <;> rfl

/-- Every active opcode is at least as wide as the shared width. -/
theorem LivePlan.width_le (op : MOpcode) (index : ℕ)
    (active : index < live.front.packing.placement.counts op) :
    live.physical.sharedWidth ≤ op.width := by
  let p := live.front.packing.placement
  change index < p.counts op at active
  have reserved : 0 < p.capacity op :=
    lt_of_le_of_lt (Nat.zero_le _) (active.trans_le (capacityBound inst op.index))
  change (if p.wideCount = (MOpcode.all.map p.capacity).sum then 64 else 32) ≤ _
  by_cases same : p.wideCount = (MOpcode.all.map p.capacity).sum
  · rw [if_pos same]
    rcases op with o | o
    · simp [MOpcode.width]
    · exfalso
      simp only [RecordPlacement.wideCount] at same
      cases o <;> simp [MOpcode.all, MOpcode.width, List.filter] at same <;> omega
  · rw [if_neg same]
    rcases op with o | o <;> simp [MOpcode.width]

/-- Filtering the rank numbers by the lookup keeps the indices of exactly the wide rows. -/
private theorem upper_indices (width : live.physical.sharedWidth = 32) :
    let keep := fun rank => (live.front.stage.plan.rankRecord rank).any fun entry =>
      decide (live.physical.sharedWidth < entry.1.width)
    ((inst.integerRanks.map Prod.fst).zipIdx.filter fun pair =>
      decide (32 < Constraints.Run.MOp.width pair.1)).map Prod.snd =
        (List.range inst.integerRanks.length).filter keep := by
  intro keep
  have order : (inst.integerRanks.map Prod.fst).zipIdx.map Prod.snd =
      List.range inst.integerRanks.length := by
    rw [List.zipIdx_map_snd, ← List.range_eq_range', List.length_map]
  rw [← order, List.filter_map]
  apply congrArg (List.map Prod.snd)
  apply List.filter_congr
  rintro ⟨op, rank⟩ member
  have entry : (inst.integerRanks.map Prod.fst)[rank]? = some op :=
    List.mem_zipIdx_iff_getElem?.mp member
  rw [List.getElem?_map] at entry
  obtain ⟨⟨other, index⟩, hit, eq⟩ := Option.map_eq_some_iff.mp entry
  change other = op at eq
  subst other
  rw [records_eq live, ← rank_lookup] at hit
  simp only [Function.comp_def, keep, live.rank_record_eq, hit, Option.any_some, width]
  cases op <;> rfl

/-- The upper-word rank counts precisely the wide records preceding this shared rank. -/
theorem LivePlan.upper_slot (op : MOpcode) (index : ℕ)
    (active : index < live.front.packing.placement.counts op) (wide : op.width = 64)
    (mixed : live.front.packing.placement.mixed) :
    let p := live.front.packing.placement
    live.physical.upperSlot (p.recordRanks op index).1 =
      (p.recordRanks op index).2 := by
  intro p
  have width := live.shared_width.trans (live.half_width mixed)
  have entry := congrArg (Option.map Prod.snd) (live.upper_entry op index active wide)
  rw [← List.getElem?_map, upper_indices live width, Option.map_some] at entry
  exact filtered_range_index entry

/-- The interleaving predicate compares the same two rounded capacities as the allocator. -/
theorem LivePlan.in_word : live.physical.inWord = live.front.packing.placement.interleaved := by
  let p := live.front.packing.placement
  change (p.interleaved && decide (live.physical.sharedWidth = 32 ∧ 0 < p.wideCount ∧
    Nat.clog 2 p.wideCount = Nat.clog 2 (MOpcode.all.map p.capacity).sum)) = p.interleaved
  cases h : p.interleaved with
  | false => rfl
  | true =>
    obtain ⟨mixed, same⟩ := live.placement_admitted.2.2.2.2.2.2.1.2.2.1 h
    have width := live.shared_width.trans (live.half_width mixed)
    have pos : 0 < p.wideCount := by
      have hm : p.mixed = true := mixed
      simp [RecordPlacement.mixed] at hm
      exact Nat.pos_of_ne_zero hm.1
    have height : Nat.clog 2 p.ranks = Nat.clog 2 (MOpcode.all.map p.capacity).sum := by
      simp only [RecordPlacement.ranks]
      split
      · exact Nat.clog_pow 2 _ (by decide)
      · rfl
    have equal : Nat.clog 2 p.wideCount = Nat.clog 2 (MOpcode.all.map p.capacity).sum :=
      same.trans height
    simp [width, pos, equal]

end Widths

section Packed

open Integer Integer.Records Spec Rv64i
open private positive_wide covered_span from
  BinaryJoltQed.Piop.Integer.Records.Proofs.Witness.Packing
open private grid_entry from BinaryJoltQed.Piop.Composition.Proofs.Honest.Port.Rows
open private HonestPlacement.liveChecks from BinaryJoltQed.Piop.Integer.Proofs.Placement
open private advice_cell pointer_of_points from
  BinaryJoltQed.Piop.Composition.Proofs.Honest.Packed

variable {shape : Spec.Shape} {inst : Instance shape} (live : LivePlan inst)
  (table : Fin (2 ^ shape.logT) → Fin 256 → Bool)
  (straddles : List StraddleRecord) (integer : List Constraints.Run.MRecord)

/-- A high bit in a separate upper word uses the rank among wide records, with no padding gaps. -/
theorem LivePlan.upper_bit (op : MOpcode) (index cell : ℕ)
    (active : index < live.front.packing.placement.counts op) (wide : op.width = 64)
    (mixed : live.front.packing.placement.mixed)
    (plain : live.front.packing.placement.interleaved = false) (hc : cell < 32) :
    let p := live.front.packing.placement
    p.packedBit (inst.placeRecords table straddles integer) p.upperSpans p.sharedSpans.length
      (p.recordRanks op index).2 cell =
        inst.recordBit straddles integer (.advice (p.recordRanks op index).1 (32 + cell)) := by
  intro p
  obtain ⟨lookup, valid⟩ := upper_lookup p live.placement_admitted
  have upper : p.upperSpans = Integer.Records.recordSpans p.wideCount (2 ^ 5) := by
    simp [RecordPlacement.upperSpans, show p.mixed = true from mixed,
      show p.interleaved = false from plain]
  have layout : live.integer.upper = some (p.wideCount, 5) := by
    rw [live.integer_dimensions.2.2.2, mixed, plain]
    rfl
  have words : (Spec.recordSpans (List.range live.integer.ranks)).length = p.sharedSpans.length := by
    simp only [Spec.recordSpans, live.integer_dimensions.2.1, shared_spans, List.length_map,
      List.length_range, p]
  have slot := (valid op index active wide).1
  have cell : cell < 2 ^ 5 := lt_of_lt_of_eq hc (by norm_num)
  have entry := congrArg (Option.map Prod.snd) (live.upper_entry op index active wide)
  rw [← List.getElem?_map, Option.map_some] at entry
  refine live.packed_entry table straddles integer _ _ _ _ _ ?_ ?_
  · rw [upper]
    exact covered_span slot cell
  intro i span found
  rw [upper] at found
  obtain ⟨names, hit, read⟩ := upper_names _ p.wideCount 32 entry slot cell i span found
  refine ⟨names, ?_, read⟩
  rw [integerCells, List.append_assoc,
    List.getElem?_append_right (by simp only [List.length_map, words]; exact Nat.le_add_right _ _),
    List.length_map, words, Nat.add_sub_cancel_left, layout, live.half_width mixed]
  simp only [Option.toList_some, List.flatMap_cons, List.flatMap_nil, List.append_nil]
  rw [List.getElem?_append_left]
  · exact hit
  · exact (List.getElem?_eq_some_iff.mp hit).choose

/-- The decoder truncates at the opcode width and reads every lower bit from the assigned cell. -/
private theorem advice_read {index : ℕ} {record : Constraints.Run.MRecord}
    (active : index < live.front.packing.placement.counts record.op)
    (found : (integer.filter fun r => r.op = record.op)[index]? = some record) :
    let p := live.front.packing.placement
    (p.advice (inst.placeRecords table straddles integer) record.op index).setWidth
      (Constraints.Run.MOp.width record.op) = record.committed.advice := by
  intro p
  let op : MOpcode := record.op
  have entry := live.rank_entry active
  have rank := live.rank_bound entry
  have stored (i : ℕ) :
      inst.recordBit straddles integer (.advice (p.recordRanks op index).1 i) =
        record.committed.advice.getLsbD i := by
    simp only [Instance.recordBit, show inst.integerRanks[(p.recordRanks op index).1]? =
      some (op, index) from entry, Option.bind_some, show (integer.filter
      fun r => r.op = op)[index]? = some record from found, Option.any_some]
  apply BitVec.eq_of_getLsbD_eq
  intro bit hb
  have low : bit < op.width := hb
  have width : op.width = 64 ∨ op.width = 32 := by cases op <;> simp [MOpcode.width]
  have bound : bit < 64 := by omega
  rw [BitVec.getLsbD_setWidth, decide_eq_true hb, Bool.true_and,
    advice_cell p (inst.placeRecords table straddles integer) op index bit low]
  by_cases inter : p.interleaved
  · have mixed := (live.placement_admitted.2.2.2.2.2.2.1.2.2.1 inter).1
    have stride : p.wordLogStride = 6 := by
      have h : p.mixed = true := mixed
      simp [RecordPlacement.mixed] at h
      simp [RecordPlacement.wordLogStride, h.1, inter]
    rw [ite_eq_left inter, live.shared_bit table straddles integer _ _ rank
      (by rw [stride]; omega), ite_eq_left inter, stored]
    congr 1
    omega
  rw [ite_eq_right inter]
  by_cases split : p.mixed && decide (32 ≤ bit)
  · obtain ⟨mixed, top⟩ := Bool.and_eq_true_iff.mp split
    have high := of_decide_eq_true top
    have wide : op.width = 64 := by omega
    rw [ite_eq_left split, live.upper_bit table straddles integer op index _ active wide
      mixed (Bool.eq_false_iff.mpr inter) (by omega), Nat.add_sub_of_le high]
    exact stored bit
  · have fitsCell : bit < 2 ^ p.wordLogStride := by
      by_cases top : 32 ≤ bit
      · have single : p.mixed = false := by simpa [top] using split
        have wide : op.width = 64 := by omega
        have nz : p.wideCount ≠ 0 := positive_wide live.placement_admitted op index active wide
        simp [RecordPlacement.wordLogStride, nz, single, bound]
      · unfold RecordPlacement.wordLogStride
        split <;> omega
    rw [ite_eq_right split, live.shared_bit table straddles integer _ _ rank fitsCell,
      ite_eq_right inter]
    exact stored bit

/-- The class-local decoder follows the unique cycle pointer and recovers the committed advice. -/
private theorem packed_read {op : MOpcode} {index : ℕ} {record : Constraints.Run.MRecord}
    (active : index < live.front.packing.placement.counts op) (same : record.op = op)
    (found : (integer.filter fun r => r.op = op)[index]? = some record)
    (bound : record.cycle < 2 ^ shape.logT) :
    Bridge.packedRecord live.front.packing (inst.placeRecords table straddles integer) op index =
      record.committed := by
  subst op
  let sheets := inst.placeRecords table straddles integer
  have entry := live.rank_entry active
  have points := live.points_to table straddles integer entry found bound
  have pointer := pointer_of_points live.placement_admitted sheets record.op index
    ⟨record.cycle, bound⟩ (live.rank_bound entry) points
  have advice := advice_read live table straddles integer active found
  exact congrArg₂ (fun cycle word => Constraints.Run.CommittedMRecord.mk cycle record.op word)
    (congrArg Fin.val pointer) advice

/-- Grouping the records by opcode changes only the order of their committed projections. -/
theorem LivePlan.packed_lawful :
    live.front.stage.plan.geometry.Lawful (2 ^ Protocol.Tables.logKRam inst.admitted.widths) := by
  obtain ⟨admitted, lawful⟩ := selected_lawful inst
  refine ⟨admitted, ?_⟩
  intro table straddles integer spare fits representable
  have projected := lawful table straddles integer spare fits representable
  refine ⟨projected.native, projected.straddle, ?_⟩
  apply List.Perm.trans _ ((groupedInteger integer).map Constraints.Run.MRecord.committed)
  apply List.Perm.of_eq
  rw [List.map_flatMap]
  change (MOpcode.all.flatMap fun op => (List.range (live.sparse.layout.counts op)).map
      (Bridge.packedRecord live.front.packing (inst.placeRecords table straddles integer) op)) = _
  apply List.flatMap_congr
  intro op _
  have length : (integer.filter fun r => r.op = op).length = live.sparse.layout.counts op :=
    (fits.1 op).trans (congrFun live.valid.population op)
  rw [← List.filterMap_eq_map]
  apply filterMapRange _ _ _ _ length.le
  intro i active
  have bound := active.trans_eq length.symm
  have found := List.getElem?_eq_getElem bound
  obtain ⟨member, same⟩ := List.mem_filter.mp (List.getElem_mem bound)
  rw [found, Option.map_some]
  exact congrArg some (packed_read live table straddles integer
    (active.trans_eq (live.valid.census op)) (of_decide_eq_true same) found
    (representable.2 _ member))

/-- The packed front uses the original honest witness, including the native and straddle bits. -/
theorem LivePlan.packed_execution {sheets : Witness shape} (input : HonestProverInput inst sheets) :
    ∃ execution : HonestPlacement live.front.stage.plan, execution.witness = sheets := by
  obtain ⟨execution, placed⟩ := live.honestPlacement input
  exact ⟨⟨execution.program, execution.window, execution.finalState, execution.table,
    execution.straddle, execution.integer, execution.valid, execution.windowFlag, execution.runs,
    execution.encoding, live.packed_lawful, execution.nativeColumns, execution.counts,
    execution.straddleFit⟩, placed⟩

/-- The arithmetic stage accepts these sheets and the live classes pass their sparse checks. -/
theorem LivePlan.arithmetic_input {sheets : Witness shape} (input : HonestProverInput inst sheets) :
    ((), sheets) ∈ live.front.stage.inputLanguage ∧
    ∀ op i, i < live.front.stage.plan.layout.counts op →
      SparseChecksHold op (live.front.stage.plan.recordsOf sheets op i) := by
  obtain ⟨execution, placed⟩ := live.packed_execution input
  refine ⟨(honestPlacement_stage live.front.stage execution () sheets placed.symm trivial).2, ?_⟩
  rw [← placed]
  exact fun op i active => (HonestPlacement.liveChecks execution op i active).2

end Packed

end BinaryJoltQed.Piop.Composition.Configured
