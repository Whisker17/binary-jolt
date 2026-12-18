import BinaryJoltQed.Piop.Composition.Proofs.Honest.Digits
import BinaryJoltQed.Piop.Integer.Records.Proofs.Witness.Ranks

/-!
# Reading the shared and separate advice rectangles

The writer enumerates the two halves of an interleaved word in pairs. The separate
upper rectangle instead enumerates only the wide records, still in shared rank order.
-/

namespace BinaryJoltQed.Piop.Composition

open Integer Integer.Records Spec Rv64i
open private contains covered_span from BinaryJoltQed.Piop.Integer.Records.Proofs.Witness.Packing
open Integer.Records.Admission
open private shared_tiles from BinaryJoltQed.Piop.Integer.Records.Proofs.Admission.Plan
open private rank_record rank_lookup tileRecords mem_records records_nodup from
  BinaryJoltQed.Piop.Integer.Records.Proofs.Bridge
open private wideRecords wide_index from BinaryJoltQed.Piop.Integer.Records.Proofs.Witness.Ranks
open private grid_entry from BinaryJoltQed.Piop.Composition.Proofs.Honest.Port.Rows
open private slice_entry from BinaryJoltQed.Piop.Composition.Proofs.Honest.Grid
open private rankLocation from BinaryJoltQed.Spec.Proofs.Integer

/-- The indices of the advice bits in one row of the shared rectangle. -/
private def wordOffsets (width : ℕ) (paired : Bool) : List ℕ :=
  (List.range width).flatMap fun bit => if paired then [bit, width + bit] else [bit]

/-- A pair of consecutive columns contains the low bit and its upper twin. -/
private theorem paired_column (cell : ℕ) (bound : cell < 64) :
    (wordOffsets 32 true)[cell]? = some (cell / 2 + cell % 2 * 32) := by
  have indices : [0, 1][cell % 2]? = some (cell % 2) := by
    rcases show cell % 2 = 0 ∨ cell % 2 = 1 by omega with h | h <;> rw [h] <;> rfl
  have entry := grid_entry (List.range 32) [0, 1] (fun bit half => bit + half * 32)
    (List.getElem?_range (show cell / 2 < 32 by omega)) indices
  have rows (bit : ℕ) : [0, 1].map (fun half => bit + half * 32) = [bit, 32 + bit] := by
    simp [Nat.add_comm]
  simp only [rows, List.length_cons, List.length_nil, Nat.mod_add_div] at entry
  exact entry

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

/-- The first blocks of the integer writer list each rank's advice bits in word order. -/
private theorem shared_prefix (time : ℕ) (layout : IntegerPlacement) (opcodes : List MOpcode) :
    let cols := wordOffsets (2 ^ layout.adviceWidth) layout.inWord
    let groups := (Spec.recordSpans (List.range layout.ranks)).map fun block =>
      block.flatMap fun r => cols.map (RecordCell.advice r)
    ∃ tail, integerCells time layout opcodes = groups ++ tail := by
  intro cols groups
  rw [integerCells, List.append_assoc]
  refine ⟨_, congrArg (· ++ _) ?_⟩
  apply List.map_congr_left
  intro block _
  apply List.flatMap_congr
  intro r _
  unfold cols wordOffsets
  rw [List.map_flatMap]
  apply List.flatMap_congr
  intro bit _
  split <;> rfl

/-- The offset inside a shared span identifies the writer's bit at that rank. -/
private theorem shared_entry (p : RecordPlacement) (time : ℕ) (layout : IntegerPlacement)
    (opcodes : List MOpcode) (ranks : layout.ranks = p.ranks) (rank cell bit : ℕ)
    (hr : rank < p.ranks)
    (width : (wordOffsets (2 ^ layout.adviceWidth) layout.inWord).length = 2 ^ p.wordLogStride)
    (column : (wordOffsets (2 ^ layout.adviceWidth) layout.inWord)[cell]? = some bit)
    (i : ℕ) (span : RecordSpan) (found : p.sharedSpans[i]? = some span) :
    ∃ names, (integerCells time layout opcodes)[0 + i]? = some names ∧
      (contains span rank cell →
        names[(rank - span.first) * 2 ^ span.logWidth + (cell - span.offset)]? =
          some (.advice rank bit)) := by
  let cols := wordOffsets (2 ^ layout.adviceWidth) layout.inWord
  let rows := List.range p.ranks
  obtain ⟨tail, written⟩ := shared_prefix time layout opcodes
  rw [ranks] at written
  rw [shared_spans, List.getElem?_map] at found
  obtain ⟨height, hh, rfl⟩ := Option.map_eq_some_iff.mp found
  have block : (Spec.recordSpans rows)[i]? =
      some ((rows.drop (dyadicStart rows.length height)).take (2 ^ height)) := by
    simp only [Spec.recordSpans, rows, List.length_range, List.getElem?_map, hh, Option.map_some]
    rfl
  have entry := congrArg (Option.map fun block : List ℕ =>
    block.flatMap fun r => cols.map (RecordCell.advice r)) block
  rw [← List.getElem?_map, Option.map_some] at entry
  rw [written, Nat.zero_add, List.getElem?_append_left (List.getElem?_eq_some_iff.mp entry).choose]
  refine ⟨_, entry, fun inside => ?_⟩
  have row := slice_entry (k := height) rows (List.getElem?_range hr)
    (by rw [show rows.length = p.ranks from List.length_range]; exact inside.1)
    (by rw [show rows.length = p.ranks from List.length_range]; exact inside.2.1)
  have hit := grid_entry _ cols RecordCell.advice row column
  rw [show cols.length = 2 ^ p.wordLogStride from width, show rows.length = p.ranks from List.length_range,
    Nat.add_comm, Nat.mul_comm] at hit
  rw [show rows.length = p.ranks from List.length_range]
  exact hit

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

/-- Filtering in tile order gives the offset of a wide record among all upper halves. -/
private theorem wide_entry (p : RecordPlacement) (op : MOpcode) (index : ℕ)
    (active : index < p.counts op) (wide : op.width = 64) :
    (wideRecords (canonicalTiles p.counts))[(p.recordRanks op index).2]? = some (op, index) := by
  dsimp only [RecordPlacement.recordRanks]
  split
  · rename_i miss
    obtain ⟨tile, member, hit⟩ := List.mem_flatMap.mp ((mem_records _ _ _).mpr active)
    obtain ⟨j, hj, heq⟩ := List.mem_map.mp hit
    simp only [Prod.mk.injEq] at heq
    have bound := List.mem_range.mp hj
    exact False.elim (List.find?_eq_none.mp miss tile member (by simp [heq.1]; omega))
  · rename_i tile found
    have hit := List.find?_some found
    simp only [decide_eq_true_eq] at hit
    obtain ⟨opcode, lo, high⟩ := hit
    have get := wide_index _ 0 tile (List.mem_of_find?_eq_some found)
      ((congrArg MOpcode.width opcode).trans wide) (index - tile.localStart) (by omega)
    rw [Nat.add_sub_of_le lo, opcode] at get
    exact get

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

end BinaryJoltQed.Piop.Composition
