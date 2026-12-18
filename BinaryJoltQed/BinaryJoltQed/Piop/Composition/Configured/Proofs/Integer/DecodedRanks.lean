import BinaryJoltQed.Piop.Composition.Configured.Proofs.Base.PackingRows
import BinaryJoltQed.Piop.Composition.Configured.Proofs.Zicclsm.Placement

/-!
# Decoded integer ranks

Each live opcode and local index identifies one position in the decoded list, even
when two records have equal values. The packed reader and the decoder use the same
cells after the straddle rectangles on arbitrary sheets.
-/

namespace BinaryJoltQed.Piop.Composition.Configured

open Integer Integer.Records Spec Protocol
open private rank_lookup record_rank balanced_sum from
  BinaryJoltQed.Piop.Integer.Records.Proofs.Bridge
open private records_eq pointer_blocks from
  BinaryJoltQed.Piop.Composition.Configured.Proofs.Base.PackingRows

variable {shape : Spec.Shape} {inst : Instance shape} (live : LivePlan inst)
  (w : Witness shape)

/-- The shared lookup enumerates exactly the header tiles.
`crates/binary-jolt-arith/src/family/dyadic_tiles.rs::DyadicTiledTable::from_counts` -/
theorem LivePlan.rank_lookup_eq (rank : ℕ) :
    live.front.packing.placement.atRank rank = inst.integerRanks[rank]? := by
  rw [rank_lookup, records_eq live]

/-- Rank and class-local index are inverse on the live prefix.
`crates/binary-jolt-arith/src/integer/placement.rs::RecordPlacement::with_live_counts` -/
theorem LivePlan.rank_entry_iff {rank index : ℕ} {op : MOpcode} :
    inst.integerRanks[rank]? = some (op, index) ↔
      index < live.front.packing.placement.counts op ∧
      (live.front.packing.placement.recordRanks op index).1 = rank := by
  constructor
  · rw [← live.rank_lookup_eq]
    exact record_rank _
  · rintro ⟨active, rfl⟩
    exact live.rank_entry active

include live in
/-- Decoding skips the physically reserved padding. -/
theorem LivePlan.decoded_length :
    (inst.decodeInteger w).length = inst.integerRanks.length := by
  simp [Instance.decodeInteger, live.placed]

/-- The number of decoded records equals the live count of the arithmetic plan. -/
theorem LivePlan.decoded_live :
    (inst.decodeInteger w).length = live.front.stage.plan.liveRecords := by
  rw [live.decoded_length, rankCount, ← catalogueSum, ConfiguredLayout.liveRecords,
    ← show live.front.packing.placement.counts = live.front.stage.plan.layout.counts from
      funext fun op => live.front.packing.live op]
  rfl

/-- List positions correspond bijectively to live opcode-local indices. This keeps
equal records at distinct ranks separate. -/
noncomputable def LivePlan.decodedRanks :
    Fin (inst.decodeInteger w).length ≃
      (op : MOpcode) × Fin (live.front.packing.placement.counts op) where
  toFun i :=
    let pair := inst.integerRanks[i.val]'(i.isLt.trans_eq (live.decoded_length w))
    ⟨pair.1, pair.2, (live.rank_entry_iff.mp
      (List.getElem?_eq_getElem (i.isLt.trans_eq (live.decoded_length w)))).1⟩
  invFun x := ⟨(live.front.packing.placement.recordRanks x.1 x.2.val).1, by
    rw [live.decoded_length]
    exact (List.getElem?_eq_some_iff.mp (live.rank_entry x.2.isLt)).choose⟩
  left_inv i := Fin.ext (live.rank_entry_iff.mp
    (List.getElem?_eq_getElem (i.isLt.trans_eq (live.decoded_length w)))).2
  right_inv := by
    rintro ⟨op, index⟩
    have eq := (List.getElem?_eq_some_iff.mp (live.rank_entry index.isLt)).choose_spec
    have counts := congrArg live.front.packing.placement.counts (congrArg Prod.fst eq)
    exact Sigma.ext (congrArg Prod.fst eq) ((Fin.heq_ext_iff counts).mpr (congrArg Prod.snd eq))

section Names

open private StraddlePlacement.grid_nodup StraddlePlacement.names_nodup
  StraddlePlacement.addresses StraddlePlacement.address_names StraddlePlacement.flatten_cells from
  BinaryJoltQed.Piop.Composition.Configured.Proofs.Zicclsm.Placement
open private columns grid digits from BinaryJoltQed.Piop.Composition.Proofs.Honest.Segments
open private pairedBlocks from BinaryJoltQed.Spec.Proofs.Cells

private theorem distinct_digits (widths : List ℕ) :
    (pointerIndicators widths).flatten.Nodup := by
  rw [pointerIndicators, List.nodup_flatten]
  constructor
  · intro group mem
    obtain ⟨_, _, rfl⟩ := List.mem_map.mp mem
    exact List.nodup_range.map (by intro a b h; simpa using h)
  · rw [List.pairwise_map, List.pairwise_iff_getElem]
    intro i j hi hj lt d left right
    simp only [List.length_zipIdx] at hi hj
    simp only [List.getElem_zipIdx, Nat.zero_add, List.mem_map, List.mem_range] at left right
    obtain ⟨u, hu, rfl⟩ := left
    obtain ⟨_, _, eq⟩ := right
    have shift := (PointerIndicator.mk.inj eq).1
    have le := (List.take_sublist_take_left (l := widths) (show i + 1 ≤ j from lt)).sum_le_sum
      (fun _ _ => Nat.zero_le _)
    rw [List.sum_take_succ _ _ hi, shift] at le
    have zero : widths[i] = 0 := by omega
    simp [Layout.indicators, zero] at hu

private theorem flatten_rows {α β : Type} (rows : List α) (f : α → List β) :
    ((Spec.recordSpans rows).map fun span => span.flatMap f).flatten = rows.flatMap f := by
  conv_rhs => rw [← flattenSpans rows]
  generalize Spec.recordSpans rows = spans
  induction spans <;> simp_all

private theorem distinct_pointers (ranks : ℕ) (widths : List ℕ) :
    ((Spec.recordSpans (pointerIndicators widths).flatten).flatMap fun block =>
      (Spec.recordSpans (List.range ranks)).map fun span =>
        span.flatMap fun rank => block.map (RecordCell.pointer rank)).flatten.Nodup := by
  have digits := distinct_digits widths
  rw [← flattenSpans (pointerIndicators widths).flatten, List.nodup_flatten] at digits
  have merge (blocks : List (List PointerIndicator)) :
      (blocks.flatMap fun block => (Spec.recordSpans (List.range ranks)).map fun span =>
        span.flatMap fun rank => block.map (RecordCell.pointer rank)).flatten =
      blocks.flatMap fun block => (List.range ranks).flatMap fun rank =>
        block.map (RecordCell.pointer rank) := by
    induction blocks <;> simp_all only [List.flatMap_nil, List.flatten_nil, List.flatMap_cons,
      List.flatten_append, flatten_rows]
  rw [merge, List.nodup_flatMap]
  refine ⟨fun block mem => StraddlePlacement.grid_nodup List.nodup_range
    (digits.1 _ mem) RecordCell.pointer (by simp), ?_⟩
  refine digits.2.imp fun {a b} disjoint x hx hy => ?_
  obtain ⟨_, _, left⟩ := List.mem_flatMap.mp hx
  obtain ⟨_, _, right⟩ := List.mem_flatMap.mp hy
  obtain ⟨d, hd, rfl⟩ := List.mem_map.mp left
  obtain ⟨e, he, same⟩ := List.mem_map.mp right
  exact disjoint hd ((RecordCell.pointer.inj same).2 ▸ he)

private theorem distinct_shared (ranks width : ℕ) (paired : Bool) (pos : 0 < width) :
    ((List.range ranks).flatMap fun rank => (List.range width).flatMap fun bit =>
      if paired then [RecordCell.advice rank bit, .advice rank (width + bit)]
      else [.advice rank bit]).Nodup := by
  apply List.nodup_flatMap.mpr
  constructor
  · intro rank _
    apply List.nodup_flatMap.mpr
    refine ⟨fun bit _ => by cases paired <;> simp [pos.ne'], ?_⟩
    refine List.nodup_range.imp_of_mem fun {a b} ha hb ne x left right => ?_
    cases paired <;> simp [List.mem_range] at * <;> grind
  · refine List.nodup_range.imp fun {a b} ne x left right => ?_
    cases paired <;> simp [List.mem_flatMap] at left right <;> grind

private theorem distinct_upper (slots stride width : ℕ) (wide : List ℕ) (nd : wide.Nodup) :
    ((List.range slots).flatMap fun slot => (wide[slot]?).toList.flatMap fun rank =>
      (List.range (2 ^ stride)).map fun bit => RecordCell.advice rank (width + bit)).Nodup := by
  apply List.nodup_flatMap.mpr
  constructor
  · intro slot _
    cases wide[slot]? with
    | none => simp
    | some r =>
      rw [Option.toList_some, List.flatMap_singleton]
      exact List.nodup_range.map (by intro a b h; simpa using h)
  · refine List.nodup_range.imp fun {a b} ne x left right => ?_
    obtain ⟨r, hr, hx⟩ := List.mem_flatMap.mp left
    obtain ⟨s, hs, hy⟩ := List.mem_flatMap.mp right
    obtain ⟨_, _, rfl⟩ := List.mem_map.mp hx
    obtain ⟨_, _, eq⟩ := List.mem_map.mp hy
    obtain rfl := (RecordCell.advice.inj eq).1
    obtain ⟨_, h⟩ := List.getElem?_eq_some_iff.mp (Option.mem_toList.mp hr)
    obtain ⟨_, k⟩ := List.getElem?_eq_some_iff.mp (Option.mem_toList.mp hs)
    exact ne (nd.getElem_inj_iff.mp (h.trans k.symm))

private theorem distinct_integer (t : ℕ) (layout : IntegerPlacement)
    (separate : layout.inWord → layout.upper = none) (ops : List Constraints.Run.MOp) :
    (integerCells t layout ops).flatten.Nodup := by
  let wide := (ops.zipIdx.filter fun x => 2 ^ layout.adviceWidth <
    Constraints.Run.MOp.width x.1).map Prod.snd
  have nd : wide.Nodup := by
    have all : (ops.zipIdx.map Prod.snd).Nodup := by
      rw [List.zipIdx_map_snd, ← List.range_eq_range']
      exact List.nodup_range
    exact all.sublist (List.filter_sublist.map _)
  simp only [integerCells, List.flatten_append, List.nodup_append']
  refine ⟨⟨?_, ?_, ?_⟩, distinct_pointers _ _, ?_⟩
  · rw [flatten_rows]
    exact distinct_shared _ _ _ (Nat.two_pow_pos _)
  · cases layout.upper with
    | none => simp
    | some x =>
      rw [Option.toList_some, List.flatMap_singleton, flatten_rows]
      exact distinct_upper _ _ _ wide nd
  · intro x left right
    cases h : layout.inWord with
    | true => simp [separate h] at right
    | false =>
      rw [flatten_rows] at left
      obtain ⟨_, _, inside⟩ := List.mem_flatMap.mp left
      obtain ⟨bit, bound, same⟩ := List.mem_flatMap.mp inside
      simp [h] at same
      subst x
      have := List.mem_range.mp bound
      simp [List.mem_flatten, List.mem_flatMap] at right
      grind
  · intro x left right
    cases x <;> simp [List.mem_flatten, List.mem_flatMap] at left right
    grind

include live in
private theorem distinct_names : (inst.recordCells.map Prod.snd).Nodup := by
  have fits := blockSizes inst
  rw [← (shapeLayout inst).2.2.2.1] at fits
  change (((shape.placement.rects.zip (blocks inst)).flatMap StraddlePlacement.addresses).map
    Prod.snd).Nodup
  rw [List.map_flatMap]
  simp only [StraddlePlacement.address_names]
  change ((List.map Prod.snd (shape.placement.rects.zip (blocks inst))).flatten).Nodup
  rw [(pairedBlocks fits).1]
  simp only [blocks, live.placed, Option.toList_some, List.flatMap_singleton, List.flatten_append,
    List.nodup_append']
  have separate (h : live.integer.inWord) : live.integer.upper = none := by
    rw [live.integer_dimensions.2.2.2, ← live.integer_dimensions.2.2.1, h]
    simp
  refine ⟨?_, distinct_integer _ _ separate _, ?_⟩
  · simp only [Spec.StraddleFamily.all, List.flatMap_cons, List.flatMap_nil, List.append_nil]
    exact StraddlePlacement.names_nodup inst
  · intro x left right
    obtain ⟨block, hb, hx⟩ := List.mem_flatten.mp left
    obtain ⟨f, _, hf⟩ := List.mem_flatMap.mp hb
    have port := List.mem_flatten.mpr ⟨block, hf, hx⟩
    rw [StraddlePlacement.flatten_cells] at port
    cases paired : live.integer.inWord <;> cases x <;>
      simp [integerCells, paired, List.mem_flatten, List.mem_flatMap] at right
    all_goals cases f <;> simp [columns, digits, grid, List.mem_flatMap] at port

include live in
private theorem read_address {x y : ℕ} {name : RecordCell}
    (mem : ((x, y), name) ∈ inst.recordCells) :
    (if hs : y / 2 ^ shape.logT < 2 ^ shape.placement.logSheets then
      if hc : x < 256 then w ⟨_, hs⟩ (Fin.ofNat _ y) ⟨_, hc⟩ else false
    else false) = inst.readRecord w name := by
  obtain ⟨e, found⟩ := Option.isSome_iff_exists.mp
    ((List.find?_isSome (xs := inst.recordCells) (p := fun e => e.2 == name)).mpr
      ⟨_, mem, by simp⟩)
  have same : e.2 = name := by simpa using List.find?_some found
  obtain rfl : e = ((x, y), name) :=
    List.inj_on_of_nodup_map (distinct_names live) (List.mem_of_find?_eq_some found) mem same
  rw [Instance.readRecord, found]
  by_cases hs : y / 2 ^ shape.logT < 2 ^ shape.placement.logSheets
  · by_cases hc : x < 256
    · rw [dite_eq_left hs, dite_eq_left hc]
      simp only [dite_eq_left (And.intro hs (And.intro (Nat.mod_lt y (Nat.two_pow_pos _)) hc))]
      rfl
    · simp [hc]
  · simp [hs]

end Names

open private pointer_of_points from BinaryJoltQed.Piop.Composition.Proofs.Honest.Packed
open private contains covered_span from BinaryJoltQed.Piop.Integer.Records.Proofs.Witness.Packing
open private indicator_entry indicator_sizes from
  BinaryJoltQed.Piop.Composition.Proofs.Honest.Digits

/-- A packed hit reads the named cell on arbitrary sheets. The first integer rectangle
comes after all the port rectangles.
`crates/binary-jolt-arith/src/family/pointer/packed.rs::RecordRects::cell` -/
theorem LivePlan.read_packed_entry
    (spans : List RecordSpan) (start rank column : ℕ) (name : RecordCell)
    (cover : ∃ span ∈ spans, contains span rank column)
    (assigned : ∀ i span, spans[i]? = some span → ∃ names,
      (integerCells shape.logT live.integer (inst.integerRanks.map Prod.fst))[start + i]? =
        some names ∧ (contains span rank column →
          names[(rank - span.first) * 2 ^ span.logWidth + (column - span.offset)]? = some name)) :
    live.front.packing.placement.packedBit w
      spans start rank column = inst.readRecord w name := by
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
    exact read_address live w (address bounds)

/-- Packed pointer digits read the indicators used by the list decoder.
`crates/binary-jolt-arith/src/family/pointer/packed.rs::Pointer::packed_cell` -/
theorem LivePlan.read_pointer_bit
    (rank : ℕ) (inside : rank < live.front.packing.placement.ranks) :
    let p := live.front.packing.placement
    ∀ (i : Fin p.pointerWidths.length) (value : ℕ), 1 ≤ value → value < 2 ^ p.pointerWidths[i] →
      p.pointerBit w rank i value =
        inst.readRecord w (.pointer rank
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
  refine live.read_packed_entry w _ _ _ _ (.pointer rank indicator)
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

/-- A valid packed pointer decodes to its indicated cycle, including implicit zero digits.
`crates/binary-jolt-arith/src/family/pointer.rs::Pointer::indicators` -/
theorem LivePlan.read_cycle {rank : ℕ} (inside : rank < live.front.packing.placement.ranks)
    (cycle : Fin (2 ^ shape.logT)) (points : live.front.packing.placement.PointsTo w rank cycle) :
    readPointer live.front.packing.placement.pointerWidths
      (fun d => inst.readRecord w (.pointer rank d)) = cycle.val := by
  let p := live.front.packing.placement
  have admitted : p.Admitted := live.placement_admitted
  have chunks := admitted.2.2.2.2.2.2.1.2.2.2.1
  rw [ite_eq_right (show p.ranks ≠ 0 from (Nat.zero_lt_of_lt inside).ne')] at chunks
  have total : p.pointerWidths.sum = shape.logT := balanced_sum _ _ chunks.1
  apply readDigits _ _ _ (by rw [total]; exact cycle.isLt)
  intro d mem
  obtain ⟨group, h, hd⟩ := List.mem_flatten.mp mem
  obtain ⟨⟨width, i⟩, pair, rfl⟩ := List.mem_map.mp h
  have entry : p.pointerWidths[i]? = some width := List.mem_zipIdx_iff_getElem?.mp pair
  obtain ⟨hi, rfl⟩ := List.getElem?_eq_some_iff.mp entry
  obtain ⟨j, hj, rfl⟩ := List.mem_map.mp hd
  have bound : j + 1 < 2 ^ p.pointerWidths[i] := by
    have lt : j < Layout.indicators p.pointerWidths[i] := List.mem_range.mp hj
    unfold Layout.indicators at lt
    omega
  let k : Fin p.pointerWidths.length := ⟨i, hi⟩
  exact (live.read_pointer_bit w rank inside k (j + 1) (by omega) bound).symm.trans
    (points k (j + 1) (by omega) bound)

/-- At a list occurrence, the opcode comes from the tile even on malformed sheets.
The cycle and advice use the shared rank, independent of the opcode-local index. -/
theorem LivePlan.decoded_fields {rank index : ℕ} {op : MOpcode}
    {r : Constraints.Run.MRecord} (entry : inst.integerRanks[rank]? = some (op, index))
    (found : (inst.decodeInteger w)[rank]? = some r) :
    r.op = op ∧ r.cycle = readPointer live.front.packing.placement.pointerWidths
      (fun d => inst.readRecord w (.pointer rank d)) ∧
    r.fields.advice = BitVec.ofFnLE fun bit : Fin 64 =>
      decide (bit.val < Constraints.Run.MOp.width op) && inst.readRecord w (.advice rank bit.val) := by
  simp only [Instance.decodeInteger, live.placed, Option.toList_some, List.flatMap_singleton,
    List.getElem?_map, List.getElem?_zipIdx, entry, Option.map_some, Nat.zero_add,
    Option.some.injEq] at found
  subst r
  refine ⟨rfl, rfl, ?_⟩
  dsimp only [traceFields]
  split <;> rfl

/-- Each decoded occurrence has its own live class index, with the opcode of its
tile and the cycle selected by its valid digits. -/
theorem LivePlan.decoded_index (valid : live.front.packing.placement.DigitsValid w)
    (i : Fin (inst.decodeInteger w).length) :
    let p := live.front.packing.placement
    let r := (inst.decodeInteger w).get i
    ∃ (index : ℕ) (cycle : Fin (2 ^ shape.logT)),
      index < p.counts r.op ∧ (p.recordRanks r.op index).1 = i.val ∧
      p.atRank i.val = some (r.op, index) ∧ cycle.val = r.cycle ∧
      p.PointsTo w i.val cycle ∧ p.pointer w r.op index = cycle := by
  intro p r
  have bound := i.isLt.trans_eq (live.decoded_length w)
  have entry := List.getElem?_eq_getElem bound
  generalize inst.integerRanks[i.val]'bound = pair at entry
  obtain ⟨op, index⟩ := pair
  have fields := live.decoded_fields w entry (List.getElem?_eq_getElem i.isLt)
  have same : r.op = op := fields.1
  subst op
  obtain ⟨active, rank⟩ := live.rank_entry_iff.mp entry
  obtain ⟨cycle, points⟩ := valid.2.1 r.op index active
  have chosen := pointer_of_points live.placement_admitted w r.op index cycle
    (live.rank_bound (live.rank_entry active)) points
  rw [rank] at points
  exact ⟨index, cycle, active, rank, (live.rank_lookup_eq _).trans entry,
    ((live.read_cycle w (live.rank_bound entry) cycle points).symm.trans fields.2.1.symm),
    points, chosen⟩

/-- Matching the placement counts identifies the list length with the bridge's live prefix. -/
theorem LivePlan.decoded_view_length {bundle : Interactive.OracleBundle}
    {read : bundle.Data → Witness shape} {view : Bridge.BridgeView bundle}
    (matched : live.Matches read view) :
    (inst.decodeInteger w).length = view.live := by
  rw [live.decoded_length, rankCount, ← catalogueSum, view.live_eq, matched.commitment.counts]
  rfl

section Examples

private def exampleCounts (wide narrow : ℕ) (i : Fin 13) : ℕ :=
  if i.val = 4 then wide else if i.val = 8 then narrow else 0

private def exampleOps (wide narrow : ℕ) : List MOpcode :=
  (mTiles (exampleCounts wide narrow)).flatMap fun tile =>
    List.replicate (2 ^ tile.logSize) tile.opcode

-- keep: (c) A separate upper slot retains the wide record's rank after two narrow records.
example :
    let ops := exampleOps 1 2
    let layout := adviceLayout (exampleCounts 1 2) false 1
    let ports := straddleCells 2 2 1 .load
    let cells := ports ++ integerCells 2 layout ops
    ops = [.inr .mulw, .inr .mulw, .inl .div] ∧ ports.length > 0 ∧
      cells[ports.length + 2]?.bind (·[0]?) = some (.advice 2 32) ∧
      cells[ports.length + 4]?.bind (·[0]?) = some (.pointer 2 ⟨0, 2, 1⟩) := by
  have sorted : exampleOps 1 2 = [.inr .mulw, .inr .mulw, .inl .div] := by
    let tiles : List SharedTile := [⟨.inl .div, 0, 0, 0⟩, ⟨.inr .mulw, 0, 1, 0⟩]
    simp only [exampleOps, mTiles, List.flatMap_map]
    change ((tiles.mergeSort fun a b => decide (b.logSize ≤ a.logSize)).zipIdx.flatMap
      fun x => List.replicate (2 ^ x.1.logSize) x.1.opcode) = _
    unfold tiles
    rw [List.mergeSort_pair]
    rfl
  simp only [sorted, adviceLayout]
  rw [← catalogueSum (exampleCounts 1 2)]
  decide

-- keep: (c) Interleaving places the high bit in an odd column before the two pointer digits.
example :
    let ops := exampleOps 3 1
    let layout := adviceLayout (exampleCounts 3 1) true 2
    let ports := straddleCells 3 2 1 .store
    let cells := ports ++ integerCells 3 layout ops
    ops = [.inl .div, .inl .div, .inl .div, .inr .mulw] ∧ ports.length > 0 ∧
      cells[ports.length]?.bind (·[65]?) = some (.advice 1 32) ∧
      cells[ports.length + 1]?.bind (·[7]?) = some (.pointer 1 ⟨2, 1, 1⟩) := by
  have sorted : exampleOps 3 1 = [.inl .div, .inl .div, .inl .div, .inr .mulw] := by
    simp only [exampleOps, mTiles]
    rw [List.mergeSort_of_pairwise (by decide)]
    rfl
  simp only [sorted, adviceLayout]
  rw [← catalogueSum (exampleCounts 3 1)]
  decide

end Examples

end BinaryJoltQed.Piop.Composition.Configured
