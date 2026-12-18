import BinaryJoltQed.Piop.Integer.Records.Defs.Committed
import BinaryJoltQed.Piop.Integer.Records.Proofs.Bridge
import BinaryJoltQed.Piop.Integer.Records.Proofs.Witness.Admission

/-!
# The committed cells of the M bridge

The record decoder addresses a sheet, a cycle and a column. The bridge packs the sheet
above the column. Both searches visit the pointer rectangles in placement order.

## Main definitions

* `RecordPlacement.pointerLayout` pairs the pointer spans with their allocated rectangles.

## Main results

* `RecordPlacement.committed_bridge` gives the sparse front and the bridge the same reads.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Integer.Records.RecordPlacement

open Interactive
open Protocol.Layout (indicators)
open private balanced_sum from BinaryJoltQed.Piop.Integer.Records.Proofs.Bridge

variable (p : RecordPlacement) {bundle : OracleBundle} (read : bundle.Data → p.Witness)

/-- Pack the sheet above the column, leaving the cycle coordinate unchanged.
`crates/binary-jolt-arith/src/family/segments.rs::Rect::cell` -/
private def cell (data : bundle.Data) (cycle : Fin (2 ^ p.logT))
    (column : Fin (256 * 2 ^ p.logSheets)) : Bool :=
  read data (Fin.ofNat _ (column.val / 256)) cycle (Fin.ofNat _ column.val)

/-- The span supplies the logical indices and the rectangle supplies the physical address.
`crates/binary-jolt-arith/src/family/pointer/packed.rs::RecordRects::locate` -/
private def packedSpan (pair : RecordSpan × Spec.Rect) : Bridge.RecordSpan :=
  let (span, rect) := pair
  ⟨span.first, span.logRecords, span.offset, span.logWidth, rect.row, rect.column, rect.logColumns⟩

/-- The pointer rectangles follow both groups of advice rectangles. -/
private def pointerRects : List (RecordSpan × Spec.Rect) :=
  p.pointerSpans.zip (p.rectangles.drop (p.sharedSpans.length + p.upperSpans.length))

variable (admitted : p.Admitted) (positive : 0 < p.ranks)

include admitted positive in
/-- The nonempty allocation fixes the number and widths of the digits. -/
private theorem chunks :
    1 ≤ p.pointerChunks ∧ p.pointerChunks ≤ min 12 p.logT ∧
      (∀ width ∈ p.pointerWidths, 1 ≤ width ∧ width ≤ 12) ∧
      (p.pointerWidths.map indicators).sum ≤ 512 := by
  simpa only [ite_eq_right positive.ne'] using admitted.2.2.2.2.2.2.1.2.2.2.1

-- CHECK: crates/binary-jolt-arith/src/family/pointer/packed.rs::Pointer::packed_cell
-- uses the rectangles and digit widths checked by `selected_placement_admitted`.
/-- Read the original sheets using the pointer rectangles of the selected placement. -/
private def pointerLayout (admitted : p.Admitted) (positive : 0 < p.ranks) :
    Bridge.PointerLayout bundle p.logT (Nat.clog 2 p.ranks) where
  digitCount := p.pointerWidths.length
  digitCount_mem := by
    have h := chunks p admitted positive
    simp only [pointerWidths, Protocol.Layout.balancedWidths, List.length_map, List.length_range,
      Finset.mem_Icc]
    exact ⟨h.1, le_trans h.2.1 (min_le_left _ _)⟩
  width := p.pointerWidths.get
  width_pos := fun i => ((chunks p admitted positive).2.2.1 _ (List.get_mem _ i)).1
  covers := by
    rw [← List.sum_ofFn, List.ofFn_get]
    exact balanced_sum _ _ (chunks p admitted positive).1
  records_le := by
    have bound := Nat.clog_le_of_le_pow admitted.2.2.2.2.2.2.1.2.1
    unfold ranks
    dsimp only
    split
    · rw [Nat.clog_pow _ _ (by decide)]
      exact bound
    · exact bound
  committedSheetsLog := p.logSheets
  cell := cell p read
  spans := p.pointerRects.map packedSpan

/-- A sum over preceding digits counts the corresponding prefix of the width list. -/
private theorem prefix_sum (widths : List ℕ) (digit : Fin widths.length) (f : ℕ → ℕ) :
    (∑ i ∈ Finset.Iio digit, f (widths.get i)) = ((widths.take digit.val).map f).sum := by
  have list : widths.take digit.val = List.ofFn (fun i : Fin digit.val =>
      widths.get (Fin.castLE digit.isLt.le i)) := by
    apply List.ext_getElem
    · simp
    · intros
      simp
  rw [list, List.map_ofFn, List.sum_ofFn]
  symm
  refine Finset.sum_bij (fun i _ => Fin.castLE digit.isLt.le i) (fun i _ =>
    Finset.mem_Iio.mpr i.isLt) (fun i _ j _ eq => Fin.ext (congrArg (@Fin.val widths.length) eq))
    ?_ (by intros; rfl)
  exact fun i hi => ⟨⟨i, show i < digit from Finset.mem_Iio.mp hi⟩, Finset.mem_univ _, rfl⟩

/-- Both address searches stop at the first span containing the requested rank and offset. -/
private theorem locate (rects : List (RecordSpan × Spec.Rect)) (rank offset : ℕ) :
    (rects.map packedSpan).findSome? (fun span => span.address p.logT rank offset) =
      (rects.find? fun (span, _) => decide (span.first ≤ rank ∧
        rank < span.first + 2 ^ span.logRecords ∧ span.offset ≤ offset ∧
        offset < span.offset + 2 ^ span.logWidth)).map fun (span, rect) =>
          let index := (rank - span.first) * 2 ^ span.logWidth + (offset - span.offset)
          let row := rect.row + index / 2 ^ rect.logColumns
          (row % 2 ^ p.logT, 256 * (row / 2 ^ p.logT) + rect.column + index % 2 ^ rect.logColumns) := by
  induction rects with
  | nil => rfl
  | cons pair rest ih =>
    rcases pair with ⟨span, rect⟩
    by_cases hit : span.first ≤ rank ∧ rank < span.first + 2 ^ span.logRecords ∧
        span.offset ≤ offset ∧ offset < span.offset + 2 ^ span.logWidth
    · simp [Bridge.RecordSpan.address, packedSpan, hit]
    · simpa [Bridge.RecordSpan.address, packedSpan, hit] using ih

/-- The low eight column bits do not carry into the sheet index. -/
private theorem unpack (data : bundle.Data) (row column : ℕ) (bound : column < 256) :
    (if h : row % 2 ^ p.logT < 2 ^ p.logT ∧
        256 * (row / 2 ^ p.logT) + column < 256 * 2 ^ p.logSheets then
      boolField (cell p read data ⟨_, h.1⟩ ⟨_, h.2⟩) else 0) =
    boolField (if hs : row / 2 ^ p.logT < 2 ^ p.logSheets then
      if hc : column < 256 then read data ⟨_, hs⟩ (Fin.ofNat _ row) ⟨_, hc⟩ else false
      else false) := by
  have cycle := Nat.mod_lt row (Nat.two_pow_pos p.logT)
  by_cases hs : row / 2 ^ p.logT < 2 ^ p.logSheets
  · rw [dite_eq_left hs, dite_eq_left bound, dite_eq_left (by omega)]
    unfold cell
    simp only [Fin.ofNat, show (256 * (row / 2 ^ p.logT) + column) / 256 = row / 2 ^ p.logT by
      omega, Nat.mod_eq_of_lt hs, show (256 * (row / 2 ^ p.logT) + column) % 256 = column by omega]
  · rw [dite_eq_right hs, dite_eq_right (by omega)]
    rfl

include admitted in
/-- The bridge and the sparse decoder read the same nonzero digit bit. -/
private theorem stored_eq (positive : 0 < p.ranks) (data : bundle.Data)
    (rank : Fin (2 ^ Nat.clog 2 p.ranks)) (digit : Fin p.pointerWidths.length)
    (entry : Fin (2 ^ p.pointerWidths[digit] - 1)) :
    (pointerLayout p read admitted positive).stored data rank digit entry =
      boolField (p.pointerBit (read data) rank digit (entry.val + 1)) := by
  have off : (pointerLayout p read admitted positive).offset digit =
      ((p.pointerWidths.take digit.val).map indicators).sum := prefix_sum _ digit indicators
  unfold Bridge.PointerLayout.stored Bridge.PointerLayout.address pointerBit packedBit
  rw [off]
  simp only [← Nat.add_assoc, Nat.add_sub_cancel]
  simp only [pointerLayout, pointerRects, locate]
  let offset := ((p.pointerWidths.take digit.val).map indicators).sum + entry.val
  let hit : RecordSpan × Spec.Rect → Bool := fun (span, _) =>
    decide (span.first ≤ rank.val ∧ rank.val < span.first + 2 ^ span.logRecords ∧
      span.offset ≤ offset ∧ offset < span.offset + 2 ^ span.logWidth)
  let start := p.sharedSpans.length + p.upperSpans.length
  cases found : (p.pointerSpans.zip (p.rectangles.drop start)).find? hit with
  | none => rfl
  | some pair =>
    obtain ⟨span, rect⟩ := pair
    obtain ⟨i, hi⟩ := List.mem_iff_getElem?.mp (List.mem_of_find?_eq_some found)
    have hr := (List.getElem?_zip_eq_some.mp hi).2
    rw [List.getElem?_drop] at hr
    have inside := (admitted.2.2.2.2.2.2.2.1 rect (List.mem_of_getElem? hr)).1
    have bound : rect.column + 2 ^ rect.logColumns ≤ 256 := inside.2.2.2.1
    let index := (rank.val - span.first) * 2 ^ span.logWidth + (offset - span.offset)
    have col := Nat.mod_lt index (Nat.two_pow_pos rect.logColumns)
    dsimp only [Option.map]
    rw [Nat.add_assoc (256 * _)]
    exact unpack p read data (rect.row + index / 2 ^ rect.logColumns)
      (rect.column + index % 2 ^ rect.logColumns) (by omega)

include admitted positive in
/-- Restoring the omitted zero digit commutes with the change of address. -/
private theorem indicator_eq (data : bundle.Data) (rank : Fin (2 ^ Nat.clog 2 p.ranks))
    (cycle : Fin (2 ^ p.logT)) :
    (pointerLayout p read admitted positive).indicator data rank cycle =
      p.pointerIndicator (read data) rank cycle := by
  apply Finset.prod_congr rfl
  intro digit _
  have start : (pointerLayout p read admitted positive).start digit =
      (p.pointerWidths.take digit.val).sum := by simpa using! prefix_sum p.pointerWidths digit id
  rw [start, Bridge.PointerLayout.entryAt]
  let size := 2 ^ p.pointerWidths[digit]
  let value := cycle.val / 2 ^ (p.pointerWidths.take digit.val).sum % size
  dsimp only
  by_cases zero : value = 0
  · erw [ite_eq_left zero, ite_eq_left zero]
    congr 1
    rw [← Fin.sum_univ_eq_sum_range]
    exact Finset.sum_congr rfl (fun i _ => stored_eq p read admitted positive data rank digit i)
  · erw [ite_eq_right zero, ite_eq_right zero]
    have bound : value < size := Nat.mod_lt _ (Nat.two_pow_pos _)
    let entry : Fin (size - 1) := ⟨value - 1, by omega⟩
    have eq : entry.val + 1 = value := Nat.sub_add_cancel (by omega)
    erw [Fintype.sum_eq_single entry, ite_eq_left eq, stored_eq, eq]
    · rfl
    intro i different
    exact ite_eq_right fun same => different (Fin.ext (Nat.succ.inj (same.trans eq.symm)))

include admitted positive in
/-- The stored bits of a written pointer select the same digits at its physical rank. -/
private theorem written (data : bundle.Data) (rank : Fin (2 ^ Nat.clog 2 p.ranks))
    (cycle : Fin (2 ^ p.logT)) (points : p.PointsTo (read data) rank.val cycle) :
    let layout := pointerLayout p read admitted positive
    ∀ digit entry, layout.stored data rank digit entry =
      if cycle.val / 2 ^ layout.start digit % 2 ^ layout.width digit = entry.val + 1 then 1 else 0 := by
  intro layout digit entry
  have start : layout.start digit = (p.pointerWidths.take digit.val).sum := by
    simpa using! prefix_sum p.pointerWidths digit id
  have bound : entry.val < 2 ^ p.pointerWidths[digit] - 1 := entry.isLt
  erw [stored_eq, points digit (entry.val + 1) (by omega) (by omega), start]
  simp only [boolField, decide_eq_true_eq]
  rfl


include admitted positive in
/-- Change only the index of the trace length to the verifier's spelling. -/
private theorem physical_reads (logT : ℕ) (same : logT = p.logT) :
    ∃ layout : Bridge.PointerLayout bundle logT (Nat.clog 2 p.ranks),
      (∀ data, HEq (fun cycle (column : Fin 256) => layout.cell data cycle
        (Fin.castLE (Nat.mul_le_mul_left 256 (Nat.two_pow_pos layout.committedSheetsLog)) column))
          (p.native (read data))) ∧
      (∀ data rank cycle, layout.indicator data rank cycle =
        p.pointerIndicator (read data) rank.val (Fin.ofNat _ cycle.val)) ∧
      ∀ data rank cycle, p.PointsTo (read data) rank.val cycle →
        ∀ digit entry, layout.stored data rank digit entry =
          if cycle.val / 2 ^ layout.start digit % 2 ^ layout.width digit =
            entry.val + 1 then 1 else 0 := by
  subst logT
  refine ⟨pointerLayout p read admitted positive, ?_, ?_, written p read admitted positive⟩
  · intro data
    apply heq_of_eq
    funext cycle column
    have sheet : column.val / 256 = 0 := Nat.div_eq_of_lt column.isLt
    change read data (Fin.ofNat _ (column.val / 256)) cycle (Fin.ofNat _ column.val) =
      read data ⟨0, Nat.two_pow_pos _⟩ cycle column
    rw [sheet, show Fin.ofNat 256 column.val = column from Fin.ext (Nat.mod_eq_of_lt column.isLt)]
    rfl
  · intro data rank cycle
    rw [indicator_eq, show Fin.ofNat (2 ^ p.logT) cycle.val = cycle from
      Fin.ext (Nat.mod_eq_of_lt cycle.isLt)]

include admitted in
-- CHECK: crates/binary-jolt-verifier/src/bitz/bridge/coverage.rs::RegisteredCoverage::register
-- takes its placement from the same context. `bridge_registration_exists` constructs the table
-- and `physical_reads` supplies both decoders with its original sheets.
/-- The admitted placement determines the reads on every witness, including malformed digits.
A nonempty reservation suffices even when all live counts vanish.
`crates/binary-jolt-verifier/src/bitz/bridge/coverage.rs::RegisteredCoverage::register` -/
theorem committed_bridge (program : BridgeProgram p bundle)
    (reserved : 0 < p.ranks) :
    ∃ view : Bridge.BridgeView bundle, program.Matches view ∧
      p.SameCommitment read view ∧ p.ReadsDigits read view := by
  obtain ⟨size, tables⟩ := bridge_registration_exists p admitted
  obtain ⟨_, table, counts, ranks, _⟩ :=
    (tables [] (by simp)).2 reserved
  obtain ⟨layout, trace, indicators, digits⟩ :=
    physical_reads p read admitted reserved _ program.traceLength
  let view : Bridge.BridgeView bundle :=
    { admitted := program.admitted
      bytecode := program.bytecode
      configured := program.configured
      straddleLoad := program.load
      straddleStore := program.store
      store_enabled := program.storeEnabled
      load_enabled := program.loadEnabled
      straddles := program.straddles
      logRecords := Nat.clog 2 p.ranks
      sourceCount := program.sourceCount
      registration := ⟨program.order, table⟩
      live := (MOpcode.all.map p.counts).sum
      reserved_pos := by
        change 0 < table.ranks
        rw [ranks]
        exact reserved
      live_eq := by
        change _ = (MOpcode.all.map table.counts).sum
        rw [counts]
      live_le := size
      pointer := layout }
  exact ⟨view, ⟨rfl, HEq.rfl, rfl, rfl, rfl, rfl⟩, ⟨program.traceLength, counts, ranks, program.configuration,
    program.widths, program.publicRows, trace, indicators⟩, digits⟩

-- CHECK: crates/binary-jolt-verifier/src/bitz/bridge/coverage.rs::RegisteredCoverage::register
-- uses the selected M rectangles. `selected_checks` establishes their admission.
/-- The sparse front registers its sources on the same witness for every auxiliary payload
when the placement reserves ranks.
`crates/binary-jolt-verifier/src/verifier/commitments/stream.rs::register_integer` -/
theorem _root_.BinaryJoltQed.Piop.Integer.Records.SparseFront.committed_bridge
    (front : SparseFront) (valid : front.Admitted)
    (program : BridgeProgram front.placement front.bundle)
    (reserved : 0 < front.placement.ranks) :
    ∃ view : Bridge.BridgeView front.bundle, program.Matches view ∧
      front.placement.SameCommitment (witnessOf front.placement front.shape.auxiliary) view ∧
      front.placement.ReadsDigits (witnessOf front.placement front.shape.auxiliary) view ∧
      ∀ (endpoints : List NativeEndpoint) (count : ℕ) (sources : BridgeSources endpoints count),
        (sources.prepare view).isSome = true ↔
          List.ofFn (fun index => (sources.source index).sourceId) = List.ofFn program.order.source := by
  obtain ⟨view, matchesProgram, same, digits⟩ := RecordPlacement.committed_bridge front.placement
    (witnessOf front.placement front.shape.auxiliary)
    (selected_checks _ front.admitted front.plan valid.1).1 program reserved
  refine ⟨view, matchesProgram, same, digits, ?_⟩
  intro endpoints count sources
  rw [sources.prepare_iff, BridgeSources.Prepared, matchesProgram.2.2.1]

end BinaryJoltQed.Piop.Integer.Records.RecordPlacement
