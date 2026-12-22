import BinaryJoltQed.Piop.Ports.Proofs.Run.CapacityReplay
import BinaryJoltQed.Piop.Composition.Configured.Proofs.Integer.DecodedRanks

/-!
# Registered M ranks on arbitrary epoch-1 sheets

The live tiles fix the opcode and local index. The pointer rectangles instead
use the reserved ranks. Their two dyadic axes split the ranks and the list of
nonzero indicators independently. A registered span takes its physical address
from the corresponding rectangle at the end of the placement.

The proof compares the two reads before applying one-hotness. No encoding by
the honest prover is required. Unused ranks of the whole record cube select
cycle zero, including the virtual suffix outside the physical rectangles.
-/

namespace BinaryJoltQed.Constraints.Run.Epoch1

open Interactive
open BinaryJoltQed.Piop.Composition (span_entry span_grids)
open BinaryJoltQed.Piop.Composition.Epoch1
open BinaryJoltQed.Piop.Integer.Bridge
open BinaryJoltQed.Piop.Integer.Records (MOpcode)
open BinaryJoltQed.Protocol.Layout (indicators)
open BinaryJoltQed.Spec (IntegerPlacement PointerIndicator integerCells pointerIndicators
  readDigits readPointer)
open BinaryJoltQed.Spec.Epoch1 (PlacedHeader)
open BinaryJoltQed.Verifier.Transcript (F128)
open private bridgeLength from BinaryJoltQed.Piop.Ports.Proofs.Run.CapacityReplay
open private pairedBlocks location from BinaryJoltQed.Spec.Proofs.Cells.Epoch1
open private distinct_integer from
  BinaryJoltQed.Piop.Composition.Configured.Proofs.Integer.DecodedRanks
open private indicator_entry from BinaryJoltQed.Piop.Composition.Proofs.Honest.Digits
open private contains covered_span from BinaryJoltQed.Piop.Integer.Records.Proofs.Witness.Packing
open private packedSpan from BinaryJoltQed.Piop.Integer.Records.Proofs.Committed
open private lookup_placed from BinaryJoltQed.Piop.Integer.Records.Proofs.Bridge
open private Admission.shared_tiles from
  BinaryJoltQed.Piop.Integer.Records.Proofs.Admission.Plan

variable {O : OracleBundle}

/-- Expanding the sorted tiles indexes the entire live prefix, with no rounding
of the last class. The same lookup returns none past the end.
`crates/binary-jolt-arith/src/family/dyadic_tiles.rs::DyadicTiledTable::from_counts` -/
private theorem lookupRank (frame : PlacedHeader) (v : BridgeView O)
    (counts : v.registration.placement.counts =
      fun op => frame.header.integerCount (MOpcode.index op))
    (rank : Fin (2 ^ v.logRecords)) :
    v.registration.placement.recordAt rank = frame.integerRanks[rank.val]? := by
  rw [RecordPlacement.recordAt, v.registration.placement.admitted.2.2.2,
    PlacedHeader.integerRanks, Admission.shared_tiles, ← counts]
  unfold Piop.Integer.Records.canonicalTiles
  exact lookup_placed _ 0 rank.val (Nat.zero_le _)

/-- Projecting the names forgets the addresses but preserves rectangle order. -/
private theorem blockNames (frame : PlacedHeader) :
    frame.recordCells.map Prod.snd = frame.blocks.flatten := by
  let entries := fun p : Spec.Rect × List Spec.Epoch1.RecordCell =>
    p.2.zipIdx.map fun (cell, index) => (p.1.coordinate index, cell)
  have names (p : Spec.Rect × List Spec.Epoch1.RecordCell) :
      (entries p).map Prod.snd = p.2 := by
    simp only [entries, List.map_map]
    exact List.zipIdx_map_fst _ _
  change ((frame.placement.rects.zip frame.blocks).flatMap entries).map Prod.snd = _
  rw [List.map_flatMap]
  simp only [names]
  change ((frame.placement.rects.zip frame.blocks).map Prod.snd).flatten = _
  rw [(pairedBlocks frame.blocks_fit).1]

/-- A hit in the integer suffix is the decoder's first occurrence. Crossing
names have a different tag, and admission separates the two advice layouts. -/
private theorem firstInteger (frame : PlacedHeader) {layout : IntegerPlacement}
    (placed : frame.placement.integer = some layout) {p : ℕ × ℕ} {name : Spec.RecordCell}
    (mem : (p, .integer name) ∈ frame.recordCells) :
    frame.recordCells.find? (fun x => x.2 == .integer name) = some (p, .integer name) := by
  have chosen := Spec.Epoch1.selectedIntegerLayout frame.admitted.1
  rw [placed] at chosen
  have separate (h : layout.inWord) : layout.upper = none := by
    rw [(Spec.adviceProperties chosen.2).2, h]
    simp
  let keep : Spec.Epoch1.RecordCell → Bool := fun
    | .integer _ => true
    | .crossing _ => false
  let ports := Piop.Straddle.Family.all.flatMap fun family =>
    Spec.Epoch1.crossingCells frame.logT frame.logKRam (frame.ranks family) family
  let suffix := integerCells frame.logT layout (frame.integerRanks.map Prod.fst)
  have splitNames : frame.blocks.flatten =
      ports.flatten.map Spec.Epoch1.RecordCell.crossing ++
        suffix.flatten.map Spec.Epoch1.RecordCell.integer := by
    simp only [PlacedHeader.blocks, placed, Option.toList_some, List.flatMap_singleton,
      List.flatten_append, ports, suffix, List.map_flatten, List.map_flatMap]
  have unique : ((frame.recordCells.filter (keep ∘ Prod.snd)).map Prod.snd).Nodup := by
    rw [← List.filter_map, blockNames, splitNames, List.filter_append]
    have skip : (ports.flatten.map Spec.Epoch1.RecordCell.crossing).filter keep = [] := by
      apply List.filter_eq_nil_iff.mpr
      intro x hx
      obtain ⟨_, _, rfl⟩ := List.mem_map.mp hx
      simp [keep]
    have retain : (suffix.flatten.map Spec.Epoch1.RecordCell.integer).filter keep =
        suffix.flatten.map Spec.Epoch1.RecordCell.integer := by
      apply List.filter_eq_self.mpr
      intro x hx
      obtain ⟨_, _, rfl⟩ := List.mem_map.mp hx
      rfl
    rw [skip, retain, List.nil_append]
    exact (distinct_integer frame.logT layout separate _).map
      (fun _ _ eq => Spec.Epoch1.RecordCell.integer.inj eq)
  obtain ⟨e, found⟩ := Option.isSome_iff_exists.mp
    ((List.find?_isSome (xs := frame.recordCells) (p := fun x => x.2 == .integer name)).mpr
      ⟨_, mem, by simp⟩)
  have same : e.2 = .integer name := by simpa using List.find?_some found
  have eq : e = (p, .integer name) := List.inj_on_of_nodup_map unique
    (List.mem_filter.mpr ⟨List.mem_of_find?_eq_some found, by
      change keep e.2 = true
      simp [same, keep]⟩) (List.mem_filter.mpr ⟨mem, rfl⟩) same
  exact found.trans (congrArg some eq)

/-- The pointer grid is the final group of rectangles, after all crossing
and advice segments. Its width is the number of stored indicators. -/
private theorem pointerSuffix (frame : PlacedHeader) {layout : IntegerPlacement}
    (placed : frame.placement.integer = some layout) :
    let cols := (pointerIndicators (Protocol.Layout.balancedWidths frame.logT
      layout.pointerChunks)).flatten
    let spans := Piop.Integer.Records.recordSpans layout.ranks cols.length
    frame.blocks.drop (frame.placement.rects.length - spans.length) =
      spans.map fun span =>
        ((((List.range layout.ranks).drop span.first).take (2 ^ span.logRecords)).flatMap
          fun rank => ((cols.drop span.offset).take (2 ^ span.logWidth)).map
            (Spec.RecordCell.pointer rank)).map Spec.Epoch1.RecordCell.integer := by
  intro cols spans
  have grid := span_grids (List.range layout.ranks) cols Spec.RecordCell.pointer
  rw [List.length_range] at grid
  unfold cols at grid
  have size := frame.blocks_fit.length_eq
  rw [List.length_map] at size
  rw [← size]
  have drop {α β : Type} (pre : List α) (xs : List β) (f : β → α) :
      (pre ++ xs.map f).drop ((pre ++ xs.map f).length - xs.length) = xs.map f := by
    rw [List.length_append, List.length_map, Nat.add_sub_cancel, List.drop_left]
  simp only [PlacedHeader.blocks, placed, Option.toList_some, List.flatMap_singleton,
    integerCells, grid, List.map_append, List.map_map, ← List.append_assoc]
  exact drop _ spans _

/-- The first matching rectangle supplies the row and column of the requested bit.
The low local bits select a column and the remaining bits advance the row.
`crates/binary-jolt-arith/src/family/pointer/packed.rs::RecordRects::locate` -/
private theorem spanHit (pairs : List (Piop.Integer.Records.RecordSpan × Spec.Rect))
    (t rank offset : ℕ)
    (cover : ∃ pair ∈ pairs, contains pair.1 rank offset) :
    ∃ (s : Piop.Integer.Records.RecordSpan) (r : Spec.Rect), (s, r) ∈ pairs ∧
      contains s rank offset ∧
      let p := r.coordinate ((rank - s.first) * 2 ^ s.logWidth + (offset - s.offset))
      (pairs.map packedSpan).findSome? (fun a => a.address t rank offset) =
        some (p.2 % 2 ^ t, 256 * (p.2 / 2 ^ t) + p.1) := by
  induction pairs with
  | nil => simp at cover
  | cons pair pairs ih =>
    obtain ⟨s, r⟩ := pair
    by_cases hit : s.first ≤ rank ∧ rank < s.first + 2 ^ s.logRecords ∧
        s.offset ≤ offset ∧ offset < s.offset + 2 ^ s.logWidth
    · refine ⟨s, r, List.mem_cons_self, hit, ?_⟩
      simp [packedSpan, RecordSpan.address, hit, Spec.Rect.coordinate, Nat.add_assoc]
    · have tail : ∃ pair ∈ pairs, contains pair.1 rank offset := by
        obtain ⟨a, ha, yes⟩ := cover
        rcases List.mem_cons.mp ha with rfl | ha
        · exact (hit yes).elim
        · exact ⟨_, ha, yes⟩
      obtain ⟨a, b, mem, yes, eq⟩ := ih tail
      refine ⟨a, b, List.mem_cons_of_mem _ mem, yes, ?_⟩
      simpa [packedSpan, RecordSpan.address, hit] using eq

/-- In the pointer suffix the span grid and the list of named cells refer to
the same position, including in the smaller final pieces of both axes. -/
private theorem locateIndicator (frame : PlacedHeader) {layout : IntegerPlacement}
    (placed : frame.placement.integer = some layout) (rank offset : ℕ)
    (inside : rank < layout.ranks) (digit : PointerIndicator) :
    let cols := (pointerIndicators (Protocol.Layout.balancedWidths frame.logT
      layout.pointerChunks)).flatten
    let spans := Piop.Integer.Records.recordSpans layout.ranks cols.length
    let start := frame.placement.rects.length - spans.length
    let pairs := spans.zip (frame.placement.rects.drop start)
    cols[offset]? = some digit →
    ∃ x y, ((x, y), Spec.Epoch1.RecordCell.integer (.pointer rank digit)) ∈ frame.recordCells ∧
      (pairs.map packedSpan).findSome? (fun a => a.address frame.logT rank offset) =
        some (y % 2 ^ frame.logT, 256 * (y / 2 ^ frame.logT) + x) := by
  intro cols spans start pairs entry
  have suffix := pointerSuffix frame placed
  have cover : ∃ pair ∈ pairs, contains pair.1 rank offset := by
    obtain ⟨s, mem, hit⟩ := covered_span inside (List.getElem?_eq_some_iff.mp entry).choose
    obtain ⟨i, hi⟩ := List.mem_iff_getElem?.mp mem
    have bound : i < spans.length := (List.getElem?_eq_some_iff.mp hi).choose
    have eq : (frame.placement.rects.drop start).length = spans.length := by
      have size := frame.blocks_fit.length_eq
      rw [List.length_map] at size
      have count := congrArg List.length suffix
      rw [List.length_drop, List.length_map, size] at count
      rw [List.length_drop]
      exact count
    have hr : i < (frame.placement.rects.drop start).length := bound.trans_eq eq.symm
    exact ⟨(s, _), List.mem_iff_getElem?.mpr
      ⟨i, List.getElem?_zip_eq_some.mpr ⟨hi, List.getElem?_eq_getElem hr⟩⟩, hit⟩
  obtain ⟨s, r, mem, hit, addr⟩ := spanHit pairs frame.logT rank offset cover
  obtain ⟨i, hi⟩ := List.mem_iff_getElem?.mp mem
  obtain ⟨hs, hr⟩ := List.getElem?_zip_eq_some.mp hi
  have grid := span_entry Spec.RecordCell.pointer (List.getElem?_range inside) entry
    (span := s) (by rw [List.length_range]; exact List.mem_of_getElem? hs) hit
  have block := congrArg (fun xs : List (List Spec.Epoch1.RecordCell) => xs[i]?) suffix
  rw [List.getElem?_drop, List.getElem?_map, hs, Option.map_some] at block
  rw [List.getElem?_drop] at hr
  let k := (rank - s.first) * 2 ^ s.logWidth + (offset - s.offset)
  refine ⟨(r.coordinate k).1, (r.coordinate k).2, ?_, addr⟩
  refine List.mem_flatMap.mpr ⟨(r, _), List.mem_iff_getElem?.mpr
    ⟨start + i, List.getElem?_zip_eq_some.mpr ⟨hr, block⟩⟩, ?_⟩
  refine List.mem_map.mpr ⟨(.integer (.pointer rank digit), k),
    List.mem_zipIdx_iff_getElem?.mpr ?_, rfl⟩
  rw [List.getElem?_map, grid, Option.map_some]

/-- Split a flat address back into its sheet, cycle and eight-bit column. -/
private theorem readIndicator (frame : PlacedHeader) (sheets : frame.Sheets)
    {layout : IntegerPlacement} (placed : frame.placement.integer = some layout)
    (v : BridgeView O) (d : O.Data) (time : v.logT = frame.logT)
    (depth : v.pointer.committedSheetsLog = frame.placement.logSheets)
    (cells : ∀ j c, v.pointer.cell d j c = Original.cell frame sheets j.val c.val)
    (rank : Fin (2 ^ v.logRecords)) (i : Fin v.pointer.digitCount)
    (e : Fin (2 ^ v.pointer.width i - 1)) (digit : PointerIndicator)
    {x y : ℕ} (mem : ((x, y), .integer (.pointer rank.val digit)) ∈ frame.recordCells)
    (addr : v.pointer.address rank i e =
      some (y % 2 ^ frame.logT, 256 * (y / 2 ^ frame.logT) + x)) :
    v.pointer.stored d rank i e =
      if frame.readRecord sheets (.integer (.pointer rank.val digit)) then 1 else 0 := by
  obtain ⟨col, row, _⟩ := location frame mem
  let T := 2 ^ frame.logT
  have pos : 0 < T := Nat.two_pow_pos _
  have sheet : y / T < 2 ^ frame.placement.logSheets := (Nat.div_lt_iff_lt_mul pos).mpr row
  have cycle : y % T < T := Nat.mod_lt _ pos
  change x < 256 at col
  have bound : y % T < 2 ^ v.logT ∧ 256 * (y / T) + x < 256 * 2 ^ v.pointer.committedSheetsLog := by
    rw [time, depth]
    exact ⟨cycle, by omega⟩
  have named : frame.readRecord sheets (.integer (.pointer rank.val digit)) =
      sheets ⟨y / T, sheet⟩ ⟨y % T, cycle⟩ ⟨x, col⟩ := by
    rw [PlacedHeader.readRecord, firstInteger frame placed mem]
    exact dite_eq_left (And.intro sheet (And.intro cycle col))
  rw [PointerLayout.stored, addr]
  simp only [cells]
  rw [dite_eq_left bound]
  have unpack : Original.cell frame sheets (y % T) (256 * (y / T) + x) =
      sheets ⟨_, sheet⟩ ⟨_, cycle⟩ ⟨_, col⟩ := by
    unfold Original.cell
    congr 1 <;> apply Fin.ext
    · change (256 * (y / T) + x) / 256 % _ = _
      rw [show (256 * (y / T) + x) / 256 = y / T by omega, Nat.mod_eq_of_lt sheet]
    · exact Nat.mod_eq_of_lt cycle
    · change (256 * (y / T) + x) % 256 = x
      omega
  exact congrArg (fun b : Bool => if b then (1 : F128) else 0) (unpack.trans named.symm)

/-- A digit starts after the preceding bit widths. Its stored indicators start
after the preceding nonzero value ranges.
`crates/binary-jolt-arith/src/family/pointer/packed.rs::Pointer::packed_chunks` -/
private theorem earlierDigits {n : ℕ} (width : Fin n → ℕ) (i : Fin n) (f : ℕ → ℕ) :
    (∑ k ∈ Finset.Iio i, f (width k)) = (((List.ofFn width).take i.val).map f).sum := by
  have part : (List.ofFn width).take i.val =
      List.ofFn (fun k : Fin i.val => width (Fin.castLE i.isLt.le k)) := by
    apply List.ext_getElem
    · simp
    · intros
      simp
  rw [part, List.map_ofFn, List.sum_ofFn]
  symm
  refine Finset.sum_bij (fun k _ => Fin.castLE i.isLt.le k) (fun k _ =>
    Finset.mem_Iio.mpr k.isLt) (fun a _ b _ eq => Fin.ext (congrArg (@Fin.val n) eq))
    ?_ (by intros; rfl)
  exact fun k hk => ⟨⟨k, show k < i from Finset.mem_Iio.mp hk⟩, Finset.mem_univ _, rfl⟩

/-- One-hotness fixes the *individual* nonzero bits as well as their product.
On unused ranks it selects the implicit zero in every digit. -/
private theorem hotRank (v : BridgeView O) (d : O.Data) (hot : v.pointer.OneHot v.live d)
    (rank : Fin (2 ^ v.logRecords)) :
    ∃ cycle : Fin (2 ^ v.logT), PointsTo v d rank cycle ∧
      (v.live ≤ rank.val → cycle = ⟨0, Nat.two_pow_pos _⟩) ∧
      ∀ i e, v.pointer.stored d rank i e =
        if cycle.val / 2 ^ v.pointer.start i % 2 ^ v.pointer.width i = e.val + 1
        then 1 else 0 := by
  choose digit zero one using hot rank
  let equiv := CertificateProofs.cycleEquiv v
  refine ⟨equiv digit, ?_, ?_, ?_⟩
  · intro index
    have chunk := CertificateProofs.cycle_digit (v := v) index
    unfold BridgeView.pointerIndicator PointerLayout.indicator
    simp only [← chunk, one]
    change (∏ i, if equiv.symm index i = digit i then (1 : F128) else 0) = _
    by_cases h : index = equiv digit
    · simp [h]
    · have ne : ¬ ∀ i, equiv.symm index i = digit i :=
        fun all => h (equiv.symm_apply_eq.mp (funext all))
      obtain ⟨i, hi⟩ := not_forall.mp ne
      rw [ite_eq_right h]
      exact Finset.prod_eq_zero (Finset.mem_univ i) (ite_eq_right hi)
  · intro unused
    apply equiv.symm.injective
    rw [Equiv.symm_apply_apply]
    funext i
    apply Fin.ext
    rw [zero i unused]
    simp [equiv, CertificateProofs.cycle_digit]
  · intro i e
    have lt : e.val + 1 < 2 ^ v.pointer.width i := by omega
    have atValue := one i ⟨e.val + 1, lt⟩
    change v.pointer.entryAt d rank i (e.val + 1) =
      if (⟨e.val + 1, lt⟩ : Fin (2 ^ v.pointer.width i)) = digit i then 1 else 0 at atValue
    rw [PointerLayout.entryAt, ite_eq_right (show e.val + 1 ≠ 0 by omega)] at atValue
    simp only [Nat.add_right_cancel_iff, Fin.val_inj, Finset.sum_ite_eq', Finset.mem_univ,
      ite_true] at atValue
    have chunk : (digit i).val =
        (equiv digit).val / 2 ^ v.pointer.start i % 2 ^ v.pointer.width i := by
      simpa only [equiv, Equiv.symm_apply_apply] using
        CertificateProofs.cycle_digit (v := v) (equiv digit) i
    rw [← chunk, atValue]
    simp [Fin.ext_iff, eq_comm]

/-- The first-set-bit decoder agrees with the unique digit selection.
If no stored indicator is set the digit contributes zero. -/
private theorem decodeDigits (v : BridgeView O) (read : PointerIndicator → Bool)
    (cycle : Fin (2 ^ v.logT))
    (bits : ∀ (i : Fin v.pointer.digitCount) (e : Fin (2 ^ v.pointer.width i - 1)),
      let digit : PointerIndicator := ⟨v.pointer.start i, v.pointer.width i, e.val + 1⟩
      (pointerIndicators (List.ofFn v.pointer.width)).flatten[v.pointer.offset i + e.val]? =
        some digit → read digit = digit.bit cycle.val) :
    readPointer (List.ofFn v.pointer.width) read = cycle.val := by
  apply readDigits
  · rw [List.sum_ofFn, v.pointer.covers]
    exact cycle.isLt
  intro digit mem
  obtain ⟨group, h, hd⟩ := List.mem_flatten.mp mem
  obtain ⟨⟨width, i⟩, pair, rfl⟩ := List.mem_map.mp h
  have entry : (List.ofFn v.pointer.width)[i]? = some width := List.mem_zipIdx_iff_getElem?.mp pair
  obtain ⟨hi, rfl⟩ := List.getElem?_eq_some_iff.mp entry
  obtain ⟨j, hj, rfl⟩ := List.mem_map.mp hd
  let k : Fin v.pointer.digitCount := ⟨i, by simpa using hi⟩
  have w : (List.ofFn v.pointer.width)[i] = v.pointer.width k := by
    rw [List.getElem_ofFn]
  have start : v.pointer.start k = ((List.ofFn v.pointer.width).take i).sum := by
    simpa using! earlierDigits v.pointer.width k id
  have offset : v.pointer.offset k =
      (((List.ofFn v.pointer.width).take i).map indicators).sum :=
    earlierDigits v.pointer.width k indicators
  have bound : j < indicators (List.ofFn v.pointer.width)[i] := List.mem_range.mp hj
  have high : j + 1 < 2 ^ (List.ofFn v.pointer.width)[i] := by
    unfold indicators at bound
    omega
  have address := indicator_entry (List.ofFn v.pointer.width) ⟨i, hi⟩ (j + 1) (by omega) high
  rw [w] at bound
  have chosen := bits k ⟨j, bound⟩
  dsimp only at chosen address
  rw [start, offset, ← w] at chosen
  rw [← Nat.add_assoc, Nat.add_sub_cancel] at address
  exact chosen address

/-- Reading through the frame agrees with the pointer product on every physical
rank, including reserved padding. -/
private theorem physicalCycle (frame : PlacedHeader) (sheets : frame.Sheets)
    {layout : IntegerPlacement} (placed : frame.placement.integer = some layout)
    (v : BridgeView O) (d : O.Data) (time : v.logT = frame.logT)
    (depth : v.pointer.committedSheetsLog = frame.placement.logSheets)
    (cells : ∀ j c, v.pointer.cell d j c = Original.cell frame sheets j.val c.val)
    (widths : List.ofFn v.pointer.width =
      Protocol.Layout.balancedWidths frame.logT layout.pointerChunks)
    (rank : Fin (2 ^ v.logRecords)) (inside : rank.val < layout.ranks)
    (cycle : Fin (2 ^ v.logT))
    (selected : ∀ i e, v.pointer.stored d rank i e =
      if cycle.val / 2 ^ v.pointer.start i % 2 ^ v.pointer.width i = e.val + 1 then 1 else 0) :
    let ws := Protocol.Layout.balancedWidths frame.logT layout.pointerChunks
    let spans := Piop.Integer.Records.recordSpans layout.ranks (pointerIndicators ws).flatten.length
    let rects := frame.placement.rects.drop (frame.placement.rects.length - spans.length)
    v.pointer.spans = (spans.zip rects).map packedSpan →
    readPointer ws (fun bit => frame.readRecord sheets (.integer (.pointer rank.val bit))) =
      cycle.val := by
  intro ws spans rects aligned
  change readPointer (Protocol.Layout.balancedWidths frame.logT layout.pointerChunks) _ = _
  rw [← widths]
  apply decodeDigits v _ cycle
  intro i e digit entry
  rw [widths] at entry
  obtain ⟨x, y, mem, addr⟩ :=
    locateIndicator frame placed rank.val (v.pointer.offset i + e.val) inside digit entry
  have address : v.pointer.address rank i e =
      some (y % 2 ^ frame.logT, 256 * (y / 2 ^ frame.logT) + x) := by
    change v.pointer.spans.findSome?
      (fun s => s.address v.logT rank.val (v.pointer.offset i + e.val)) = _
    rw [aligned, time]
    exact addr
  have eq := (readIndicator frame sheets placed v d time depth cells rank i e digit mem
    address).symm.trans (selected i e)
  change frame.readRecord sheets (.integer (.pointer rank.val digit)) = digit.bit cycle.val
  have reflectBit (b : Bool) (p : Prop) [Decidable p]
      (same : (if b then (1 : F128) else 0) = if p then 1 else 0) : b = decide p := by
    cases b <;> by_cases h : p <;> simp [h] at same ⊢
  exact reflectBit _ (cycle.val / 2 ^ v.pointer.start i % 2 ^ v.pointer.width i = e.val + 1) eq

/-- The registration and the epoch-1 decoder agree at each live M rank. The
registration uses the frame's reserved height, balanced digit widths and
pointer suffix, and reads the same flat commitment. The opcode comes from
the live tiles regardless of the contents of those sheets.

The second conjunct is the rank premise of `capacityReplay_of_liveTables`.
The last conjunct covers both physical padding and the virtual suffix.
`crates/binary-jolt-arith/src/integer/placement.rs::RecordPlacement::with_live_counts`,
`crates/binary-jolt-arith/src/family/pointer/packed.rs::Pointer::packed_cell`,
`crates/binary-jolt-arith/src/family/segments.rs::Rect::cell` -/
theorem integerRanks_of_placed (frame : PlacedHeader) (sheets : frame.Sheets)
    {layout : IntegerPlacement} (placed : frame.placement.integer = some layout)
    (v : BridgeView O) (d : O.Data) (time : v.logT = frame.logT)
    (depth : v.pointer.committedSheetsLog = frame.placement.logSheets)
    (cells : ∀ j c, v.pointer.cell d j c = Original.cell frame sheets j.val c.val)
    (counts : v.registration.placement.counts =
      fun op => frame.header.integerCount (MOpcode.index op))
    (ranks : v.registration.placement.ranks = layout.ranks)
    (widths : List.ofFn v.pointer.width =
      Protocol.Layout.balancedWidths frame.logT layout.pointerChunks)
    (hot : v.pointer.OneHot v.live d) :
    let ws := Protocol.Layout.balancedWidths frame.logT layout.pointerChunks
    let spans := Piop.Integer.Records.recordSpans layout.ranks (pointerIndicators ws).flatten.length
    let rects := frame.placement.rects.drop (frame.placement.rects.length - spans.length)
    let rs := frame.decodeInteger sheets
    v.pointer.spans = (spans.zip rects).map (fun (s, r) =>
      ⟨s.first, s.logRecords, s.offset, s.logWidth, r.row, r.column, r.logColumns⟩) →
    (∀ rank : Fin (2 ^ v.logRecords),
      v.registration.placement.recordAt rank = frame.integerRanks[rank.val]?) ∧
    (∀ (i : Fin rs.length) (rank : Fin (2 ^ v.logRecords)), rank.val = i.val →
      let r := rs.get i
      ∃ (j : Fin (2 ^ v.logT)) (localIndex : ℕ), j.val = r.cycle ∧ PointsTo v d rank j ∧
        v.registration.placement.recordAt rank = some (r.op, localIndex)) ∧
    ∀ rank : Fin (2 ^ v.logRecords), v.live ≤ rank.val →
      v.registration.placement.recordAt rank = none ∧
      PointsTo v d rank ⟨0, Nat.two_pow_pos _⟩ ∧
      (rank.val < layout.ranks →
        readPointer ws (fun bit => frame.readRecord sheets (.integer (.pointer rank.val bit))) = 0) := by
  intro ws spans rects rs aligned
  have size : rs.length = v.live :=
    bridgeLength frame sheets (by simp [placed]) v counts
  have len : rs.length = frame.integerRanks.length := by
    simp [rs, PlacedHeader.decodeInteger, placed]
  have allocated : v.live ≤ layout.ranks := by
    rw [v.live_eq, ← ranks]
    exact v.registration.placement.live_le
  refine ⟨lookupRank frame v counts, ?_, ?_⟩
  · intro i rank same r
    have inside := (same.le.trans_lt (i.isLt.trans_eq size)).trans_le allocated
    have bound := i.isLt.trans_eq len
    have entry := List.getElem?_eq_getElem bound
    generalize frame.integerRanks[i.val]'bound = pair at entry
    obtain ⟨op, index⟩ := pair
    have found : (frame.decodeInteger sheets)[i.val]? = some r := List.getElem?_eq_getElem i.isLt
    simp only [PlacedHeader.decodeInteger, placed, Option.toList_some, List.flatMap_singleton,
      List.getElem?_map, List.getElem?_zipIdx, entry, Option.map_some, Nat.zero_add,
      Option.some.injEq] at found
    have fields : r.op = op ∧ r.cycle =
        readPointer ws (fun bit => frame.readRecord sheets (.integer (.pointer i.val bit))) := by
      rw [← found]
      exact ⟨rfl, rfl⟩
    obtain ⟨cycle, points, _, selected⟩ := hotRank v d hot rank
    have pointer := physicalCycle frame sheets placed v d time depth cells widths rank inside
      cycle selected aligned
    rw [same] at pointer
    refine ⟨cycle, index, pointer.symm.trans fields.2.symm, points, ?_⟩
    rw [lookupRank frame v counts, same, entry, fields.1]
  · intro rank unused
    obtain ⟨cycle, points, zero, selected⟩ := hotRank v d hot rank
    have eq := zero unused
    rw [eq] at points
    refine ⟨?_, points, fun inside => ?_⟩
    · rw [lookupRank frame v counts]
      exact List.getElem?_eq_none ((len.symm.trans size).trans_le unused)
    · exact (physicalCycle frame sheets placed v d time depth cells widths rank inside
        cycle selected aligned).trans (congrArg Fin.val eq)

end BinaryJoltQed.Constraints.Run.Epoch1
