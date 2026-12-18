import BinaryJoltQed.Piop.Integer.Records.Proofs.Bridge

/-!
# Writing the packed M rectangles

The address inside a rectangle determines the rank and offset by Euclidean division.
Disjointness lets the writer fill all three groups of rectangles at once. The pointer
digits and advice reads then recover the data assigned to each live rank.
-/

namespace BinaryJoltQed.Piop.Integer.Records

open Protocol.Layout (usedColumns indicators)

open private dyadic_ranges balanced_sum digits_injective opcode_mem from
  BinaryJoltQed.Piop.Integer.Records.Proofs.Bridge

namespace Packing

/-- The global row and column lie in this rectangle. -/
private def covers (rect : Spec.Rect) (row column : ℕ) : Prop :=
  rect.column ≤ column ∧ column < rect.column + 2 ^ rect.logColumns ∧
    rect.row ≤ row ∧ row < rect.row + 2 ^ rect.logRows

/-- Two rectangles containing the same cell have the same index. -/
private theorem unique_rect {rects : List Spec.Rect} (disjoint : rects.Pairwise Spec.Rect.Disjoint)
    {row column : ℕ} {i j : Fin rects.length} (hi : covers rects[i] row column)
    (hj : covers rects[j] row column) : i = j := by
  have apart := List.pairwise_iff_getElem.mp disjoint
  apply Fin.ext
  rcases lt_trichotomy i.val j.val with lt | eq | gt
  · have h := apart _ _ i.isLt j.isLt lt
    simp only [covers, Fin.getElem_fin] at hi hj
    unfold Spec.Rect.Disjoint at h
    omega
  · exact eq
  · have h := apart _ _ j.isLt i.isLt gt
    simp only [covers, Fin.getElem_fin] at hi hj
    unfold Spec.Rect.Disjoint at h
    omega

/-- Read the requested linear address of any assigned rectangle back from the witness. -/
private def Written (p : RecordPlacement) (w : p.Witness) (request : ℕ → ℕ → Bool) : Prop :=
  ∀ (n : ℕ) (rect : Spec.Rect), p.rectangles[n]? = some rect →
    ∀ (index : ℕ), index < 2 ^ rect.logCells →
      let column := rect.column + index % 2 ^ rect.logColumns
      let row := rect.row + index / 2 ^ rect.logColumns
      let sheet := row / 2 ^ p.logT
      (if hs : sheet < 2 ^ p.logSheets then
        if hc : column < 256 then w ⟨sheet, hs⟩ (Fin.ofNat _ row) ⟨column, hc⟩
        else false
      else false) = request n index

/-- Assign linear tables to the rectangles and retain all other cells of the template. -/
private theorem write_rectangles (p : RecordPlacement) (h : p.Admitted)
    (table : Fin (2 ^ p.logT) → Fin 256 → Bool) (template : p.Witness)
    (request : ℕ → ℕ → Bool) :
    ∃ w : p.Witness, p.Preserves w table template ∧ Written p w request := by
  classical
  obtain ⟨_, _, _, _, _, _, _, inside, disjoint, _⟩ := h
  let fill := fun (row column : ℕ) (fallback : Bool) =>
    if hit : ∃ i : Fin p.rectangles.length, covers p.rectangles[i] row column then
      let rect := p.rectangles[hit.choose]
      request hit.choose.val ((row - rect.row) * 2 ^ rect.logColumns + (column - rect.column))
    else fallback
  let w : p.Witness := fun sheet cycle column =>
    if sheet.val = 0 ∧ column.val < usedColumns p.widths then table cycle column
    else fill (sheet.val * 2 ^ p.logT + cycle.val) column.val (template sheet cycle column)
  refine ⟨w, ⟨?_, ?_⟩, ?_⟩
  · intro cycle column hc
    exact ite_eq_left ⟨rfl, hc⟩
  · intro sheet cycle column row outside avoids
    have miss : ¬∃ i : Fin p.rectangles.length, covers p.rectangles[i] row column.val := by
      rintro ⟨i, hi⟩
      have := avoids p.rectangles[i] (List.getElem_mem ..)
      unfold covers at hi
      omega
    dsimp only [w]
    rw [ite_eq_right (by omega)]
    exact dite_eq_right miss
  · intro n rect hrect index hindex column row sheet
    obtain ⟨hn, rfl⟩ := List.getElem?_eq_some_iff.mp hrect
    let i : Fin p.rectangles.length := ⟨n, hn⟩
    obtain ⟨⟨_, _, _, maxCol, maxRow⟩, outside⟩ := inside p.rectangles[i] (List.getElem_mem ..)
    have inCol := Nat.mod_lt index (Nat.two_pow_pos p.rectangles[i].logColumns)
    have inRow : index / 2 ^ p.rectangles[i].logColumns < 2 ^ p.rectangles[i].logRows := by
      apply (Nat.div_lt_iff_lt_mul (Nat.two_pow_pos _)).mpr
      rw [mul_comm, ← pow_add]
      exact hindex
    have hit : covers p.rectangles[i] row column :=
      ⟨Nat.le_add_right _ _, Nat.add_lt_add_left inCol _, Nat.le_add_right _ _,
        Nat.add_lt_add_left inRow _⟩
    have hc : column < 256 := hit.2.1.trans_le maxCol
    have hs : sheet < 2 ^ p.logSheets := by
      apply (Nat.div_lt_iff_lt_mul (Nat.two_pow_pos _)).mpr
      rw [mul_comm, ← pow_add]
      exact hit.2.2.2.trans_le maxRow
    have away : ¬(sheet = 0 ∧ column < usedColumns p.widths) := by
      rintro ⟨hs0, small⟩
      have hr : row < 2 ^ p.logT := (Nat.div_eq_zero_iff_lt (Nat.two_pow_pos _)).mp hs0
      unfold covers at hit
      omega
    have existsRect : ∃ j : Fin p.rectangles.length, covers p.rectangles[j] row column := ⟨i, hit⟩
    have owner := unique_rect disjoint existsRect.choose_spec hit
    rw [dite_eq_left hs, dite_eq_left hc]
    dsimp only [w, Fin.val_ofNat]
    rw [ite_eq_right away, show sheet * 2 ^ p.logT + row % 2 ^ p.logT = row from Nat.div_add_mod' _ _]
    dsimp only [fill]
    rw [dite_eq_left existsRect]
    simp only [owner, row, column, i, Fin.getElem_fin, Nat.add_sub_cancel_left, Nat.div_add_mod']

/-- Convert a linear index within a span back to its rank and record-local offset. -/
private def unpack (bits : ℕ → ℕ → Bool) (span : RecordSpan) (index : ℕ) : Bool :=
  bits (span.first + index / 2 ^ span.logWidth) (span.offset + index % 2 ^ span.logWidth)

/-- The rank and cell are in the indicated span. -/
private def contains (span : RecordSpan) (rank cell : ℕ) : Prop :=
  span.first ≤ rank ∧ rank < span.first + 2 ^ span.logRecords ∧
    span.offset ≤ cell ∧ cell < span.offset + 2 ^ span.logWidth

/-- Packing with the low bits varying fastest inverts the linear address calculation. -/
private theorem unpack_cell (bits : ℕ → ℕ → Bool) (span : RecordSpan) (rank cell : ℕ)
    (bounds : contains span rank cell) :
    let index := (rank - span.first) * 2 ^ span.logWidth + (cell - span.offset)
    index < 2 ^ (span.logRecords + span.logWidth) ∧ unpack bits span index = bits rank cell := by
  intro index
  obtain ⟨hr, hr', hc, hc'⟩ := bounds
  have low : cell - span.offset < 2 ^ span.logWidth := by omega
  constructor
  · rw [pow_add]
    calc
      index < (rank - span.first + 1) * 2 ^ span.logWidth := by
        rw [Nat.succ_mul]
        exact Nat.add_lt_add_left low _
      _ ≤ _ := Nat.mul_le_mul_right _ (by omega)
  · simp only [unpack, index, Nat.mul_add_mod_of_lt low, Nat.add_sub_of_le hc]
    rw [mul_comm, Nat.mul_add_div (Nat.two_pow_pos _), Nat.div_eq_of_lt low, add_zero,
      Nat.add_sub_of_le hr]

/-- Matching span dimensions and requests suffice to read any covered cell. -/
private theorem read_group (p : RecordPlacement) (w : p.Witness) (request : ℕ → ℕ → Bool)
    (written : Written p w request) (spans : List RecordSpan) (start : ℕ)
    (bits : ℕ → ℕ → Bool)
    (assigned : ∀ i span, spans[i]? = some span →
      (p.rectangles.map Spec.Rect.logCells)[start + i]? =
        some (span.logRecords + span.logWidth) ∧ request (start + i) = unpack bits span)
    (rank cell : ℕ) (existsSpan : ∃ span ∈ spans, contains span rank cell) :
    p.packedBit w spans start rank cell = bits rank cell := by
  let hit : RecordSpan × Spec.Rect → Bool := fun (span, _) =>
    decide (span.first ≤ rank ∧ rank < span.first + 2 ^ span.logRecords ∧
      span.offset ≤ cell ∧ cell < span.offset + 2 ^ span.logWidth)
  dsimp only [RecordPlacement.packedBit]
  cases found : (spans.zip (p.rectangles.drop start)).find? hit with
  | none =>
    obtain ⟨span, hmem, bounds⟩ := existsSpan
    obtain ⟨i, hi⟩ := List.mem_iff_getElem?.mp hmem
    have size := (assigned i span hi).1
    rw [List.getElem?_map] at size
    cases hr : p.rectangles[start + i]? with
    | none => simp [hr] at size
    | some rect =>
      have pair : (span, rect) ∈ spans.zip (p.rectangles.drop start) :=
        List.mem_iff_getElem?.mpr ⟨i, List.getElem?_zip_eq_some.mpr ⟨hi, by
          rw [List.getElem?_drop]; exact hr⟩⟩
      exact False.elim (List.find?_eq_none.mp found _ pair (decide_eq_true bounds))
  | some pair =>
    obtain ⟨span, rect⟩ := pair
    have bounds := List.find?_some found
    simp only [hit, decide_eq_true_eq] at bounds
    obtain ⟨i, hi⟩ := List.mem_iff_getElem?.mp (List.mem_of_find?_eq_some found)
    obtain ⟨hs, hr⟩ := List.getElem?_zip_eq_some.mp hi
    rw [List.getElem?_drop] at hr
    obtain ⟨size, req⟩ := assigned i span hs
    simp only [List.getElem?_map, hr, Option.map_some, Option.some.injEq] at size
    obtain ⟨fits, reads⟩ := unpack_cell bits span rank cell bounds
    rw [← size] at fits
    have recovered := written _ rect hr _ fits
    rw [req, reads] at recovered
    exact recovered

/-- Every cell of a packed table lies in a product of two dyadic intervals. -/
private theorem covered_span {rank cell ranks cells : ℕ} (hr : rank < ranks) (hc : cell < cells) :
    ∃ span ∈ recordSpans ranks cells, contains span rank cell := by
  have cover (n x : ℕ) (hx : x < n) :
      ∃ j ∈ dyadicExponents n, dyadicStart n j ≤ x ∧ x < dyadicStart n j + 2 ^ j := by
    have mem := List.mem_range.mpr hx
    rw [← dyadic_ranges] at mem
    obtain ⟨j, hj, hmem⟩ := List.mem_flatMap.mp mem
    obtain ⟨k, hk, rfl⟩ := List.mem_map.mp hmem
    exact ⟨j, hj, Nat.le_add_right _ _, Nat.add_lt_add_left (List.mem_range.mp hk) _⟩
  obtain ⟨r, hR, loR, hiR⟩ := cover _ _ hr
  obtain ⟨c, hC, loC, hiC⟩ := cover _ _ hc
  exact ⟨⟨_, r, _, c⟩, List.mem_flatMap.mpr ⟨c, hC, List.mem_map.mpr ⟨r, hR, rfl⟩⟩,
    loR, hiR, loC, hiC⟩

/-- All valid addresses of the three packed groups read their assigned bits. -/
private structure GroupReads (p : RecordPlacement) (w : p.Witness)
    (shared upper pointer : ℕ → ℕ → Bool) : Prop where
  sharedBit : ∀ rank < p.ranks, ∀ cell < 2 ^ p.wordLogStride,
    p.packedBit w p.sharedSpans 0 rank cell = shared rank cell
  upperBit : p.mixed → p.interleaved = false → ∀ rank < p.wideCount, ∀ cell < 32,
    p.packedBit w p.upperSpans p.sharedSpans.length rank cell = upper rank cell
  pointerBit : ∀ rank < p.ranks, ∀ cell < (p.pointerWidths.map indicators).sum,
    p.packedBit w p.pointerSpans (p.sharedSpans.length + p.upperSpans.length) rank cell =
      pointer rank cell

/-- Align each group's span requests with the corresponding consecutive rectangles. -/
private theorem write_groups (p : RecordPlacement) (h : p.Admitted)
    (table : Fin (2 ^ p.logT) → Fin 256 → Bool) (template : p.Witness)
    (shared upper pointer : ℕ → ℕ → Bool) :
    ∃ w : p.Witness, p.Preserves w table template ∧ GroupReads p w shared upper pointer := by
  have size := h.2.2.2.2.2.2.1.2.2.2.2
  let requests := p.sharedSpans.map (unpack shared) ++ p.upperSpans.map (unpack upper) ++
    p.pointerSpans.map (unpack pointer)
  let request := fun i : ℕ => requests[i]?.getD (fun _ => false)
  obtain ⟨w, preserves, written⟩ := write_rectangles p h table template request
  refine ⟨w, preserves, ?_, ?_, ?_⟩
  · intro rank hr cell hc
    refine read_group p w request written p.sharedSpans 0 shared ?_ rank cell (covered_span hr hc)
    intro i span hi
    have bound := (List.getElem?_eq_some_iff.mp hi).choose
    simp only [size, request, requests, zero_add, List.map_append, List.append_assoc]
    rw [List.getElem?_append_left (by simpa using bound),
        List.getElem?_append_left (by simpa using bound)]
    simp [hi]
  · intro mixed plain rank hr cell hc
    refine read_group p w request written p.upperSpans p.sharedSpans.length upper ?_ rank cell ?_
    · intro i span hi
      have bound := (List.getElem?_eq_some_iff.mp hi).choose
      simp only [size, request, requests, List.map_append, List.append_assoc]
      rw [List.getElem?_append_right (by simp),
        List.getElem?_append_right (l₁ := p.sharedSpans.map (unpack shared)) (by simp)]
      simp only [List.length_map, Nat.add_sub_cancel_left]
      rw [List.getElem?_append_left (by simpa using bound),
        List.getElem?_append_left (by simpa using bound)]
      simp [hi]
    · have upper : p.upperSpans = recordSpans p.wideCount (2 ^ 5) := by
        simp [RecordPlacement.upperSpans, mixed, plain]
      rw [upper]
      exact covered_span hr (lt_of_lt_of_eq hc (by norm_num))
  · intro rank hr cell hc
    refine read_group p w request written p.pointerSpans (p.sharedSpans.length + p.upperSpans.length)
      pointer ?_ rank cell (covered_span hr hc)
    intro i span hi
    simp only [size, request, requests, List.map_append]
    rw [List.getElem?_append_right (by simp), List.getElem?_append_right (by simp)]
    simp [hi]

/-- The starting cell of a pointer chunk is the number of preceding nonzero indicators. -/
private def offset (widths : List ℕ) (i : ℕ) : ℕ := ((widths.take i).map indicators).sum

/-- Each chunk's indicator begins at its own offset and ends before every later chunk. -/
private theorem cell_bounds (widths : List ℕ) (i : Fin widths.length) (v : ℕ)
    (lo : 1 ≤ v) (hi : v < 2 ^ widths[i]) :
    offset widths i ≤ offset widths i + v - 1 ∧
    ∀ j, i.val < j → offset widths i + v - 1 < offset widths j := by
  refine ⟨by omega, ?_⟩
  intro j hj
  have next : offset widths (i.val + 1) = offset widths i + (2 ^ widths[i] - 1) := by
    unfold offset
    rw [List.take_succ_eq_append_getElem i.isLt, List.map_append, List.sum_append]
    simp [indicators]
  have later : offset widths (i.val + 1) ≤ offset widths j := by
    obtain ⟨k, rfl⟩ := Nat.exists_eq_add_of_le hj
    unfold offset
    rw [List.take_add (i := i.val + 1) (j := k), List.map_append, List.sum_append]
    exact Nat.le_add_right _ _
  omega

/-- A pointer bit is set precisely for the matching nonzero digit at that cell. -/
private noncomputable def pointer_bits (widths : List ℕ) (target : ℕ → ℕ) (rank cell : ℕ) : Bool := by
  classical
  exact decide (∃ (i : Fin widths.length) (v : ℕ), 1 ≤ v ∧ v < 2 ^ widths[i] ∧
    offset widths i + v - 1 = cell ∧ target rank / 2 ^ (widths.take i.val).sum % 2 ^ widths[i] = v)

/-- Disjoint chunk intervals make a nonzero indicator identify its digit uniquely. -/
private theorem pointer_bits_eq (widths : List ℕ) (target : ℕ → ℕ) (rank : ℕ)
    (i : Fin widths.length) (v : ℕ) (lo : 1 ≤ v) (hi : v < 2 ^ widths[i]) :
    pointer_bits widths target rank (offset widths i + v - 1) =
      decide (target rank / 2 ^ (widths.take i.val).sum % 2 ^ widths[i] = v) := by
  classical
  unfold pointer_bits
  apply Bool.eq_iff_iff.mpr
  simp only [decide_eq_true_eq]
  constructor
  · rintro ⟨j, u, pos, bound, same, digit⟩
    have bi := cell_bounds widths i v lo hi
    have bj := cell_bounds widths j u pos bound
    have eq : i = j := by
      apply Fin.ext
      rcases lt_trichotomy i.val j.val with lt | eq | gt
      · have := bi.2 _ lt
        omega
      · exact eq
      · have := bj.2 _ gt
        omega
    subst j
    rw [digit]
    omega
  · exact fun hit => ⟨i, v, lo, hi, rfl, hit⟩

/-- Reading the packed nonzero indicators recovers every chunk of the target cycle. -/
private theorem points_to {p : RecordPlacement} {w : p.Witness} {shared upper : ℕ → ℕ → Bool}
    {target : ℕ → ℕ} (reads : GroupReads p w shared upper (pointer_bits p.pointerWidths target))
    (rank : ℕ) (hr : rank < p.ranks) (cycle : Fin (2 ^ p.logT)) (hit : target rank = cycle.val) :
    p.PointsTo w rank cycle := by
  intro chunk value lo hi
  have bound := (cell_bounds _ chunk value lo hi).2 _ chunk.isLt
  rw [show offset p.pointerWidths p.pointerWidths.length = (p.pointerWidths.map indicators).sum by
    simp [offset]] at bound
  refine (reads.pointerBit rank hr _ bound).trans ?_
  rw [pointer_bits_eq _ _ _ chunk value lo hi, hit]

/-- Two cycles with identical nonzero indicators have identical little-endian digits. -/
private theorem unique_target (p : RecordPlacement) (h : p.Admitted) (w : p.Witness)
    {rank : ℕ} (hr : rank < p.ranks) {x y : Fin (2 ^ p.logT)}
    (hx : p.PointsTo w rank x) (hy : p.PointsTo w rank y) : x = y := by
  have chunks := h.2.2.2.2.2.2.1.2.2.2.1
  rw [ite_eq_right (by omega : p.ranks ≠ 0)] at chunks
  have total : p.pointerWidths.sum = p.logT := balanced_sum _ _ chunks.1
  apply Fin.ext
  refine digits_injective p.pointerWidths (by rw [total]; exact x.isLt)
    (by rw [total]; exact y.isLt) ?_
  intro i
  let digit := fun z : ℕ => z / 2 ^ (p.pointerWidths.take i.val).sum % 2 ^ p.pointerWidths[i]
  have bound (z : ℕ) : digit z < 2 ^ p.pointerWidths[i] := Nat.mod_lt _ (Nat.two_pow_pos _)
  have same (v : ℕ) (lo : 1 ≤ v) (hi : v < 2 ^ p.pointerWidths[i]) :
      digit x.val = v ↔ digit y.val = v := by
    simpa only [digit, decide_eq_decide] using (hx i v lo hi).symm.trans (hy i v lo hi)
  change digit x.val = digit y.val
  by_cases pos : 1 ≤ digit y.val
  · exact (same _ pos (bound _)).mpr rfl
  by_cases nonzero : 1 ≤ digit x.val
  · exact ((same _ nonzero (bound _)).mp rfl).symm
  omega

/-- The inverse column map for interleaved words alternates the low and high halves. -/
private def shared_bits (p : RecordPlacement) (word : ℕ → Rv64i.Word) (rank cell : ℕ) : Bool :=
  (word rank).getLsbD (if p.interleaved then cell / 2 + cell % 2 * 32 else cell)

/-- The separate upper segment stores only bits 32 through 63 of each wide record. -/
private def upper_bits (word : ℕ → Rv64i.Word) (rank cell : ℕ) : Bool :=
  (word rank).getLsbD (cell + 32)

/-- An allocated wide opcode forces positive wide capacity. -/
private theorem positive_wide {p : RecordPlacement} (h : p.Admitted)
    (op : MOpcode) (i : ℕ) (hi : i < p.counts op) (wide : op.width = 64) :
    p.wideCount ≠ 0 := by
  have mem : op ∈ MOpcode.all.filter (fun a => a.width == 64) :=
    List.mem_filter.mpr ⟨opcode_mem _, by simp [wide]⟩
  have le : p.capacity op ≤ p.wideCount := List.le_sum_of_mem (List.mem_map_of_mem mem)
  exact Nat.ne_zero_of_lt (hi.trans_le ((h.2.2.2.2.2.2.1.1 op).trans le))

/-- Reading advice undoes the selected word layout and zeroes the uncommitted suffix. -/
private theorem read_advice {p : RecordPlacement} (h : p.Admitted) {w : p.Witness}
    {shared upper : ℕ → Rv64i.Word} {pointer : ℕ → ℕ → Bool}
    (reads : GroupReads p w (shared_bits p shared) (upper_bits upper) pointer)
    (op : MOpcode) (i : ℕ) (hi : i < p.counts op) (word : Rv64i.Word)
    (fits : word.toNat < 2 ^ op.width)
    (hr : (p.recordRanks op i).1 < p.ranks)
    (sharedEq : shared (p.recordRanks op i).1 = word)
    (upperEq : op.width = 64 → (p.recordRanks op i).2 < p.wideCount ∧
      upper (p.recordRanks op i).2 = word) :
    p.advice w op i = word := by
  apply BitVec.eq_of_getLsbD_eq
  intro bit hb
  unfold RecordPlacement.advice
  rw [Protocol.getLsbD_boolWord _ ⟨bit, hb⟩]
  dsimp only
  by_cases high : op.width ≤ bit
  · rw [ite_eq_left high]
    exact (Nat.testBit_lt_two_pow (fits.trans_le (Nat.pow_le_pow_right (by decide) high))).symm
  rw [ite_eq_right high]
  have wide (top : 32 ≤ bit) : op.width = 64 := by
    cases op <;> simp [MOpcode.width] at high ⊢
    omega
  by_cases inter : p.interleaved
  · have mixed := (h.2.2.2.2.2.2.1.2.2.1 inter).1
    have pos : p.wideCount ≠ 0 := by
      simp [RecordPlacement.mixed] at mixed
      exact mixed.1
    have stride : p.wordLogStride = 6 := by simp [RecordPlacement.wordLogStride, pos, inter]
    rw [ite_eq_left inter, reads.sharedBit _ hr _ (by rw [stride]; omega)]
    simp only [shared_bits, sharedEq, inter, ↓reduceIte]
    have index : (2 * (bit % 32) + bit / 32) / 2 +
        (2 * (bit % 32) + bit / 32) % 2 * 32 = bit := by omega
    exact congrArg word.getLsbD index
  have plain : p.interleaved = false := Bool.eq_false_iff.mpr inter
  rw [ite_eq_right inter]
  by_cases split : p.mixed && decide (32 ≤ bit)
  · obtain ⟨mixed, top⟩ := Bool.and_eq_true_iff.mp split
    obtain ⟨limit, wordEq⟩ := upperEq (wide (of_decide_eq_true top))
    rw [ite_eq_left split, reads.upperBit mixed plain _ limit _ (by omega), upper_bits, wordEq,
      Nat.sub_add_cancel (of_decide_eq_true top)]
  · have fitsCell : bit < 2 ^ p.wordLogStride := by
      by_cases top : 32 ≤ bit
      · have single : p.mixed = false := by simpa [top] using split
        simp [RecordPlacement.wordLogStride, positive_wide h op i hi (wide top), single, hb]
      · unfold RecordPlacement.wordLogStride
        split <;> omega
    rw [ite_eq_right split, reads.sharedBit _ hr _ fitsCell, shared_bits, sharedEq, ite_eq_right inter]

end Packing

open Packing

/-- The M writer preserves the native trace and unrelated cells, including on padded layouts. -/
theorem packed_witness (p : RecordPlacement) (h : p.Admitted)
    (table : Fin (2 ^ p.logT) → Fin 256 → Bool) (template : p.Witness)
    (cycles : MOpcode → ℕ → Fin (2 ^ p.logT)) (words : MOpcode → ℕ → Rv64i.Word)
    (hWords : ∀ op i, i < p.counts op → (words op i).toNat < 2 ^ op.width)
    (atRank : ℕ → Option (MOpcode × ℕ))
    (hLive : (MOpcode.all.map p.counts).sum ≤ p.ranks)
    (hRank : ∀ op i, i < p.counts op → atRank (p.recordRanks op i).1 = some (op, i))
    (hNone : ∀ r, atRank r = none ↔ (MOpcode.all.map p.counts).sum ≤ r)
    (hUpper : ∃ lookup : ℕ → Option (MOpcode × ℕ), ∀ op i, i < p.counts op → op.width = 64 →
      (p.recordRanks op i).2 < p.wideCount ∧ lookup (p.recordRanks op i).2 = some (op, i)) :
    ∃ w : p.Witness, p.Preserves w table template ∧
      (∀ op i, i < p.counts op → p.pointer w op i = cycles op i ∧
        p.advice w op i = words op i ∧ p.PointsTo w (p.recordRanks op i).1 (cycles op i)) ∧
      ∀ rank < p.ranks, (MOpcode.all.map p.counts).sum ≤ rank →
        p.PointsTo w rank ⟨0, Nat.two_pow_pos _⟩ := by
  obtain ⟨lookup, upperLookup⟩ := hUpper
  let target := fun rank => ((atRank rank).map fun pair => (cycles pair.1 pair.2).val).getD 0
  let word := fun entry : Option (MOpcode × ℕ) => (entry.map fun pair => words pair.1 pair.2).getD 0
  obtain ⟨w, preserves, reads⟩ := write_groups p h table template (shared_bits p (word ∘ atRank))
    (upper_bits (word ∘ lookup)) (pointer_bits p.pointerWidths target)
  refine ⟨w, preserves, ?_, ?_⟩
  · intro op i hi
    have rank := hRank op i hi
    have hr : (p.recordRanks op i).1 < p.ranks := by
      apply lt_of_lt_of_le _ hLive
      rw [← not_le, ← hNone, rank]
      simp
    have points := points_to reads _ hr (cycles op i) (by simp [target, rank])
    refine ⟨?_, read_advice h reads op i hi _ (hWords op i hi) hr (by simp [word, rank]) ?_, points⟩
    · have found : ∃ cycle, p.PointsTo w (p.recordRanks op i).1 cycle := ⟨_, points⟩
      rw [RecordPlacement.pointer, dite_eq_left found]
      exact unique_target p h w hr found.choose_spec points
    · intro wide
      obtain ⟨limit, eq⟩ := upperLookup op i hi wide
      exact ⟨limit, by simp [word, eq]⟩
  · intro rank hr unused
    exact points_to reads rank hr _ (by simp [target, (hNone rank).mpr unused])

end BinaryJoltQed.Piop.Integer.Records
