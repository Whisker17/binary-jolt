import BinaryJoltQed.Piop.Composition.Proofs.Honest.Ports

/-!
# Reading crossing records from arbitrary sheets

The port rectangles and the decoder read the same named cells on every
commitment. Enumerating the decoded slots in order preserves repeated records
and omits inactive slots wherever they occur.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Composition.Configured

open Interactive Protocol Rv64i Verifier.Transcript Reduce.Ports
open Spec hiding StraddleFamily
open private family_geometry family_entry family_sizes familyBlocks segment_piece
  cell_grids columns grid digits from
  BinaryJoltQed.Piop.Composition.Proofs.Honest.Segments
open private pairedBlocks location from BinaryJoltQed.Spec.Proofs.Cells
open private indicator_at flatten_digits locate_entry from
  BinaryJoltQed.Piop.Composition.Proofs.Honest.Indicators
open private family_reads grid_entry ReadsBlocks from
  BinaryJoltQed.Piop.Composition.Proofs.Honest.Port.Rows
open private live_kind pairs_nodup from BinaryJoltQed.Piop.Reduce.Ports.Proofs.WordProofs

namespace StraddlePlacement

variable {shape : Shape} {inst : Instance shape}

/-- Each stored indicator has a distinct shift and value pair. -/
private theorem indicators_nodup (bits : ℕ) :
    (pointerIndicators (straddleWidths bits)).flatten.Nodup := by
  apply List.pairwise_iff_getElem.mpr
  intro a b ha hb lt same
  have ea := List.getElem?_eq_getElem ha
  have eb := List.getElem?_eq_getElem hb
  rw [same, ← eb] at ea
  rw [indicatorLength] at ha hb
  obtain ⟨i, u, hi⟩ := cell_cover (bits := bits) ⟨a, ha⟩
  obtain ⟨j, v, hj⟩ := cell_cover (bits := bits) ⟨b, hb⟩
  have left := indicator_at i u
  have right := indicator_at j v
  rw [hi] at left
  rw [hj] at right
  have eq := Option.some.inj (left.symm.trans (ea.trans right))
  obtain ⟨shift, _, value⟩ := PointerIndicator.mk.inj eq
  have pos (d : Fin (pointerChunks bits)) (w : Fin (2 ^ digitWidth bits d - 1)) :
      0 < digitWidth bits d := by
    by_contra! h
    have hw := w.isLt
    simp [Nat.eq_zero_of_le_zero h] at hw
  have eqij : i = j := by
    rcases lt_trichotomy i j with h | h | h
    · have m := start_mono bits (show i.val + 1 ≤ j.val from h)
      rw [start_succ i.isLt] at m
      have := pos i u
      omega
    · exact h
    · have m := start_mono bits (show j.val + 1 ≤ i.val from h)
      rw [start_succ j.isLt] at m
      have := pos j v
      omega
  subst j
  have uv : u = v := Fin.ext (Nat.succ.inj value)
  subst v
  exact lt.ne (congrArg Fin.val (hi.symm.trans hj))

private theorem grid_nodup {α β : Type} {xs : List α} {ys : List β}
    (hx : xs.Nodup) (hy : ys.Nodup) (f : α → β → RecordCell)
    (inj : ∀ a b c d, f a b = f c d → a = c ∧ b = d) :
    (xs.flatMap fun a => ys.map (f a)).Nodup := by
  apply List.nodup_flatMap.mpr
  refine ⟨fun a _ => hy.map (fun _ _ eq => (inj a _ a _ eq).2), ?_⟩
  refine hx.imp fun {a c} ne x hx hc => ?_
  obtain ⟨b, _, rfl⟩ := List.mem_map.mp hx
  obtain ⟨d, _, eq⟩ := List.mem_map.mp hc
  exact ne (inj a b c d eq.symm).1

private theorem flatten_cells (t a cap : ℕ) (f : Spec.StraddleFamily) :
    (straddleCells t a cap f).flatten =
      (columns t a f).flatMap (fun cols => grid cols (List.range cap)) := by
  rw [cell_grids]
  generalize columns t a f = groups
  induction groups with
  | nil => rfl
  | cons cols rest ih =>
    rw [List.flatMap_cons, List.flatten_append, ih, List.flatMap_cons, ← List.flatMap_def]
    congr 1
    have merge (spans : List (List ℕ)) : (spans.flatMap fun rows => grid cols rows) =
        grid cols spans.flatten := by
      induction spans with
      | nil => rfl
      | cons x xs h =>
        rw [List.flatMap_cons, h, List.flatten_cons]
        exact (List.flatMap_append ..).symm
    rw [merge, flattenSpans]

private theorem digit_nodup (bits cap : ℕ) (cell : ℕ → PointerIndicator → RecordCell)
    (inj : ∀ i u j v, cell i u = cell j v → i = j ∧ u = v) :
    ((digits bits cell).flatMap (fun cols => grid cols (List.range cap))).Nodup := by
  have nd := indicators_nodup bits
  rw [← flatten_digits, List.nodup_flatten] at nd
  simp only [digits, List.flatMap_map, grid, List.map_map, Function.comp_def]
  apply List.nodup_flatMap.mpr
  refine ⟨fun group mem => grid_nodup List.nodup_range (nd.1 _ mem) cell inj, ?_⟩
  refine nd.2.imp fun {xs ys} disjoint x left right => ?_
  obtain ⟨i, _, hi⟩ := List.mem_flatMap.mp left
  obtain ⟨j, _, hj⟩ := List.mem_flatMap.mp right
  obtain ⟨u, hu, rfl⟩ := List.mem_map.mp hi
  obtain ⟨v, hv, eq⟩ := List.mem_map.mp hj
  exact disjoint hu ((inj j v i u eq).2 ▸ hv)

/-- The flattened cells of one straddle family are distinct. Each segment lists the same
cells in rank-span order as on the whole slot range, so the names stay distinct.
`crates/binary-jolt-arith/src/straddle/geometry.rs::Segment::pieces` -/
private theorem family_nodup (t a cap : ℕ) (f : Spec.StraddleFamily) :
    (straddleCells t a cap f).flatten.Nodup := by
  rw [flatten_cells]
  have old := grid_nodup (List.nodup_range (n := cap)) (List.nodup_range (n := 128))
    (RecordCell.old f) (by simp)
  have source := grid_nodup (List.nodup_range (n := cap)) (List.nodup_range (n := 64))
    RecordCell.source (by simp)
  have flags := grid_nodup (pairs_nodup f.port) (List.nodup_range (n := cap))
    (fun p i => RecordCell.flag f i p) (by simp [and_comm])
  have cycle := digit_nodup t cap (RecordCell.cycle f) (by simp)
  have base := digit_nodup a cap (RecordCell.base f) (by simp)
  have singleton (xs : List ℕ) (g : ℕ → RecordCell) :
      (xs.flatMap fun i => [g i]) = xs.map g := by induction xs <;> simp_all
  unfold columns
  split <;> simp only [List.flatMap_append, List.flatMap_singleton,
    List.append_nil, List.nodup_append', cycle, base, true_and] <;>
    simp only [List.flatMap_map, grid, List.map_map, Function.comp_def, List.map_singleton,
      singleton, old, source, flags, true_and] <;>
    simp only [List.disjoint_left] <;> repeat' apply And.intro
  all_goals
    intro x
    cases x <;> simp [digits, List.mem_flatMap, List.mem_map]

private def straddleBlocks (inst : Instance shape) :=
  familyBlocks inst .load ++ familyBlocks inst .store

/-- The cells of the load and store families are distinct.
`crates/binary-jolt-arith/src/straddle/geometry.rs::Segment::pieces` -/
private theorem names_nodup (inst : Instance shape) :
    (straddleBlocks inst).flatten.Nodup := by
  rw [straddleBlocks, List.flatten_append, List.nodup_append']
  refine ⟨family_nodup _ _ _ _, family_nodup _ _ _ _, ?_⟩
  intro x
  cases x <;> simp [familyBlocks, flatten_cells, columns, digits, grid,
    List.mem_flatMap, List.mem_map] <;> grind

private def addresses (p : Rect × List RecordCell) :=
  p.2.zipIdx.map fun (name, i) => (p.1.coordinate i, name)

private theorem address_names (p : Rect × List RecordCell) :
    (addresses p).map Prod.snd = p.2 := by
  rw [addresses, List.map_map]
  exact List.zipIdx_map_fst _ _

private theorem first_address {segment index : ℕ} {rect : Rect} {names : List RecordCell}
    {name : RecordCell} (rectangle : shape.placement.rects[segment]? = some rect)
    (block : (blocks inst)[segment]? = some names) (entry : names[index]? = some name)
    (early : segment < (straddleBlocks inst).length) :
    inst.recordCells.find? (fun p => p.2 == name) = some (rect.coordinate index, name) := by
  let pairs := shape.placement.rects.zip (blocks inst)
  let n := (straddleBlocks inst).length
  let entries := (pairs.take n).flatMap addresses
  have fits := blockSizes inst
  rw [← (shapeLayout inst).2.2.2.1] at fits
  have nd : (entries.map Prod.snd).Nodup := by
    unfold entries
    rw [List.map_flatMap]
    simp only [address_names]
    change (((pairs.take n).map Prod.snd).flatten).Nodup
    rw [List.map_take, (pairedBlocks fits).1]
    simp only [blocks, Spec.StraddleFamily.all, List.flatMap_cons, List.flatMap_nil, List.append_nil]
    unfold n straddleBlocks familyBlocks
    rw [List.take_left]
    exact names_nodup inst
  have pair : (rect, names) ∈ pairs.take n := by
    refine List.mem_iff_getElem?.mpr ⟨segment, ?_⟩
    rw [List.getElem?_take, ite_eq_left early]
    exact List.getElem?_zip_eq_some.mpr ⟨rectangle, block⟩
  have mem : (rect.coordinate index, name) ∈ entries := List.mem_flatMap.mpr
    ⟨(rect, names), pair, List.mem_map.mpr
      ⟨(name, index), List.mem_zipIdx_iff_getElem?.mpr entry, rfl⟩⟩
  obtain ⟨x, found⟩ := Option.isSome_iff_exists.mp
    ((List.find?_isSome (xs := entries) (p := fun e => e.2 == name)).mpr
      ⟨_, mem, by simp⟩)
  have same : x.2 = name := by simpa using List.find?_some found
  obtain rfl : x = (rect.coordinate index, name) :=
    List.inj_on_of_nodup_map nd (List.mem_of_find?_eq_some found) mem same
  change (pairs.flatMap addresses).find? (fun p => p.2 == name) = _
  rw [← List.take_append_drop n pairs, List.flatMap_append, List.find?_append, found]
  rfl


private theorem read_at (w : Witness shape) {column row : ℕ} {name : RecordCell}
    (found : inst.recordCells.find? (fun p => p.2 == name) = some ((column, row), name)) :
    let T := 2 ^ shape.logT
    column < 256 ∧ row / T < 2 ^ shape.placement.logSheets ∧
      cell (shape := shape) w (row % T) (row / T * 256 + column) = inst.readRecord w name := by
  have fits := blockSizes inst
  rw [← (shapeLayout inst).2.2.2.1] at fits
  obtain ⟨hc, hr, _⟩ := location inst fits (List.mem_of_find?_eq_some found)
  intro T
  have pos : 0 < T := Nat.two_pow_pos _
  have sheet : row / T < 2 ^ shape.placement.logSheets := (Nat.div_lt_iff_lt_mul pos).mpr hr
  refine ⟨hc, sheet, ?_⟩
  change column < 256 at hc
  have divide : (row / T * 256 + column) / 256 = row / T := by
    rw [mul_comm, Nat.mul_add_div (by decide : 0 < 256), Nat.div_eq_of_lt hc, add_zero]
  have low : (row / T * 256 + column) % 256 = column := Nat.mul_add_mod_of_lt hc
  unfold Instance.readRecord
  rw [found]
  unfold T at *
  simp only [dite_eq_left (And.intro sheet (And.intro (Nat.mod_lt row pos) hc))]
  unfold cell
  congr 1 <;> apply Fin.ext <;> simp only [Fin.val_ofNat, divide, low, Nat.mod_eq_of_lt sheet,
    Nat.mod_eq_of_lt (Nat.mod_lt row pos)]


variable {geometry : PortGeometry}
variable {bundle : OracleBundle} {admitted : Verifier.Admitted}
  {view : Reduce.Cycles.TableView admitted bundle}

/-- The port reader at a local straddle segment reads the bit written for that slot. -/
private theorem segment_read (placement : PortPlacement geometry view)
    (selected : geometry = PortGeometry.ofAdmitted inst.admitted)
    (time : admitted.logT = shape.logT)
    (size : view.logCommittedSheets = shape.placement.logSheets)
    (rectangles : placement.configured.placement.rects = shape.placement.rects)
    (data : bundle.Data) (w : Witness shape)
    (reads : ∀ j z, view.cells data j z =
      if cell (shape := shape) w j.val z.val then 1 else 0)
    (family : Reduce.Ports.StraddleFamily) (occupied : geometry.occupied family = true)
    (slot : Vertex (geometry.recordBits family)) (segment index : ℕ)
    {width : ℕ} {names : List RecordCell} {name : RecordCell}
    (physical : vertexIndex slot < geometry.recordCapacity family)
    (inside : index < width)
    (block : (straddleCells geometry.logCycles geometry.logRamWords
      (2 ^ geometry.recordBits family) family.headerFamily)[segment]? = some names)
    (length : names.length = width * 2 ^ geometry.recordBits family)
    (entry : names[index + width * vertexIndex slot]? = some name) :
    placement.segmentBit (fun j z => decide (view.cells data j z = 1)) family slot segment index =
      inst.readRecord w name := by
  have mapped := segment_piece selected family (slot := vertexIndex slot) (index := index)
    block length entry
  cases address : segmentAddress geometry family (vertexIndex slot) segment index with
  | none =>
    simp only [address] at mapped
    have bound := Nat.mul_le_mul_left width physical
    rw [Nat.mul_succ] at bound
    have := mapped.1
    omega
  | some pair =>
    obtain ⟨piece, position⟩ := pair
    simp only [address] at mapped
    obtain ⟨cells, found, hit⟩ := mapped
    obtain ⟨blockAt, area⟩ := family_entry selected family found
    simp only [List.getElem?_map] at area
    obtain ⟨_, exponent, _⟩ := Option.map_eq_some_iff.mp area
    obtain ⟨rect, placed, _⟩ := Option.map_eq_some_iff.mp exponent
    have early : (if family = .store then (segmentSizes geometry .load).length else 0) +
        piece < (straddleBlocks inst).length := by
      have len := congrArg List.length (family_sizes inst .load)
      simp only [List.length_map] at len
      have lt := (List.getElem?_eq_some_iff.mp found).choose
      rw [straddleBlocks, List.length_append, (family_geometry selected .load).2.1]
      cases family <;> simp only [StraddleFamily.headerFamily, reduceCtorEq, ↓reduceIte] at lt ⊢ <;>
        omega
    obtain ⟨column, sheet, value⟩ := read_at w (first_address placed blockAt hit early)
    let row := rect.row + position / 2 ^ rect.logColumns
    let col := rect.column + position % 2 ^ rect.logColumns
    change col < 256 at column
    change row / 2 ^ shape.logT < 2 ^ shape.placement.logSheets at sheet
    have bounds : row % 2 ^ admitted.logT < 2 ^ admitted.logT ∧
        row / 2 ^ admitted.logT * 256 + rect.column + position % 2 ^ rect.logColumns <
          view.committedColumns := by
      refine ⟨Nat.mod_lt _ (Nat.two_pow_pos _), ?_⟩
      rw [Reduce.Cycles.TableView.committedColumns, size, time, Nat.add_assoc]
      change row / 2 ^ shape.logT * 256 + col < 256 * 2 ^ shape.placement.logSheets
      omega
    simp only [PortPlacement.segmentBit, address, Option.bind_some, rectangles, placed,
      Option.map_some, occupied, Bool.true_and]
    erw [dite_eq_left bounds, reads]
    change decide ((if cell (shape := shape) w (row % 2 ^ admitted.logT)
      (row / 2 ^ admitted.logT * 256 + rect.column + position % 2 ^ rect.logColumns)
      then (1 : F128) else 0) = 1) = _
    rw [time, Nat.add_assoc (_ * 256) rect.column, value]
    cases inst.readRecord w name <;> simp

open private gridLength from BinaryJoltQed.Spec.Proofs.Segments

private theorem pointer_value {capacity slot : ℕ} {written : RecordCell → Bool}
    {read : ℕ → ℕ → Bool} (bits : ℕ) (cell : ℕ → PointerIndicator → RecordCell)
    (bound : slot < capacity)
    (reads : ReadsBlocks capacity slot written read
      ((straddleIndicators bits cell).map (· (List.range capacity))))
    {x : ℕ} (small : x < 2 ^ bits)
    (encoded : ∀ i : Fin (pointerWidth bits),
      (match (pointerPositions bits)[i.val]? with
        | some (b, j) => read b j
        | none => false) = encodedPointer bits x i) :
    readPointer (straddleWidths bits) (fun d => written (cell slot d)) = x := by
  refine readDigits _ _ _ (by rw [straddleSum]; exact small) ?_
  intro indicator member
  obtain ⟨i, hit⟩ := List.mem_iff_getElem?.mp member
  have size := (List.getElem?_eq_some_iff.mp hit).choose
  rw [indicatorLength] at size
  let k : Fin (pointerWidth bits) := ⟨i, size⟩
  have value : encodedPointer bits x k = indicator.bit x := by
    obtain ⟨d, j, eq⟩ := cell_cover k
    have h := indicator_at d j
    rw [eq] at h
    have same := Option.some.inj (hit.symm.trans h)
    rw [← eq, encoded_cell, same]
    rfl
  rw [← flatten_digits] at hit
  obtain ⟨block, j, names, pos, segment, entry⟩ :=
    locate_entry _ _ 0 (indicator_lengths bits) hit
  rw [Nat.zero_add] at pos
  change (pointerPositions bits)[k.val]? = some (block, j) at pos
  have bit := encoded k
  rw [pos, value] at bit
  refine Eq.trans (Eq.symm ?_) bit
  let grid := fun group : List PointerIndicator =>
    (List.range capacity).flatMap fun s => group.map (cell s)
  have blocks : (straddleIndicators bits cell).map (· (List.range capacity)) =
      ((pointerIndicators (straddleWidths bits)).flatMap recordSpans).map grid := by
    simp only [straddleIndicators, List.map_flatMap, List.map_map]; rfl
  refine reads block j (width := names.length) (names := grid names)
    (List.getElem?_eq_some_iff.mp entry).choose ?_ ?_ ?_
  · rw [blocks, List.getElem?_map, segment, Option.map_some]
  · unfold grid
    rw [gridLength, List.length_range, Nat.mul_comm]
  · exact grid_entry (List.range capacity) names cell (List.getElem?_range bound) entry

private def slotRecord (read : RecordCell → Bool) (t a : ℕ)
    (family : Spec.StraddleFamily) (slot : ℕ) : Option StraddleRecord := do
  let pair ← family.port.pairs.find? fun pair => read (.flag family slot pair)
  if crossing : Bytecode.straddles pair.kind.width pair.offset = true then
    return {
      cycle := readPointer (straddleWidths t) fun digit => read (.cycle family slot digit)
      kind := pair.kind
      offset := pair.offset
      straddling := crossing
      baseWord := readPointer (straddleWidths a) fun digit =>
        read (.base family slot digit)
      oldLow := BitVec.ofFnLE fun bit : Fin 64 => read (.old family slot bit.val)
      oldHigh := BitVec.ofFnLE fun bit : Fin 64 => read (.old family slot (64 + bit.val))
      source := if family = .store then
        BitVec.ofFnLE fun bit : Fin 64 => read (.source slot bit.val)
        else 0 }
  else none

private theorem slot_eq (placement : PortPlacement geometry view) (data : bundle.Data)
    (written : RecordCell → Bool) (family : StraddleFamily)
    (d : Vertex (geometry.recordBits family) → Option StraddleRecord)
    (decoded : TableDecodes (pointerReads geometry family) (placement.tables data family) d)
    (slot : Vertex (geometry.recordBits family))
    (segments : vertexIndex slot < geometry.recordCapacity family →
      ReadsBlocks (2 ^ geometry.recordBits family) (vertexIndex slot) written
      (placement.segmentBit (fun j z => decide (view.cells data j z = 1)) family slot)
      (straddleCells geometry.logCycles geometry.logRamWords
        (2 ^ geometry.recordBits family) family.headerFamily)) :
    (if vertexIndex slot < geometry.recordCapacity family then
      slotRecord written geometry.logCycles geometry.logRamWords family.headerFamily
        (vertexIndex slot) else none) = (d slot).map StraddleRecord.committed := by
  by_cases physical : vertexIndex slot < geometry.recordCapacity family
  case neg =>
    rw [ite_eq_right physical]
    specialize decoded slot
    cases hit : d slot with
    | none => rfl
    | some r =>
      rw [hit] at decoded
      obtain ⟨i, _, unique⟩ := live_flag decoded
      have set := unique i
      have clear : (placement.tables data family slot).flag i = false := by
        simp only [PortPlacement.tables, PortPlacement.tablesOf,
          virtual_bit placement family slot _ (Nat.le_of_not_gt physical)]
      simp [clear] at set
  rw [ite_eq_left physical]
  specialize segments physical
  let read := placement.segmentBit (fun j z => decide (view.cells data j z = 1)) family slot
  let row := placement.tables data family slot
  let n := vertexIndex slot
  have bound : n < 2 ^ geometry.recordBits family := (finFunctionFinEquiv slot).isLt
  obtain ⟨old, source, flags, cycles, bases⟩ := family_reads (read := read) (written := written)
    family geometry.logCycles geometry.logRamWords (geometry.recordBits family) bound segments
  let flag := fun p => written (.flag family.headerFamily n p)
  have flag_read (p : StraddlePair) (hp : p ∈ family.pairs) :
      ∃ i, family.pair i = p ∧ row.flag i = flag p := by
    obtain ⟨i, rfl⟩ := List.mem_iff_get.mp hp
    exact ⟨i, rfl, flags i⟩
  have port : family.headerFamily.port = family := by cases family <;> rfl
  unfold slotRecord
  rw [port]
  specialize decoded slot
  cases h : d slot with
  | none =>
    rw [h] at decoded
    have absent : family.pairs.find? flag = none := by
      apply List.find?_eq_none.mpr
      intro p hp
      obtain ⟨i, _, same⟩ := flag_read p hp
      rw [← same, show row.flag i = false from decoded.1 i]
      simp
    rw [show vertexIndex slot = n from rfl]
    rw [absent]
    rfl
  | some r =>
    rw [h] at decoded
    change Decodes _ row r at decoded
    let p : StraddlePair := ⟨r.kind, r.offset⟩
    have found : family.pairs.find? flag = some p := by
      have marked (q) (hq : q ∈ family.pairs) : flag q = decide (q = p) := by
        obtain ⟨i, eq, same⟩ := flag_read q hq
        rw [← same, decoded.flag, eq]
      cases search : family.pairs.find? flag with
      | none =>
        have miss := List.find?_eq_none.mp search p decoded.listed
        simp [marked p decoded.listed] at miss
      | some q =>
        have hit := List.find?_some search
        rw [marked q (List.mem_of_find?_eq_some search)] at hit
        exact congrArg some (of_decide_eq_true hit)
    have cycle := pointer_value _ _ bound cycles decoded.cycleBound
      (fun i => congrFun decoded.cycle i)
    have base := pointer_value _ _ bound bases (Nat.lt_of_succ_lt decoded.baseBound)
      (fun i => congrFun decoded.base i)
    have low : (BitVec.ofFnLE fun i : Fin 64 =>
        written (.old family.headerFamily n i.val)) = r.oldLow := by
      refine Eq.trans ?_ decoded.oldLow
      change _ = BitVec.ofFnLE fun i : Fin 64 => read 0 (64 * (0 : Fin 2).val + i.val)
      simp only [Fin.val_zero, mul_zero, zero_add]
      exact congrArg BitVec.ofFnLE (funext fun i => (old i (by omega)).symm)
    have high : (BitVec.ofFnLE fun i : Fin 64 =>
        written (.old family.headerFamily n (64 + i.val))) = r.oldHigh := by
      refine Eq.trans ?_ decoded.oldHigh
      change _ = BitVec.ofFnLE fun i : Fin 64 => read 0 (64 * (1 : Fin 2).val + i.val)
      simp only [Fin.val_one, mul_one]
      exact congrArg BitVec.ofFnLE (funext fun i => (old (64 + i.val) (by omega)).symm)
    have src : (if family.headerFamily = .store then
        BitVec.ofFnLE fun i : Fin 64 => written (.source n i.val) else 0) =
        if r.kind.isStore then r.source else 0 := by
      simp only [live_kind decoded, show (family.headerFamily = .store) ↔ family = .store by
        cases family <;> decide, beq_iff_eq]
      split
      next store =>
        refine Eq.trans ?_ (decoded.source store)
        change _ = if family = .store then BitVec.ofFnLE (fun i : Fin 64 => read 1 i.val) else 0
        rw [ite_eq_left store]
        exact congrArg BitVec.ofFnLE (funext fun i => (source store i.val i.isLt).symm)
      rfl
    rw [show vertexIndex slot = n from rfl]
    rw [found]
    simp only [p, bind, Option.bind, r.straddling, ↓reduceDIte, pure, Option.map_some]
    rw [cycle, base, low, high, src]
    unfold StraddleRecord.committed
    split <;> rfl


private theorem no_slots (inst : Instance shape) (family : StraddleFamily)
    (absent : (PortGeometry.ofAdmitted inst.admitted).occupied family = false) :
    inst.header.familySlots family.headerFamily = 0 := by
  unfold PortGeometry.ofAdmitted at absent
  rw [(acceptedFields inst).1] at absent
  change (inst.header.familySlots family.headerFamily != 0) = false at absent
  simpa using absent

private theorem index_vertex {m j : ℕ} (hj : j < 2 ^ m) :
    vertexIndex (recordVertex m j) = j := by
  let i : Fin (2 ^ m) := ⟨j, hj⟩
  have eq : finFunctionFinEquiv.symm i = recordVertex m j := funext (vertex_test i)
  rw [← eq]
  change (finFunctionFinEquiv (finFunctionFinEquiv.symm i)).val = j
  rw [Equiv.apply_symm_apply]

private theorem flatten_occupied {α : Type} (g : PortGeometry)
    (f a : StraddleFamily → List α) (xs : List StraddleFamily)
    (yes : ∀ i, g.occupied i = true → f i = a i)
    (no : ∀ i, g.occupied i = false → f i = []) :
    xs.flatMap f = (xs.filter g.occupied).flatMap a := by
  induction xs with
  | nil => rfl
  | cons i xs ih =>
    cases h : g.occupied i
    · simp [h, no i h, ih]
    · simp [h, yes i h, ih]

end StraddlePlacement

end BinaryJoltQed.Piop.Composition.Configured
