import BinaryJoltQed.Piop.Composition.Proofs.Honest.Port.Rows
import BinaryJoltQed.Piop.Reduce.Ports.Proofs.PortTensor
import BinaryJoltQed.Piop.Composition.Proofs.Honest.Trace
import BinaryJoltQed.Spec.Proofs.Segments

/-!
# Straddle segments in the honest commitment

Each physical rank span fills its rectangle. The port reader returns zero for the
remaining slots in the logical domain.
-/

namespace BinaryJoltQed.Piop.Composition

open Interactive Protocol Spec Reduce.Ports
open private spanEnd from BinaryJoltQed.Spec.Proofs.Blocks
open private gridLength from BinaryJoltQed.Spec.Proofs.Segments

open private block_lengths from BinaryJoltQed.Piop.Composition.Proofs.Honest.Indicators
open private grid_entry cube_blocks from BinaryJoltQed.Piop.Composition.Proofs.Honest.Port.Rows

private def digits (bits : ℕ) (cell : ℕ → PointerIndicator → RecordCell) :=
  ((pointerIndicators (straddleWidths bits)).flatMap recordSpans).map fun group =>
    group.map fun d s => cell s d

/-- Each logical column names one cell per rank. -/
private def columns (t a : ℕ) (f : Spec.StraddleFamily) : List (List (ℕ → RecordCell)) :=
  [(List.range 128).map fun i s => RecordCell.old f s i] ++
  (if f = .store then [(List.range 64).map fun i s => RecordCell.source s i] else []) ++
  (f.port.pairs.map fun p => [fun s => RecordCell.flag f s p]) ++
  digits t (RecordCell.cycle f) ++ digits a (RecordCell.base f)

private def grid (cols : List (ℕ → RecordCell)) (rows : List ℕ) :=
  rows.flatMap fun s => cols.map fun c => c s

private theorem cell_grids (t a n : ℕ) (f : Spec.StraddleFamily) :
    straddleCells t a n f = (columns t a f).flatMap fun cols =>
      (recordSpans (List.range n)).map (fun rows => grid cols rows) := by
  have singleton (xs : List ℕ) (g : ℕ → RecordCell) :
      (xs.flatMap fun i => [g i]) = xs.map g := by induction xs <;> simp_all
  cases f <;>
    simp only [straddleCells, columns, digits, straddleIndicators, grid, List.flatMap_append,
      List.flatMap_map, List.flatMap_assoc, List.map_map, Function.comp_def, List.map_singleton, singleton,
      ↓reduceIte, reduceCtorEq, List.flatMap_cons, List.flatMap_nil]

private theorem column_widths (t a : ℕ) (f : Spec.StraddleFamily) :
    (columns t a f).map List.length = (straddleOffsets t a f).map (2 ^ ·) := by
  have widths (bits : ℕ) (cell : ℕ → PointerIndicator → RecordCell) :
      (digits bits cell).map List.length = (digitSegments 0 bits).map (2 ^ ·) := by
    simpa only [digits, List.map_map, Function.comp_def, List.length_map] using
      indicator_lengths bits
  cases f <;>
    simp [columns, straddleOffsets, widths, Reduce.Ports.StraddleFamily.flagCount,
      Straddle.Family.flagCount, Function.comp_def, List.map_const']

/-- Each rank span of the capacity fills its piece of every straddle segment exactly.
`crates/binary-jolt-arith/src/straddle/geometry.rs::Segment::pieces` -/
private theorem straddle_sizes (t ram : ℕ) (family : Spec.StraddleFamily) (capacity : ℕ) :
    (straddleCells t ram capacity family).map List.length =
      (straddleSegments t ram family capacity).map (2 ^ ·) := by
  unfold straddleSegments
  rw [cell_grids, List.map_flatMap, List.map_flatMap]
  have sizes := block_lengths (List.range capacity)
  rw [List.length_range] at sizes
  let areas := fun w : ℕ => ((recordSpans (List.range capacity)).map List.length).map (· * w)
  refine Eq.trans (b := ((columns t ram family).map List.length).flatMap areas) ?_ ?_
  · rw [List.flatMap_map]
    apply List.flatMap_congr
    intro cols _
    simp only [areas, List.map_map, Function.comp_def, grid, gridLength]
  · rw [column_widths, List.flatMap_map]
    apply List.flatMap_congr
    intro e _
    simp only [areas, sizes, List.map_map, Function.comp_def, pow_add]

variable {shape : Shape} {inst : Instance shape} {geometry : PortGeometry}

/-- The named blocks of one family, whether the header reserves slots or omits it. -/
private noncomputable def familyBlocks (inst : Instance shape) (family : Spec.StraddleFamily) :=
  straddleCells shape.logT shape.logKRam.toNat (inst.header.familySlots family) family

/-- The area of each family's named block is the corresponding power of two. -/
private theorem family_sizes (inst : Instance shape) (family : Spec.StraddleFamily) :
    (familyBlocks inst family).map List.length = (inst.header.straddlePrefix family).map (2 ^ ·) := by
  unfold familyBlocks Header.straddlePrefix
  exact straddle_sizes _ _ _ _

/-- The occupied families have the header's capacities, rounded up to a power of two by the
record bits, and absent families have no segments.
`crates/binary-jolt-arith/src/family/capacity/table.rs::RecordTable::log_records` -/
private theorem family_geometry (selected : geometry = PortGeometry.ofAdmitted inst.admitted)
    (family : Reduce.Ports.StraddleFamily) :
    geometry.logRamWords = shape.logKRam.toNat ∧
    segmentSizes geometry family = inst.header.straddlePrefix family.headerFamily ∧
    (geometry.occupied family = true →
      inst.header.familySlots family.headerFamily ≤ 2 ^ geometry.recordBits family) := by
  subst geometry
  have sizes (n : ℕ) : (if (n != 0) = true then n else 0) = n := by
    cases n <;> simp
  unfold segmentSizes PortGeometry.recordBits PortGeometry.shape PortGeometry.recordExponent
    PortGeometry.ofAdmitted
  rw [(acceptedFields inst).1]
  refine ⟨rfl, ?_, fun _ => Nat.le_pow_clog (by decide) _⟩
  simp only [sizes, Header.straddlePrefix]

/-- Selecting a local segment after a prefix gives the same block in the concatenation. -/
private theorem prefixed_entry {α : Type} (before localBlocks after : List α)
    {i : ℕ} {value : α} (found : localBlocks[i]? = some value) :
    (before ++ localBlocks ++ after)[before.length + i]? = some value := by
  have bound := (List.getElem?_eq_some_iff.mp found).choose
  rw [List.getElem?_append_left (by simp [bound]), List.getElem?_append_right (by omega),
    Nat.add_sub_cancel_left]
  exact found

/-- Load segments come first. A store segment skips exactly the load rectangles. -/
private theorem family_entry (selected : geometry = PortGeometry.ofAdmitted inst.admitted)
    (family : Reduce.Ports.StraddleFamily) {segment : ℕ} {names : List RecordCell}
    (found : (familyBlocks inst family.headerFamily)[segment]? = some names) :
    let first := if family = .store then (segmentSizes geometry .load).length else 0
    (blocks inst)[first + segment]? = some names ∧
    ((shape.placement.rects.map Rect.logCells).map (2 ^ ·))[first + segment]? =
      some names.length := by
  have mapped : ((inst.header.straddlePrefix family.headerFamily).map (2 ^ ·))[segment]? =
      some names.length := by
    rw [← family_sizes, List.getElem?_map, found]
    rfl
  let rest := shape.placement.integer.toList.flatMap fun layout =>
    integerCells shape.logT layout (inst.integerRanks.map Prod.fst)
  let exps := shape.placement.integer.toList.flatMap (integerSegments shape.logT)
  have shift : (segmentSizes geometry .load).length = (familyBlocks inst .load).length := by
    have count := congrArg List.length (family_sizes inst .load)
    rw [(family_geometry selected .load).2.1]
    simpa only [List.length_map, Reduce.Ports.StraddleFamily.load,
      Reduce.Ports.StraddleFamily.headerFamily] using count.symm
  rw [(shapeLayout inst).2.2.2.1]
  simp only [blocks, Placement.segments, Spec.StraddleFamily.all, List.flatMap_cons,
    List.flatMap_nil, List.append_nil]
  let first := if family = .store then (segmentSizes geometry .load).length else 0
  change (familyBlocks inst .load ++ familyBlocks inst .store ++ rest)[first + segment]? =
           some names ∧
         ((inst.header.straddlePrefix .load ++ inst.header.straddlePrefix .store ++
           exps).map (2 ^ ·))[first + segment]? = some names.length
  unfold first
  simp only [List.map_append]
  cases family with
  | load =>
    simp only [Reduce.Ports.StraddleFamily.headerFamily] at found mapped
    simp only [ite_eq_right (by decide : Reduce.Ports.StraddleFamily.load ≠ .store),
      Nat.zero_add, List.append_assoc]
    exact ⟨by rw [List.getElem?_append_left (List.getElem?_eq_some_iff.mp found).choose]; exact found,
      by rw [List.getElem?_append_left (List.getElem?_eq_some_iff.mp mapped).choose]; exact mapped⟩
  | store =>
    simp only [Reduce.Ports.StraddleFamily.headerFamily] at found mapped
    simp only [↓reduceIte]
    constructor
    · rw [shift]
      exact prefixed_entry _ _ _ found
    · rw [(family_geometry selected .load).2.1]
      simpa only [List.length_map, Reduce.Ports.StraddleFamily.load,
        Reduce.Ports.StraddleFamily.headerFamily] using prefixed_entry
        ((inst.header.straddlePrefix .load).map (2 ^ ·)) _ (exps.map (2 ^ ·)) mapped

private theorem family_capacity (selected : geometry = PortGeometry.ofAdmitted inst.admitted)
    (f : Reduce.Ports.StraddleFamily) :
    geometry.recordCapacity f = inst.header.familySlots f.headerFamily := by
  rw [selected, PortGeometry.ofAdmitted, (acceptedFields inst).1]

/-- Translate a logical cell to the physical piece containing its rank. If there is no
piece, the cell belongs to a rank beyond the reservation.
`crates/binary-jolt-arith/src/straddle/geometry.rs::Segment::pieces` -/
private theorem segment_piece (selected : geometry = PortGeometry.ofAdmitted inst.admitted)
    (f : Reduce.Ports.StraddleFamily) {slot segment index width : ℕ}
    {names : List RecordCell} {name : RecordCell}
    (block : (straddleCells geometry.logCycles geometry.logRamWords
      (2 ^ geometry.recordBits f) f.headerFamily)[segment]? = some names)
    (length : names.length = width * 2 ^ geometry.recordBits f)
    (entry : names[index + width * slot]? = some name) :
    match segmentAddress geometry f slot segment index with
    | none => width * geometry.recordCapacity f ≤ index + width * slot ∧
        ∃ cols ∈ columns geometry.logCycles geometry.logRamWords f.headerFamily,
          ∃ c ∈ cols, ∃ rank ≥ geometry.recordCapacity f, c rank = name
    | some p => ∃ cells, (familyBlocks inst f.headerFamily)[p.1]? = some cells ∧
        cells[p.2]? = some name := by
  let H := 2 ^ geometry.recordBits f
  let n := geometry.recordCapacity f
  let allCols := columns geometry.logCycles geometry.logRamWords f.headerFamily
  have logical : straddleCells geometry.logCycles geometry.logRamWords H f.headerFamily =
      allCols.map (fun cols => grid cols (List.range H)) := by
    rw [cell_grids]
    have eq := cube_blocks (allCols.map grid) (geometry.recordBits f)
    rw [List.flatMap_map, List.map_map] at eq
    exact eq
  rw [logical, List.getElem?_map] at block
  obtain ⟨cols, atCols, rfl⟩ := Option.map_eq_some_iff.mp block
  have lengths := congrArg (fun xs : List ℕ => xs[segment]?)
    (column_widths geometry.logCycles geometry.logRamWords f.headerFamily)
  unfold allCols at atCols
  simp only [List.getElem?_map, atCols, Option.map_some] at lengths
  obtain ⟨e, offset, size⟩ := Option.map_eq_some_iff.mp lengths.symm
  have same : cols.length = width := by
    rw [grid, gridLength, List.length_range, mul_comm] at length
    exact Nat.eq_of_mul_eq_mul_right (Nat.two_pow_pos _) length
  have w : 2 ^ e = width := size.trans same
  let bit := index + width * slot
  let rank := bit / width
  have pos : 0 < width := w ▸ Nat.two_pow_pos e
  have hr : rank < H := (Nat.div_lt_iff_lt_mul pos).mpr (by
    have lt := (List.getElem?_eq_some_iff.mp entry).choose
    rw [length, mul_comm width (2 ^ _)] at lt
    exact lt)
  have localIndex : bit % width < cols.length := by rw [same]; exact Nat.mod_lt bit pos
  have col := List.getElem?_eq_getElem localIndex
  let c := cols[bit % width]
  have hit : c rank = name := by
    have atBit := grid_entry (List.range H) cols (fun s c => c s)
      (List.getElem?_range hr) col
    rw [same, Nat.mod_add_div] at atBit
    exact Option.some.inj (atBit.symm.trans entry)
  have address := segment_address f (rank := slot) (index := index) offset
  rw [w] at address
  cases addr : segmentAddress geometry f slot segment index with
  | none =>
    simp only [addr] at address
    exact ⟨address, cols, List.mem_iff_getElem?.mpr ⟨_, atCols⟩, c,
      List.getElem_mem _, rank, (Nat.le_div_iff_mul_le pos).mpr (by rwa [mul_comm]), hit⟩
  | some p =>
    simp only [addr] at address
    obtain ⟨k, j, found, piece, location, lo, hi⟩ := address
    let start := boundary n (k + 1)
    have low : start ≤ rank := (Nat.le_div_iff_mul_le pos).mpr (by rw [mul_comm]; exact lo)
    have high : rank < start + 2 ^ k := (Nat.div_lt_iff_lt_mul pos).mpr (by rw [mul_comm]; exact hi)
    have last : start + 2 ^ k ≤ n := spanEnd (List.mem_iff_getElem?.mpr ⟨_, found⟩)
    let span := ((List.range n).drop start).take (2 ^ k)
    have spanHit : (recordSpans (List.range n))[j]? = some span := by
      unfold recordSpans
      rw [List.length_range, List.getElem?_map, found]
      rfl
    refine ⟨grid cols span, ?_, ?_⟩
    · have time : geometry.logCycles = shape.logT := by rw [selected]; rfl
      have place := grid_entry allCols (recordSpans (List.range n)) grid atCols spanHit
      rw [mul_comm, add_comm, show (recordSpans (List.range n)).length =
        (dyadicSpans n).length by simp [recordSpans]] at place
      rw [familyBlocks, ← family_capacity selected, ← time, ← (family_geometry selected f).1,
        cell_grids, piece]
      exact place
    · have onSpan : span[rank - start]? = some rank := by
        unfold span
        rw [List.getElem?_take, ite_eq_left (by omega),
          List.getElem?_drop, Nat.add_sub_of_le low, List.getElem?_range (by omega)]
      have atBit := grid_entry span cols (fun s c => c s) onSpan col
      rw [same, Nat.mul_sub, ← Nat.add_sub_assoc (Nat.mul_le_mul_left _ low),
        Nat.mod_add_div] at atBit
      rw [location, ← hit]
      exact atBit

private theorem virtual_name (inst : Instance shape) (straddles : List Rv64i.StraddleRecord)
    (integer : List Constraints.Run.MRecord)
    (fits : ∀ fam, (straddles.filter fun r => r.family = fam).length ≤
      inst.witnessGeometry.straddleCapacity fam)
    (t a : ℕ) (f : Spec.StraddleFamily) {cols : List (ℕ → RecordCell)}
    (group : cols ∈ columns t a f) {c : ℕ → RecordCell} (member : c ∈ cols)
    {rank : ℕ} (past : inst.header.familySlots f ≤ rank) :
    inst.recordBit straddles integer (c rank) = false := by
  have empty : (straddles.filter fun r => headerFamily r.family = f)[rank]? = none := by
    apply List.getElem?_eq_none
    apply le_trans _ past
    cases f
    · have eq : (fun r : Rv64i.StraddleRecord => decide (headerFamily r.family = .load)) =
          (fun r => decide (r.family = .load)) := by funext r; cases r.family <;> rfl
      rw [eq]; exact fits .load
    · have eq : (fun r : Rv64i.StraddleRecord => decide (headerFamily r.family = .store)) =
          (fun r => decide (r.family = .store)) := by funext r; cases r.family <;> rfl
      rw [eq]; exact fits .store
  simp only [columns, digits, List.mem_append, List.mem_singleton, List.mem_map] at group
  rcases group with (((rfl | src) | ⟨p, _, rfl⟩) | ⟨ds, _, rfl⟩) | ⟨ds, _, rfl⟩
  · obtain ⟨i, _, rfl⟩ := List.mem_map.mp member
    simp [Instance.recordBit, empty]
  · split at src
    · subst f
      obtain rfl := List.mem_singleton.mp src
      obtain ⟨i, _, rfl⟩ := List.mem_map.mp member
      simp [Instance.recordBit, empty]
    · contradiction
  · obtain rfl := List.mem_singleton.mp member
    simp [Instance.recordBit, empty]
  all_goals
    obtain ⟨d, _, rfl⟩ := List.mem_map.mp member
    simp [Instance.recordBit, empty]

variable {bundle : OracleBundle} {admitted : Verifier.Admitted}
  {view : Reduce.Cycles.TableView admitted bundle}

/-- The port reader recovers the bit at a logical slot. When the records fit the declared
capacity, both the reader and the honest encoding give zero on the virtual suffix.
`crates/binary-jolt-arith/src/straddle/geometry.rs::Segment::pieces`,
`crates/binary-jolt-arith/src/family/capacity/table.rs::RecordTable::virtual_suffix` -/
theorem straddle_segment (placement : PortPlacement geometry view)
    (selected : geometry = PortGeometry.ofAdmitted inst.admitted)
    (time : admitted.logT = shape.logT)
    (size : view.logCommittedSheets = shape.placement.logSheets)
    (rectangles : placement.configured.placement.rects = shape.placement.rects)
    (data : bundle.Data) (table : Fin (2 ^ shape.logT) → Fin 256 → Bool)
    (straddles : List Rv64i.StraddleRecord) (integer : List Constraints.Run.MRecord)
    (fits : ∀ fam, (straddles.filter fun r => r.family = fam).length ≤
      inst.witnessGeometry.straddleCapacity fam)
    (reads : ∀ j z, view.cells data j z =
      if cell (shape := shape) (inst.placeRecords table straddles integer) j.val z.val then 1 else 0)
    (family : Reduce.Ports.StraddleFamily) (occupied : geometry.occupied family = true)
    (slot : Vertex (geometry.recordBits family)) (segment index : ℕ)
    {width : ℕ} {names : List RecordCell} {name : RecordCell}
    (block : (straddleCells geometry.logCycles geometry.logRamWords
      (2 ^ geometry.recordBits family) family.headerFamily)[segment]? = some names)
    (length : names.length = width * 2 ^ geometry.recordBits family)
    (entry : names[index + width * vertexIndex slot]? = some name) :
    placement.segmentBit (fun j z => decide (view.cells data j z = 1)) family slot segment index =
      inst.recordBit straddles integer name := by
  have pieces :
      match segmentAddress geometry family (vertexIndex slot) segment index with
      | none => inst.recordBit straddles integer name = false
      | some p => ∃ cells, (familyBlocks inst family.headerFamily)[p.1]? = some cells ∧
          cells[p.2]? = some name := by
    have mapped := segment_piece selected family (slot := vertexIndex slot) (index := index)
      block length entry
    cases h : segmentAddress geometry family (vertexIndex slot) segment index with
    | some p => rw [h] at mapped; exact mapped
    | none =>
      simp only [h] at mapped
      obtain ⟨_, cols, group, c, member, rank, past, rfl⟩ := mapped
      rw [family_capacity selected] at past
      exact virtual_name inst straddles integer fits _ _ _ group member past
  cases address : segmentAddress geometry family (vertexIndex slot) segment index with
  | none =>
    simp only [address] at pieces
    simp only [PortPlacement.segmentBit, address, Option.bind_none]
    exact pieces.symm
  | some p =>
    obtain ⟨piece, position⟩ := p
    simp only [address] at pieces
    obtain ⟨cells, found, hit⟩ := pieces
    obtain ⟨location, area⟩ := family_entry selected family found
    simp only [List.getElem?_map] at area
    obtain ⟨_, exponent, _⟩ := Option.map_eq_some_iff.mp area
    obtain ⟨rect, placed, _⟩ := Option.map_eq_some_iff.mp exponent
    exact placed_segment placement time size rectangles data table straddles integer reads
      family occupied slot segment index address ⟨placed, location⟩ hit

end BinaryJoltQed.Piop.Composition
