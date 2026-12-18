import BinaryJoltQed.Piop.Composition.Proofs.Honest.Indicators
import BinaryJoltQed.Spec.Proofs.Straddle

/-!
# Honest port rows

Each family reserves the same number of slots in every segment. A live slot reads the
two old words, flags and both pointers of one crossing. Unused slots have no flags or
pointer indicators.
-/

namespace BinaryJoltQed.Piop.Composition

open Interactive Rv64i Reduce.Ports
open Spec hiding StraddleFamily
open private gridLength from BinaryJoltQed.Spec.Proofs.Segments
open private crossingFlag from BinaryJoltQed.Spec.Proofs.Straddle

/-- In a rectangular enumeration the column varies faster than the row. -/
private theorem grid_entry {α β γ : Type} (rows : List α) (cols : List β) (f : α → β → γ)
    {i j : ℕ} {x : α} {y : β} (row : rows[i]? = some x) (col : cols[j]? = some y) :
    (rows.flatMap fun a => cols.map (f a))[j + cols.length * i]? = some (f x y) := by
  induction rows generalizing i with
  | nil => simp at row
  | cons a rest ih =>
    rw [List.flatMap_cons]
    cases i with
    | zero =>
      have bound := (List.getElem?_eq_some_iff.mp col).choose
      simp only [List.getElem?_cons_zero, Option.some.injEq] at row
      subst x
      rw [Nat.mul_zero, Nat.add_zero, List.getElem?_append_left (by simpa using bound),
        List.getElem?_map, col, Option.map_some]
    | succ i =>
      rw [Nat.mul_succ, ← Nat.add_assoc, List.getElem?_append_right (by rw [List.length_map]; omega),
        List.length_map, Nat.add_sub_cancel]
      exact ih row

/-- The local reader evaluates a named bit at its slot in each segment. -/
private def ReadsBlocks (capacity slot : ℕ) (written : RecordCell → Bool)
    (read : ℕ → ℕ → Bool) (blocks : List (List RecordCell)) : Prop :=
  ∀ segment index {width : ℕ} {names : List RecordCell} {name : RecordCell},
    index < width → blocks[segment]? = some names → names.length = width * capacity →
    names[index + width * slot]? = some name → read segment index = written name

variable {capacity slot : ℕ} {written : RecordCell → Bool} {read : ℕ → ℕ → Bool}

/-- A suffix starts immediately after the last segment of the preceding group. -/
private theorem split_blocks {xs ys : List (List RecordCell)}
    (reads : ReadsBlocks capacity slot written read (xs ++ ys)) :
    ReadsBlocks capacity slot written read xs ∧
      ReadsBlocks capacity slot written (fun n => read (xs.length + n)) ys := by
  constructor
  · intro n i w names name inside block size entry
    refine reads n i inside ?_ size entry
    rw [List.getElem?_append_left (List.getElem?_eq_some_iff.mp block).choose, block]
  · intro n i w names name inside block size entry
    refine reads (xs.length + n) i inside ?_ size entry
    rw [List.getElem?_append_right (Nat.le_add_right _ _), Nat.add_sub_cancel_left, block]

/-- The stored pointer blocks read exactly the committed nonzero indicators. -/
private theorem pointer_read (bits : ℕ) (cell : ℕ → PointerIndicator → RecordCell)
    (bound : slot < capacity)
    (reads : ReadsBlocks capacity slot written read
      ((Spec.straddleIndicators bits cell).map (· (List.range capacity))))
    (i : Fin (pointerWidth bits)) :
    ∃ (block localIndex : ℕ) (indicator : PointerIndicator),
      (pointerPositions bits)[i.val]? = some (block, localIndex) ∧
      read block localIndex = written (cell slot indicator) ∧
      ∀ x, indicator.bit x = encodedPointer bits x i := by
  obtain ⟨block, j, names, indicator, position, segment, entry, encoded⟩ :=
    pointer_position bits i
  let grid := fun group : List PointerIndicator =>
    (List.range capacity).flatMap fun s => group.map (cell s)
  have blocks : (Spec.straddleIndicators bits cell).map (· (List.range capacity)) =
      ((Spec.pointerIndicators (Spec.straddleWidths bits)).flatMap Spec.recordSpans).map grid := by
    simp only [Spec.straddleIndicators, List.map_flatMap, List.map_map]; rfl
  refine ⟨block, j, indicator, position, ?_, encoded⟩
  refine reads block j (width := names.length) (names := grid names)
    (List.getElem?_eq_some_iff.mp entry).choose ?_ ?_ ?_
  · rw [blocks, List.getElem?_map, segment, Option.map_some]
  · unfold grid
    rw [gridLength, List.length_range, Nat.mul_comm]
  · exact grid_entry (List.range capacity) names cell (List.getElem?_range bound) entry

/-- A bit of either word uses its offset in the shared rectangle. -/
private theorem word_read (n : ℕ) (cell : ℕ → ℕ → RecordCell) (bound : slot < capacity)
    (reads : ReadsBlocks capacity slot written read
      [(List.range capacity).flatMap fun s => (List.range n).map (cell s)])
    (i : ℕ) (inside : i < n) : read 0 i = written (cell slot i) := by
  refine reads 0 i (width := n) (names :=
    (List.range capacity).flatMap fun s => (List.range n).map (cell s)) inside rfl ?_ ?_
  · rw [gridLength, List.length_range, List.length_range, Nat.mul_comm]
  · simpa only [List.length_range] using grid_entry (List.range capacity) (List.range n)
      cell (List.getElem?_range bound) (List.getElem?_range inside)

/-- The logical cube has a single span, regardless of the physical reservation. -/
private theorem cube_span (m : ℕ) :
    recordSpans (List.range (2 ^ m)) = [List.range (2 ^ m)] := by
  have empty : (List.range m).filter (2 ^ m : ℕ).testBit = [] := by
    apply List.filter_eq_nil_iff.mpr
    intro i hi
    simp [(List.mem_range.mp hi).ne']
  have lt : 2 ^ m < (2 : ℕ) ^ (m + 1) := Nat.pow_lt_pow_right (by decide) (by omega)
  simp [recordSpans, dyadicSpans, Nat.size_pow, List.range_succ (n := m), empty,
    Nat.div_eq_of_lt lt]

private theorem cube_blocks (xs : List (List ℕ → List RecordCell)) (m : ℕ) :
    (xs.flatMap fun f => (recordSpans (List.range (2 ^ m))).map f) =
      xs.map (· (List.range (2 ^ m))) := by
  rw [cube_span]
  induction xs <;> simp_all

/-- Split the segment list at the flag, cycle and base offsets used by the port reader.
`crates/binary-jolt-arith/src/straddle/geometry.rs::Segment::pieces` -/
private theorem family_reads (family : StraddleFamily) (t a m : ℕ) (bound : slot < 2 ^ m)
    (reads : ReadsBlocks (2 ^ m) slot written read
      (Spec.straddleCells t a (2 ^ m) family.headerFamily)) :
    let first := if family = .store then 2 else 1
    let cycles := first + family.flagCount
    let bases := cycles + (Spec.digitSegments 0 t).length
    let slots := List.range (2 ^ m)
    (∀ i < 128, read 0 i = written (.old family.headerFamily slot i)) ∧
    (family = .store → ∀ i < 64, read 1 i = written (.source slot i)) ∧
    (∀ f : Fin family.flagCount, read (first + f.val) 0 =
      written (.flag family.headerFamily slot (family.pair f))) ∧
    ReadsBlocks (2 ^ m) slot written (fun n => read (cycles + n))
      ((Spec.straddleIndicators t (RecordCell.cycle family.headerFamily)).map (· slots)) ∧
    ReadsBlocks (2 ^ m) slot written (fun n => read (bases + n))
      ((Spec.straddleIndicators a (RecordCell.base family.headerFamily)).map (· slots)) := by
  intro first cycles bases slots
  have port : family.headerFamily.port = family := by cases family <;> rfl
  simp only [Spec.straddleCells, cube_blocks, List.map_append, List.map_singleton,
    port, List.map_map, Function.comp_def] at reads
  obtain ⟨beforeBase, baseRead⟩ := split_blocks reads
  obtain ⟨beforeCycle, cycleRead⟩ := split_blocks beforeBase
  obtain ⟨words, flagRead⟩ := split_blocks beforeCycle
  obtain ⟨old, source⟩ := split_blocks words
  have start : 1 + (if family.headerFamily = Spec.StraddleFamily.store then 1 else 0) =
      first := by cases family <;> rfl
  have digits : (straddleIndicators t (RecordCell.cycle family.headerFamily)).length =
      (digitSegments 0 t).length := by
    have len := congrArg List.length (indicator_lengths t)
    simp only [List.length_map] at len
    simpa only [straddleIndicators, List.length_flatMap, List.length_map] using len
  have sourceLength {α : Type} (x : α) :
      (if family.headerFamily = Spec.StraddleFamily.store then [x] else []).length =
        (if family.headerFamily = Spec.StraddleFamily.store then 1 else 0) := by split <;> rfl
  simp only [List.length_append, List.length_map, List.length_singleton, sourceLength,
    start, digits] at flagRead cycleRead baseRead
  refine ⟨word_read _ _ bound old, ?_, ?_, cycleRead, baseRead⟩
  · intro store
    have eq : family.headerFamily = .store := by rw [store]; rfl
    simp only [eq, ↓reduceIte, List.map_singleton] at source
    exact word_read 64 RecordCell.source bound source
  · intro f
    refine flagRead f.val 0 (width := 1) (names := slots.map fun s =>
      .flag family.headerFamily s (family.pair f)) (by decide) ?_ ?_ ?_
    · rw [List.getElem?_map, List.getElem?_eq_getElem f.isLt]
      rfl
    · simp [slots]
    · simp [slots, List.getElem?_range bound]

variable {shape : Spec.Shape} {bundle : OracleBundle} {admitted : Verifier.Admitted}
  {view : Reduce.Cycles.TableView admitted bundle} {geometry : PortGeometry}

-- The table projects five dependent fields through the shared placement and family indices.
set_option maxHeartbeats 600000 in
/-- The physical port table decodes the family's records and leaves all remaining slots inactive. -/
theorem port_rows_decode (inst : Spec.Instance shape) (placement : PortPlacement geometry view)
    (data : bundle.Data) (straddles : List StraddleRecord) (integer : List Constraints.Run.MRecord)
    (family : StraddleFamily)
    (bounds : ∀ r ∈ straddles, r.cycle < 2 ^ geometry.logCycles ∧
      r.baseWord + 1 < 2 ^ geometry.logRamWords)
    (segments : ∀ (slot : Vertex (geometry.recordBits family)) (segment index : ℕ)
        {width : ℕ} {names : List RecordCell} {name : RecordCell},
      (Spec.straddleCells geometry.logCycles geometry.logRamWords (2 ^ geometry.recordBits family)
        family.headerFamily)[segment]? = some names →
      names.length = width * 2 ^ geometry.recordBits family →
      names[index + width * vertexIndex slot]? = some name →
      placement.segmentBit (fun j z => decide (view.cells data j z = 1)) family slot segment index =
        inst.recordBit straddles integer name) :
    TableDecodes (pointerReads geometry family) (placement.tables data family)
      (fun slot =>
        (straddles.filter fun r => Spec.headerFamily r.family = family.headerFamily)[vertexIndex slot]?) := by
  intro slot
  let read := placement.segmentBit (fun j z => decide (view.cells data j z = 1)) family slot
  let written := inst.recordBit straddles integer
  let row := placement.tables data family slot
  let entry :=
    (straddles.filter fun r => Spec.headerFamily r.family = family.headerFamily)[vertexIndex slot]?
  have bound : vertexIndex slot < 2 ^ geometry.recordBits family := (finFunctionFinEquiv slot).isLt
  obtain ⟨old, source, flags, cycles, bases⟩ := family_reads (read := read) (written := written)
    family geometry.logCycles geometry.logRamWords (geometry.recordBits family) bound
    (fun n i _ _ _ _ => segments slot n i)
  have cycle (i : Fin (pointerWidth geometry.logCycles)) :
      row.cycleAux i = entry.any fun r => encodedPointer geometry.logCycles r.cycle i := by
    obtain ⟨block, j, ind, found, bit, encoded⟩ := pointer_read geometry.logCycles
      (RecordCell.cycle family.headerFamily) bound cycles i
    simp only [row, PortPlacement.tables, PortPlacement.tablesOf, found]
    refine bit.trans ?_
    simp only [written, Spec.Instance.recordBit, encoded, entry]
  have base (i : Fin (pointerWidth geometry.logRamWords)) :
      row.baseAux i = entry.any fun r => encodedPointer geometry.logRamWords r.baseWord i := by
    obtain ⟨block, j, ind, found, bit, encoded⟩ := pointer_read geometry.logRamWords
      (RecordCell.base family.headerFamily) bound bases i
    simp only [row, PortPlacement.tables, PortPlacement.tablesOf, found]
    refine bit.trans ?_
    simp only [written, Spec.Instance.recordBit, encoded, entry]
  have flag (f : Fin family.flagCount) :
      row.flag f = entry.any fun r => decide (family.pair f = ⟨r.kind, r.offset⟩) := by
    refine (flags f).trans ?_
    change (entry.any fun r => decide (r.kind = (family.pair f).kind ∧
      r.offset = (family.pair f).offset)) = _
    cases entry with
    | none => rfl
    | some r =>
      simp only [Option.any_some]
      cases family.pair f
      simp [eq_comm]
  change match entry with
    | none => (∀ f, row.flag f = false) ∧ (∀ i, row.cycleAux i = false) ∧
        ∀ i, row.baseAux i = false
    | some r => Decodes (pointerReads geometry family) row r
  cases found : entry with
  | none =>
    exact ⟨fun f => by rw [flag, found]; rfl, fun i => by rw [cycle, found]; rfl,
      fun i => by rw [base, found]; rfl⟩
  | some r =>
    have hit : r ∈ straddles.filter (fun x => Spec.headerFamily x.family = family.headerFamily) :=
      List.mem_iff_getElem?.mpr ⟨vertexIndex slot, found⟩
    have member := List.mem_filter.mp hit
    have belongs := of_decide_eq_true member.2
    obtain ⟨time, size⟩ := bounds r member.1
    have listed := crossingFlag r
    rw [belongs, show family.headerFamily.port = family by cases family <;> rfl] at listed
    have pair (i : ℕ) (hi : i < 128) : read 0 i =
        if i < 64 then r.oldLow.getLsbD i else r.oldHigh.getLsbD (i - 64) := by
      refine (old i hi).trans ?_
      change (entry.any fun x => x.oldPair.getLsbD i) = _
      simp only [found, Option.any_some]
      exact BitVec.getLsbD_append (x := r.oldHigh) (y := r.oldLow)
    refine ⟨listed, fun f => ?_, time, size, funext fun i => ?_, funext fun i => ?_, ?_, ?_, ?_⟩
    · rw [flag, found]; rfl
    · rw [cycle, found]; rfl
    · rw [base, found]; rfl
    · change (BitVec.ofFnLE fun i : Fin 64 => read 0 (64 * (0 : Fin 2).val + i.val)) = r.oldLow
      apply BitVec.eq_of_getLsbD_eq
      intro i hi
      simp only [Fin.val_zero, mul_zero, zero_add, BitVec.getLsbD_ofFnLE, hi, ↓reduceDIte,
        pair i (by omega), ↓reduceIte]
    · change (BitVec.ofFnLE fun i : Fin 64 => read 0 (64 * (1 : Fin 2).val + i.val)) = r.oldHigh
      apply BitVec.eq_of_getLsbD_eq
      intro i hi
      simp only [Fin.val_one, mul_one, BitVec.getLsbD_ofFnLE, hi, ↓reduceDIte,
        pair (64 + i) (by omega), show ¬64 + i < 64 by omega, ↓reduceIte, Nat.add_sub_cancel_left]
    · intro store
      change (if family = .store then BitVec.ofFnLE (fun i : Fin 64 => read 1 i.val)
        else 0) = r.source
      rw [ite_eq_left store]
      apply BitVec.eq_of_getLsbD_eq
      intro i hi
      simp only [BitVec.getLsbD_ofFnLE, hi, ↓reduceDIte, source store i hi]
      have stored : (straddles.filter fun x => Spec.headerFamily x.family = .store)[vertexIndex slot]? =
          some r := by
        have fam : family.headerFamily = .store := by rw [store]; rfl
        unfold entry at found
        rw [fam] at found
        exact found
      simp only [written, Spec.Instance.recordBit, stored, Option.any_some]

end BinaryJoltQed.Piop.Composition
