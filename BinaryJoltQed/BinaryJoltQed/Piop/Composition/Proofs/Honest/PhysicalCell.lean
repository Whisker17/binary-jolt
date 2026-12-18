import BinaryJoltQed.Piop.Composition.Proofs.Pointer

/-!
# The advice reader and the tensor coordinates

The packed reader splits a row into a sheet and a cycle. The tensor reader
folds the same sheet into the high bits of its column.
-/

namespace BinaryJoltQed.Piop.Composition

open Interactive Integer Integer.Records
open Integer.Bridge (BridgeView committedTable)
open private contains covered_span unpack_cell from
  BinaryJoltQed.Piop.Integer.Records.Proofs.Witness.Packing
open private column_bound from BinaryJoltQed.Piop.Composition.Proofs.Pointer

variable {bundle : OracleBundle} {view : BridgeView bundle}

/-- A valid pair of coordinates selects exactly one summand of the tensor read. -/
private theorem cell_value {admitted : Verifier.Admitted}
    (table : Reduce.Cycles.TableView admitted bundle) (data : bundle.Data)
    (cycle : Fin (2 ^ admitted.logT)) (column : Fin (256 * 2 ^ table.logCommittedSheets)) :
    cellAt table data (some (cycle.val, column.val)) = table.cells data cycle column := by
  rw [cellAt, Fintype.sum_eq_single cycle]
  · rw [Fintype.sum_eq_single column]
    · exact ite_eq_left rfl
    · intro other different
      exact ite_eq_right fun h => different (Fin.ext (congrArg Prod.snd (Option.some.inj h)).symm)
  · intro other different
    apply Finset.sum_eq_zero
    intro z _
    exact ite_eq_right fun h => different (Fin.ext (congrArg Prod.fst (Option.some.inj h)).symm)

/-- Both readers search the span list in the same order and use the first hit. -/
private theorem locate_advice (rects : List (RecordSpan × Spec.Rect)) (logT rank index : ℕ) :
    packedCell (rects.map fun (s, r) =>
      ⟨s.first, s.logRecords, s.offset, s.logWidth, ⟨r.column, r.row, r.logColumns⟩⟩)
      logT rank index =
    (rects.find? fun (s, _) => decide (s.first ≤ rank ∧ rank < s.first + 2 ^ s.logRecords ∧
      s.offset ≤ index ∧ index < s.offset + 2 ^ s.logWidth)).map fun (s, r) =>
        (⟨r.column, r.row, r.logColumns⟩ : MRectangle).cell logT
          ((rank - s.first) * 2 ^ s.logWidth + (index - s.offset)) := by
  induction rects with
  | nil => rfl
  | cons pair rest ih =>
    obtain ⟨s, r⟩ := pair
    unfold packedCell at ih ⊢
    by_cases hit : s.first ≤ rank ∧ rank < s.first + 2 ^ s.logRecords ∧
        s.offset ≤ index ∧ index < s.offset + 2 ^ s.logWidth
    · simp [hit]
    · simpa [List.find?_cons, hit] using ih

variable {shape : Spec.Shape} {inst : Spec.Instance shape} (live : LivePlan inst)
  {read : bundle.Data → Witness shape} (matched : live.Matches read view) (data : bundle.Data)

include matched in
/-- A valid linear index stays within one sheet column and maps back to the original bit. -/
private theorem rectangle_read (r : Spec.Rect) (inside : r.Inside (shape.logT + shape.placement.logSheets))
    (i : ℕ) (limit : i < 2 ^ r.logCells) :
    let x := r.column + i % 2 ^ r.logColumns
    let y := r.row + i / 2 ^ r.logColumns
    let addr := (⟨r.column, r.row, r.logColumns⟩ : MRectangle).cell shape.logT i
    (∃ j : Fin (2 ^ view.admitted.logT), ∃ z : Fin (256 * 2 ^ (committedTable view).logCommittedSheets),
      some addr = some (j.val, z.val)) ∧
    cellAt (committedTable view) data (some addr) = boolField
      (if hs : y / 2 ^ shape.logT < 2 ^ shape.placement.logSheets then
        if hc : x < 256 then read data ⟨_, hs⟩ (Fin.ofNat _ y) ⟨_, hc⟩ else false
       else false) := by
  intro x y addr
  have col : x < 256 :=
    (Nat.add_lt_add_left (Nat.mod_lt i (Nat.two_pow_pos r.logColumns)) _).trans_le inside.2.2.2.1
  have bound : 256 * (y / 2 ^ shape.logT) + r.column + i % 2 ^ r.logColumns <
      256 * 2 ^ shape.placement.logSheets :=
    column_bound live.front.packing.placement r inside limit
  have sheet : y / 2 ^ shape.logT < 2 ^ shape.placement.logSheets := by omega
  have time : y % 2 ^ shape.logT < 2 ^ view.admitted.logT := by
    rw [matched.native.1]
    exact Nat.mod_lt _ (Nat.two_pow_pos _)
  have width : y / 2 ^ shape.logT * 256 + x < 256 * 2 ^ (committedTable view).logCommittedSheets := by
    change _ < 256 * 2 ^ view.pointer.committedSheetsLog
    rw [matched.sheets]
    omega
  let j : Fin (2 ^ view.admitted.logT) := ⟨_, time⟩
  let z : Fin (256 * 2 ^ (committedTable view).logCommittedSheets) := ⟨_, width⟩
  have coords : addr = (j.val, z.val) := Prod.ext rfl (Nat.add_assoc _ _ _)
  refine ⟨⟨j, z, congrArg some coords⟩, ?_⟩
  rw [coords, cell_value, dite_eq_left sheet, dite_eq_left col]
  change boolField (view.pointer.cell data j z) = _
  refine (congrArg boolField (matched.cells data j z)).trans ?_
  have divide : z.val / 256 = y / 2 ^ shape.logT := by
    change (y / 2 ^ shape.logT * 256 + x) / 256 = _
    rw [mul_comm, Nat.mul_add_div (by decide : 0 < 256), Nat.div_eq_of_lt col, add_zero]
  have row : Fin.ofNat (2 ^ shape.logT) j.val = Fin.ofNat (2 ^ shape.logT) y :=
    Fin.ext (Nat.mod_mod _ _)
  have high : Fin.ofNat (2 ^ shape.placement.logSheets) (y / 2 ^ shape.logT) =
      ⟨_, sheet⟩ := Fin.ext (Nat.mod_eq_of_lt sheet)
  have low : Fin.ofNat 256 z.val = ⟨_, col⟩ := Fin.ext (Nat.mul_add_mod_of_lt col)
  rw [cell, divide, high, row, low]

include matched in
/-- Matching span sizes and coverage suffice to identify a physical read in any group. -/
private theorem group_read (blocks : List RecordSpan) (start rank index : ℕ)
    (sizes : ∀ k s, blocks[k]? = some s →
      (live.front.packing.placement.rectangles.map Spec.Rect.logCells)[start + k]? =
        some (s.logRecords + s.logWidth))
    (covered : ∃ s ∈ blocks, contains s rank index)
    (addr : Option (ℕ × ℕ))
    (located : addr = packedCell (spans blocks (live.front.packing.placement.rectangles.drop start))
      live.front.packing.placement.logT rank index) :
    let p := live.front.packing.placement
    (∃ j : Fin (2 ^ view.admitted.logT), ∃ z : Fin (256 * 2 ^ (committedTable view).logCommittedSheets),
      addr = some (j.val, z.val)) ∧
    cellAt (committedTable view) data addr =
      boolField (p.packedBit (read data) blocks start rank index) := by
  intro p
  subst addr
  unfold spans
  rw [locate_advice]
  let hit : RecordSpan × Spec.Rect → Bool := fun (s, _) =>
    decide (s.first ≤ rank ∧ rank < s.first + 2 ^ s.logRecords ∧
      s.offset ≤ index ∧ index < s.offset + 2 ^ s.logWidth)
  dsimp only [RecordPlacement.packedBit]
  cases found : (blocks.zip (p.rectangles.drop start)).find? hit with
  | none =>
    obtain ⟨s, member, bounds⟩ := covered
    obtain ⟨k, present⟩ := List.mem_iff_getElem?.mp member
    have size := sizes k s present
    rw [List.getElem?_map] at size
    obtain ⟨r, placed, _⟩ := Option.map_eq_some_iff.mp size
    have pair : (s, r) ∈ blocks.zip (p.rectangles.drop start) :=
      List.mem_iff_getElem?.mpr ⟨k, List.getElem?_zip_eq_some.mpr
        ⟨present, by rw [List.getElem?_drop]; exact placed⟩⟩
    exact False.elim (List.find?_eq_none.mp found _ pair (decide_eq_true bounds))
  | some pair =>
    obtain ⟨s, r⟩ := pair
    have bounds := List.find?_some found
    simp only [hit, decide_eq_true_eq] at bounds
    obtain ⟨k, present⟩ := List.mem_iff_getElem?.mp (List.mem_of_find?_eq_some found)
    obtain ⟨member, placed⟩ := List.getElem?_zip_eq_some.mp present
    rw [List.getElem?_drop] at placed
    have size := sizes k s member
    change (p.rectangles.map Spec.Rect.logCells)[start + k]? = _ at size
    rw [List.getElem?_map, placed, Option.map_some, Option.some.injEq] at size
    have inside := (live.placement_admitted.2.2.2.2.2.2.2.1 r (List.mem_of_getElem? placed)).1
    have limit := (unpack_cell (fun _ _ => false) s rank index bounds).1
    rw [← size] at limit
    exact rectangle_read live matched data r inside _ limit

/-- The shared words occupy the initial rectangles in exactly the order of their spans. -/
private theorem shared_sizes (p : RecordPlacement) (valid : p.Admitted)
    (k : ℕ) (s : RecordSpan) (present : p.sharedSpans[k]? = some s) :
    (p.rectangles.map Spec.Rect.logCells)[0 + k]? = some (s.logRecords + s.logWidth) := by
  have sizes : p.rectangles.map Spec.Rect.logCells =
      (p.sharedSpans ++ p.upperSpans ++ p.pointerSpans).map
        (fun s => s.logRecords + s.logWidth) := valid.2.2.2.2.2.2.1.2.2.2.2
  have bound := (List.getElem?_eq_some_iff.mp present).choose
  rw [sizes, Nat.zero_add, List.getElem?_map, List.append_assoc,
    List.getElem?_append_left bound, present, Option.map_some]

/-- A shared word span covers every bit in the selected stride. -/
private theorem shared_covered (p : RecordPlacement) {rank index : ℕ}
    (hr : rank < p.ranks) (hi : index < 2 ^ p.wordLogStride) :
    ∃ s ∈ p.sharedSpans, contains s rank index := by
  unfold RecordPlacement.sharedSpans
  exact covered_span hr hi

-- The dependent cell type compares the physical and logical presentations of the same plan.
set_option maxHeartbeats 800000 in
include matched in
/-- The shared advice tensor reads the packed word, including any interleaved upper half. -/
theorem LivePlan.shared_cell (rank index : ℕ) (hr : rank < live.front.packing.placement.ranks)
    (hi : index < 2 ^ live.front.packing.placement.wordLogStride) :
    let p := live.front.packing.placement
    let addr := packedCell live.physical.advice live.front.stage.plan.logT rank index
    (∃ j : Fin (2 ^ view.admitted.logT), ∃ z : Fin (256 * 2 ^ (committedTable view).logCommittedSheets),
      addr = some (j.val, z.val)) ∧
    cellAt (committedTable view) data addr =
      boolField (p.packedBit (read data) p.sharedSpans 0 rank index) := by
  intro p addr
  have blocks : live.physical.advice = spans p.sharedSpans (p.rectangles.drop 0) := by
    simp only [LivePlan.physical, p, List.drop_zero]
  have time : live.front.stage.plan.logT = p.logT := rfl
  have same := congrArg₂ (fun blocks t => packedCell blocks t rank index) blocks time
  exact group_read live matched data p.sharedSpans 0 rank index
    (shared_sizes p live.placement_admitted) (shared_covered p hr hi) addr same

-- Identifying the upper spans unfolds both the placement and the arithmetic plan.
set_option maxHeartbeats 800000 in
include matched in
/-- The upper tensor reads the upper span that contains the compact slot. -/
theorem LivePlan.upper_cell (rank index : ℕ) (mixed : live.front.packing.placement.mixed)
    (plain : live.front.packing.placement.interleaved = false)
    (hr : rank < live.front.packing.placement.wideCount) (hi : index < 32) :
    let p := live.front.packing.placement
    let addr := packedCell live.physical.upper live.front.stage.plan.logT rank index
    (∃ j : Fin (2 ^ view.admitted.logT), ∃ z : Fin (256 * 2 ^ (committedTable view).logCommittedSheets),
      addr = some (j.val, z.val)) ∧
    cellAt (committedTable view) data addr =
      boolField (p.packedBit (read data) p.upperSpans p.sharedSpans.length rank index) := by
  intro p addr
  have upper : p.upperSpans = Integer.Records.recordSpans p.wideCount (2 ^ 5) := by
    simp [RecordPlacement.upperSpans, show p.mixed = true from mixed,
      show p.interleaved = false from plain]
  have same : addr =
      packedCell (spans p.upperSpans (p.rectangles.drop p.sharedSpans.length)) p.logT rank index :=
    rfl
  refine group_read live matched data p.upperSpans p.sharedSpans.length rank index ?_ ?_ addr same
  · intro k s present
    have bound := (List.getElem?_eq_some_iff.mp present).choose
    have sizes : p.rectangles.map Spec.Rect.logCells =
        (p.sharedSpans ++ p.upperSpans ++ p.pointerSpans).map
          (fun s => s.logRecords + s.logWidth) := live.placement_admitted.2.2.2.2.2.2.1.2.2.2.2
    change (p.rectangles.map Spec.Rect.logCells)[p.sharedSpans.length + k]? = _
    simp only [sizes, List.map_append, List.append_assoc]
    rw [List.getElem?_append_right (by simp), List.length_map, Nat.add_sub_cancel_left,
      List.getElem?_append_left (by simpa using bound)]
    simp only [List.getElem?_map, present, Option.map_some]
  · rw [upper]
    exact covered_span hr (lt_of_lt_of_eq hi (by norm_num))

end BinaryJoltQed.Piop.Composition
