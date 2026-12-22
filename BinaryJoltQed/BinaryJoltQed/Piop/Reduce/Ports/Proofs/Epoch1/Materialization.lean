import BinaryJoltQed.Piop.Reduce.Ports.Proofs.PortTensor
import BinaryJoltQed.Piop.Reduce.Ports.Proofs.Epoch1.Endpoint
import BinaryJoltQed.Piop.Reduce.Ports.Proofs.Epoch1.Delta
import BinaryJoltQed.Spec.Proofs.Cells.Epoch1
import BinaryJoltQed.Piop.Composition.Proofs.Honest.Indicators

/-!
# Crossing claims on the placed sheets

A crossing row reads its indicator and increment bits directly from the admitted rectangles.
Each cell is a projection of the committed table or a constant zero. Consequently the same
single-cell coefficients work for every linear claim, including the store increment and every
field sent at an endpoint. The reconstruction holds even for malformed pointers.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Reduce.Ports.Epoch1

open BinaryJoltQed.Verifier.Transcript (F128)
open BinaryJoltQed.Spec (PointerIndicator pointerIndicators straddleWidths)
open BinaryJoltQed.Spec.Epoch1 (PlacedHeader RecordCell)
open private named_iff location from BinaryJoltQed.Spec.Proofs.Cells.Epoch1
open private indicator_at from BinaryJoltQed.Piop.Composition.Proofs.Honest.Indicators
open private CellAffine CellAffine.const CellAffine.cell CellAffine.sum CellAffine.scale singleCell
  from BinaryJoltQed.Piop.Reduce.Ports.Proofs.PortTensor

private theorem indicator_length (n : ℕ) :
    (pointerIndicators (straddleWidths n)).flatten.length = pointerWidth n := by
  let widths := straddleWidths n
  have sizes : (pointerIndicators widths).map List.length = widths.map Protocol.Layout.indicators := by
    unfold pointerIndicators
    rw [List.map_map]
    simp only [Function.comp_def, List.length_map, List.length_range]
    conv_rhs => rw [← List.zipIdx_map_fst 0 widths, List.map_map]
    rfl
  rw [List.length_flatten, sizes]
  rfl

/-- Pointer columns enumerate the nonzero indicators of the low digit first. -/
def placedIndicator (n : ℕ) (i : Fin (pointerWidth n)) : PointerIndicator :=
  (pointerIndicators (straddleWidths n)).flatten.get ⟨i.val, by rw [indicator_length]; exact i.isLt⟩

/-- On an encoded pointer, each physical indicator tests the same digit as its row column. -/
theorem placedIndicator_bit (n x : ℕ) (i : Fin (pointerWidth n)) :
    (placedIndicator n i).bit x = encodedPointer n x i := by
  obtain ⟨d, j, rfl⟩ := cell_cover i
  have hit := indicator_at d j
  have hi : (digitCell d j).val < (pointerIndicators (pointerWidths n)).flatten.length := by
    change _ < (pointerIndicators (straddleWidths n)).flatten.length
    rw [indicator_length]
    exact (digitCell d j).isLt
  rw [List.getElem?_eq_getElem hi] at hit
  have name : placedIndicator n (digitCell d j) =
      ⟨digitStart n d, digitWidth n d, j.val + 1⟩ := Option.some.inj hit
  rw [name, encoded_cell]
  rfl

variable (frame : PlacedHeader)

/-- The committed columns in one cycle, with 256 columns per sheet. -/
abbrev PlacedColumn := Fin (256 * 2 ^ frame.placement.logSheets)

/-- The Boolean table indexed as in the cycle reduction. -/
abbrev PlacedBits := Fin (2 ^ frame.logT) → PlacedColumn frame → Bool

/-- Flatten the sheet and the within-sheet column into the committed column number. -/
def placedColumn (sheet : Fin (2 ^ frame.placement.logSheets)) (column : Fin 256) :
    PlacedColumn frame :=
  ⟨sheet.val * 256 + column.val, by omega⟩

/-- The placed witness seen through the cycle reduction's column numbering. -/
def placedSheets (bits : PlacedBits frame) : frame.Sheets :=
  fun sheet cycle column => bits cycle (placedColumn frame sheet column)

/-- Read the actual indicators, without decoding and re-encoding a possibly malformed pointer.
The load has no increment segment. -/
def placedRows (bits : PlacedBits frame) : Tables (Geometry.ofPlaced frame) :=
  fun family g =>
    let read := frame.readRecord (placedSheets frame bits)
    ⟨fun i => read (.crossing (.cycle family (vertexIndex g) (placedIndicator frame.logT i))),
     fun i => read (.crossing (.base family (vertexIndex g) (placedIndicator frame.logKRam i))),
     BitVec.ofFnLE fun bit : Fin 128 => if family = .store then
       read (.crossing (.delta (vertexIndex g) bit.val)) else false⟩

/-- Every row past the reservation is blank on arbitrary committed data. -/
theorem placedRows_unused (bits : PlacedBits frame) (family : StraddleFamily) :
    PastCapacityUnused (Geometry.ofPlaced frame) family (placedRows frame bits family) := by
  intro g high
  obtain ⟨cycle, base, delta⟩ := frame.not_mem_of_ranks_le (family := family)
    (g := vertexIndex g) high
  refine ⟨fun i => frame.readRecord_of_not_mem _ _ (cycle (placedIndicator frame.logT i)),
    fun i => frame.readRecord_of_not_mem _ _ (base (placedIndicator frame.logKRam i)), ?_⟩
  intro store
  apply BitVec.eq_of_getLsbD_eq
  intro i hi
  simp only [placedRows, BitVec.getLsbD_ofFnLE, dite_eq_left hi, ite_eq_left store,
    frame.readRecord_of_not_mem _ _ (delta store i)]
  simp

private theorem named_projection (name : RecordCell) (mem : name ∈ frame.blocks.flatten) :
    ∃ i j, ∀ bits : PlacedBits frame,
      frame.readRecord (placedSheets frame bits) name = bits i j := by
  obtain ⟨addr, ha⟩ := (named_iff frame name).mp mem
  obtain ⟨⟨⟨col, row⟩, c⟩, found⟩ := Option.isSome_iff_exists.mp
    ((List.find?_isSome (xs := frame.recordCells) (p := fun entry => entry.2 == name)).mpr
      ⟨(addr, name), ha, by simp⟩)
  obtain ⟨hc, hr, _, _⟩ := location frame (List.mem_of_find?_eq_some found)
  have pos : 0 < 2 ^ frame.logT := Nat.two_pow_pos _
  have hs : row / 2 ^ frame.logT < 2 ^ frame.placement.logSheets :=
    (Nat.div_lt_iff_lt_mul pos).mpr hr
  have hm := Nat.mod_lt row pos
  refine ⟨⟨_, hm⟩, placedColumn frame ⟨_, hs⟩ ⟨_, hc⟩, fun bits => ?_⟩
  unfold Spec.Epoch1.PlacedHeader.readRecord
  rw [found]
  simp only [dite_eq_left (And.intro hs (And.intro hm hc)), placedSheets]

/-- Every allocated pointer bit and every allocated store increment bit selects an actual
physical cell. The selection is independent of the bits, including on a padding rank. -/
theorem placedRows_allocated (family : StraddleFamily)
    (g : Vertex ((Geometry.ofPlaced frame).recordBits family))
    (stored : vertexIndex g < frame.ranks family)
    (cell : RowCell (Geometry.ofPlaced frame) family)
    (present : Sum.elim (fun _ => True) (Sum.elim (fun _ => True) (fun _ => family = .store))
      cell) :
    ∃ i j, ∀ bits : PlacedBits frame, (placedRows frame bits family g).cell cell = bits i j := by
  have mem (n : ℕ) (i : Fin (pointerWidth n)) :
      placedIndicator n i ∈ (pointerIndicators (straddleWidths n)).flatten :=
    List.get_mem _ _
  rcases cell with k | k | k
  · exact named_projection frame _ (frame.mem_cycle stored (mem frame.logT k))
  · exact named_projection frame _ (frame.mem_base stored (mem frame.logKRam k))
  · change family = .store at present
    subst family
    simp only [placedRows, Row.cell, Sum.elim_inr, BitVec.getLsbD_ofFnLE, dite_eq_left k.isLt,
      ite_true]
    exact named_projection frame _ (frame.mem_delta stored k.isLt)

private theorem read_affine (name : RecordCell) :
    CellAffine (fun bits : PlacedBits frame =>
      bitValue (frame.readRecord (placedSheets frame bits) name)) := by
  unfold Spec.Epoch1.PlacedHeader.readRecord
  split
  · exact CellAffine.const _
  · split
    · exact CellAffine.cell _ _
    · exact CellAffine.const _

private theorem read_zero (name : RecordCell) :
    frame.readRecord (placedSheets frame fun _ _ => false) name = false := by
  unfold Spec.Epoch1.PlacedHeader.readRecord
  split
  · rfl
  · split <;> rfl

variable {family : StraddleFamily}
  (weight : Vertex ((Geometry.ofPlaced frame).recordBits family) →
    RowCell (Geometry.ofPlaced frame) family → F128)

private theorem placed_cell_affine (g : Vertex ((Geometry.ofPlaced frame).recordBits family))
    (cell : RowCell (Geometry.ofPlaced frame) family) :
    CellAffine (fun bits : PlacedBits frame =>
      bitValue ((placedRows frame bits family g).cell cell)) := by
  rcases cell with i | i | i
  · exact read_affine frame (.crossing (.cycle family (vertexIndex g) (placedIndicator frame.logT i)))
  · exact read_affine frame (.crossing (.base family (vertexIndex g) (placedIndicator frame.logKRam i)))
  · simp only [placedRows, Row.cell, Sum.elim_inr, BitVec.getLsbD_ofFnLE, dite_eq_left i.isLt]
    split
    · exact read_affine frame (.crossing (.delta (vertexIndex g) i.val))
    · exact CellAffine.const _

private theorem placed_cell_zero (g : Vertex ((Geometry.ofPlaced frame).recordBits family))
    (cell : RowCell (Geometry.ofPlaced frame) family) :
    (placedRows frame (fun _ _ => false) family g).cell cell = false := by
  rcases cell with i | i | i <;>
    simp only [placedRows, Row.cell, Sum.elim_inl, Sum.elim_inr, BitVec.getLsbD_ofFnLE,
      Fin.isLt, dite_true, read_zero, ite_self]

/-- The weight of one physical cell is the claim's value with just that cell set. -/
def placedWeight (cycle : Fin (2 ^ frame.logT)) (column : PlacedColumn frame) : F128 :=
  ∑ g, ∑ cell, weight g cell *
    bitValue ((placedRows frame (fun r c => r.val == cycle.val && c.val == column.val)
      family g).cell cell)

/-- **A claim on raw crossing rows is exactly the corresponding sum on committed cells.**
There is no requirement that padding ranks or malformed indicators vanish. -/
theorem placedWeight_eval (bits : PlacedBits frame) :
    (∑ i, ∑ j, placedWeight frame weight i j * bitValue (bits i j)) =
      ∑ g, ∑ cell, weight g cell * bitValue ((placedRows frame bits family g).cell cell) := by
  have affine : CellAffine (fun b : PlacedBits frame =>
      ∑ g, ∑ cell, weight g cell * bitValue ((placedRows frame b family g).cell cell)) :=
    CellAffine.sum fun g => CellAffine.sum fun cell =>
      CellAffine.scale _ (placed_cell_affine frame g cell)
  have h := affine bits
  simp only [placed_cell_zero, bitValue, Bool.false_eq_true, ite_false, mul_zero,
    Finset.sum_const_zero, sub_zero] at h
  exact h

/-- The same equality for a table whose entries are binary field elements. -/
theorem placedWeight_eval_binary
    (cells : Fin (2 ^ frame.logT) → PlacedColumn frame → F128)
    (binary : ∀ i j, cells i j = 0 ∨ cells i j = 1) :
    (∑ i, ∑ j, placedWeight frame weight i j * cells i j) =
      ∑ g, ∑ cell, weight g cell *
        bitValue ((placedRows frame (fun i j => decide (cells i j = 1)) family g).cell cell) := by
  rw [← placedWeight_eval]
  refine Finset.sum_congr rfl fun i _ => Finset.sum_congr rfl fun j _ => ?_
  rcases binary i j with h | h <;> simp [bitValue, h]

/-- The value check's committed increment comes from exactly the same stored bits, even on a
malformed row. Decoding the pointer has no effect on the increment. -/
theorem DeltaMaterialized.of_placed (bits : PlacedBits frame) {view : ℕ}
    {cycles : ℕ → Straddle.LinkCycle} {old : ℕ → BitVec 128} {w : Straddle.ValueWitness F128}
    (reads : Straddle.ValueReads (frame.decodeTable (placedSheets frame bits) .store)
      view cycles old w) :
    DeltaMaterialized (placedRows frame bits .store) w.committed view := by
  intro g allocated bit
  rw [reads.committed rfl (vertexIndex g) allocated bit.val bit.isLt]
  simp [Spec.Epoch1.PlacedHeader.decodeTable, Spec.Epoch1.PlacedHeader.decodeRow,
    Straddle.Table.deltaColumn, placedRows, Straddle.boolF, bitValue,
    BitVec.getLsbD_ofFnLE, -BitVec.getLsbD_eq_getElem]

/-- Each field value is the weighted sum on the admitted sheets. -/
theorem placed_field_eval (bits : PlacedBits frame)
    (shared : SharedPoints (Geometry.ofPlaced frame).ports)
    (params : Parameters (Geometry.ofPlaced frame) family)
    (point : Fin ((Geometry.ofPlaced frame).recordBits family + 1) → F128)
    (index : Fin (fieldPlan (Geometry.ofPlaced frame) family).length) :
    (∑ i, ∑ j, placedWeight frame (family := family) (fieldWeight shared params point index) i j *
      bitValue (bits i j)) =
    fieldOutputs shared params (placedRows frame bits family) point index := by
  rw [placedWeight_eval, fieldOutputs_eq_cells]

/-- The increment tensor on the physical sheets equals the store read registered by the
value check. No factor or live mask multiplies the registered record weight. -/
theorem placed_delta_eval (bits : PlacedBits frame) {view : ℕ}
    {cycles : ℕ → Straddle.LinkCycle} {old : ℕ → BitVec 128} {w : Straddle.ValueWitness F128}
    (reads : Straddle.ValueReads (frame.decodeTable (placedSheets frame bits) .store)
      view cycles old w) (record : ℕ → F128) (theta : Fin 7 → F128) :
    (∑ i, ∑ j, placedWeight frame (family := .store)
      (deltaWeight (geometry := Geometry.ofPlaced frame) (fun v => record (vertexIndex v)) theta)
      i j * bitValue (bits i j)) =
    ((Straddle.deltaReads .store
      ((frame.decodeTable (placedSheets frame bits) .store).valueShape view) record theta).map
        (·.eval w.committed)).sum := by
  rw [placedWeight_eval]
  exact deltaWeight_eq_deltaReads (placedRows frame bits .store)
    ((frame.decodeTable (placedSheets frame bits) .store).valueShape view) rfl
    w.committed record theta (DeltaMaterialized.of_placed frame bits reads)

end BinaryJoltQed.Piop.Reduce.Ports.Epoch1
