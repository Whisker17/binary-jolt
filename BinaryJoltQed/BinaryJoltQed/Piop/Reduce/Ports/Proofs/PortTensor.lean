import BinaryJoltQed.Piop.Reduce.Ports.Statements
import Batteries.Data.BitVec.Lemmas
import BinaryJoltQed.Spec.Proofs.Blocks
import Batteries.Tactic.OpenPrivate

/-!
# The linear part of a port endpoint

A single-cell table determines one coefficient of each affine read. Subtracting the value
at zero removes the public constant before we take the sum against the committed cells.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Reduce.Ports

open Interactive Verifier Verifier.Transcript

section Cells

variable {rows columns : ℕ}

/-- The table with one set bit at the given location. -/
private def singleCell (i : Fin rows) (j : Fin columns) (r : Fin rows) (c : Fin columns) : Bool :=
  r.val == i.val && c.val == j.val

/-- An affine function is reconstructed from its value at zero and its single-cell differences. -/
private def CellAffine (f : (Fin rows → Fin columns → Bool) → F128) : Prop :=
  ∀ bits, (∑ i, ∑ j, (f (singleCell i j) - f (fun _ _ => false)) * bitValue (bits i j)) =
    f bits - f (fun _ _ => false)

/-- A constant read has zero linear part. -/
private theorem CellAffine.const (c : F128) : CellAffine (rows := rows) (columns := columns)
    (fun _ => c) := by
  intro bits
  simp

/-- Each cell projection is a linear function of the bit table. -/
private theorem CellAffine.cell (i : Fin rows) (j : Fin columns) :
    CellAffine (fun bits => bitValue (bits i j)) := by
  intro bits
  rw [Finset.sum_eq_single i]
  · rw [Finset.sum_eq_single j]
    · simp [singleCell, bitValue]
    · intro k _ hne
      simp [singleCell, bitValue, show j.val ≠ k.val from fun h => hne (Fin.ext h.symm)]
    · simp
  · intro k _ hne
    simp [singleCell, bitValue, show i.val ≠ k.val from fun h => hne (Fin.ext h.symm)]
  · simp

/-- Adding two affine reads adds their single-cell differences. -/
private theorem CellAffine.add {f g : (Fin rows → Fin columns → Bool) → F128}
    (hf : CellAffine f) (hg : CellAffine g) : CellAffine (fun bits => f bits + g bits) := by
  intro bits
  simp only [add_sub_add_comm, add_mul, Finset.sum_add_distrib, hf bits, hg bits]

/-- A public scalar multiplies every single-cell difference. -/
private theorem CellAffine.scale {f : (Fin rows → Fin columns → Bool) → F128}
    (c : F128) (hf : CellAffine f) : CellAffine (fun bits => c * f bits) := by
  intro bits
  simp only [← mul_sub, mul_assoc, ← Finset.mul_sum, hf bits]

/-- Finite sums preserve the reconstruction identity. -/
private theorem CellAffine.sum {ι : Type} [Fintype ι]
    {f : ι → (Fin rows → Fin columns → Bool) → F128} (hf : ∀ k, CellAffine (f k)) :
    CellAffine (fun bits => ∑ k, f k bits) := by
  intro bits
  simp only [← Finset.sum_sub_distrib, Finset.sum_mul]
  rw [← Fintype.sum_prod_type', Finset.sum_comm]
  refine Finset.sum_congr rfl fun k _ => ?_
  rw [Fintype.sum_prod_type]
  exact hf k bits

/-- The lift of a word is affine whenever its individual bits are affine. -/
private theorem CellAffine.lift {word : (Fin rows → Fin columns → Bool) → BitVec 64}
    (point : Fin 6 → F128) (h : ∀ i, CellAffine (fun bits => bitValue ((word bits).getLsbD i))) :
    CellAffine (fun bits => wordLift point (word bits)) := by
  unfold wordLift Protocol.lift
  apply CellAffine.sum
  intro bit
  exact CellAffine.scale _ (h bit.val)

/-- An affine pointer read is a public constant plus the weighted stored bits. -/
private theorem CellAffine.pointer {width : ℕ}
    {digits : (Fin rows → Fin columns → Bool) → Fin width → Bool} (read : AffineRead width)
    (h : ∀ i, CellAffine (fun bits => bitValue (digits bits i))) :
    CellAffine (fun bits => read.apply (digits bits)) := by
  unfold AffineRead.apply
  apply CellAffine.add (CellAffine.const _)
  apply CellAffine.sum
  exact fun i => CellAffine.scale _ (h i)

end Cells

section Placement

variable {O : OracleBundle} {admitted : Admitted} {geometry : PortGeometry}
  {view : Cycles.TableView admitted O} (placement : PortPlacement geometry view)
  (family : StraddleFamily) (slot : Vertex (geometry.recordBits family))

open private spanEnd from BinaryJoltQed.Spec.Proofs.Blocks

/-- The physical piece contains the requested bit at its offset from the span start.
Only bits beyond the exact reservation lack an address.
`crates/binary-jolt-arith/src/straddle/geometry.rs::Segment::pieces`,
`crates/binary-jolt-arith/src/family/capacity.rs::spans` -/
theorem segment_address {rank segment index e : ℕ}
    (offset : (Spec.straddleOffsets geometry.logCycles geometry.logRamWords
      family.headerFamily)[segment]? = some e) :
    let n := geometry.recordCapacity family
    let bit := index + 2 ^ e * rank
    match segmentAddress geometry family rank segment index with
    | none => 2 ^ e * n ≤ bit
    | some p => ∃ k j, (Spec.dyadicSpans n)[j]? = some k ∧
        p.1 = segment * (Spec.dyadicSpans n).length + j ∧
        p.2 = bit - 2 ^ e * Spec.boundary n (k + 1) ∧
        2 ^ e * Spec.boundary n (k + 1) ≤ bit ∧
        bit < 2 ^ e * (Spec.boundary n (k + 1) + 2 ^ k) := by
  intro n bit
  let covers := fun p : ℕ × ℕ => decide
    (2 ^ e * Spec.boundary n (p.1 + 1) ≤ bit ∧
      bit < 2 ^ e * (Spec.boundary n (p.1 + 1) + 2 ^ p.1))
  have address : segmentAddress geometry family rank segment index =
      ((Spec.dyadicSpans n).zipIdx.find? covers).bind fun p => some
        (segment * (Spec.dyadicSpans n).length + p.2, bit - 2 ^ e * Spec.boundary n (p.1 + 1)) := by
    simp only [segmentAddress, offset, Option.bind_eq_bind, Option.bind_some]
    rfl
  rw [address]
  cases hit : (Spec.dyadicSpans n).zipIdx.find? covers with
  | some p =>
    exact ⟨p.1, p.2, List.mem_zipIdx_iff_getElem?.mp (List.mem_of_find?_eq_some hit),
      rfl, rfl, of_decide_eq_true (show covers p = true from List.find?_some hit)⟩
  | none =>
    change 2 ^ e * n ≤ bit
    by_contra! lt
    have pos := Nat.two_pow_pos e
    have mem : bit / 2 ^ e ∈ List.range n :=
      List.mem_range.mpr ((Nat.div_lt_iff_lt_mul pos).mpr (by rwa [mul_comm]))
    rw [← Spec.spanIndices] at mem
    obtain ⟨k, hk, localBit⟩ := List.mem_flatMap.mp mem
    obtain ⟨i, hi, eq⟩ := List.mem_map.mp localBit
    obtain ⟨j, hj⟩ := List.mem_iff_getElem?.mp hk
    apply List.find?_eq_none.mp hit (k, j) (List.mem_zipIdx_iff_getElem?.mpr hj)
    apply decide_eq_true
    have small := List.mem_range.mp hi
    dsimp only
    rw [mul_comm, mul_comm (2 ^ e), ← Nat.le_div_iff_mul_le pos, ← Nat.div_lt_iff_lt_mul pos]
    omega

-- The second pieces start at load rank two and store rank four. Rectangle indices are family-local.
example :
    let g : PortGeometry := ⟨4, 4, fun f => if f = .load then 3 else 5, fun _ => true⟩
    segmentAddress { g with recordCapacity := fun _ => 1 } .load 0 0 127 = some (0, 127) ∧
    segmentAddress g .load 1 0 0 = some (0, 128) ∧
    segmentAddress g .load 2 0 0 = some (1, 0) ∧
    segmentAddress g .load 3 0 0 = none ∧
    (segmentSizes g .load).length = 2 * (1 + StraddleFamily.load.flagCount + 8) ∧
    segmentAddress g .store 3 1 63 = some (2, 255) ∧
    segmentAddress g .store 4 1 0 = some (3, 0) ∧
    segmentAddress g .store 5 0 0 = none := by decide

/-- The virtual suffix selects no rectangle, even on an arbitrary bit table.
`crates/binary-jolt-arith/src/family/capacity/table.rs::RecordTable::virtual_suffix` -/
theorem virtual_bit (bits : Fin (2 ^ admitted.logT) → Fin view.committedColumns → Bool)
    (virtual : geometry.recordCapacity family ≤ vertexIndex slot) (segment index : ℕ) :
    placement.segmentBit bits family slot segment index = false := by
  have missing : segmentAddress geometry family (vertexIndex slot) segment index = none := by
    cases offset : (Spec.straddleOffsets geometry.logCycles geometry.logRamWords
        family.headerFamily)[segment]? with
    | none => simp [segmentAddress, offset]
    | some e =>
      have h := segment_address family (rank := vertexIndex slot) (index := index) offset
      cases addr : segmentAddress geometry family (vertexIndex slot) segment index with
      | none => rfl
      | some p =>
        simp only [addr] at h
        obtain ⟨k, j, hit, _, _, _, lt⟩ := h
        have bound := spanEnd (List.mem_iff_getElem?.mpr ⟨j, hit⟩)
        exact False.elim (lt.not_ge ((Nat.mul_le_mul_left _ (bound.trans virtual)).trans
          (Nat.le_add_left _ _)))
  dsimp only [PortPlacement.segmentBit]
  rw [missing]
  rfl

/-- A segment bit is either a projection of one cell or identically false. -/
private theorem segment_affine (segment index : ℕ) :
    CellAffine (fun bits => bitValue (placement.segmentBit bits family slot segment index)) := by
  dsimp only [PortPlacement.segmentBit]
  split
  · exact CellAffine.const _
  · split
    · cases h : geometry.occupied family
      · exact CellAffine.const _
      · exact CellAffine.cell _ _
    · exact CellAffine.const _

/-- The all-zero bit table has every segment bit zero. -/
private theorem segment_zero (segment index : ℕ) :
    placement.segmentBit (fun _ _ => false) family slot segment index = false := by
  dsimp only [PortPlacement.segmentBit]
  split
  · rfl
  · split <;> simp

/-- Every field of the record extracted from the all-zero table is zero. -/
private theorem row_zero :
    placement.tablesOf (fun _ _ => false) family slot =
      { flag := fun _ => false, oldWord := fun _ => 0, source := 0,
        cycleAux := fun _ => false, baseAux := fun _ => false } := by
  dsimp only [PortPlacement.tablesOf]
  simp only [segment_zero]
  have hzero : BitVec.ofFnLE (fun _ : Fin 64 => false) = 0 := by
    apply BitVec.eq_of_getLsbD_eq
    intro i hi
    simp [hi]
  simp only [hzero, ite_self]
  apply congrArg₂ (RecordRow.mk (family := family) (shape := geometry.shape family)
    (fun _ => false) (fun _ => 0) 0)
  all_goals funext i; split <;> rfl

/-- Virtual records have the public zero encoding for words, flags and stored indicators.
`crates/binary-jolt-arith/src/family/capacity/table.rs::RecordTable::evaluate_column` -/
theorem virtual_row (bits : Fin (2 ^ admitted.logT) → Fin view.committedColumns → Bool)
    (virtual : geometry.recordCapacity family ≤ vertexIndex slot) :
    placement.tablesOf bits family slot =
      placement.tablesOf (fun _ _ => false) family slot := by
  simp only [PortPlacement.tablesOf, virtual_bit placement family slot bits virtual, segment_zero]

/-- At any challenge the linear tensor value sums only over reserved ranks. The affine
constant accounts for the dead value of each read on the remaining vertices.
`crates/binary-jolt-verifier/src/stages/reduce/ports/batch/claims.rs::tensor_claims` -/
theorem endpoint_reserved (bits : Fin (2 ^ admitted.logT) → Fin view.committedColumns → Bool)
    (input : PortInput geometry) (parameters : FamilyParameters geometry family)
    (point : Fin (geometry.recordBits family + 1) → F128)
    (index : Fin (endpointPlan geometry family).length) :
    endpointOutputs input parameters (placement.tablesOf bits) point index =
      ∑ s : Vertex (geometry.recordBits family) with vertexIndex s < geometry.recordCapacity family,
        equalityWeight (Fin.tail point) (vertexPoint s) *
          (((endpointPlan geometry family).get index).atPoint input parameters (point 0)
            (placement.tablesOf bits family s) -
           ((endpointPlan geometry family).get index).constant input parameters (point 0)) := by
  classical
  unfold endpointOutputs
  rw [Finset.sum_filter]
  apply Finset.sum_congr rfl
  intro s _
  split
  · rfl
  · next h =>
    rw [virtual_row placement family s bits (Nat.le_of_not_gt h), row_zero]
    simp [PortRead.constant]

/-- Any bit of either old word reads at most one committed cell. -/
private theorem old_affine (lane : Fin 2) (i : ℕ) :
    CellAffine (fun bits => bitValue (((placement.tablesOf bits family slot).oldWord lane).getLsbD i)) := by
  simp only [PortPlacement.tablesOf, BitVec.getLsbD_ofFnLE]
  split
  · exact segment_affine _ _ _ _ _
  · exact CellAffine.const _

/-- The store source has one committed cell per bit, while a load source is zero. -/
private theorem source_affine (i : ℕ) :
    CellAffine (fun bits => bitValue ((placement.tablesOf bits family slot).source.getLsbD i)) := by
  dsimp only [PortPlacement.tablesOf]
  split
  · simp only [BitVec.getLsbD_ofFnLE]
    split
    · exact segment_affine _ _ _ _ _
    · exact CellAffine.const _
  · exact CellAffine.const _

/-- Both pointers are assembled from the cells of the digit segments. -/
private theorem digit_affine (first width index : ℕ) :
    CellAffine (fun bits => bitValue (match (pointerPositions width)[index]? with
      | some (block, localIndex) =>
        placement.segmentBit bits family slot (first + block) localIndex
      | none => false)) := by
  split
  · exact segment_affine _ _ _ _ _
  · exact CellAffine.const _

/-- Each result bit is copied from a single old word or is identically zero. -/
private theorem result_affine (pair : StraddlePair) (point : Fin 6 → F128) :
    CellAffine (fun bits => resultForm pair point (placement.tablesOf bits family slot)) := by
  unfold resultForm
  apply CellAffine.sum
  intro bit
  apply CellAffine.scale
  split
  · simp only [RecordRow.oldPairBit, BitVec.getLsbD_append]
    split <;> exact old_affine _ _ _ _ _
  · exact CellAffine.const _

/-- The increment adds one old bit and one source bit inside the store mask. -/
private theorem delta_affine (pair : StraddlePair) (lane : Fin 2) (point : Fin 6 → F128) :
    CellAffine (fun bits => deltaForm pair lane point (placement.tablesOf bits family slot)) := by
  unfold deltaForm
  apply CellAffine.sum
  intro bit
  apply CellAffine.scale
  split
  · exact CellAffine.add (old_affine _ _ _ _ _) (source_affine _ _ _ _)
  · exact CellAffine.const _

/-- All word forms and pointer reads at a Boolean lane are affine in the committed cells. -/
private theorem lane_affine (input : PortInput geometry) (parameters : FamilyParameters geometry family)
    (lane : Fin 2) (read : PortRead geometry family) :
    CellAffine (fun bits => read.atLane input parameters (placement.tablesOf bits family slot) lane) := by
  have hbase (read : AffineRead (geometry.shape family).baseAuxWidth) :
      CellAffine (fun bits => read.apply (placement.tablesOf bits family slot).baseAux) := by
    apply CellAffine.pointer
    intro i
    exact digit_affine placement family slot _ _ _
  have hcycle (read : AffineRead (geometry.shape family).cycleAuxWidth) :
      CellAffine (fun bits => read.apply (placement.tablesOf bits family slot).cycleAux) := by
    apply CellAffine.pointer
    intro i
    exact digit_affine placement family slot _ _ _
  cases read with
  | old => exact CellAffine.lift _ (old_affine placement family slot lane)
  | delta flag => exact delta_affine _ _ _ _ _ _
  | flag index => exact segment_affine _ _ _ _ _
  | head term factor | carry term factor =>
    dsimp only [PortRead.atLane]
    split
    · split
      · exact hbase _
      · exact CellAffine.const _
    · exact CellAffine.const _
  | base | baseDirect _ | baseMirror _ => exact hbase _
  | cycleRead _ | cycleValue _ | cycleLink _ | cycleMirror _ => exact hcycle _
  | value selected =>
    cases family
    · exact result_affine _ _ _ _ _
    · exact CellAffine.lift _ (source_affine placement _ slot)
  | source => exact CellAffine.lift _ (source_affine placement family slot)
  | cyclePadding =>
    dsimp only [PortRead.atLane]
    apply CellAffine.sum
    exact fun i => CellAffine.scale _ (hcycle _)
  | basePadding =>
    dsimp only [PortRead.atLane]
    apply CellAffine.sum
    exact fun i => CellAffine.scale _ (hbase _)

/-- Lane interpolation preserves the reconstruction identity for each record. -/
private theorem point_affine (input : PortInput geometry) (parameters : FamilyParameters geometry family)
    (lane : F128) (read : PortRead geometry family) :
    CellAffine (fun bits => read.atPoint input parameters lane (placement.tablesOf bits family slot)) :=
  CellAffine.add (CellAffine.scale _ (lane_affine placement family slot input parameters 0 read))
    (CellAffine.scale _ (lane_affine placement family slot input parameters 1 read))

/-- The sent endpoint is affine in the table and vanishes on a zero table. -/
private theorem endpoint_affine (input : PortInput geometry)
    (parameters : FamilyParameters geometry family)
    (point : Fin (geometry.recordBits family + 1) → F128)
    (index : Fin (endpointPlan geometry family).length) :
    CellAffine (fun bits => endpointOutputs input parameters (placement.tablesOf bits) point index) := by
  dsimp only [endpointOutputs]
  apply CellAffine.sum
  intro slot
  apply CellAffine.scale
  simp only [sub_eq_add_neg]
  exact CellAffine.add (point_affine placement family slot input parameters _ _) (CellAffine.const _)

end Placement

/-- Each tensor weight is the single-cell coefficient of the reported endpoint. -/
theorem tensor_value {O : OracleBundle} {admitted : Admitted} {geometry : PortGeometry}
    {view : Cycles.TableView admitted O} (placement : PortPlacement geometry view)
    (data : O.Data) (hbinary : placement.Binary data) (input : PortInput geometry)
    (draws : ParameterDraws geometry) (family : StraddleFamily)
    (point : Fin (geometry.recordBits family + 1) → F128)
    (index : Fin (endpointPlan geometry family).length) :
    (∑ cycle : Fin (2 ^ admitted.logT), ∑ column : Fin view.committedColumns,
      endpointOutputs input (familyParameters geometry draws family)
        (placement.tablesOf fun row bit => row.val == cycle.val && bit.val == column.val)
        point index * view.cells data cycle column) =
      endpointOutputs input (familyParameters geometry draws family) (placement.tables data)
        point index := by
  classical
  let bits := fun cycle column => decide (view.cells data cycle column = 1)
  have hbits : ∀ i j, bitValue (bits i j) = view.cells data i j := by
    intro i j
    rcases hbinary i j with h | h <;> simp [bits, bitValue, h]
  let parameters := familyParameters geometry draws family
  have hzero : endpointOutputs input parameters (placement.tablesOf (fun _ _ => false)) point index = 0 := by
    simp [endpointOutputs, row_zero, PortRead.constant]
  have h := endpoint_affine placement family input parameters point index bits
  simp only [hzero, sub_zero] at h
  refine Eq.trans ?_ h
  refine Finset.sum_congr rfl fun i _ => Finset.sum_congr rfl fun j _ => ?_
  exact congrArg (fun value => endpointOutputs input parameters
    (placement.tablesOf (singleCell i j)) point index * value) (hbits i j).symm

end BinaryJoltQed.Piop.Reduce.Ports
