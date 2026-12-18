import BinaryJoltQed.Piop.Composition.Configured.Proofs.Base.PackingRows
import BinaryJoltQed.Piop.Composition.Proofs.Honest.Arithmetic
import BinaryJoltQed.Piop.Composition.Proofs.Honest.Bridge
import BinaryJoltQed.Piop.Composition.Proofs.Honest.LiveOuter
import BinaryJoltQed.Piop.Composition.Proofs.Honest.Tensors

/-!
# Honest integer claims for a configured plan

The bridge reads pointer digits and advice from the same commitment as the cycle plan.
These reads supply the honest inputs to the arithmetic and outer batches.
-/

namespace BinaryJoltQed.Piop.Composition.Configured

section Bridge

open Interactive Integer Integer.Records Integer.Bridge Verifier.Transcript
open private pointerLayout pointerRects packedSpan written from
  BinaryJoltQed.Piop.Integer.Records.Proofs.Committed
open private rank_lookup record_rank rank_none from BinaryJoltQed.Piop.Integer.Records.Proofs.Bridge
open private HonestPlacement.entry_eq HonestPlacement.selected from
  BinaryJoltQed.Piop.Integer.Proofs.Placement
open private MachineProofs.packed_record from BinaryJoltQed.Piop.Integer.Bridge.Proofs.CommittedFront
open private pointer_of_points from BinaryJoltQed.Piop.Composition.Proofs.Honest.Packed
open private span_rank from BinaryJoltQed.Piop.Composition.Proofs.Pointer
open private Admission.shared_tiles from BinaryJoltQed.Piop.Integer.Records.Proofs.Admission.Plan
open private matched_digits trace_reads outside_pointer from
  BinaryJoltQed.Piop.Composition.Proofs.Honest.Bridge

variable {bundle : OracleBundle}

namespace LivePlan

variable {shape : Spec.Shape} {inst : Spec.Instance shape} (live : LivePlan inst)
  {read : bundle.Data → Witness shape} {view : BridgeView bundle}
  (matched : live.Matches read view) (data : bundle.Data)

/-- The bridge recovers each indicator even after the joint host replaces the endpoints. -/
private theorem reads_digits (matched : live.Matches read view) :
    live.front.packing.placement.ReadsDigits read view := by
  have height := view.registration.placement.height.trans
    (congrArg (Nat.clog 2) matched.commitment.ranks)
  refine matched_digits _ live.placement_admitted live.allocated read view.pointer
    matched.commitment.traceLength height matched.digits matched.sheets ?_ matched.cells
  rw [matched.rectangles]
  simp only [pointerSpans, physical, pointerRects, spans, List.drop_drop, List.map_map]
  rfl

/-- A decoded active cycle witnesses the indicators at the corresponding physical rank. -/
private theorem live_pointer (execution : HonestPlacement live.front.stage.plan)
    (rank : ℕ) (active : rank < live.front.stage.plan.liveRecords)
    (cycle : Fin (2 ^ shape.logT))
    (target : live.front.stage.plan.rankCycle execution.witness rank = some cycle)
    (bound : ∀ op, live.front.stage.plan.layout.counts op < 2 ^ 32) :
    live.front.packing.placement.PointsTo execution.witness rank cycle := by
  let p := live.front.packing.placement
  let plan := live.front.stage.plan
  obtain ⟨rep, fits, _, _, _, reads⟩ := honestPlacement_projects plan execution
  obtain ⟨op, i, _, _, _, atRank, localBound, _, _⟩ := reads rank active
  have counts : p.counts = plan.layout.counts := funext fun op => live.front.packing.live op
  have lookup : p.atRank rank = some (op, i) := by
    rw [Records.RecordPlacement.atRank, counts, canonicalTiles_eq_recordTiles _ bound]
    exact atRank
  obtain ⟨hi, placed⟩ := record_rank p lookup
  have length : (execution.integer.filter fun r => r.op = op).length = p.counts op := fits.1 op
  have found := List.getElem?_eq_getElem (hi.trans_eq length.symm)
  have member := (List.mem_filter.mp (List.mem_of_getElem? found)).1
  have points := live.points_to execution.table execution.straddle execution.integer
    (live.rank_entry hi) found (rep.2 _ member)
  have indicated : ∃ c, p.PointsTo execution.witness (p.recordRanks op i).1 c := ⟨_, points⟩
  obtain ⟨chosen, valid⟩ := indicated
  have unique := pointer_of_points (p := p) live.placement_admitted execution.witness op i
    chosen (live.rank_bound (live.rank_entry hi)) valid
  have decoded : (plan.decoded execution.witness op)[i]? =
      some (packedRecord live.front.packing execution.witness op i) :=
    MachineProofs.packed_record live.front.packing execution.witness op i localBound
  change plan.rankCycle execution.witness rank = some cycle at target
  have followed : plan.rankCycle execution.witness rank = some (p.pointer execution.witness op i) := by
    have fits : (live.front.packing.placement.pointer execution.witness op i).val <
        2 ^ plan.logT := (p.pointer execution.witness op i).isLt
    simp [ConfiguredLayout.rankCycle, atRank, decoded, packedRecord, p, fits]
    exact congrArg some (Fin.ext rfl)
  have same : chosen = cycle := unique.symm.trans (Option.some.inj (followed.symm.trans target))
  rw [← placed, ← same]
  exact valid

include matched in
/-- The sheet projection and the physical record reader agree on every active pointer. -/
private theorem placed_bridge (execution : HonestPlacement live.front.stage.plan)
    (placed : execution.witness = read data) :
    live.front.stage.plan.placedBridge execution.witness view data := by
  let plan := live.front.stage.plan
  have same := matched.commitment
  have census : view.registration.placement.counts = plan.layout.counts :=
    same.counts.trans (funext fun op => live.front.packing.live op)
  have tiles := view.registration.placement.admitted
  rw [census] at tiles
  have order := tiles.2.2.2.trans (canonicalTiles_eq_recordTiles _ tiles.1)
  refine ⟨same.traceLength, same.widths, same.configuration, same.publicRows, ?_,
    census, order, ?_, ?_⟩
  · intro cycle column _
    rw [placed]
    exact trace_reads same.traceLength (same.trace data) cycle column
  · rw [same.ranks]
    dsimp only [Records.RecordPlacement.ranks]
    split
    · exact Or.inr rfl
    · exact Or.inl rfl
  · intro rank cycle active target
    apply live.reads_digits matched data rank cycle
    rw [← placed]
    exact live.live_pointer execution rank active cycle target tiles.1

include matched in
/-- The honest physical commitment satisfies the bridge and selects its bytecode rows. -/
theorem bridge_holds (input : HonestProverInput inst (read data)) :
    live.front.stage.plan.BridgeHolds (read data) view data ∧ BytecodeSelected view data := by
  obtain ⟨execution, placed⟩ := live.packed_execution input
  have original := live.placed_bridge matched data execution placed
  have holds := honestPlacement_bridge _ execution bundle view data original
  rw [placed] at holds
  exact ⟨holds, HonestPlacement.selected execution F128 _ _ _ original.1 original.2.1
    original.2.2.2.2.1⟩

include matched in
/-- Unused slots read zero both in the rounded rectangle and outside the allocation. -/
private theorem unused_pointer (input : HonestProverInput inst (read data))
    (rank : ℕ) (unused : view.live ≤ rank) :
    live.front.packing.placement.PointsTo (read data) rank ⟨0, Nat.two_pow_pos _⟩ := by
  let p := live.front.packing.placement
  rw [view.live_eq, matched.commitment.counts] at unused
  have absent : inst.integerRanks[rank]? = none := by
    have miss := (rank_none p rank).mpr unused
    rw [rank_lookup] at miss
    rw [Spec.Instance.integerRanks, Admission.shared_tiles]
    exact miss
  obtain ⟨table, straddles, integer, _, placed⟩ := input.table.encoding
  intro digit value lo hi
  rw [placed]
  have zero : p.pointerBit (inst.placeRecords table straddles integer) rank digit value = false := by
    by_cases allocated : rank < p.ranks
    · rw [live.pointer_bit table straddles integer rank allocated digit value lo hi]
      simp [Spec.Instance.recordBit, absent]
    · exact outside_pointer p _ rank allocated digit value
  rw [zero]
  simp [show 0 ≠ value by omega]

include matched in
/-- Restoring digit zero gives one-hot pointers, including every unused rank of the cube. -/
theorem pointer_hot (input : HonestProverInput inst (read data)) :
    view.pointer.OneHot view.live data := by
  obtain ⟨execution, placed⟩ := live.packed_execution input
  have original := live.placed_bridge matched data execution placed
  have count : view.live = live.front.stage.plan.liveRecords := by
    rw [view.live_eq, original.2.2.2.2.2.1]
    rfl
  intro rank digit
  by_cases active : rank.val < view.live
  · have inside := active.trans_eq count
    obtain ⟨_, _, _, cycle, _, _, _, target, _⟩ :=
      (honestPlacement_projects _ execution).2.2.2.2.2 rank inside
    have stored := original.2.2.2.2.2.2.2.2 rank cycle inside target digit
    let value : Fin (2 ^ view.pointer.width digit) :=
      ⟨cycle.val / 2 ^ view.pointer.start digit % 2 ^ view.pointer.width digit,
        Nat.mod_lt _ (Nat.two_pow_pos _)⟩
    exact ⟨value, fun h => False.elim (not_le.mpr active h),
      fun y => HonestPlacement.entry_eq _ value y stored⟩
  · have stored := live.reads_digits matched data rank _ (live.unused_pointer matched data input rank
      (not_lt.mp active)) digit
    exact ⟨⟨0, Nat.two_pow_pos _⟩, fun _ => rfl,
      fun y => HonestPlacement.entry_eq _ ⟨0, Nat.two_pow_pos _⟩ y (by
        intro i
        rw [stored]
        simp)⟩

include matched in
/-- With no other advice families, the active pointer count gives parity coverage. -/
theorem parity (input : HonestProverInput inst (read data)) : ParityCoverage view data := by
  intro cycle
  simp only [BridgeView.otherCountTable, add_zero]
  exact (live.bridge_holds matched data input).1.coverage cycle

include matched in
/-- Registering the outer reports changes only the endpoints of the same prepared commitment. -/
theorem registered_matches {plan : CyclePlan view} {claims : MEndpoints}
    (order : EndpointOrder plan claims) : live.Matches read order.registeredView := by
  have same := matched.commitment
  refine ⟨matched.native, matched.load, matched.store, matched.records, ?_,
    plan.prepared.trans matched.sources, matched.digits, matched.sheets, matched.rectangles,
    matched.cells⟩
  exact ⟨same.traceLength, same.counts, same.ranks, same.configuration, same.widths, same.publicRows,
    same.trace, same.indicators⟩

end LivePlan

end Bridge

section PhysicalCell

open Interactive Integer Integer.Records
open Integer.Bridge (BridgeView committedTable)
open private contains covered_span unpack_cell from
  BinaryJoltQed.Piop.Integer.Records.Proofs.Witness.Packing
open private column_bound from BinaryJoltQed.Piop.Composition.Proofs.Pointer
open private cell_value locate_advice shared_sizes shared_covered from
  BinaryJoltQed.Piop.Composition.Proofs.Honest.PhysicalCell

variable {bundle : OracleBundle} {view : BridgeView bundle}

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

end PhysicalCell

section Tensors

open Interactive Hosted Integer Integer.Records Integer.Bridge Verifier.Transcript
open private record_rank from BinaryJoltQed.Piop.Integer.Records.Proofs.Bridge
open private positive_wide from BinaryJoltQed.Piop.Integer.Records.Proofs.Witness.Packing
open private MachineProofs.packed_record MachineProofs.packed_advice from
  BinaryJoltQed.Piop.Integer.Bridge.Proofs.CommittedFront
open private advice_cell from BinaryJoltQed.Piop.Composition.Proofs.Honest.Packed
open private upper_advice_bit from BinaryJoltQed.Piop.Composition.Proofs.Honest.Trace
open private adviceSupport adviceEvaluation from BinaryJoltQed.Piop.Integer.Proofs.Physical

variable {shape : Spec.Shape} {inst : Spec.Instance shape} (live : LivePlan inst)
  {bundle : OracleBundle} {view : BridgeView bundle} {read : bundle.Data → Witness shape}

/-- The packed record's advice is unchanged by truncation and virtualization. -/
private theorem packed_source (sheets : live.front.packing.placement.Witness) (op : MOpcode) (i : ℕ)
    (active : i < live.front.packing.placement.counts op) (bit : Fin (2 ^ wordBits)) :
    MSource.read (live.front.stage.plan.recordsOf sheets op i) bit (.word .advice) =
      boolField ((live.front.packing.placement.advice sheets op i).getLsbD bit.val) := by
  let p := live.front.packing.placement
  have bound : i < live.front.plan.layout.counts op := active.trans_eq (live.front.packing.live op)
  have fits : (packedRecord live.front.packing sheets op i).cycle <
      2 ^ (packedPlan live.front.packing).logT := (p.pointer sheets op i).isLt
  change MSource.read ((packedPlan live.front.packing).recordsOf sheets op i) bit _ = _
  simp only [ConfiguredLayout.recordsOf, MachineProofs.packed_record live.front.packing sheets op i
    bound, dite_eq_left fits, classRecord, Constraints.Run.CommittedMRecord.virtualize,
    MSource.read, MRecord.word, MachineProofs.packed_advice, BitVec.testBit_toNat]

/-- With interleaving, the stride doubles the 32-bit shared width. -/
private theorem paired_width (inter : live.front.packing.placement.interleaved) :
    live.physical.sharedWidth = 32 ∧
      live.front.packing.placement.wordLogStride = 6 := by
  let p := live.front.packing.placement
  have mixed := (live.placement_admitted.2.2.2.2.2.2.1.2.2.1 inter).1
  have nz : p.wideCount ≠ 0 := by
    have h : p.mixed = true := mixed
    simp [Records.RecordPlacement.mixed] at h
    exact h.1
  refine ⟨live.shared_width.trans (live.half_width mixed), ?_⟩
  change p.wordLogStride = 6
  simp [Records.RecordPlacement.wordLogStride, nz, show p.interleaved = true from inter]

/-- The cell read by a nonzero advice weight is in the commitment and holds the requested bit. -/
theorem LivePlan.reads_advice (matched : live.Matches read view) (data : bundle.Data) :
    live.physical.ReadsAdvice (committedTable view) data
      (live.front.stage.plan.recordsOf (read data)) := by
  intro rank _ op index atRank bit low
  let p := live.front.packing.placement
  rw [live.rank_record_eq] at atRank
  obtain ⟨active, rfl⟩ := record_rank p atRank
  have inside := live.rank_bound (live.rank_entry active)
  have limit : bit.val < 64 := bit.isLt
  rw [packed_source live (read data) op index active,
    advice_cell p (read data) op index bit.val low]
  dsimp only [MPlacement.adviceCell]
  rw [live.in_word]
  by_cases inter : p.interleaved
  · obtain ⟨width, stride⟩ := paired_width live inter
    rw [ite_eq_left inter, ite_eq_left inter, width]
    exact live.shared_cell matched data _ _ inside (by rw [stride]; omega)
  have plain := Bool.eq_false_iff.mpr inter
  have width : live.physical.sharedWidth = 2 ^ p.wordLogStride := by
    rw [live.shared_width]
    have dims := live.integer_dimensions
    have stride := dims.1
    rw [dims.2.2.1, ite_eq_right inter, Nat.add_zero] at stride
    rw [stride]
  rw [ite_eq_right inter, ite_eq_right inter]
  by_cases separate : p.mixed && decide (32 ≤ bit.val)
  · obtain ⟨mixed, top⟩ := Bool.and_eq_true_iff.mp separate
    have high := of_decide_eq_true top
    have wide : op.width = 64 := by
      cases op <;> simp [MOpcode.width] at low ⊢
      omega
    have count := (upper_lookup p live.placement_admitted).choose_spec op index active wide
    have short := live.shared_width.trans (live.half_width mixed)
    rw [ite_eq_left separate, short, ite_eq_right (not_lt.mpr high),
      live.upper_slot op index active wide mixed]
    exact live.upper_cell matched data _ _ mixed plain count.1 (by omega)
  · have fitsCell : bit.val < 2 ^ p.wordLogStride := by
      by_cases top : 32 ≤ bit.val
      · have single : p.mixed = false := by simpa [top] using separate
        have wide : op.width = 64 := by
          cases op <;> simp [MOpcode.width] at low ⊢
          omega
        have nz : p.wideCount ≠ 0 := positive_wide live.placement_admitted op index active wide
        simp [Records.RecordPlacement.wordLogStride, nz, single, limit]
      · unfold Records.RecordPlacement.wordLogStride
        split <;> omega
    rw [ite_eq_right separate, width, ite_eq_left fitsCell]
    exact live.shared_cell matched data _ _ inside fitsCell

/-- The reported endpoints therefore give true tensor claims on the same original sheets. -/
theorem LivePlan.advice_tensors (matched : live.Matches read view) (data : bundle.Data)
    (split : live.front.stage.Split)
    (sparse : SparseShape) (draws : Fin sparse.drawCount → F128)
    (batch : SparseBatch live.front.stage.extended) {nativeShape : NativeShape}
    (output : HostOutput nativeShape batch.shapes) :
    let endpoints := live.front.stage.endpoints (nativeShape := nativeShape) split sparse draws
      batch output
    endpoints.Holds live.front.stage.plan (live.front.stage.plan.recordsOf (read data)) →
    Reduce.Ports.PortClaimsHold (committedTable view) data
      (endpoints.advice.map (live.physical.adviceClaim (committedTable view))) := by
  intro endpoints valid tensor member
  obtain ⟨claim, belongs, rfl⟩ := List.mem_map.mp member
  have support := adviceSupport live.front.stage split sparse draws batch
    (nativeShape := nativeShape) output claim belongs
  exact (adviceEvaluation (live.reads_advice matched data) claim support).trans
    (valid claim (List.mem_append_right _ belongs)).symm

end Tensors

section Arithmetic

open Interactive Interaction OracleComp Integer Integer.Records Spec
open private Integer.Records.acceptedPlan
  from BinaryJoltQed.Piop.Integer.Records.Proofs.Selected.Packing
open private fixed_prefix sampled_prefix single_complete multiple_complete sparse_complete from
  BinaryJoltQed.Piop.Composition.Proofs.Honest.Arithmetic

namespace LivePlan

variable {shape : Spec.Shape} {inst : Instance shape} (live : LivePlan inst)

/-- The exponent levels use the same row bound that selected the prime table. -/
private theorem prime_rows : live.front.stage.levels.maxRowLog = live.plan.rank.val + 1 := by
  have valid := inst.admitted.bitzPlanValid
  rw [(acceptedFields inst).1, Integer.Records.acceptedPlan inst, live.selected] at valid
  exact Admission.selected_rank valid live.recovered

-- The four prime and level branches specialize the dependent split and prologue shapes.
set_option maxHeartbeats 800000 in
/-- Every active plan reaches the sparse members with true split claims on the supplied sheets. -/
theorem arithmetic_complete
    (single : live.front.levels.nonterminalCount = 0 → (split : live.front.stage.Split) →
      SparseOutput Unit (live.front.stage.sparseShape split).drawCount → Batches (original shape))
    (multiple : live.front.levels.nonterminalCount ≠ 0 → (split : live.front.stage.Split) →
      SparseOutput Unit (live.front.stage.sparseShape split).drawCount →
        Batches live.front.stage.extended)
    (sheets : Witness shape) (valid : ((), sheets) ∈ live.front.stage.inputLanguage)
    (one : ∀ h split prologue,
      (((), split), sheets, fun _ => false) ∈ live.front.stage.outputLanguage →
      (single h split prologue).CompleteAt sheets)
    (many : ∀ h split prologue payload,
      (((), split), sheets, payload) ∈ live.front.stage.outputLanguage →
      (multiple h split prologue).CompleteAt (sheets, payload)) :
    (live.arithmetic single multiple).CompleteAt sheets := by
  have fixed := fixed_prefix live.front.stage live.plan.rank live.prime_rows
  have sampled := fun choice => sampled_prefix live.front.stage live.plan.rank choice live.prime_rows
  unfold arithmetic
  dsimp only
  split
  · rename_i terminal
    cases live.plan.prime with
    | fixed =>
      refine single_complete fixed terminal () sheets valid fun out claims => ?_
      refine sparse_complete (bundle := live.front.stage.bundle) sheets _ out.1 _
        (single terminal out.2) ?_
      exact fun prologue => one terminal out.2 prologue claims
    | sampled choice =>
      refine single_complete (sampled choice) terminal () sheets valid fun out claims => ?_
      refine sparse_complete (bundle := live.front.stage.bundle) sheets _ out.1 _
        (single terminal out.2) ?_
      exact fun prologue => one terminal out.2 prologue claims
  · rename_i nonterminal
    cases live.plan.prime with
    | fixed =>
      refine multiple_complete fixed () sheets valid fun out payload claims => ?_
      refine sparse_complete (bundle := live.front.stage.extended) (sheets, payload) _ out.1 _
        (multiple nonterminal out.2) ?_
      exact fun prologue => many nonterminal out.2 prologue payload claims
    | sampled choice =>
      refine multiple_complete (sampled choice) () sheets valid fun out payload claims => ?_
      refine sparse_complete (bundle := live.front.stage.extended) (sheets, payload) _ out.1 _
        (multiple nonterminal out.2) ?_
      exact fun prologue => many nonterminal out.2 prologue payload claims

end LivePlan

end Arithmetic

section LiveOuter

open Interactive Hosted Integer Integer.Records Router.Slots Verifier.Transcript
open private sparse_claims outer_endpoints from
  BinaryJoltQed.Piop.Composition.Proofs.Honest.LiveOuter

variable {shape : Spec.Shape} {inst : Spec.Instance shape}
  {domain : TraceDomain} {oracles : MachineOracles domain}

-- The outer host projects the members to either the original or the extended commitment.
set_option maxHeartbeats 650000 in
/-- The continuation receives true slot, record and optional auxiliary claims on the same data. -/
theorem LivePlan.outer_complete (live : LivePlan inst)
    (tables : MachineTables oracles) (load : Bool) (data : oracles.bundle.Data)
    (extend : oracles.bundle.Data → live.front.stage.extended.Data)
    (split : live.front.stage.Split)
    (prologue : SparseOutput Unit (live.front.stage.sparseShape split).drawCount)
    (lanes : ∀ row cycle, Protocol.Tables.laneResidual Protocol.Encoding.theta
      (tables.witness load data) row cycle = 0)
    (valid : (((), split), extend data) ∈ live.front.stage.outputLanguage)
    (checks : ∀ opcode index, index < live.front.stage.plan.layout.counts opcode →
      SparseChecksHold opcode
        (live.front.stage.plan.recordsOf (live.front.stage.witness (extend data).1) opcode index))
    {rest : HostOutput (outerShape domain.logT) (live.members split prologue).shapes →
      Batches oracles.bundle}
    (continueWith :
      let stage := live.front.stage
      let batch := live.members split prologue
      let draws := (stage.prologueOutput split prologue).2
      ∀ result : HostOutput (outerShape domain.logT) batch.shapes,
        (slotInput (domain := domain) (shapes := batch.shapes) result, data) ∈
          inputLanguage (NativeRouting.configured tables load) →
        (stage.endpoints (nativeShape := outerShape domain.logT) split (stage.sparseShape split)
          draws batch result).Holds stage.plan (stage.plan.recordsOf (stage.witness (extend data).1)) →
        (∀ pending, stage.pendingOpening (nativeShape := outerShape domain.logT) split batch result =
          some pending → pending.Holds (extend data).2) →
        (rest result).CompleteAt data) :
    (outer tables load (projectMembers (bundle := oracles.bundle)
      (extended := live.front.stage.extended) extend (live.members split prologue).members)
      (live.members split prologue).claims rest).CompleteAt data := by
  let stage := live.front.stage
  let draws := (stage.prologueOutput split prologue).2
  let batch := live.members split prologue
  have wellFormed := (configured_routing stage split).1.valid
  have represents := (sparseBatch_exists stage.extended (stage.sparseShape split)
    (stage.sparseInput split) (stage.sourcesForSparse (stage.sparseShape split)) draws
    wellFormed).choose_spec
  have claims := sparse_claims stage split (extend data) () valid checks draws
  have reports := outer_sparse_honest tables load data lanes (extended := stage.extended)
    extend (stage.sparseShape split) (stage.sparseInput split)
    (stage.sourcesForSparse (stage.sparseShape split)) draws batch wellFormed represents claims
  refine Batches.complete_step fun o ho => ?_
  obtain ⟨accepted, kept, output, slots⟩ := reports o ho
  obtain ⟨endpoints, pending⟩ := outer_endpoints stage split (extend data) () valid draws batch
    (outerShape domain.logT) o.2.1.1.1 represents claims output.2.1
  refine ⟨accepted, ?_⟩
  rw [kept]
  exact continueWith _ slots endpoints pending

end LiveOuter

end BinaryJoltQed.Piop.Composition.Configured
