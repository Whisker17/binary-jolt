import BinaryJoltQed.Piop.Composition.Proofs.Honest.Advice
import BinaryJoltQed.Piop.Integer.Proofs.Placement

/-!
# The physical decoder on the honest sheets

The class-local packed decoder recovers each committed record in its original class.
This gives the geometry contract for the very sheets used by the arithmetic front.
-/

namespace BinaryJoltQed.Piop.Composition

open Integer Integer.Records Spec Rv64i
open private unique_target positive_wide covered_span from BinaryJoltQed.Piop.Integer.Records.Proofs.Witness.Packing
open private grid_entry from BinaryJoltQed.Piop.Composition.Proofs.Honest.Port.Rows
open private HonestPlacement.liveChecks from BinaryJoltQed.Piop.Integer.Proofs.Placement

variable {shape : Spec.Shape} {inst : Instance shape} (live : LivePlan inst)
  (table : Fin (2 ^ shape.logT) → Fin 256 → Bool)
  (straddles : List StraddleRecord) (integer : List Constraints.Run.MRecord)

/-- A high bit in a separate upper word uses the rank among wide records, with no padding gaps. -/
theorem LivePlan.upper_bit (op : MOpcode) (index cell : ℕ)
    (active : index < live.front.packing.placement.counts op) (wide : op.width = 64)
    (mixed : live.front.packing.placement.mixed)
    (plain : live.front.packing.placement.interleaved = false) (hc : cell < 32) :
    let p := live.front.packing.placement
    p.packedBit (inst.placeRecords table straddles integer) p.upperSpans p.sharedSpans.length
      (p.recordRanks op index).2 cell =
        inst.recordBit straddles integer (.advice (p.recordRanks op index).1 (32 + cell)) := by
  intro p
  obtain ⟨lookup, valid⟩ := upper_lookup p live.placement_admitted
  have upper : p.upperSpans = Integer.Records.recordSpans p.wideCount (2 ^ 5) := by
    simp [RecordPlacement.upperSpans, show p.mixed = true from mixed,
      show p.interleaved = false from plain]
  have layout : live.integer.upper = some (p.wideCount, 5) := by
    rw [live.integer_dimensions.2.2.2, mixed, plain]
    rfl
  have words : (Spec.recordSpans (List.range live.integer.ranks)).length = p.sharedSpans.length := by
    simp only [Spec.recordSpans, live.integer_dimensions.2.1, shared_spans, List.length_map,
      List.length_range, p]
  have slot := (valid op index active wide).1
  have cell : cell < 2 ^ 5 := lt_of_lt_of_eq hc (by norm_num)
  have entry := congrArg (Option.map Prod.snd) (live.upper_entry op index active wide)
  rw [← List.getElem?_map, Option.map_some] at entry
  refine live.packed_entry table straddles integer _ _ _ _ _ ?_ ?_
  · rw [upper]
    exact covered_span slot cell
  intro i span found
  rw [upper] at found
  obtain ⟨names, hit, read⟩ := upper_names _ p.wideCount 32 entry slot cell i span found
  refine ⟨names, ?_, read⟩
  rw [integerCells, List.append_assoc,
    List.getElem?_append_right (by simp only [List.length_map, words]; exact Nat.le_add_right _ _),
    List.length_map, words, Nat.add_sub_cancel_left, layout, live.half_width mixed]
  simp only [Option.toList_some, List.flatMap_cons, List.flatMap_nil, List.append_nil]
  rw [List.getElem?_append_left]
  · exact hit
  · exact (List.getElem?_eq_some_iff.mp hit).choose

/-- A bit below the opcode width uses the corresponding shared or upper word cell. -/
private theorem advice_cell (p : RecordPlacement) (sheets : p.Witness)
    (op : MOpcode) (index bit : ℕ) (low : bit < op.width) :
    (p.advice sheets op index).getLsbD bit =
      if p.interleaved then
        p.packedBit sheets p.sharedSpans 0 (p.recordRanks op index).1 (2 * (bit % 32) + bit / 32)
      else if p.mixed && 32 ≤ bit then
        p.packedBit sheets p.upperSpans p.sharedSpans.length (p.recordRanks op index).2 (bit - 32)
      else p.packedBit sheets p.sharedSpans 0 (p.recordRanks op index).1 bit := by
  have width : op.width ≤ 64 := by cases op <;> simp [MOpcode.width]
  unfold RecordPlacement.advice
  rw [Protocol.getLsbD_boolWord _ ⟨bit, low.trans_le width⟩]
  dsimp only
  rw [ite_eq_right (not_le.mpr low)]

/-- The decoder truncates at the opcode width and reads every lower bit from the assigned cell. -/
private theorem advice_read {index : ℕ} {record : Constraints.Run.MRecord}
    (active : index < live.front.packing.placement.counts record.op)
    (found : (integer.filter fun r => r.op = record.op)[index]? = some record) :
    let p := live.front.packing.placement
    (p.advice (inst.placeRecords table straddles integer) record.op index).setWidth
      (Constraints.Run.MOp.width record.op) = record.committed.advice := by
  intro p
  let op : MOpcode := record.op
  have entry := live.rank_entry active
  have rank := live.rank_bound entry
  have stored (i : ℕ) :
      inst.recordBit straddles integer (.advice (p.recordRanks op index).1 i) =
        record.committed.advice.getLsbD i := by
    simp only [Instance.recordBit, show inst.integerRanks[(p.recordRanks op index).1]? =
      some (op, index) from entry, Option.bind_some, show (integer.filter
      fun r => r.op = op)[index]? = some record from found, Option.any_some]
  apply BitVec.eq_of_getLsbD_eq
  intro bit hb
  have low : bit < op.width := hb
  have width : op.width = 64 ∨ op.width = 32 := by cases op <;> simp [MOpcode.width]
  have bound : bit < 64 := by omega
  rw [BitVec.getLsbD_setWidth, decide_eq_true hb, Bool.true_and,
    advice_cell p (inst.placeRecords table straddles integer) op index bit low]
  by_cases inter : p.interleaved
  · have mixed := (live.placement_admitted.2.2.2.2.2.2.1.2.2.1 inter).1
    have stride : p.wordLogStride = 6 := by
      have h : p.mixed = true := mixed
      simp [RecordPlacement.mixed] at h
      simp [RecordPlacement.wordLogStride, h.1, inter]
    rw [ite_eq_left inter, live.shared_bit table straddles integer _ _ rank
      (by rw [stride]; omega), ite_eq_left inter, stored]
    congr 1
    omega
  rw [ite_eq_right inter]
  by_cases split : p.mixed && decide (32 ≤ bit)
  · obtain ⟨mixed, top⟩ := Bool.and_eq_true_iff.mp split
    have high := of_decide_eq_true top
    have wide : op.width = 64 := by omega
    rw [ite_eq_left split, live.upper_bit table straddles integer op index _ active wide
      mixed (Bool.eq_false_iff.mpr inter) (by omega), Nat.add_sub_of_le high]
    exact stored bit
  · have fitsCell : bit < 2 ^ p.wordLogStride := by
      by_cases top : 32 ≤ bit
      · have single : p.mixed = false := by simpa [top] using split
        have wide : op.width = 64 := by omega
        have nz : p.wideCount ≠ 0 := positive_wide live.placement_admitted op index active wide
        simp [RecordPlacement.wordLogStride, nz, single, bound]
      · unfold RecordPlacement.wordLogStride
        split <;> omega
    rw [ite_eq_right split, live.shared_bit table straddles integer _ _ rank fitsCell,
      ite_eq_right inter]
    exact stored bit

/-- A live record with a valid pointer decodes to the unique indicated cycle. -/
private theorem pointer_of_points {p : RecordPlacement} (admitted : p.Admitted) (sheets : p.Witness)
    (op : MOpcode) (index : ℕ) (cycle : Fin (2 ^ p.logT))
    (rank : (p.recordRanks op index).1 < p.ranks)
    (points : p.PointsTo sheets (p.recordRanks op index).1 cycle) :
    p.pointer sheets op index = cycle := by
  have existsCycle : ∃ c, p.PointsTo sheets (p.recordRanks op index).1 c := ⟨cycle, points⟩
  rw [RecordPlacement.pointer, dite_eq_left existsCycle]
  exact unique_target p admitted sheets rank existsCycle.choose_spec points

/-- The class-local decoder follows the unique cycle pointer and recovers the committed advice. -/
private theorem packed_read {op : MOpcode} {index : ℕ} {record : Constraints.Run.MRecord}
    (active : index < live.front.packing.placement.counts op) (same : record.op = op)
    (found : (integer.filter fun r => r.op = op)[index]? = some record)
    (bound : record.cycle < 2 ^ shape.logT) :
    Bridge.packedRecord live.front.packing (inst.placeRecords table straddles integer) op index =
      record.committed := by
  subst op
  let sheets := inst.placeRecords table straddles integer
  have entry := live.rank_entry active
  have points := live.points_to table straddles integer entry found bound
  have pointer := pointer_of_points live.placement_admitted sheets record.op index
    ⟨record.cycle, bound⟩ (live.rank_bound entry) points
  have advice := advice_read live table straddles integer active found
  exact congrArg₂ (fun cycle word => Constraints.Run.CommittedMRecord.mk cycle record.op word)
    (congrArg Fin.val pointer) advice

/-- Grouping the records by opcode changes only the order of their committed projections. -/
theorem LivePlan.packed_lawful :
    live.front.stage.plan.geometry.Lawful (2 ^ Protocol.Tables.logKRam inst.admitted.widths) := by
  obtain ⟨admitted, lawful⟩ := selected_lawful inst
  refine ⟨admitted, ?_⟩
  intro table straddles integer spare fits representable
  have projected := lawful table straddles integer spare fits representable
  refine ⟨projected.native, projected.straddle, ?_⟩
  apply List.Perm.trans _ ((groupedInteger integer).map Constraints.Run.MRecord.committed)
  apply List.Perm.of_eq
  rw [List.map_flatMap]
  change (MOpcode.all.flatMap fun op => (List.range (live.sparse.layout.counts op)).map
      (Bridge.packedRecord live.front.packing (inst.placeRecords table straddles integer) op)) = _
  apply List.flatMap_congr
  intro op _
  have length : (integer.filter fun r => r.op = op).length = live.sparse.layout.counts op :=
    (fits.1 op).trans (congrFun live.valid.population op)
  rw [← List.filterMap_eq_map]
  apply filterMapRange _ _ _ _ length.le
  intro i active
  have bound := active.trans_eq length.symm
  have found := List.getElem?_eq_getElem bound
  obtain ⟨member, same⟩ := List.mem_filter.mp (List.getElem_mem bound)
  rw [found, Option.map_some]
  exact congrArg some (packed_read live table straddles integer
    (active.trans_eq (live.valid.census op)) (of_decide_eq_true same) found
    (representable.2 _ member))

/-- The packed front uses the original honest witness, including the native and straddle bits. -/
theorem LivePlan.packed_execution {sheets : Witness shape} (input : HonestProverInput inst sheets) :
    ∃ execution : HonestPlacement live.front.stage.plan, execution.witness = sheets := by
  obtain ⟨execution, placed⟩ := live.honestPlacement input
  exact ⟨⟨execution.program, execution.window, execution.finalState, execution.table,
    execution.straddle, execution.integer, execution.valid, execution.windowFlag, execution.runs,
    execution.encoding, live.packed_lawful, execution.nativeColumns, execution.counts,
    execution.straddleFit⟩, placed⟩

/-- The arithmetic stage accepts these sheets and the live classes pass their sparse checks. -/
theorem LivePlan.arithmetic_input {sheets : Witness shape} (input : HonestProverInput inst sheets) :
    ((), sheets) ∈ live.front.stage.inputLanguage ∧
    ∀ op i, i < live.front.stage.plan.layout.counts op →
      SparseChecksHold op (live.front.stage.plan.recordsOf sheets op i) := by
  obtain ⟨execution, placed⟩ := live.packed_execution input
  refine ⟨(honestPlacement_stage live.front.stage execution () sheets placed.symm trivial).2, ?_⟩
  rw [← placed]
  exact fun op i active => (HonestPlacement.liveChecks execution op i active).2

end BinaryJoltQed.Piop.Composition
