import BinaryJoltQed.Piop.Composition.Proofs.Bridge
import BinaryJoltQed.Piop.Composition.Proofs.Honest.Packed
import BinaryJoltQed.Piop.Integer.Bridge.Defs.Composition
import BinaryJoltQed.Piop.Integer.Proofs.PlacementBridge

/-!
# The bridge on the original commitment

The physical decoder chooses its cycle from the nonzero pointer digits. Registration
reads the same digits. Ranks past the last live record have only the implicit zero digit.
-/

namespace BinaryJoltQed.Piop.Composition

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

variable {bundle : OracleBundle}

/-- The digit widths, spans and cell reader determine the stored indicators at every index. -/
private theorem matched_digits (p : Records.RecordPlacement) (admitted : p.Admitted)
    (positive : 0 < p.ranks) (read : bundle.Data → p.Witness) {time height : ℕ}
    (layout : PointerLayout bundle time height) (ht : time = p.logT)
    (hr : height = Nat.clog 2 p.ranks) (widths : List.ofFn layout.width = p.pointerWidths)
    (sheets : layout.committedSheetsLog = p.logSheets)
    (spans : layout.spans = (pointerRects p).map packedSpan)
    (cells : ∀ data cycle column, layout.cell data cycle column =
      read data (Fin.ofNat _ (column.val / 256)) (Fin.ofNat _ cycle.val) (Fin.ofNat _ column.val)) :
    ∀ data (rank : Fin (2 ^ height)) cycle, p.PointsTo (read data) rank.val cycle →
      ∀ digit entry, layout.stored data rank digit entry =
        if cycle.val / 2 ^ layout.start digit % 2 ^ layout.width digit =
          entry.val + 1 then 1 else 0 := by
  subst time height
  have same : layout = pointerLayout p read admitted positive := by
    cases layout with
    | mk count range width nonempty covers fits size get blocks =>
      change List.ofFn width = p.pointerWidths at widths
      have number : count = p.pointerWidths.length := by rw [← widths, List.length_ofFn]
      change size = p.logSheets at sheets
      change blocks = _ at spans
      subst count size blocks
      have digits : width = p.pointerWidths.get :=
        List.ofFn_injective (widths.trans (List.ofFn_get _).symm)
      subst width
      have original : get = (pointerLayout p read admitted positive).cell := by
        funext data cycle column
        have hit := cells data cycle column
        rw [show Fin.ofNat (2 ^ p.logT) cycle.val = cycle from
          Fin.ext (Nat.mod_eq_of_lt cycle.isLt)] at hit
        exact hit
      subst get
      rfl
  rw [same]
  exact written p read admitted positive

/-- Changing the spelling of the cycle count preserves the native sheet exactly. -/
private theorem trace_reads {t s : ℕ} (same : t = s)
    {trace : Fin (2 ^ t) → Fin 256 → Bool} {native : Fin (2 ^ s) → Fin 256 → Bool}
    (agrees : HEq trace native) :
    ∀ cycle column, trace cycle column = native (Fin.ofNat _ cycle.val) column := by
  subst t
  intro cycle column
  rw [eq_of_heq agrees, show Fin.ofNat (2 ^ s) cycle.val = cycle from
    Fin.ext (Nat.mod_eq_of_lt cycle.isLt)]

/-- No span contains an unallocated rank, so every stored pointer indicator there is false. -/
private theorem outside_pointer (p : Records.RecordPlacement) (sheets : p.Witness)
    (rank : ℕ) (outside : ¬rank < p.ranks) (digit value : ℕ) :
    p.pointerBit sheets rank digit value = false := by
  let start := p.sharedSpans.length + p.upperSpans.length
  let cell := ((p.pointerWidths.take digit).map Protocol.Layout.indicators).sum + value - 1
  let hit : Records.RecordSpan × Spec.Rect → Bool := fun (s, _) =>
    decide (s.first ≤ rank ∧ rank < s.first + 2 ^ s.logRecords ∧
      s.offset ≤ cell ∧ cell < s.offset + 2 ^ s.logWidth)
  dsimp only [Records.RecordPlacement.pointerBit, Records.RecordPlacement.packedBit]
  cases found : (p.pointerSpans.zip (p.rectangles.drop start)).find? hit with
  | none => rfl
  | some pair =>
    obtain ⟨span, rect⟩ := pair
    have bounds := List.find?_some found
    simp only [hit, decide_eq_true_eq] at bounds
    obtain ⟨i, hi⟩ := List.mem_iff_getElem?.mp (List.mem_of_find?_eq_some found)
    have member := List.mem_of_getElem? (List.getElem?_zip_eq_some.mp hi).1
    exact False.elim (outside (span_rank p member (cell := cell) bounds))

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

/-- A decoded live cycle witnesses the indicators at the corresponding physical rank. -/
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
/-- The sheet projection and the physical record reader agree on every live pointer. -/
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
/-- There are no other advice families, so the live pointer count gives parity coverage. -/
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

/-- The bridge and the cycle plan concatenate the same column reads in source order. -/
theorem registered_reads {plan : CyclePlan view} {claims : MEndpoints}
    (order : EndpointOrder plan claims) : ReadPlanMatches order.registeredView plan.reads.get := by
  rw [ReadPlanMatches, List.ofFn_get]
  change (List.finRange view.sourceCount).flatMap (fun i => (plan.source i).reads) =
    (List.finRange view.sourceCount).flatMap (fun i => (plan.source i).sourceId.reads)
  apply List.flatMap_congr
  intro i _
  cases plan.source i <;> simp only [CycleSource.reads, CycleSource.sourceId, SourceId.reads,
    List.ofFn_eq_map]

end LivePlan

end BinaryJoltQed.Piop.Composition
