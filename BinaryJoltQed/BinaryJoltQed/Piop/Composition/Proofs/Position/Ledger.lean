import BinaryJoltQed.Piop.Composition.Proofs.Position.Ids

/-!
# Phase identifiers in verifier order

Each hosted batch has a list of preliminary draws and a round for every coordinate
of the longest window. The header determines the two lengths independently.
-/

namespace BinaryJoltQed.Piop.Composition

open Interactive Hosted Integer.Records Reduce.Ports Protocol Ledger
open private acceptedPlan from BinaryJoltQed.Piop.Integer.Records.Proofs.Selected.Packing

variable {shape : Spec.Shape} {inst : Spec.Instance shape}

/-- RAM contains at least the five register address bits. -/
theorem header_ram_pos (inst : Spec.Instance shape) : 0 < Tables.logKRam (headerWidths shape) := by
  rw [← header_widths inst]
  exact lt_of_lt_of_le (by decide : 0 < 5) (nativeContext inst).dims.ram.1

/-- Native addresses alone fit in sheet zero of the commitment. -/
private theorem native_sheets (inst : Spec.Instance shape) :
    shape.placement.nativeLogSheets shape.logKBytecode shape.logKRam.toNat = 0 := by
  apply Nat.eq_zero_of_le_zero
  apply Nat.clog_le_of_le_pow
  have fits : Layout.Admissible (shape.placement.widths shape.logKBytecode shape.logKRam.toNat) :=
    (Spec.shapeLayout inst).2.1.2.1
  unfold Layout.Admissible Layout.width at fits
  omega

/-- Both family lists skip a family of zero capacity and give each other family the
exponent of its capacity rounded up to a power of two. -/
private theorem occupied_eq (shape : Spec.Shape) :
    occupiedStraddles shape = (occupiedFamilies (headerPorts shape)).map fun f =>
      (f.headerFamily, (headerPorts shape).recordBits f) := by
  suffices ∀ fs : List StraddleFamily,
      (fs.map StraddleFamily.headerFamily).filterMap (fun family =>
        let capacity := shape.records.capacityOf family.recordType
        if capacity = 0 then none else some (family, Nat.clog 2 capacity)) =
      (fs.filter (headerPorts shape).occupied).map fun f =>
        (f.headerFamily, (headerPorts shape).recordBits f) from this [.load, .store]
  intro fs
  induction fs with
  | nil => rfl
  | cons f fs ih =>
    rw [List.map_cons, List.filterMap_cons, List.filter_cons]
    by_cases zero : shape.records.capacityOf f.headerFamily.recordType = 0 <;>
      simp [headerPorts, PortGeometry.recordBits, PortGeometry.shape,
        PortGeometry.recordExponent, zero, ih]

/-- Without an arithmetic plan the selected candidate has no integer suffix. -/
private theorem empty_candidate (inst : Spec.Instance shape) (absent : shape.bitzPlan = none) :
    ∃ choice candidate, Spec.placeCandidate inst.header choice none = some candidate ∧
      candidate.placement = shape.placement := by
  have valid := inst.admitted.bitzPlanValid
  rw [(Spec.acceptedFields inst).1, acceptedPlan inst, absent] at valid
  simp only [Spec.bitzPlanAdmitted, List.isEmpty_iff] at valid
  have zero : (∑ op, inst.header.integerCapacity op) = 0 := by
    apply Finset.sum_eq_zero
    intro op _
    by_contra active
    have mem : op ∈ Spec.presentClasses inst.header.integerCapacity :=
      List.mem_filter.mpr ⟨List.mem_finRange _, decide_eq_true active⟩
    rw [valid] at mem
    contradiction
  have chosen := (Spec.shapeLayout inst).1
  simp only [Spec.selectedPlacement, Option.bind_eq_bind, Option.bind_eq_some_iff, pure,
    zero, ↓reduceIte, Option.some.injEq] at chosen
  obtain ⟨candidate, head, eq⟩ := chosen
  obtain ⟨choice, _, place⟩ := List.mem_filterMap.mp
    (List.mem_mergeSort.mp (List.mem_of_mem_head? head))
  exact ⟨choice, candidate, place, eq⟩

/-- With no segments the allocator leaves the row exponent unchanged. -/
private theorem allocate_empty {logT used : ℕ} {result : ℕ × List Spec.Rect}
    (success : Spec.allocate logT used [] (fun _ => false) = some result) :
    result = (0, []) := by
  by_cases fits : logT ≤ Spec.maxLogRows ∧ used ≤ Layout.width
  · simp [Spec.allocate, fits, guard] at success
    exact success.symm
  · simp [Spec.allocate, fits, guard] at success

/-- A table without any family cannot grow beyond its native sheet. -/
private theorem no_growth (inst : Spec.Instance shape) (absent : shape.bitzPlan = none)
    (noPorts : occupiedFamilies (headerPorts shape) = []) : shape.placement.logSheets = 0 := by
  have empty (family : StraddleFamily) : inst.header.straddlePrefix family.headerFamily = [] := by
    have off : (headerPorts shape).occupied family = false := by
      by_contra! active
      have mem : family ∈ occupiedFamilies (headerPorts shape) :=
        List.mem_filter.mpr ⟨by cases family <;> simp, by simpa using active⟩
      rw [noPorts] at mem
      contradiction
    simp only [headerPorts, bne_eq_false_iff_eq] at off
    have zero : inst.header.familySlots family.headerFamily = 0 := off
    simp [Spec.Header.straddlePrefix, zero, Spec.straddleSegments, Spec.dyadicSpans]
  obtain ⟨⟨key, b, r⟩, candidate, place, eq⟩ := empty_candidate inst absent
  have segments : (Spec.Placement.mk b r 0 none []).segments inst.header = [] := by
    have load : inst.header.straddlePrefix .load = [] := empty .load
    have store : inst.header.straddlePrefix .store = [] := empty .store
    simp [Spec.Placement.segments, Spec.StraddleFamily.all, load, store]
  simp only [Spec.placeCandidate, segments, Option.bind_eq_bind, Option.bind_eq_some_iff,
    pure] at place
  obtain ⟨result, alloc, place⟩ := place
  rw [allocate_empty alloc] at place
  cases place
  rw [← eq]
  rfl

/-- Every port contributes at least its old-value read. -/
private theorem port_count_pos (w : NativeWindows) (occupied : occupiedFamilies w.ports ≠ []) :
    0 < w.portCount := by
  unfold NativeWindows.portCount
  cases eq : occupiedFamilies w.ports with
  | nil => contradiction
  | cons family rest =>
    have old : (PortRead.old : PortRead w.ports family).field ∈ endpointPlan w.ports family := by
      unfold endpointPlan
      apply List.mem_eraseDups.mpr
      apply List.mem_map_of_mem
      simp
    rw [List.map_cons, List.sum_cons]
    exact Nat.add_pos_left (List.length_pos_of_mem old) _

/-- The planned and priced port members use the same record window and optional lane. -/
private theorem port_lengths (shape : Spec.Shape) :
    ((occupiedStraddles shape).flatMap fun entry =>
      straddleDegrees shape entry.1 entry.2).map List.length =
      (plannedPorts (headerPorts shape)).map MemberShape.windowLength := by
  rw [occupied_eq, List.flatMap_map]
  simp only [plannedPorts, portShapes, claimShapes, portMemberClaims, List.map_flatMap]
  apply List.flatMap_congr
  intro family _
  cases family <;>
    simp only [Function.comp_def, straddleDegrees, StraddleFamily.headerFamily,
      ↓reduceIte, List.map_append, List.length_cons, List.length_replicate,
      familyMemberClaims, writeMemberClaims, List.cons_append, List.nil_append,
      List.zipIdx_cons, List.zipIdx_nil, List.map_cons, List.map_nil, hostedClaim,
      linkWeightsMember, linkCountMember, linkTableMember, oneHotMember, groupFlagsMember,
      portTableMember, portAccessMember, portWriteMember, portBoundsMember, portOneHotMember,
      columnMember]
  rfl

/-- The ledger prices the comparison and decoder windows in their host order. -/
private theorem sparse_lengths (sparse : SparseShape) :
    (sparse.blocks.flatMap sparseDegrees ++
      (sparse.auxiliary.map AuxiliaryGeometry.variableCount).toList.map
        fun rounds => List.replicate rounds 2).map List.length =
    (sparseWindows sparse).map MemberShape.windowLength := by
  rw [sparseWindows, List.map_append, List.map_append]
  congr 1
  · rw [List.map_flatMap, List.map_flatMap]
    apply List.flatMap_congr
    intro block _
    cases comparison : SparseShape.hasComparison block.opcode <;>
      cases decoder : SparseShape.hasDecoder block.opcode <;>
      simp [sparseDegrees, blockWindows, comparison, decoder] <;> omega
  · cases sparse.auxiliary <;> simp

/-- The leading linear coefficient of any occupied family requires one link draw. -/
private theorem link_draws (shape : Spec.Shape) :
    let link := (ScheduleInputs.ofShape shape).link
    ((if link.isEmpty then [] else [groupDraw "router.cycles link" link]) ++
      [binaryDraw "router.cycles batching" 1]).length =
      1 + (linkPhase (headerPorts shape)).isSome.toNat := by
  simp only [ScheduleInputs.ofShape, occupied_eq, linkPhase]
  cases occupiedFamilies (headerPorts shape) <;> rfl

/-- Each occupied family has a flag coefficient in the late parameter draw. -/
private theorem port_draws (shape : Spec.Shape) :
    let ports := (ScheduleInputs.ofShape shape).ports
    ([binaryDraw "memory.bytecode folding" 1] ++
      (if ports.isEmpty then [] else [groupDraw "reduce.ports parameters" ports]) ++
      [binaryDraw "memory.bytecode batching" 1]).length =
      2 + (!(occupiedFamilies (headerPorts shape)).isEmpty).toNat := by
  simp only [ScheduleInputs.ofShape, occupied_eq]
  cases occupiedFamilies (headerPorts shape) with
  | nil => rfl
  | cons family rest => cases family <;> rfl

/-- Each port separates the register coefficients from the output point and adds a comparison. -/
private theorem read_draws (shape : Spec.Shape) :
    let comparisons := Memory.Read.portComparisons (memoryPlan (headerPorts shape))
    (memoryReadDraws (BaseParameters.ofShape shape) (ScheduleInputs.ofShape shape).reads ++
      [binaryDraw "memory.read batching" 1]).length =
      if comparisons.isEmpty then 3 else 4 + comparisons.length := by
  have count (fs : List StraddleFamily) :
      ((fs.map (fun f => Memory.Read.PortFamily.mk
        (some ⟨(headerPorts shape).recordBits f + 1, 1⟩) false (f == .store))).filterMap
          Memory.Read.PortFamily.comparison).length = fs.length := by
    induction fs with
    | nil => rfl
    | cons f fs ih => exact congrArg Nat.succ ih
  simp only [ScheduleInputs.ofShape, occupied_eq, memoryPlan, Memory.Read.portComparisons, count]
  cases occupiedFamilies (headerPorts shape) with
  | nil => rfl
  | cons family rest =>
    simp only [straddleReads, List.map_cons, List.isEmpty_cons, Bool.false_eq_true, ↓reduceIte,
      memoryReadDraws, List.filterMap_cons, List.length_append, List.length_cons, List.length_nil,
      List.length_map]
    split <;> simp <;> omega

/-- The phase names use separate consecutive indices for draws and rounds. -/
private theorem batch_ids (batch : Ledger.Batch) (draws : List Draw) (name : String)
    (prices : List Price) :
    (drawPhases batch 0 draws ++ roundPhases batch 0 name prices).map Phase.id =
      hostedIds batch draws.length prices.length := by
  rw [List.map_append, hostedIds]
  congr 1
  · rw [drawPhases, List.map_map, List.range_eq_range', ← List.zipIdx_map_snd 0 draws,
      List.map_map]
    rfl
  · rw [roundPhases, List.map_map, List.range_eq_range', ← List.zipIdx_map_snd 0 prices,
      List.map_map]
    rfl

/-- The merged host has one round per coordinate of its longest window. -/
private theorem host_ids (batch : Ledger.Batch) (draws : List Draw) (name : String)
    (rounds degree : ℕ) (members : List (List ℕ)) :
    (drawPhases batch 0 draws ++ hostedRoundPhases batch name rounds degree members).map
      Phase.id = hostedIds batch draws.length ((members.map List.length).foldr max rounds) := by
  rw [hostedRoundPhases, batch_ids]
  simp only [List.length_map, hostedDegrees, List.length_ofFn, List.foldr_map]

/-- Copies of the native window leave the number of rounds unchanged. -/
private theorem repeated_rounds (rounds n : ℕ) (window : List ℕ) (length : window.length = rounds) :
    ((List.replicate n window).map List.length).foldr max rounds = rounds := by
  induction n with
  | zero => rfl
  | succ n ih => rw [List.replicate_succ, List.map_cons, List.foldr_cons, ih, length, max_self]

/-- The cycle router and the slot router each keep their native round count. -/
private theorem router_ids (inst : Spec.Instance shape) :
    let schedule := ScheduleInputs.ofShape shape
    (routerSlotsPhases (schedule.hosted .routerSlots)).map Phase.id ++
      (routerCyclesPhases (BaseParameters.ofShape shape) schedule.link
        (schedule.hosted .routerCycles)).map Phase.id =
    (headerWindows shape ⟨inst⟩).routerIds := by
  intro schedule
  rw [routerSlotsPhases, routerCyclesPhases, host_ids, host_ids, link_draws]
  have slots : (List.replicate 6 2 ++ List.replicate 11 (1 : ℕ)).length = 17 := by decide
  simp only [schedule, ScheduleInputs.ofShape, BaseParameters.ofShape,
    repeated_rounds 17 _ _ slots, repeated_rounds _ _ _ (List.length_replicate ..)]
  rfl

/-- Deferral requires a family claim, which is always present when the table grows. -/
private theorem opening_ids (inst : Spec.Instance shape) (families : ℕ)
    (growth : 0 < shape.placement.logSheets → 0 < families) :
    let w := headerWindows shape ⟨inst⟩
    (((ScheduleInputs.ofShape shape).openColumnRounds.map openColumnsPhases).getD []).map
      Phase.id = if w.deferred families then hostedIds .openColumns 2 (8 + w.sheets) else [] := by
  intro w
  have deferred : w.deferred families = decide (0 < shape.placement.logSheets) := by
    unfold NativeWindows.deferred
    by_cases more : 0 < shape.placement.logSheets
    · rw [ite_eq_right (growth more).ne']
      rfl
    · change (_ && decide (0 < shape.placement.logSheets)) = _
      simp [more]
  rw [deferred]
  simp only [ScheduleInputs.ofShape, native_sheets inst, decide_eq_true_eq]
  split
  · rw [Option.map_some, Option.getD_some, openColumnsPhases, batch_ids, List.length_replicate]
    rfl
  · rfl

/-- The record member precedes the ports and uses the padded rank exponent. -/
private theorem bytecode_ids (inst : Spec.Instance shape) (records : List MemberShape)
    (windows : ((ScheduleInputs.ofShape shape).bridge.toList.map BridgePlan.degrees).map
      List.length = records.map MemberShape.windowLength) :
    let schedule := ScheduleInputs.ofShape shape
    let w := headerWindows shape ⟨inst⟩
    (memoryBytecodePhases (BaseParameters.ofShape shape) schedule.ports
      (schedule.hosted .memoryBytecode)).map Phase.id =
    hostedIds .memoryBytecode (2 + (!(occupiedFamilies w.ports).isEmpty).toNat)
      (w.byteRounds records) := by
  intro schedule w
  rw [memoryBytecodePhases, host_ids, port_draws]
  have bytecode : Tables.logKBytecode w.widths = shape.logKBytecode :=
    (Spec.shapeLayout inst).2.1.2.2.2
  have lengths : (schedule.hosted .memoryBytecode).map List.length =
      (records ++ plannedPorts w.ports).map MemberShape.windowLength := by
    rw [List.map_append, ← windows, ← show headerPorts shape = w.ports from rfl, ← port_lengths]
    rw [← List.map_append]
    rfl
  rw [lengths, List.foldr_map, NativeWindows.byteRounds, bytecode]
  rfl

/-- The three memory batches and the cycle reduction end with the selected opening. -/
private theorem memory_ids (inst : Spec.Instance shape) (records : List MemberShape) (integer : ℕ)
    (windows : ((ScheduleInputs.ofShape shape).bridge.toList.map BridgePlan.degrees).map
      List.length = records.map MemberShape.windowLength)
    (growth : 0 < shape.placement.logSheets → 0 < integer + (headerWindows shape ⟨inst⟩).portCount) :
    let p := BaseParameters.ofShape shape
    let inputs := ScheduleInputs.ofShape shape
    (memoryReadPhases p inputs.reads (inputs.hosted .memoryRead)).map Phase.id ++
      ((memoryValuePhases p (inputs.hosted .memoryValue)).map Phase.id ++
      ((memoryBytecodePhases p inputs.ports (inputs.hosted .memoryBytecode)).map Phase.id ++
      ((reduceCyclesPhases p (inputs.hosted .reduceCycles)).map Phase.id ++
      ((inputs.openColumnRounds.map openColumnsPhases).getD []).map Phase.id))) =
    (headerWindows shape ⟨inst⟩).memoryIds records integer := by
  intro p inputs
  rw [bytecode_ids inst records windows, opening_ids inst _ growth,
    memoryReadPhases, memoryValuePhases, reduceCyclesPhases, host_ids, host_ids, host_ids,
    read_draws]
  have ram : Tables.logKRam (headerWindows shape ⟨inst⟩).widths = shape.logKRam.toNat :=
    (Spec.shapeLayout inst).2.1.2.2.1
  have reduce : ((inputs.hosted .reduceCycles).map List.length).foldr max p.logT = p.logT := by
    simp only [inputs, ScheduleInputs.ofShape, p, BaseParameters.ofShape]
    split <;> simp
  rw [reduce, NativeWindows.memoryIds, ram, NativeWindows.finalIds]
  rfl

/-- The outer round count depends only on the lengths of the sparse windows. -/
private theorem outer_ids (shape : Spec.Shape) (members : List MemberShape)
    (lengths : ((ScheduleInputs.ofShape shape).hosted .spartanOuter).map List.length =
      members.map MemberShape.windowLength) :
    (spartanOuterPhases (BaseParameters.ofShape shape)
      ((ScheduleInputs.ofShape shape).hosted .spartanOuter)).map Phase.id =
    hostedIds .spartanOuter 2 (hostRounds (outerShape shape.logT) members) := by
  rw [spartanOuterPhases, host_ids, lengths, List.foldr_map]
  rfl

/-- Empty arithmetic and port families introduce no bridge or opening phases. -/
theorem empty_ledger_ids (inst : Spec.Instance shape) (absent : shape.bitzPlan = none) :
    (ledger shape (ScheduleInputs.ofShape shape)).map Phase.id =
      (headerWindows shape ⟨inst⟩).emptyIds := by
  let schedule := ScheduleInputs.ofShape shape
  have integer : shape.placement.integer = none := by
    obtain ⟨⟨key, b, r⟩, candidate, place, eq⟩ := empty_candidate inst absent
    simp only [Spec.placeCandidate, Option.bind_eq_bind, Option.bind_eq_some_iff, pure] at place
    obtain ⟨_, _, place⟩ := place
    cases place
    rw [← eq]
  have bridge : schedule.bridge = none := by
    simp only [schedule, ScheduleInputs.ofShape, integer, Option.map_none]
  have sparse : sparseProloguePhases schedule = [] := by
    simp only [sparseProloguePhases, schedule, ScheduleInputs.ofShape, absent]
    rfl
  have outer : (schedule.hosted .spartanOuter).map List.length = [].map MemberShape.windowLength :=
    by simp [schedule, ScheduleInputs.ofShape, absent]
  have growth : 0 < shape.placement.logSheets → 0 < 0 + (headerWindows shape ⟨inst⟩).portCount := by
    intro more
    rw [zero_add]
    apply port_count_pos
    intro empty
    exact more.ne' (no_growth inst absent empty)
  have memory := memory_ids inst [] 0 (by rw [bridge]; rfl) growth
  dsimp only [schedule] at bridge sparse
  unfold ledger
  simp only [List.map_append, List.append_assoc, absent, Option.map_none, Option.getD_none,
    sparse, bridge, Option.toList_none, List.flatMap_nil, List.nil_append,
    outer_ids shape [] outer, memory, NativeWindows.emptyIds]
  rw [← List.append_assoc ((routerSlotsPhases _).map Phase.id) _ _, router_ids inst]
  rfl

/-- The front and both hosted windows agree with the live plan of the admitted header.
`crates/binary-jolt-verifier/src/bitz/piop/layout.rs::IntegerLayout::m_blocks` -/
theorem LivePlan.ledger_ids (live : LivePlan inst)
    (layout : live.sparse.layout = live.plan.boundLayout inst.header.integerCapacity inst.header.integerCount)
    (aux : auxiliaryVariables live.plan =
      live.sparse.shape.auxiliary.map AuxiliaryGeometry.variableCount) :
    (ledger shape (ScheduleInputs.ofShape shape)).map Phase.id = live.ids := by
  let schedule := ScheduleInputs.ofShape shape
  let records := recordWindows shape live.integer live.sparse
  let bridge := bridgePlan shape.logT live.integer live.sparse.layout.classBlocks
  have blocks : live.sparse.shape.blocks =
      (live.plan.boundLayout (shape.header 0).integerCapacity (shape.header 0).integerCount).classBlocks :=
    congrArg MLayout.classBlocks layout
  have placed : schedule.bridge = some bridge := by
    simp only [schedule, ScheduleInputs.ofShape, live.placed, live.selected, Option.map_some,
      Option.getD_some, ← blocks]
    rfl
  have outer : (schedule.hosted .spartanOuter).map List.length =
      (sparseWindows live.sparse.shape).map MemberShape.windowLength := by
    simp only [schedule, ScheduleInputs.ofShape, live.selected, Option.map_some,
      Option.getD_some, Option.bind_some, ← blocks, aux]
    exact sparse_lengths _
  have covered : (schedule.bridge.toList.flatMap coveragePhases).map Phase.id =
      coverageIds records.logRecords := by
    rw [placed]
    change (coveragePhases bridge ++ []).map Phase.id = coverageIds bridge.logRecords
    rw [List.append_nil, coveragePhases, coverageIds]
    split <;> rfl
  have pointer : (schedule.bridge.toList.flatMap pointerCertificatePhases).map Phase.id =
      [bridgeId .pointerCertificate] := by rw [placed]; rfl
  have windows : (schedule.bridge.toList.map BridgePlan.degrees).map List.length =
      [records.member].map MemberShape.windowLength := by
    rw [placed]
    simp only [Option.toList_some, List.map_cons, List.map_nil, BridgePlan.degrees,
      List.length_replicate]
    rfl
  have memory := memory_ids inst [records.member] (records.mirrors + 1 + records.advice)
    windows (by intro; omega)
  dsimp only [schedule] at covered pointer
  unfold ledger LivePlan.ids NativeWindows.registeredIds
  simp only [List.map_append, List.append_assoc, live.selected, Option.map_some, Option.getD_some,
    outer_ids shape _ outer, covered, pointer, memory]
  rw [← List.append_assoc ((routerSlotsPhases _).map Phase.id) _ _, router_ids inst]
  rfl

end BinaryJoltQed.Piop.Composition
