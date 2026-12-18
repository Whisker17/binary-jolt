import BinaryJoltQed.Piop.Composition.Configured.Proofs.Base.Router
import BinaryJoltQed.Piop.Composition.Configured.Proofs.Base.Native
import BinaryJoltQed.Piop.Composition.Configured.Proofs.Base.Packing
import BinaryJoltQed.Piop.Composition.Proofs.Honest.Live

/-!
# Completeness of the empty and live schedules in each configuration

These lemmas prove that the honest prover passes the configured batches, both when the M
schedule is empty and when a live plan gathers records, for both Memory router widths.
-/

namespace BinaryJoltQed.Piop.Composition.Configured

section

open Interactive Interaction PFunctor.FreeM Spec Ledger
open OracleComp Reduce.Cycles Openings Verifier.Transcript Memory Reduce.Ports
open Router Integer.Bridge Hosted
variable {bundle : OracleBundle} {admitted : Verifier.Admitted} {view : TableView admitted bundle}
  {geometry : PortGeometry} {native : Bytecode.NativeConfiguration admitted}

open private empty_prefix empty_preparation ports_only_honest port_reports from
  BinaryJoltQed.Piop.Composition.Proofs.Honest.Empty

variable {shape : Shape} {inst : Instance shape} {sheets : Witness shape}

-- The two dependent router outputs carry the same cycle point through the empty preparation.
set_option maxHeartbeats 700000 in
/-- The empty branch reaches bytecode with honest memory reports and the drawn link targets. -/
private theorem empty_through_routers (honest : HonestProverInput inst sheets)
    (scope : shape.configuration.InScope = true)
    (afterMemory :
      let admitted := nativeContext inst
      let native := nativeConfiguration inst
      let rows := native_rows inst
      let view := traceView shape admitted
      let geometry := PortGeometry.ofAdmitted inst.admitted
      let placement := portPlacement rows view rfl geometry rfl
      let trace : (original shape).Data → BitTable admitted := fun data cycle =>
        data ⟨0, Nat.two_pow_pos _⟩ (Fin.cast (congrArg (2 ^ ·) rows.1) cycle)
      ∀ (input : Cycles.Input admitted) (linked : Cycles.LinkedStatement Unit (linkPhase geometry))
        (point : Fin admitted.logT → F128),
        let batch := withoutGather native trace inst.decodeStraddle placement input
        let values := batch.batch.openingAt linked point sheets
        let router := routerClaims geometry input point values.1 linked values.2
        batch.pendingLinks input.slotPoint linked.links sheets →
        PortRecords (placement.tables sheets) (inst.decodeStraddle sheets) →
        PortCensus (placement.tables sheets) (inst.decodeStraddle sheets) →
        (valueTables native placement).trace sheets = fieldTable (trace sheets) →
        ∀ claims : MemoryClaims native placement,
          claims.router = router →
          claims.reads.p = (fun index => router.slot (Fin.castLE (by decide) index)) →
          (claims.read, sheets) ∈ Read.configuredOutputLanguage (readConfig native) (original shape)
            trace (memoryPlan geometry) (readHooks native placement) →
          (Value.pendingOutput (valueView native placement router) (claims.reads, claims.value),
            sheets) ∈ Value.outputLanguage (valueTables native placement) →
          (emptyBytecode scope native rows trace placement (families_enabled inst)
            (.original (originalAccess view)) claims).CompleteAt sheets) :
    (emptyBatches inst scope).CompleteAt sheets := by
  unfold emptyBatches
  extract_lets admitted native rows view geometry placement trace tables load routing
  have same := original_trace rows.1 sheets
  have checked := nativeChecks honest scope rows (trace sheets) same
  obtain ⟨ports, census, writes⟩ := portRecords honest scope rows (trace sheets) same placement rfl rfl
    (port_rectangles rows rfl rfl) sheets (fun _ _ => rfl)
  refine empty_prefix tables load sheets _ checked.lanes fun slots reported => ?_
  let input : Cycles.Input admitted := ⟨slots.input.cyclePoint, slots.claims.slotPoint,
    fun index => slots.claims.folds (Cycles.memberCatalogueRouter index)⟩
  have equations := checked.equations 0
  have families := honest_links (bundle := original shape) native geometry
    (congrArg PortGeometry.logCycles placement.dimensions) trace inst.decodeStraddle
    placement.tables input false sheets equations.bytecodeRow equations.straddleRecords ports
  have valid := withoutGather_input native trace inst.decodeStraddle placement slots sheets
    reported families
  refine Batches.complete_step fun o ho => ?_
  obtain ⟨accepted, kept, linked, point, result, pending⟩ :=
    withoutGather_complete native trace scope rows id input placement sheets valid o ho
  refine ⟨accepted, ?_⟩
  rw [kept, result]
  let batch := withoutGather native trace inst.decodeStraddle placement input
  let values := batch.batch.openingAt linked point sheets
  let router := routerClaims geometry input point values.1 linked values.2
  have sameTrace := native_sheet placement rows sheets (trace sheets) same rfl (fun _ _ => rfl)
  have active := honest_disjoint native placement (trace sheets) _ sheets ports checked.disjoint
  have compared := honest_comparisons native placement (trace sheets) _ sheets ports
    equations.straddleRecords writes
  have read := memory_input native placement trace router sheets (inst.decodeStraddle sheets)
    rfl writes active compared equations.outputs checked.protection
  refine empty_preparation (bundle := original shape) sheets router rfl _ ?_
  exact memory_complete trace router _ sheets sameTrace read
    (afterMemory input linked point pending ports census sameTrace)

-- Reducing the port schedule compares nested casts on the dependent list of member windows.
set_option maxRecDepth 4096 in
-- The output of the port phase fixes both the public windows and the hosted member types.
set_option maxHeartbeats 900000 in
/-- A bytecode batch without integer members sends its address and port openings to reduction. -/
private theorem empty_bytecode_complete (scope : shape.configuration.InScope = true)
    (rows : NativeRows inst native) (trace : bundle.Data → BitTable admitted)
    (placement : PortPlacement geometry view)
    (occupied : (schedule placement).occupied = true → native.configuration.zicclsm = true)
    (opening : LastOpening view)
    (claims : MemoryClaims native placement) (data : bundle.Data)
    (binary : placement.Binary data)
    (address : (claims.bytecode ⟨false, (schedule placement).occupied⟩, trace data) ∈
      Bytecode.configuredInputLanguage admitted native ⟨false, (schedule placement).occupied⟩)
    (ports : (claims.ports, data) ∈ (schedule placement).inputLanguage)
    (next : ∀ (output : Bytecode.ConfiguredOutput admitted native
        ⟨false, (schedule placement).occupied⟩) (tensors : List (TensorClaim view)),
      output.points = (claims.bytecode ⟨false, (schedule placement).occupied⟩).base.points →
      (output, trace data) ∈ Bytecode.configuredOutputLanguage admitted native
        ⟨false, (schedule placement).occupied⟩ →
      PortClaimsHold view data tensors →
      (claims.reduction output none [] tensors opening).CompleteAt data) :
    (emptyBytecode scope native rows trace placement occupied opening claims).CompleteAt data := by
  unfold emptyBytecode
  extract_lets host input
  refine Batches.complete_step fun o ho => ?_
  obtain ⟨accepted, kept, saved, valid, parameters, reports⟩ :=
    ports_only_honest host input data ⟨address, trivial, ports⟩ o ho
  refine ⟨accepted, ?_⟩
  rw [kept]
  refine next _ _ ?_ valid ?_
  · exact congrArg (fun x : host.batch.Input => x.native.base.points) saved
  · let out : host.batch.Output := o.2.1.1.1
    let params := out.2.2.1
    have fixed : params.1 = claims.ports := parameters.trans
      (congrArg (fun x : host.batch.Input => x.ports) saved)
    have portTruth := port_reports placement params (host.batch.native out.1 out.2.1)
      data binary out.2.2.2 reports
    rw [fixed] at portTruth
    exact portTruth

-- Specializing the reduction at the original bundle unfolds the two dependent router reports.
set_option maxHeartbeats 1400000 in
/-- An empty integer census leaves only the native and straddle claims at the last reduction. -/
theorem empty_complete (honest : HonestProverInput inst sheets)
    (scope : shape.configuration.InScope = true) (empty : shape.bitzPlan = none) :
    (emptyBatches inst scope).CompleteAt sheets := by
  apply empty_through_routers honest scope
  intro admitted native rows view geometry placement trace input linked point batch values router
    pending ports census sameTrace claims reported bits reads memoryValues
  rw [← reported] at bits memoryValues
  have same := original_trace rows.1 sheets
  have equations := (nativeChecks honest scope rows (trace sheets) same).equations 0
  let occupancy : Bytecode.Occupancy := ⟨false, (schedule placement).occupied⟩
  obtain ⟨mirrors, advice, straddle⟩ :=
    bytecode_selectors native trace inst.decodeStraddle placement claims sheets input point linked
      false occupancy reported rfl rfl equations.chunksOneHot
      (fun _ => empty_advice honest empty rows (trace sheets) same equations.bytecodeRow)
  have nativeValuesEq : claims.router.values = nativeValues native (inst.decodeStraddle sheets)
      claims.router.slot claims.router.cycle (trace sheets) := by
    rw [reported]
    rfl
  have address := memory_bytecode_input native trace inst.decodeStraddle placement claims
    occupancy sheets sameTrace nativeValuesEq reads memoryValues equations.entryPc
    equations.finalRow mirrors advice straddle
  have portInput := honest_port_input native placement trace inst.decodeStraddle claims sheets
    input point linked false reported pending bits ports census reads memoryValues
  have binary : placement.Binary sheets := by
    intro j z
    change (if cell (shape := shape) sheets j.val z.val then (1 : F128) else 0) = 0 ∨
      (if cell (shape := shape) sheets j.val z.val then (1 : F128) else 0) = 1
    split <;> simp
  refine empty_bytecode_complete scope rows trace placement (families_enabled inst)
    _ claims sheets binary address portInput
    fun output tensors points checked valid => ?_
  have canonical := native_openings native trace inst.decodeStraddle placement claims output
    sheets sameTrace bits points nativeValuesEq reads memoryValues checked
  have first : (fun j => sheetZero (view.traceRow sheets j)) = fieldTable (trace sheets) :=
    sameTrace
  refine claims.complete_reduction output none [] tensors _ sheets rfl ?_ ?_ ?_ ?_ ?_
  · rw [first]
    exact canonical
  · rw [first]
    exact equations.chunksOneHot
  · rw [reported]
    have columns := reported_columns (bundle := original shape) geometry native trace
      inst.decodeStraddle placement.tables input sheets point values.1 linked values.2 none
      rfl rfl (by simp)
    intro c present
    have value := columns c present
    rw [← first] at value
    exact value
  · intro c member
    exact (valid c member).symm
  · exact original_agrees native rows

end

section

open Interactive Integer Integer.Records Integer.Bridge Hosted Verifier.Transcript
open private MachineProofs.source_eq from BinaryJoltQed.Piop.Integer.Bridge.Proofs.Bridge.Machine
open private MachineProofs.nativeRecord MachineProofs.native_record MachineProofs.native_record_eq
  from BinaryJoltQed.Piop.Integer.Bridge.Proofs.CommittedFront

variable {shape : Spec.Shape} {inst : Spec.Instance shape} (live : LivePlan inst)
  {bundle : OracleBundle} {view : BridgeView bundle} {read : bundle.Data → Witness shape}

/-- The live tile lookup in the registered view is the arithmetic layout's rank lookup. -/
private theorem bridge_tiles (matched : live.Matches read view) :
    view.registration.placement.tiles = recordTiles live.front.stage.plan.layout.counts := by
  rw [view.registration.placement.admitted.2.2.2, matched.commitment.counts, tiles_eq live]

/-- The arithmetic record at a live rank uses the same operands and flags as its virtual reads. -/
private theorem live_record (matched : live.Matches read view) (data : bundle.Data)
    (input : HonestProverInput inst (read data)) (split : live.front.stage.Split)
    (rank : Fin (2 ^ view.logRecords)) (active : rank.val < view.live)
    (op : MOpcode) (i : ℕ) (found : live.front.stage.plan.rankRecord rank.val = some (op, i))
    (source : SourceId) (allowed : MachineProofs.native source) (bit : Fin 64) :
    view.recordBit source data rank bit =
      MachineProofs.sourceBit (live.front.stage.plan.recordsOf (read data) op i) source bit := by
  let plan := live.front.stage.plan
  let witness : ArithmeticWitness view :=
    ⟨plan.layout, plan.admitted, (funext fun op => (live.front.packing.live op).symm).trans
      matched.commitment.counts.symm,
      live.front.stage.sparseShape split, rfl,
      fun d code index => (plan.recordsOf (read d) code index).advice, fun _ _ => 0⟩
  have lookup : view.registration.placement.recordAt rank = some (op, i) := by
    rw [Bridge.RecordPlacement.recordAt, bridge_tiles live matched]
    exact found
  obtain ⟨bridge, selected⟩ := live.bridge_holds matched data input
  have hot := live.pointer_hot matched data input
  have positions := ((nativeChecks input live.scope matched.native (view.trace data)
    (matched.commitment.trace data)).equations 0).position
  obtain ⟨code, index, record, placed, _, decoded, _, bound, points⟩ := bridge.pointers rank active
  obtain ⟨sameOp, sameIndex⟩ := Prod.mk.inj (Option.some.inj (placed.symm.trans found))
  subst code index
  let cycle : Fin (2 ^ plan.logT) := ⟨record.cycle, bound⟩
  let time := Fin.cast (congrArg (2 ^ ·) bridge.traceLength.symm) cycle
  have target : PointsTo view data rank time := by
    intro j
    rw [points]
    simp only [Fin.ext_iff, time, cycle, Fin.val_cast]
  have reads := MachineProofs.native_record witness lookup active target positions selected
    bridge.membership
  have same := MachineProofs.native_record_eq matched.commitment.traceLength
    matched.commitment.widths (matched.commitment.trace data) matched.commitment.publicRows
    time cycle rfl (witness.advice data op i)
  have recordEq : witness.live data op i = plan.recordsOf (read data) op i := by
    refine reads.trans (same.trans ?_)
    change MachineProofs.nativeRecord _ _ _ _ (plan.recordsOf (read data) op i).advice =
      plan.recordsOf (read data) op i
    change (plan.decoded (read data) op)[i]? = some record at decoded
    change record.cycle < 2 ^ plan.logT at bound
    simp only [ConfiguredLayout.recordsOf, decoded, dite_eq_left bound]
    rfl
  rw [MachineProofs.source_eq witness hot positions lookup source allowed bit, recordEq]

/-- Every native endpoint is true on the registered virtual source, and membership holds. -/
theorem LivePlan.coverage_input (matched : live.Matches read view) (data : bundle.Data)
    (input : HonestProverInput inst (read data)) (split : live.front.stage.Split)
    (sparse : SparseShape) (draws : Fin sparse.drawCount → F128)
    (batch : SparseBatch live.front.stage.extended) {nativeShape : NativeShape}
    (output : HostOutput nativeShape batch.shapes) (plan : CyclePlan view) :
    let stage := live.front.stage
    let claims := stage.endpoints (nativeShape := nativeShape) split sparse draws batch output
    ∀ order : EndpointOrder plan claims,
      claims.Holds stage.plan (stage.plan.recordsOf (read data)) →
      (order.registeredView.registration.endpointValues, data) ∈
        coverageInputLanguage order.registeredView := by
  intro stage claims order reported
  have registered := live.registered_matches matched order
  have bridge := (live.bridge_holds registered data input).1
  refine (coverage_input_of_endpoints view plan stage.plan claims order data
    (stage.plan.recordsOf (read data)) (bridge_tiles live matched) bridge.live ?_).mpr
    ⟨bridge.membership, fun claim mem => reported _ (List.mem_append_left _ mem)⟩
  intro endpoint rank active claim i found bit used
  obtain ⟨allowed, same⟩ := endpoint_source stage split sparse draws batch
    (nativeShape := nativeShape) output claim (claims.native.get_mem endpoint)
    (plan.source (order.index endpoint)) (order.source endpoint)
    (stage.plan.recordsOf (read data) claim.opcode i) i bit used
  exact (live_record live registered data input split rank active claim.opcode i found _
    allowed bit).trans same

end

section

open Interactive Interaction Verifier.Transcript Hosted Integer Integer.Bridge
open Router Reduce.Ports Reduce.Cycles

variable {shape : Spec.Shape} {inst : Spec.Instance shape} {bundle : OracleBundle}

-- The cycle output projects both the native router values and the dependent record input.
set_option maxHeartbeats 1400000 in
/-- The joint gathers pass the link targets and the prepared record claims to memory. -/
theorem LivePlan.registered_prefix (live : LivePlan inst) {read : bundle.Data → Witness shape}
    (view : BridgeView bundle)
    (placement : PortPlacement (portGeometry inst view.straddleLoad view.straddleStore)
      (committedTable view))
    (certificate : PointerCertificateView view) (reads : List BridgeRead) (endpoints : MEndpoints)
    (input : Slots.Input ⟨view.logT⟩) (opening : LastOpening (committedTable view))
    (matched : live.Matches read view) (data : bundle.Data)
    (honest : HonestProverInput inst (read data)) (ordered : ReadPlanMatches view reads.get)
    (truth : (view.registration.endpointValues, data) ∈ coverageInputLanguage view)
    (slotTruth : (input, data) ∈ Slots.inputLanguage (Slots.NativeRouting.configured
      (machineTables (bundle := bundle) view.bytecode view.trace view.straddles) view.straddleLoad))
    (ports : PortRecords (placement.tables data) (view.straddles data))
    (straddleRecords : Constraints.Run.StraddleRecordsHold view.bytecode.configuration
      view.admitted.widths (fieldTable (view.trace data)) (view.straddles data) view.bytecode.pub)
    (afterPreparation :
      let geometry := portGeometry inst view.straddleLoad view.straddleStore
      ∀ (coverage : CoverageOutput view.logRecords view.sourceCount view.registration.endpointCount)
          (record : SlotRecord view),
        let host := gatherHost inst view placement coverage record reads
        ∀ (linked : Cycles.LinkedStatement Unit (linkPhase geometry)) (point : Fin view.logT → F128),
          let router := routerClaims geometry record.projectInput point
            (host.native.batch.openingAt linked point data) linked
            (host.straddles.openingAt linked point data)
          ∀ prepared : RecordPreparationInput view.sourceCount reads.length ×
              RecordPreparation view certificate reads.length,
            host.native.pendingLinks record.projectInput.slotPoint linked.links data →
            (prepared, data) ∈ recordPreparationOutputLanguage view certificate host.weights
              (prefixHead wordBits router.slot) router.cycle reads.get →
            (memory view.bytecode placement view.trace router fun claims =>
              let bytecode : BytecodeHost bundle :=
                ⟨view, view.admitted.dims.bytecode.1, certificate, host.weights,
                  prepared.2.pointerDraws, schedule placement,
                  congrArg PortGeometry.logCycles placement.dimensions, placement.ram, rfl, rfl⟩
              let projected := bytecode.projectInput (claims.bytecode bytecode.occupancy)
                claims.ports reads.get prepared
              Batches.applyBatch bytecode.batch.run projected.1
                  (PhaseMap.hosted .memoryBytecode (2 + bytecode.schedule.occupied.toNat)) fun output =>
                let tensors := portTensors placement claims.ports output.2.2.1.2 1
                  (shape := bytecode.batch.shape) (shapes := bytecode.batch.shapes) output.2.2.2
                let integer := List.ofFn (bytecode.finish output) ++
                  endpoints.advice.map (live.physical.adviceClaim (committedTable view))
                claims.reduction (bytecode.batch.addressOutput output) projected.2 integer tensors
                  opening).CompleteAt data) :
    (live.registered view placement certificate reads endpoints input opening).CompleteAt data := by
  unfold LivePlan.registered
  extract_lets geometry tables routing
  refine Batches.complete_step fun registration hr => ?_
  obtain ⟨accepted, kept, registered, _⟩ := gather_coverage_complete view data truth registration hr
  refine ⟨accepted, ?_⟩
  rw [kept]
  let coverage := registration.2.1.1.1
  refine Batches.complete_step fun prefixRun hp => ?_
  obtain ⟨accepted, kept, pending, slots, _, reported, projected⟩ :=
    gather_slots_complete view routing coverage input data
      (Slots.configured_initial tables view.straddleLoad)
      (Slots.configured_terminal tables view.straddleLoad) slotTruth registered prefixRun hp
  refine ⟨accepted, ?_⟩
  rw [kept]
  let record := prefixRun.2.1.1.1
  let host := gatherHost inst view placement coverage record reads
  have checked := nativeChecks honest live.scope matched.native (view.trace data)
    (matched.commitment.trace data)
  have families := honest_links (bundle := bundle) view.bytecode geometry
    (congrArg PortGeometry.logCycles placement.dimensions) view.trace view.straddles
    placement.tables record.projectInput true data (checked.equations 0).bytecodeRow
    straddleRecords ports
  refine Batches.complete_step fun cycleRun hc => ?_
  obtain ⟨accepted, kept, valid, linked, point, values, built, targets⟩ :=
    gather_cycles_complete view placement coverage record reads data live matched live.scope ordered
      slots reported projected pending families cycleRun hc
  refine ⟨accepted, ?_⟩
  rw [kept, built]
  rw [built] at valid
  have agree := gather_openings live view matched placement coverage record reads ordered
  refine Batches.complete_step fun preparation hd => ?_
  obtain ⟨accepted, kept, prepared⟩ :=
    prepare_shared_honest host certificate () _ data agree valid (live.pointer_hot matched data honest)
      (live.parity matched data honest) preparation hd
  refine ⟨accepted, ?_⟩
  rw [kept]
  exact afterPreparation coverage record linked point _ targets prepared

end

section

open Interactive Interaction Spec Ledger Verifier.Transcript Memory Reduce.Ports Reduce.Cycles
open Router Integer Integer.Bridge Hosted

variable {shape : Shape} {inst : Instance shape} {bundle : OracleBundle}

-- The memory and bytecode reports share dependent projections of the registered cycle host.
set_option maxHeartbeats 1600000 in
/-- A registered gather with true endpoints reaches the original and any auxiliary opening. -/
theorem LivePlan.registered_complete (live : LivePlan inst) {read : bundle.Data → Witness shape}
    (view : BridgeView bundle) (matched : live.Matches read view)
    (placement : PortPlacement (portGeometry inst view.straddleLoad view.straddleStore)
      (committedTable view))
    (rectangles : placement.configured.placement.rects = shape.placement.rects)
    (certificate : PointerCertificateView view) (reads : List BridgeRead) (endpoints : MEndpoints)
    (input : Slots.Input ⟨view.logT⟩) (opening : LastOpening (committedTable view))
    (data : bundle.Data) (honest : HonestProverInput inst (read data))
    (ordered : ReadPlanMatches view reads.get)
    (truth : (view.registration.endpointValues, data) ∈ coverageInputLanguage view)
    (slotTruth : (input, data) ∈ Slots.inputLanguage (Slots.NativeRouting.configured
      (machineTables (bundle := bundle) view.bytecode view.trace view.straddles) view.straddleLoad))
    (advice : PortClaimsHold (committedTable view) data
      (endpoints.advice.map (live.physical.adviceClaim (committedTable view))))
    (valid : opening.Holds data) :
    (live.registered view placement certificate reads endpoints input opening).CompleteAt data := by
  have same := matched.commitment.trace data
  have cells : ∀ j z, (committedTable view).cells data j z =
      if cell (shape := shape) (read data) j.val z.val then 1 else 0 := by
    intro j z
    exact congrArg Records.boolField (matched.cells data j z)
  have sameTrace := native_sheet placement matched.native data (view.trace data) same rfl cells
  have checked := nativeChecks honest live.scope matched.native (view.trace data) same
  obtain ⟨ports, census, writes⟩ := portRecords honest live.scope matched.native (view.trace data)
    same placement (live.geometry_eq matched) matched.sheets rectangles data cells
  have decoded : view.straddles data = inst.decodeStraddle (read data) := by
    rw [matched.records]
    rfl
  rw [← decoded] at checked ports census writes
  have equations := checked.equations 0
  have active := honest_disjoint view.bytecode placement (view.trace data) _ data ports
    checked.disjoint
  have compared := honest_comparisons view.bytecode placement (view.trace data) _ data ports
    equations.straddleRecords writes
  refine live.registered_prefix view placement certificate reads endpoints input opening
    matched data honest ordered truth slotTruth ports equations.straddleRecords ?_
  intro geometry coverage record host linked point router prepared pending ready
  have initial := memory_input view.bytecode placement view.trace router data (view.straddles data)
    rfl writes active compared equations.outputs checked.protection
  refine memory_complete view.trace router _ data sameTrace initial ?_
  intro claims reported bits readOutput memoryValues
  rw [← reported] at bits memoryValues ready
  let occupancy : Bytecode.Occupancy := ⟨true, (schedule placement).occupied⟩
  obtain ⟨mirrors, selector, straddle⟩ := bytecode_selectors view.bytecode view.trace
    view.straddles placement claims data record.projectInput point linked true occupancy
    reported rfl rfl equations.chunksOneHot (by simp)
  have native : claims.router.values = nativeValues view.bytecode (view.straddles data)
      claims.router.slot claims.router.cycle (view.trace data) := by
    rw [reported]
    rfl
  have address := memory_bytecode_input view.bytecode view.trace view.straddles placement claims
    occupancy data sameTrace native readOutput memoryValues equations.entryPc equations.finalRow
    mirrors selector straddle
  have portInput := honest_port_input view.bytecode placement view.trace view.straddles claims
    data record.projectInput point linked true reported pending bits ports census readOutput
    memoryValues
  refine live_bytecode_complete view placement rfl rfl certificate host.weights reads.get
    prepared claims data opening (endpoints.advice.map (live.physical.adviceClaim
      (committedTable view))) ordered ready address portInput ?_
  intro output pointers tensors points checkedAddress pointerReports portReports extra
  have canonical := native_openings view.bytecode view.trace view.straddles placement claims
    output data sameTrace bits points native readOutput memoryValues checkedAddress
  have first : (fun j => sheetZero ((committedTable view).traceRow data j)) =
      fieldTable (view.trace data) := sameTrace
  refine claims.complete_reduction output _ _ tensors opening data rfl ?_ ?_ ?_ ?_ valid
  · rw [first]
    exact canonical
  · rw [first]
    exact equations.chunksOneHot
  · rw [reported] at extra ⊢
    have columns := reported_columns (bundle := bundle) geometry view.bytecode view.trace
      view.straddles placement.tables record.projectInput data point
      (host.native.batch.openingAt linked point data) linked
      (host.straddles.openingAt linked point data) _ rfl rfl
      (fun c member => by rw [← first]; exact extra c member)
    intro c present
    have value := columns c present
    rw [← first] at value
    exact value
  · intro c member
    rcases List.mem_append.mp member with integer | port
    · rcases List.mem_append.mp integer with pointer | endpoint
      · exact (pointerReports c pointer).symm
      · exact (advice c endpoint).symm
    · exact (portReports c port).symm

end

namespace LivePlan

open Interactive Integer Integer.Bridge Integer.Records Hosted Reduce.Cycles Verifier.Transcript

variable {shape : Spec.Shape} {inst : Spec.Instance shape} {bundle : OracleBundle}
  (live : LivePlan inst)

/-- On the original bundle the bridge numbers every committed cell as in the native opening. -/
private theorem original_table {admitted : Verifier.Admitted}
    (table : TableView admitted (original shape)) (first : table.logTraceSheets = 0)
    (size : table.logCommittedSheets = shape.placement.logSheets)
    (reads : ∀ data j z, table.cells data j z =
      if cell (shape := shape) data j z then 1 else 0) :
    table = traceView shape admitted := by
  obtain ⟨trace, sheets, fits, cells⟩ := table
  change trace = 0 at first
  change sheets = shape.placement.logSheets at size
  subst trace sheets
  have same : cells = (traceView shape admitted).cells := by
    funext data j z
    exact reads data j z
  rw [same]
  rfl

-- The registered view and the sparse host use dependent types indexed by the same report.
set_option maxHeartbeats 1000000 in
/-- Register the native endpoints in the prepared order and open advice on the original sheets. -/
private theorem outer_bridge_complete {read : bundle.Data → Witness shape} (view : BridgeView bundle)
    (matched : live.Matches read view) (certificate : PointerCertificateView view)
    (extend : bundle.Data → live.front.stage.extended.Data) (split : live.front.stage.Split)
    (prologue : SparseOutput Unit (live.front.stage.sparseShape split).drawCount)
    (opening : ∀ view : BridgeView bundle,
      HostOutput (outerShape view.logT) (live.members split prologue).shapes →
        LastOpening (committedTable view))
    (data : bundle.Data) (honest : HonestProverInput inst (read data))
    (unchanged : (extend data).1 = read data)
    (valid : (((), split), extend data) ∈ live.front.stage.outputLanguage)
    (opens : ∀ result, (∀ pending, live.front.stage.pendingOpening
        (nativeShape := outerShape view.logT) split (live.members split prologue) result =
          some pending → pending.Holds (extend data).2) →
      (opening view result).Holds data) :
    (live.outerWithBridge view matched certificate extend split prologue opening).CompleteAt data := by
  unfold outerWithBridge
  extract_lets placement batch tables
  have native := nativeChecks honest live.scope matched.native (view.trace data)
    (matched.commitment.trace data)
  have lanes : ∀ row cycle, Protocol.Tables.laneResidual Protocol.Encoding.theta
      (tables.witness view.straddleLoad data) row cycle = 0 := by
    unfold tables
    rw [matched.records, matched.load]
    exact native.lanes
  refine live.outer_complete tables view.straddleLoad data extend split prologue lanes valid ?_ ?_
  · rw [unchanged]
    exact (live.arithmetic_input honest).2
  intro stage members draws result slots endpoints pending
  rw [unchanged] at endpoints
  let existsOrder := live.order_exists matched split prologue result
  let order := Classical.choice existsOrder.choose_spec.2.2
  have coverage := live.coverage_input matched data honest split (stage.sparseShape split)
    draws batch (nativeShape := outerShape view.logT) result existsOrder.choose order endpoints
  have advice := live.advice_tensors matched data split (stage.sparseShape split)
    draws batch (nativeShape := outerShape view.logT) result endpoints
  have rectangles := port_rectangles (view := committedTable view) matched.native matched.sheets
    (live.geometry_eq matched)
  let claims := stage.endpoints (nativeShape := outerShape view.logT) split
    (stage.sparseShape split) draws batch result
  let input := slotInput (domain := ⟨view.logT⟩) (shapes := batch.shapes) result
  exact live.registered_complete order.registeredView (live.registered_matches matched order)
    placement rectangles ⟨certificate.ranks, certificate.ranks_eq, certificate.placed⟩
    existsOrder.choose.reads claims input (opening view result) data honest
    (Composition.LivePlan.registered_reads order) coverage slots advice (opens result pending)

/-- The prologue prepares the same bridge on the original projection of either bundle. -/
private theorem after_prologue_complete (read : bundle.Data → Witness shape)
    (extend : bundle.Data → live.front.stage.extended.Data) (split : live.front.stage.Split)
    (prologue : SparseOutput Unit (live.front.stage.sparseShape split).drawCount)
    (opening : ∀ view : BridgeView bundle,
      HostOutput (outerShape view.logT) (live.members split prologue).shapes →
        LastOpening (committedTable view))
    (data : bundle.Data) (honest : HonestProverInput inst (read data))
    (unchanged : (extend data).1 = read data)
    (valid : (((), split), extend data) ∈ live.front.stage.outputLanguage)
    (opens : ∀ view : BridgeView bundle, live.Matches read view → ∀ result,
      (∀ pending, live.front.stage.pendingOpening (nativeShape := outerShape view.logT) split
        (live.members split prologue) result = some pending → pending.Holds (extend data).2) →
      (opening view result).Holds data) :
    (live.afterPrologue read extend split prologue opening).CompleteAt data :=
  live.outer_bridge_complete (live.bridge read) (live.bridge_matches read)
    ⟨_, rfl, live.certificate_placed read⟩ extend split prologue opening data honest unchanged valid
    (opens _ (live.bridge_matches read))

-- The two arithmetic continuations specialize the same bridge at different oracle bundles.
set_option maxHeartbeats 800000 in
/-- Both exponent schedules finish with the openings authenticated by their outer report. -/
theorem complete {sheets : Witness shape} (honest : HonestProverInput inst sheets) :
    live.batches.CompleteAt sheets := by
  have input := (live.arithmetic_input honest).1
  unfold batches
  dsimp only
  refine live.arithmetic_complete _ _ sheets input ?_ ?_
  · intro _ split prologue valid
    refine live.after_prologue_complete (bundle := original shape) id
      (fun data => (data, fun _ => false)) split prologue _ sheets honest rfl valid ?_
    intro view matched _ _
    change (originalAccess (committedTable view)).Agrees
    have same := original_table (shape := shape) (committedTable view) rfl matched.sheets
      (fun data j z => congrArg boolField (matched.cells data j z))
    rw [same]
    exact original_agrees view.bytecode matched.native
  · intro multiple split prologue payload valid
    refine live.after_prologue_complete (bundle := live.front.stage.extended) Prod.fst id
      split prologue _ (sheets, payload) honest rfl valid ?_
    intro view matched result pending
    have present := live.auxiliary_present multiple split prologue
      (nativeShape := outerShape view.logT) result
    have report := pending _ (Option.some_get (Option.isSome_iff_exists.mpr present)).symm
    exact ⟨extended_agrees live view matched, partial_answers report⟩

end LivePlan

end BinaryJoltQed.Piop.Composition.Configured
