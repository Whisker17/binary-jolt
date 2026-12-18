import BinaryJoltQed.Piop.Composition.Proofs.Honest.Columns
import BinaryJoltQed.Piop.Composition.Proofs.Honest.Host
import BinaryJoltQed.Piop.Composition.Proofs.Honest.LiveReports
import BinaryJoltQed.Piop.Composition.Proofs.Honest.Outer
import BinaryJoltQed.Piop.Composition.Proofs.Honest.Port.Input
import BinaryJoltQed.Piop.Composition.Proofs.Honest.Reduction
import BinaryJoltQed.Piop.Composition.Proofs.Honest.Slots
import BinaryJoltQed.Piop.Composition.Statements

/-!
# The empty integer branch

The outer report passes straight to the slot and cycle routers. The port claims
still use the original sheets and the straddle families of the admitted header.
-/

namespace BinaryJoltQed.Piop.Composition

open Interactive Interaction PFunctor.FreeM Spec Ledger
open OracleComp Reduce.Cycles Openings Verifier.Transcript Memory Reduce.Ports
open Router Integer.Bridge Hosted
open private scheduled_members from BinaryJoltQed.Piop.Composition.Proofs.Honest.LiveReports

variable {bundle : OracleBundle} {admitted : Verifier.Admitted} {view : TableView admitted bundle}
  {geometry : PortGeometry} {native : Bytecode.NativeConfiguration admitted}

/-- With no M endpoints, registration passes the outer claims straight to the slot routers. -/
private theorem empty_prefix {domain : Slots.TraceDomain} {oracles : Slots.MachineOracles domain}
    (tables : Slots.MachineTables oracles) (load : Bool) (data : oracles.bundle.Data)
    (rest : Slots.Output domain → Batches oracles.bundle)
    (lanes : ∀ row cycle, Protocol.Tables.laneResidual Protocol.Encoding.theta
      (tables.witness load data) row cycle = 0)
    (continueWith : ∀ slots, (slots, data) ∈
      Slots.outputLanguage (Slots.NativeRouting.configured tables load) →
      (rest slots).CompleteAt data) :
    (Batches.applyBatch (Integer.emptyFront Unit oracles.bundle) () (fun _ => none) fun _ =>
      outer tables load noMembers Fin.elim0 fun result =>
        Batches.applyBatch (emptyCoverageProtocol (O := oracles.bundle) 0) Fin.elim0
            (fun _ => none) fun _ =>
          Batches.applyBatch (Slots.configuredProtocol domain
            (Slots.NativeRouting.configured tables load) [] noMembers)
            (slotInput (domain := domain) (shapes := []) result)
            (PhaseMap.hosted .routerSlots 2) rest).CompleteAt data := by
  refine Batches.complete_step fun front hf => ?_
  simp only [Integer.emptyFront, Choreo.withInputOracles, Choreo.jointRunAux_finish,
    mem_support_pure_iff] at hf
  subst front
  refine ⟨rfl, Batches.complete_step fun result hr => ?_⟩
  obtain ⟨accepted, kept, _, valid⟩ := outer_empty_honest tables load data lanes result hr
  refine ⟨accepted, ?_⟩
  rw [kept]
  refine Batches.complete_step fun coverage hc => ?_
  simp only [emptyCoverageProtocol, Choreo.withInputOracles, Choreo.jointRunAux_finish,
    mem_support_pure_iff] at hc
  subst coverage
  refine ⟨rfl, Batches.complete_step fun slots hs => ?_⟩
  obtain ⟨accepted, kept, _, reported⟩ := empty_slots_complete tables load _ data valid slots hs
  refine ⟨accepted, ?_⟩
  rw [kept]
  exact continueWith _ reported

/-- The absent advice selector and the other family counts all contribute zero. -/
private theorem empty_preparation (data : bundle.Data) (router : RouterClaims admitted geometry)
    (absent : router.advice = 0) (rest : Batches bundle) (complete : rest.CompleteAt data) :
    (Batches.applyBatch (emptyRecordPreparation (O := bundle))
      (⟨Fin.elim0, Fin.elim0, router.advice, 0⟩ : RecordPreparationInput 0 0)
      (fun _ => none) fun _ => rest).CompleteAt data := by
  refine Batches.complete_step fun o ho => ?_
  simp only [emptyRecordPreparation, Choreo.withInputOracles, Choreo.jointRunAux_finish,
    mem_support_pure_iff, zero_add, absent] at ho
  subst o
  exact ⟨rfl, complete⟩

variable {shape : Shape} {inst : Instance shape} {sheets : Witness shape}

-- The two dependent router outputs carry the same cycle point through the empty preparation.
set_option maxHeartbeats 700000 in
/-- The empty branch reaches bytecode with honest memory reports and the drawn link targets. -/
private theorem empty_through_routers (honest : HonestProverInput inst sheets)
    (mask : shape.configuration.mask = 3)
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
          (emptyBytecode mask native rows trace placement
            (.original (originalAccess view)) claims).CompleteAt sheets) :
    (emptyBatches inst mask).CompleteAt sheets := by
  unfold emptyBatches
  extract_lets admitted native rows view geometry placement trace tables load routing
  have same := original_trace rows.1 sheets
  have checked := honest.nativeChecks mask rows (trace sheets) same
  obtain ⟨ports, census, writes⟩ := honest.portRecords mask rows (trace sheets) same placement rfl rfl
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
    withoutGather_complete native trace mask rows id input placement sheets valid o ho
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

/-- A port report keeps the schedule abstract while the bytecode host is specialized. -/
private structure ScheduledReport (ports : PortSchedule bundle)
    (params : ParameterOutput ports.geometry) {hostShape : NativeShape}
    (part : NativePart bundle hostShape) (data : bundle.Data)
    (result : HostOutput hostShape ports.shapes) : Prop where
  /-- The hosted openings agree with the tables for these parameters. -/
  valid : (result, data) ∈ hostOutputLanguage part (ports.members params)

/-- Without a record member the bytecode output reports exactly the scheduled ports. -/
private theorem ports_only_honest (host : PortsOnlyHost bundle) (input : host.batch.Input)
    (data : bundle.Data) (truth : (input, data) ∈ host.batch.inputLanguage) :
    ∀ o ∈ support ((host.batch.run input).jointRunAux () data true),
      o.2.2 = some o.2.1.1 ∧ o.2.1.1.2 = data ∧ o.2.1.1.1.1 = input ∧
      (host.batch.addressOutput o.2.1.1.1, host.trace data) ∈
        Bytecode.configuredOutputLanguage host.admitted host.bytecode host.occupancy ∧
      o.2.1.1.1.2.2.1.1 = o.2.1.1.1.1.ports ∧
      ScheduledReport host.schedule o.2.1.1.1.2.2.1
        (host.batch.native o.2.1.1.1.1 o.2.1.1.1.2.1) data o.2.1.1.1.2.2.2 := by
  intro o ho
  obtain ⟨accepted, kept, saved, valid⟩ :=
    bytecode_batch_honest (.portsOnly host) input data truth o ho
  exact ⟨accepted, kept, saved, valid.1, valid.2.1, ⟨valid.2.2⟩⟩

/-- Transporting the port windows to their public sizes preserves the member reports. -/
private theorem port_reports (placement : PortPlacement geometry view)
    (params : ParameterOutput (schedule placement).geometry)
    {hostShape : NativeShape} (part : NativePart bundle hostShape) (data : bundle.Data)
    (binary : placement.Binary data) :
    ∀ result : HostOutput hostShape (schedule placement).shapes,
      ScheduledReport (schedule placement) params part data result →
      PortClaimsHold view data (portTensors placement params.1 params.2 0 result) := by
  intro result reported
  let report (windows : List MemberShape) (members : HostedMembers bundle windows) : Prop :=
    ∀ result : HostOutput hostShape windows, (result, data) ∈ hostOutputLanguage part members →
      PortClaimsHold view data (portTensors placement params.1 params.2 0 result)
  have trueReports := scheduled_members (schedule placement) params 0 report
    (port_claims_true placement params.1 params.2 part [] data binary)
  exact trueReports result reported.valid

-- Reducing the port schedule compares nested casts on the dependent list of member windows.
set_option maxRecDepth 4096 in
-- The output of the port phase fixes both the public windows and the hosted member types.
set_option maxHeartbeats 900000 in
/-- A bytecode batch without integer members sends its address and port openings to reduction. -/
private theorem empty_bytecode_complete (mask : shape.configuration.mask = 3)
    (rows : NativeRows inst native) (trace : bundle.Data → BitTable admitted)
    (placement : PortPlacement geometry view) (opening : LastOpening view)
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
    (emptyBytecode mask native rows trace placement opening claims).CompleteAt data := by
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
    (mask : shape.configuration.mask = 3) (empty : shape.bitzPlan = none) :
    (emptyBatches inst mask).CompleteAt sheets := by
  apply empty_through_routers honest mask
  intro admitted native rows view geometry placement trace input linked point batch values router
    pending ports census sameTrace claims reported bits reads memoryValues
  rw [← reported] at bits memoryValues
  have same := original_trace rows.1 sheets
  have equations := (honest.nativeChecks mask rows (trace sheets) same).equations 0
  let occupancy : Bytecode.Occupancy := ⟨false, (schedule placement).occupied⟩
  obtain ⟨mirrors, advice, straddle⟩ :=
    bytecode_selectors native trace inst.decodeStraddle placement claims sheets input point linked
      false occupancy reported rfl rfl equations.chunksOneHot
      (fun _ => honest.empty_advice mask empty rows (trace sheets) same equations.bytecodeRow)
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
  refine empty_bytecode_complete mask rows trace placement _ claims sheets binary address portInput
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

end BinaryJoltQed.Piop.Composition
