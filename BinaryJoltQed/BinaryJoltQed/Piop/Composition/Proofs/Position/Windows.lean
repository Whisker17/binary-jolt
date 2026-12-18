import BinaryJoltQed.Piop.Composition.Proofs.Position.Batches
import BinaryJoltQed.Piop.Composition.Proofs.Position.Native

/-!
# Phase names through registration, memory and openings

The proofs determine the phase lists for registration, memory and openings with and
without integer records.
-/

namespace BinaryJoltQed.Piop.Composition

open Interactive Interaction Hosted Integer.Bridge Router Reduce.Ports Reduce.Cycles
open Verifier.Transcript Protocol Ledger

open private columns_eq from BinaryJoltQed.Piop.Composition.Proofs.Windows

variable {shape : Spec.Shape} {inst : Spec.Instance shape}
  {admitted : Verifier.Admitted} {bundle : OracleBundle}
  {view : TableView admitted bundle} {geometry : PortGeometry}
  {placement : PortPlacement geometry view} {native : Memory.Bytecode.NativeConfiguration admitted}

/-- The last batch has no continuation phases. -/
private theorem opening_names {s : OracleProtocolSpec} {next : OracleBundle} {Output : Type}
    {batch : Choreo .oracle (.base bundle) next Unit Unit Output s}
    (deferred : Bool) (rounds : ℕ) (count : Count s (if deferred then 2 + rounds else 0)) :
    (Batches.step batch (PhaseMap.hosted .openColumns 2) fun _ => .finish).Names
      (if deferred then hostedIds .openColumns 2 rounds else []) := by
  have labels : Spells (PhaseMap.hosted (spec := s) .openColumns 2)
      (if deferred then hostedIds .openColumns 2 rounds else []) := by
    cases deferred
    · exact count.empty _
    · exact count.hosted _
  simpa only [List.append_nil] using Batches.Names.step (batch := batch)
    (rest := fun _ => .finish) labels (fun _ => .finish)

/-- Direct openings and auxiliary queries have no phase. A deferred claim adds the column batch. -/
private theorem LastOpening.names (native : Memory.Bytecode.NativeConfiguration admitted)
    (geometry : PortGeometry) (columns families : ℕ)
    (output : CyclesOutput view (reductionShape admitted columns families))
    (opening : LastOpening view) :
    let w := tableWindows native view geometry
    (LastOpening.run (reductionShape admitted columns families) output opening).Names
      (if w.deferred families then hostedIds .openColumns 2 (8 + w.sheets) else []) := by
  intro w
  have count := w.count_opening families opening.hasAuxiliary
  cases opening with
  | original access =>
    refine opening_names _ _ ?_
    rw [columns_eq native view geometry]
    exact count
  | both access claim auxiliary =>
    refine opening_names _ _ ?_
    rw [show Openings.withAuxiliaryProtocolSpec view (familyDeferred view (reductionShape admitted columns families)) =
      (w.opening families true).spec from congrArg (fun start : OracleProtocolSpec =>
        start.append fun _ => OracleProtocolSpec.done) (columns_eq native view geometry _)]
    exact count

/-- The total number of family claims determines the final opening. -/
private theorem MemoryClaims.reduction_names (claims : MemoryClaims native placement)
    {occupancy : Memory.Bytecode.Occupancy}
    (output : Memory.Bytecode.ConfiguredOutput admitted native occupancy)
    (bridge : Option (AddedColumnClaim 256)) (integer ports : List (TensorClaim view))
    (opening : LastOpening view)
    (portSize : ports.length = (tableWindows native view geometry).portCount) :
    (claims.reduction output bridge integer ports opening).Names
      ((tableWindows native view geometry).finalIds
        (integer.length + (tableWindows native view geometry).portCount)) := by
  let w := tableWindows native view geometry
  rw [← portSize, ← List.length_append]
  exact .step ((w.count_reduction (addedColumns claims.router bridge).length
    (integer ++ ports).length).hosted .reduceCycles)
      fun result => LastOpening.names native geometry _ _ result opening

/-- The read and value draws have the same labels for all possible memory claims. -/
private theorem memory_names (trace : bundle.Data → BitTable admitted)
    (router : RouterClaims admitted geometry)
    (rest : MemoryClaims native placement → Batches bundle) (records : List MemberShape)
    (integer : ℕ) (ram : 0 < Tables.logKRam admitted.widths)
    (later : ∀ claims, let w := tableWindows native view geometry
      (rest claims).Names (hostedIds .memoryBytecode (2 + (!(occupiedFamilies w.ports).isEmpty).toNat)
        (w.byteRounds records) ++ w.finalIds (integer + w.portCount))) :
    (memory native placement trace router rest).Names
      ((tableWindows native view geometry).memoryIds records integer) := by
  let w := tableWindows native view geometry
  exact .step ((w.count_read ram).hosted .memoryRead) fun result =>
    .step (w.count_value.hosted .memoryValue) fun values => later ⟨router, result, values.2⟩

/-- Changing the port tables leaves the bytecode challenge count unchanged. -/
private theorem empty_bytecode_names (mask : shape.configuration.mask = 3)
    (native : Memory.Bytecode.NativeConfiguration admitted) (rows : NativeRows inst native)
    (trace : bundle.Data → BitTable admitted) (placement : PortPlacement geometry view)
    (access : Openings.ColumnAccess view) (claims : MemoryClaims native placement) :
    let w := tableWindows native view geometry
    (emptyBytecode mask native rows trace placement (.original access) claims).Names
      (hostedIds .memoryBytecode (2 + (!(occupiedFamilies w.ports).isEmpty).toNat)
        (w.byteRounds []) ++ w.finalIds (0 + w.portCount)) := by
  intro w
  unfold emptyBytecode
  extract_lets host input
  have same : host.batch.protocolSpec = (w.bytecode []).spec := by
    unfold NativeWindows.bytecode
    dsimp only [w, tableWindows, Moves.batch]
    rw [← port_windows_eq placement]
    rfl
  have count := w.count_bytecode []
  rw [← same] at count
  refine .step (count.hosted .memoryBytecode) fun output => ?_
  extract_lets tensors
  refine claims.reduction_names _ none [] tensors (.original access) ?_
  exact port_count placement claims.ports output.2.2.1.2 0
    (shape := host.batch.shape) (shapes := host.batch.shapes) output.2.2.2

/-- The empty front, coverage and record preparation introduce no challenge. -/
theorem empty_names (inst : Spec.Instance shape) (mask : shape.configuration.mask = 3)
    (ram : 0 < Tables.logKRam (headerWidths shape)) :
    (emptyBatches inst mask).Names (headerWindows shape ⟨inst⟩).emptyIds := by
  have same := table_windows_eq (native_rows inst) (traceView shape (nativeContext inst))
    rfl rfl rfl ⟨inst⟩
  rw [← header_widths inst] at ram
  let w := tableWindows (nativeConfiguration inst) (traceView shape (nativeContext inst))
    (PortGeometry.ofAdmitted inst.admitted)
  unfold headerWindows
  rw [← same]
  unfold emptyBatches NativeWindows.emptyIds NativeWindows.routerIds
  rw [List.append_assoc]
  extract_lets
  refine .step (xs := []) (.done _) fun _ =>
    .step ((w.count_outer []).hosted .spartanOuter) fun result =>
    .step (xs := []) (.done _) fun _ => .step (count_slots.hosted .routerSlots) fun slots => ?_
  extract_lets
  refine .step (w.count_cyclesOnly.hosted _) fun output => ?_
  extract_lets
  refine .step (xs := []) (.done _) fun _ => memory_names _ _ _ [] 0 ram ?_
  exact fun claims => empty_bytecode_names _ _ _ _ _ _ claims

/-- The gather and the shared record draw occur exactly once, on opposite sides of routing. -/
theorem LivePlan.registered_names (live : LivePlan inst) (view : BridgeView bundle)
    (placement : PortPlacement (portGeometry inst view.straddleLoad view.straddleStore)
      (committedTable view))
    (certificate : PointerCertificateView view) (reads : List BridgeRead) (endpoints : Integer.MEndpoints)
    (input : Slots.Input ⟨view.logT⟩) (opening : LastOpening (committedTable view))
    (ram : 0 < Tables.logKRam view.admitted.widths) :
    let w := tableWindows view.bytecode (committedTable view)
      (portGeometry inst view.straddleLoad view.straddleStore)
    (live.registered view placement certificate reads endpoints input opening).Names
      (w.registeredIds (registeredWindows view reads endpoints)) := by
  intro w
  let records := registeredWindows view reads endpoints
  unfold registered NativeWindows.registeredIds NativeWindows.routerIds
  rw [List.append_assoc]
  extract_lets geometry tables routing
  refine .step (coverage_spells _ _) fun coverage =>
    .step ((count_prefixed (gatherShapes view.sourceCount)).hosted _) fun record => ?_
  extract_lets host
  refine .step ((w.count_cyclesWithGather records).hosted _) fun result => ?_
  extract_lets router
  have preparation : Count (sharedRecordProtocolSpec view certificate reads.length) 1 := by
    rw [preparation_eq view certificate reads endpoints]
    exact records.count_preparation
  refine .step (preparation.single (bridgeId .pointerCertificate)) fun prepared =>
    memory_names _ _ _ [records.member] (records.mirrors + 1 + records.advice) ram ?_
  intro claims
  extract_lets bytecode projected
  have same : bytecode.batch.protocolSpec = (w.bytecode [records.member]).spec := by
    dsimp only [NativeWindows.bytecode, Moves.batch, w, tableWindows, records]
    rw [← port_windows_eq placement, ← record_window view certificate reads endpoints]
    rfl
  have count := w.count_bytecode [records.member]
  rw [← same] at count
  refine .step (count.hosted .memoryBytecode) fun output => ?_
  extract_lets tensors integer
  have size : integer.length = records.mirrors + 1 + records.advice := by
    simp only [integer, List.length_append, List.length_ofFn, List.length_map]
    change certificate.mirrorCount + 1 + endpoints.advice.length = _
    rw [mirror_count view certificate reads endpoints]
    rfl
  rw [← size]
  refine claims.reduction_names _ projected.2 integer tensors opening ?_
  exact port_count placement claims.ports output.2.2.1.2 1
    (shape := bytecode.batch.shape) (shapes := bytecode.batch.shapes) output.2.2.2

end BinaryJoltQed.Piop.Composition
