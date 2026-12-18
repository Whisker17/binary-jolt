import BinaryJoltQed.Piop.Composition.Proofs.Selection

/-!
# The batches without an M reservation

Mask 3 enables the bytecode advice consumer. Without an M reservation, the verifier
still draws its coefficient but uses zero for the absent advice claim. Each reserved
crossing family still contributes its link and port checks.

## Main definitions

* `schedule` fixes the port windows before the late parameter draw.
* `withoutGather` appends the occupied links to the five native routers.
* `emptyBatches` runs the schedule after commitment when the header reserves no M ranks.

## Main results

The statements for the two branches are in `Statements.lean`.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Composition

open Interactive Interaction Verifier.Transcript Protocol Hosted Integer.Bridge
open Router Reduce.Ports Reduce.Cycles

variable {shape : Spec.Shape} {bundle : OracleBundle} {admitted : Verifier.Admitted}
  {geometry : PortGeometry} {view : TableView admitted bundle}

/-- The native reader and both port reductions use the admitted rectangles, with
load segments before store segments and the integer records after both.
`crates/binary-jolt-verifier/src/statement/straddle.rs::FamilyDescriptor::straddle_rectangles` -/
def portPlacement {inst : Spec.Instance shape} {native : Memory.Bytecode.NativeConfiguration admitted}
    (rows : NativeRows inst native) (table : TableView admitted bundle)
    (sheets : table.logCommittedSheets = shape.placement.logSheets)
    (ports : PortGeometry) (selected : ports = PortGeometry.ofAdmitted inst.admitted) :
    PortPlacement ports table :=
  let sizes := port_sizes rows table sheets ports selected
  ⟨shape.registration, portAdmission inst (admitted := admitted) rows.1,
    sizes.1, sizes.2.1, sizes.2.2.1, sizes.2.2.2⟩

/-- The endpoint plan is fixed by the occupied families. The parameter draw only
specializes the members on those windows.
`crates/binary-jolt-verifier/src/hosting.rs::Hosting::with_port_schedule` -/
def schedule (placement : PortPlacement geometry view) : PortSchedule bundle :=
  ⟨geometry, pointerReads geometry, placement.tables, portWindows placement,
    port_shapes placement⟩

/-- The first eight coordinates select a column within a sheet. The remaining
coordinates select the sheet and follow the cycle coordinates in the Rust row point.
`crates/binary-jolt-verifier/src/stages/reduce/cycles/columns.rs::finish` -/
def columnQuery (shape : Spec.Shape) {columns cycles : ℕ}
    (point : Fin columns → F128) (cycle : Fin cycles → F128) : (original shape).Query :=
  (EvalContext.slice point 0 8, EvalContext.slice cycle 0 shape.logT,
    EvalContext.slice point 8 shape.placement.logSheets)

/-- Without auxiliary partials the query goes directly to the original commitment. -/
def originalAccess (view : TableView admitted (original shape)) : Openings.ColumnAccess view where
  query := columnQuery shape
  read _ answer := answer

/-- Each occupied crossing family adds a link after the five native routers.
The load link also uses the increment at the router point.
`crates/binary-jolt-verifier/src/verifier/lanes.rs::RouterSession::read_cycles` -/
def withoutGather (native : Memory.Bytecode.NativeConfiguration admitted)
    (trace : bundle.Data → BitTable admitted) (records : bundle.Data → List Rv64i.StraddleRecord)
    (placement : PortPlacement geometry view) (input : Cycles.Input admitted) :=
  let batch := nativeRouter geometry native trace records placement.tables input false
  let members := attachStraddles batch.batch (fun opening => opening)
    (links geometry native trace placement.tables input)
  { batch with batch := members }

/-- Without an integer member, the port reports start at member zero. The native
advice claim is absent.
`crates/binary-jolt-verifier/src/stages/memory/bytecode/verify.rs::from_upstream`,
`crates/binary-jolt-verifier/src/verifier/memory/stream.rs::verify` -/
def emptyBytecode {inst : Spec.Instance shape} (mask : shape.configuration.mask = 3)
    (native : Memory.Bytecode.NativeConfiguration admitted) (rows : NativeRows inst native)
    (trace : bundle.Data → BitTable admitted) (placement : PortPlacement geometry view)
    (opening : LastOpening view) (claims : MemoryClaims native placement) : Batches bundle :=
  let host : PortsOnlyHost bundle :=
    ⟨admitted, native, (configured rows mask).1, admitted.dims.bytecode.1, trace,
      schedule placement, congrArg PortGeometry.logCycles placement.dimensions,
      placement.ram, fun _ => (configured rows mask).2⟩
  let input : host.batch.Input := ⟨claims.bytecode host.occupancy, (), claims.ports⟩
  Batches.applyBatch host.batch.run input
      (PhaseMap.hosted .memoryBytecode (2 + host.schedule.occupied.toNat)) fun output =>
    let tensors := portTensors placement claims.ports output.2.2.1.2 0
      (shape := host.batch.shape) (shapes := host.batch.shapes) output.2.2.2
    claims.reduction (host.batch.addressOutput output) none [] tensors opening

/-- With no M reservation, the verifier skips the arithmetic front, rejects any
native M endpoint and checks advice coverage with a zero M contribution. These checks
require no messages or draws. A pinned profile that reserves M ranks still requires
the arithmetic and pointer checks even when every M live count is zero.
`crates/binary-jolt-verifier/src/statement/integer.rs::FamilyDescriptor::has_integer_records`,
`crates/binary-jolt-verifier/src/verifier/commitments/stream.rs::register_integer`,
`crates/binary-jolt-verifier/src/bitz/bridge/coverage.rs::RegisteredCoverage::register`,
`crates/binary-jolt-verifier/src/verifier/lanes.rs::RouterSession::read_cycles` -/
def emptyBatches (inst : Spec.Instance shape) (mask : shape.configuration.mask = 3) :
    Batches (original shape) :=
  let admitted := nativeContext inst
  let native := nativeConfiguration inst
  let rows := native_rows inst
  let view := traceView shape admitted
  let geometry := PortGeometry.ofAdmitted inst.admitted
  let placement := portPlacement rows view rfl geometry rfl
  let trace : (original shape).Data → BitTable admitted := fun data cycle =>
    data ⟨0, Nat.two_pow_pos _⟩ (Fin.cast (congrArg (2 ^ ·) rows.1) cycle)
  let tables := machineTables (bundle := original shape) native trace inst.decodeStraddle
  let load := geometry.occupied .load
  let routing := Slots.NativeRouting.configured tables load
  Batches.applyBatch (Integer.emptyFront Unit (original shape)) () (fun _ => none) fun _ =>
    outer tables load noMembers Fin.elim0 fun result =>
      Batches.applyBatch (emptyCoverageProtocol (O := original shape) 0) Fin.elim0
          (fun _ => none) fun _ =>
        Batches.applyBatch (Slots.configuredProtocol _ routing [] noMembers)
          (slotInput (domain := ⟨admitted.logT⟩) (shapes := []) result)
          (PhaseMap.hosted .routerSlots 2) fun slots =>
          let input : Cycles.Input admitted :=
            ⟨slots.input.cyclePoint, slots.claims.slotPoint,
              fun index => slots.claims.folds (Cycles.memberCatalogueRouter index)⟩
          let batch := withoutGather native trace inst.decodeStraddle placement input
          Batches.applyBatch (Cycles.configuredProtocol admitted _ batch none) ()
              (PhaseMap.hosted .routerCycles (1 + (linkPhase geometry).isSome.toNat)) fun output =>
            let router := routerClaims geometry input output.2.2.1 output.1.2.1
              output.2.1 output.2.2.2
            let prepared : RecordPreparationInput 0 0 := ⟨Fin.elim0, Fin.elim0, router.advice, 0⟩
            Batches.applyBatch (emptyRecordPreparation (O := original shape)) prepared
                (fun _ => none) fun _ =>
              memory native placement trace router
                (emptyBytecode mask native rows trace placement (.original (originalAccess view)))

end BinaryJoltQed.Piop.Composition
