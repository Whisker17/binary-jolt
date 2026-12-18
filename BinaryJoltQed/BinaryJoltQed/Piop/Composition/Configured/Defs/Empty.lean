import BinaryJoltQed.Piop.Composition.Configured.Defs.Live

/-!
# The batches without M records in any configuration in scope

`Composition.emptyBytecode` gives the port host the Zicclsm evidence of mask 3.
Here the host receives the scope and the header fact that an occupied family requires Zicclsm.
Under RV64I and RV64IM both crossing families are empty, and the port windows add no member.

## Main definitions

* `withoutGather` appends the occupied links to the five configured routers.
* `emptyBytecode` hosts the port checks without an integer member.
* `emptyBatches` runs the schedule after commitment when the header reserves no M ranks.

## Main results

`Proofs/Schedule.lean` checks these batches against the header schedule.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Composition.Configured

open Interactive Interaction Verifier.Transcript Protocol Hosted Integer.Bridge
open Router Reduce.Ports Reduce.Cycles

variable {shape : Spec.Shape} {bundle : OracleBundle} {admitted : Verifier.Admitted}
  {geometry : PortGeometry} {view : TableView admitted bundle}

/-- The links follow the five configured routers. Their terminals read the native destination
and increment from the same proof message.
`crates/binary-jolt-verifier/src/verifier/lanes.rs::RouterSession::read_cycles` -/
def withoutGather (native : Memory.Bytecode.NativeConfiguration admitted)
    (trace : bundle.Data → BitTable admitted) (records : bundle.Data → List Rv64i.StraddleRecord)
    (placement : PortPlacement geometry view) (input : Cycles.Input admitted) :=
  let batch := nativeRouter native trace records input geometry placement.tables false
  let members := attachStraddles batch.batch (fun opening => opening)
    (links geometry native trace placement.tables input)
  { batch with batch := members }

/-- The bytecode window hosts the port checks without an integer member. The native
advice claim is absent, and the port reports start at member zero.
`crates/binary-jolt-verifier/src/verifier/memory/stream.rs::verify` -/
def emptyBytecode {inst : Spec.Instance shape} (scope : shape.configuration.InScope = true)
    (native : Memory.Bytecode.NativeConfiguration admitted) (rows : NativeRows inst native)
    (trace : bundle.Data → BitTable admitted) (placement : PortPlacement geometry view)
    (occupied : (schedule placement).occupied = true → native.configuration.zicclsm = true)
    (opening : LastOpening view) (claims : MemoryClaims native placement) : Batches bundle :=
  let host : PortsOnlyHost bundle :=
    ⟨admitted, native, configured_of_scope rows scope, admitted.dims.bytecode.1, trace,
      schedule placement, congrArg PortGeometry.logCycles placement.dimensions,
      placement.ram, occupied⟩
  let input : host.batch.Input := ⟨claims.bytecode host.occupancy, (), claims.ports⟩
  Batches.applyBatch host.batch.run input
      (PhaseMap.hosted .memoryBytecode (2 + host.schedule.occupied.toNat)) fun output =>
    let tensors := portTensors placement claims.ports output.2.2.1.2 0
      (shape := host.batch.shape) (shapes := host.batch.shapes) output.2.2.2
    claims.reduction (host.batch.addressOutput output) none [] tensors opening

/-- The verifier skips the arithmetic front, registration draws and pointer draws
only when the header reserves no M ranks. A load or store still changes the routing,
the memory arguments and the final opening.
`crates/binary-jolt-arith/src/integer/placement.rs::RecordPlacement::pointer`,
`crates/binary-jolt-verifier/src/statement/integer.rs::FamilyDescriptor::has_integer_records`,
`crates/binary-jolt-verifier/src/verifier.rs::verify_body` -/
def emptyBatches (inst : Spec.Instance shape) (scope : shape.configuration.InScope = true) :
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
                (emptyBytecode scope native rows trace placement (families_enabled inst)
                  (.original (originalAccess view)))

end BinaryJoltQed.Piop.Composition.Configured
