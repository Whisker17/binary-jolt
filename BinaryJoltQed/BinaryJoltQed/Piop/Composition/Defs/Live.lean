import BinaryJoltQed.Piop.Composition.Defs.Empty
import BinaryJoltQed.Piop.Composition.Proofs.Bridge
import BinaryJoltQed.Piop.Integer.Bridge.Defs.Configured

/-!
# The batches with live integer records

The gather shares the slot and cycle points with the native routers.

## Main definitions

* `slotsWithGather` shares the six word-bit rounds with the gathers.
* `gatherHost` runs the five native routers, the gather and the occupied links together.
* `LivePlan.registered` carries the resulting claims through the final openings.
* `LivePlan.afterPrologue` registers the endpoints at the joint outer point.

## Main results

The statements for the two branches are in `Statements.lean`.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Composition

open scoped Interactive.Choreo.ProtocolNotation
open Interactive Interaction Verifier.Transcript Protocol Hosted Integer Integer.Bridge
open Router Reduce.Ports Reduce.Cycles

variable {shape : Spec.Shape} {inst : Spec.Instance shape} {bundle : OracleBundle}

/-- The slot routers read the whole commitment, including the straddle rectangles.
The two lane coefficients precede the common prefix.
`crates/binary-jolt-verifier/src/bitz/bridge/slots/stream.rs::verify_stream` -/
def slotsWithGather (view : BridgeView bundle)
    (routing : Slots.NativeRouting ⟨view.logT⟩ bundle)
    (coverage : CoverageOutput view.logRecords view.sourceCount view.registration.endpointCount) :
    Choreo.OracleScript (Slots.Input ⟨view.logT⟩) bundle (SlotRecord view) bundle
      (Slots.prefixedProtocolSpec (gatherShapes view.sourceCount)) Unit Unit :=
  protocol
    input record
    verifier sends challenge lanes : Fin 2 → F128
    run result, oracles data : bundle ← fun _ =>
      let input : RegisteredSlots view Slots.slotsShape :=
        ⟨![Slots.slotClaim record lanes], coverage⟩
      slotsPrefixProtocol (Slots.slotsNative routing record lanes) view input.weights
        input.projectInput
    output ⟨record, lanes, result⟩, oracles data

/-- The native openings supply the advice coverage and the cells shared with the gather.
No other advice family contributes under mask 3.
`crates/binary-jolt-verifier/src/verifier/lanes.rs::RouterSession::read_cycles` -/
def gatherHost (inst : Spec.Instance shape) (view : BridgeView bundle)
    (placement : PortPlacement (portGeometry inst view.straddleLoad view.straddleStore)
      (committedTable view))
    (coverage : CoverageOutput view.logRecords view.sourceCount view.registration.endpointCount)
    (record : SlotRecord view) (reads : List BridgeRead) : CycleHost bundle :=
  let geometry := portGeometry inst view.straddleLoad view.straddleStore
  { view := view
    Statement := Unit
    phase := linkPhase geometry
    native := nativeRouter geometry view.bytecode view.trace view.straddles placement.tables
      record.projectInput true
    ports := noLinks view.admitted bundle _
    straddles := links geometry view.bytecode view.trace placement.tables record.projectInput
    membershipPoint := coverage.membershipPoint
    coefficients := coverage.coefficients
    slots _ := record
    sharedInput _ := rfl
    readCount := reads.length
    reads := reads.get
    values := id
    advice output := output.2.1.adviceValue
    otherCounts _ _ := 0 }

namespace LivePlan

variable (live : LivePlan inst)

/-- Registration fixes the gather sources. Pointer certificate and column coefficients
come from one draw. The pointer claims precede the advice claims and the port claims.
`crates/binary-jolt-verifier/src/bitz/bridge/coverage.rs::RegisteredCoverage::prepare`,
`crates/binary-jolt-verifier/src/verifier/memory/stream.rs::verify` -/
def registered (view : BridgeView bundle)
    (placement : PortPlacement (portGeometry inst view.straddleLoad view.straddleStore)
      (committedTable view))
    (certificate : PointerCertificateView view) (reads : List BridgeRead) (endpoints : MEndpoints)
    (input : Slots.Input ⟨view.logT⟩) (opening : LastOpening (committedTable view)) :
    Batches bundle :=
  let geometry := portGeometry inst view.straddleLoad view.straddleStore
  let tables := machineTables (bundle := bundle) view.bytecode view.trace view.straddles
  let routing := Slots.NativeRouting.configured tables view.straddleLoad
  Batches.applyBatch (coverageProtocol view) view.registration.endpointValues
      (Ledger.coveragePhaseId view.logRecords view.registration.endpointCount) fun coverage =>
    Batches.applyBatch (slotsWithGather view routing coverage) input
        (PhaseMap.hosted .routerSlots 2) fun record =>
      let host := gatherHost inst view placement coverage record reads
      Batches.applyBatch host.run ()
          (PhaseMap.hosted .routerCycles (1 + host.phase.isSome.toNat)) fun result =>
        let router := routerClaims geometry record.projectInput result.2.2.1 result.1.native.2.1
          result.2.1 result.2.2.2
        Batches.applyBatch (Ledger.prepareSharedRecords view certificate router.cycle reads.length)
          (host.projectInput result.1)
          (Ledger.recordPhaseId view certificate reads.length) fun prepared =>
          memory view.bytecode placement view.trace router fun claims =>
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
              claims.reduction (bytecode.batch.addressOutput output) projected.2 integer tensors opening

/-- The joint outer run fixes both the native slot claim and the sparse reports.
The original commitment remains the source of all the registered reads.
`crates/binary-jolt-verifier/src/verifier/outer.rs::verify_outer_stream` -/
def outerWithBridge {read : bundle.Data → Witness shape} (view : BridgeView bundle)
    (matched : live.Matches read view) (certificate : PointerCertificateView view)
    (extend : bundle.Data → live.front.stage.extended.Data) (split : live.front.stage.Split)
    (prologue : Records.SparseOutput Unit (live.front.stage.sparseShape split).drawCount)
    (opening : ∀ view : BridgeView bundle,
      HostOutput (outerShape view.logT) (live.members split prologue).shapes →
        LastOpening (committedTable view)) : Batches bundle :=
  let placement := portPlacement matched.native (committedTable view) matched.sheets _
    (live.geometry_eq matched)
  let batch := live.members split prologue
  let tables := machineTables (bundle := bundle) view.bytecode view.trace view.straddles
  outer tables view.straddleLoad
      (projectMembers (bundle := bundle) (extended := live.front.stage.extended)
        extend batch.members) batch.claims fun result =>
    let orderExists := live.order_exists matched split prologue result
    let order := Classical.choice orderExists.choose_spec.2.2
    let stage := live.front.stage
    let endpoints := stage.endpoints (nativeShape := outerShape view.logT) split
      (stage.sparseShape split) (stage.prologueOutput split prologue).2 batch result
    live.registered order.registeredView placement
      ⟨certificate.ranks, certificate.ranks_eq, certificate.placed⟩ orderExists.choose.reads
      endpoints (slotInput (domain := ⟨view.logT⟩) (shapes := batch.shapes) result)
      (opening view result)

/-- Prepare the gather sources and the certificate on the original commitment.
`crates/binary-jolt-verifier/src/bitz/bridge/coverage.rs::RegisteredCoverage::prepare` -/
def afterPrologue (read : bundle.Data → Witness shape)
    (extend : bundle.Data → live.front.stage.extended.Data) (split : live.front.stage.Split)
    (prologue : Records.SparseOutput Unit (live.front.stage.sparseShape split).drawCount)
    (opening : ∀ view : BridgeView bundle,
      HostOutput (outerShape view.logT) (live.members split prologue).shapes →
        LastOpening (committedTable view)) : Batches bundle :=
  let view := live.bridge read
  live.outerWithBridge view (live.bridge_matches read)
    ⟨view.registration.placement.ranks, rfl, live.certificate_placed read⟩
    extend split prologue opening

end LivePlan

end BinaryJoltQed.Piop.Composition
