import BinaryJoltQed.Piop.Composition.Defs.Memory.Bytecode
import BinaryJoltQed.Piop.Memory.Bytecode.Defs.Hosted
import BinaryJoltQed.Piop.Reduce.Ports.Defs.Epoch1.Protocol
import BinaryJoltQed.Piop.Reduce.Ports.Proofs.Epoch1.Materialization

/-!
# Joint bytecode, record and port check for epoch 1

The verifier checks the halt row, draws the configured bytecode coefficients, then draws the
late parameters of the occupied ports. The address, record and port members share one host
point. Each member opens its own suffix, including the empty suffix for a single record.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Composition.Epoch1

open scoped Interactive.Choreo.ProtocolNotation
open Interactive Interaction PFunctor FreeM Verifier Verifier.Transcript Router.Cycles Integer.Bridge
open Hosted Memory.Bytecode
open Reduce.Ports (HostedClaim claimShapes occupiedFamilies)
open Reduce.Ports.Epoch1 (Geometry PortOutput crossingShapes placedRows portProtocol portProtocolSpec)
open Reduce.Cycles (TableView)

/-- One quadratic native claim, with the bytecode address as its only opening. -/
abbrev addressShape := bytecodeShape

/-- The prepared M member precedes all ports, even for a zero-round reservation.
`crates/binary-jolt-verifier/src/bitz/bridge/coverage.rs::RegisteredCoverage::prepare` -/
def integerRecord {O : OracleBundle} {bridge : BridgeView O} (m : MJoin bridge)
    (after : m.toJoinHost.AfterBatch) {certificate : PointerCertificateView bridge}
    (prepared : RecordPreparation bridge certificate (Integer.Bridge.readPlan bridge).length) :
    HostedClaim O :=
  ⟨recordShape bridge certificate,
    recordMember bridge certificate m.weights (m.toJoinHost.bitPoint after.output)
      (m.toJoinHost.cyclePoint after.output) prepared.pointerDraws,
    recordInputClaim prepared.pointerDraws (m.mInput after.output after.outcome).pushed
      prepared.contribution⟩

/-- The record reports the pointer reads at its own suffix of the joint point. The first
member is still the record when that suffix is empty.
`crates/binary-jolt-verifier/src/bitz/bridge/coverage.rs::RecordReduction::claims` -/
def integerTensors {O : OracleBundle} {bridge : BridgeView O} (m : MJoin bridge)
    (after : m.toJoinHost.AfterBatch) {certificate : PointerCertificateView bridge}
    (prepared : RecordPreparation bridge certificate (Integer.Bridge.readPlan bridge).length)
    {shapes : List MemberShape}
    (result : HostOutput (addressShape bridge.admitted)
      (claimShapes [integerRecord m after prepared] ++ shapes)) :
    List (Reduce.Cycles.TensorClaim (committedTable bridge)) :=
  List.ofFn (pointerClaims bridge certificate (m.toJoinHost.cyclePoint after.output)
    (mirrorCoefficients prepared.pointerDraws) (tailPoint bridge.logRecords result.1)
    (result.2.2.2.1 ⟨0, Nat.zero_lt_succ _⟩))

namespace CycleSource

variable {admitted : Admitted} {oracles : ConfiguredOracles admitted}
    {host : JoinHost admitted oracles}
    {view : TableView admitted oracles.bundle} {placement : Placement view}
    (source : CycleSource host placement)
    (cycle : CycleResult host source.links placement)
    (claims : MemoryClaims (geometry := portGeometry placement.frame) source.native view
      ((Crossings.fromRouter cycle.after).sources source.records))

/-- The native vector includes a draw for each configured consumer. -/
abbrev AddressCoefficients :=
  Fin (17 + addedDraws source.native (bytecodeOccupancy placement.frame)) → F128

/-- The configured native polynomial uses the trace of the same commitment as the ports.
`crates/binary-jolt-verifier/src/stages/memory/bytecode/verify.rs::Inputs::finish_stream` -/
def addressPart (coefficients : source.AddressCoefficients) :
    NativePart oracles.bundle (addressShape admitted) :=
  bytecodeNative (bundle := oracles.bundle) source.trace source.native
    (bytecodeOccupancy placement.frame) (source.bytecode cycle claims).base.points coefficients

variable (preceding : List (HostedClaim oracles.bundle))

/-- The checked address and ports, retaining the reports of preceding record members. -/
structure BytecodeResult where
  /-- The address claim at the native suffix of the host point. -/
  address : ConfiguredOutput admitted source.native (bytecodeOccupancy placement.frame)
  /-- Late parameters, point and field vectors at the occupied families. -/
  ports : PortOutput (.ofPlaced placement.frame)
  /-- The joint output, including the pointer reads of any preceding record. -/
  hosted : HostOutput (addressShape admitted)
    (claimShapes preceding ++ crossingShapes (.ofPlaced placement.frame))

/-- Project all three kinds of opening from a single checked host output. -/
def bytecodeResult (coefficients : source.AddressCoefficients)
    (result : PortOutput (.ofPlaced placement.frame) × HostOutput (addressShape admitted)
      (claimShapes preceding ++ crossingShapes (.ofPlaced placement.frame))) :
    source.BytecodeResult preceding where
  address := hostedNativeOutput (source.bytecode cycle claims) coefficients
    (claimShapes preceding ++ crossingShapes (.ofPlaced placement.frame)) result.2
  ports := result.1
  hosted := result.2

/-- The port members read the committed indicators and increments directly from the sheets.
The late parameter phase is absent when no crossing family is occupied.
`crates/binary-jolt-verifier/src/stages/memory/bytecode/verify.rs::draw_host_challenges`,
`crates/binary-jolt-verifier/src/stages/reduce/ports/batch/pipeline.rs::prepare_ports` -/
def bytecodeProtocol : Choreo.OracleScript Unit oracles.bundle
    (source.BytecodeResult preceding) oracles.bundle
    (OracleProtocolSpec.challenge source.AddressCoefficients
      (FreeM.append (portProtocolSpec (.ofPlaced placement.frame) (addressShape admitted)
        (claimShapes preceding)) fun _ => OracleProtocolSpec.done)) Unit Unit :=
  protocol
    input _statement
    verifier checks "final row halts" : configuredHaltCheck admitted source.native = true
    verifier sends challenge coefficients : source.AddressCoefficients
    run result, oracles data : oracles.bundle ← fun _ =>
      portProtocol (O := oracles.bundle) (shape := addressShape admitted) (.ofPlaced placement.frame)
        (fun data => placedRows placement.frame (placement.bit data))
        (source.addressPart cycle claims coefficients) preceding
        (fun _ => configuredInputClaim admitted source.native (bytecodeOccupancy placement.frame)
          (source.bytecode cycle claims) coefficients)
        (cycle.ports source.records claims)
    output source.bytecodeResult cycle claims preceding coefficients result, oracles data

/-- Draw the native coefficients, optional port parameters and host coefficients before
the first joint round. -/
def withBytecode (rest : source.BytecodeResult preceding → Batches oracles.bundle) :
    Batches oracles.bundle :=
  let occupied := !(occupiedFamilies (portGeometry placement.frame)).isEmpty
  Batches.applyBatch (source.bytecodeProtocol cycle claims preceding) ()
    (PhaseMap.hosted .memoryBytecode (2 + occupied.toNat)) rest

end CycleSource

end BinaryJoltQed.Piop.Composition.Epoch1
