import BinaryJoltQed.Piop.Ledger.Defs.Ports

/-!
# Agreement of the port rounds with the ledger

The host aligns each member with the end of the bytecode batch. We compare both the
individual windows and the resulting sequence of round degrees.

## Main definitions

* `PortLaneDegreeLe`: the existing port summands meet the lane bound.
* `PortScheduleEq`: the hosted degrees agree with the ledger.

## Main results

The proofs are in `Piop/Ledger/Proofs/Ports.lean`.
-/

namespace BinaryJoltQed.Piop.Ledger

open Interactive
open BinaryJoltQed.Piop.Reduce.Ports

/-- The port summands have degree at most two in the lane bit. Only the lowest address
digit can vary with the lane. The other varying factor is the equality polynomial for
an access and the increment for a write. No assumption on the record count is needed.
`crates/binary-jolt-verifier/src/stages/reduce/ports/builder.rs::Builder::head_scope` -/
def PortLaneDegreeLe : Prop :=
  ∀ {oracle : OracleBundle} (geometry : PortGeometry)
    (reads : (family : StraddleFamily) → PointerReads geometry family)
    (view : oracle.Data → PortTables geometry) (input : PortInput geometry)
    (draws : ParameterDraws geometry),
    PortDegreesRespected (oracle := oracle) geometry reads view input draws

/-- The port windows and the degrees of the entire bytecode batch agree with the selected
schedule. The native part supplies the quadratic bytecode rounds. The M bridge supplies
its record window when present. The selected reads fix the port products and their scopes,
so even a single record with several RAM digits contributes only a quadratic lane round.
`crates/binary-jolt-verifier/src/hosting.rs::Hosting::with_port_schedule`,
`crates/binary-jolt-verifier/src/stages/hosted.rs::HostSchedule::new` -/
def PortScheduleEq : Prop :=
  ∀ (shape : Spec.Shape) {oracle : OracleBundle} (geometry : PortGeometry)
    (reads : (family : StraddleFamily) → PointerReads geometry family),
    SelectedPortReads shape geometry reads →
    ∀ (view : oracle.Data → PortTables geometry) (input : PortInput geometry)
      (draws : ParameterDraws geometry),
    ∃ hDegrees : PortDegreesRespected (oracle := oracle) geometry reads view input draws,
      let ports := scopedPortClaims (oracle := oracle) geometry reads view input draws hDegrees
      let schedule := ScheduleInputs.ofShape shape
      ∀ records : List Hosted.MemberShape,
        records.map (fun member => List.ofFn member.degrees) =
          schedule.bridge.toList.map BridgePlan.degrees →
        let members := records ++ ports.map HostedClaim.shape
        members.map (fun member => List.ofFn member.degrees) = schedule.hosted .memoryBytecode ∧
        ∀ native : Hosted.NativeShape, native.rounds = shape.logKBytecode →
          (∀ round, native.degrees round = 2) →
          List.ofFn (Hosted.degreeSchedule native members) =
            hostedDegrees shape.logKBytecode 2 (schedule.hosted .memoryBytecode)

end BinaryJoltQed.Piop.Ledger
