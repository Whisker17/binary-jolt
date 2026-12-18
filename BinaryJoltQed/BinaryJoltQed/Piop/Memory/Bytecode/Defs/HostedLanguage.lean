import BinaryJoltQed.Piop.Memory.Bytecode.Defs.Hosted
import BinaryJoltQed.Piop.Memory.Bytecode.Defs.Interface

/-!
# Claims and errors of the hosted bytecode batch

The host tests the bytecode claim, the live M claims and the port claims on the same oracles.
Only the last bytecode address rounds fix coordinates of the bytecode mirror residuals.

## Main definitions

* `hostedInputLanguage` and `hostedOutputLanguage` describe the claims before and after the host.
* `HostedMemberTermsAgree` gives the terminal obligation for the supplied members.
* `hostedRoundError` assigns each challenge the error of its phase.
* `projectHostedInput` and `updateHostedOutput` read and extend the record between batches.

## Main results

`Statements.lean` states completeness and both round-by-round security properties of the host.

## References

* `docs/arklib-model/obligations.md`, "Deferred residuals".
* `crates/binary-jolt-verifier/src/verifier/memory/stream.rs::verify`.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Memory.Bytecode

open scoped ENNReal
open Interactive Interaction PFunctor FreeM
open BinaryJoltQed.Verifier BinaryJoltQed.Verifier.Transcript
open Reduce.Ports (PortGeometry PortInput occupiedFamilies parameterInputLanguage parameterRbrError)

variable {admitted : Admitted}

/-- Each M target is the sum over its own record window. A zero-round record has one
Boolean vertex, so its target must equal its constant summand. The port inputs must satisfy
the port identities for every choice of the late parameters. The configured input language
also requires the halt check, the bytecode identity and vanishing mirror polynomials at $r_3$.
`crates/binary-jolt-verifier/src/verifier/memory/stream.rs::verify` -/
def hostedInputLanguage (native : NativeConfiguration admitted) (occupancy : Occupancy)
    (members : BytecodeMembers admitted) :
    Set (HostedInput native occupancy (some members) × members.bundle.Data) :=
  {input |
    let ((record, targets, ports), data) := input
    (record, members.trace data) ∈ configuredInputLanguage admitted native occupancy ∧
      (∀ index, targets index = Hosted.cubeSum ((members.records.get index).2.summand data)) ∧
      (ports, data) ∈ parameterInputLanguage (O := members.bundle) members.geometry
        members.reads members.view}

/-- The host reports the true native and member values, together with any deferred residual.
The bytecode output uses the host's native value and the last $b$ coordinates of its point.
At this address the configured output language checks both the address claim and every
covered bytecode mirror residual at $r_3$.
`crates/binary-jolt-verifier/src/stages/memory/bytecode/verify.rs::Inputs::finish_stream` -/
def hostedOutputLanguage (native : NativeConfiguration admitted) (occupancy : Occupancy)
    (members : BytecodeMembers admitted) :
    Set (HostedOutput native occupancy (some members) × members.bundle.Data) :=
  {output |
    let ((record, targets, ports, draws, result), data) := output
    let part := bytecodeNative (bundle := members.bundle) members.trace native occupancy
      record.points record.coefficients
    record.aBc = Hosted.tailPoint admitted.logKBytecode result.1 ∧
      record.addressClaim = result.2.2.1 (0 : Fin 1) ∧
      (record, members.trace data) ∈ configuredOutputLanguage admitted native occupancy ∧
      (result, data) ∈ Hosted.hostOutputLanguage part (members.prepare targets ports draws).1}

/-- Each member checked at the terminal must evaluate its summand on honest outputs.
The obligation ranges over all points, coefficients and port parameters because the host
checks the members together after these draws.
`crates/binary-jolt-verifier/src/stages/hosted.rs::HostedRounds::check_terminal` -/
def HostedMemberTermsAgree (native : NativeConfiguration admitted) (occupancy : Occupancy)
    (members : BytecodeMembers admitted) : Prop :=
  ∀ (points : Points admitted) (coefficients : Fin (17 + addedDraws native occupancy) → F128)
      targets ports draws,
    Hosted.MemberTermsAgree
      (bytecodeNative (bundle := members.bundle) members.trace native occupancy points coefficients)
      (members.prepare targets ports draws).1

/-- Without occupied ports there is no parameter challenge to charge. Otherwise the loss
is the largest loss among the occupied families, divided by the field size.
`crates/binary-jolt-verifier/src/stages/reduce/ports/batch/draws.rs::family_parameter_groups` -/
def portPhaseError (geometry : PortGeometry) :
    (empty : Bool) → ChallengeNode oracleRoles (portPhaseProtocolSpec geometry empty) → ℝ≥0∞
  | true => fun _ => 0
  | false => parameterRbrError geometry

/-- The verifier charges $1/q$ for the bytecode coefficients, the port parameter error only
when ports are occupied, then the host error for joint batching and each scheduled round.
In the native tail the round degree is at least two, so the same bound covers the mirror
residuals that the address challenges restrict.
`crates/binary-jolt-verifier/src/stages/hosted.rs::HostSchedule::new` -/
def hostedRoundError (native : NativeConfiguration admitted) (occupancy : Occupancy)
    (members : BytecodeMembers admitted) :
    ChallengeNode oracleRoles (hostedProtocolSpec native occupancy (some members)) → ℝ≥0∞ :=
  let empty := (occupiedFamilies members.geometry).isEmpty
  let shapes := members.first :: members.rest
  combineDraw (m := fun _ => ℝ≥0∞) oracleRoles
    (configuredCoefficientProtocolSpec (addedDraws native occupancy))
    (fun _ => FreeM.append (portPhaseProtocolSpec members.geometry empty)
      fun _ => jointProtocolSpec members)
    (fun _ => (Fintype.card F128 : ℝ≥0∞)⁻¹) fun _ =>
  combineDraw (m := fun _ => ℝ≥0∞) oracleRoles (portPhaseProtocolSpec members.geometry empty)
    (fun _ => jointProtocolSpec members) (portPhaseError members.geometry empty) fun _ =>
  combineDraw (m := fun _ => ℝ≥0∞) oracleRoles
    (Hosted.hostProtocolSpec (bytecodeShape admitted) shapes) (fun _ => OracleProtocolSpec.done)
    (Hosted.hostRbrError (bytecodeShape admitted) shapes) fun _ _ => 0

/-- The optional parameter phase samples its vector uniformly when present. -/
@[reducible] def portPhaseUniformChallenges (geometry : PortGeometry) :
    (empty : Bool) → Choreo.HasUniformChallenges (portPhaseProtocolSpec geometry empty)
  | true => Choreo.HasUniformChallenges.done
  | false => inferInstance

/-- All challenges of the nonempty host are uniform, including those before the joint draw. -/
@[reducible] instance hostedUniformChallenges (native : NativeConfiguration admitted)
    (occupancy : Occupancy) (members : BytecodeMembers admitted) :
    Choreo.HasUniformChallenges (hostedProtocolSpec native occupancy (some members)) :=
  @Choreo.HasUniformChallenges.challenge (Fin (17 + addedDraws native occupancy) → F128)
    inferInstance _ <|
    @Choreo.HasUniformChallenges.append _ _
      (portPhaseUniformChallenges members.geometry (occupiedFamilies members.geometry).isEmpty)
      fun _ => inferInstance

/-- Read the bytecode claims, M targets and port inputs from the same earlier record.
The port parameters come later, after the bytecode draw.
`crates/binary-jolt-verifier/src/verifier/memory/stream.rs::verify` -/
def projectHostedInput {native : NativeConfiguration admitted} {occupancy : Occupancy}
    {Record : Type} (members : BytecodeMembers admitted)
    (view : ConfiguredView admitted native occupancy Record)
    (targets : Record → Fin members.records.length → F128)
    (ports : Record → PortInput members.geometry) (record : Record) :
    HostedInput native occupancy (some members) :=
  (projectConfiguredInput view record, targets record, ports record)

/-- Keep the earlier record and append the bytecode result, late parameters and host
endpoints. The earlier record already holds the M targets, port inputs and upstream points.
`crates/binary-jolt-verifier/src/verifier/memory/stream.rs::verify` -/
def updateHostedOutput {native : NativeConfiguration admitted} {occupancy : Occupancy}
    {Record : Type} (members : BytecodeMembers admitted) (record : Record)
    (output : HostedOutput native occupancy (some members)) :
    (Record × ConfiguredAddition admitted native occupancy) ×
      Reduce.Ports.ParameterDraws members.geometry ×
      Hosted.HostOutput (bytecodeShape admitted) (members.first :: members.rest) :=
  let (bytecode, _, _, draws, result) := output
  (updateConfiguredOutput record bytecode, draws, result)

end BinaryJoltQed.Piop.Memory.Bytecode
