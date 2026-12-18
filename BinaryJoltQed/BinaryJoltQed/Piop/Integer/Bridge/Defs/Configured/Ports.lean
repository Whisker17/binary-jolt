import BinaryJoltQed.Piop.Reduce.Ports.Defs.Protocol

/-!
# The late port parameters of the bytecode batch

The public geometry fixes the windows before the verifier draws any coefficients.
After drawing the native bytecode coefficients the verifier samples the parameters
of the occupied families. Only then does it form their members and claimed sums.

## Main definitions

* `PortSchedule` relates the public windows to the families in `Reduce.Ports`.
* `portPhase` runs the parameter protocol exactly when a family is occupied.
* `PortSchedule.members` and `PortSchedule.targets` read the same parameter output.

## Main results

`BytecodeParametersIff` in `ConfiguredStatements` identifies the host claims after this draw.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Integer.Bridge

open scoped ENNReal Interactive.Choreo.ProtocolNotation
open Interactive Interaction Verifier.Transcript Hosted Reduce.Ports

/-- The port windows fixed by admission. The reads and tables refer to the same
commitment as the bytecode batch. The shape equality lets the protocol fix the wire
types before it knows the port inputs or late draws.
`crates/binary-jolt-verifier/src/hosting.rs::Hosting::with_port_schedule` -/
structure PortSchedule (O : OracleBundle) where
  /-- The families present and the sizes of their record tables. -/
  geometry : PortGeometry
  /-- The admitted pointer reads of each family. -/
  reads : (family : StraddleFamily) → PointerReads geometry family
  /-- The port records in the original oracle data. -/
  tables : O.Data → PortTables geometry
  /-- The public windows, degrees and opening counts in family order. -/
  shapes : List MemberShape
  /-- Every specialization has the advertised shape. -/
  shapes_eq : ∀ input draws, portShapes (O := O) geometry reads tables input draws = shapes

variable {O : OracleBundle}

/-- No family means no phase, including no empty challenge node.
`crates/binary-jolt-verifier/src/stages/reduce/ports/batch/draws.rs::draw_parameters` -/
def PortSchedule.occupied (schedule : PortSchedule O) : Bool :=
  !(occupiedFamilies schedule.geometry).isEmpty

/-- The optional challenge between the bytecode coefficients and the batching weights. -/
def portPhaseSpec (geometry : PortGeometry) : Bool → OracleProtocolSpec
  | true => parameterProtocolSpec geometry
  | false => OracleProtocolSpec.done

/-- Uniform challenges for the optional phase. -/
@[reducible] instance portPhaseUniform (geometry : PortGeometry) :
    (occupied : Bool) → Choreo.HasUniformChallenges (portPhaseSpec geometry occupied)
  | true => inferInstanceAs (Choreo.HasUniformChallenges (parameterProtocolSpec geometry))
  | false => inferInstanceAs (Choreo.HasUniformChallenges OracleProtocolSpec.done)

/-- The occupied families use the parameter protocol. With no family the parameter
vector is empty, and the verifier carries the inputs forward without a draw.
`crates/binary-jolt-verifier/src/stages/reduce/ports/batch/pipeline.rs::prepare_ports` -/
def portPhase (geometry : PortGeometry) : (occupied : Bool) →
    Choreo.OracleScript (PortInput geometry) O (ParameterOutput geometry) O
      (portPhaseSpec geometry occupied) Unit Unit
  | true => parameterProtocol geometry
  | false =>
    protocol
      input upstream, oracles data
      output (upstream, 0), oracles data

/-- The occupied phase has the ledger loss of `Reduce.Ports`. The empty phase has
no challenge to charge. -/
def portPhaseError (geometry : PortGeometry) : (occupied : Bool) →
    ChallengeNode oracleRoles (portPhaseSpec geometry occupied) → ℝ≥0∞
  | true => parameterRbrError geometry
  | false => fun _ => 0

namespace PortSchedule

variable (schedule : PortSchedule O)

/-- Before the draws, the port identities must hold for every choice of parameters. -/
def inputLanguage := parameterInputLanguage (O := O) schedule.geometry schedule.reads schedule.tables

/-- After the draws, the identities must hold at the parameters of this batch. -/
def outputLanguage :=
  parameterOutputLanguage (O := O) schedule.geometry schedule.reads schedule.tables

-- CHECK: crates/binary-jolt-verifier/src/stages/reduce/ports/batch/carrier.rs::with_port_members
-- appends the ports after the record members. A terminal reads its family's first output
-- at the corresponding position in the combined batch.
/-- Construct the ordered port members from the earlier claims and the fresh draws.
The preceding record members shift the shared outputs without changing the port windows.
`crates/binary-jolt-verifier/src/stages/reduce/ports/batch/pipeline.rs::prepare_ports` -/
def members (parameters : ParameterOutput schedule.geometry) (preceding : ℕ := 0) :
    HostedMembers O schedule.shapes :=
  let claims := portMemberClaims (O := O) schedule.geometry schedule.reads schedule.tables
    parameters.1 parameters.2 preceding
  have shapes : claimShapes claims = schedule.shapes := by
    rw [← schedule.shapes_eq parameters.1 parameters.2]
    simp only [claims, claimShapes, portShapes, portMemberClaims, List.map_flatMap, List.map_map,
      Function.comp_def, hostedClaim]
  shapes ▸ claimMembers claims

/-- Compute the claimed sums in that same order. Their number is the length of the
public window list because each port member has one target.
`crates/binary-jolt-verifier/src/stages/reduce/ports/batch/members.rs::member_target` -/
def targets (parameters : ParameterOutput schedule.geometry) :
    Fin schedule.shapes.length → F128 :=
  (schedule.shapes_eq parameters.1 parameters.2) ▸
    portTargets (O := O) schedule.geometry schedule.reads schedule.tables parameters.1 parameters.2

end PortSchedule

end BinaryJoltQed.Piop.Integer.Bridge
