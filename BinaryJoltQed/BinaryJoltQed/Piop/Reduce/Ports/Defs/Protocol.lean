import BinaryJoltQed.Piop.Reduce.Ports.Defs.Members

/-!
# The parameter protocol and the port claims

`parameterProtocol` draws the late parameters of the occupied straddle families, the first step
of `reduce.ports`. Its input claim is that every port member's target is the sum of its summand
for every value of the parameters: the record relations hold as identities in the parameters.
Its output claim is that they hold at the drawn parameters, which is the input claim of the
hosted batch for the members `portMembers`. After that batch, `portClaims` lists the record and
port endpoints that the members report, the claims on the committed record columns that the
next batch joins in family order.

## Main definitions

* `parameterProtocol`, `parameterInputLanguage`, `parameterOutputLanguage`.
* `ParameterOutput`, `projectInput`, `updateOutput`: the interface with the stages around it.
* `batchTargets`, `reportedPortClaims` connect the host inputs and outputs to the two reductions.

## Main results

See `BinaryJoltQed.Piop.Reduce.Ports.Statements`.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Reduce.Ports

open scoped Interactive.Choreo.ProtocolNotation
open Interactive Interaction Verifier.Transcript
open BinaryJoltQed.Piop.Hosted (MemberShape cubeSum tailPoint)

variable {O : OracleBundle}

/-- The output statement of the parameter phase: the inputs and the drawn parameters. -/
abbrev ParameterOutput (geometry : PortGeometry) : Type :=
  PortInput geometry × ParameterDraws geometry

/-- **The parameter phase of the port reductions.** The input is the earlier stages' values
(`PortInput`), with the record tables attached as oracles. The verifier draws the late
parameters of every occupied family as one vector, in key order, and the phase outputs the
inputs with the draws, the oracles unchanged. The prover sends nothing and the verifier checks
nothing.
`crates/binary-jolt-verifier/src/stages/reduce/ports/batch/draws.rs::draw_parameters`,
`crates/binary-jolt-verifier/src/stages/reduce/ports/batch/pipeline.rs::prepare_ports` -/
def parameterProtocol (geometry : PortGeometry) :
    Choreo.OracleScript (PortInput geometry) O (ParameterOutput geometry) O
      (parameterProtocolSpec geometry) Unit Unit := by
  unfold parameterProtocolSpec
  split
  · exact protocol
      input statement, oracles tables
      output (statement, (fun _ => 0 : ParameterDraws geometry)), oracles tables
  · exact protocol
      input statement, oracles tables
      verifier sends challenge draws : ParameterDraws geometry
      output (statement, draws), oracles tables

/-- **The true inputs of the parameter phase**: for every value of the parameters, every port
member's target is the sum of its summand over the Boolean cube of its window. -/
def parameterInputLanguage (geometry : PortGeometry)
    (reads : (family : StraddleFamily) → PointerReads geometry family)
    (view : O.Data → PortTables geometry) : Set (PortInput geometry × O.Data) :=
  {input | ∀ draws, ∀ claim ∈ portMemberClaims geometry reads view input.1 draws,
    claim.target = cubeSum (claim.member.summand input.2)}

/-- **The true outputs of the parameter phase**: at the drawn parameters, every port member's
target is the sum of its summand over the Boolean cube, the input claim of the hosted batch for
`portMembers` (`Hosted.hostInputLanguage`). -/
def parameterOutputLanguage (geometry : PortGeometry)
    (reads : (family : StraddleFamily) → PointerReads geometry family)
    (view : O.Data → PortTables geometry) : Set (ParameterOutput geometry × O.Data) :=
  {output | ∀ claim ∈ portMemberClaims geometry reads view output.1.1 output.1.2,
    claim.target = cubeSum (claim.member.summand output.2)}

/-- The input of the parameter phase from the record of an earlier stage: its projection. -/
def projectInput {geometry : PortGeometry} {Record : Type} (project : Record → PortInput geometry)
    (record : Record) : PortInput geometry :=
  project record

/-- The record after the parameter phase: the whole record of the earlier stage, kept, with the
phase's output appended. -/
def updateOutput {geometry : PortGeometry} {Record : Type} (record : Record)
    (output : ParameterOutput geometry) : Record × ParameterOutput geometry :=
  (record, output)

/-- The native targets come first, followed by the record targets and the port targets.
The host draws one coefficient for each position in this vector.
`crates/binary-jolt-verifier/src/stages/hosted.rs::reduce` -/
def batchTargets {shape : Hosted.NativeShape} (nativeTargets : Fin shape.claimCount → F128)
    (claims : List (HostedClaim O)) :
    Fin (shape.claimCount + (claimShapes claims).length) → F128 :=
  Fin.append nativeTargets (claimTargets claims)

/-- Extract each family's single output block at the record suffix of the host point.
The number of preceding members fixes the position of the first port output.
`crates/binary-jolt-verifier/src/stages/reduce/ports/batch/carrier.rs::with_port_members` -/
def reportedPortClaims {geometry : PortGeometry} {admitted : Verifier.Admitted}
    {view : Cycles.TableView admitted O} (placement : PortPlacement geometry view)
    (input : PortInput geometry) (draws : ParameterDraws geometry)
    (preceding : List (HostedClaim O)) (shape : Hosted.NativeShape)
    (output : Hosted.HostOutput shape (claimShapes
      (batchClaims geometry (pointerReads geometry) placement.tables input draws preceding))) :
    List (Cycles.TensorClaim view) :=
  let outputs := List.ofFn fun member => List.ofFn (output.2.2.2.1 member)
  portClaims placement input draws
    (fun family => tailPoint (geometry.recordBits family + 1) output.1)
    fun family index =>
      let first := familyPosition (O := O) geometry (pointerReads geometry) placement.tables
        input draws preceding.length family
      (outputs.getD first []).getD index.val 0

end BinaryJoltQed.Piop.Reduce.Ports
