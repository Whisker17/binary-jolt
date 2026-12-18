import BinaryJoltQed.Piop.Memory.Bytecode.Defs.Configured
import BinaryJoltQed.Piop.Reduce.Ports.Defs.Protocol
import BinaryJoltQed.Piop.SpartanOuter.Summand

/-!
# The bytecode read-address batch with hosted members

The verifier checks the final row and draws the bytecode coefficients $\gamma$. It draws
port parameters only for occupied port families. It then batches one bytecode claim with the
M record claims followed by the port claims. The host gives each claim one coefficient,
even a record claim with no rounds.
The native configuration and occupancy determine the bytecode claim independently of this list.

## Main definitions

* `bytecodeNative`, `bytecodeHostClaims` give the host its native part and ordered input claims.
* `BytecodeMembers` describes a nonempty list of members prepared at the port parameters.
* `hostedProtocolSpec`, `hostedProtocol` give the batch for any member list.

## Main results

`Statements.lean` states the native input and terminal identities and the specialization
with no members or no occupied ports.

## References

* `docs/executable-layer/mask3-events.md`.
* `crates/binary-jolt-verifier/src/verifier/memory/stream.rs::verify`.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Memory.Bytecode

open scoped Interactive.Choreo.ProtocolNotation
open Interactive Interaction PFunctor FreeM
open BinaryJoltQed.Verifier BinaryJoltQed.Verifier.Transcript
open Reduce.Ports (PortGeometry ParameterDraws PortInput PointerReads PortTables
  StraddleFamily occupiedFamilies portMemberClaims parameterProtocolSpec parameterProtocol)

attribute [local instance] SpartanOuter.fieldComparison SpartanOuter.lawfulFieldComparison

variable {admitted : Admitted} {bundle : OracleBundle}

/-- The native bytecode claim runs over the address variables at degree two. The prover sends
one value, the address claim.
`crates/binary-jolt-verifier/src/stages/memory/bytecode/bytecode_read.rs::BytecodeReadAddress` -/
def bytecodeShape (admitted : Admitted) : Hosted.NativeShape where
  claimCount := 1
  rounds := admitted.logKBytecode
  rounds_pos := admitted.dims.bytecode.1
  degrees _ := 2
  degrees_pos _ := Nat.zero_lt_succ 1
  valueCount := 1

/-- The native part of the host reads the trace sheet of the shared oracles through `trace`.
It uses the configured summand before any coordinate is fixed. The batching coefficient is one
in the summand and the terminal because the host multiplies both by the same weight. The sole
reported value is $z_{\mathrm{bc}}$ at the tail of the host point.
`crates/binary-jolt-verifier/src/stages/memory/bytecode/verify.rs::Inputs::reduce_stream` -/
def bytecodeNative (trace : bundle.Data → BitTable admitted)
    (native : NativeConfiguration admitted) (occupancy : Occupancy) (points : Points admitted)
    (coefficients : Fin (17 + addedDraws native occupancy) → F128) :
    Hosted.NativePart bundle (bytecodeShape admitted) :=
  let polynomial := fun data : bundle.Data =>
    (configuredSummand admitted native occupancy points coefficients 1).poly
      (initialCoordinates admitted) (trace data)
  { summand := fun _ data => CPoly.polyRingEquiv (polynomial data).1
    degreeOf_summand_le := fun _ data round =>
      (congrFun (CPoly.degreeOf_equiv (S := F128) (p := (polynomial data).1)) round).symm.le.trans
        ((polynomial data).2 round)
    values := fun data point _ =>
      configuredAddressClaimAt admitted native occupancy points coefficients point (trace data)
    term := fun point values _ =>
      configuredTerminalValue admitted native occupancy coefficients 1 (values (0 : Fin 1)) point }

/-- The unscaled native input claim followed by every member's claim in order. The host draws
one coefficient per entry.
`crates/binary-jolt-verifier/src/stages/hosted.rs::reduce` -/
def bytecodeHostClaims {native : NativeConfiguration admitted} {occupancy : Occupancy}
    {count : ℕ} (record : ConfiguredInput admitted native occupancy)
    (coefficients : Fin (17 + addedDraws native occupancy) → F128)
    (memberClaims : Fin count → F128) : Fin (1 + count) → F128 :=
  Fin.append (fun _ : Fin 1 => configuredInputClaim admitted native occupancy record coefficients)
    memberClaims

/-- A record or port member together with its public window and output count. -/
abbrev BytecodeMember (bundle : OracleBundle) :=
  (shape : Hosted.MemberShape) × Hosted.HostedMember bundle shape

-- CHECK: crates/binary-jolt-verifier/src/verifier/memory/stream.rs::verify appends the port
-- members after the records. Their terminals use the offset of the first family output.
/-- The ordered claims that follow the native claim. The M reductions keep their upstream
targets, including those with zero rounds. The port reductions and their targets come from
the same earlier claims and the same late parameters.
`crates/binary-jolt-verifier/src/verifier/memory/stream.rs::verify` -/
def orderedClaims (records : List (BytecodeMember bundle))
    (targets : Fin records.length → F128) (geometry : PortGeometry)
    (reads : (family : StraddleFamily) → PointerReads geometry family)
    (view : bundle.Data → PortTables geometry) (ports : PortInput geometry)
    (draws : ParameterDraws geometry) : List (BytecodeMember bundle × F128) :=
  List.ofFn (fun index => (records.get index, targets index)) ++
    (portMemberClaims (O := bundle) geometry reads view ports draws records.length).map
      fun claim => (⟨claim.shape, claim.member⟩, claim.target)

/-- The members and claimed sums of a fixed schedule, indexed in the same order. -/
abbrev PreparedClaims (bundle : OracleBundle) (shapes : List Hosted.MemberShape) :=
  Hosted.HostedMembers bundle shapes × (Fin shapes.length → F128)

/-- Index the members and their targets together, keeping every entry of the list. -/
def indexClaims : (claims : List (BytecodeMember bundle × F128)) →
    PreparedClaims bundle (claims.map fun claim => claim.1.1)
  | [] => (Hosted.noMembers, Fin.elim0)
  | claim :: rest =>
    let remaining := indexClaims rest
    (Fin.cases claim.1.2 remaining.1, Fin.cons claim.2 remaining.2)

/-- A nonempty schedule of M record and port reductions. The schedule fixes the message
types before the verifier draws the port parameters. Each `BytecodeMember` pairs a shape with
its hosted member, so the same type also describes an M reduction.
`crates/binary-jolt-verifier/src/hosting.rs::Hosting::before_bigint_records`,
`crates/binary-jolt-verifier/src/hosting.rs::Hosting::with_port_schedule` -/
structure BytecodeMembers (admitted : Admitted) where
  /-- The oracles shared by the trace and the records. -/
  bundle : OracleBundle
  /-- The trace sheet on which the bytecode claim is evaluated. -/
  trace : bundle.Data → BitTable admitted
  /-- The live M reductions in the order of the earlier record batch. -/
  records : List (BytecodeMember bundle)
  /-- The occupied port families and their parameter counts. -/
  geometry : PortGeometry
  /-- The pointer readings of each port family. -/
  reads : (family : StraddleFamily) → PointerReads geometry family
  /-- The committed record tables for the port reductions. -/
  view : bundle.Data → PortTables geometry
  /-- The shape of the first member, even when its window has no rounds. -/
  first : Hosted.MemberShape
  /-- The remaining shapes in batching order. -/
  rest : List Hosted.MemberShape
  /-- The shapes depend only on the public schedule. The claims and late parameters
  determine the polynomials and targets but cannot change the messages. -/
  schedule : ∀ targets ports draws,
    (orderedClaims records targets geometry reads view ports draws).map
      (fun claim => claim.1.1) = first :: rest

/-- The prepared members and targets in the order of the public schedule. -/
def BytecodeMembers.prepare (members : BytecodeMembers admitted)
    (targets : Fin members.records.length → F128) (ports : PortInput members.geometry)
    (draws : ParameterDraws members.geometry) :
    PreparedClaims members.bundle (members.first :: members.rest) :=
  (members.schedule targets ports draws) ▸
    indexClaims (orderedClaims members.records targets members.geometry members.reads
      members.view ports draws)

/-- The shared oracles of the host, just the witness table with no members or no occupied ports. -/
abbrev hostOracles (admitted : Admitted) : Option (BytecodeMembers admitted) → OracleBundle
  | none => bitsOracle admitted
  | some members => members.bundle

/-- The bytecode claims, the upstream M targets and the inputs of the port reductions.
The port targets are computed only after the parameter draw. -/
abbrev HostedInput (native : NativeConfiguration admitted) (occupancy : Occupancy) :
    Option (BytecodeMembers admitted) → Type
  | none => ConfiguredInput admitted native occupancy
  | some members => ConfiguredInput admitted native occupancy ×
      (Fin members.records.length → F128) × PortInput members.geometry

/-- The native output and the data needed to interpret each reported endpoint. The earlier
M targets and port inputs identify the members whose outputs the host reports.
`crates/binary-jolt-verifier/src/verifier/memory/stream.rs::verify` -/
abbrev HostedOutput (native : NativeConfiguration admitted) (occupancy : Occupancy) :
    Option (BytecodeMembers admitted) → Type
  | none => ConfiguredOutput admitted native occupancy
  | some members => ConfiguredOutput admitted native occupancy ×
      (Fin members.records.length → F128) × PortInput members.geometry ×
      ParameterDraws members.geometry ×
      Hosted.HostOutput (bytecodeShape admitted) (members.first :: members.rest)

/-- The address point is the last $b$ challenges, even when a member has more than $b$ rounds.
The first and only native value is the address claim.
`crates/binary-jolt-verifier/src/stages/memory/bytecode/verify.rs::finish` -/
def hostedNativeOutput {native : NativeConfiguration admitted} {occupancy : Occupancy}
    (record : ConfiguredInput admitted native occupancy)
    (coefficients : Fin (17 + addedDraws native occupancy) → F128)
    (shapes : List Hosted.MemberShape)
    (result : Hosted.HostOutput (bytecodeShape admitted) shapes) :
    ConfiguredOutput admitted native occupancy :=
  ⟨record.base.points, coefficients, Hosted.tailPoint admitted.logKBytecode result.1,
    result.2.2.1 (0 : Fin 1)⟩

/-- The port parameter phase has no challenge when the occupied family list is empty.
`crates/binary-jolt-verifier/src/stages/reduce/ports/batch/pipeline.rs::prepare_ports` -/
abbrev portPhaseProtocolSpec (geometry : PortGeometry) : Bool → OracleProtocolSpec
  | true => OracleProtocolSpec.done
  | false => parameterProtocolSpec geometry

/-- Run the parameter phase on the port input. When no family is occupied, the parameter
vector has length zero and the verifier returns its unique value without making a draw.
`crates/binary-jolt-verifier/src/stages/reduce/ports/batch/pipeline.rs::prepare_ports` -/
def portPhase (bundle : OracleBundle) (geometry : PortGeometry) :
    (empty : Bool) → Choreo.OracleScript (PortInput geometry) bundle
      (Reduce.Ports.ParameterOutput geometry) bundle (portPhaseProtocolSpec geometry empty)
      Unit Unit
  | true =>
    protocol
      input ports, oracles data
      output (ports, fun _ => (0 : F128)), oracles data
  | false => parameterProtocol (O := bundle) geometry

/-- The joint batching coefficients, scheduled rounds and final messages. The verifier
computes its output after the final messages without another move. -/
abbrev jointProtocolSpec (members : BytecodeMembers admitted) : OracleProtocolSpec :=
  FreeM.append (Hosted.hostProtocolSpec (bytecodeShape admitted) (members.first :: members.rest))
    fun _ => OracleProtocolSpec.done

/-- The bytecode coefficients, the parameter draw for occupied ports and the joint host.
With M records alone, the joint batching coefficients immediately follow the bytecode draw.
`crates/binary-jolt-verifier/src/verifier/memory/stream.rs::verify` -/
abbrev hostedProtocolSpec (native : NativeConfiguration admitted) (occupancy : Occupancy) :
    Option (BytecodeMembers admitted) → OracleProtocolSpec
  | none => configuredProtocolSpec (addedDraws native occupancy) admitted.logKBytecode
  | some members =>
    OracleProtocolSpec.challenge (Fin (17 + addedDraws native occupancy) → F128) <|
      FreeM.append (portPhaseProtocolSpec members.geometry
        (occupiedFamilies members.geometry).isEmpty) fun _ => jointProtocolSpec members

/-- **The bytecode batch with its ordered members.** After the halt check and the draw of
$\gamma$, the verifier draws parameters only for occupied ports. The native part and the
prepared members run in `Hosted.hostProtocol`, which draws the joint coefficient vector, aligns every window
at the end of the rounds and scales each terminal term by its idle selectors. A zero-round
member thus receives a coefficient and a scale from every round. The empty list leaves the
configured native batch unchanged, including the Advice draw when M is configured but empty.
`crates/binary-jolt-verifier/src/stages/reduce/ports/batch/pipeline.rs::prepare_ports`,
`crates/binary-jolt-verifier/src/stages/memory/bytecode/verify.rs::Inputs::reduce_stream`,
`crates/binary-jolt-verifier/src/stages/memory/bytecode/verify.rs::Inputs::finish_stream` -/
def hostedProtocol (native : NativeConfiguration admitted) (occupancy : Occupancy) :
    (members : Option (BytecodeMembers admitted)) →
      Choreo.OracleScript (HostedInput native occupancy members) (hostOracles admitted members)
        (HostedOutput native occupancy members) (hostOracles admitted members)
        (hostedProtocolSpec native occupancy members) Unit Unit
  | none => configuredProtocol admitted native occupancy
  | some members =>
    protocol
      input record
      verifier checks "final row halts" : configuredHaltCheck admitted native = true
      verifier sends challenge γ : Fin (17 + addedDraws native occupancy) → F128
      run (ports, draws), oracles _prepared : members.bundle ← fun _ =>
        portPhase members.bundle members.geometry (occupiedFamilies members.geometry).isEmpty
          record.2.2
      run result, oracles data ← fun _ =>
        let claims := members.prepare record.2.1 ports draws
        Hosted.hostProtocol
          (bytecodeNative (bundle := members.bundle) members.trace native occupancy
            record.1.base.points γ) claims.1 (bytecodeHostClaims record.1 γ claims.2)
      output (hostedNativeOutput record.1 γ (members.first :: members.rest) result,
        record.2.1, ports, draws, result), oracles data

end BinaryJoltQed.Piop.Memory.Bytecode
