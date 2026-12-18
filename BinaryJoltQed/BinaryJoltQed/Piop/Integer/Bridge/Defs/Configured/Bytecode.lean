import BinaryJoltQed.Piop.Integer.Bridge.Defs.Configured.Ports
import BinaryJoltQed.Piop.Integer.Bridge.Defs.Records
import BinaryJoltQed.Piop.Memory.Bytecode.Defs.Configured

/-!
# The configured bytecode batch

The verifier checks the public halt row, draws the bytecode coefficients and then
draws the parameters of any occupied port families. The native address claim, the
optional integer record claim and the resulting port claims share one Sum-check.

## Main definitions

* `BytecodeBatch.run` runs the three phases over the original oracle bundle.
* `BytecodeHost.batch` puts the record first, even with an empty window.
* `PortsOnlyHost.batch` keeps every port member when the header reserves no M ranks.
* `BytecodeSchedule` selects between these two batches.

## Main results

The security statements and the zero-round selection rule are in `ConfiguredStatements`.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Integer.Bridge

open scoped ENNReal Interactive.Choreo.ProtocolNotation
open Interactive Interaction PFunctor FreeM Verifier.Transcript Hosted Memory.Bytecode
open Reduce.Ports (PortInput ParameterOutput)

variable {O : OracleBundle}

/-- The data shared by the two schedules. The schedule determines the windows before
the first draw. Its member and target functions use the output of the parameter phase.
`crates/binary-jolt-verifier/src/verifier/memory/stream.rs::verify` -/
structure BytecodeBatch (O : OracleBundle) where
  /-- The admitted dimensions of the address table. -/
  admitted : Verifier.Admitted
  /-- The public program and its configured consumers. -/
  bytecode : NativeConfiguration admitted
  /-- The bytecode address window is nonempty, as `NativeShape` requires. -/
  addressBits_pos : 0 < admitted.logKBytecode
  /-- The projection of the committed trace. -/
  trace : O.Data → BitTable admitted
  /-- The advice and straddle consumers used in the native claim. -/
  occupancy : Occupancy
  /-- The public shapes and reads of the port reductions. -/
  schedule : PortSchedule O
  /-- The extra input from record preparation, or `Unit` without a reservation.
  `crates/binary-jolt-verifier/src/verifier/memory/stream.rs::verify` -/
  Record : Type
  /-- The windows of all hosted members in wire order. -/
  shapes : List MemberShape
  /-- The scheduled members after the late parameters have been drawn. -/
  membersAt : ConfiguredInput admitted bytecode occupancy → Record →
    ParameterOutput schedule.geometry → HostedMembers O shapes
  /-- The target of each of these members. -/
  targetsAt : Record → ParameterOutput schedule.geometry → Fin shapes.length → F128
  /-- The integer record obligation carried across the parameter draw. -/
  recordHolds : ConfiguredInput admitted bytecode occupancy → Record → O.Data → Prop

namespace BytecodeBatch

variable (batch : BytecodeBatch O)

/-- The earlier claims, before any of the bytecode or port draws. -/
structure Input where
  /-- Fetched values and the points of the earlier batches. -/
  native : ConfiguredInput batch.admitted batch.bytecode batch.occupancy
  /-- The claims from the integer argument, absent without a live placement. -/
  record : batch.Record
  /-- The router and RAM claims used by the port reductions. -/
  ports : PortInput batch.schedule.geometry

/-- The 17 base coefficients and the coefficients for the configured consumers. -/
abbrev coefficientCount : ℕ := 17 + addedDraws batch.bytecode batch.occupancy

/-- One quadratic native claim, with a single address opening at the end. -/
def shape : NativeShape where
  claimCount := 1
  rounds := batch.admitted.logKBytecode
  rounds_pos := batch.addressBits_pos
  degrees _ := 2
  degrees_pos _ := by decide
  valueCount := 1

/-- The native polynomial before the batching draw. It multiplies the two extensions of
each configured factor pair. The membership term uses the configured variant lanes.
`crates/binary-jolt-verifier/src/stages/memory/bytecode/bytecode_read.rs::BytecodeReadAddress` -/
def polynomial (input : batch.Input) (coefficients : Fin batch.coefficientCount → F128)
    (data : O.Data) : MvPolynomial (Fin batch.admitted.logKBytecode) F128 :=
  let factors := configuredFactors batch.admitted batch.bytecode batch.occupancy
    input.native.base.points coefficients 1 (batch.trace data)
  ∑ term, tableExtension (factors term).1 * tableExtension (factors term).2

/-- The native address claim, with the host applying its batching coefficient and idle
scale. Only the address opening is sent for public bytecode.
`crates/binary-jolt-verifier/src/stages/memory/bytecode/verify.rs::Inputs::finish_stream` -/
def native (input : batch.Input) (coefficients : Fin batch.coefficientCount → F128) :
    NativePart O batch.shape where
  summand _ data := boundedPolynomial 2 (batch.polynomial input coefficients data)
  degreeOf_summand_le _ data :=
    degreeOf_boundedPolynomial_le 2 (batch.polynomial input coefficients data)
  values data point _ := configuredAddressClaimAt batch.admitted batch.bytecode
    batch.occupancy input.native.base.points coefficients point (batch.trace data)
  term point values _ := configuredTerminalValue batch.admitted batch.bytecode
    batch.occupancy coefficients 1 (values ⟨0, Nat.zero_lt_one⟩) point

/-- The port members use the parameters drawn after the native coefficients. -/
def members (input : batch.Input) (parameters : ParameterOutput batch.schedule.geometry) :=
  batch.membersAt input.native input.record parameters

/-- The native sum followed by the optional record sum and the prepared port sums. -/
def claims (input : batch.Input) (coefficients : Fin batch.coefficientCount → F128)
    (parameters : ParameterOutput batch.schedule.geometry) :
    Fin (batch.shape.claimCount + batch.shapes.length) → F128 :=
  Fin.append ![configuredInputClaim batch.admitted batch.bytecode batch.occupancy
      input.native coefficients] (batch.targetsAt input.record parameters)

/-- The parameter draw, absent without ports, followed by the hosted Sum-check. -/
abbrev afterCoefficientsSpec : OracleProtocolSpec :=
  FreeM.append (portPhaseSpec batch.schedule.geometry batch.schedule.occupied)
    fun _ => FreeM.append (hostProtocolSpec batch.shape batch.shapes) fun _ =>
      OracleProtocolSpec.done

/-- The complete schedule starts with the configured coefficient draw. -/
abbrev protocolSpec : OracleProtocolSpec :=
  FreeM.append (configuredCoefficientProtocolSpec (addedDraws batch.bytecode batch.occupancy))
    fun _ => batch.afterCoefficientsSpec

/-- Uniform draws for the native vector, the optional port vector and the host. -/
@[reducible] instance uniformChallenges : Choreo.HasUniformChallenges batch.protocolSpec :=
  @Choreo.HasUniformChallenges.append _ _ inferInstance fun _ =>
    @Choreo.HasUniformChallenges.append _ _
      (portPhaseUniform batch.schedule.geometry batch.schedule.occupied) fun _ =>
      @Choreo.HasUniformChallenges.append _ _ inferInstance fun _ => inferInstance

/-- The output retains both coefficient vectors and every opening at the joint point. -/
abbrev Output := batch.Input × (Fin batch.coefficientCount → F128) ×
  ParameterOutput batch.schedule.geometry × HostOutput batch.shape batch.shapes

/-- Draw the native coefficients, then the late port parameters, then the joint batching
weights. Every stage uses the same oracle data.
`crates/binary-jolt-verifier/src/stages/memory/bytecode/verify.rs::draw_host_challenges`,
`crates/binary-jolt-verifier/src/stages/reduce/ports/batch/pipeline.rs::prepare_ports`,
`crates/binary-jolt-verifier/src/stages/memory/bytecode/verify.rs::Inputs::finish_stream` -/
def run : Choreo.OracleScript batch.Input O batch.Output O
    (OracleProtocolSpec.challenge (Fin batch.coefficientCount → F128)
      batch.afterCoefficientsSpec) Unit Unit :=
  protocol
    input upstream
    verifier checks "final row halts" :
      configuredHaltCheck batch.admitted batch.bytecode = true
    verifier sends challenge coefficients : Fin batch.coefficientCount → F128
    run parameters, oracles _tables : O ← fun _ =>
      portPhase batch.schedule.geometry batch.schedule.occupied upstream.ports
    run result, oracles data : O ← fun _ =>
      hostProtocol (batch.native upstream coefficients) (batch.members upstream parameters)
        (batch.claims upstream coefficients parameters)
    output (upstream, coefficients, parameters, result), oracles data

/-- Charge the native coefficient draw at $1/q$, the optional parameter phase at its
ledger error, and the joint batching and round draws at the errors of the host. -/
def roundError : ChallengeNode oracleRoles batch.protocolSpec → ℝ≥0∞ :=
  combineDraw (m := fun _ => ℝ≥0∞) oracleRoles
    (configuredCoefficientProtocolSpec (addedDraws batch.bytecode batch.occupancy))
    (fun _ => batch.afterCoefficientsSpec) (fun _ => (Fintype.card F128 : ℝ≥0∞)⁻¹) fun _ =>
  combineDraw (m := fun _ => ℝ≥0∞) oracleRoles
    (portPhaseSpec batch.schedule.geometry batch.schedule.occupied)
    (fun _ => FreeM.append (hostProtocolSpec batch.shape batch.shapes) fun _ =>
      OracleProtocolSpec.done)
    (portPhaseError batch.schedule.geometry batch.schedule.occupied) fun _ =>
  combineDraw (m := fun _ => ℝ≥0∞) oracleRoles (hostProtocolSpec batch.shape batch.shapes)
    (fun _ => OracleProtocolSpec.done) (hostRbrError batch.shape batch.shapes) fun _ _ => 0

/-- The native and integer claims hold, and every port identity holds before sampling
the late parameters. -/
def inputLanguage : Set (batch.Input × O.Data) :=
  {input | (input.1.native, batch.trace input.2) ∈
      configuredInputLanguage batch.admitted batch.bytecode batch.occupancy ∧
    batch.recordHolds input.1.native input.1.record input.2 ∧
    (input.1.ports, input.2) ∈ batch.schedule.inputLanguage}

/-- The configured address opening uses the tail of the host point. -/
def addressOutput (output : batch.Output) :
    ConfiguredOutput batch.admitted batch.bytecode batch.occupancy where
  points := output.1.native.base.points
  coefficients := output.2.1
  aBc := tailPoint batch.admitted.logKBytecode output.2.2.2.1
  addressClaim := output.2.2.2.2.2.1 ⟨0, Nat.zero_lt_one⟩

/-- The address and mirrors hold at the native address point. The hosted openings
hold at their own tails for the parameters returned by the middle phase. -/
def outputLanguage : Set (batch.Output × O.Data) :=
  {output | (batch.addressOutput output.1, batch.trace output.2) ∈
      configuredOutputLanguage batch.admitted batch.bytecode batch.occupancy ∧
    output.1.2.2.1.1 = output.1.1.ports ∧
    (output.1.2.2.2, output.2) ∈ hostOutputLanguage
      (batch.native output.1.1 output.1.2.1) (batch.members output.1.1 output.1.2.2.1)}

end BytecodeBatch

/-- Public inputs of the host with a live integer placement. The two occupancy
equations ensure that the port phase uses exactly the router's straddle families.
`crates/binary-jolt-verifier/src/verifier/memory/stream.rs::verify` -/
structure BytecodeHost (O : OracleBundle) where
  /-- The committed record and trace tables. -/
  view : BridgeView O
  /-- The native window must be nonempty. -/
  addressBits_pos : 0 < view.admitted.logKBytecode
  /-- The pointer layout used for record preparation. -/
  certificate : PointerCertificateView view
  /-- The public gather weights after registration. -/
  weights : Fin view.sourceCount → Fin (2 ^ view.logRecords) → Fin (2 ^ wordBits) → F128
  /-- The pointer challenges drawn before the memory batches. -/
  draws : Fin (pointerDrawCount view certificate) → F128
  /-- The occupied straddle families and their reads. -/
  schedule : PortSchedule O
  /-- The port and router cycle points have the same dimension. -/
  cycles_eq : schedule.geometry.logCycles = view.logT
  /-- Both stages use the admitted RAM address dimension. -/
  ram_eq : schedule.geometry.logRamWords = view.admitted.logKRam
  /-- The load count is present exactly when the load family is occupied. -/
  load_eq : schedule.geometry.occupied .load = view.straddleLoad
  /-- The store count is present exactly when the store family is occupied. -/
  store_eq : schedule.geometry.occupied .store = view.straddleStore

namespace BytecodeHost

variable (host : BytecodeHost O)

/-- A reserved M table requires the advice consumer.
`crates/binary-jolt-verifier/src/statement/integer.rs::FamilyDescriptor::has_integer_records` -/
def occupancy : Occupancy := ⟨true, host.schedule.occupied⟩

/-- The ordered port windows after the integer member. -/
abbrev ports := host.schedule.shapes

/-- A single reserved rank still gives the first member, with an empty window.
`crates/binary-jolt-verifier/src/hosting.rs::Hosting::before_bigint_records` -/
def shapes : List MemberShape := recordShape host.view host.certificate :: host.ports

/-- The prepared M claim carries the pushed weights and the coverage contribution. -/
abbrev Record := (Fin host.view.sourceCount → F128) × F128

-- CHECK: crates/binary-jolt-verifier/src/verifier/memory/stream.rs::verify places the reserved
-- integer member before the first port output, even for a zero-round record member.
/-- The batch places the integer member before the freshly prepared ports.
Its record and address claims share the native word-bit and cycle points.
`crates/binary-jolt-verifier/src/verifier/memory/stream.rs::verify` -/
def batch : BytecodeBatch O where
  admitted := host.view.admitted
  bytecode := host.view.bytecode
  addressBits_pos := host.addressBits_pos
  trace := host.view.trace
  occupancy := host.occupancy
  schedule := host.schedule
  Record := host.Record
  shapes := host.shapes
  membersAt native _ parameters :=
    Fin.cases (motive := fun index => HostedMember O (host.shapes.get index))
      (recordMember host.view host.certificate host.weights
        (prefixHead wordBits native.base.points.x) native.base.points.r₃ host.draws)
      (host.schedule.members parameters (preceding := 1))
  targetsAt record parameters :=
    Fin.cons (recordInputClaim host.draws record.1 record.2) (host.schedule.targets parameters)
  recordHolds native record data :=
    recordInputClaim host.draws record.1 record.2 =
      cubeSum (recordSummand host.view host.certificate host.weights
        (prefixHead wordBits native.base.points.x) native.base.points.r₃ host.draws data)

end BytecodeHost

/-- The host without reserved M ranks needs only the configured program, the trace and the
port layout. It requires no pointer or integer placement.
`crates/binary-jolt-verifier/src/verifier/memory/stream.rs::verify` -/
structure PortsOnlyHost (O : OracleBundle) where
  /-- The admitted dimensions. -/
  admitted : Verifier.Admitted
  /-- The configured program. -/
  bytecode : NativeConfiguration admitted
  /-- M may be enabled without a reservation. Only Zicclsm can add port families.
  `crates/binary-jolt-verifier/src/statement/integer.rs::FamilyDescriptor::has_integer_records` -/
  configured : bytecode.configuration = { Bytecode.Configuration.rv64i with
    m := bytecode.configuration.m, zicclsm := bytecode.configuration.zicclsm }
  /-- The native window must be nonempty. -/
  addressBits_pos : 0 < admitted.logKBytecode
  /-- The trace in the same oracle bundle as the port records. -/
  trace : O.Data → BitTable admitted
  /-- The port families, including the case where both are empty. -/
  schedule : PortSchedule O
  /-- Port and router cycle dimensions agree. -/
  cycles_eq : schedule.geometry.logCycles = admitted.logT
  /-- The port reads use the admitted RAM address dimension. -/
  ram_eq : schedule.geometry.logRamWords = admitted.logKRam
  /-- Occupied straddle families require the misaligned-access extension. -/
  straddle_enabled : schedule.occupied = true → bytecode.configuration.zicclsm = true

namespace PortsOnlyHost

variable (host : PortsOnlyHost O)

/-- Without an M reservation or another advice family, the advice opening is absent.
`crates/binary-jolt-verifier/src/statement/integer.rs::FamilyDescriptor::has_integer_records` -/
def occupancy : Occupancy := ⟨false, host.schedule.occupied⟩

/-- The port windows in family order. -/
abbrev ports := host.schedule.shapes

/-- No integer window precedes the port windows. -/
abbrev shapes := host.ports

/-- The same three phases with no record input or record member. Parameter draws
are present exactly when a port family is occupied.
`crates/binary-jolt-verifier/src/stages/reduce/ports/batch/pipeline.rs::prepare_ports` -/
def batch : BytecodeBatch O where
  admitted := host.admitted
  bytecode := host.bytecode
  addressBits_pos := host.addressBits_pos
  trace := host.trace
  occupancy := host.occupancy
  schedule := host.schedule
  Record := Unit
  shapes := host.shapes
  membersAt _ _ parameters := host.schedule.members parameters
  targetsAt _ parameters := host.schedule.targets parameters
  recordHolds _ _ _ := True

end PortsOnlyHost

/-- The schedules distinguished by the presence of the integer pointer. Both may
carry straddle members.
`crates/binary-jolt-verifier/src/verifier/memory/stream.rs::verify` -/
inductive BytecodeSchedule (O : OracleBundle) where
  /-- At least one reserved M rank, including when no rank is live.
  `crates/binary-jolt-verifier/src/statement/integer.rs::FamilyDescriptor::has_integer_records` -/
  | live (host : BytecodeHost O)
  /-- Only the native and port claims remain. -/
  | portsOnly (host : PortsOnlyHost O)

/-- The configured batch selected by the integer reservation.
`crates/binary-jolt-verifier/src/verifier/memory/stream.rs::verify` -/
def BytecodeSchedule.batch : BytecodeSchedule O → BytecodeBatch O
  | .live host => host.batch
  | .portsOnly host => host.batch

end BinaryJoltQed.Piop.Integer.Bridge
