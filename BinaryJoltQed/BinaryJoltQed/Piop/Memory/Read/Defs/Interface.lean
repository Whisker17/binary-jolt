import BinaryJoltQed.Piop.CubicRounds
import BinaryJoltQed.Piop.Memory.Read.Defs.ProtocolSpec
import BinaryJoltQed.Piop.Memory.Read.Defs.Tables

/-!
# Statements and interface maps of the memory read batch

The memory read batch reads four claims of the cycle router (`router.cycles`) at the bit point
$p$ and the cycle point $r_3$, and outputs seven opening values at points made from $p$ and its
round point $(a_{\rm ram}, r_4)$. This file gives the batch's input and output statements, the
maps between them and the accumulating interface records, and the maps between them and the
executable verifier `Verifier.Stages.Memory.Read.run`.

The interface record is a parameter `R` (see `docs/reader-path.md`):
`projectInput` reads the batch's fields through a projection `R → UpstreamReads`, and
`updateOutput` keeps the whole record and appends this batch's fields (`ReadRecord`), so every
claim that the batch does not consume passes through unchanged.

## Main definitions

* `ReadInput`, `ReadOutput`, `ReadSources`, `ReadClaims`: the statements and interface
  fields for any public configuration.
* `InputStatement`, `OutputStatement`: the batch's statements.
* `UpstreamReads`, `ReadRecord`: the fields that the batch reads from and appends to the
  interface record.
* `projectInput`, `updateOutput`: the maps from and to the interface records.
* `ConfiguredInput`, `PortOutput`, `ConfiguredOutput`: the statements for a port plan, with
  their native parts (`ConfiguredInput.native`, `ConfiguredOutput.native`) and the bridge target
  (`ConfiguredInput.memory`).
* `PortRecord`, `ConfiguredRecord`, `projectConfiguredInput`, `updateConfiguredOutput`: the
  record fields and maps for a port plan.
* `protocolInput`, `protocolOutput`, `replayOutput`: the maps to and from the executable
  verifier's input and output.
* `memoryReadTranscript`: the protocol's transcript built from the executable verifier's
  message and draws.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Memory.Read

open Interactive Interaction
open BinaryJoltQed.Verifier BinaryJoltQed.Verifier.Transcript

/-- The input statement of the memory read batch: the bit point $p$ of `router.slots`, the cycle
point $r_3$ of `router.cycles`, and the four read claims of `router.cycles` at $(p, r_3)$.
`crates/binary-jolt-verifier/src/stages/memory/read/verify.rs::from_upstream` -/
structure ReadInput (config : ReadConfig) where
  /-- The bit point $p = x_{0:6}$. -/
  p : Fin 6 → F128
  /-- The cycle point $r_3$. -/
  r₃ : Fin config.logT → F128
  /-- The claimed value of $\widetilde{\mathrm{Rs1}}(p, r_3)$. -/
  rs1Value : F128
  /-- The claimed value of $\widetilde{\mathrm{Rs2}}(p, r_3)$. -/
  rs2Value : F128
  /-- The claimed value of $\widetilde{\mathrm{RdPre}}(p, r_3)$. -/
  rdPreValue : F128
  /-- The claimed value of $\widetilde{\mathrm{RamRead}}(p, r_3)$. -/
  ramReadValue : F128

/-- The output statement of the memory read batch: the bit point $p$, the round point
$(a_{\rm ram}, r_4)$, the protection coefficient $\gamma_p$ and the seven values. It holds only
primitive data: the protection weight and the input words' evaluation are functions of it
(`docs/reader-path.md`). -/
structure ReadOutput (config : ReadConfig) where
  /-- The bit point $p$. -/
  p : Fin 6 → F128
  /-- The address point $a_{\rm ram}$, the first $a$ round challenges. -/
  aRam : Fin config.logKRam → F128
  /-- The cycle point $r_4$, the last $t$ round challenges. -/
  r₄ : Fin config.logT → F128
  /-- The protection coefficient $\gamma_p$, which `ramVal` carries. -/
  γp : F128
  /-- The seven claimed opening values. -/
  values : ReadValues

/-- The fields of the upstream interface record that the memory read batch reads: the point
$x$ of `router.slots`, whose first six coordinates are the bit point $p$, the cycle point $r_3$
of `router.cycles`, and the four read claims of `router.cycles`.
`crates/binary-jolt-verifier/src/stages/memory/read/verify.rs::from_upstream` -/
structure ReadSources (config : ReadConfig) where
  /-- The point $x$ of `router.slots`; its first six coordinates are $p$. -/
  x : Fin 17 → F128
  /-- The cycle point $r_3$. -/
  r₃ : Fin config.logT → F128
  /-- `rs1_value` of `routerCycleVariant`. -/
  rs1Value : F128
  /-- `rs2_value` of `routerCycleVariant`. -/
  rs2Value : F128
  /-- `rd_pre_value` of `routerCycleVariant`. -/
  rdPreValue : F128
  /-- `ram_read_value` of `routerCycleMemory`. -/
  ramReadValue : F128

/-- The input statement that the upstream fields give: $p = x_{0:6}$ and the four claims. -/
def ReadSources.toInput {config : ReadConfig} (reads : ReadSources config) :
    ReadInput config :=
  ⟨fun index => reads.x (Fin.castLE (by omega) index), reads.r₃, reads.rs1Value, reads.rs2Value,
    reads.rdPreValue, reads.ramReadValue⟩

/-- The fields that the memory read batch appends to the interface record: the round point
$(a_{\rm ram}, r_4)$, the protection coefficient $\gamma_p$ and the seven values. The bit point
is not stored again: the upstream record holds it as $x_{0:6}$. -/
structure ReadClaims (config : ReadConfig) where
  /-- The address point $a_{\rm ram}$. -/
  aRam : Fin config.logKRam → F128
  /-- The cycle point $r_4$. -/
  r₄ : Fin config.logT → F128
  /-- The protection coefficient $\gamma_p$. -/
  γp : F128
  /-- The seven claimed opening values. -/
  values : ReadValues

/-- The executable RV64I batch's input. -/
abbrev InputStatement (admitted : Admitted) := ReadInput (ReadConfig.native admitted)

/-- The executable RV64I batch's output. -/
abbrev OutputStatement (admitted : Admitted) := ReadOutput (ReadConfig.native admitted)

/-- The upstream fields for the RV64I batch. -/
abbrev UpstreamReads (admitted : Admitted) := ReadSources (ReadConfig.native admitted)

/-- The fields the RV64I batch appends to the upstream record. -/
abbrev ReadRecord (admitted : Admitted) := ReadClaims (ReadConfig.native admitted)

/-- The fields appended by either batch. The preceding record already holds the bit point. -/
def ReadOutput.toClaims {config : ReadConfig} (output : ReadOutput config) : ReadClaims config :=
  ⟨output.aRam, output.r₄, output.γp, output.values⟩

/-- The projection from an upstream interface record `record` of any type `R` to the batch's
input statement, through the fields that `reads` selects. -/
def projectInput {admitted : Admitted} {R : Type} (reads : R → UpstreamReads admitted)
    (record : R) : InputStatement admitted :=
  (reads record).toInput

/-- The update of the upstream interface record with the batch's output statement: the whole
record, unchanged, with this batch's fields appended. The output's bit point equals the record's
$x_{0:6}$ on every run of the protocol, so it is not appended. -/
def updateOutput {admitted : Admitted} {R : Type} (record : R)
    (output : OutputStatement admitted) : R × ReadRecord admitted :=
  (record, output.toClaims)

/-- The input statement of the batch for the port plan `plan`: the native input, with the bridge
target $c_{\rm mem}$ when some family reads virtually, for a nonempty plan.
`crates/binary-jolt-verifier/src/stages/memory/read/ports.rs::RamReadPorts::read_memory` -/
def ConfiguredInput (config : ReadConfig) : PortPlan → Type
  | [] => ReadInput config
  | family :: families => ReadInput config × (Fin (memoryReads (family :: families)) → F128)

/-- The port part of the batch's output for a port plan: the comparison phases' draws and
targets, the protection draw, and the port endpoint values in wire order (`endpointCount`). -/
structure PortOutput (config : ReadConfig) (plan : PortPlan) where
  /-- The comparison phases' results and the protection draw. -/
  draws : PortDraws config.logKRam plan
  /-- The values $\mathrm{RA}_P(a_{\rm ram}, r_4)$ of the accessors, then
  $\mathrm{WA}_P(a_{\rm ram}, p, r_4)$ of the writers. -/
  endpoints : Fin (endpointCount plan) → F128

/-- The output statement of the batch for the port plan `plan`: the native output, with the port
part for a nonempty plan. -/
def ConfiguredOutput (config : ReadConfig) : PortPlan → Type
  | [] => ReadOutput config
  | family :: families => ReadOutput config × PortOutput config (family :: families)

/-- The native input statement inside a configured input statement. -/
def ConfiguredInput.native {config : ReadConfig} :
    (plan : PortPlan) → ConfiguredInput config plan → ReadInput config
  | [], input => input
  | _ :: _, input => input.1

/-- The bridge target $c_{\rm mem}$ inside a configured input statement, present exactly when
some family reads virtually (`memoryReads`). -/
def ConfiguredInput.memory {config : ReadConfig} :
    (plan : PortPlan) → ConfiguredInput config plan → Fin (memoryReads plan) → F128
  | [], _ => fun _ => 0
  | _ :: _, input => input.2

/-- The native output statement inside a configured output statement. -/
def ConfiguredOutput.native {config : ReadConfig} :
    (plan : PortPlan) → ConfiguredOutput config plan → ReadOutput config
  | [], output => output
  | _ :: _, output => output.1

/-- The port fields that the batch appends to the interface record for a nonempty plan: the
comparison phases' draws and targets (with the register coefficients), the writer address $q$,
the protection folds, and the port endpoint values in wire order. The protection coefficient
$\gamma_p$ is stored once, in `ReadClaims`, and the protection weight is derived from it. -/
structure PortRecord (config : ReadConfig) (plan : PortPlan) where
  /-- The comparison phases' draws and targets, then the register coefficients. -/
  comparisons : ComparisonOutcome (portComparisons plan)
  /-- The writer address $q$, empty when no family writes. -/
  writerPoint : Fin (writerBits plan config.logKRam) → F128
  /-- The protection folds. -/
  folds : Fin (foldCount plan) → F128
  /-- The read-address openings of the accessors, then the write-address openings of the
  writers. -/
  endpoints : Fin (endpointCount plan) → F128

/-- The fields that the batch appends to the interface record for the port plan `plan`: the
native `ReadClaims`, with the `PortRecord` for a nonempty plan. -/
def ConfiguredRecord (config : ReadConfig) : PortPlan → Type
  | [] => ReadClaims config
  | family :: families => ReadClaims config × PortRecord config (family :: families)

/-- The projection from an upstream interface record to the batch's input statement for the port
plan `plan`: the native fields through `reads`, and for a nonempty plan the bridge target
$c_{\rm mem}$ through `memory` when some family reads virtually. -/
def projectConfiguredInput {config : ReadConfig} {R : Type} :
    (plan : PortPlan) → (R → ReadSources config) → (R → Fin (memoryReads plan) → F128) →
      R → ConfiguredInput config plan
  | [], reads, _, record => (reads record).toInput
  | _ :: _, reads, memory, record => ((reads record).toInput, memory record)

/-- The update of the upstream interface record with the batch's output for the port plan `plan`:
the whole record, unchanged, with the native fields of `updateOutput` and, for a nonempty plan,
the port fields. -/
def updateConfiguredOutput {config : ReadConfig} {R : Type} :
    (plan : PortPlan) → R → ConfiguredOutput config plan → R × ConfiguredRecord config plan
  | [], record, output => (record, output.toClaims)
  | _ :: _, record, output =>
    (record, output.1.toClaims,
      ⟨output.2.draws.1, output.2.draws.2.1, output.2.draws.2.2.2, output.2.endpoints⟩)

/-- The executable verifier's input as the batch's input statement. The vector schedule has no
counterpart in the protocol and is dropped. -/
def protocolInput {admitted : Admitted} (input : Stages.Memory.Read.In admitted.logT) :
    InputStatement admitted :=
  ⟨fun index => input.p[index], fun index => input.r₃[index], input.rs1Value, input.rs2Value,
    input.rdPreValue, input.ramReadValue⟩

/-- The executable verifier's draws and output as the batch's output statement: the output's bit
point, its split of the round point, the protection coefficient from the draws, and the values.
The input words' evaluation, the protection weight and the vector schedule are dropped: the first
two are functions of this statement (`replayOutput`). -/
def protocolOutput {admitted : Admitted}
    (draws : Stages.Memory.Read.Draws admitted.logKRam admitted.logT)
    (output : Stages.Memory.Read.Out admitted.logKRam admitted.logT) : OutputStatement admitted :=
  ⟨fun index => output.p[index], fun index => output.aRam[index], fun index => output.r₄[index],
    draws.γp, output.values⟩

/-- An output statement of the batch as an output of the executable verifier, with the vector
schedule `schedule`, which the protocol does not have and the caller supplies. The input words'
evaluation at $(a_{\rm ram}, p)$ and the protection weight $\gamma_p C(a_{\rm ram})$ are computed
from the statement as `Verifier.Stages.Memory.Read.run` computes them. -/
def replayOutput (admitted : Admitted) (schedule : Grinding.VectorVerifier)
    (output : OutputStatement admitted) :
    Stages.Memory.Read.Out admitted.logKRam admitted.logT :=
  let p := Vector.ofFn output.p
  let aRam := Vector.ofFn output.aRam
  ⟨output.values, p, aRam, Vector.ofFn output.r₄,
    wordsEval admitted.inputWords aRam.toArray p.toArray,
    output.γp * Exec.protectionMask aRam.toArray admitted.protectedWords, schedule⟩

/-- The transcript of the memory read batch built from the executable verifier's message and
draws: $(\tau, \gamma)$, $\gamma_p$, $\beta$, the compressed round messages paired with the round
challenges (`roundTranscript`), and the seven values in wire order.
`crates/binary-jolt-verifier/src/stages/memory/read/verify.rs::verify_stream` -/
def memoryReadTranscript {addressBits cycleBits : ℕ}
    (message : Stages.Memory.Read.Msg addressBits cycleBits)
    (draws : Stages.Memory.Read.Draws addressBits cycleBits) :
    OracleTranscript (memoryReadProtocolSpec addressBits cycleBits) :=
  let values := message.values
  ⟨(fun index => draws.τ[index], fun index => draws.γ[index]),
    ⟨draws.γp, ⟨fun index => draws.β[index],
      Generic.Transcript.append (cubicCodec.sumcheckProtocolSpec (addressBits + cycleBits))
        (fun _ => valuesProtocolSpec) (roundTranscript message.rounds draws.rounds)
        ⟨values.rs1Ra, values.rs2Ra, values.rdWa, values.registersVal, values.ramRa, values.ramVal,
          values.ramFinal, ⟨⟩⟩⟩⟩⟩

end BinaryJoltQed.Piop.Memory.Read
