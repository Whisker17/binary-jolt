import BinaryJoltQed.Piop.Memory.Read.Defs.Languages
import BinaryJoltQed.Piop.Memory.Read.Defs.PortTables

/-!
# Input and output languages of the memory read batch for a port plan

For a port plan the batch reduces, beside the native claims, the port claims of
`docs/arklib-model/mask3-ports.md` (items 2 to 5): the read claim and the output residual over
the RAM history with the port writes, the combined protection residual at $(p, r_3)$,
and the identity that ties the accessors' read-address shares to the comparison targets and the
bridge target. Its outputs are the seven openings over that history, the comparison targets that
`reduce.ports` checks, and the port endpoint openings. Both languages require disjoint port
reads and native increments. The origin checks and native constraints establish this fact on Boolean cycles.

## Main definitions

* `PlanOccupied`: every family of the plan does something, and every comparison has a port.
* `PhasesHonest`, `ComparisonsHonest`: the sent comparison targets are the old-word values.
* `PortWritesVanishAfter`: the port-write residual with some coordinates fixed.
* `PortReadsDisjoint`, `WriteSupportsDisjoint`: the consequences of the origin checks.
* `ConfiguredProtectionVanishesAfter`, `ConfiguredOutputsVanishAfter`: the two residuals
  with some coordinates fixed.
* `ComparisonsAgree`, `ComparisonsVanishAfter`: the old-word comparisons before and
  during the bit draws.
* `VirtualReadsHold`, `FoldedReadsHold`: the upstream bridge claim and the folded identity.
* `ConfiguredReadsHold`, `ConfiguredInputHolds`, `configuredInputLanguage`: the input claims.
* `PortOutputHolds`, `configuredOutputLanguage`: the true output claims for a port plan.
* `StraddleBase`, `BaseMirrorsVanish`, `BaseMirrorsVanishAt`: the base mirror tests before
  and after the address rounds.

## Main results

See `ConfiguredMirrorRoundByRoundSound` and `ConfiguredInputHoldsIffCarried` in `Statements`.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Memory.Read

open Interactive
open BinaryJoltQed.Protocol BinaryJoltQed.Verifier BinaryJoltQed.Verifier.Transcript
open BinaryJoltQed.Protocol.EvalContext (mleAt)

/-- Every family of the plan compares, reads virtually or writes, and every comparison has at
least one participating port (`RamPortPlan`). -/
def PlanOccupied (plan : PortPlan) : Prop :=
  ∀ family ∈ plan,
    (family.comparison.isSome || family.readsVirtually || family.writes) = true ∧
      ∀ shape ∈ family.comparison, 0 < shape.ports

section Honest

variable {config : ReadConfig} {oracle : OracleBundle} {plan : PortPlan}
  (hooks : PortHooks config oracle plan) (data : oracle.Data) (p : Fin 6 → F128)

/-- The targets of the comparison phases of `shapes`, the first at position `offset`, are the
honest comparison values at the bit point $p$ (`PortHooks.target`). -/
def PhasesHonest : ℕ → (shapes : List ComparisonShape) → PhasesOutcome shapes → Prop
  | _, [], _ => True
  | offset, shape :: rest, outcome =>
    outcome.1.2 = hooks.target offset shape outcome.1.1 p data ∧
      PhasesHonest (offset + 1) rest outcome.2

/-- The targets of the comparison phases of a plan are the honest comparison values at $p$. -/
def ComparisonsHonest : (shapes : List ComparisonShape) → ComparisonOutcome shapes → Prop
  | [], _ => True
  | shape :: rest, outcome => PhasesHonest hooks data p 0 (shape :: rest) outcome

end Honest

/-- **The port-write residual vanishes after the fixed coordinates**: with the first bit and
cycle coordinates fixed, `portWriteResidual` vanishes at every RAM word and every Boolean value
of the other coordinates, as `ProtectionVanishesAfter`. -/
def PortWritesVanishAfter (config : ReadConfig) {oracle : OracleBundle} {plan : PortPlan}
    (hooks : PortHooks config oracle plan) (data : oracle.Data) {bitCount cycleCount : ℕ}
    (bitPrefix : Fin bitCount → F128) (cyclePrefix : Fin cycleCount → F128) : Prop :=
  ∀ (k : Fin (2 ^ config.logKRam)) (bitRest : Fin 6 → Fin 2)
      (cycleRest : Fin config.logT → Fin 2),
    portWriteResidual config hooks data (prefixPoint bitPrefix bitRest)
      (prefixPoint cyclePrefix cycleRest) k = 0

section Residuals

variable (config : ReadConfig) {oracle : OracleBundle} {plan : PortPlan}
  (hooks : PortHooks config oracle plan) (bits : ReadBits config) (data : oracle.Data)

/-- **Port reads see no native increment.** The origin check restricts active reads to
loads or split stores. Loads have `Store` zero and the native constraints force `Inc` to
zero on split stores. This holds for all bits before the draw of $p$, so the same condition
passes through the batch on the unchanged witness (`docs/book/src/04-families.md`). -/
def PortReadsDisjoint : Prop :=
  ∀ (draws : PortDraws config.logKRam plan) accessor k bit cycle,
    hooks.readTable draws accessor data k cycle *
      (Tables.store config.widths (readFieldTable bits) config.pub cycle *
        Tables.incTable (readFieldTable bits) bit cycle) = 0

/-- **Native and port writes have disjoint supports on Boolean cycles.** A nonzero port
write comes from a split store whose native increment vanishes. The origin and native
constraints establish this before any bit or cycle coordinates are fixed. -/
def WriteSupportsDisjoint : Prop :=
  ∀ cycle, (∀ bit, Tables.store config.widths (readFieldTable bits) config.pub cycle *
      Tables.incTable (readFieldTable bits) bit cycle = 0) ∨
    ∀ k bit, portWrites config hooks data k bit cycle = 0

/-- The sum of native and port protection residuals vanishes at each word for every
Boolean completion of the fixed bit and cycle coordinates. -/
def ConfiguredProtectionVanishesAfter {bitCount cycleCount : ℕ}
    (bitPrefix : Fin bitCount → F128) (cyclePrefix : Fin cycleCount → F128) : Prop :=
  ∀ k (bitRest : Fin 6 → Fin 2) (cycleRest : Fin config.logT → Fin 2),
    combinedProtectionResidual config hooks bits data (prefixPoint bitPrefix bitRest)
      (prefixPoint cyclePrefix cycleRest) k = 0

/-- The final RAM, including the port writes, agrees with the public output on all 64 bits
of every word under the I/O mask, as in `OutputsAgree`. -/
def ConfiguredOutputsAgree : Prop :=
  ∀ k bit, Tables.ioMask config.widths config.pub k *
    (portRamFinal config hooks bits data k bit + Tables.valIo config.widths config.pub k bit) = 0

/-- The output residual with the port writes vanishes at every word for every Boolean
completion of the fixed bit coordinates. -/
def ConfiguredOutputsVanishAfter {bitCount : ℕ} (bitPrefix : Fin bitCount → F128) : Prop :=
  ∀ k (bitRest : Fin 6 → Fin 2),
    portOutputResidual config hooks bits data (prefixPoint bitPrefix bitRest) k = 0

/-- Every recorded old word agrees bit by bit with the selected RAM history. The
shape premise selects just the comparing accessors and their actual lane and port ranges. -/
def ComparisonsAgree : Prop :=
  ∀ (accessor : Fin (accessorCount plan)) (shape : ComparisonShape),
    ((accessorFamilies plan).get accessor).comparison = some shape →
    ∀ laneRecord port bit,
      hooks.oldWords (comparisonPosition plan accessor) shape data laneRecord port bit =
        comparedHistoryBit config hooks bits data accessor shape laneRecord port bit

/-- The old-word discrepancy vanishes at each lane, record and port for every Boolean
completion of the bit prefix. The same six bit draws restrict every comparison. -/
def ComparisonsVanishAfter {bitCount : ℕ} (bitPrefix : Fin bitCount → F128) : Prop :=
  ∀ (accessor : Fin (accessorCount plan)) (shape : ComparisonShape),
    ((accessorFamilies plan).get accessor).comparison = some shape →
    ∀ laneRecord port (bitRest : Fin 6 → Fin 2),
      mleAt (prefixPoint bitPrefix bitRest)
        (comparisonResidual config hooks bits data accessor shape laneRecord port) = 0

/-- The bridge's memory target equals the virtual reads at $p$ with their upstream
weights. There is a single target shared across families when any read is virtual,
and none otherwise. The comparison residuals do not include this claim.
`crates/binary-jolt-verifier/src/stages/memory/read/ports.rs::RamReadPorts::read_memory` -/
def VirtualReadsHold (p : Fin 6 → F128) (memory : Fin (memoryReads plan) → F128) : Prop :=
  ∀ target, memory target =
    ∑ accessor : Fin (accessorCount plan),
      if ((accessorFamilies plan).get accessor).readsVirtually then
        ∑ k, ∑ cycle, hooks.virtualRead accessor data k cycle *
          mleAt p (fun bit => portRamVal config hooks bits data k bit cycle)
      else 0

/-- The comparison and virtual reads at $p$ give the folded port target for every
choice of draws with honest comparison messages. Fresh folds test each target separately.
`crates/binary-jolt-verifier/src/stages/memory/read/ports.rs::RamReadPorts::targets` -/
def FoldedReadsHold (p : Fin 6 → F128) (memory : Fin (memoryReads plan) → F128) : Prop :=
  ∀ draws : PortDraws config.logKRam plan,
    ComparisonsHonest hooks data p _ draws.1 →
    ∑ k, ∑ cycle, (∑ accessor, hooks.readTable draws accessor data k cycle) *
        mleAt p (fun bit => portRamVal config hooks bits data k bit cycle) =
      portTarget plan draws memory

end Residuals

/-- **The read claims for a port plan hold at $(p,r_3)$.** The RAM read claim
uses the history with port writes. For every choice of comparison points, port coefficients and
folds, the weighted reads at $p$ give the folded target when the prover sends the honest
comparison values. Disjointness lets the batch use the protected state for those reads. -/
structure ConfiguredReadsHold (config : ReadConfig) {oracle : OracleBundle}
    (bitsOf : oracle.Data → ReadBits config) {plan : PortPlan}
    (hooks : PortHooks config oracle plan) (claims : ReadInput config)
    (memory : Fin (memoryReads plan) → F128) (data : oracle.Data) : Prop where
  /-- $\mathrm{rs1} = \widetilde{\mathrm{Rs1}}(p, r_3)$. -/
  rs1 : claims.rs1Value = twoPartValue claims.p claims.r₃
    (Tables.rs1 config.widths (readFieldTable (bitsOf data)) config.pub)
  /-- $\mathrm{rs2} = \widetilde{\mathrm{Rs2}}(p, r_3)$. -/
  rs2 : claims.rs2Value = twoPartValue claims.p claims.r₃
    (Tables.rs2 config.widths (readFieldTable (bitsOf data)) config.pub)
  /-- $\mathrm{rdPre} = \widetilde{\mathrm{RdPre}}(p, r_3)$. -/
  rdPre : claims.rdPreValue = twoPartValue claims.p claims.r₃
    (Tables.rdPre config.widths (readFieldTable (bitsOf data)) config.pub)
  /-- The RAM read claim over the history with the port writes. -/
  ramRead : claims.ramReadValue =
    twoPartValue claims.p claims.r₃ (portRamRead config hooks (bitsOf data) data)
  /-- The origin and native constraints exclude native increments on active reads. -/
  activeReads : PortReadsDisjoint config hooks (bitsOf data) data
  /-- The accessors' reads give the port target. -/
  portReads : FoldedReadsHold config hooks (bitsOf data) data claims.p memory

/-- **The input claims for a port plan hold.** Besides the read claims, the combined
protection residual at $(p,r_3)$ and the output residual at $p$ vanish separately at each
word. The batch has yet to draw the writer address and the output point. -/
structure ConfiguredInputHolds (config : ReadConfig) {oracle : OracleBundle}
    (bitsOf : oracle.Data → ReadBits config) {plan : PortPlan}
    (hooks : PortHooks config oracle plan) (claims : ReadInput config)
    (memory : Fin (memoryReads plan) → F128) (data : oracle.Data) : Prop
    extends ConfiguredReadsHold config bitsOf hooks claims memory data where
  /-- The coefficient of the protection draw vanishes at each word. -/
  protectedWrites : ∀ k,
    combinedProtectionResidual config hooks (bitsOf data) data claims.p claims.r₃ k = 0
  /-- The final RAM with the port writes agrees with the public output at $p$. -/
  outputs : ∀ k, portOutputResidual config hooks (bitsOf data) data claims.p k = 0

/-- The true input claims of the memory read batch for a port plan (`ConfiguredInputHolds`). -/
def configuredInputLanguage (config : ReadConfig) (oracle : OracleBundle)
    (bitsOf : oracle.Data → ReadBits config) (plan : PortPlan)
    (hooks : PortHooks config oracle plan) : Set (ConfiguredInput config plan × oracle.Data) :=
  {claim | ConfiguredInputHolds config bitsOf hooks (ConfiguredInput.native plan claim.1)
    (ConfiguredInput.memory plan claim.1) claim.2}

/-- **The output claims of the memory read batch hold for a port plan**, for the native output
statement `statement`, the port part `port` and the oracle data `data`:
* active reads remain disjoint from native increments;
* the seven values are the true values over the history with the port writes
  (`portTrueValues`);
* the protection coefficient is the one of the protection draw;
* the comparison targets are the honest comparison values at $p$, a pending claim that
  `reduce.ports` checks against the records;
* the endpoint values are the honest read- and write-address openings at the round point. -/
structure PortOutputHolds (config : ReadConfig) {oracle : OracleBundle}
    (bitsOf : oracle.Data → ReadBits config) {plan : PortPlan}
    (hooks : PortHooks config oracle plan) (statement : ReadOutput config)
    (port : PortOutput config plan) (data : oracle.Data) : Prop where
  /-- The unchanged witness still satisfies the origin constraint on active reads. -/
  activeReads : PortReadsDisjoint config hooks (bitsOf data) data
  /-- The seven values over the history with the port writes. -/
  values : statement.values = portTrueValues config hooks (bitsOf data) data statement.p
    statement.γp statement.aRam statement.r₄
  /-- The protection coefficient of the statement is the drawn one. -/
  protection : statement.γp = protectionCoefficient plan port.draws.2
  /-- The comparison targets are honest. -/
  targets : ComparisonsHonest hooks data statement.p _ port.draws.1
  /-- The endpoint values are honest. -/
  endpoints : port.endpoints =
    portEndpoints config hooks data statement.p port.draws statement.aRam statement.r₄

/-- The true output claims of the memory read batch for a port plan: for the empty plan the seven
values over the history with the port writes, and otherwise `PortOutputHolds`. -/
def configuredOutputLanguage (config : ReadConfig) (oracle : OracleBundle)
    (bitsOf : oracle.Data → ReadBits config) :
    (plan : PortPlan) → PortHooks config oracle plan →
      Set (ConfiguredOutput config plan × oracle.Data)
  | [], hooks => {claim | claim.1.values = portTrueValues config hooks (bitsOf claim.2) claim.2
      claim.1.p claim.1.γp claim.1.aRam claim.1.r₄}
  | _ :: _, hooks => {claim | PortOutputHolds config bitsOf hooks claim.1.1 claim.1.2 claim.2}

/-! ## The mirror residuals of the straddle bases -/

/-- **The base pointer of one occupied straddle family.** Each record supplies one
indicator vector per chunk of the RAM address. The committed columns omit digit zero.
The base layout can differ from the native RAM layout.
`crates/binary-jolt-verifier/src/stages/reduce/ports/straddle/geometry.rs::straddle_family` -/
structure StraddleBase (config : ReadConfig) (oracle : OracleBundle) where
  /-- The family has $2^m$ records, where $m$ is the number of record coordinates. -/
  recordBits : ℕ
  /-- The widths of the address chunks, least significant first. -/
  widths : List ℕ
  /-- The chunks cover exactly the RAM address. -/
  covers : widths.sum = config.logKRam
  /-- The committed indicator of each nonzero digit in each record. -/
  indicator : oracle.Data → Fin (2 ^ recordBits) → (chunk : Fin widths.length) →
    {digit : Fin (widths.get chunk) → Fin 2 // digit ≠ 0} → Bool

section Mirrors

variable {config : ReadConfig} {oracle : OracleBundle}

/-- The mirror polynomial of one base chunk of one record. Restoring digit zero gives
the full vector whose extension the certificate reads at $r$ and $1+r$.
`crates/binary-jolt-verifier/src/stages/link/pointer.rs::MirrorCertificate` -/
def StraddleBase.residual (base : StraddleBase config oracle) (data : oracle.Data)
    (record : Fin (2 ^ base.recordBits)) (chunk : Fin base.widths.length) :
    MvPolynomial (Fin (base.widths.get chunk)) F128 :=
  OneHotMirror.mirrorResidual (OneHotMirror.affine fun digit =>
    if base.indicator data record chunk digit then 1 else 0)

/-- The address coordinates of a base chunk start after the preceding chunks. The
coverage equation excludes the out-of-range case.
`crates/binary-jolt-verifier/src/stages/link/binary/descriptor.rs::PointerLayout::affine_digits` -/
def StraddleBase.addressSlice (base : StraddleBase config oracle)
    (aRam : Fin config.logKRam → F128) (chunk : Fin base.widths.length) :
    Fin (base.widths.get chunk) → F128 :=
  fun digit =>
    let coordinate := (base.widths.take chunk.val).sum + digit.val
    if hBound : coordinate < config.logKRam then aRam ⟨coordinate, hBound⟩ else 0

/-- Before the address rounds the mirror polynomial vanishes for each certified base
chunk of each record. An affine one-bit chunk is one-hot by construction.
`crates/binary-jolt-arith/src/mirror.rs::DigitZero::needs_mirror` -/
def BaseMirrorsVanish (base : StraddleBase config oracle) (data : oracle.Data) : Prop :=
  ∀ record chunk, base.widths.get chunk ≠ 1 → base.residual data record chunk = 0

/-- After the address rounds the same residuals vanish at their slices of $a_{\rm ram}$.
The record coordinates remain free for the later port check.
`crates/binary-jolt-verifier/src/stages/reduce/ports/reads.rs::ReadPlan::bind` -/
def BaseMirrorsVanishAt (base : StraddleBase config oracle) (data : oracle.Data)
    (aRam : Fin config.logKRam → F128) : Prop :=
  ∀ record chunk, base.widths.get chunk ≠ 1 →
    MvPolynomial.eval (base.addressSlice aRam chunk) (base.residual data record chunk) = 0

end Mirrors

end BinaryJoltQed.Piop.Memory.Read
