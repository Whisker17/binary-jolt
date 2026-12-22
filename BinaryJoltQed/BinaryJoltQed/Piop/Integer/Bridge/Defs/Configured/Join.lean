import BinaryJoltQed.Piop.Integer.Bridge.Defs.Configured
import BinaryJoltQed.Piop.Integer.Bridge.Defs.Gather.Join

/-!
# The epoch-1 cycle join in the configured router batch

In epoch 1 the configured cycle batch hosts one joined member (`Router.Cycles.Join`) instead of
M's own gather. The registered providers split the slot prefix's pending claim, and the providers
that join (M, binary products, Xbigint, scalar crossings) pair with their parts. The member order
is native routers, port links, the join, then the straddle links, and the join reads the same
native openings as the routers.

The admitted families (`Join.Families`) fix the host's shape, as Rust derives it from the family
descriptor: whether Advice is opened, which crossing families are occupied, the exit cell, the
link phase, the port links' flavours, and each registered provider's kind, which fixes its read
plan and trailing values. The host does not need M. Rust omits the Advice and M outputs when no
family uses them and still joins the other providers. When no provider joins, Rust hosts no joined
member (`JoinHost.withoutJoin`). `MJoin` is the host with M first, and it alone needs a
`BridgeView`; M's read plan is that of its registered sources.

The host reads the slot batch's whole output from the earlier record: the native routers read its
outer cycle point, all seventeen slot coordinates and all five folds, and the join reads its
prefix output when gathers are registered. Before any draw the verifier rejects a pending claim
that does not split (`ProofShape`).

Every value that the coverage check reads comes from a message, decoded by a fixed function of
the message in the order Rust reads it. The native opening is the configured router cells, then
the exit cell with the AP extension (`NativeCells`). The port opening is, per flag family, its
flavour weights and its count, then one weight per class, with the `Inc` link cell after the
first port link when no native cell supplies it (`PortLinkCells`). The host fixes only the types
of these messages, so it cannot choose which cell the coverage check reads. The port links'
terminal values read the register values, the immediate, Advice and `Inc` from the same native
opening as the routers (`JoinHost.portLinks`). An output of the
batch keeps the linked statement, the cycle point and the native and port openings, and its true
value fixes the openings to the true ones. Xbigint's class counts come from its joined outputs,
after its pushed weights and its increment read.

Between the opening and the terminal check the verifier rejects Xbigint outputs that do not fit
its placement (`ProofShape`), then port links without Advice (`StageClaimSumcheckFailed` for
`router.cycles:ports`), as Rust does while it decodes the outputs (`checkedProtocol`).

After the batch, in Rust's order (`JoinHost.afterBatch`):
1. Rust draws a fresh coefficient $\beta$ for each occupied crossing family and scales the family's
   trace weight and reported value by it (`JoinHost.scaledCrossings`), and attaches each scaled
   pair to its family's port prefix (`JoinHost.crossingPrefix`). `reduce.ports` consumes the
   attached pairs, and its input language requires them to be true
   (`JoinHost.CrossingPrefix.Attached`).
2. With Xbigint, Rust prepares its records (`JoinHost.prepareBigint`): one coefficient per pushed
   weight, then per class a coverage coefficient, a record point and mirror coefficients, from
   which it builds each class's membership weight and record input. It then draws the increment's
   column coefficient. The grinding nonce of that phase is outside this model.
3. Each registered binary product sends its advice count. Rust absorbs it, raises
   `StageClaimSumcheckFailed` for `bitz.bridge` when Advice is not opened, and draws one
   coefficient per column read of that product before the next count.

Rust adds each product count to the Advice opening. The remaining advice must equal the M count
plus the port flag counts and the Xbigint class counts, or Rust raises `StageClaimSumcheckFailed`
for `router.cycles`. The model moves the product counts to the other side, which is the same
equation in characteristic two. Without M the product phase makes this check with M count zero;
with M, record preparation makes it after M sends its count (`prepareRecords`). This stage checks
only the sum: Rust authenticates each product count later, in the product's own reduction.

The straddle link part is still the epoch-5 three-coefficient link (`StraddleLinks`). The epoch-1
crossing link, two coefficients and a record point per occupied family, belongs to the crossing
lane and replaces it there.

## Main definitions

* `portFlagsOf`, `portClassesOf`, `incOwnedOf`, `flavoursOf`: the port links of a link phase.
* `NativeCells`, `FlagLinkCells`, `PortLinkCells`: the native and port opening messages.
* `PortLinks`, `PortLinks.flagCount`: the port links and the flag counts of their opening.
* `JoinHost`, `JoinHost.phase`, `JoinHost.advicePresent`, `JoinHost.load`, `JoinHost.store`,
  `JoinHost.exitPresent`: the configured batch's data with the joined member, and what its
  admitted families fix.
* `JoinHost.nativeCells`, `JoinHost.values`: the decoded native opening.
* `PortCells`, `JoinHost.portCells`, `JoinHost.portLinks`, `JoinHost.portPair`: the cells the port
  links share with the routers, and the port links as hosted members.
* `JoinHost.joined`, `JoinHost.Output`, `JoinHost.openingClaims`, `JoinHost.outputClaims`,
  `JoinHost.SourcesAgree`: the joined parts of a statement, the outputs and their true values.
* `JoinHost.gatherBatch`, `JoinHost.portBatch`, `JoinHost.withJoin`, `JoinHost.withoutJoin`,
  `JoinHost.configured`: the batch with and without the joined member.
* `JoinHost.Batch`, `JoinHost.Batch.result`: a configured batch with the join output inside its
  output.
* `JoinHost.advice`, `JoinHost.otherCounts`: the advice coverage terms read from an output.
* `JoinHost.membersOpen`, `JoinHost.runWith`, `JoinHost.run`: the batch after the `ProofShape`
  check of the split, with the output checks before its terminal check.
* `drawVector`, `bigintPrepare`, `productRounds`, `ProductOutcome`: the draws and messages after
  the batch.
* `BigintRecord`, `IncrementClaim`, `BigintPrepared`, `bigintRecords`, `JoinHost.prepareBigint`:
  Xbigint's prepared record and column claims.
* `ScaledCrossing`, `JoinHost.scaledCrossings`, `JoinHost.AfterBatch.crossings`: the crossings
  scaled by their coefficients.
* `JoinHost.CrossingPrefix`, `JoinHost.CrossingPrefix.Attached`, `JoinHost.scalarAlpha`,
  `JoinHost.crossingPrefix`: the scaled pairs attached to the port prefix, and the contract of
  `reduce.ports` on them.
* `JoinHost.AfterBatch`, `JoinHost.afterBatch`: the crossing coefficients, Xbigint's record
  preparation and the binary products' counts, then the advice coverage check without M.
* `MJoin`, `MJoin.mInput`, `MJoin.residualsAt`: the host with M first, its record preparation
  input and the residuals at $r_3$.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Integer.Bridge

open scoped ENNReal Interactive.Choreo.ProtocolNotation
open Interactive Interaction PFunctor FreeM Verifier Verifier.Transcript Piop.Hosted
  Piop.Router.Cycles
open VirtualOperands (ExitShape Weight)
open Router.Slots.Virtual (ConfiguredOutput)

variable {O : OracleBundle}

/-- The number of port flag families of a link phase, none without a link phase. -/
def portFlagsOf (phase : Option LinkPhase) : ℕ :=
  (phase.map LinkPhase.portFlags).getD 0

/-- The number of port classes of a link phase, none without a link phase. -/
def portClassesOf (phase : Option LinkPhase) : ℕ :=
  (phase.map LinkPhase.portClasses).getD 0

/-- **Whether a port link sends the `Inc` link cell**: when no native cell supplies `Inc` (no
occupied straddle load) and some port link is present.
`crates/binary-jolt-verifier/src/stages/router/cycles/ports/values.rs::PortLinks::inc_owner` -/
def incOwnedOf (load : Bool) (phase : Option LinkPhase) : Bool :=
  !load && portFlagsOf phase + portClassesOf phase != 0

/-- **The native opening message**: the configured router cells, then the exit cell when the
configuration has the AP extension.
`crates/binary-jolt-verifier/src/proof/router_cycle/stream.rs::CycleInputs::read_native` -/
structure NativeCells (advicePresent load store exitPresent : Bool) where
  /-- The configured router cells. -/
  cells : CycleValues advicePresent load store
  /-- The exit cell. -/
  exit : exitPresent = true → F128

/-- **A flag family's port link cells**: one weight per flavour, then the count
$\mathrm{count}_P(r_3)$, the family's term of the advice coverage equation. -/
structure FlagLinkCells (flavours : ℕ) where
  /-- The flavour weights. -/
  weights : Fin flavours → F128
  /-- The flag family's count. -/
  count : F128

/-- **The port opening message**: the flag families' cells in key order, then one weight per
class, and the `Inc` link cell when a port link owns it. On the wire that cell follows the first
flag family's weights, or the first class's weight without a flag family. A class sends no count
here.
`crates/binary-jolt-verifier/src/proof/router_cycle/stream.rs::CycleOutputs::read_ports` -/
structure PortLinkCells (flagLinks : ℕ) (flavours : Fin flagLinks → ℕ) (classLinks : ℕ)
    (incOwned : Bool) where
  /-- The cells of each flag family. -/
  flags : (flag : Fin flagLinks) → FlagLinkCells (flavours flag)
  /-- The weight of each class. -/
  classes : Fin classLinks → F128
  /-- The `Inc` link cell. -/
  incLink : incOwned = true → F128

/-- **The cells every port link reads besides its own**: the `Inc` link cell, the register values,
the Advice opening and the immediate, all from the routers' native opening except an `Inc` link
cell that a port link owns.
`crates/binary-jolt-verifier/src/claims/router_cycle/ports.rs::PortCells` -/
structure PortCells where
  /-- The `Inc` link cell. -/
  incLink : F128
  /-- The value of `rs1`. -/
  rs1Value : F128
  /-- The value of `rs2`. -/
  rs2Value : F128
  /-- The value of `rd` before the cycle. -/
  rdPreValue : F128
  /-- The Advice opening. -/
  advice : F128
  /-- The immediate. -/
  imm : F128

/-- **The port links of the cycle batch**: one member per port flag family in key order, then one
per class, with the flavour counts `flavours` of the admitted flag families. Their opening message
is `PortLinkCells`, and their terminal values read the shared `PortCells` as well as their own
cells.
`crates/binary-jolt-verifier/src/stages/router/cycles/ports/members.rs::PortLinks::members`,
`crates/binary-jolt-verifier/src/proof/router_cycle/stream.rs::CycleOutputs::read_ports` -/
structure PortLinks (admitted : Admitted) (B : OracleBundle) (Stmt : Type) (flags classes : ℕ)
    (flavours : Fin flags → ℕ) (incOwned : Bool) extends MemberData admitted B Stmt where
  /-- One member per flag family and per class. -/
  count_eq : count = flags + classes
  /-- The opening message is the port link cells. -/
  wire : Opening = PortLinkCells flags flavours classes incOwned
  /-- The terminal value of member `k` from the shared cells and the port cells. -/
  cellTerminal : Stmt → (Fin admitted.logT → F128) → PortCells →
    PortLinkCells flags flavours classes incOwned → Fin count → F128

/-- **The count of each flag family**, read from its cells in the port opening.
`crates/binary-jolt-verifier/src/stages/router/cycles/verify.rs::check_advice_coverage` -/
def PortLinks.flagCount {admitted : Admitted} {B : OracleBundle} {Stmt : Type}
    {flags classes : ℕ} {flavours : Fin flags → ℕ} {incOwned : Bool}
    (ports : PortLinks admitted B Stmt flags classes flavours incOwned)
    (opening : ports.Opening) (flag : Fin flags) : F128 :=
  ((cast ports.wire opening).flags flag).count

/-- The flavour count of each port flag family of the admitted families.
`crates/binary-jolt-verifier/src/proof/router_cycle/stream.rs::CycleOutputs::read_ports` -/
def flavoursOf (families : Join.Families) : Fin (portFlagsOf families.phase) → ℕ :=
  fun flag => (families.flags.map (·.flavours)).getD flag 0

/-- **The epoch-1 cycle batch before adding the straddle links.** The admitted families fix the
link phase, the opened cells, the port links' flavours and the registered providers' kinds. The
joined member reads the slot batch's output from the earlier record and the cells already present
in the native output.
`crates/binary-jolt-verifier/src/verifier/lanes.rs::RouterSession::cycle_batch` -/
structure JoinHost (admitted : Admitted) (oracles : ConfiguredOracles admitted) where
  /-- The admitted families.
  `crates/binary-jolt-verifier/src/proof/router_cycle.rs::LinkPresence::of_families` -/
  families : Join.Families
  /-- The record before this batch, including the slot batch's output. It is a type, not data
  the host chooses: every value the batch reads from it goes through `slots` and `native`.
  `crates/binary-jolt-verifier/src/verifier/lanes.rs::RouterSession::cycle_batch` -/
  Statement : Type
  /-- The routers and any native links, the router lane's definition at the admitted link phase.
  `crates/binary-jolt-verifier/src/stages/router/cycles/verify.rs::from_upstream` -/
  native : NativeConfiguration admitted oracles Statement families.phase
  /-- The port links before the join, one per flag family and class of the admitted families,
  with the flavour counts of the admitted flag families.
  `crates/binary-jolt-verifier/src/stages/router/cycles/ports/members.rs::PortLinks::members` -/
  ports : PortLinks admitted oracles.bundle (LinkedStatement Statement families.phase)
    (portFlagsOf families.phase) (portClassesOf families.phase) (flavoursOf families)
    (incOwnedOf families.load.isSome families.phase)
  /-- The epoch-5 straddle links after the join, pending the epoch-1 crossing link, on the
  occupied crossing families of the admitted families.
  `crates/binary-jolt-verifier/src/stages/router/cycles/straddle.rs::StraddleDraws` -/
  straddles : StraddleLinks admitted oracles.bundle (LinkedStatement Statement families.phase)
    families.load.isSome families.store.isSome
  /-- The providers registered in the slot prefix for the admitted families. Their kinds, fixed
  sources, class tables and Keccak gathers follow from the families (`Join.Registered`).
  `crates/binary-jolt-verifier/src/verifier/commitments/stream.rs::read_router` -/
  registered : Join.Registered oracles.bundle admitted.logT families
  /-- The slot batch's output in the earlier record, on the admitted trace domain, with the port
  exit of the admitted families: the prefix output when gathers are registered, the native slot
  output otherwise. Rust checks the slot batch's cycle exponent against the outer cycle point that
  this batch also uses.
  `crates/binary-jolt-verifier/src/stages/router/slots/verify.rs::from_upstream_with_routes`,
  `crates/binary-jolt-verifier/src/bitz/bridge/slots/stream.rs::verify_stream` -/
  slots : Statement → ConfiguredOutput ⟨admitted.logT⟩ families.exitShape registered.gathers
  /-- The native routers read the outer cycle point, the slot point and the five folds of the
  slot batch's output.
  `crates/binary-jolt-verifier/src/stages/router/cycles/verify.rs::from_upstream` -/
  sharedInput : ∀ statement,
    native.view statement = Join.cycleInput admitted (Join.slotOutput registered.gathers
      (slots statement))
  /-- The native opening message is the native cells.
  `crates/binary-jolt-verifier/src/proof/router_cycle/stream.rs::CycleInputs::read_native` -/
  nativeWire : native.batch.Opening =
    NativeCells families.advice families.load.isSome families.store.isSome families.exit
  /-- Each registered binary product's advice count table, which the honest prover opens at
  $r_3$ after the batch.
  `crates/binary-jolt-verifier/src/bitz/bridge/coverage/gf.rs::RegisteredProduct::residual` -/
  productCountTables : Fin registered.products.length → oracles.bundle.Data →
    Fin (2 ^ admitted.logT) → F128

namespace JoinHost

variable {admitted : Admitted} {oracles : ConfiguredOracles admitted}
variable (host : JoinHost admitted oracles)

/-- The link phase of the admitted families. -/
abbrev phase : Option LinkPhase :=
  host.families.phase

/-- Whether Advice is opened, as the admitted families fix it. -/
abbrev advicePresent : Bool :=
  host.families.advice

/-- Whether the straddle load family is occupied. -/
abbrev load : Bool :=
  host.families.load.isSome

/-- Whether the straddle store family is occupied. -/
abbrev store : Bool :=
  host.families.store.isSome

/-- Whether the configuration has the AP extension, which opens the exit cell. -/
abbrev exitPresent : Bool :=
  host.families.exit

/-- The port exit shape of the slot prefix, as the admitted families fix it. -/
abbrev exit : ExitShape :=
  host.families.exitShape

/-- The native opening message, decoded. -/
def nativeCells (opening : host.native.batch.Opening) :
    NativeCells host.advicePresent host.load host.store host.exitPresent :=
  cast host.nativeWire opening

/-- The configured router cells of a native opening. -/
def values (opening : host.native.batch.Opening) :
    CycleValues host.advicePresent host.load host.store :=
  (host.nativeCells opening).cells

/-- **The shared cells of the port links**, read from the native opening. The `Inc` link cell is
the port link's own when it owns one, and otherwise the native increment, which an occupied load
opens. With a port link and no occupied load a port link owns it, so it is never missing; a
missing Advice opening is rejected before the terminal check (`checkedCore`).
`crates/binary-jolt-verifier/src/stages/router/cycles/ports/values.rs::PortLinkValues::inc_cell`,
`crates/binary-jolt-verifier/src/stages/router/cycles/ports/members.rs::PortLinks::members` -/
def portCells (native : host.native.batch.Opening) (opening : host.ports.Opening) : PortCells :=
  let cells := host.values native
  { incLink := if owned : incOwnedOf host.load host.phase = true then
        (cast host.ports.wire opening).incLink owned
      else cells.incrementValue
    rs1Value := cells.base.rs1
    rs2Value := cells.base.rs2
    rdPreValue := cells.base.rdPre
    advice := cells.adviceValue
    imm := cells.base.imm }

/-- **The port links as hosted members**: their terminal values read the shared cells from the
routers' native opening through `portCells`. -/
def portLinks :
    HostedBatch admitted oracles.bundle (LinkedStatement host.Statement host.phase)
      host.native.batch.Opening :=
  { host.ports.toMemberData with
    terminal := fun linked point native opening =>
      host.ports.cellTerminal linked point (host.portCells native opening)
        (cast host.ports.wire opening) }

/-- The routers followed by the port links. -/
def portPair : MemberBatch admitted oracles.bundle (LinkedStatement host.Statement host.phase) :=
  host.native.batch.append host.portLinks

/-- The joined parts of a statement: the split of its slot output, and none without a prefix or
when the split fails, which the verifier has already rejected. -/
def joined (statement : host.Statement) : Join.Joined oracles.bundle admitted.logT :=
  host.registered.joinedOf (host.slots statement)

/-- The joined member sends the joining providers' outputs. -/
abbrev Values := Fin host.registered.outputCount → F128

/-- **An output of the batch**: the linked statement and the cycle point it was reduced at, the
native and port openings the prover sent, and the joined outputs. Every other value of the output
is read from these. -/
structure Output where
  /-- The statement after the link phase. -/
  linked : LinkedStatement host.Statement host.phase
  /-- The cycle point $r_3$. -/
  point : Fin admitted.logT → F128
  /-- The native opening message. -/
  nativeOpening : host.native.batch.Opening
  /-- The port opening message. -/
  portOpening : host.ports.Opening
  /-- The joined outputs, none sent without a joined member. -/
  values : host.Values

/-- The output of the native routers and their link claims. -/
def nativeOut (output : host.Output) : host.native.batch.Out :=
  host.native.batch.output output.linked output.point output.nativeOpening

/-- The output of the port links. -/
def portsOut (output : host.Output) : host.ports.Out :=
  host.ports.output output.linked output.point output.portOpening

/-- The configured router cells of the native opening. -/
def cells (output : host.Output) : CycleValues host.advicePresent host.load host.store :=
  host.values output.nativeOpening

/-- The word-bit coordinates of the native slot point. -/
def bitPoint (output : host.Output) : Fin wordBits → F128 :=
  prefixHead wordBits (host.native.batch.outputSlotPoint (host.nativeOut output))

/-- The native cycle point. -/
def cyclePoint (output : host.Output) : Fin admitted.logT → F128 :=
  host.native.batch.outputCyclePoint (host.nativeOut output)

/-- **The true openings**: both opening messages are the true openings at the output's statement
and point, and the native and port outputs are true. -/
def openingClaims : Set (host.Output × oracles.bundle.Data) :=
  {claim | claim.1.nativeOpening =
      host.native.batch.openingAt claim.1.linked claim.1.point claim.2 ∧
    claim.1.portOpening = host.ports.openingAt claim.1.linked claim.1.point claim.2 ∧
    (host.nativeOut claim.1, claim.2) ∈ host.native.batch.outputClaims ∧
    (host.portsOut claim.1, claim.2) ∈ host.ports.outputClaims}

/-- **The true outputs**: the openings are true, and every joined output is the joining
providers' true output at the native word-bit and cycle points. -/
def outputClaims : Set (host.Output × oracles.bundle.Data) :=
  {claim | claim ∈ host.openingClaims ∧
    ∀ index : Fin host.registered.outputCount, claim.1.values index =
      (host.registered.honestOutputs claim.2 (host.bitPoint claim.1)
        (host.cyclePoint claim.1)).getD index 0}

/-- **The providers read true native sources**: whenever the native output is true at a cycle
point, every joined provider's source values from the expanded native cells are its source
tables there. Each provider proves this for itself; for M it is `NativeValuesAgree` with a
matching read plan. -/
def SourcesAgree : Prop :=
  ∀ (linked : LinkedStatement host.Statement host.phase) point opening data,
    (host.native.batch.output linked point opening, data) ∈ host.native.batch.outputClaims →
      ∀ pair ∈ host.joined linked.statement,
        pair.1.SourcesAgree data pair.2.bitPoint point (host.values opening).expanded

/-- **The native routers, port links and the join**, with one shared opening message. The join's
terminal reads the expanded cells of the native opening.
`crates/binary-jolt-verifier/src/verifier/lanes.rs::RouterSession::cycle_batch` -/
def gatherBatch : NativeBatch admitted oracles host.Statement host.phase where
  count := host.native.batch.count + (host.ports.count + 1)
  member linked := Fin.append (host.native.batch.member linked)
    (Fin.append (host.ports.member linked)
      ![Join.joinCycleMember admitted (host.joined linked.statement)])
  claim linked := Fin.append (host.native.batch.claim linked)
    (Fin.append (host.ports.claim linked) ![Join.claimValue (host.joined linked.statement)])
  Opening := host.native.batch.Opening × host.ports.Opening × host.Values
  openingAt linked point data :=
    (host.native.batch.openingAt linked point data, host.ports.openingAt linked point data,
      fun index => (host.registered.honestOutputs data
        (prefixHead wordBits (host.native.view linked.statement).slotPoint) point).getD index 0)
  terminal linked point opening := Fin.append (host.native.batch.terminal linked point opening.1)
    (Fin.append (host.portLinks.terminal linked point opening.1 opening.2.1)
      ![Join.terminalFrom (host.values opening.1).expanded (host.joined linked.statement)
        (List.ofFn opening.2.2)])
  Out := host.Output
  output linked point opening := ⟨linked, point, opening.1, opening.2.1, opening.2.2⟩
  outputClaims := host.outputClaims
  routers_le := host.native.batch.routers_le.trans (Nat.le_add_right _ _)
  outputSlotPoint output := host.native.batch.outputSlotPoint (host.nativeOut output)
  outputCyclePoint output := host.cyclePoint output
  outputLinks output := host.native.batch.outputLinks (host.nativeOut output)

/-- **The native routers and port links without a joined member**, for a batch in which no
provider joins. No joined output is sent, so the output carries none.
`crates/binary-jolt-verifier/src/verifier/bigint.rs::JoinedCycle::new` -/
def portBatch : NativeBatch admitted oracles host.Statement host.phase where
  count := host.native.batch.count + host.ports.count
  member linked := Fin.append (host.native.batch.member linked) (host.ports.member linked)
  claim linked := Fin.append (host.native.batch.claim linked) (host.ports.claim linked)
  Opening := host.native.batch.Opening × host.ports.Opening
  openingAt linked point data :=
    (host.native.batch.openingAt linked point data, host.ports.openingAt linked point data)
  terminal linked point opening := Fin.append (host.native.batch.terminal linked point opening.1)
    (host.portLinks.terminal linked point opening.1 opening.2)
  Out := host.Output
  output linked point opening := ⟨linked, point, opening.1, opening.2, fun _ => 0⟩
  outputClaims := host.openingClaims
  routers_le := host.native.batch.routers_le.trans (Nat.le_add_right _ _)
  outputSlotPoint output := host.native.batch.outputSlotPoint (host.nativeOut output)
  outputCyclePoint output := host.cyclePoint output
  outputLinks output := host.native.batch.outputLinks (host.nativeOut output)

/-- **A configured batch with the join output inside its output**, so that the advice coverage
check reads the same cells whether or not a joined member is hosted. -/
structure Batch extends NativeConfiguration admitted oracles host.Statement host.phase where
  /-- The join output inside an output of the batch. -/
  joinOutput : batch.Out → host.Output

/-- The join output of a result of the configured protocol. -/
def Batch.result {host : JoinHost admitted oracles} (batch : host.Batch)
    (output : (batch.batch.withHosted admitted none).Out) : host.Output :=
  batch.joinOutput (batch.batch.nativeOut admitted none output)

/-- The batch with the join: the straddle links follow the join and read the native openings of
the routers.
`crates/binary-jolt-verifier/src/verifier/lanes.rs::RouterSession::cycle_batch` -/
def withJoin : host.Batch :=
  { host.native with
    batch := attachStraddles host.gatherBatch (fun opening => host.values opening.1)
      host.straddles
    joinOutput := fun output => output.1 }

/-- The batch without a joined member: the straddle links follow the port links. -/
def withoutJoin : host.Batch :=
  { host.native with
    batch := attachStraddles host.portBatch (fun opening => host.values opening.1)
      host.straddles
    joinOutput := fun output => output.1 }

/-- The configured batch: with the join exactly when some provider joins. -/
def configured : host.Batch :=
  if host.registered.joins then host.withJoin else host.withoutJoin

/-- **The Advice opening $\mathrm{Advice}(r_3)$** of an output, read from its native opening,
zero when the cell is absent. -/
def advice (output : host.Output) : F128 :=
  (host.cells output).adviceValue

/-- The messages and challenges of the checked batch: those of the configured protocol. -/
abbrev runSpec (batch : host.Batch) : OracleProtocolSpec :=
  FreeM.append (configuredProtocolSpec admitted.logT host.phase
    (batch.batch.withHosted admitted none).count (batch.batch.withHosted admitted none).Opening)
    fun _ => OracleProtocolSpec.done

/-- Uniform sampling of every challenge of the checked batch. -/
@[reducible] noncomputable instance runUniformChallenges (batch : host.Batch) :
    Choreo.HasUniformChallenges (host.runSpec batch) :=
  @Choreo.HasUniformChallenges.append _ _ (configuredUniformChallenges _ _ _ _) fun _ =>
    inferInstance

/-- **Whether the port links have their shared cells**: without a port link nothing is needed,
and otherwise Advice must be opened. A port link always has its `Inc` link cell (`portCells`).
`crates/binary-jolt-verifier/src/stages/router/cycles/ports/members.rs::PortLinks::members` -/
def membersOpen : Bool :=
  portFlagsOf host.phase + portClassesOf host.phase == 0 || host.advicePresent

/-- **The checked batch.** Before any draw the verifier rejects a slot output whose pending claim
does not split among the registered providers (`ProofShape`). The configured protocol then runs
with the epoch-1 output checks (`checkedProtocol`): after the opening and before the terminal
check, Xbigint's outputs must decode (`Join.Registered.bigintFits`) and the port links must have
their shared cells (`membersOpen`).
`crates/binary-jolt-verifier/src/verifier/lanes.rs::Pending::check_gathers`,
`crates/binary-jolt-verifier/src/verifier/lanes.rs::RouterSession::read_cycles` -/
def runWith (batch : host.Batch) :
    Choreo.OracleScript host.Statement oracles.bundle (batch.batch.withHosted admitted none).Out
      oracles.bundle (host.runSpec batch) Unit Unit :=
  protocol
    input statement
    verifier checks "ProofShape: pending split" :
      host.registered.splits (host.slots statement) = true
    run result, oracles data ← fun _ =>
      checkedProtocol admitted host.registered.bigintFits host.membersOpen host.phase
        batch.toNativeConfiguration none statement
    output result, oracles data

/-- The round-by-round error of the checked batch: that of the configured protocol. -/
def runRoundError (linkError : ℝ≥0∞) (batch : host.Batch) :
    ChallengeNode oracleRoles (host.runSpec batch) → ℝ≥0∞ :=
  combineDraw (m := fun _ => ℝ≥0∞) oracleRoles
    (configuredProtocolSpec admitted.logT host.phase (batch.batch.withHosted admitted none).count
      (batch.batch.withHosted admitted none).Opening)
    (fun _ => OracleProtocolSpec.done)
    (configuredRoundError admitted.logT linkError host.phase
      (batch.batch.withHosted admitted none).count (batch.batch.withHosted admitted none).Opening)
    fun _ _ => 0

/-- The checked configured batch. -/
def run := host.runWith host.configured

end JoinHost

/-! ### After the batch -/

/-- A vector of fresh coefficients, and no move without one. -/
def drawSpec : ℕ → OracleProtocolSpec
  | 0 => OracleProtocolSpec.done
  | count + 1 => OracleProtocolSpec.challenge (Fin (count + 1) → F128) OracleProtocolSpec.done

/-- Uniform sampling of a vector draw. -/
@[reducible] def drawUniformChallenges :
    (count : ℕ) → Choreo.HasUniformChallenges (drawSpec count)
  | 0 => Choreo.HasUniformChallenges.done
  | count + 1 => @Choreo.HasUniformChallenges.challenge (Fin (count + 1) → F128) inferInstance _
    Choreo.HasUniformChallenges.done

/-- A vector draw. -/
def drawVector (oracle : OracleBundle) :
    (count : ℕ) → Choreo.OracleScript Unit oracle (Fin count → F128) oracle (drawSpec count)
      Unit Unit
  | 0 =>
    protocol
      input _, oracles data
      output (Fin.elim0 : Fin 0 → F128), oracles data
  | count + 1 =>
    protocol
      input _, oracles data
      verifier sends challenge coefficients : Fin (count + 1) → F128
      output coefficients, oracles data

/-- The draws of Xbigint's record preparation, then its increment's column coefficient, and no
move without Xbigint. -/
def bigintSpec : Option ℕ → OracleProtocolSpec
  | none => OracleProtocolSpec.done
  | some draws => FreeM.append (drawSpec draws) fun _ =>
    OracleProtocolSpec.challenge F128 OracleProtocolSpec.done

/-- Uniform sampling of Xbigint's draws. -/
@[reducible] def bigintUniformChallenges :
    (draws : Option ℕ) → Choreo.HasUniformChallenges (bigintSpec draws)
  | none => Choreo.HasUniformChallenges.done
  | some draws => @Choreo.HasUniformChallenges.append _ _ (drawUniformChallenges draws) fun _ =>
    @Choreo.HasUniformChallenges.challenge F128 inferInstance _ Choreo.HasUniformChallenges.done

/-- **Xbigint's record preparation**: the record draws, then the coefficient of its increment
read, from which `prepare` builds the prepared claims. Without Xbigint there is no move and no
claim.
`crates/binary-jolt-verifier/src/bitz/bridge/bigint.rs::RegisteredBigint::prepare`,
`crates/binary-jolt-verifier/src/bitz/bridge/bigint.rs::increment_claim` -/
def bigintPrepare (oracle : OracleBundle) {Prepared : Type}
    (prepare : List F128 → F128 → Option Prepared) :
    (draws : Option ℕ) → Choreo.OracleScript Unit oracle (Option Prepared) oracle
      (bigintSpec draws) Unit Unit
  | none =>
    protocol
      input _, oracles data
      output (none : Option Prepared), oracles data
  | some draws =>
    protocol
      input _, oracles _data
      run record, oracles drawn : oracle ← fun _ => drawVector oracle draws ()
      verifier sends challenge increment : F128
      output prepare (List.ofFn record) increment, oracles drawn

/-- **A prepared Xbigint record claim** of one class: the membership weight
$\beta_i \omega_{\mathrm{Advice}, i} + \beta_{n+i} \omega_{\mathrm{Imm}, i}$, the coverage
coefficient, the record input $\beta_i p_i + \beta_{n+i} p_{n+i} + \beta_{\mathrm{cov}} c_i$,
the shared points and the record draws.
`crates/binary-jolt-verifier/src/bitz/bridge/bigint_record.rs::BigintRecordReduction::prepare` -/
structure BigintRecord (logT : ℕ) where
  /-- The membership weight on the class's records. -/
  weight : Weight F128
  /-- The coverage coefficient $\beta_{\mathrm{cov}}$. -/
  coverageCoefficient : F128
  /-- The record input. -/
  input : F128
  /-- The word-bit point $r_{\mathrm{bit}}$. -/
  bitPoint : Fin wordBits → F128
  /-- The cycle point $r_3$. -/
  cyclePoint : Fin logT → F128
  /-- The record point $\tau$. -/
  recordPoint : List F128
  /-- The mirror coefficients of the class's pointer. -/
  mirror : List F128

/-- **The increment's column claim**: the coefficient $\gamma$ and the claim $\gamma \cdot
\mathrm{inc}$ on the increment columns at the word-bit point.
`crates/binary-jolt-verifier/src/bitz/bridge/bigint.rs::increment_claim` -/
structure IncrementClaim where
  /-- The column coefficient $\gamma$. -/
  coefficient : F128
  /-- The claim $\gamma \cdot \mathrm{inc}$. -/
  value : F128
  /-- The word-bit point of the sparse support. -/
  bitPoint : Fin wordBits → F128

/-- Xbigint's prepared claims: one record claim per class and the increment's column claim. -/
structure BigintPrepared (logT : ℕ) where
  /-- The record claims, in placement order. -/
  records : List (BigintRecord logT)
  /-- The increment's column claim. -/
  increment : IncrementClaim

/-- **Xbigint's record claims from the class at position `index` on**, with `classCount` classes.
Pushed slot `index` is the class's Advice weight and slot `index + classCount` its Imm weight;
each takes its entry of `coefficients`. Each class then reads its coverage coefficient, its record
point and its mirror coefficients from `draws` in order.
`crates/binary-jolt-verifier/src/bitz/bridge/bigint.rs::RegisteredBigint::prepare` -/
def bigintRecords {logT : ℕ} (bitPoint : Fin wordBits → F128) (cyclePoint : Fin logT → F128)
    (weights : List (Weight F128)) (cycle : Join.Registered.BigintCycle)
    (coefficients : List F128) (classCount : ℕ) :
    ℕ → List F128 → List Join.BigintClass → List (BigintRecord logT)
  | _, _, [] => []
  | index, draws, entry :: rest =>
    let advice := coefficients.getD index 0
    let imm := coefficients.getD (index + classCount) 0
    let beta := draws.headD 0
    { weight := fun record bit => advice * weights.getD index (fun _ _ => 0) record bit +
          imm * weights.getD (index + classCount) (fun _ _ => 0) record bit
      coverageCoefficient := beta
      input := advice * cycle.pushed.getD index 0 +
        imm * cycle.pushed.getD (index + classCount) 0 + beta * cycle.coverage.getD index 0
      bitPoint := bitPoint
      cyclePoint := cyclePoint
      recordPoint := (draws.drop 1).take entry.logRecords
      mirror := (draws.drop (1 + entry.logRecords)).take entry.mirrorDraws } ::
      bigintRecords bitPoint cyclePoint weights cycle coefficients classCount (index + 1)
        (draws.drop (1 + entry.logRecords + entry.mirrorDraws)) rest

/-- **The product rounds**, one per binary product in registration order, each given by its
number of column reads: the product's advice count, then its column draw. -/
def productRoundsSpec : List ℕ → OracleProtocolSpec
  | [] => OracleProtocolSpec.done
  | reads :: rest => OracleProtocolSpec.message F128 fun _ =>
    FreeM.append (drawSpec reads) fun _ =>
      FreeM.append (productRoundsSpec rest) fun _ => OracleProtocolSpec.done

/-- Uniform sampling of the column draws. -/
@[reducible] def productRoundsUniformChallenges :
    (shape : List ℕ) → Choreo.HasUniformChallenges (productRoundsSpec shape)
  | [] => Choreo.HasUniformChallenges.done
  | reads :: rest => @Choreo.HasUniformChallenges.message F128 _ fun _ =>
    @Choreo.HasUniformChallenges.append _ _ (drawUniformChallenges reads) fun _ =>
      @Choreo.HasUniformChallenges.append _ _ (productRoundsUniformChallenges rest) fun _ =>
        Choreo.HasUniformChallenges.done

/-- The counts and column coefficients of the product rounds. -/
def ProductOutcome : List ℕ → Type
  | [] => Unit
  | reads :: rest => (F128 × (Fin reads → F128)) × ProductOutcome rest

/-- The advice counts of the product rounds, in registration order. -/
def ProductOutcome.counts : {shape : List ℕ} → ProductOutcome shape → List F128
  | [], _ => []
  | _ :: _, outcome => outcome.1.1 :: ProductOutcome.counts outcome.2

/-- **The product rounds from the product at position `offset`.** Each product sends its advice
count, honestly `count offset` of the oracle data; the verifier absorbs it, raises
`StageClaimSumcheckFailed` for `bitz.bridge` when Advice is not opened, and draws the product's
column coefficients before the next count.
`crates/binary-jolt-verifier/src/verifier/lanes.rs::RouterSession::read_cycles`,
`crates/binary-jolt-verifier/src/bitz/bridge/coverage/gf.rs::RegisteredProduct::residual`,
`crates/binary-jolt-verifier/src/bitz/bridge/reads.rs::ReadPlan::column_claim` -/
def productRounds (oracle : OracleBundle) (advicePresent : Bool)
    (count : ℕ → oracle.Data → F128) (offset : ℕ) :
    (shape : List ℕ) → Choreo.OracleScript Unit oracle (ProductOutcome shape) oracle
      (productRoundsSpec shape) Unit Unit
  | [] =>
    protocol
      input _, oracles data
      output (() : ProductOutcome []), oracles data
  | reads :: rest =>
    protocol
      input _, oracles data
      prover sends advice : F128 := count offset data
      verifier checks "bitz.bridge: binary product requires advice coverage" :
        advicePresent = true
      run coefficients, oracles _drawn : oracle ← fun _ => drawVector oracle reads ()
      run outcome, oracles next : oracle ← fun _ =>
        productRounds oracle advicePresent count (offset + 1) rest ()
      output (((advice, coefficients), outcome) : ProductOutcome (reads :: rest)), oracles next

namespace JoinHost

variable {admitted : Admitted} {oracles : ConfiguredOracles admitted}
variable (host : JoinHost admitted oracles)

/-- The number of column reads of each binary product, in registration order. -/
def productShape : List ℕ :=
  host.registered.products.map Join.Provider.columnReads

/-- The honest advice counts of the binary products at an output's cycle point. -/
def honestCounts (output : host.Output) (data : oracles.bundle.Data) : List F128 :=
  List.ofFn fun index => multilinearAt (host.cyclePoint output) (host.productCountTables index data)

/-- **The other advice counts of an output**, with the counts of the product phase: the flag
counts of the port opening, Xbigint's class counts in the joined outputs and the binary products'
counts. Rust adds the product counts to the Advice opening instead; in characteristic two the
coverage equation is the same.
`crates/binary-jolt-verifier/src/verifier/lanes.rs::RouterSession::read_cycles`,
`crates/binary-jolt-verifier/src/stages/router/cycles/ports/coverage.rs::check_port_advice_coverage` -/
def otherCounts (output : host.Output) (outcome : ProductOutcome host.productShape) : F128 :=
  ∑ flag, host.ports.flagCount output.portOpening flag +
    host.registered.classCounts (List.ofFn output.values) + outcome.counts.sum

/-- **Xbigint's prepared claims at an output**, none without Xbigint. The membership weights
are Xbigint's registered trace weights, and the pushed values, the increment and the coverage
counts are its decoded outputs (`Join.Registered.bigintCycle`), at the output's word-bit and cycle
points. The first $2n$ record draws are the pushed coefficients.
`crates/binary-jolt-verifier/src/bitz/bridge/bigint.rs::RegisteredBigint::prepare`,
`crates/binary-jolt-verifier/src/bitz/bridge/bigint.rs::increment_claim` -/
def prepareBigint (output : host.Output) (draws : List F128) (gamma : F128) :
    Option (BigintPrepared admitted.logT) :=
  host.registered.bigint.bind fun bigint =>
    (host.registered.bigintCycle (List.ofFn output.values)).map fun cycle =>
      let classCount := host.families.classes.length
      ⟨bigintRecords (host.bitPoint output) (host.cyclePoint output)
          (bigint.products.map (·.weight)) cycle (draws.take (2 * classCount)) classCount 0
          (draws.drop (2 * classCount)) host.families.classes,
        ⟨gamma, gamma * cycle.inc, host.bitPoint output⟩⟩

/-- **A scaled crossing**: an occupied crossing family's trace weight $\omega$ and its reported
pushed weight, both times the family's fresh coefficient $\beta$.
`crates/binary-jolt-verifier/src/bitz/bridge/straddle.rs::Straddles::bind` -/
structure ScaledCrossing where
  /-- The scaled trace weight $\beta \omega$. -/
  weight : Weight F128
  /-- The scaled reported weight. -/
  value : F128

/-- The first coefficient of the scalar crossings' part of a statement's split, the last joined
part. Zero without an occupied crossing family.
`crates/binary-jolt-verifier/src/verifier/lanes.rs::CycleSession::port_prefix` -/
def scalarAlpha (statement : host.Statement) : F128 :=
  if host.registered.crossings.isEmpty then 0
  else (((host.joined statement).getLast?.map fun pair => pair.2.alphas.headD 0)).getD 0

/-- The inputs that a crossing contributes to the record members. The members multiply
`traceWeight` and `pushedTrace` by `traceScale`. Only the RAM endpoints use `alpha`.
`crates/binary-jolt-verifier/src/bitz/bridge/straddle.rs::Straddles::bind` -/
structure CrossingInput (B : OracleBundle) where
  /-- The registration behind both the trace and the RAM gather. -/
  crossing : Join.CrossingGather B
  /-- The post-cycle coefficient for this occupied family. -/
  traceScale : F128
  /-- The unscaled reported trace weight in the joined output. -/
  pushedTrace : F128
  /-- The common scalar coefficient of the two RAM endpoints. -/
  alpha : F128
  /-- The word-bit challenge. -/
  bitPoint : Fin wordBits → F128

namespace CrossingInput

variable {B : OracleBundle} (input : CrossingInput B)

/-- The live trace weight at a rank, before the record member applies its scale. -/
def traceWeight (rank : ℕ) : F128 :=
  if rank < input.crossing.table.live then
    ∑ b : Fin (2 ^ wordBits), cubeWeight input.bitPoint b.val * input.crossing.weight rank b.val
  else 0

/-- The prefix restricts each old-word weight to the bit point and applies the slot coefficient. -/
def lane (offset : Fin 2) (rank : ℕ) : F128 :=
  input.alpha * ∑ b : Fin (2 ^ wordBits),
    cubeWeight input.bitPoint b.val * input.crossing.laneWeight offset rank b.val

/-- The two pre-state endpoints occupy distinct lanes of port zero. -/
def pushed (rank port offset : ℕ) : F128 :=
  (if port = 0 ∧ offset = 0 then input.lane 0 rank else 0) +
    (if port = 0 ∧ offset = 1 then input.lane 1 rank else 0)

/-- The pair Rust attaches to the prefix, with the scale already applied. -/
def scaled : ScaledCrossing :=
  ⟨fun r b => input.traceScale * input.crossing.weight r b, input.traceScale * input.pushedTrace⟩

end CrossingInput

/-- Pair each occupied family with its own draw and the corresponding output in load-store order. -/
def crossingInputs (output : host.Output) (betas : Fin host.families.crossingCount → F128) :
    List (CrossingInput oracles.bundle) :=
  (host.registered.crossings.zip ((List.ofFn betas).zip
      (host.registered.crossingWeights (List.ofFn output.values)))).map fun entry =>
    ⟨entry.1, entry.2.1, entry.2.2, host.scalarAlpha output.linked.statement, host.bitPoint output⟩

/-- The scaled pairs in occupied-family order. -/
def scaledCrossings (output : host.Output) (betas : Fin host.families.crossingCount → F128) :
    List ScaledCrossing :=
  (host.crossingInputs output betas).map CrossingInput.scaled

/-- **The result of the phase after the batch**: the batch output, the crossing coefficients,
Xbigint's prepared claims and the product rounds. -/
structure AfterBatch where
  /-- The batch output. -/
  output : host.Output
  /-- One coefficient per occupied crossing family. -/
  betas : Fin host.families.crossingCount → F128
  /-- Xbigint's prepared claims, none without Xbigint. -/
  bigint : Option (BigintPrepared admitted.logT)
  /-- The product rounds. -/
  outcome : ProductOutcome host.productShape

/-- The scaled crossings of a result of the phase after the batch. -/
def AfterBatch.crossings {host : JoinHost admitted oracles} (after : host.AfterBatch) :
    List ScaledCrossing :=
  host.scaledCrossings after.output after.betas

/-- **A crossing family's entry of the port prefix**: the family's RAM gather with the first
coefficient of the scalar crossings' part, and the family's scaled trace pair attached to it at
the word-bit and cycle points.
`crates/binary-jolt-verifier/src/bitz/bridge/straddle.rs::Straddles::prefix`,
`crates/binary-jolt-verifier/src/bitz/bridge/ports.rs::PortPrefix::attach` -/
structure CrossingPrefix (B : OracleBundle) (logT : ℕ) where
  /-- The family's RAM gather. -/
  ram : Router.Slots.Virtual.RoutedGather B
  /-- The first coefficient of the scalar crossings' part, shared by every family. -/
  alpha : F128
  /-- The family's record table. -/
  table : VirtualOperands.RecordTable
  /-- The attached scaled trace pair. -/
  trace : ScaledCrossing
  /-- The word-bit point $r_{\mathrm{bit}}$. -/
  bitPoint : Fin wordBits → F128
  /-- The cycle point $r_3$. -/
  cyclePoint : Fin logT → F128

/-- **The input contract of `reduce.ports` on an attached crossing**: the scaled value is the
scaled trace weight pushed to the cycles through the family's record table, at the word-bit and
cycle points. `reduce.ports` reads the pair as the family's trace term, so its input language
requires this of every attached pair.
`crates/binary-jolt-verifier/src/bitz/bridge/ports.rs::PortPrefix::attach` -/
def CrossingPrefix.Attached {B : OracleBundle} {logT : ℕ} (entry : CrossingPrefix B logT) :
    Prop :=
  entry.trace.value = multilinearAt entry.cyclePoint
    (Join.atBit logT entry.bitPoint (entry.table.push entry.trace.weight))

/-- The RAM gather and the scaled pair of the same family at the two batch points. -/
def CrossingInput.toPrefix {B : OracleBundle} {logT : ℕ} (input : CrossingInput B)
    (point : Fin logT → F128) : CrossingPrefix B logT :=
  ⟨input.crossing.ram, input.alpha, input.crossing.table, input.scaled, input.bitPoint, point⟩

/-- **The crossing entries of the port prefix after the batch**, one per occupied crossing family,
load first: its RAM gather, the scalar part's first coefficient and its scaled trace pair at the
output's points.
`crates/binary-jolt-verifier/src/bitz/bridge/straddle.rs::Straddles::prefix`,
`crates/binary-jolt-verifier/src/verifier/lanes.rs::CycleSession::port_prefix` -/
def crossingPrefix (after : host.AfterBatch) : List (CrossingPrefix oracles.bundle admitted.logT) :=
  (host.crossingInputs after.output after.betas).map fun input =>
    input.toPrefix (host.cyclePoint after.output)

/-- The messages and challenges after the batch. -/
abbrev afterBatchSpec : OracleProtocolSpec :=
  FreeM.append (drawSpec host.families.crossingCount) fun _ =>
    FreeM.append (bigintSpec host.registered.bigintDrawCount) fun _ =>
      FreeM.append (productRoundsSpec host.productShape) fun _ => OracleProtocolSpec.done

/-- Uniform sampling of every challenge after the batch. -/
@[reducible] noncomputable instance afterBatchUniformChallenges :
    Choreo.HasUniformChallenges host.afterBatchSpec :=
  @Choreo.HasUniformChallenges.append _ _ (drawUniformChallenges _) fun _ =>
    @Choreo.HasUniformChallenges.append _ _ (bigintUniformChallenges _) fun _ =>
      @Choreo.HasUniformChallenges.append _ _ (productRoundsUniformChallenges _) fun _ =>
        inferInstance

/-- **The phase after the batch**, on the batch's output, in Rust's order. The verifier draws one
coefficient per occupied crossing family and scales the crossings by them (`AfterBatch.crossings`).
It prepares Xbigint's record and column claims from the drawn coefficients (`prepareBigint`), then
runs the product rounds. Without M it then checks the advice coverage equation with M count zero
and raises `StageClaimSumcheckFailed` for `router.cycles` on a mismatch. With M, record preparation
makes the check after M's count.
`crates/binary-jolt-verifier/src/verifier/lanes.rs::RouterSession::read_cycles`,
`crates/binary-jolt-verifier/src/stages/router/cycles/ports/coverage.rs::check_port_advice_coverage` -/
def afterBatch :
    Choreo.OracleScript host.Output oracles.bundle host.AfterBatch oracles.bundle
      host.afterBatchSpec Unit Unit :=
  protocol
    input output
    run betas, oracles _crossed : oracles.bundle ← fun _ =>
      drawVector oracles.bundle host.families.crossingCount ()
    run bigint, oracles _prepared : oracles.bundle ← fun _ =>
      bigintPrepare oracles.bundle (host.prepareBigint output) host.registered.bigintDrawCount ()
    run outcome, oracles next : oracles.bundle ← fun _ =>
      productRounds oracles.bundle host.advicePresent
        (fun index data => (host.honestCounts output data).getD index 0) 0 host.productShape ()
    verifier checks "router.cycles: advice coverage without M" :
      host.registered.integer.isSome = true ∨ host.otherCounts output outcome = host.advice output
    output (⟨output, betas, bigint, outcome⟩ : host.AfterBatch), oracles next

/-- The round-by-round error after the batch: no check reads a draw. -/
def afterBatchRoundError : ChallengeNode oracleRoles host.afterBatchSpec → ℝ≥0∞ :=
  fun _ => 0

end JoinHost

/-- **The host with M first**: an epoch-1 cycle batch over the bridge's oracles whose first
joining provider is M, with gathers from coverage registration and the registered cycle of each
record.
`crates/binary-jolt-verifier/src/bitz/bridge/coverage.rs::RegisteredCoverage` -/
structure MJoin (view : BridgeView O) extends JoinHost view.admitted (cycleOracles view) where
  /-- The output of coverage registration: the membership point, coefficients and gather
  values. -/
  coverage : CoverageOutput view.logRecords view.sourceCount view.registration.endpointCount
  /-- The registered cycle of each record. -/
  pointer : ℕ → ℕ
  /-- M is the first joining provider. -/
  integer_eq : registered.integer = some (mProvider view
    (gatherWeight view.registration view.live coverage.membershipPoint coverage.coefficients)
    coverage.gatherValues pointer)
  /-- The bridge reads the native cells of the occupied crossing families. -/
  straddle_eq : view.straddleLoad = families.load.isSome ∧
    view.straddleStore = families.store.isSome

namespace MJoin

variable {view : BridgeView O} (host : MJoin view)

/-- M's gather weights from coverage registration. -/
def weights :=
  gatherWeight view.registration view.live host.coverage.membershipPoint host.coverage.coefficients

/-- **The record preparation input of an output**: M's pushed weights and reads from the joined
outputs, with the Advice opening and the other counts read from the same output and the product
counts that the product phase received. `prepareRecords` checks the M count against them and
raises `StageClaimSumcheckFailed` for `router.cycles` on a mismatch.
`crates/binary-jolt-verifier/src/bitz/bridge/coverage.rs::RegisteredCoverage::read_coverage`,
`crates/binary-jolt-verifier/src/bitz/bridge/coverage.rs::RegisteredCoverage::prepare` -/
def mInput (output : host.toJoinHost.Output)
    (outcome : ProductOutcome host.toJoinHost.productShape) :
    RecordPreparationInput view.sourceCount (readPlan view).length :=
  mRecordInput view (readPlan view).length (List.ofFn output.values) (host.toJoinHost.advice output)
    (host.toJoinHost.otherCounts output outcome)

/-- **The residuals carried to the native cycle point**: the pointer certificate residual and
the coverage identity at $r_3$. These are obligations on top of the configured opening claims; a
successful terminal check alone does not establish either one. -/
def residualsAt (certificate : PointerCertificateView view) (output : host.toJoinHost.Output)
    (data : O.Data) : Prop :=
  PointerCertified certificate data (host.toJoinHost.cyclePoint output) ∧
    multilinearAt (host.toJoinHost.cyclePoint output) (liveCountTable view data) +
      multilinearAt (host.toJoinHost.cyclePoint output) (view.otherCountTable data) =
      multilinearAt (host.toJoinHost.cyclePoint output) (view.adviceTable data)

end MJoin

end BinaryJoltQed.Piop.Integer.Bridge
