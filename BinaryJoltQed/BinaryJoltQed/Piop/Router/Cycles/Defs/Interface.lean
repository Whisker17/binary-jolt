import BinaryJoltQed.Piop.WitnessOracle
import BinaryJoltQed.Verifier.Stages.Router.Cycles

/-!
# The protocol data of the router cycle Sum-check

The router cycle Sum-check (batch `router.cycles`) reads three things from earlier batches: the
cycle point $r_1$ of Spartan's outer Sum-check, the slot point $x \in \mathbb{F}_{2^{128}}^{17}$ of
the router slot Sum-check, and the five router folds that the router slot Sum-check left as
claims. It adds the cycle point $r_3$ of its own rounds and the 18 opening values at $x$ and
$r_3$.

The protocol's input and output statements are `Input` and `Output`. Between batches, the
interface record stores the statements (`docs/reader-path.md`).
`projectInput` reads the input from the record before this batch, and `updateOutput`
keeps that whole record and appends only the new cycle point and opening values.

## Main definitions

* `Input`, `Output`: the protocol's input and output statements.
* `EarlierRecord`, `projectInput`: the projection from any record before this batch to the input.
* `Addition`, `updateOutput`: the fields this batch adds and the updated record.
* `outputOfRecord`: the local output reconstructed with the slot point from the earlier record.
* `LinkPhase`, `LinkedInput`, `LinkedOutput`: the link phase of a configured batch and what it
  adds to the statement and the output.
* `protocolInput`, `protocolOutput`, `replayOutput`: the conversions between the executable
  verifier's data (`Verifier.Stages.Router.Cycles`) and the protocol's.

## Main statements

None. The statements are in `Statements.lean`.

## Implementation notes

No Lean definition of the interface records `Iface s` exists yet. `projectInput` and
`updateOutput` therefore take the record type as a parameter, and `EarlierRecord` names the three
fields that this batch reads. The slot point $x$ stays in the record of `router.slots`.
The configured batch also keeps the link data and any additional native and hosted cells
(`ConfiguredAddition` in `Configured.lean`).
-/

namespace BinaryJoltQed.Piop.Router.Cycles

open BinaryJoltQed.Verifier BinaryJoltQed.Verifier.Transcript
open BinaryJoltQed.Verifier.Stages.Router.Cycles (Values In Out)

/-- The input statement of the router cycle Sum-check for the admitted configuration `admitted`.
`crates/binary-jolt-verifier/src/stages/router/cycles/verify.rs::Inputs` -/
structure Input (admitted : Admitted) where
  /-- The cycle point $r_1 \in \mathbb{F}_{2^{128}}^t$ of Spartan's outer Sum-check, the cycle
  coordinates of its outer point. -/
  outerCyclePoint : Fin admitted.logT → F128
  /-- The slot point $x \in \mathbb{F}_{2^{128}}^{17}$ of the router slot Sum-check. -/
  slotPoint : Fin 17 → F128
  /-- The claimed router folds $\mathrm{Fold}_r(x)$, in member order Variant, Shift, Memory,
  Compare, Branch. -/
  folds : Fin 5 → F128

/-- The output statement of the router cycle Sum-check for the admitted configuration
`admitted`: the 18 opening values and the point they open at: the coordinates of $x$ that each value
reads, followed by $r_3$.
`crates/binary-jolt-verifier/src/stages/router/cycles/verify.rs::Output` -/
structure Output (admitted : Admitted) where
  /-- The slot point $x$, passed on unchanged from the input. -/
  slotPoint : Fin 17 → F128
  /-- The cycle point $r_3 \in \mathbb{F}_{2^{128}}^t$, the round challenges. -/
  cyclePoint : Fin admitted.logT → F128
  /-- The claimed opening values, in wire order. -/
  values : Values

/-- Where a record of type `Record`, the interface before this batch, holds what this batch
reads: a projection from the record to the input. -/
structure EarlierRecord (admitted : Admitted) (Record : Type) where
  /-- The cycle point $r_1$ of Spartan's outer Sum-check. -/
  outerCyclePoint : Record → Fin admitted.logT → F128
  /-- The slot point $x$ of the router slot Sum-check. -/
  slotPoint : Record → Fin 17 → F128
  /-- The five router fold claims of the router slot Sum-check, in member order. -/
  routerFolds : Record → Fin 5 → F128

-- CHECK: `Iface` is not defined in Lean yet, so the record type is a parameter here.
/-- The input of the router cycle Sum-check, read from any record before this batch through the
projection `view`. -/
def projectInput {admitted : Admitted} {Record : Type} (view : EarlierRecord admitted Record) :
    Record → Input admitted :=
  fun record => ⟨view.outerCyclePoint record, view.slotPoint record, view.routerFolds record⟩

/-- The new fields of the router cycle batch. The preceding batch already recorded $x$.
`crates/binary-jolt-verifier/src/stages/router/cycles/verify.rs::Output` -/
structure Addition (admitted : Admitted) where
  /-- The cycle point $r_3$ shared by all members. -/
  cyclePoint : Fin admitted.logT → F128
  /-- The 18 opening values in wire order. -/
  values : Values

/-- Keep the earlier record and append $r_3$ and the opening values. Every evaluation preserves
the earlier slot point (`ProtocolKeepsSlotPoint`), so later batches can read it there. -/
def updateOutput {admitted : Admitted} {Record : Type} (record : Record)
    (output : Output admitted) : Record × Addition admitted :=
  (record, ⟨output.cyclePoint, output.values⟩)

/-- Recover the local output from the slot point of `router.slots` and the new fields of
`router.cycles`. The same projection supplies $x$ to the input and to the output. -/
def outputOfRecord {admitted : Admitted} {Record : Type} (view : EarlierRecord admitted Record)
    (record : Record × Addition admitted) : Output admitted :=
  ⟨(projectInput view record.1).slotPoint, record.2.cyclePoint, record.2.values⟩

/-! ### The link phase of a configured batch -/

/-- The link challenges and the families that send targets before the cycle rounds. The verifier
draws the binary, port and straddle challenges in that order. With only M and Zicclsm enabled,
only occupied straddle families send targets.
`crates/binary-jolt-verifier/src/stages/router/cycles/verify.rs::draw_links` -/
structure LinkPhase where
  /-- The number of field elements in the vector of link challenges. -/
  draws : ℕ
  /-- Whether the binary field multiplication link is present. -/
  gf : Bool
  /-- Whether the carryless multiplication link is present. -/
  cl : Bool
  /-- The number of port flag families. -/
  portFlags : ℕ
  /-- The number of port classes. -/
  portClasses : ℕ
  /-- Whether the straddle load family is occupied. -/
  straddleLoad : Bool
  /-- Whether the straddle store family is occupied. -/
  straddleStore : Bool

/-- The number of targets sent on the wire, one per present link. The cycle gather takes its
residual from the preceding batch and sends no target.
`crates/binary-jolt-verifier/src/bitz/bridge/gather.rs::CycleGather::new` -/
def LinkPhase.targetCount (phase : LinkPhase) : ℕ :=
  phase.gf.toNat + phase.cl.toNat + phase.portFlags + phase.portClasses +
    phase.straddleLoad.toNat + phase.straddleStore.toNat

/-- The link targets in wire order. The present binary links (field then carryless) come first,
then the port flag families and classes in key order, then the occupied straddle families
(load then store).
`crates/binary-jolt-verifier/src/proof/router_cycle/stream.rs::CycleInputs::read` -/
abbrev LinkPhase.Targets (phase : LinkPhase) := Fin phase.targetCount → F128

/-- The statement after the link phase keeps the earlier statement, including any pending
gather claim, and adds the verifier's draws and the prover's link targets.
`crates/binary-jolt-verifier/src/proof/router_cycle/stream.rs::CycleInputs::read` -/
structure LinkedInput (Stmt : Type) (phase : LinkPhase) where
  /-- The statement read from the record before this batch. -/
  statement : Stmt
  /-- The link draws, in draw order. -/
  draws : Fin phase.draws → F128
  /-- The sent link targets in wire order. -/
  linkClaims : phase.Targets

/-- The output of a configured batch with a link phase. Beyond the base output it records what
later batches read: the link draws, the link input claims, and the native cells of type `Cells`
(the shared straddle cells, each occupied family's count and weight, the optional `Inc`, advice
and exit cells, and the family column claims at $r_3$).
`crates/binary-jolt-verifier/src/stages/router/cycles/verify.rs::Output` -/
structure LinkedOutput (admitted : Admitted) (phase : LinkPhase) (Cells : Type) where
  /-- The base output: $x$, $r_3$ and the 18 router values. -/
  output : Output admitted
  /-- The link draws. -/
  draws : Fin phase.draws → F128
  /-- The sent link targets in wire order. -/
  linkClaims : phase.Targets
  /-- The native cells beyond the 18 router values. -/
  cells : Cells

/-- The executable verifier's input as an input of the protocol: the same folds, slot point and
cycle point, read as functions. -/
def protocolInput (admitted : Admitted) (input : In admitted.logT) : Input admitted :=
  ⟨fun j => input.r₁[j], fun i => input.x[i], fun k => input.folds[k]⟩

/-- The executable verifier's output as an output of the protocol. -/
def protocolOutput (admitted : Admitted) (output : Out admitted.logT) : Output admitted :=
  ⟨fun i => output.x[i], fun j => output.r₃[j], output.values⟩

/-- An output of the protocol as an output of the executable verifier. -/
def replayOutput (admitted : Admitted) (output : Output admitted) : Out admitted.logT :=
  ⟨output.values, Vector.ofFn output.slotPoint, Vector.ofFn output.cyclePoint⟩

end BinaryJoltQed.Piop.Router.Cycles
