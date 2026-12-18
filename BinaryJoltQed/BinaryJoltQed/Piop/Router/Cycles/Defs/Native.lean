import BinaryJoltQed.Piop.Router.Cycles.Defs.Summand

/-!
# The native configuration of the router cycle batch

Under a trace configuration with families and ports, batch `router.cycles` changes in two
independent ways (`docs/executable-layer/mask3-events.md`). Its native part depends on the
configuration and the occupied families. These determine the router formulas, the binary link
members that follow the routers, the extra wire cells and the initial link draws.
Its hosted members are a separate list (`Configured.lean`). This file describes the native part.

Every member reads the configured oracles (`ConfiguredOracles`): an oracle bundle whose data holds
the committed table with its family sheets and any auxiliary oracle, with a projection to the trace
table that the five base routers read. A `MemberBatch` is a list of members with their input
claims, the opening values the prover sends at the end, and each member's terminal value. A
`NativeBatch` is the member batch of the native part, which also exposes the slot point, the cycle
point and the link data of its output. A `NativeConfiguration` adds the statement read from the
record before this batch, the honest link input claims, the record-side link claims that a later
batch checks, and the family claims. The RV64I batch is `NativeConfiguration.base`: the witness
table alone, no link phase, and the five routers.

## Main definitions

* `ConfiguredOracles`, `ConfiguredOracles.base`: the oracles a configured batch reads, and the
  witness table alone.
* `routerMember`: router `k` read through the trace projection.
* `MemberData`, `MemberBatch`, `HostedBatch`: the members, claims and openings of a batch, with
  terminal evaluators that can also read the native openings when hosted.
* `MemberBatch.append`: the combined batch with one copy of each opening.
* `MemberBatch.inputLanguage`, `MemberBatch.TerminalAgrees`, `MemberBatch.HonestOpenings`: the true
  input claims, the terminal values read the members, and the honest opening values are true.
* `LinkData`, `LinkedStatement`: the link draws and link input claims, and the statement after a
  link phase that may be absent.
* `NativeBatch`, `NativeBatch.base`: the native members with the points of their output, and the
  five routers of the RV64I batch.
* `HonestLinkClaims`, `NativeConfiguration`, `NativeConfiguration.base`: a native batch with its
  statement, link phase and family claims, and the RV64I configuration.
* `NativeConfiguration.OutputContract`: the output keeps the slot point, the cycle point and the
  link data.

## Main statements

None. The statements are in `Statements.lean`.

## References

* `docs/executable-layer/mask3-events.md`.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Router.Cycles

open CPoly Sumcheck Interactive
open BinaryJoltQed.Protocol BinaryJoltQed.Verifier BinaryJoltQed.Verifier.Transcript
open BinaryJoltQed.Verifier.Stages.Router.Cycles (Values)

/-! ### Oracles and members -/

-- CHECK: the concrete bundle of the configured commitment and of the auxiliary oracle comes from
-- the oracle area (`docs/executable-layer/mask3-events.md`).
/-- The oracles that a configured router cycle batch reads: an oracle bundle, and the projection
from its data to the trace table (sheet zero) that the five base routers read. Under a
configuration with families, the data is the committed table with $t$ plus the logarithm of the
number of committed sheets as its cycle variables, together with the auxiliary oracle when
present. Every oracle passes through the batch unchanged for later batches.
`crates/binary-jolt-verifier/src/verifier/commitments.rs::commitment_geometry` -/
structure ConfiguredOracles (admitted : Admitted) where
  /-- The oracle bundle. -/
  bundle : OracleBundle
  /-- The trace table inside the oracle data. -/
  trace : bundle.Data → BitTable admitted

/-- The oracles of the RV64I batch: the witness table alone. -/
def ConfiguredOracles.base (admitted : Admitted) : ConfiguredOracles admitted where
  bundle := bitsOracle admitted
  trace := id

/-- Router `k` (`memberFactors`) at the router input `input`, read from the trace table of the
configured oracles. This is the RV64I formula. A configured batch may replace it, for example
to change the word weights of Memory under Zicclsm.
`crates/binary-jolt-verifier/src/public/routes.rs::RouterSlots::word_bits` -/
def routerMember {admitted : Admitted} (oracles : ConfiguredOracles admitted)
    (input : Input admitted) (k : Fin 5) : CycleMember admitted oracles.bundle :=
  (cycleProductMember admitted fun witness => memberFactors admitted input witness k).comap
    oracles.trace

/-- The data common to native and hosted members. The `count` members read the same statement
and oracle bundle `B`. Each has an input claim, and the prover sends their openings together
after the rounds. -/
structure MemberData (admitted : Admitted) (B : OracleBundle) (Stmt : Type) where
  /-- The number of members. -/
  count : ℕ
  /-- Member `k` at the statement. -/
  member : Stmt → Fin count → CycleMember admitted B
  /-- The input claim of member `k`. -/
  claim : Stmt → Fin count → F128
  /-- The type of the opening values that the prover sends after the rounds. -/
  Opening : Type
  /-- The true opening values at the statement and a cycle point. -/
  openingAt : Stmt → (Fin admitted.logT → F128) → B.Data → Opening
  /-- The type of the output statement. -/
  Out : Type
  /-- The output computed from the input statement, cycle point and reported openings. -/
  output : Stmt → (Fin admitted.logT → F128) → Opening → Out
  /-- The true output claims: the opening values are the true openings. -/
  outputClaims : Set (Out × B.Data)

/-- A batch whose terminal check reads its own opening message. -/
structure MemberBatch (admitted : Admitted) (B : OracleBundle) (Stmt : Type)
    extends MemberData admitted B Stmt where
  /-- The terminal value of member `k` from the opening values at a cycle point, including its
  factor $\mathrm{eq}(r_1, r_3)$ when it has one. -/
  terminal : Stmt → (Fin admitted.logT → F128) → Opening → Fin count → F128

/-- The hosted members of a batch with native opening type `NativeOpening`. Their own message
`Opening` contains only additional cells. For example, both straddle links read the same native
`RdPre`, and the load link also reads the native `Inc`.
`crates/binary-jolt-verifier/src/stages/router/cycles/straddle.rs::StraddleValues::members` -/
structure HostedBatch (admitted : Admitted) (B : OracleBundle) (Stmt NativeOpening : Type)
    extends MemberData admitted B Stmt where
  /-- Each hosted member reads the cycle point, the canonical native openings and all hosted
  openings, including cells shared with other members.
  `crates/binary-jolt-verifier/src/verifier/lanes.rs::RouterSession::read_cycles` -/
  terminal : Stmt → (Fin admitted.logT → F128) → NativeOpening → Opening → Fin count → F128

namespace MemberBatch

variable {admitted : Admitted} {B : OracleBundle} {Stmt : Type}

/-- The true input claims of a member batch: each member sums to its input claim over the $T$
cycles, in ArkLib's Sum-check language over $\{0, 1\}$. -/
def inputLanguage (batch : MemberBatch admitted B Stmt) : Set (Stmt × B.Data) :=
  {claim | ∀ k, ((batch.claim claim.1 k, FixedCycleCoordinates.initial admitted), claim.2) ∈
    (batch.member claim.1 k).toSummand.language ![0, 1] admitted.logT}

/-- The terminal values read the members: whenever the output claims are true, the terminal
value of each member at the cycle point is the member's polynomial there. -/
def TerminalAgrees (batch : MemberBatch admitted B Stmt) : Prop :=
  ∀ (statement : Stmt) (cyclePoint : Fin admitted.logT → F128) (opening : batch.Opening)
      (data : B.Data),
    (batch.output statement cyclePoint opening, data) ∈ batch.outputClaims →
    ∀ k, batch.terminal statement cyclePoint opening k =
      ((batch.member statement k).poly (FixedCycleCoordinates.initial admitted) data).eval
        cyclePoint

/-- The honest opening values make the output claims true, for every statement. The output claims
say only that the opening values are true. Claims carried with the statement, such as the
record-side link claims, are outside them (`configuredOutputLanguage`). -/
def HonestOpenings (batch : MemberBatch admitted B Stmt) : Prop :=
  ∀ (statement : Stmt) (cyclePoint : Fin admitted.logT → F128) (data : B.Data),
    (batch.output statement cyclePoint (batch.openingAt statement cyclePoint data), data) ∈
      batch.outputClaims

/-- The native members followed by the hosted members. The prover sends each opening once.
The combined `TerminalAgrees` compares both sets of terminal values with their polynomials
using this same pair of openings. -/
def append (native : MemberBatch admitted B Stmt)
    (hosted : HostedBatch admitted B Stmt native.Opening) : MemberBatch admitted B Stmt where
  count := native.count + hosted.count
  member statement := Fin.append (native.member statement) (hosted.member statement)
  claim statement := Fin.append (native.claim statement) (hosted.claim statement)
  Opening := native.Opening × hosted.Opening
  openingAt statement cyclePoint data :=
    (native.openingAt statement cyclePoint data, hosted.openingAt statement cyclePoint data)
  terminal statement cyclePoint opening :=
    Fin.append (native.terminal statement cyclePoint opening.1)
      (hosted.terminal statement cyclePoint opening.1 opening.2)
  Out := native.Out × hosted.Out
  output statement cyclePoint opening :=
    (native.output statement cyclePoint opening.1, hosted.output statement cyclePoint opening.2)
  outputClaims := {claim | (claim.1.1, claim.2) ∈ native.outputClaims ∧
    (claim.1.2, claim.2) ∈ hosted.outputClaims}

end MemberBatch

/-! ### The link phase -/

/-- The link draws and the link input claims $z_{\rm link}$, for a link phase that may be absent. -/
def LinkData : Option LinkPhase → Type
  | none => Unit
  | some phase => (Fin phase.draws → F128) × phase.Targets

/-- The number of link coordinates a deferred polynomial can use. -/
def linkDrawCount : Option LinkPhase → ℕ
  | none => 0
  | some phase => phase.draws

/-- The verifier's link draws alone. The prover's targets do not enter a record point. -/
def LinkData.draws : {phase : Option LinkPhase} → LinkData phase → Fin (linkDrawCount phase) → F128
  | none, _ => Fin.elim0
  | some _, links => links.1

/-- The statement after a link phase that may be absent: the statement `Stmt` read from the record
before this batch, with the link draws and link input claims when a link phase is present. -/
def LinkedStatement (Stmt : Type) : Option LinkPhase → Type
  | none => Stmt
  | some phase => LinkedInput Stmt phase

/-- The statement read from the record before this batch. -/
def LinkedStatement.statement {Stmt : Type} :
    {phase : Option LinkPhase} → LinkedStatement Stmt phase → Stmt
  | none, statement => statement
  | some _, linked => LinkedInput.statement linked

/-- The link draws and link input claims of a statement after the link phase. -/
def LinkedStatement.links {Stmt : Type} :
    {phase : Option LinkPhase} → LinkedStatement Stmt phase → LinkData phase
  | none, _ => ()
  | some _, linked => (LinkedInput.draws linked, LinkedInput.linkClaims linked)

/-- The honest targets of all present links in wire order, computed from the earlier statement,
the link draws and the oracle data `Data`. Without a link phase there are none. -/
def HonestLinkClaims (Stmt Data : Type) : Option LinkPhase → Type
  | none => Unit
  | some phase => Stmt → (Fin phase.draws → F128) → Data → phase.Targets

/-! ### The native batch -/

-- CHECK: the member formulas of the configured routers and of the link members come from the
-- family and port areas, which supply a `NativeBatch` for each configuration and occupancy.
/-- The native part of a configured router cycle batch on the configured oracles `oracles`, whose
members read the statement after the link phase `phase`. Members `0` to `4` are the routers
Variant, Shift, Memory, Compare and Branch, and the members after them are the present binary link
members (`link_gf`, then `link_cl`). The output exposes the shared slot point $x$, the cycle point
$r_3$ and the link data, which later batches and the carried claims read
(`NativeConfiguration.OutputContract`).

The configuration and the occupied families determine how the batch differs from RV64I.
* Variant adds $\sum_f w^{\rm count}_f\,\mathrm{StraddleCount}_f$ to its source for each
  occupied straddle family.
* With Zicclsm, Memory recomputes the word weights of `RamRead` and `RdPre` at $x_{9:11}$,
  even if the load family is empty. Only an occupied straddle load adds $w^M_2\,\mathrm{Inc}$.
  `crates/binary-jolt-verifier/src/public/routes.rs::RouterSlots::word_bits`
* Branch adds $\mathrm{Exit}$ to $\mathrm{Branch}\cdot\mathrm{SB}$ when the configuration has
  the AP extension.
* Each present binary link member has its own summand and input claim $z_{\rm link}$.
* The wire carries the optional cells (advice, straddle, `Inc`, exit and link cells).

`crates/binary-jolt-verifier/src/claims/router_cycle.rs::RouterCycleMemorySymbolic` and its
siblings, `crates/binary-jolt-verifier/src/stages/router/cycles/mod.rs::RouterCyclesBatchSumchecks` -/
structure NativeBatch (admitted : Admitted) (oracles : ConfiguredOracles admitted) (Stmt : Type)
    (phase : Option LinkPhase) extends
    MemberBatch admitted oracles.bundle (LinkedStatement Stmt phase) where
  /-- The five routers come first. -/
  routers_le : 5 ≤ count
  /-- The slot point $x$ of an output. -/
  outputSlotPoint : Out → Fin 17 → F128
  /-- The cycle point $r_3$ of an output. -/
  outputCyclePoint : Out → Fin admitted.logT → F128
  /-- The link draws and link input claims of an output. -/
  outputLinks : Out → LinkData phase

/-- The hosted members that can read this native batch's statement, oracles and openings. -/
abbrev NativeBatch.Hosted {admitted : Admitted} {oracles : ConfiguredOracles admitted}
    {Stmt : Type} {phase : Option LinkPhase} (native : NativeBatch admitted oracles Stmt phase) :=
  HostedBatch admitted oracles.bundle (LinkedStatement Stmt phase) native.Opening

/-- The five routers of the RV64I batch, with no link member: the members `routerMember` on the
witness table, the fold claims, the 18 opening values `openingsAt`, and the terminal values
$\mathrm{eq}(r_1, r_3)\,\mathrm{out}_k$ of `memberOutput`. -/
def NativeBatch.base (admitted : Admitted) :
    NativeBatch admitted (ConfiguredOracles.base admitted) (Input admitted) none where
  count := 5
  member (input : Input admitted) k := routerMember (ConfiguredOracles.base admitted) input k
  claim (input : Input admitted) k := input.folds k
  Opening := Values
  openingAt (input : Input admitted) cyclePoint (witness : BitTable admitted) :=
    openingsAt admitted input.slotPoint cyclePoint witness
  terminal (input : Input admitted) cyclePoint values k :=
    Protocol.eq input.outerCyclePoint cyclePoint * memberOutput input.slotPoint values k
  Out := Output admitted
  output (input : Input admitted) cyclePoint values := ⟨input.slotPoint, cyclePoint, values⟩
  outputClaims := {claim | claim.1.values =
    openingsAt admitted claim.1.slotPoint claim.1.cyclePoint claim.2}
  routers_le := le_rfl
  outputSlotPoint := Output.slotPoint
  outputCyclePoint := Output.cyclePoint
  outputLinks _ := ()

/-! ### The native configuration -/

/-- The native configuration and occupancy of batch `router.cycles` on the configured oracles
`oracles`, for the statement `Stmt` read from the record before this batch and the link phase
`phase` (`none` when no link group is present).

A link member reduces a family link to two sums at the same input claim $z_{\rm link}$:
the trace-side sum, which is the member's claim in this batch, and the record-side sum, which a
later batch checks with $z_{\rm link}$ as its target
(`crates/binary-jolt-verifier/src/stages/link/binary.rs::members` at `9780f8d31a`). This batch carries the
record-side equalities unchanged (`pendingLinks`). -/
structure NativeConfiguration (admitted : Admitted) (oracles : ConfiguredOracles admitted)
    (Stmt : Type) (phase : Option LinkPhase) where
  /-- The router input inside the statement. -/
  view : Stmt → Input admitted
  /-- The native batch. -/
  batch : NativeBatch admitted oracles Stmt phase
  /-- The honest link input claims. -/
  linkClaimsAt : HonestLinkClaims Stmt oracles.bundle.Data phase
  /-- Each record-side sum equals its sent target. The straddle address term uses the word
  point $x_{0:6}$ of the earlier slot point $x$, in addition to the fresh link draws.
  `crates/binary-jolt-verifier/src/stages/reduce/ports/straddle/members.rs::plan_link_table` at `9780f8d31a` -/
  pendingLinks : (Fin 17 → F128) → LinkData phase → oracles.bundle.Data → Prop
  /-- The family claims that the link phase reduces. Without that phase the core input
  language alone specifies the obligations. -/
  familyHolds : Stmt → oracles.bundle.Data → Prop

/-- The RV64I configuration: the witness table, the router input, no link phase, the five
routers, and no family claim. -/
def NativeConfiguration.base (admitted : Admitted) :
    NativeConfiguration admitted (ConfiguredOracles.base admitted) (Input admitted) none where
  view := id
  batch := NativeBatch.base admitted
  linkClaimsAt := ()
  pendingLinks _ _ _ := True
  familyHolds _ _ := True

/-- The output of the native batch keeps the shared points and the link data: at every statement,
cycle point and opening values, the output's slot point is the statement's $x$, its cycle point is
the cycle point, and its link data are the statement's. -/
def NativeConfiguration.OutputContract {admitted : Admitted} {oracles : ConfiguredOracles admitted}
    {Stmt : Type} {phase : Option LinkPhase}
    (native : NativeConfiguration admitted oracles Stmt phase) : Prop :=
  ∀ (statement : LinkedStatement Stmt phase) (cyclePoint : Fin admitted.logT → F128)
      (opening : native.batch.Opening),
    native.batch.outputSlotPoint (native.batch.output statement cyclePoint opening) =
        (native.view statement.statement).slotPoint ∧
      native.batch.outputCyclePoint (native.batch.output statement cyclePoint opening) =
        cyclePoint ∧
      native.batch.outputLinks (native.batch.output statement cyclePoint opening) =
        statement.links

end BinaryJoltQed.Piop.Router.Cycles
