import BinaryJoltQed.Piop.Router.Cycles.Defs.Native
import BinaryJoltQed.Piop.Router.Cycles.Defs.ProtocolSpec

/-!
# The configured router cycle batch as a protocol

`configuredProtocol` is batch `router.cycles` on the configured oracles, for a native
configuration and occupancy (`NativeConfiguration`) and an independent list of hosted members.
When a link group is present, the link phase (`linkPhase`) comes first: the verifier draws one
vector of link challenges, and the prover sends the targets of all present links.
The batch core (`configuredCore`) then runs on the native members followed by the hosted members.
It uses one batching draw for all of them, the compressed rounds of degree five, the opening
values, and the terminal check. With the witness table alone, no link phase, the RV64I
configuration and no hosted member, it is the RV64I protocol `protocol` (`ConfiguredBaseIsProtocol`).

A link member's input claim $z_{\rm link}$ is the target of two sums: the trace-side sum,
which is the member's claim here, and the record-side sum, which a later batch checks. The
language after the link phase (`configuredCoreInputLanguage`) therefore requires both: the
members' sums and the record-side claims (`NativeConfiguration.pendingLinks`) at the same
$z_{\rm link}$. The core carries the record-side claims unchanged to its output language, apart
from the opening values. The configured batch also carries deferred residuals and claims about the
shared slot point: `configuredCarriedInputLanguage` and `configuredCarriedOutputLanguage` bind the
cycle coordinates of multilinear residuals to the actual $r_3$ of the output. For pointer
certificates, `restrictLinks` first fixes the record coordinates of a polynomial that can have
degree two in each cycle coordinate.

## Main definitions

* `linkPhaseSpec`, `configuredProtocolSpec`: the optional link phase and the shared batch core.
* `configuredRoundError`: the round-by-round error of each challenge.
* `NativeBatch.withHosted`, `NativeBatch.nativeOut`, `NativeBatch.firstRouter`: the native members
  followed by the hosted members, the native part of their output, and the first router.
* `configuredCore`, `linkPhase`, `configuredProtocol`: the batch core, the link phase, and the
  configured batch.
* `checkedCore`, `checkedProtocol`: the same with the epoch-1 output checks before the terminal
  check.
* `configuredCoreInputLanguage`, `configuredInputLanguage`, `configuredOutputLanguage`: the true
  claims after the link phase, before it, and after the batch.
* `configuredSlotPoint`, `configuredCyclePoint`: the shared points of an output.
* `ConfiguredAddition`, `ConfiguredOutputView`: the fields appended to the earlier record and
  their correspondence with the configured output.
* `updateConfiguredOutput`, `configuredOutputOfRecord`, `configuredRecordOutputLanguage`: the
  record update, the output it represents and its claims.
* `configuredCarriedInputLanguage`, `configuredCarriedOutputLanguage`: the languages with carried
  claims and deferred residuals.
* `ConfiguredResidual`, `restrictLinks`, `configuredPolynomialInputLanguage`,
  `configuredPolynomialOutputLanguage`: the residual polynomials before and after the link
  and cycle draws.
* `LinkPhaseSound`: round-by-round soundness of the link phase, which the family areas establish.

## Main statements

None. The statements are in `Statements.lean`.

## Implementation notes

The hosted members are a parameter. In Rust the members after the native ones are the port links
(`crates/binary-jolt-verifier/src/stages/router/cycles/ports.rs::PortLinks`), then the hosted
list, then the straddle links
(`crates/binary-jolt-verifier/src/stages/router/cycles/straddle.rs::StraddleDraws`)
(`crates/binary-jolt-verifier/src/verifier/lanes.rs::RouterSession::read_cycles`).
The parameter `hosted` is that whole list. `none` is the empty list, which keeps the RV64I protocol
definitionally a specialization.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Router.Cycles

open scoped ENNReal NNReal Interactive.Choreo.ProtocolNotation
open Interactive Interaction PFunctor FreeM Sumcheck CoreDefinitions Verifier.Transcript
open BinaryJoltQed.Protocol BinaryJoltQed.Verifier

/-! ### Messages, challenges and errors -/

/-- The link phase: the verifier draws the vector of link challenges, then the prover sends the
targets of all present links in wire order.
`crates/binary-jolt-verifier/src/proof/router_cycle/stream.rs::CycleInputs::read` -/
abbrev linkPhaseSpec (phase : LinkPhase) : OracleProtocolSpec :=
  OracleProtocolSpec.challenge (Fin phase.draws → F128)
    (OracleProtocolSpec.message phase.Targets fun _ => OracleProtocolSpec.done)

/-- The messages and challenges of the configured batch: the link phase when present, then the
batch core. -/
def configuredProtocolSpec (logCycles : ℕ) :
    Option LinkPhase → ℕ → Type → OracleProtocolSpec
  | none, count, Opening => configuredCoreSpec logCycles count Opening
  | some phase, count, Opening =>
    FreeM.append (linkPhaseSpec phase) fun _ => configuredCoreSpec logCycles count Opening

/-- The round-by-round error of each challenge of the configured batch: `linkError` for the link
draws, then the errors of the batch core. -/
def configuredRoundError (logCycles : ℕ) (linkError : ℝ≥0∞) :
    (phase : Option LinkPhase) → (count : ℕ) → (Opening : Type) →
      ChallengeNode oracleRoles (configuredProtocolSpec logCycles phase count Opening) → ℝ≥0∞
  | none, count, Opening => configuredCoreRoundError logCycles count Opening
  | some phase, count, Opening =>
    combineDraw (m := fun _ => ℝ≥0∞) oracleRoles (linkPhaseSpec phase)
      (fun _ => configuredCoreSpec logCycles count Opening) (fun _ => linkError) fun _ =>
        configuredCoreRoundError logCycles count Opening

/-- Uniform sampling of every challenge of the configured batch. -/
@[reducible] instance configuredUniformChallenges (logCycles : ℕ) :
    (phase : Option LinkPhase) → (count : ℕ) → (Opening : Type) →
      Choreo.HasUniformChallenges (configuredProtocolSpec logCycles phase count Opening)
  | none, _, _ =>
    @Choreo.HasUniformChallenges.append _ _ inferInstance fun _ =>
      @Choreo.HasUniformChallenges.append _ _ inferInstance fun _ => inferInstance
  | some _, _, _ =>
    @Choreo.HasUniformChallenges.append _ _ inferInstance fun _ =>
      @Choreo.HasUniformChallenges.append _ _ inferInstance fun _ =>
        @Choreo.HasUniformChallenges.append _ _ inferInstance fun _ => inferInstance

/-! ### The protocol -/

variable (admitted : Admitted)

/-- The native members followed by the hosted members `hosted`. The hosted members read the same
statement after the link phase, so they see the link draws and any pending claim of the record
before this batch. Their terminal evaluators also read the native openings and all hosted
openings. `none` is the empty list. -/
def NativeBatch.withHosted {oracles : ConfiguredOracles admitted} {Stmt : Type}
    {phase : Option LinkPhase} (native : NativeBatch admitted oracles Stmt phase) :
    Option native.Hosted →
      MemberBatch admitted oracles.bundle (LinkedStatement Stmt phase)
  | none => native.toMemberBatch
  | some hosted => native.toMemberBatch.append hosted

/-- The native part of an output of the members with the hosted members. -/
def NativeBatch.nativeOut {oracles : ConfiguredOracles admitted} {Stmt : Type}
    {phase : Option LinkPhase} (native : NativeBatch admitted oracles Stmt phase) :
    (hosted : Option native.Hosted) →
      (native.withHosted admitted hosted).Out → native.Out
  | none, output => output
  | some _, output => output.1

/-- The first router, member `0`, among the native members followed by the hosted members. -/
def NativeBatch.firstRouter {oracles : ConfiguredOracles admitted} {Stmt : Type}
    {phase : Option LinkPhase} (native : NativeBatch admitted oracles Stmt phase) :
    (hosted : Option native.Hosted) →
      Fin (native.withHosted admitted hosted).count
  | none => ⟨0, Nat.lt_of_lt_of_le (by decide) native.routers_le⟩
  | some hosted => Fin.castAdd hosted.count ⟨0, Nat.lt_of_lt_of_le (by decide) native.routers_le⟩

/-- **A batch core** at the statement it reads: the verifier draws one batching coefficient per
member, Sum-check runs for $t$ compressed rounds of degree five over the combined members, the
prover sends the opening values at the cycle point $r_3$, and the verifier checks the combined
terminal values. Every member fixes the same challenges, and the core reads $r_3$ and the oracle
data from member `lead`. Every oracle of `B` passes through unchanged.
`crates/binary-jolt-verifier/src/proof.rs::batch_geometry` -/
def configuredCore {B : OracleBundle} {Stmt : Type} (batch : MemberBatch admitted B Stmt)
    (lead : Fin batch.count) :
    Choreo.OracleScript Stmt B batch.Out B
      (configuredCoreSpec admitted.logT batch.count batch.Opening) Unit Unit :=
  protocol
    input statement
    run claim, oracles table : B ← fun _ =>
      Batching.combineClaims (B := B)
        (Stmt := fun k => (batch.member statement k).toSummand.Stmt admitted.logT)
        (independentGenerator (Fin batch.count) F128) Unit
        fun k => (batch.claim statement k, FixedCycleCoordinates.initial admitted)
    run (s, (β, fixed)), oracles tables ← fun _ =>
      (Summand.sumOf fun k => (batch.member statement k).toSummand).sumcheckWith ![0, 1]
        quinticCodec admitted.logT Unit claim
      using OracleMap.tuple fun _ => table
    prover sends opening : batch.Opening :=
      batch.openingAt statement (FixedCycleCoordinates.toPoint (fixed lead)) (tables lead)
    verifier checks "router cycles" :
      s = ∑ k, β k *
        batch.terminal statement (FixedCycleCoordinates.toPoint (fixed lead)) opening k
    output batch.output statement (FixedCycleCoordinates.toPoint (fixed lead)) opening,
      oracles (OracleMap.component _ lead).comp tables

/-- **The link phase** draws the binary, port and straddle challenges before the prover sends
any target. The prover sends one target per present link in `LinkPhase.Targets` order before
the batching draw. The gather's input is already in the earlier statement. The oracles pass
through unchanged.
`crates/binary-jolt-verifier/src/stages/router/cycles/verify.rs::draw_links`,
`crates/binary-jolt-verifier/src/proof/router_cycle/stream.rs::CycleInputs::read` -/
def linkPhase {oracles : ConfiguredOracles admitted} {Stmt : Type} (phase : LinkPhase)
    (native : NativeConfiguration admitted oracles Stmt (some phase)) :
    Choreo.OracleScript Stmt oracles.bundle (LinkedStatement Stmt (some phase)) oracles.bundle
      (linkPhaseSpec phase) Unit Unit :=
  protocol
    input statement, oracles table : oracles.bundle
    verifier sends challenge draws : Fin phase.draws → F128
    prover sends linkClaims : phase.Targets :=
      native.linkClaimsAt statement draws table
    output (LinkedInput.mk statement draws linkClaims : LinkedInput Stmt phase), oracles table

-- CHECK: hosting. The concrete hosted members are attached later (`Piop/Hosted`): the port links
-- (`crates/binary-jolt-verifier/src/stages/router/cycles/ports.rs::PortLinks`), the cycle gather
-- of the committed bridge (`bitz/bridge/gather.rs::CycleGather`, supplied by
-- `verifier/lanes.rs::RouterSession::read_cycles`), which reads the pending gather claim of
-- the record before this batch, and the straddle links
-- (`crates/binary-jolt-verifier/src/stages/router/cycles/straddle.rs::StraddleDraws`).
-- The committed bridge's column claims at $r_3$ follow the batch.
/-- **The configured router cycle batch** on the configured oracles, for the native
configuration `native` with link phase `phase`, and the hosted members `hosted`.
1. With a link phase, `linkPhase` runs.
2. The batch core runs on the native members followed by the hosted members
   (`configuredCore`, `NativeBatch.withHosted`).

`crates/binary-jolt-verifier/src/verifier/lanes.rs::RouterSession::read_cycles` -/
def configuredProtocol {oracles : ConfiguredOracles admitted} {Stmt : Type} :
    (phase : Option LinkPhase) → (native : NativeConfiguration admitted oracles Stmt phase) →
    (hosted : Option native.batch.Hosted) →
    Choreo.OracleScript Stmt oracles.bundle (native.batch.withHosted admitted hosted).Out
      oracles.bundle
      (configuredProtocolSpec admitted.logT phase (native.batch.withHosted admitted hosted).count
        (native.batch.withHosted admitted hosted).Opening) Unit Unit
  | none, native, hosted =>
    configuredCore admitted (native.batch.withHosted admitted hosted)
      (native.batch.firstRouter admitted hosted)
  | some phase, native, hosted =>
    protocol
      input statement
      run linked, oracles _linkedTable : oracles.bundle ← linkPhase admitted phase native
      run fun _ => configuredCore admitted (native.batch.withHosted admitted hosted)
        (native.batch.firstRouter admitted hosted) linked

/-- **A batch core with the epoch-1 output checks.** It is `configuredCore` with two checks
between the opening message and the terminal check, in Rust's order: the verifier rejects hosted
outputs that do not decode (`ProofShape`, when `fits` fails), then port links without their shared
cells (`StageClaimSumcheckFailed` for `router.cycles:ports`, when `members` fails).
`crates/binary-jolt-verifier/src/verifier/lanes.rs::RouterSession::cycle_batch`,
`crates/binary-jolt-verifier/src/stages/router/cycles/ports/members.rs::PortLinks::members` -/
def checkedCore {B : OracleBundle} {Stmt : Type} (batch : MemberBatch admitted B Stmt)
    (lead : Fin batch.count) (fits members : Bool) :
    Choreo.OracleScript Stmt B batch.Out B
      (configuredCoreSpec admitted.logT batch.count batch.Opening) Unit Unit :=
  protocol
    input statement
    run claim, oracles table : B ← fun _ =>
      Batching.combineClaims (B := B)
        (Stmt := fun k => (batch.member statement k).toSummand.Stmt admitted.logT)
        (independentGenerator (Fin batch.count) F128) Unit
        fun k => (batch.claim statement k, FixedCycleCoordinates.initial admitted)
    run (s, (β, fixed)), oracles tables ← fun _ =>
      (Summand.sumOf fun k => (batch.member statement k).toSummand).sumcheckWith ![0, 1]
        quinticCodec admitted.logT Unit claim
      using OracleMap.tuple fun _ => table
    prover sends opening : batch.Opening :=
      batch.openingAt statement (FixedCycleCoordinates.toPoint (fixed lead)) (tables lead)
    verifier checks "ProofShape: bigint coverage tail" : fits = true
    verifier checks "router.cycles:ports: a port link needs inc_link and Advice(r_3)" :
      members = true
    verifier checks "router cycles" :
      s = ∑ k, β k *
        batch.terminal statement (FixedCycleCoordinates.toPoint (fixed lead)) opening k
    output batch.output statement (FixedCycleCoordinates.toPoint (fixed lead)) opening,
      oracles (OracleMap.component _ lead).comp tables

/-- **The configured batch with the epoch-1 output checks**: `configuredProtocol` with
`checkedCore` as its core.
`crates/binary-jolt-verifier/src/verifier/lanes.rs::RouterSession::read_cycles` -/
def checkedProtocol {oracles : ConfiguredOracles admitted} {Stmt : Type} (fits members : Bool) :
    (phase : Option LinkPhase) → (native : NativeConfiguration admitted oracles Stmt phase) →
    (hosted : Option native.batch.Hosted) →
    Choreo.OracleScript Stmt oracles.bundle (native.batch.withHosted admitted hosted).Out
      oracles.bundle
      (configuredProtocolSpec admitted.logT phase (native.batch.withHosted admitted hosted).count
        (native.batch.withHosted admitted hosted).Opening) Unit Unit
  | none, native, hosted =>
    checkedCore admitted (native.batch.withHosted admitted hosted)
      (native.batch.firstRouter admitted hosted) fits members
  | some phase, native, hosted =>
    protocol
      input statement
      run linked, oracles _linkedTable : oracles.bundle ← linkPhase admitted phase native
      run fun _ => checkedCore admitted (native.batch.withHosted admitted hosted)
        (native.batch.firstRouter admitted hosted) fits members linked

/-! ### Languages -/

variable {admitted} {oracles : ConfiguredOracles admitted} {Stmt : Type}

/-- After the link phase each native and hosted member sums to its claim. The record-side
sums equal the same targets at the earlier slot point and the fresh link draws. -/
def configuredCoreInputLanguage {phase : Option LinkPhase}
    (native : NativeConfiguration admitted oracles Stmt phase)
    (hosted : Option native.batch.Hosted) :
    Set (LinkedStatement Stmt phase × oracles.bundle.Data) :=
  {claim | claim ∈ (native.batch.withHosted admitted hosted).inputLanguage ∧
    native.pendingLinks (native.view claim.1.statement).slotPoint claim.1.links claim.2}

/-- Without link draws the batch starts with the core claims. With a link phase the family
claims must hold and every draw must give true core claims for the honest targets. -/
def configuredInputLanguage :
    (phase : Option LinkPhase) → (native : NativeConfiguration admitted oracles Stmt phase) →
      Option native.batch.Hosted →
      Set (Stmt × oracles.bundle.Data)
  | none, native, hosted => configuredCoreInputLanguage native hosted
  | some phase, native, hosted =>
    {claim | native.familyHolds claim.1 claim.2 ∧ ∀ draws : Fin phase.draws → F128,
      ((LinkedInput.mk claim.1 draws (native.linkClaimsAt claim.1 draws claim.2) :
          LinkedInput Stmt phase), claim.2) ∈ configuredCoreInputLanguage native hosted}

/-- The shared slot point $x$ of an output of the configured batch. -/
def configuredSlotPoint {phase : Option LinkPhase}
    (native : NativeConfiguration admitted oracles Stmt phase)
    (hosted : Option native.batch.Hosted)
    (output : (native.batch.withHosted admitted hosted).Out) : Fin 17 → F128 :=
  native.batch.outputSlotPoint (native.batch.nativeOut admitted hosted output)

/-- The cycle point $r_3$ of an output of the configured batch. -/
def configuredCyclePoint {phase : Option LinkPhase}
    (native : NativeConfiguration admitted oracles Stmt phase)
    (hosted : Option native.batch.Hosted)
    (output : (native.batch.withHosted admitted hosted).Out) : Fin admitted.logT → F128 :=
  native.batch.outputCyclePoint (native.batch.nativeOut admitted hosted output)

/-- The openings are true and the record-side sums equal the sent targets at the output's
slot point and link draws. `NativeConfiguration.OutputContract` keeps the slot point, draws
and targets unchanged through the core. -/
def configuredOutputLanguage {phase : Option LinkPhase}
    (native : NativeConfiguration admitted oracles Stmt phase)
    (hosted : Option native.batch.Hosted) :
    Set ((native.batch.withHosted admitted hosted).Out × oracles.bundle.Data) :=
  {claim | claim ∈ (native.batch.withHosted admitted hosted).outputClaims ∧
    native.pendingLinks (configuredSlotPoint native hosted claim.1)
      (native.batch.outputLinks (native.batch.nativeOut admitted hosted claim.1)) claim.2}

/-! ### The configured interface record -/

/-- The fields the configured batch adds to the earlier record. The base fields are $r_3$ and
the 18 router openings. The remaining cells depend on the occupied families and hosted members.
`crates/binary-jolt-verifier/src/verifier/lanes.rs::RouterSession::read_cycles` -/
structure ConfiguredAddition (admitted : Admitted) (phase : Option LinkPhase)
    (NativeCells HostedCells : Type) extends Addition admitted where
  /-- The link draws and targets, empty without a link phase. -/
  links : LinkData phase
  /-- The native cells beyond the 18 router openings. -/
  nativeCells : NativeCells
  /-- The additional cells reported by the hosted members. -/
  hostedCells : HostedCells

section Record

variable {phase : Option LinkPhase} {native : NativeConfiguration admitted oracles Stmt phase}
  {hosted : Option native.batch.Hosted} {NativeCells HostedCells Record : Type}

/-- How to split a configured output into the earlier slot point and the new fields.
Each configuration chooses its output type. The equivalence lets the composer reconstruct
the output on every record, including records that an honest prover never produces. -/
structure ConfiguredOutputView (native : NativeConfiguration admitted oracles Stmt phase)
    (hosted : Option native.batch.Hosted) (NativeCells HostedCells : Type) where
  /-- The slot point and the new fields together determine the entire output and conversely. -/
  fields : (native.batch.withHosted admitted hosted).Out ≃
    ((Fin 17 → F128) × ConfiguredAddition admitted phase NativeCells HostedCells)
  /-- The earlier point is the slot point used by the record-side link claims. -/
  slotPoint : ∀ output, (fields output).1 = configuredSlotPoint native hosted output
  /-- The new cycle point is the one that binds the deferred residuals. -/
  cyclePoint : ∀ output, (fields output).2.cyclePoint = configuredCyclePoint native hosted output
  /-- The link draws and targets are those of the native output. -/
  links : ∀ output, (fields output).2.links =
    native.batch.outputLinks (native.batch.nativeOut admitted hosted output)

/-- Append the cycle point, router openings, link data and additional cells to the intact
earlier record. The slot point stays in the earlier record. -/
def updateConfiguredOutput (view : ConfiguredOutputView native hosted NativeCells HostedCells)
    (record : Record) (output : (native.batch.withHosted admitted hosted).Out) :
    Record × ConfiguredAddition admitted phase NativeCells HostedCells :=
  (record, (view.fields output).2)

/-- Recover the configured output using the slot point of the projected input statement.
The projection `project` reads that statement from the record before this batch. -/
def configuredOutputOfRecord (view : ConfiguredOutputView native hosted NativeCells HostedCells)
    (project : Record → Stmt)
    (record : Record × ConfiguredAddition admitted phase NativeCells HostedCells) :
    (native.batch.withHosted admitted hosted).Out :=
  view.fields.symm ((native.view (project record.1)).slotPoint, record.2)

/-- The configured output claims on the updated record, with the slot point read through
the same projection that supplies the input statement. -/
def configuredRecordOutputLanguage
    (view : ConfiguredOutputView native hosted NativeCells HostedCells) (project : Record → Stmt) :
    Set ((Record × ConfiguredAddition admitted phase NativeCells HostedCells) ×
      oracles.bundle.Data) :=
  {claim | (configuredOutputOfRecord view project claim.1, claim.2) ∈
    configuredOutputLanguage native hosted}

end Record

/-! ### Carried claims -/

/-- The input language of the configured batch with carried claims: the input claims are true,
the claim `carried` about $x$ and the oracle data holds, and every deferred residual of the family
`residual` vanishes at every cycle. Residual `i` at $x$ is a table on the cycles whose other
coordinates are bound to $x$ or stay free. -/
def configuredCarriedInputLanguage (phase : Option LinkPhase)
    (native : NativeConfiguration admitted oracles Stmt phase)
    (hosted : Option native.batch.Hosted)
    {ι : Type}
    (residual : ι → (Fin 17 → F128) → oracles.bundle.Data → Fin (2 ^ admitted.logT) → F128)
    (carried : (Fin 17 → F128) → oracles.bundle.Data → Prop) :
    Set (Stmt × oracles.bundle.Data) :=
  {claim | claim ∈ configuredInputLanguage phase native hosted ∧
    carried (native.view claim.1).slotPoint claim.2 ∧
    ∀ i j, residual i (native.view claim.1).slotPoint claim.2 j = 0}

/-- The output language of the configured batch with carried claims: the output claims are true,
the claim `carried` about the output's $x$ and the oracle data holds, and the multilinear
extension in the cycle coordinates of every deferred residual vanishes at the output's $r_3$. -/
def configuredCarriedOutputLanguage {phase : Option LinkPhase}
    (native : NativeConfiguration admitted oracles Stmt phase)
    (hosted : Option native.batch.Hosted)
    {ι : Type}
    (residual : ι → (Fin 17 → F128) → oracles.bundle.Data → Fin (2 ^ admitted.logT) → F128)
    (carried : (Fin 17 → F128) → oracles.bundle.Data → Prop) :
    Set ((native.batch.withHosted admitted hosted).Out × oracles.bundle.Data) :=
  {claim | claim ∈ configuredOutputLanguage native hosted ∧
    carried (configuredSlotPoint native hosted claim.1) claim.2 ∧
    ∀ i, EvalContext.mleAt (configuredCyclePoint native hosted claim.1)
      (residual i (configuredSlotPoint native hosted claim.1) claim.2) = 0}

/-! ### Polynomial residuals at the link and cycle points -/

/-- A deferred polynomial in the link draws and the cycle coordinates. A pointer residual
uses the positions of its family's record point $u$ in the link vector. Other link variables
have degree zero. Coefficients in variables that stay free can be separate family members.
`crates/binary-jolt-verifier/src/stages/router/cycles/straddle.rs::StraddleDraws::draw_groups` -/
abbrev ConfiguredResidual (phase : Option LinkPhase) (logCycles : ℕ) :=
  MvPolynomial (Fin (linkDrawCount phase) ⊕ Fin logCycles) F128

/-- Fix the record coordinates to the actual link draws before the cycle rounds. The result
is a polynomial in the cycle coordinates, even when it vanishes at every Boolean cycle.
`crates/binary-jolt-verifier/src/stages/reduce/ports/straddle.rs::StraddleReads::bind` -/
def restrictLinks {phase : Option LinkPhase} {logCycles : ℕ}
    (residual : ConfiguredResidual phase logCycles) (links : LinkData phase) :
    MvPolynomial (Fin logCycles) F128 :=
  MvPolynomial.bind₁ (Sum.elim (fun index => MvPolynomial.C (links.draws index))
    MvPolynomial.X) residual

/-- The input claims with deferred polynomials. At the earlier slot point each residual must
be the zero polynomial before the verifier draws either the link or the cycle coordinates. -/
def configuredPolynomialInputLanguage (phase : Option LinkPhase)
    (native : NativeConfiguration admitted oracles Stmt phase) (hosted : Option native.batch.Hosted)
    {ι : Type}
    (residual : ι → (Fin 17 → F128) → oracles.bundle.Data → ConfiguredResidual phase admitted.logT)
    (carried : (Fin 17 → F128) → oracles.bundle.Data → Prop) :
    Set (Stmt × oracles.bundle.Data) :=
  {claim | claim ∈ configuredInputLanguage phase native hosted ∧
    carried (native.view claim.1).slotPoint claim.2 ∧
    ∀ index, residual index (native.view claim.1).slotPoint claim.2 = 0}

/-- The output claims with deferred polynomials. Each polynomial restricted at the link
draws must vanish at the batch's own $r_3$. The claim about $x$ passes through unchanged.
`crates/binary-jolt-verifier/src/stages/link/pointer.rs::mirror_summand` -/
def configuredPolynomialOutputLanguage {phase : Option LinkPhase}
    (native : NativeConfiguration admitted oracles Stmt phase) (hosted : Option native.batch.Hosted)
    {ι : Type}
    (residual : ι → (Fin 17 → F128) → oracles.bundle.Data → ConfiguredResidual phase admitted.logT)
    (carried : (Fin 17 → F128) → oracles.bundle.Data → Prop) :
    Set ((native.batch.withHosted admitted hosted).Out × oracles.bundle.Data) :=
  {claim |
    let slotPoint := configuredSlotPoint native hosted claim.1
    let links := native.batch.outputLinks (native.batch.nativeOut admitted hosted claim.1)
    claim ∈ configuredOutputLanguage native hosted ∧ carried slotPoint claim.2 ∧
    ∀ index, MvPolynomial.eval (configuredCyclePoint native hosted claim.1)
      (restrictLinks (residual index slotPoint claim.2) links) = 0}

/-- **The link phase is round-by-round sound** with error `linkError` in ArkLib's definition.
For an input outside the configured language, at most a `linkError` fraction of the uniform
draws allow targets that satisfy all core claims. These include both link sums at the same
target and the same slot point. Without a link phase the input and core languages coincide. -/
def LinkPhaseSound (linkError : ℝ≥0∞) :
    (phase : Option LinkPhase) → (native : NativeConfiguration admitted oracles Stmt phase) →
      Option native.batch.Hosted → Prop
  | none, _, _ => True
  | some phase, native, hosted =>
    (Choreo.oracleVerifier (linkPhase admitted phase native)).rbrSoundness
      (configuredInputLanguage (some phase) native hosted)
      (configuredCoreInputLanguage native hosted)
      (fun _ => linkError)

end BinaryJoltQed.Piop.Router.Cycles
