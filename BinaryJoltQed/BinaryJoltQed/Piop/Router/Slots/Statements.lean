import BinaryJoltQed.Piop.Router.Slots.Defs.ConfiguredResiduals
import BinaryJoltQed.Piop.Router.Slots.Defs.Interface
import BinaryJoltQed.Piop.Router.Slots.Defs.Machine
import BinaryJoltQed.Piop.Router.Slots.Defs.Residuals
import BinaryJoltQed.Piop.Router.Slots.Defs.Transcript
import BinaryJoltQed.Protocol.Correspondence.SpartanOuter

/-!
# Statements about the router slots batch

This file states what the router slots batch (paper batch 2a) is proved to do. The proofs are in
`Proofs/`. The configured batch (`configuredProtocol`) hosts the gathers of the BitZ bridge in a
six-round prefix; with no gather it is the batch `protocol`, and the RV64I batch is `protocol` with
the base routing. The statements about `protocol` are therefore the statements about the RV64I
batch.

## Main definitions

The propositions below use the native and hosted protocols and the machine tables in
`Defs/`. Every security statement uses ArkLib's oracle reduction or verifier.

## Main results

* `RouterSlotsRefines`: every accepting replay of the executable verifier passes every check of
  `protocol`, with the same output.
* `RouterSlotsDecisionAgreement`: once the executable verifier has drawn its challenges, it
  accepts exactly when `protocol` does.
* `RouterSlotsComplete`: completeness with error zero, for every routing that satisfies the
  paper's identity and whose final check tests the summand.
* `RouterSlotsRoundByRoundSound`: round-by-round soundness with the ledger's errors, for the same
  routings.
* `RouterSlotsKnowledgeSound`: round-by-round knowledge soundness with the same errors.
* `RouterSlotsPathErrorLe`: the errors along any execution sum to at most $36/2^{128}$.
* `RoutingIdentity`: the paper's identity for batch 2a for the base routing, on every Boolean
  witness table.
* `SlotResidualAtPoint`: for the base routing, with every slot coordinate fixed, the summand is
  what the verifier's final check computes.
* `InputLanguageIffSpartanOuterOutput`: the input language is the output language of Spartan's
  outer Sum-check, read through `inputOfOuter`.
* `OutputLanguageIffOpenings`: the output language says that each fold is the machine model's
  opening of the router fold at its opening point.
* `RouterSlotsCarriesSlotResiduals`: a residual that is zero before the batch stays zero after
  it, restricted to the slot point, with the same errors.
* `RouterSlotsCarriesDeferredResiduals`: the same for the entry, output, protected-write and both
  position mirror residuals together.
* `DeferredResidualsDegreeLe`: those five residuals have degree at most two in each slot
  coordinate.
* `DeferredResidualsIffMachine`: each of the five is zero exactly when its machine constraint
  holds.
* `DeferredResidualsAtSlotPoint`: at a slot point $x$ they read $x[0:6]$, $x[6:9]$ and
  $x[9:12]$.
* `UpdateOutputKeepsRecord`: the record after the batch keeps the upstream record whole.
* `ConfiguredWithoutGathersEq`: with no gather, the configured batch, its errors and its languages
  are `protocol`, `routerSlotsRoundError`, `inputLanguage` and `outputLanguage`.
* `SlotsNativeSumsToClaim`, `SlotsNativeTermsAgree`: the native part `slotsNative` meets what the
  prefix needs of it.
* `ConfiguredComplete`, `ConfiguredRoundByRoundSound`, `ConfiguredKnowledgeSound`: completeness,
  round-by-round soundness and knowledge soundness of the configured batch, with any gathers of
  the shape that Rust requires.
* `ConfiguredPathErrorLe`: the errors along any execution of the configured batch sum to at most
  $36/2^{128}$.
* `CanonicalRoutesRealizeWitness`, `ConfiguredRoutingIdentity`, `ConfiguredLanguagesIffTables`:
  the configured tensor describes the routed witness, and the two languages read its tables.
* `ConfiguredCarriesResiduals`, `ConfiguredCarriesMemoryChecks`: the shared slot challenges
  restrict the deferred checks on the same tables as the configured routing.
* `MachineResidualDegreeLe`, `MachineResidualsIffChecks`: the degree bound and machine meaning
  of the residuals from the configured tables.
* `MachineResidualsEqMemory`, `ConfiguredResidualDegreeLe`, `ConfiguredResidualsIffMachine`,
  `ConfiguredMemoryResidualsAtSlotPoint`: transfer to the memory read batch.
* `ConfiguredInputIffCoverage`, `ConfiguredOutputIffCycleClaims`, `EmptyInterfaceAgrees`:
  the maps between the coverage, slot and cycle claims.
* `PrefixOutputIffHonestClaims` and `PrefixedCompleteWithExit`: the native exit value is
  the sum of the continuation in an honest execution.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Router.Slots

open scoped ENNReal
open Interactive Interaction OracleComp Sumcheck
open BinaryJoltQed.Protocol (Router EvalContext)
open BinaryJoltQed.Verifier BinaryJoltQed.Verifier.Transcript BinaryJoltQed.Verifier.Stages
open BinaryJoltQed.Verifier.Sumcheck (rounds)

/-! ## Refinement of the executable verifier -/

/-- **The executable verifier refines `protocol`** with the base routing (`NativeRouting.base`), the
routing that the executable verifier models. Suppose that replaying
`Verifier.Stages.Router.Slots.run admitted input message` on the challenge list `challenges`
accepts with draws `draws`, output `output` and leftover challenges `unusedChallenges`. Then for
every attached witness table `bits`, the interactive verifier on the same message and draws
(`routerSlotsTranscript`), from the same input (`protocolInput`), passes every check, outputs the
same draws, slot point and folds (`protocolOutput`), and leaves the table unchanged. The one
premise is the accepting replay. The leftover challenges belong to later stages. -/
def RouterSlotsRefines : Prop :=
  ∀ (admitted : Admitted) (input : Verifier.Stages.Router.Slots.In admitted.logT)
      (message : Verifier.Stages.Router.Slots.Msg) (challenges : List F128)
      (draws : Verifier.Stages.Router.Slots.Draws) (output : Verifier.Stages.Router.Slots.Out)
      (bits : BitTable admitted) (unusedChallenges : List F128),
    (Verifier.Stages.Router.Slots.run admitted input message).runReplay challenges =
      .ok ((draws, output), unusedChallenges) →
    let evaluation :=
      («protocol» admitted (NativeRouting.base admitted) (protocolInput admitted input)).eval bits
        (routerSlotsTranscript message draws)
    (∀ check ∈ evaluation.1, check.holds = true) ∧
      evaluation.2.1 = protocolOutput admitted input draws output ∧ evaluation.2.2 = bits

/-- **The executable verifier and `protocol` make the same decision**, with the base routing.
Replay
`Verifier.Stages.Router.Slots.run admitted input message` on the challenge list `challenges`.
Suppose that its draws succeed in turn: $c_A$, $c_B$, the batching coefficient $\beta$, and the 17
Sum-check rounds from $\beta$ times the input claim, ending with the claim `finalClaim` and the
round challenges. Then for every attached witness table `bits`, the replay accepts exactly when
every check of the interactive verifier on the same message and draws passes. On acceptance it
returns the draws, the protocol's output (`replayOutput`) and the leftover challenges
`unusedChallenges`. Otherwise it rejects with the final-check mismatch `outputMismatch 3`.

The premises exclude only the rejections that the protocol cannot express: a grinding nonce of the
wrong shape, or a draw that the challenge list cannot supply. Replay does not check the proof of
work. None of the premises mentions the final check
$e = \beta \sum_r W_r(x) \mathrm{Fold}_r$, so the statement covers both acceptance and rejection
at that check. -/
def RouterSlotsDecisionAgreement : Prop :=
  ∀ (admitted : Admitted) (input : Verifier.Stages.Router.Slots.In admitted.logT)
      (message : Verifier.Stages.Router.Slots.Msg) (bits : BitTable admitted)
      (draws : Verifier.Stages.Router.Slots.Draws)
      (finalClaim : F128)
      (challenges afterLaneA afterLaneB afterCoefficient unusedChallenges : List F128),
    (challenge (ε := StageError)).runReplay challenges = .ok (draws.laneA, afterLaneA) →
    (challenge (ε := StageError)).runReplay afterLaneA = .ok (draws.laneB, afterLaneB) →
    (challenge (ε := StageError)).runReplay afterLaneB = .ok (draws.β, afterCoefficient) →
    (rounds (ε := StageError) Verifier.Stages.Router.Slots.rounds17 2
        (draws.β * Verifier.Stages.Router.Slots.inputClaim draws.laneA draws.laneB
          (Verifier.Stages.Router.Slots.rowPoint input) input.values)
        message.rounds message.nonces).runReplay afterCoefficient =
      .ok ((finalClaim, draws.rounds), unusedChallenges) →
    let evaluation :=
      («protocol» admitted (NativeRouting.base admitted) (protocolInput admitted input)).eval bits
        (routerSlotsTranscript message draws)
    (Verifier.Stages.Router.Slots.run admitted input message).runReplay challenges =
      if evaluation.1.all (fun check => check.holds) then
        .ok ((draws, replayOutput evaluation.2.1), unusedChallenges)
      else .error (.stage (.outputMismatch 3))

/-! ## Completeness and soundness -/

/-- **Completeness of the router slots batch**, with error zero for every challenge oracle, for
every routing `routing` that satisfies the paper's identity (`NativeRouting.SumsToClaim`) and
whose final check tests the summand (`NativeRouting.FinalValueMatches`). From an input whose three
claimed values are the true lane factor values at the outer point (`inputLanguage`), the honest
prover, which sends the true round polynomials and the true router folds
(`NativeRouting.foldsAt`), makes the verifier accept, and the five folds it sends are the true
router folds at the slot point (`outputLanguage`). The batch samples no prime, so the error is
zero. The auxiliary witness is empty (`Unit`): the witness table is attached as oracle data.
`RoutingIdentity` and `SlotResidualAtPoint` give both premises for the base routing. -/
def RouterSlotsComplete : Prop :=
  ∀ (admitted : Admitted) (routing : NativeRouting admitted (bitsOracle admitted)),
    routing.SumsToClaim → routing.FinalValueMatches →
    ∀ oracle : StatefulOracle unifSpec (challengeSpec oracleRoles routerSlotsProtocolSpec),
      (Choreo.oracleReduction («protocol» admitted routing)).completeness oracle
        {claim | claim.1 ∈ inputLanguage routing} {claim | claim.1 ∈ outputLanguage routing} 0

/-- **Round-by-round soundness of the router slots batch.** For every admitted configuration and
every routing that satisfies `NativeRouting.SumsToClaim` and `NativeRouting.FinalValueMatches`,
the verifier of `protocol` with uniform challenges is round-by-round sound from `inputLanguage` (the
three claimed values are the true lane factor values at the outer point) to `outputLanguage` (the
five folds are the true router folds at the slot point), with the error of each challenge given by
`routerSlotsRoundError`: for $q = 2^{128}$, $1/q$ for the lane coefficients, $1/q$ for the
batching coefficient and $2/q$ for each of the 17 Sum-check challenges. Informally: if some claimed
value is false, the verifier accepts with five true folds only if some challenge is bad, and each
challenge is bad with probability at most its error. Acceptance alone does not make the folds true:
a later batch checks them. -/
def RouterSlotsRoundByRoundSound : Prop :=
  ∀ (admitted : Admitted) (routing : NativeRouting admitted (bitsOracle admitted)),
    routing.SumsToClaim → routing.FinalValueMatches →
    (Choreo.oracleVerifier («protocol» admitted routing)).rbrSoundness
      (inputLanguage routing) (outputLanguage routing)
      routerSlotsRoundError

/-- **Round-by-round knowledge soundness of the router slots batch**, for the same routings and
with the same uniform challenges and errors (`routerSlotsRoundError`) as
`RouterSlotsRoundByRoundSound`. The input and output relations are the two languages with an
empty auxiliary witness (`Unit`): the witness table is attached to every claim as oracle data, so
there is nothing left to extract. This is therefore no stronger than
`RouterSlotsRoundByRoundSound`. It does not say that a witness can be extracted
from a commitment to the table. -/
def RouterSlotsKnowledgeSound : Prop :=
  ∀ (admitted : Admitted) (routing : NativeRouting admitted (bitsOracle admitted)),
    routing.SumsToClaim → routing.FinalValueMatches →
    (Choreo.oracleVerifier («protocol» admitted routing)).rbrKnowledgeSoundness
      (fun input (_ : Unit) => input ∈ inputLanguage routing)
      (fun _ _ output (_ : Unit) => output ∈ outputLanguage routing)
      routerSlotsRoundError

/-- **The ledger's error for the router slots batch.** Along any execution path of `protocol`, the
errors of the challenges sum to at most $(1 + 1 + 17 \cdot 2)/2^{128} = 36/2^{128}$
(`docs/arklib-model/ledger.md`, row `router/slots`), whatever messages an adaptive prover
sends. -/
def RouterSlotsPathErrorLe : Prop :=
  ∀ path : PFunctor.FreeM.Path routerSlotsProtocolSpec,
    ∑ node ∈ challengeNodesOn oracleRoles routerSlotsProtocolSpec path,
        routerSlotsRoundError node
      ≤ 36 / (2 : ℝ≥0∞) ^ 128

/-! ## The identity and the meaning of the languages -/

-- CHECK: the identity needs that every router's idle slots carry the factor `Idle_r`, that the
-- route sum over the source and selector slots gives each routed input once, and that
-- `∑ j, eq(r₁, j) = 1`. The executable layer's `run_sound` reaches the same identity only through
-- `EvalContext`; this statement is the table form that completeness needs.
/-- **The paper's identity for batch 2a**, for the base routing. For every witness table and every
lane coefficients $(c_A, c_B)$, if the three claimed values are the true lane factor values at the
outer point $(\rho_1, r_1)$, then
$$c_A v_A + c_B v_B + v_C + \theta^4 \mathrm{eq}(\rho_1, 1)
  = \sum_{u \in \{0,1\}^{17}} \sum_r W_r(u) \, \mathrm{Fold}_r(u)$$
(`NativeRouting.SumsToClaim`). This is the identity that makes the honest prover's first claim
true. It holds for every Boolean witness table, with no one-hot assumption on its chunks: each
factor value is a sum over routes of a route weight times a source entry times a selector entry,
and rearranging these weighted source-selector products, router by router, gives the sum of
$W_r(u) \, \mathrm{Fold}_r(u)$ over the cube. The routed witness also adds the constant one on the
control column (`Protocol.Tables.routedWitness`), which no router supplies, and that correction
contributes the term $\theta^4 \mathrm{eq}(\rho_1, 1)$.
`crates/binary-jolt-verifier/src/stages/router/slots/lane.rs::derive_input_term` -/
def RoutingIdentity : Prop :=
  ∀ admitted : Admitted, (NativeRouting.base admitted).SumsToClaim

-- CHECK: this needs `routeWeight` to be multilinear in the slot point and each router's source
-- and selector slots to be disjoint, so that `foldValue` is multilinear too.
/-- **The final check tests the summand**, for the base routing. With every slot coordinate fixed,
`slotResidual` is the constant $\beta \sum_r W_r(x) \mathrm{Fold}_r(x)$, where $W_r(x)$ is the
route weight that the verifier computes in closed form and $\mathrm{Fold}_r(x)$ the true router
fold (`NativeRouting.FinalValueMatches`). Both factors are multilinear in the slot coordinates, so
their values at $x$ are those of the multilinear extensions of their values on the cube, which
`slotResidual` uses. -/
def SlotResidualAtPoint : Prop :=
  ∀ admitted : Admitted, (NativeRouting.base admitted).FinalValueMatches

/-- **The input language is the output language of Spartan's outer Sum-check.** For every output
`outer` of `SpartanOuter.spartanOuter` and every witness table, the three values are the true
factor values at the outer point exactly when the input read from it (`inputOfOuter`) lies in
`inputLanguage` of the base routing. -/
def InputLanguageIffSpartanOuterOutput : Prop :=
  ∀ (admitted : Admitted)
      (outer : SpartanOuter.FixedCoordinates admitted 0 × F128 × F128 × F128)
      (bits : BitTable admitted),
    (outer, bits) ∈ SpartanOuter.outputLanguage admitted ↔
      (inputOfOuter admitted outer, bits) ∈ inputLanguage (NativeRouting.base admitted)

/-- **The output language in the machine model**, for the base routing. Let `context` take its
public data from `admitted` (`EvalContext.PublicAgrees`) and have the cycle point $r_1$ of the
output. Then the output lies in `outputLanguage` exactly when each fold is the machine model's
value of the opening `foldId r` (`Protocol.openingValue`): the multilinear extension of the router
fold table (`VirtualPolynomial.table`, `routerFold r`) at the source slots of the slot point
followed by its selector slots. This is the opening that
`Verifier.Stages.Router.Slots.run_sound` hands on, at
`Verifier.Stages.Router.Slots.foldPoint`. The router folds are virtual: a later batch, the router
cycles batch, reduces them to claims about the witness table. -/
def OutputLanguageIffOpenings : Prop :=
  ∀ (admitted : Admitted) (context : EvalContext F128) (hPublic : context.PublicAgrees admitted)
      (output : Output admitted) (bits : BitTable admitted),
    context.r₁ = (fun cycle => output.input.cyclePoint (Fin.cast hPublic.logT cycle)) →
    ((output, bits) ∈ outputLanguage (NativeRouting.base admitted) ↔
      ∀ router : Router, output.claims.folds router =
        Protocol.openingValue context
          (fun cycle => fieldTable bits (Fin.cast (congrArg (2 ^ ·) hPublic.logT) cycle))
          (Fin.append (fun i => output.claims.slotPoint (router.toLane.sourceSlot i))
            (fun i => output.claims.slotPoint (router.toLane.selectSlot i)))
          (Verifier.Stages.Router.Slots.foldId router))

/-! ## Deferred residuals -/

/-- **The batch carries a deferred residual.** Some residuals of later checks are polynomials in
the slot coordinates and further coordinates, computed from the witness table, with degree at most
two in each slot coordinate (`docs/arklib-model/obligations.md`). For every such residual and every
routing that satisfies `NativeRouting.SumsToClaim` and `NativeRouting.FinalValueMatches`, the
verifier of `protocol` is round-by-round sound from `inputLanguage` together with "the residual is
the zero polynomial" to `outputLanguage` together with "the residual with the slot coordinates
fixed to the slot point is the zero polynomial", with the same errors `routerSlotsRoundError`. A
slot challenge makes a nonzero restricted residual vanish with probability at most $2/q$, the
error that the round already charges: the round fails only if both claims become true, so the
errors combine by maximum, not by sum, and the ledger is unchanged.
`RouterSlotsCarriesDeferredResiduals` is this statement for the five concrete residuals. -/
def RouterSlotsCarriesSlotResiduals : Prop :=
  ∀ (admitted : Admitted) (routing : NativeRouting admitted (bitsOracle admitted)),
    routing.SumsToClaim → routing.FinalValueMatches →
    ∀ (m : ℕ) (residual : BitTable admitted → MvPolynomial (Fin slotCount ⊕ Fin m) F128),
      (∀ bits slot, (residual bits).degreeOf (Sum.inl slot) ≤ 2) →
      (Choreo.oracleVerifier («protocol» admitted routing)).rbrSoundness
        {claim | claim ∈ inputLanguage routing ∧ residual claim.2 = 0}
        {claim | claim ∈ outputLanguage routing ∧
          restrictSlots (residual claim.2) claim.1.claims.slotPoint = 0}
        routerSlotsRoundError

/-- **The batch carries the five concrete residuals.** For every routing that satisfies
`NativeRouting.SumsToClaim` and `NativeRouting.FinalValueMatches`, the verifier of `protocol` is
round-by-round sound from `inputLanguage` together with "the entry, output, protected-write and
both position mirror residuals are zero" (`DeferredResidualsVanish`) to `outputLanguage` together
with "all five are zero with the slot coordinates fixed to the slot point $x$"
(`DeferredResidualsVanishAt`), with the unchanged errors `routerSlotsRoundError`. As in
`RouterSlotsCarriesSlotResiduals`, the errors combine by maximum: the residuals have degree at
most two in each slot coordinate (`DeferredResidualsDegreeLe`), the same bound as the round
polynomial, so each slot challenge is still charged $2/q$. -/
def RouterSlotsCarriesDeferredResiduals : Prop :=
  ∀ (admitted : Admitted) (routing : NativeRouting admitted (bitsOracle admitted)),
    routing.SumsToClaim → routing.FinalValueMatches →
    (Choreo.oracleVerifier («protocol» admitted routing)).rbrSoundness
      {claim | claim ∈ inputLanguage routing ∧ DeferredResidualsVanish admitted claim.2}
      {claim | claim ∈ outputLanguage routing ∧
        DeferredResidualsVanishAt admitted claim.2 claim.1.claims.slotPoint}
      routerSlotsRoundError

/-- **The five residuals have degree at most two in each slot coordinate.** The entry, output and
protected-write residuals are multilinear. The position mirror residuals multiply the mirror of a
restored vector by the vector itself (`OneHotMirror.degreeOf_batchedResidual_right_le`). -/
def DeferredResidualsDegreeLe : Prop :=
  ∀ (admitted : Admitted) (bits : BitTable admitted) (slot : Fin slotCount),
    (entryResidual admitted bits).degreeOf (Sum.inl slot) ≤ 2 ∧
      (outputResidual admitted bits).degreeOf (Sum.inl slot) ≤ 2 ∧
      (protectedWriteResidual admitted bits).degreeOf (Sum.inl slot) ≤ 2 ∧
      ∀ d, (posMirrorResidual admitted bits d).degreeOf (Sum.inl slot) ≤ 2

/-- **The five residuals in the machine model.** For every witness table:
* the entry residual is zero exactly when the PC fetched at cycle zero is the entry point
  (`Protocol.EntryPc`);
* the output residual is zero exactly when the final RAM agrees with the public I/O words on the
  I/O region (`Protocol.OutputsAgree`);
* the protected-write residual is zero exactly when no store writes a nonzero increment to a
  protected word (`Protocol.ProtectedStoresKeep`, with the admitted protected words);
* the mirror residual of $\mathrm{Pos}_d$ is zero exactly when the chunk $\mathrm{Pos}_d$ of
  every cycle is one-hot (`OneHotMirror.indicator`), its entry of `Protocol.ChunksOneHot`. -/
def DeferredResidualsIffMachine : Prop :=
  ∀ (admitted : Admitted) (bits : BitTable admitted),
    (entryResidual admitted bits = 0 ↔
        Protocol.EntryPc admitted.widths (fieldTable bits) admitted.pub) ∧
      (outputResidual admitted bits = 0 ↔
        Protocol.OutputsAgree admitted.widths (fieldTable bits) admitted.pub) ∧
      (protectedWriteResidual admitted bits = 0 ↔
        Protocol.ProtectedStoresKeep admitted.widths (fieldTable bits) admitted.pub
          admitted.protectedWords) ∧
      ∀ d, (posMirrorResidual admitted bits d = 0 ↔
        ∀ cycle, ∃ digit, Protocol.mirrorFamily admitted.widths (fieldTable bits)
          (posChunk admitted.widths d) cycle = OneHotMirror.indicator digit)

/-- **Where the five residuals sit in the slot point.** Fix the slot coordinates to $x$ and the
further coordinates to $z$. The entry, output and protected-write residuals read only
$p = x[0:6]$: their values are the multilinear extensions of their tables at $(p, z)$
(`tableValue`). The mirror residual of $\mathrm{Pos}_d$ reads only $x[6:9]$ for $d = 0$ and
$x[9:12]$ for $d = 1$ (`posSlot`): its value is the batched mirror residual at the cycle point $z$
and those digit coordinates. -/
def DeferredResidualsAtSlotPoint : Prop :=
  ∀ (admitted : Admitted) (bits : BitTable admitted) (x : Fin slotCount → F128),
    (∀ z, MvPolynomial.eval z (restrictSlots (entryResidual admitted bits) x) =
        tableValue (entryTable admitted bits) (fun h => x (bitSlot h)) z) ∧
      (∀ z, MvPolynomial.eval z (restrictSlots (outputResidual admitted bits) x) =
        tableValue (outputTable admitted bits) (fun h => x (bitSlot h)) z) ∧
      (∀ z, MvPolynomial.eval z (restrictSlots (protectedWriteResidual admitted bits) x) =
        tableValue (protectedWriteTable admitted bits) (fun h => x (bitSlot h)) z) ∧
      ∀ d z, MvPolynomial.eval z (restrictSlots (posMirrorResidual admitted bits d) x) =
        MvPolynomial.eval
          (Sum.elim z fun h => x (posSlot d (Fin.cast (posChunk_width admitted.widths d) h)))
          (OneHotMirror.batchedResidual
            (Protocol.mirrorFamily admitted.widths (fieldTable bits) (posChunk admitted.widths d)))

/-! ## The record after the batch -/

/-- **The batch keeps the upstream record.** `updateOutput` returns the upstream record unchanged,
so every upstream claim that this batch does not consume is still there, paired with the batch's
output. -/
def UpdateOutputKeepsRecord : Prop :=
  ∀ (admitted : Admitted) (Record : Type) (record : Record) (output : Output admitted),
    (updateOutput record output).1 = record ∧ (updateOutput record output).2 = output

/-! ## The configured batch with hosted gathers -/

/-- **With no gather, the configured batch is `protocol`.** For every routing, the configured batch
with the empty gather list is `protocol`, and its errors and languages are
`routerSlotsRoundError`, `inputLanguage` and `outputLanguage`. The RV64I batch is the case of the
base routing (`NativeRouting.base`), so every statement above about `protocol` is a statement about
the configured batch with no gather. -/
def ConfiguredWithoutGathersEq : Prop :=
  ∀ (admitted : Admitted) (bundle : OracleBundle) (routing : NativeRouting admitted bundle),
    configuredProtocol admitted routing [] Hosted.noMembers = «protocol» admitted routing ∧
      configuredRoundError [] = routerSlotsRoundError ∧
      configuredInputLanguage routing [] Hosted.noMembers = inputLanguage routing ∧
      configuredOutputLanguage routing [] Hosted.noMembers = outputLanguage routing

/-- **The native claim is the sum of the native summand.** For every routing that satisfies the
paper's identity (`NativeRouting.SumsToClaim`) and whose final check tests the summand
(`NativeRouting.FinalValueMatches`), every true input of batch 1 (`inputLanguage`) and every lane
coefficients $c$, the native claim $c_A v_A + c_B v_B + v_C + \theta^4 \mathrm{eq}(\rho_1, 1)$ is
the sum of the native summand `nativePolynomial` over the 17-dimensional cube. This is the native
half of the prefix's input language (`Hosted.hostInputLanguage`). -/
def SlotsNativeSumsToClaim : Prop :=
  ∀ (domain : TraceDomain) (bundle : OracleBundle) (routing : NativeRouting domain bundle),
    routing.SumsToClaim → routing.FinalValueMatches →
    ∀ (input : Input domain) (data : bundle.Data) (laneCoefficients : Fin 2 → F128),
      (input, data) ∈ inputLanguage routing →
      slotClaim input laneCoefficients =
        Hosted.cubeSum (nativePolynomial routing input laneCoefficients data)

/-- **The native term is the native summand.** For every routing whose final check tests the
summand (`NativeRouting.FinalValueMatches`), the native part `slotsNative` satisfies
`Hosted.NativeTermsAgree`: at every slot point, the term $\sum_r W_r(x) \, \mathrm{Fold}_r$ with
the true folds is the native summand at that point. The prefix's completeness and soundness
assume this of the native part. -/
def SlotsNativeTermsAgree : Prop :=
  ∀ (domain : TraceDomain) (bundle : OracleBundle) (routing : NativeRouting domain bundle),
    routing.FinalValueMatches →
    ∀ (input : Input domain) (laneCoefficients : Fin 2 → F128),
      Hosted.NativeTermsAgree (slotsNative routing input laneCoefficients)

/-- **Completeness of the configured batch**, ArkLib's completeness with error zero for every
challenge oracle, for every routing that satisfies `NativeRouting.SumsToClaim` and
`NativeRouting.FinalValueMatches` and every gather list of the shape that Rust requires
(`GatherShape`: six rounds of degree two). From a true input (`configuredInputLanguage`: the three
claimed values are the true lane factor values and each gather value is the sum of its gather),
the honest prover makes the verifier accept, and the output is true
(`configuredOutputLanguage`: the five folds are the true router folds at the slot point, and the
residual of the pending cycle claim is $\sum_j \alpha_j G_j(x[0:6])$). With no gather this is
`RouterSlotsComplete`. -/
def ConfiguredComplete : Prop :=
  ∀ (domain : TraceDomain) (bundle : OracleBundle) (routing : NativeRouting domain bundle)
      (shapes : List Hosted.MemberShape) (gathers : Gathers bundle shapes),
    routing.SumsToClaim → routing.FinalValueMatches → GatherShape shapes →
    ∀ oracle : StatefulOracle unifSpec
        (challengeSpec oracleRoles (configuredProtocolSpec shapes)),
      (Choreo.oracleReduction (configuredProtocol domain routing shapes gathers)).completeness
        oracle
        {claim | claim.1 ∈ configuredInputLanguage routing shapes gathers}
        {claim | claim.1 ∈ configuredOutputLanguage routing shapes gathers} 0

/-- **Round-by-round soundness of the configured batch**, for the same routings and gather lists
as `ConfiguredComplete`. The verifier of `configuredProtocol` with uniform challenges is
round-by-round sound from `configuredInputLanguage` to `configuredOutputLanguage`, with the error
of each challenge given by `configuredRoundError`: for $q = 2^{128}$, $1/q$ for the lane
coefficients, then the prefix's errors (`Hosted.prefixRbrError`): $1/q$ for $\beta$ and the
$\alpha_j$, drawn together, $2/q$ for each of the six prefix rounds and $2/q$ for each of the
eleven native rounds. The residual of the pending cycle claim is an output claim, which a later
batch proves. With no gather this is `RouterSlotsRoundByRoundSound`. -/
def ConfiguredRoundByRoundSound : Prop :=
  ∀ (domain : TraceDomain) (bundle : OracleBundle) (routing : NativeRouting domain bundle)
      (shapes : List Hosted.MemberShape) (gathers : Gathers bundle shapes),
    routing.SumsToClaim → routing.FinalValueMatches → GatherShape shapes →
    (Choreo.oracleVerifier (configuredProtocol domain routing shapes gathers)).rbrSoundness
      (configuredInputLanguage routing shapes gathers)
      (configuredOutputLanguage routing shapes gathers)
      (configuredRoundError shapes)

/-- **Round-by-round knowledge soundness of the configured batch**, for the same routings, gather
lists, challenges and errors as `ConfiguredRoundByRoundSound`, with an empty auxiliary witness
(`Unit`). As for `RouterSlotsKnowledgeSound`, the witness table is attached as oracle data, so
this is no stronger than round-by-round soundness. With no gather this is
`RouterSlotsKnowledgeSound`. -/
def ConfiguredKnowledgeSound : Prop :=
  ∀ (domain : TraceDomain) (bundle : OracleBundle) (routing : NativeRouting domain bundle)
      (shapes : List Hosted.MemberShape) (gathers : Gathers bundle shapes),
    routing.SumsToClaim → routing.FinalValueMatches → GatherShape shapes →
    (Choreo.oracleVerifier
      (configuredProtocol domain routing shapes gathers)).rbrKnowledgeSoundness
      (fun input (_ : Unit) => input ∈ configuredInputLanguage routing shapes gathers)
      (fun _ _ output (_ : Unit) => output ∈ configuredOutputLanguage routing shapes gathers)
      (configuredRoundError shapes)

/-- **The ledger's error for the configured batch.** For every gather list of the shape that Rust
requires, the errors along any execution path of the configured batch sum to at most
$36/2^{128}$: with gathers, $1$ for the lane coefficients, $1$ for the prefix coefficients,
$6 \cdot 2$ for the prefix rounds and $11 \cdot 2$ for the native rounds, the same total as
without gathers (`RouterSlotsPathErrorLe`). -/
def ConfiguredPathErrorLe : Prop :=
  ∀ shapes : List Hosted.MemberShape, GatherShape shapes →
    ∀ path : PFunctor.FreeM.Path (configuredProtocolSpec shapes),
      ∑ node ∈ challengeNodesOn oracleRoles (configuredProtocolSpec shapes) path,
          configuredRoundError shapes node
        ≤ 36 / (2 : ℝ≥0∞) ^ 128

/-! ## Configured machine tables -/

/-- The public tensor realizes the configured lane witness up to the crossing correction
in both occupancy cases. Admission limits extensions to M and Zicclsm. The one-hot, stored-row
and crossing-load conditions in `CanonicalRoutesCorrect` let each cycle select its row and
ensure that no load needs an omitted Memory form.
`crates/binary-jolt-verifier/src/public/routes.rs::RouteTensors::lane` -/
def CanonicalRoutesRealizeWitness : Prop :=
  ∀ (configuration : Bytecode.Configuration) (widths : Protocol.Layout.ChunkWidths)
      (pub : Protocol.Tables.PublicRows (Protocol.Tables.logKRam widths)
        (Protocol.Tables.logKBytecode widths)) (lowestAddress : BitVec 64),
    configuration.InScope = true →
    Constraints.Run.CanonicalRoutesCorrect configuration widths pub lowestAddress
      (canonicalRoutes configuration widths lowestAddress)

/-- The sum of the configured slot polynomial equals the true combined outer claim.
The final check evaluates that polynomial at the slot point. This holds for either occupancy
even before checking the records, since the factors and weights use the same tensor. -/
def ConfiguredRoutingIdentity : Prop :=
  ∀ (domain : TraceDomain) (oracles : MachineOracles domain)
      (tables : MachineTables oracles) (straddleLoad : Bool),
    let routing := NativeRouting.configured tables straddleLoad
    routing.SumsToClaim ∧ routing.FinalValueMatches

/-- The input claims interpolate the configured lane factors at the outer point.
The output claims sum the products of source and selector values over cycles at the shared
slot point. Neither correspondence requires the table to satisfy the machine constraints. -/
def ConfiguredLanguagesIffTables : Prop :=
  ∀ (domain : TraceDomain) (oracles : MachineOracles domain)
      (tables : MachineTables oracles) (straddleLoad : Bool) (data : oracles.bundle.Data),
    let routing := NativeRouting.configured tables straddleLoad
    let witness := tables.witness straddleLoad data
    (∀ input : Input domain, (input, data) ∈ inputLanguage routing ↔
      input.valueA = factorAt input (Protocol.Tables.laneA witness) ∧
      input.valueB = factorAt input (Protocol.Tables.laneB Protocol.Encoding.theta witness) ∧
      input.valueC = factorAt input (Protocol.Tables.laneC Protocol.Encoding.theta witness)) ∧
    ∀ output : Output domain, (output, data) ∈ outputLanguage routing ↔
      ∀ router, output.claims.folds router = tables.foldAt straddleLoad data output router

/-! ## Deferred checks with or without a gather prefix -/

/-- The configured batch restricts every deferred polynomial at the same 17 slot challenges.
The index lets different checks retain different numbers of coordinates. If any residual
is nonzero, making all residuals vanish requires making that one vanish. The degree bound
therefore keeps each slot error at $2/q$, including the six shared prefix draws. The routing
identities and the gather shape are the premises of `ConfiguredRoundByRoundSound`. -/
def ConfiguredCarriesResiduals : Prop :=
  ∀ (domain : TraceDomain) (bundle : OracleBundle) (routing : NativeRouting domain bundle)
      (shapes : List Hosted.MemberShape) (gathers : Gathers bundle shapes),
    routing.SumsToClaim → routing.FinalValueMatches → GatherShape shapes →
    ∀ (Index : Type) (width : Index → ℕ)
      (residual : (index : Index) → bundle.Data →
        MvPolynomial (Fin slotCount ⊕ Fin (width index)) F128),
      (∀ index data slot, (residual index data).degreeOf (Sum.inl slot) ≤ 2) →
      (Choreo.oracleVerifier (configuredProtocol domain routing shapes gathers)).rbrSoundness
        {claim | claim ∈ configuredInputLanguage routing shapes gathers ∧
          ∀ index, residual index claim.2 = 0}
        {claim | claim ∈ configuredOutputLanguage routing shapes gathers ∧
          ∀ index, restrictSlots (residual index claim.2)
            (nativeOutput domain shapes claim.1).claims.slotPoint = 0}
        (configuredRoundError shapes)

/-- The configured machine checks have degree at most two in each slot challenge.
The word-bit checks are multilinear, and the position checks use quadratic mirror residuals. -/
def MachineResidualDegreeLe : Prop :=
  ∀ (domain : TraceDomain) (oracles : MachineOracles domain) (tables : MachineTables oracles)
      (index : MachineCheck domain.logT (Protocol.Tables.logKRam tables.widths))
      (data : oracles.bundle.Data) (slot : Fin slotCount),
    (tables.residual index data).degreeOf (Sum.inl slot) ≤ 2

/-- Before any slot challenge, vanishing of the residuals means exactly that the first PC
is the public entry, the final RAM agrees with the public outputs, protected words are
unchanged by native stores and by record writes, and both position digits are one-hot.
The same decoded records determine the final RAM and the protected increments. -/
def MachineResidualsIffChecks : Prop :=
  ∀ (domain : TraceDomain) (oracles : MachineOracles domain) (tables : MachineTables oracles)
      (data : oracles.bundle.Data),
    let bits := oracles.bits data
    (∀ index, tables.residual index data = 0) ↔
      Protocol.EntryPc tables.widths bits tables.pub ∧
      Constraints.Run.OutputsAgree tables.widths bits (tables.records data) tables.pub ∧
      Constraints.Run.ProtectionHolds tables.widths bits (tables.records data) tables.pub
        tables.protectedWords ∧
      ∀ digit cycle, ∃ value, Protocol.mirrorFamily tables.widths bits
        (posChunk tables.widths digit) cycle = OneHotMirror.indicator value

/-- The configured batch carries the machine checks through all 17 slot draws with unchanged
errors. The placement preserves the address widths, so the tables use the admitted public
rows. The public header selects the load routes. The same trace and decoded records determine
the routing and the residuals. Every gather must fit the six quadratic prefix rounds.
`crates/binary-jolt-verifier/src/stages/router/slots/verify.rs::from_upstream` -/
def ConfiguredCarriesMemoryChecks : Prop :=
  ∀ (domain : TraceDomain) (oracles : MachineOracles domain)
      (registration : Spec.Registration) (checked : Spec.Admitted registration domain.logT)
      (ramWidth : checked.base.logKRam = Protocol.Tables.logKRam checked.widths)
      (bytecodeWidth : checked.base.logKBytecode = Protocol.Tables.logKBytecode checked.widths)
      (records : oracles.bundle.Data → List Rv64i.StraddleRecord)
      (shapes : List Hosted.MemberShape) (gathers : Gathers oracles.bundle shapes),
    GatherShape shapes →
    let tables := MachineTables.ofAdmission oracles checked ramWidth bytecodeWidth records
    let routing := NativeRouting.configured tables (decide (0 < checked.header.familySlots .load))
    (Choreo.oracleVerifier (configuredProtocol domain routing shapes gathers)).rbrSoundness
      {claim | claim ∈ configuredInputLanguage routing shapes gathers ∧
        ∀ index, tables.residual index claim.2 = 0}
      {claim | claim ∈ configuredOutputLanguage routing shapes gathers ∧
        ∀ index, restrictSlots (tables.residual index claim.2)
          (nativeOutput domain shapes claim.1).claims.slotPoint = 0}
      (configuredRoundError shapes)

/-! ## Transfer to the memory read batch -/

-- CHECK: `crates/binary-jolt-verifier/src/stages/memory/read/ports.rs::RamReadPorts::protect`
-- The router and read batch use the same admitted RAM layout.
/-- The machine and memory read residuals are equal as polynomials when the public memory
data agree and the authenticated port writes sum to the decoded record increments.
The placement equality identifies the RAM addresses. Equality before restriction lets the
memory batch use the same slot and cycle draws even on a false claim. -/
def MachineResidualsEqMemory : Prop :=
  ∀ (admitted : Admitted) (oracles : Cycles.ConfiguredOracles admitted)
      (tables : MachineTables (MachineOracles.ofCycles oracles)) (plan : Piop.Memory.Read.PortPlan)
      (hooks : Piop.Memory.Read.PortHooks (Piop.Memory.Read.ReadConfig.native admitted)
        oracles.bundle plan)
      (data : oracles.bundle.Data) (agreement : MemoryAgrees tables hooks data),
    let memory := configuredResidual admitted oracles.trace hooks
    tables.residual .entry data = memory .entry data ∧
      tables.residual .nativeWrite data = memory .nativeWrite data ∧
      (∀ digit, tables.residual (.position digit) data = memory (.position digit) data) ∧
      ∀ address,
        let word := Fin.cast (congrArg (fun widths => 2 ^ Protocol.Tables.logKRam widths)
          agreement.placement) address
        tables.residual (.output address) data = memory (.output word) data ∧
          tables.residual (.portWrite address) data = memory (.portWrite word) data

-- CHECK: `crates/binary-jolt-verifier/src/claims/ram/read_checking.rs::RamReadCheckingSymbolic::port_output`
-- Port residuals use the public data of the native read batch.
/-- The configured entry, output and write checks are multilinear in the word-bit slots.
The two position mirrors have degree at most two in their digit slots. -/
def ConfiguredResidualDegreeLe : Prop :=
  ∀ (admitted : Admitted) (oracles : Cycles.ConfiguredOracles admitted)
      (plan : Piop.Memory.Read.PortPlan)
      (hooks : Piop.Memory.Read.PortHooks (Piop.Memory.Read.ReadConfig.native admitted)
        oracles.bundle plan)
      (index : ConfiguredResidual admitted) (data : oracles.bundle.Data) (slot : Fin slotCount),
    (configuredResidual admitted oracles.trace hooks index data).degreeOf (Sum.inl slot) ≤ 2

-- CHECK: `crates/binary-jolt-verifier/src/claims/ram/read_checking.rs::RamReadCheckingSymbolic::port_output`
-- All three restrictions use the read configuration of the admitted trace.
/-- The restricted write and output polynomials give the checks of the memory read batch.
The cycle point is arbitrary because the cycle batch draws it later. Port writes and outputs
remain separate for every address until the memory batch draws its address challenges. -/
def ConfiguredMemoryResidualsAtSlotPoint : Prop :=
  ∀ (admitted : Admitted) (oracles : Cycles.ConfiguredOracles admitted)
      (plan : Piop.Memory.Read.PortPlan)
      (hooks : Piop.Memory.Read.PortHooks (Piop.Memory.Read.ReadConfig.native admitted)
        oracles.bundle plan)
      (data : oracles.bundle.Data) (slotPoint : Fin slotCount → F128)
      (cyclePoint : Fin admitted.logT → F128),
    let config := Piop.Memory.Read.ReadConfig.native admitted
    let bitPoint := fun index => slotPoint (bitSlot index)
    let residual := configuredResidual admitted oracles.trace hooks
    MvPolynomial.eval cyclePoint (restrictSlots (residual .nativeWrite data) slotPoint) =
        Piop.Memory.Read.twoPartValue bitPoint cyclePoint
          (Piop.Memory.Read.protectedResidual config (oracles.trace data)) ∧
      ∀ address : Fin (2 ^ admitted.logKRam),
        MvPolynomial.eval cyclePoint (restrictSlots (residual (.portWrite address) data) slotPoint) =
            Piop.Memory.Read.portWriteResidual config hooks data bitPoint cyclePoint address ∧
          MvPolynomial.eval Fin.elim0 (restrictSlots (residual (.output address) data) slotPoint) =
            Piop.Memory.Read.portOutputResidual config hooks (oracles.trace data) data bitPoint
              address

-- CHECK: `crates/binary-jolt-verifier/src/stages/memory/read/ports.rs::RamReadPorts::protect`
-- The protected words and port updates use the admitted RAM layout.
/-- The configured residuals vanish exactly when the machine checks hold. Agreement on
the memory layout, public words and record increments identifies the port history with
the history used by the routers. The position checks require one indicator per cycle. -/
def ConfiguredResidualsIffMachine : Prop :=
  ∀ (admitted : Admitted) (oracles : Cycles.ConfiguredOracles admitted)
      (tables : MachineTables (MachineOracles.ofCycles oracles)) (plan : Piop.Memory.Read.PortPlan)
      (hooks : Piop.Memory.Read.PortHooks (Piop.Memory.Read.ReadConfig.native admitted)
        oracles.bundle plan)
      (data : oracles.bundle.Data),
    MemoryAgrees tables hooks data →
    let bits := fieldTable (oracles.trace data)
    (∀ index, configuredResidual admitted oracles.trace hooks index data = 0) ↔
      Protocol.EntryPc tables.widths bits tables.pub ∧
      Constraints.Run.OutputsAgree tables.widths bits (tables.records data) tables.pub ∧
      Constraints.Run.ProtectionHolds tables.widths bits (tables.records data) tables.pub
        tables.protectedWords ∧
      ∀ digit cycle, ∃ value, Protocol.mirrorFamily tables.widths bits
        (posChunk tables.widths digit) cycle = OneHotMirror.indicator value

/-! ## Coverage and the pending cycle claim -/

open Integer.Bridge

-- CHECK: `crates/binary-jolt-verifier/src/bitz/bridge/slots/stream.rs::verify_stream`
-- The slot gathers use the registration that produced the coverage output.
/-- The projected input is true exactly when the outer and coverage claims are true.
The virtual sources must agree with the trace at live records. Endpoint weights must vanish
elsewhere, since the gathers read the trace only through the live records. -/
def ConfiguredInputIffCoverage : Prop :=
  ∀ (admitted : Admitted) (bundle : OracleBundle) (routing : NativeRouting admitted bundle)
      (view : BridgeView bundle)
      (Record : Type) (outer : Record → OuterClaims admitted)
      (coverage : Record →
        CoverageOutput view.logRecords view.sourceCount view.registration.endpointCount)
      (record : Record) (data : bundle.Data),
    VirtualAgreesWithTrace view data →
    (∀ endpoint, WeightsOnLive view.live (view.registration.endpointWeight endpoint)) →
    ((inputOfCoverage admitted outer coverage record, data) ∈
      configuredInputLanguage routing (gatherShapes view.sourceCount)
        (coverageGathers view view.registration (coverage record)) ↔
      (projectInput admitted outer record, data) ∈ inputLanguage routing ∧
      (coverage record, data) ∈ coverageOutputLanguage view)

/-- The cycle batch receives true folds and a true pending claim exactly when the configured
output is true. The updated record supplies the same coverage draws and a single word-bit
point for all sources. The equivalence holds for every record, independently of the native
exit value, since later batches check only the residual.
`crates/binary-jolt-verifier/src/bitz/bridge/slots/stream.rs::verify_stream` -/
def ConfiguredOutputIffCycleClaims : Prop :=
  ∀ (admitted : Admitted) (bundle : OracleBundle) (routing : NativeRouting admitted bundle)
      (view : BridgeView bundle) (registration : Registration view.logRecords view.sourceCount)
      (Record : Type)
      (coverage : Record → CoverageOutput view.logRecords view.sourceCount registration.endpointCount)
      (record : Record) (output : ConfiguredOutput admitted (gatherShapes view.sourceCount))
      (data : bundle.Data),
    let shapes := gatherShapes view.sourceCount
    let updated := updateConfiguredOutput (admitted := admitted) record shapes output
    let cycles := cycleInput admitted shapes updated.2
    let weights := coverageWeights view registration (coverage updated.1)
    (output, data) ∈ configuredOutputLanguage routing shapes
        (coverageGathers view registration (coverage record)) ↔
      (∀ index, cycles.folds index =
        routing.foldValue data cycles.outerCyclePoint cycles.slotPoint (routerAt index)) ∧
      ∃ pending, pendingOfCoverage admitted view.sourceCount updated.2 = some pending ∧
        pending.bitPoint = (fun bit => cycles.slotPoint (bitSlot bit)) ∧
        (pending, data) ∈ pendingLanguage view weights

/-- Without coverage, the interface reads the original outer claims, appends the native
output and leaves no pending claim. This case needs no registration or source indices. -/
def EmptyInterfaceAgrees : Prop :=
  ∀ (admitted : Admitted) (Record : Type) (outer : Record → OuterClaims admitted)
      (record : Record) (output : Output admitted),
    projectConfiguredInput admitted outer record [] Fin.elim0 = projectInput admitted outer record ∧
      updateConfiguredOutput (admitted := admitted) record [] output = updateOutput record output ∧
      pendingClaim admitted [] output = none

/-- The full prefix language is precisely the five true folds, the true gather residual
and the native exit equation. This identifies the exit value for an honest run without
requiring the cycle verifier to check it. -/
def PrefixOutputIffHonestClaims : Prop :=
  ∀ (domain : TraceDomain) (bundle : OracleBundle) (routing : NativeRouting domain bundle)
      (shapes : List Hosted.MemberShape) (gathers : Gathers bundle shapes)
      (input : GatheredInput domain shapes.length) (coefficients : Fin 2 → F128)
      (result : Hosted.PrefixOutput slotsShape shapes) (data : bundle.Data),
    (result, data) ∈ Hosted.prefixOutputLanguage
        (slotsNative routing input.input coefficients) gathers wordBits ↔
      (gatheredOutput (shapes := shapes) input coefficients result, data) ∈
        honestGatheredOutputLanguage routing gathers

/-- An honest prover sends the weighted native sum at the six word-bit challenges and
the true folds and residual. The routing identities justify the native claim and final check.
A nonempty list of six-round gathers selects the prefix in Rust. -/
def PrefixedCompleteWithExit : Prop :=
  ∀ (domain : TraceDomain) (bundle : OracleBundle) (routing : NativeRouting domain bundle)
      (first : Hosted.MemberShape) (rest : List Hosted.MemberShape)
      (gathers : Gathers bundle (first :: rest)),
    routing.SumsToClaim → routing.FinalValueMatches → GatherShape (first :: rest) →
    ∀ oracle : StatefulOracle unifSpec
        (challengeSpec oracleRoles (prefixedProtocolSpec (first :: rest))),
      (Choreo.oracleReduction (prefixedProtocol domain routing gathers)).completeness oracle
        {claim | claim.1 ∈ gatheredInputLanguage routing gathers}
        {claim | claim.1 ∈ honestGatheredOutputLanguage routing gathers} 0

end BinaryJoltQed.Piop.Router.Slots
