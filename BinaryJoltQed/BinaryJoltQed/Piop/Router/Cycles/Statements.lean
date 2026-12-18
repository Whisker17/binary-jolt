import BinaryJoltQed.Piop.Router.Cycles.Defs.Configured
import BinaryJoltQed.Piop.Router.Cycles.Defs.Languages
import BinaryJoltQed.Piop.Router.Cycles.Defs.Protocol
import BinaryJoltQed.Piop.Router.Cycles.Defs.Residuals
import BinaryJoltQed.Piop.Router.Cycles.Defs.Transcript
import BinaryJoltQed.Protocol.Constraints.Equations

/-!
# Statements about the router cycle Sum-check

This file states what the router cycle Sum-check (`protocol`, batch `router.cycles`) achieves:
its soundness error along an execution, completeness, round-by-round soundness and knowledge
soundness in ArkLib's definitions, what its languages mean for the catalogue's tables, that it
carries the deferred residuals, and that the executable verifier
`Verifier.Stages.Router.Cycles.run` refines it. The proofs are in `Proofs/`.

Soundness here is round-by-round soundness of the interactive protocol with uniform challenges.
The Fiat–Shamir transform, the hash sponge, grinding and the commitment to the witness table are
out of scope.

## Main statements

* `RouterCyclesPathErrorLe`: along any execution the challenge errors sum to at most
  $(1 + 5t)/2^{128}$.
* `InputLanguageIffCatalogueFolds`: the input language says that each fold claim is the
  catalogue's router fold opening.
* `OutputLanguageIffCatalogueOpenings`: the output language says that each value is the
  catalogue's opening of its polynomial at its router cycle point.
* `RouterCyclesEntriesOfConstraints`: on any extracted table, the one-hot, source-row and
  `LaneRowsHold` constraints give the machine entries `Protocol.RouterCyclesEntries`, with the column claims of
  the ideal opening at $r_6$. `RegisterReadsOfOneHot`, `RegisterZeroStaysZero` and
  `RamAccessOfWordSelected` are its steps.
* `RouterCyclesComplete`: completeness with error zero.
* `RouterCyclesRoundByRoundSound`, `RouterCyclesKnowledgeSound`: round-by-round soundness and
  knowledge soundness with the errors of `routerCyclesRoundError`.
* `RouterCyclesCarriesDeferredClaims`: the same soundness with the carried claims and deferred
  residuals added to both languages.
* `ProtectedWriteResidualVanishIff`, `MirrorResidualsVanishIff`, `MirrorResidualsVanishAtIff`,
  `RouterCyclesCarriesProtectedAndMirrorResiduals`: the concrete deferred residuals, what their
  vanishing means, and that the batch carries them, binding exactly their cycle coordinates.
* `OneBitMirrorResidualVanishes`, `CertifiedMirrorResidualsVanishIff`: the one-bit chunks that
  Rust omits have vanishing residuals, so the certified chunks carry the same claim as all chunks.
* `UpdateOutputKeepsRecord`, `ProtocolKeepsSlotPoint`, `UpdateOutputLanguage`: the earlier
  record supplies the slot point and the update preserves the output claims.
* `ConfiguredProtocolKeepsSlotPoint`, `UpdateConfiguredOutputLanguage`: the corresponding laws
  with link data and hosted members.
* `ConfiguredBaseIsProtocol`: the configured batch at the RV64I configuration with no hosted
  member is `protocol`.
* `BaseNativeBatchValid`: the RV64I native batch reads its members, opens honestly and keeps its
  points.
* `ConfiguredPathErrorLe`, `ConfiguredComplete`, `ConfiguredRoundByRoundSound`,
  `ConfiguredKnowledgeSound`: the security of the configured batch.
* `ConfiguredCarriesPolynomialResiduals`: the configured batch binds record coordinates at the
  link draws and cycle coordinates at $r_3$ for residuals of individual cycle degree at most two.
* `ConfiguredCarriesDeferredClaims`, `ConfiguredCarriesProtectedAndMirrorResiduals`: the configured
  batch carries deferred residuals and claims about $x$, binding the residuals' cycle coordinates
  at its $r_3$, for any family and for the RV64I family with residuals that other areas supply.
* `RouterCyclesRefines`, `RouterCyclesDecisionAgreement`: the executable verifier refines the
  protocol's verifier and makes the same decision.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Router.Cycles

open scoped ENNReal NNReal
open Interactive Interaction PFunctor FreeM Sumcheck OracleComp
open BinaryJoltQed.Protocol BinaryJoltQed.Verifier BinaryJoltQed.Verifier.Transcript
open BinaryJoltQed.Verifier.Stages
open BinaryJoltQed.Verifier.Stages.Router.Cycles (Values In Out Msg Draws run initialClaim)
open BinaryJoltQed.Verifier.Sumcheck (rounds)

/-! ### The soundness error -/

/-- For a trace of $2^t$ cycles, the errors of `routerCyclesRoundError` along any execution of the
router cycle Sum-check sum to at most $(1 + 5t)/2^{128}$: $1/q$ for the batching coefficients and
$5/q$ for each of the $t$ rounds. This is the ledger row `router/cycles` of
`docs/arklib-model/ledger.md`. An execution (a `Path`) is one sequence of prover messages and
verifier challenges, so the bound holds whatever messages an adaptive prover sends. -/
def RouterCyclesPathErrorLe : Prop :=
  ∀ (logCycles : ℕ) (path : Path (routerCyclesProtocolSpec logCycles)),
    ∑ node ∈ challengeNodesOn oracleRoles (routerCyclesProtocolSpec logCycles) path,
        routerCyclesRoundError logCycles node
      ≤ (1 + 5 * (logCycles : ℝ≥0∞)) / (2 : ℝ≥0∞) ^ 128

/-! ### What the languages mean -/

/-- **The input claims are the catalogue's fold openings.** Let the evaluation context `context`
take its public data from `admitted`, with slot point $x$ and cycle point $r_1$ those of the
input. Then the input language holds exactly when each fold claim is the value that the catalogue
assigns to the opening of `routerFold r` for relation `routerShort` at the router's fold point
(`Protocol.openingValue`, `foldPoint`): the multilinear extension of
$\mathrm{Fold}_r[s, h] = \sum_j \mathrm{eq}(r_1, j)\,\mathrm{Source}_r[s, j]\,\mathrm{Select}_r[h, j]$
(`Tables.routerFold`) at $(x_{\rm src}, x_{\rm sel})$. -/
-- CHECK: this ties the five members' factors (`memberFactors`) to the catalogue tables. It relies
-- on the selector factors of each router reading disjoint coordinates of $x$, so that the
-- extension of the selector is the product of the factors' extensions.
def InputLanguageIffCatalogueFolds : Prop :=
  ∀ (admitted : Admitted) (context : EvalContext F128) (hAgree : context.PublicAgrees admitted)
      (input : Input admitted) (witness : BitTable admitted),
    context.x = input.slotPoint →
    (∀ j, context.r₁ j = input.outerCyclePoint (Fin.cast hAgree.logT j)) →
    ((input, witness) ∈ inputLanguage admitted ↔
      ∀ k, input.folds k = openingValue context (contextTable hAgree.logT witness)
        (foldPoint context (memberCatalogueRouter k))
        ⟨.virtual (.routerFold (memberCatalogueRouter k)), .routerShort⟩)

/-- **The output claims are the catalogue's router cycle openings.** Let the evaluation context
`context` take its public data from `admitted`, with slot point $x$ and cycle point $r_3$ those
of the output. Then the output language holds exactly when, for every opening `o` that a router
cycle member outputs or aliases (`Exec.isRouterCycleOpening`), the reported value of its
polynomial (`Values.at`) is the value that the catalogue assigns to `o` at its point
(`Exec.routerCyclePoint`, `Protocol.openingValue`). These are the claims that later batches
(`memory.read`, `memory.bytecode` and `reduce.cycles`) consume. -/
def OutputLanguageIffCatalogueOpenings : Prop :=
  ∀ (admitted : Admitted) (context : EvalContext F128) (hAgree : context.PublicAgrees admitted)
      (output : Output admitted) (witness : BitTable admitted),
    context.x = output.slotPoint →
    (∀ j, context.r₃ j = output.cyclePoint (Fin.cast hAgree.logT j)) →
    ((output, witness) ∈ outputLanguage admitted ↔
      ∀ (opening : OpeningId) (point : Array F128),
        Exec.isRouterCycleOpening context.logT opening = true →
        Exec.routerCyclePoint context opening.polynomial = some point →
        output.values.at opening.polynomial =
          openingValue context (contextTable hAgree.logT witness)
            (fun i : Fin point.size => point[i]) opening)

/-! ### Security -/

/-- **Completeness of the router cycle Sum-check**, in ArkLib's definition, with error zero for
every challenge oracle: from true fold claims, the honest prover makes the verifier accept, and
the 18 values it sends are the true openings at $x$ and $r_3$. The protocol samples no prime, so
the error is zero. -/
def RouterCyclesComplete : Prop :=
  ∀ (admitted : Admitted)
      (oracle : StatefulOracle unifSpec
        (challengeSpec oracleRoles (routerCyclesProtocolSpec admitted.logT))),
    (Choreo.oracleReduction («protocol» admitted)).completeness oracle
      {claim | claim.1 ∈ inputLanguage admitted} {claim | claim.1 ∈ outputLanguage admitted} 0

/-- **Round-by-round soundness of the router cycle Sum-check.** For every admitted configuration,
the verifier of `protocol` with uniform challenges is round-by-round sound from the input
language (each fold claim is the sum of its member over the cycles) to the output language (the
18 values are the true openings at $x$ and $r_3$), with the error of each challenge given by
`routerCyclesRoundError`: $1/q$ for the batching coefficients and $5/q$ for each round
challenge. Informally: if some fold claim is false, the verifier accepts with 18 true values only
if some challenge is bad, and each challenge is bad with probability at most its error.
Acceptance alone does not make the values true: later batches check them. -/
def RouterCyclesRoundByRoundSound : Prop :=
  ∀ admitted : Admitted, (Choreo.oracleVerifier («protocol» admitted)).rbrSoundness
    (inputLanguage admitted) (outputLanguage admitted)
    (routerCyclesRoundError admitted.logT)

/-- **Round-by-round knowledge soundness of the router cycle Sum-check**, with the same uniform
challenges and errors as `RouterCyclesRoundByRoundSound`. The relations are the two languages
with an empty auxiliary witness (`Unit`): the witness table is attached to every claim as oracle
data, so there is nothing left to extract, and this is no stronger than
`RouterCyclesRoundByRoundSound`. -/
def RouterCyclesKnowledgeSound : Prop :=
  ∀ admitted : Admitted,
    (Choreo.oracleVerifier («protocol» admitted)).rbrKnowledgeSoundness
      (fun input (_ : Unit) => input ∈ inputLanguage admitted)
      (fun _ _ output (_ : Unit) => output ∈ outputLanguage admitted)
      (routerCyclesRoundError admitted.logT)

/-- **The router cycle Sum-check carries the deferred claims.** For every family of deferred
residuals `residual` (tables on the cycles at the slot point $x$) and every claim `carried` about
$x$ and the witness table, the verifier of `protocol` is round-by-round sound from the input
language with `carried` and with every residual zero at every cycle, to the output language with
`carried` and with the multilinear extension of every residual zero at $r_3$, with the same
errors as `RouterCyclesRoundByRoundSound`.

A residual of the family has degree one in the cycle coordinates, so it is the zero polynomial in
them exactly when its cycle table is zero. A round binds one cycle coordinate of a residual, which
is bad with probability at most $1/q$, below the $5/q$ the round already charges, so the ledger is
unchanged. The batch binds only the cycle coordinates: every other coordinate of a residual is
either bound to $x$ already or stays free. `deferredResidual` is the family this batch carries
(`RouterCyclesCarriesProtectedAndMirrorResiduals`): the protected-write residual with its bit
coordinate at $x_{0:6}$, and the mirror residuals of the selected chunks with the `Pos` digits at
$x_{6:9}$ and $x_{9:12}$ and the RAM and bytecode digits free. The claims that depend only on $x$, such as the
entry-PC and output-agreement claims, are instances of `carried`. -/
def RouterCyclesCarriesDeferredClaims : Prop :=
  ∀ (admitted : Admitted) {ι : Type}
      (residual : ι → (Fin 17 → F128) → BitTable admitted → Fin (2 ^ admitted.logT) → F128)
      (carried : (Fin 17 → F128) → BitTable admitted → Prop),
    (Choreo.oracleVerifier («protocol» admitted)).rbrSoundness
      (carriedInputLanguage residual carried) (carriedOutputLanguage residual carried)
      (routerCyclesRoundError admitted.logT)

/-- **The weighted protected-write equation** (`Protocol.ProtectedStoresKeep`) holds exactly
when the residual bound at $x_{0:6}$ vanishes at every cycle for every slot point $x$.
With one-hot RAM chunks, the address weights select a single word, so this says that every
store to a protected word preserves its value.
`crates/binary-jolt-verifier/src/stages/memory/read/verify.rs::RamProtection::output` -/
def ProtectedWriteResidualVanishIff : Prop :=
  ∀ (admitted : Admitted) (witness : BitTable admitted),
    ProtectedStoresKeep admitted.widths (fieldTable witness) admitted.pub admitted.protectedWords ↔
      ∀ slotPoint : Fin 17 → F128,
        ResidualsVanish (fun _ : Unit => protectedWriteResidual admitted) slotPoint witness

/-- **The mirror residuals.** Every chunk is one-hot (`Protocol.ChunksOneHot`) exactly when, at
every slot point, every mirror residual table is zero at every cycle: for every chunk, $Q_c$ with
the `Pos` digits bound to $x$ is zero as a polynomial in the cycle coordinates and the free digit
coordinates. -/
def MirrorResidualsVanishIff : Prop :=
  ∀ (admitted : Admitted) (witness : BitTable admitted),
    ChunksOneHot admitted.widths (fieldTable witness) ↔
      ∀ slotPoint : Fin 17 → F128,
        ResidualsVanish (mirrorResidual (admitted := admitted) id) slotPoint witness

/-- **A one-bit chunk is one-hot on every table.** The batched mirror residual $Q_c$ of a chunk of
width one is the zero polynomial on every witness table: the chunk stores one bit $b$, its digit
zero is the affine $1 + b$ (`OneHotMirror.affine`), and $(1 + b, b)$ is an indicator for a bit $b$
in characteristic two (`OneHotMirror.mirror_affine_iff`). This is why Rust draws no mirror
coefficient for these chunks. -/
def OneBitMirrorResidualVanishes : Prop :=
  ∀ (admitted : Admitted) (witness : BitTable admitted) (c : ConstraintChunk admitted),
    chunkWidth admitted c = 1 →
      OneHotMirror.batchedResidual (mirrorFamily admitted.widths (fieldTable witness) c) = 0

/-- **The certified chunks carry the same claim as all chunks.** At every slot point, the mirror
residuals of the certified chunks (`certifiedChunk`, the selection that Rust uses) vanish at every
cycle exactly when the mirror residuals of all chunks do. The omitted chunks are the one-bit
chunks, whose residuals vanish identically (`OneBitMirrorResidualVanishes`). -/
def CertifiedMirrorResidualsVanishIff : Prop :=
  ∀ (admitted : Admitted) (slotPoint : Fin 17 → F128) (witness : BitTable admitted),
    ResidualsVanish (mirrorResidual (certifiedChunk admitted)) slotPoint witness ↔
      ResidualsVanish (mirrorResidual (admitted := admitted) id) slotPoint witness

/-- **The batch binds exactly the cycle coordinates of the mirror residuals.** For every selection
`select` of chunks, the multilinear extension of every mirror residual table vanishes at $r_3$
exactly when, for every selected chunk $c$, the residual $Q_c$ with its cycle coordinates at $r_3$
and the `Pos` digits bound to $x$ (`mirrorAt`) is the zero polynomial in the remaining digit
coordinates, which later batches bind. -/
def MirrorResidualsVanishAtIff : Prop :=
  ∀ (admitted : Admitted) {n : ℕ} (select : Fin n → ConstraintChunk admitted)
      (slotPoint : Fin 17 → F128) (cyclePoint : Fin admitted.logT → F128)
      (witness : BitTable admitted),
    ResidualsVanishAt (mirrorResidual select) slotPoint cyclePoint witness ↔
      ∀ i, mirrorAt admitted slotPoint witness (select i) cyclePoint = 0

/-- **The router cycle Sum-check carries the protected-write and mirror residuals.**
`RouterCyclesCarriesDeferredClaims` for the family `deferredResidual select` of every selection
`select` of mirror chunks: from the input language with `carried`, the protected-write residual
bound at $x_{0:6}$ and every selected mirror residual zero at every cycle, to the output language
with `carried`, $\widetilde P(x_{0:6}, r_3) = 0$ and every selected $Q_c$ zero at $r_3$ in its
remaining digits. The Rust verifier's family is the certified selection
(`certifiedDeferredResidual`). -/
def RouterCyclesCarriesProtectedAndMirrorResiduals : Prop :=
  ∀ (admitted : Admitted) {n : ℕ} (select : Fin n → ConstraintChunk admitted)
      (carried : (Fin 17 → F128) → BitTable admitted → Prop),
    (Choreo.oracleVerifier («protocol» admitted)).rbrSoundness
      (carriedInputLanguage (deferredResidual select) carried)
      (carriedOutputLanguage (deferredResidual select) carried)
      (routerCyclesRoundError admitted.logT)

/-! ### The machine entries -/

/-- **Register reads from one-hot chunks.** On an extracted table whose chunks are one-hot and
whose `LaneRowsHold` holds, the fetched register indicators are one-hot and the read words are the
register history (`Protocol.RegisterReads`). The bytecode chunks select one public row
(`bytecodeRowSelected_bytecodeIndex`), `LaneRowsHold` makes it valid, and admission makes every valid
row a source row (`Admitted.sourceRows`), whose register indicators are one-hot
(`registerReads_iff_oneHot`). -/
def RegisterReadsOfOneHot : Prop :=
  ∀ (admitted : Admitted) (witness : BitTable admitted),
    ChunksOneHot admitted.widths (fieldTable witness) →
    LaneRowsHold admitted.widths (fieldTable witness) admitted.pub
      admitted.lowestAddress.toBitVec →
    RegisterReads admitted.widths (fieldTable witness) admitted.pub

/-- **Register zero stays zero.** On an extracted table whose chunks are one-hot and whose
`LaneRowsHold` holds, register zero holds zero at every cycle. The register history changes by
$\mathrm{RdWa}\,(1 + \mathrm{Store})\,\mathrm{Inc}$ (`Tables.regVal_succ`). At a store,
$1 + \mathrm{Store} = 0$ in characteristic two, so the update vanishes whatever $\mathrm{Inc}$ is,
even though a store routes its data register to `rd` (`Rv64i.rowOf_store_rd`) and a
store of `x0` over a nonzero word has nonzero $\mathrm{Inc}$. At a non-store source row whose
destination is `x0`, `LaneRowsHold` makes the write word zero
(`Protocol.laneBase`), so $\mathrm{RdPre} + \mathrm{Inc} = 0$ there.
Induction on the register history from `Run.Sound.regAt_zero` with `regVal_eq_regAt` and
`regAt_succ` then gives $\mathrm{RdPre} = 0$ (`docs/arklib-model/obligations.md`, "Register zero
stays zero"). -/
def RegisterZeroStaysZero : Prop :=
  ∀ (admitted : Admitted) (witness : BitTable admitted),
    ChunksOneHot admitted.widths (fieldTable witness) →
    LaneRowsHold admitted.widths (fieldTable witness) admitted.pub
      admitted.lowestAddress.toBitVec →
    ∀ (i : Fin 64) (j : Fin (2 ^ admitted.logT)),
      Tables.regVal admitted.widths (fieldTable witness) admitted.pub 0 i j = 0

/-- **RAM access from one selected word.** When the RAM chunks select one word at every cycle
(`Protocol.RamWordSelected`), the read word is that word's history before the cycle and the update
changes only that word (`Protocol.RamAccess`). This follows from the definition
$\mathrm{RamRead} = \sum_k \mathrm{RamRa}\cdot\mathrm{RamVal}$ and the history recurrence
(`Run.Sound.ramVal_eq_ramAt`, `ramAt_succ`), with no protection argument. -/
def RamAccessOfWordSelected : Prop :=
  ∀ (admitted : Admitted) (witness : BitTable admitted),
    RamWordSelected admitted.widths (fieldTable witness) →
    RamAccess admitted.widths (fieldTable witness) admitted.pub

/-- **The machine entries of the router cycle batch.** On any extracted table whose chunks are
one-hot (`Protocol.ChunksOneHot`, which `reduce.cycles` establishes through the mirror residuals)
and that satisfy `Protocol.LaneRowsHold` (from `spartan.outer` and `router.slots`), the
entries `Protocol.RouterCyclesEntries` hold at every terminal point $r_6$ with the column claims
of the ideal opening there (`idealRow`):
* `position` and `bytecodeRow` from the one-hot `Pos` and bytecode chunks
  (`positionSelected_of_oneHot`, `bytecodeRowSelected_bytecodeIndex`);
* `registerReads` from `RegisterReadsOfOneHot`;
* `registerWrite` from the definition of `Tables.regVal` and `RegisterZeroStaysZero`;
* `ramAccess` from `RamAccessOfWordSelected`, with one-hot RAM chunks
  (`ramWordSelected_ramIndex`);
* `pcSuccessor` from `pcSuccessor_holds`;
* `columnClaims` from the ideal opening at $r_6$ (`bits_answer`).

The source rows come from admission (`Admitted.sourceRows`). With
`OutputLanguageIffCatalogueOpenings`, the true output claims of this batch are then the openings
of tables that satisfy these entries. -/
def RouterCyclesEntriesOfConstraints : Prop :=
  ∀ (admitted : Admitted) (witness : BitTable admitted) (r₆ : Fin admitted.logT → F128),
    ChunksOneHot admitted.widths (fieldTable witness) →
    LaneRowsHold admitted.widths (fieldTable witness) admitted.pub
      admitted.lowestAddress.toBitVec →
    RouterCyclesEntries admitted.widths (fieldTable witness) admitted.pub r₆
      (idealRow witness r₆)

/-! ### The interface record -/

/-- The update keeps every earlier claim and appends the cycle point and opening values
unchanged. Later batches still read the slot point from the earlier record. -/
def UpdateOutputKeepsRecord : Prop :=
  ∀ (admitted : Admitted) (Record : Type) (record : Record) (output : Output admitted),
    (updateOutput record output).1 = record ∧
      (updateOutput record output).2.cyclePoint = output.cyclePoint ∧
      (updateOutput record output).2.values = output.values

/-- Every evaluation of the protocol keeps the input slot point, even when a check fails.
This lets the record update omit the local output's copy of $x$. -/
def ProtocolKeepsSlotPoint : Prop :=
  ∀ (admitted : Admitted) (input : Input admitted) (witness : BitTable admitted)
      (transcript : OracleTranscript (routerCyclesProtocolSpec admitted.logT)),
    ((«protocol» admitted input).eval witness transcript).2.1.slotPoint = input.slotPoint

/-- If the local output uses the earlier slot point, the updated record reconstructs that
output and satisfies exactly the same opening claims. `ProtocolKeepsSlotPoint` supplies
the point equality for every transcript. -/
def UpdateOutputLanguage : Prop :=
  ∀ (admitted : Admitted) (Record : Type) (view : EarlierRecord admitted Record)
      (record : Record) (output : Output admitted) (witness : BitTable admitted),
    output.slotPoint = (projectInput view record).slotPoint →
    outputOfRecord view (updateOutput record output) = output ∧
      ((output, witness) ∈ outputLanguage admitted ↔
        (updateOutput record output, witness) ∈ recordOutputLanguage view)

/-- The configured protocol preserves the earlier slot point on every transcript.
The native output contract identifies the slot point of the abstract output with the
one read from the statement, regardless of the openings sent by the prover. -/
def ConfiguredProtocolKeepsSlotPoint : Prop :=
  ∀ (admitted : Admitted) (oracles : ConfiguredOracles admitted) (Stmt : Type)
      (phase : Option LinkPhase) (native : NativeConfiguration admitted oracles Stmt phase)
      (hosted : Option native.batch.Hosted) (statement : Stmt) (data : oracles.bundle.Data)
      (transcript : OracleTranscript (configuredProtocolSpec admitted.logT phase
        (native.batch.withHosted admitted hosted).count
        (native.batch.withHosted admitted hosted).Opening)),
    native.OutputContract →
    let output := ((configuredProtocol admitted phase native hosted statement).eval
      data transcript).2.1
    configuredSlotPoint native hosted output = (native.view statement).slotPoint

/-- The configured update preserves the earlier record and recovers the full local output,
including the link data and hosted cells. The view specifies how to read those fields.
When the slot point agrees with the projected input, as `ConfiguredProtocolKeepsSlotPoint`
ensures, the updated record satisfies exactly the same output claims. -/
def UpdateConfiguredOutputLanguage : Prop :=
  ∀ (admitted : Admitted) (oracles : ConfiguredOracles admitted) (Stmt : Type)
      (phase : Option LinkPhase) (native : NativeConfiguration admitted oracles Stmt phase)
      (hosted : Option native.batch.Hosted) (NativeCells HostedCells Record : Type)
      (view : ConfiguredOutputView native hosted NativeCells HostedCells)
      (project : Record → Stmt) (record : Record)
      (output : (native.batch.withHosted admitted hosted).Out) (data : oracles.bundle.Data),
    configuredSlotPoint native hosted output = (native.view (project record)).slotPoint →
    let updated := updateConfiguredOutput view record output
    updated.1 = record ∧ updated.2.cyclePoint = configuredCyclePoint native hosted output ∧
      updated.2.links = native.batch.outputLinks (native.batch.nativeOut admitted hosted output) ∧
      configuredOutputOfRecord view project updated = output ∧
      ((output, data) ∈ configuredOutputLanguage native hosted ↔
        (updated, data) ∈ configuredRecordOutputLanguage view project)

/-! ### The configured batch -/

/-- **The RV64I batch is the configured batch at the base configuration.** On the witness table
alone, with no link phase, the RV64I native batch (`NativeConfiguration.base`) and no hosted
member, the configured batch is `protocol`. -/
def ConfiguredBaseIsProtocol : Prop :=
  ∀ admitted : Admitted,
    configuredProtocol admitted none (NativeConfiguration.base admitted) none = «protocol» admitted

/-- **The RV64I native batch is valid**: its terminal values read its members, its honest opening
values are true, and its output keeps $x$, $r_3$ and the (empty) link data. -/
def BaseNativeBatchValid : Prop :=
  ∀ admitted : Admitted,
    (NativeBatch.base admitted).TerminalAgrees ∧ (NativeBatch.base admitted).HonestOpenings ∧
      (NativeConfiguration.base admitted).OutputContract

/-- For a trace of $2^t$ cycles, the errors of `configuredRoundError` along any execution of the
configured batch sum to at most `linkError` plus $(1 + 5t)/2^{128}$, whatever the number of
members and the type of the opening values. -/
def ConfiguredPathErrorLe : Prop :=
  ∀ (logCycles : ℕ) (linkError : ℝ≥0∞) (phase : Option LinkPhase) (count : ℕ) (Opening : Type)
      (path : Path (configuredProtocolSpec logCycles phase count Opening)),
    ∑ node ∈ challengeNodesOn oracleRoles (configuredProtocolSpec logCycles phase count Opening)
        path, configuredRoundError logCycles linkError phase count Opening node
      ≤ linkError + (1 + 5 * (logCycles : ℝ≥0∞)) / (2 : ℝ≥0∞) ^ 128

/-- **Completeness of the configured batch** with error zero, on any configured oracles, for every
native configuration and hosted member list whose members' terminal values read the members, whose
honest opening values are true, and whose native output keeps its points and link data. -/
def ConfiguredComplete : Prop :=
  ∀ (admitted : Admitted) (oracles : ConfiguredOracles admitted) (Stmt : Type)
      (phase : Option LinkPhase) (native : NativeConfiguration admitted oracles Stmt phase)
      (hosted : Option native.batch.Hosted)
      (oracle : StatefulOracle unifSpec (challengeSpec oracleRoles
        (configuredProtocolSpec admitted.logT phase (native.batch.withHosted admitted hosted).count
          (native.batch.withHosted admitted hosted).Opening))),
    (native.batch.withHosted admitted hosted).TerminalAgrees →
    (native.batch.withHosted admitted hosted).HonestOpenings → native.OutputContract →
    (Choreo.oracleReduction (configuredProtocol admitted phase native hosted)).completeness oracle
      {claim | claim.1 ∈ configuredInputLanguage phase native hosted}
      {claim | claim.1 ∈ configuredOutputLanguage native hosted} 0

/-- **Round-by-round soundness of the configured batch.** On any configured oracles, for every
native configuration and hosted member list whose members' terminal values read the members, whose
native output keeps its points and link data, and whose link phase is round-by-round sound with
error `linkError` (`LinkPhaseSound`), the verifier of `configuredProtocol` with uniform challenges
is round-by-round sound from `configuredInputLanguage` to `configuredOutputLanguage` with the
errors of `configuredRoundError`: `linkError` at the link draws, $1/q$ at the batching coefficients
and $5/q$ at each round challenge. The language after the link phase requires the trace-side and
the record-side link sums at the same $z_{\rm link}$, and the core carries the record-side claims
to the output language. -/
def ConfiguredRoundByRoundSound : Prop :=
  ∀ (admitted : Admitted) (oracles : ConfiguredOracles admitted) (Stmt : Type)
      (phase : Option LinkPhase) (native : NativeConfiguration admitted oracles Stmt phase)
      (hosted : Option native.batch.Hosted)
      (linkError : ℝ≥0∞),
    (native.batch.withHosted admitted hosted).TerminalAgrees → native.OutputContract →
    LinkPhaseSound linkError phase native hosted →
    (Choreo.oracleVerifier (configuredProtocol admitted phase native hosted)).rbrSoundness
      (configuredInputLanguage phase native hosted) (configuredOutputLanguage native hosted)
      (configuredRoundError admitted.logT linkError phase
        (native.batch.withHosted admitted hosted).count
        (native.batch.withHosted admitted hosted).Opening)

/-- **Round-by-round knowledge soundness of the configured batch**, with the hypotheses, uniform
challenges and errors of `ConfiguredRoundByRoundSound` and an empty auxiliary witness. -/
def ConfiguredKnowledgeSound : Prop :=
  ∀ (admitted : Admitted) (oracles : ConfiguredOracles admitted) (Stmt : Type)
      (phase : Option LinkPhase) (native : NativeConfiguration admitted oracles Stmt phase)
      (hosted : Option native.batch.Hosted)
      (linkError : ℝ≥0∞),
    (native.batch.withHosted admitted hosted).TerminalAgrees → native.OutputContract →
    LinkPhaseSound linkError phase native hosted →
    (Choreo.oracleVerifier (configuredProtocol admitted phase native hosted)).rbrKnowledgeSoundness
      (fun input (_ : Unit) => input ∈ configuredInputLanguage phase native hosted)
      (fun _ _ output (_ : Unit) => output ∈ configuredOutputLanguage native hosted)
      (configuredRoundError admitted.logT linkError phase
        (native.batch.withHosted admitted hosted).count
        (native.batch.withHosted admitted hosted).Opening)

/-- **The configured batch carries polynomial residuals.** With the hypotheses of
`ConfiguredRoundByRoundSound`, the verifier is round-by-round sound from vanishing of every
residual as a polynomial to vanishing after the link draws fix the record points and the
cycle rounds fix $r_3$. It also carries the claim `carried` about the shared slot point.

The sum of the individual link degrees divided by the field size bounds the chance that the
link vector makes a nonzero residual zero. This must fit within `linkError` for each residual.
A pointer residual multilinear in an $m$-coordinate record point costs at most $m/q$ there.
Each cycle coordinate has degree at most two, so the existing $5/q$ covers it. At each draw
one false claim or nonzero polynomial suffices to bound the chance that all claims become true.
`crates/binary-jolt-verifier/src/stages/reduce/ports/straddle.rs::StraddleReads::bind` -/
def ConfiguredCarriesPolynomialResiduals : Prop :=
  ∀ (admitted : Admitted) (oracles : ConfiguredOracles admitted) (Stmt : Type)
      (phase : Option LinkPhase) (native : NativeConfiguration admitted oracles Stmt phase)
      (hosted : Option native.batch.Hosted)
      (linkError : ℝ≥0∞) {ι : Type}
      (residual : ι → (Fin 17 → F128) → oracles.bundle.Data → ConfiguredResidual phase admitted.logT)
      (carried : (Fin 17 → F128) → oracles.bundle.Data → Prop),
    (native.batch.withHosted admitted hosted).TerminalAgrees → native.OutputContract →
    LinkPhaseSound linkError phase native hosted →
    (∀ index slotPoint data cycle,
      (residual index slotPoint data).degreeOf (Sum.inr cycle) ≤ 2) →
    (∀ index slotPoint data,
      ((∑ draw, (residual index slotPoint data).degreeOf (Sum.inl draw) : ℕ) : ℝ≥0∞) /
        (Fintype.card F128 : ℝ≥0∞) ≤ linkError) →
    (Choreo.oracleVerifier (configuredProtocol admitted phase native hosted)).rbrSoundness
      (configuredPolynomialInputLanguage phase native hosted residual carried)
      (configuredPolynomialOutputLanguage native hosted residual carried)
      (configuredRoundError admitted.logT linkError phase
        (native.batch.withHosted admitted hosted).count
        (native.batch.withHosted admitted hosted).Opening)

/-- **The configured batch carries the deferred claims.** This is the multilinear table case of
`ConfiguredCarriesPolynomialResiduals`, with no link variables. With the hypotheses of
`ConfiguredRoundByRoundSound`, for every family of deferred residuals `residual` (tables on the
cycles at the slot point $x$ over the configured oracle data) and every claim `carried` about $x$
and the oracle data, the verifier of `configuredProtocol` is round-by-round sound from the input
language with `carried` and with every residual zero at every cycle, to the output language with
`carried` at the output's $x$ and with the multilinear extension of every residual zero at the
output's $r_3$, with the errors of `configuredRoundError`. This is the shared-draw argument for the
configured batch: its round challenges bind the cycle coordinates of every carried residual, as in
`RouterCyclesCarriesDeferredClaims`. A residual that depends on $r_3$, such as the port-write
residual of `docs/arklib-model/mask3-ports.md`, is a member of the family that its owner supplies. -/
def ConfiguredCarriesDeferredClaims : Prop :=
  ∀ (admitted : Admitted) (oracles : ConfiguredOracles admitted) (Stmt : Type)
      (phase : Option LinkPhase) (native : NativeConfiguration admitted oracles Stmt phase)
      (hosted : Option native.batch.Hosted)
      (linkError : ℝ≥0∞) {ι : Type}
      (residual : ι → (Fin 17 → F128) → oracles.bundle.Data → Fin (2 ^ admitted.logT) → F128)
      (carried : (Fin 17 → F128) → oracles.bundle.Data → Prop),
    (native.batch.withHosted admitted hosted).TerminalAgrees → native.OutputContract →
    LinkPhaseSound linkError phase native hosted →
    (Choreo.oracleVerifier (configuredProtocol admitted phase native hosted)).rbrSoundness
      (configuredCarriedInputLanguage phase native hosted residual carried)
      (configuredCarriedOutputLanguage native hosted residual carried)
      (configuredRoundError admitted.logT linkError phase
        (native.batch.withHosted admitted hosted).count
        (native.batch.withHosted admitted hosted).Opening)

/-- **The configured batch carries the protected-write and mirror residuals.**
`ConfiguredCarriesDeferredClaims` for the family of the Rust verifier
(`certifiedDeferredResidual`, read on the trace table of the configured oracles) followed by any
family `supplied` that another area owns, such as the port-write residual. -/
def ConfiguredCarriesProtectedAndMirrorResiduals : Prop :=
  ∀ (admitted : Admitted) (oracles : ConfiguredOracles admitted) (Stmt : Type)
      (phase : Option LinkPhase) (native : NativeConfiguration admitted oracles Stmt phase)
      (hosted : Option native.batch.Hosted)
      (linkError : ℝ≥0∞) {ι : Type}
      (supplied : ι → (Fin 17 → F128) → oracles.bundle.Data → Fin (2 ^ admitted.logT) → F128)
      (carried : (Fin 17 → F128) → oracles.bundle.Data → Prop),
    (native.batch.withHosted admitted hosted).TerminalAgrees → native.OutputContract →
    LinkPhaseSound linkError phase native hosted →
    let residual := Sum.elim
      (fun index slotPoint data =>
        certifiedDeferredResidual admitted index slotPoint (oracles.trace data)) supplied
    (Choreo.oracleVerifier (configuredProtocol admitted phase native hosted)).rbrSoundness
      (configuredCarriedInputLanguage phase native hosted residual carried)
      (configuredCarriedOutputLanguage native hosted residual carried)
      (configuredRoundError admitted.logT linkError phase
        (native.batch.withHosted admitted hosted).count
        (native.batch.withHosted admitted hosted).Opening)

/-! ### Agreement with the executable verifier -/

/-- **The executable verifier of the router cycle Sum-check refines the protocol's verifier.** If
replaying `Router.Cycles.run admitted input message` on the challenge list `challenges` accepts
with draws `draws`, output `output` and leftover challenges `unusedChallenges`, then the
protocol's verifier, on the same input (`protocolInput`), the same message and the same draws
(`routerCyclesTranscript`) and for every attached witness table `witness`, passes every check,
outputs the same values, slot point and cycle point (`protocolOutput`), and leaves the table
unchanged. The leftover challenges belong to later stages. -/
-- CHECK: `Verifier/Stages/Router/Cycles.lean` replays only the RV64I batch. The refinement of
-- `configuredProtocol` needs a configured replay that draws the link phase and reads the native
-- cells; at the base configuration it is this statement, by `ConfiguredBaseIsProtocol`.
-- NOTE: Rust also absorbs the five folds before the draws and the 18 values after the check, and
-- reads a grinding nonce in each round. These belong to the Fiat–Shamir and grinding layers and
-- have no counterpart in the protocol.
def RouterCyclesRefines : Prop :=
  ∀ (admitted : Admitted) (input : In admitted.logT) (message : Msg admitted.logT)
      (challenges : List F128) (draws : Draws admitted.logT) (output : Out admitted.logT)
      (witness : BitTable admitted) (unusedChallenges : List F128),
    (run admitted input message).runReplay challenges = .ok ((draws, output), unusedChallenges) →
    let evaluation :=
      («protocol» admitted (protocolInput admitted input)).eval witness
        (routerCyclesTranscript message draws)
    (∀ check ∈ evaluation.1, check.holds = true) ∧
      evaluation.2.1 = protocolOutput admitted output ∧ evaluation.2.2 = witness

/-- **The executable verifier and the protocol's verifier make the same decision.** Replay
`Router.Cycles.run admitted input message` on the challenge list that starts with the five
batching coefficients `draws.β` and continues with `challengesAfterCoefficients`. Suppose that the
compressed rounds replay from the initial claim $\sum_k \beta_k \mathrm{fold}_k$ on
`challengesAfterCoefficients` and end with the claim `finalClaim`, the round challenges
`draws.rounds` and the leftover challenges `unusedChallenges`. Then for every attached witness
table `witness`, the replay accepts exactly when every check of the protocol's verifier on the
same input, message and draws passes. On acceptance it returns the draws, the protocol's output
(`replayOutput`) and the leftover challenges. Otherwise it rejects with the terminal mismatch
`outputMismatch 3`.

The premise says only that the challenge list supplies every draw and that each grinding nonce
has the right shape. It does not mention the terminal check, so the statement covers both
acceptance and rejection there. Replay does not check the proof of work. -/
def RouterCyclesDecisionAgreement : Prop :=
  ∀ (admitted : Admitted) (input : In admitted.logT) (message : Msg admitted.logT)
      (witness : BitTable admitted) (draws : Draws admitted.logT) (finalClaim : F128)
      (challengesAfterCoefficients unusedChallenges : List F128),
    (rounds (ε := StageError) admitted.logT 5 (initialClaim draws.β input.folds) message.rounds
      message.nonces).runReplay challengesAfterCoefficients =
      .ok ((finalClaim, draws.rounds), unusedChallenges) →
    let evaluation :=
      («protocol» admitted (protocolInput admitted input)).eval witness
        (routerCyclesTranscript message draws)
    (run admitted input message).runReplay (draws.β.toList ++ challengesAfterCoefficients) =
      if evaluation.1.all (fun check => check.holds) then
        .ok ((draws, replayOutput admitted evaluation.2.1), unusedChallenges)
      else .error (.stage (.outputMismatch 3))

end BinaryJoltQed.Piop.Router.Cycles
