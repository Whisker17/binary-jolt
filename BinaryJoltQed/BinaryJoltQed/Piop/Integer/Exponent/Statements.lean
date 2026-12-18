import BinaryJoltQed.Piop.Integer.Exponent.Defs.Advice
import BinaryJoltQed.Piop.Integer.Exponent.Defs.Ledger
import BinaryJoltQed.Piop.Integer.Exponent.Defs.Protocol

/-!
# Statements about the exponent argument and the whole integer front

This file states the arithmetic facts behind the exponent argument. They cover the generator's
order, the exactness of the exponent and parity obligations, the size of the partials, and the
value that the levels keep. The file also states the security of the exponent argument and of the
whole front, from the prime to the pending claims. Security means ArkLib completeness,
round-by-round soundness and round-by-round knowledge soundness. Every statement is a
`def … : Prop`. The proofs are in `Piop/Integer/Exponent/Proofs/`.

Soundness is of the interactive protocol with uniform challenges. The Fiat–Shamir transform, the
hash sponge, grinding, WHIR and the commitments to the tables are outside these statements. The
exponent argument has no executable Lean stage. This file therefore states no executable
refinement.

## Main definitions

Each proposition below specifies an arithmetic identity, a handoff to the next stage or
an ArkLib security property.

## Main results

* Arithmetic: `GeneratorOrderEq`, `ExponentParityDetermines`, `PartialSumLtOfAdmits`,
  `InputLevelValueEq`, `NextLevelValueEq`, `TerminalTargetEq`.
* Leaf binding: `CompiledSourceSumEq`, `AuxiliaryClaimSumEq`, `EndpointClaimIff`,
  `AdviceTensorEq`, `PhysicalCompiledSourceSumEq`, `NarrowAdviceIgnoresOddCells`,
  `AdviceClaimsIff`, `AdviceQueryIff`.
* Sparse handoff: `PendingSparseClaimsHold`, `PendingSparseShapeWellFormed`,
  `PendingSparseClaimsIff`, `PhysicalPendingSparseClaimsIff`.
* Physical reads: `PhysicalExponentFrontRoundByRoundSound`,
  `ProjectedExponentFrontRoundByRoundSound`, `PhysicalExponentFrontKnowledgeSound`.
* Schedule and challenge prices: `ExponentLedgerEq`.
* Context preservation: `FullBitzFrontPreserves`, `IdealFullBitzFrontPreserves`,
  `FullBitzFrontEvalAgreesIdeal`.
* The exponent argument: `ExponentFrontPerfectlyComplete`, `ExponentFrontRoundByRoundSound`,
  `ExponentFrontKnowledgeSound`.
* The whole front: `FullBitzFrontComplete`, `FullBitzFrontRoundByRoundSound`,
  `FullBitzFrontKnowledgeSound`, `IdealFullBitzFrontPerfectlyComplete`,
  `IdealFullBitzFrontRoundByRoundSound`, `IdealFullBitzFrontKnowledgeSound`.
-/

namespace BinaryJoltQed.Piop.Integer

open scoped ENNReal
open Interactive Interaction OracleComp BF128Ghash

/-! ### Arithmetic -/

/-- **The generator has order $2^{128} - 1$**: $g = X$ generates the multiplicative group of
$\mathbb{F}_{2^{128}}$. -/
def GeneratorOrderEq : Prop :=
  orderOf generator = 2 ^ 128 - 1

/-- **The exponent and parity obligations determine a partial.** Two exponents below $2^{128}$
with $g^a = g^b$ and the same parity are equal. They agree modulo $2^{128} - 1$ and modulo 2,
hence modulo $2^{129} - 2$. -/
def ExponentParityDetermines : Prop :=
  ∀ a b : ℕ, a < 2 ^ 128 → b < 2 ^ 128 → generator ^ a = generator ^ b → a % 2 = b % 2 → a = b

/-- **An admitted modulus keeps the partials below $2^{128}$**: for a modulus
$0 < q < 2^{128 - \max_k r_k}$, every partial of every level is below $2^{r_k} q \le 2^{128}$,
whatever the level's bits. -/
def PartialSumLtOfAdmits : Prop :=
  ∀ (inputLogBits : ℕ) (schedule : ExponentSchedule inputLogBits) (prime : ℕ)
    (point : Fin inputLogBits → ZMod prime) (level : ℕ) (table : ℕ → Bool) (column : ℕ),
    0 < prime → schedule.AdmitsModulus prime → level ≤ schedule.nonterminalCount →
      schedule.partialSum point level table column < 2 ^ 128

/-- **The input level's value is the bit query's value**. At level 0 the tensor is
$\mathrm{eq}(r, \cdot)$. The level's value is therefore the bits' multilinear extension modulo
$q$ at $r$. -/
def InputLevelValueEq : Prop :=
  ∀ (system : IntegerSystem) (schedule : ExponentSchedule system.logBits) (prime : ℕ)
    (point : Fin system.logBits → ZMod prime) (bits : system.Bits),
    schedule.levelValue point 0 (boundedBits bits) =
      multilinearAt point (system.bitTable prime bits)

/-- **The next level keeps the value**. Suppose level $k + 1$ holds the bits of the partials of
level $k$. Then both levels have the same value modulo an admitted $q$. -/
def NextLevelValueEq : Prop :=
  ∀ (inputLogBits : ℕ) (schedule : ExponentSchedule inputLogBits) (prime : ℕ)
    (point : Fin inputLogBits → ZMod prime) (level : ℕ) (table : ℕ → Bool),
    0 < prime → schedule.AdmitsModulus prime → level < schedule.nonterminalCount →
      schedule.levelValue point (level + 1) (fun index =>
          (schedule.partialSum point level table (index / 2 ^ partialRowLog)).testBit
            (index % 2 ^ partialRowLog)) =
        schedule.levelValue point level table

/-- **The terminal target of the true partials is the terminal level's value**. Suppose the
partials of the terminal level's bits are disclosed. Then $\sum_j c_j (T_j \bmod q)$ is the
level's value modulo an admitted $q$. -/
def TerminalTargetEq : Prop :=
  ∀ (inputLogBits : ℕ) (schedule : ExponentSchedule inputLogBits) (prime : ℕ)
    (point : Fin inputLogBits → ZMod prime) (table : ℕ → ℕ → Bool),
    0 < prime → schedule.AdmitsModulus prime →
      schedule.terminalTarget point (schedule.honestTerminalPartials point table) =
        schedule.levelValue point schedule.terminal (table schedule.terminal)

/-! ### Binding the leaves -/

/-- The sum of the compiled source values equals the logical weighted sum plus the known
dummy contribution. This applies to every weight, including the combination of leaf and
parity weights, and to arbitrary configured records.
`crates/binary-jolt-verifier/src/bitz/leaves/compile.rs::original` -/
def CompiledSourceSumEq : Prop :=
  ∀ (sources : LeafSources) (data : sources.bundle.Data)
    (weight : Fin (2 ^ sources.layout.logBits) → ConcreteBF128Ghash),
    ∑ index, sources.honestSplit data weight index =
      (∑ index, weight index * bitValue (sources.bitsOf data index)) + sources.constant weight

/-- The local sum of a pending claim equals the sum on the full payload with its weight
extended by zero. The payload may have arbitrary padding bits.
`crates/binary-jolt-verifier/src/bitz/auxiliary/reduce.rs::AuxMember` -/
def AuxiliaryClaimSumEq : Prop :=
  ∀ (inputLogBits : ℕ) (schedule : ExponentSchedule inputLogBits)
    (level : Fin schedule.nonterminalCount) (claim : AuxiliaryClaim schedule level)
    (payload : schedule.AuxiliaryPayload),
    ∑ index, claim.weight index * bitValue (schedule.auxiliaryBit payload level index) =
      ∑ index : Fin (2 ^ schedule.payloadLog), claim.payloadWeight index * bitValue (payload index)

/-- A local source claim holds exactly when the corresponding global functional does.
The tiles must cover each active record once and the global table must read the Boolean
source there, as in native coverage. The physical advice statement is `AdviceTensorEq`.
`crates/binary-jolt-verifier/src/bitz/bridge/weights.rs::Omega::on_tiles` -/
def EndpointClaimIff : Prop :=
  ∀ (sources : LeafSources) (claim : OriginalClaim sources) (data : sources.bundle.Data)
    (logRecords : ℕ) (tiles : List Records.SharedTile)
    (table : Fin (2 ^ logRecords) → Fin (2 ^ Bridge.wordBits) → ConcreteBF128Ghash),
    Records.TilesAdmitted sources.layout.counts logRecords tiles →
    claim.ReadsSource tiles data table →
      (claim.Holds data ↔
        claim.value = Bridge.virtualClaim (claim.endpointWeight logRecords tiles) table)

/-- The tensor reads on the configured table give the pending advice endpoint evaluated on
the committed advice cells. The statement holds for arbitrary committed data.
`crates/binary-jolt-verifier/src/bitz/front.rs::advice_claims` -/
def AdviceTensorEq : Prop :=
  ∀ (sources : LeafSources) (placement : AdvicePlacement sources)
    (claim : OriginalClaim sources) (data : sources.bundle.Data),
    claim.piece.source = .word .advice →
      placement.tensorValue claim data = placement.endpointValue claim data

/-- The compiled source values sum to the weighted field entries plus the dummy
contribution, for arbitrary committed data. This is the split equation used by the
physical soundness statements.
`crates/binary-jolt-verifier/src/bitz/leaves.rs::CompiledLeaves::bind` -/
def PhysicalCompiledSourceSumEq : Prop :=
  ∀ (sources : LeafSources) (schedule : ExponentSchedule sources.system.logBits)
    (placement : AdvicePlacement sources) (claims : ExponentClaims sources schedule)
    (data : sources.bundle.Data),
    ∑ index, placement.sourceValue (claims.boundPiece index) data =
      (∑ index : Fin (2 ^ sources.system.logBits),
        claims.weight index * placement.logicalEntry data index) + sources.constant claims.weight

/-- **A narrow advice claim ignores the odd cells of its words**. Take an interleaved
placement and two tables that agree on the even cell $2b$ of every live rank of the claim's
opcode, for every bit $b$ below its width. Every narrow advice claim then has the same
physical value on both tables. The tables may differ anywhere else, in particular in every
unused odd cell. The reserved capacities and the placement's interleaving choice fix the mode,
and a rebind of the live counts keeps it. The statement therefore also covers a rebind to zero
live wide records, as in the Rust regression.
`crates/binary-jolt-verifier/src/bitz/front.rs::advice_claims`,
`crates/binary-jolt-verifier/src/bitz/front/tests.rs::narrow_in_word_ignores_odd_cells` -/
def NarrowAdviceIgnoresOddCells : Prop :=
  ∀ (sources : LeafSources) (placement : AdvicePlacement sources)
    (claim : OriginalClaim sources) (data other : sources.bundle.Data),
    claim.piece.source = .word .advice → placement.readsEvenCells claim.piece.opcode = true →
    (∀ tile ∈ placement.tiles, tile.opcode = claim.piece.opcode →
      ∀ offset < 2 ^ tile.logSize, ∀ bit < claim.piece.opcode.width,
        let cell := placement.wordCell (tile.offset + offset) (2 * bit)
        data cell.1 cell.2 = other cell.1 cell.2) →
      placement.tensorValue claim data = placement.tensorValue claim other

/-- The physical and logical claims agree when the records project the active advice bits.
No condition on the unused odd cells of narrow interleaved words is needed, because no claim
reads them.
Compiled weights vanish past the opcode's width.
`crates/binary-jolt-verifier/src/bitz/front.rs::advice_claims` -/
def AdviceClaimsIff : Prop :=
  ∀ (sources : LeafSources) (schedule : ExponentSchedule sources.system.logBits)
    (placement : AdvicePlacement sources) (claims : ExponentClaims sources schedule)
    (data : sources.bundle.Data) (payload : schedule.AuxiliaryPayload),
    placement.ProjectsAdvice data →
      (placement.ClaimsHold claims data payload ↔ claims.Holds data payload)

/-- With the same projection, the first level's product and parity determine the true
partials, whatever the unused odd cells hold. Positivity gives canonical residues and the
modulus bound keeps each partial below $2^{128}$.
`crates/binary-jolt-verifier/src/bitz/front.rs::advice_claims`,
`crates/binary-jolt-verifier/src/bitz/exponent/batch.rs::Batch::combine_opened` -/
def AdviceQueryIff : Prop :=
  ∀ (sources : LeafSources) (schedule : ExponentSchedule sources.system.logBits)
    (placement : AdvicePlacement sources) (query : BitQuery sources.system)
    (data : sources.bundle.Data),
    placement.ProjectsAdvice data →
    0 < query.prime → schedule.AdmitsModulus query.prime →
      ((query, data) ∈ placement.queryLanguage schedule ↔
        (query, sources.bitsOf data) ∈ bitQueryLanguage sources.system)

/-- The pending claims supply the decoder and auxiliary inputs of the sparse prologue.
The comparisons and sign extensions are separate obligations on the same records. This
statement therefore requires them on every rounded class domain, including its public padding.
`crates/binary-jolt-verifier/src/bitz/piop/layout.rs::IntegerLayout::m_blocks`,
`crates/binary-jolt-verifier/src/bitz/sparse.rs::SparsePrologue::draw` -/
def PendingSparseClaimsHold : Prop :=
  ∀ (sources : LeafSources) (schedule : ExponentSchedule sources.system.logBits)
    (claims : ExponentClaims sources schedule) (data : sources.bundle.Data)
    (payload : schedule.AuxiliaryPayload),
    let tables := claims.sparseSources data payload
    claims.Holds data payload →
    (∀ (index : ℕ) (block : Records.Block), sources.layout.classBlocks[index]? = some block →
      ∀ record < 2 ^ block.logCapacity,
        Records.SparseChecksHold block.opcode (tables.records index record)) →
    claims.sparseShape.WellFormed ∧
      claims.sparseShape.SparseRelationsHold claims.prologueInput tables

/-- The layout and schedule alone give a well-formed sparse prologue, even if some split
values are false. The prologue needs this before it draws its challenges.
`crates/binary-jolt-verifier/src/bitz/sparse.rs::SparsePrologue::draw` -/
def PendingSparseShapeWellFormed : Prop :=
  ∀ (sources : LeafSources) (schedule : ExponentSchedule sources.system.logBits)
    (claims : ExponentClaims sources schedule), claims.sparseShape.WellFormed

/-- Routing the decoder pieces and auxiliary claims to the sparse prologue preserves
exactly the pending claims and the separate comparison and sign-extension checks.
The native and advice endpoints remain on the same configured table. The checks range
over each reserved opcode's rounded domain.
`crates/binary-jolt-verifier/src/bitz/piop/layout.rs::IntegerLayout::m_blocks`,
`crates/binary-jolt-verifier/src/bitz/leaves.rs::BoundLeaves::split_decoder` -/
def PendingSparseClaimsIff : Prop :=
  ∀ (sources : LeafSources) (schedule : ExponentSchedule sources.system.logBits)
    (claims : ExponentClaims sources schedule) (data : sources.bundle.Data)
    (payload : schedule.AuxiliaryPayload),
    let tables := claims.sparseSources data payload
    (claims.Holds data payload ∧
      ∀ (index : ℕ) (block : Records.Block), sources.layout.classBlocks[index]? = some block →
        ∀ record < 2 ^ block.logCapacity,
          Records.SparseChecksHold block.opcode (tables.records index record)) ↔
    claims.sparseShape.SparseRelationsHold claims.prologueInput tables ∧
      (∀ claim ∈ claims.native, claim.Holds data) ∧
      ∀ claim ∈ claims.advice, claim.Holds data

/-- Routing also preserves the physical advice claims on arbitrary configured tables.
The sparse prologue consumes only the decoder and auxiliary pieces, with one rounded
domain per reserved opcode.
`crates/binary-jolt-verifier/src/bitz/sparse.rs::SparsePrologue::draw` -/
def PhysicalPendingSparseClaimsIff : Prop :=
  ∀ (sources : LeafSources) (schedule : ExponentSchedule sources.system.logBits)
    (placement : AdvicePlacement sources) (claims : ExponentClaims sources schedule)
    (data : sources.bundle.Data) (payload : schedule.AuxiliaryPayload),
    let tables := claims.sparseSources data payload
    (placement.ClaimsHold claims data payload ∧
      ∀ (index : ℕ) (block : Records.Block), sources.layout.classBlocks[index]? = some block →
        ∀ record < 2 ^ block.logCapacity,
          Records.SparseChecksHold block.opcode (tables.records index record)) ↔
    claims.sparseShape.SparseRelationsHold claims.prologueInput tables ∧
      (∀ claim ∈ claims.native, claim.Holds data) ∧
      ∀ claim ∈ claims.advice, claim.value = placement.tensorValue claim data

-- CHECK: crates/binary-jolt-verifier/src/grinding/coverage/bitz.rs::PhaseTable::append_exponent_rows
-- prices the checked chain. The plan's row rank must agree with the largest row exponent.
/-- Every level chain accepted by the ledger gives the exponent protocol the same schedule.
The column, slot and row logarithms agree with the dimensions computed from the plan.
On every transcript the challenges cost exactly the ledger prices in order. An empty column
or slot point contributes no entry. The check on the levels and rank suffices because these
prices do not depend on the choice of prime or the layout.
`crates/binary-jolt-verifier/src/bitz/plan/geometry.rs::Levels::chain`,
`crates/binary-jolt-verifier/src/grinding/coverage/bitz.rs::PhaseTable::append_exponent_rows` -/
def ExponentLedgerEq : Prop :=
  ∀ (plan : Spec.BitzPlan), plan.toExponentSchedule.isSome →
    ∃ schedule : ExponentSchedule plan.logBits,
      plan.toExponentSchedule = some schedule ∧ ExponentSchedule.ofPlan? plan = some schedule ∧
      schedule.planLevels = plan.levels ∧ schedule.maxRowLog = plan.maxRows ∧
      schedule.maxColumnLog = (plan.levels.map fun level => level.vars - level.rows).foldr max 0 ∧
      schedule.slotLog = Nat.size (2 * plan.levels.length - 2) ∧
      schedule.rowLog = (let rows := if 1 < plan.levels.length then max plan.maxRows 7 else plan.maxRows
                         rows + rows % 2) ∧
      ∀ (sources : LeafSources)
        (transcript : OracleTranscript (exponentFrontProtocolSpec schedule sources)),
        exponentChallengeErrors schedule sources transcript =
          (Ledger.exponentPhases plan).map Ledger.Phase.error

/-! ### The exponent argument -/

/-- **Perfect completeness of the exponent argument**. Suppose the bit query is true and its
modulus is positive and admitted. Then the verifier accepts every run of the honest prover.
Every pending claim holds on the configured records and the honest auxiliary payload. -/
def ExponentFrontPerfectlyComplete : Prop :=
  ∀ (sources : LeafSources) (schedule : ExponentSchedule sources.system.logBits),
    Choreo.PerfectlyComplete (exponentFront sources schedule)
      (exponentRelation sources schedule)
      {output | output.1 ∈ exponentClaimsLanguage sources schedule}

/-- **Round-by-round soundness of the exponent argument**, with uniform challenges. The error
of each challenge is given by `exponentFrontRoundError`. The errors are $C/2^{128}$ for
$\kappa$, $s/2^{128}$ for $\sigma$, $4/2^{128}$ per layer round, $2/2^{128}$ per selector and
$1/2^{128}$ for the equation coefficients. Suppose the bit query is false on the configured
records. The verifier then outputs pending claims that hold on those records and the committed
payload only if some challenge is bad. -/
def ExponentFrontRoundByRoundSound : Prop :=
  ∀ (sources : LeafSources) (schedule : ExponentSchedule sources.system.logBits),
    (Choreo.oracleVerifier (exponentFront sources schedule)).rbrSoundness
      {input | (input.1, sources.bitsOf input.2) ∈ bitQueryLanguage sources.system}
      (exponentClaimsLanguage sources schedule)
      (exponentFrontRoundError schedule sources)

/-- **Round-by-round knowledge soundness of the exponent argument**. The relations are the
languages of `ExponentFrontRoundByRoundSound` with an empty auxiliary witness, and the errors
are the same. The bits and the tables are attached as oracle data. -/
def ExponentFrontKnowledgeSound : Prop :=
  ∀ (sources : LeafSources) (schedule : ExponentSchedule sources.system.logBits),
    (Choreo.oracleVerifier (exponentFront sources schedule)).rbrKnowledgeSoundness
      (fun input (_ : Unit) =>
        (input.1, sources.bitsOf input.2) ∈ bitQueryLanguage sources.system)
      (fun _ _ output (_ : Unit) => output ∈ exponentClaimsLanguage sources schedule)
      (exponentFrontRoundError schedule sources)

/-- **Round-by-round soundness with the actual advice tensors**. Take arbitrary committed
data. A false first-level product, parity or combined target then requires a bad challenge to
reach true pending claims. For a narrow interleaved word, the input language reads the even
cell of each logical bit pair and ignores the odd cell. Other layouts read every in-range cell.
Consider tables that project the advice records. On them,
`AdviceQueryIff` and `AdviceClaimsIff` identify the input and output languages with the
logical languages of `ExponentFrontRoundByRoundSound`. The prime and modulus premises stay
the same. No odd-cell condition and no extra error term enter.
`crates/binary-jolt-verifier/src/bitz/front.rs::advice_claims`,
`crates/binary-jolt-verifier/src/bitz/exponent/batch.rs::Batch::combine_opened` -/
def PhysicalExponentFrontRoundByRoundSound : Prop :=
  ∀ (sources : LeafSources) (schedule : ExponentSchedule sources.system.logBits)
    (placement : AdvicePlacement sources),
    (Choreo.oracleVerifier (exponentFront sources schedule)).rbrSoundness
      (placement.queryLanguage schedule) (placement.outputLanguage schedule)
      (exponentFrontRoundError schedule sources)

/-- **Round-by-round soundness for the logical languages on projecting tables**. The verifier
and the round errors are those of `PhysicalExponentFrontRoundByRoundSound`. On a table that
projects the advice records with a positive admitted prime, the input language is the logical
bit query. On an output whose configured table projects the advice records, the output
language is the logical pending claims. Elsewhere both languages keep the physical reads.
`crates/binary-jolt-verifier/src/bitz/front.rs::advice_claims`,
`crates/binary-jolt-verifier/src/bitz/exponent/batch.rs::Batch::combine_opened` -/
def ProjectedExponentFrontRoundByRoundSound : Prop :=
  ∀ (sources : LeafSources) (schedule : ExponentSchedule sources.system.logBits)
    (placement : AdvicePlacement sources),
    (Choreo.oracleVerifier (exponentFront sources schedule)).rbrSoundness
      (placement.projectedQueryLanguage schedule) (placement.projectedOutputLanguage schedule)
      (exponentFrontRoundError schedule sources)

/-- Round-by-round knowledge soundness for the same physical reads. The configured
table and auxiliary payload are oracle data, leaving no additional witness. -/
def PhysicalExponentFrontKnowledgeSound : Prop :=
  ∀ (sources : LeafSources) (schedule : ExponentSchedule sources.system.logBits)
    (placement : AdvicePlacement sources),
    (Choreo.oracleVerifier (exponentFront sources schedule)).rbrKnowledgeSoundness
      (fun input (_ : Unit) => input ∈ placement.queryLanguage schedule)
      (fun _ _ output (_ : Unit) => output ∈ placement.outputLanguage schedule)
      (exponentFrontRoundError schedule sources)

/-! ### The whole front -/

/-- The front with Rust's prime source preserves the previous statement and the configured
oracle data on every transcript. The optional auxiliary commitment only extends the bundle. -/
def FullBitzFrontPreserves : Prop :=
  ∀ (sources : LeafSources) (schedule : ExponentSchedule sources.system.logBits)
    (context : FullFrontContext sources) (source : PrimeSource) (stage : context.Stage)
    (data : sources.bundle.Data)
    (transcript : OracleTranscript
      (fullBitzFrontProtocolSpec source sources.system schedule sources)),
    let evaluation := (fullBitzFront sources schedule context source stage).eval data transcript
    evaluation.2.1.previous = stage ∧
      configuredData sources schedule schedule.hasAuxiliary evaluation.2.2 = data

/-- The front with the ideal sampler preserves the previous statement and the configured
oracle data on every transcript. The optional auxiliary commitment only extends the bundle. -/
def IdealFullBitzFrontPreserves : Prop :=
  ∀ (sources : LeafSources) (schedule : ExponentSchedule sources.system.logBits)
    (context : FullFrontContext sources) (interval : SamplingInterval) (stage : context.Stage)
    (data : sources.bundle.Data)
    (transcript : OracleTranscript
      (idealFullBitzFrontProtocolSpec interval sources.system schedule sources)),
    let evaluation := (idealFullBitzFront sources schedule context interval stage).eval data transcript
    evaluation.2.1.previous = stage ∧
      configuredData sources schedule schedule.hasAuxiliary evaluation.2.2 = data

/-- Once Rust's sampler returns the specified allowed prime, the two fronts agree on
all checks passing and on the entire output. The output includes the record point, the bit
query, the claims and the oracle data. Both runs use the same preceding statement, modular moves
and arbitrary exponent transcript, including the auxiliary payload when present. -/
def FullBitzFrontEvalAgreesIdeal : Prop :=
  ∀ (sources : LeafSources) (schedule : ExponentSchedule sources.system.logBits)
    (context : FullFrontContext sources) (interval : SamplingInterval) (work : SamplerWork)
    (draws : RawDraws) (prime : AllowedPrime interval),
    drawPrime interval work draws = .ok prime.val →
    ∀ (stage : context.Stage) (data : sources.bundle.Data)
      (modular : OracleTranscript (modularFrontProtocolSpec sources.system))
      (exponent : OracleTranscript (exponentFrontProtocolSpec schedule sources)),
      let rustRun := (fullBitzFront sources schedule context (.sampled interval work) stage).eval data
        (Generic.Transcript.append (bitzFrontProtocolSpec (.sampled interval work) sources.system)
          (fun _ => exponentFrontProtocolSpec schedule sources)
          (Generic.Transcript.append (primeProtocolSpec (.sampled interval work))
            (fun _ => modularFrontProtocolSpec sources.system) ⟨draws, ⟨⟩⟩ modular) exponent)
      let idealRun := (idealFullBitzFront sources schedule context interval stage).eval data
        (Generic.Transcript.append (idealBitzFrontProtocolSpec interval sources.system)
          (fun _ => exponentFrontProtocolSpec schedule sources)
          (Generic.Transcript.append (idealPrimeProtocolSpec interval)
            (fun _ => modularFrontProtocolSpec sources.system) ⟨prime, ⟨⟩⟩ modular) exponent)
      rustRun.2 = idealRun.2 ∧
        ((∀ check ∈ rustRun.1, check.holds = true) ↔ ∀ check ∈ idealRun.1, check.holds = true)

/-- **Completeness of the whole front with Rust's prime source**, in ArkLib's sense with uniform
challenges. Suppose the carried claims and the integer equations hold and the schedule admits
every prime of the source. The honest run then succeeds with true pending claims except with
probability `primeAbortProbability`, the sampler's abort probability (zero for a fixed prime). -/
def FullBitzFrontComplete : Prop :=
  ∀ (sources : LeafSources) (schedule : ExponentSchedule sources.system.logBits)
    (context : FullFrontContext sources) (source : PrimeSource),
    schedule.AdmitsSource source →
    (Choreo.oracleReduction (fullBitzFront sources schedule context source)).completeness
      (.ofStateless ⟨Choreo.uniformDraw (fullBitzFrontProtocolSpec source sources.system schedule sources)⟩)
      {input | input.1 ∈ FullFrontContext.inputLanguage sources context}
      {output | output.1 ∈ FullFrontContext.outputLanguage sources schedule context}
      (primeAbortProbability source)

/-- **Round-by-round soundness of the whole front with Rust's prime source**, with uniform
challenges. The error of each challenge is given by `fullBitzFrontRoundError`. The errors are
those of `bitzFrontRoundError`, then those of `exponentFrontRoundError`. If a carried claim or
an integer equation fails, acceptance with a true output requires a bad challenge. A fixed
prime must satisfy $2^D \le q$. A layout with a 64-bit block therefore needs the sampled
source. -/
def FullBitzFrontRoundByRoundSound : Prop :=
  ∀ (sources : LeafSources) (schedule : ExponentSchedule sources.system.logBits)
    (context : FullFrontContext sources) (source : PrimeSource),
    (∀ prime hPrime hLarge hFits, source = .fixed prime hPrime hLarge hFits →
      2 ^ sources.system.logBound ≤ prime) →
    (Choreo.oracleVerifier (fullBitzFront sources schedule context source)).rbrSoundness
      (FullFrontContext.inputLanguage sources context)
      (FullFrontContext.outputLanguage sources schedule context)
      (fullBitzFrontRoundError source sources.system schedule sources)

/-- **Round-by-round knowledge soundness of the whole front with Rust's prime source**. The
relations are the languages of `FullBitzFrontRoundByRoundSound` with an empty auxiliary
witness, and the errors are the same. -/
def FullBitzFrontKnowledgeSound : Prop :=
  ∀ (sources : LeafSources) (schedule : ExponentSchedule sources.system.logBits)
    (context : FullFrontContext sources) (source : PrimeSource),
    (∀ prime hPrime hLarge hFits, source = .fixed prime hPrime hLarge hFits →
      2 ^ sources.system.logBound ≤ prime) →
    (Choreo.oracleVerifier (fullBitzFront sources schedule context source)).rbrKnowledgeSoundness
      (fun input (_ : Unit) => input ∈ FullFrontContext.inputLanguage sources context)
      (fun _ _ output (_ : Unit) => output ∈ FullFrontContext.outputLanguage sources schedule context)
      (fullBitzFrontRoundError source sources.system schedule sources)

/-- **Perfect completeness of the whole front with the ideal sampler**. Suppose the carried
claims and the integer equations hold and the schedule admits every prime of the interval.
Then every honest run succeeds with true pending claims. -/
def IdealFullBitzFrontPerfectlyComplete : Prop :=
  ∀ (sources : LeafSources) (schedule : ExponentSchedule sources.system.logBits)
    (context : FullFrontContext sources) (interval : SamplingInterval),
    schedule.AdmitsInterval interval →
    Choreo.PerfectlyComplete (idealFullBitzFront sources schedule context interval)
      {input | input.1 ∈ FullFrontContext.inputLanguage sources context}
      {output | output.1 ∈ FullFrontContext.outputLanguage sources schedule context}

/-- **Round-by-round soundness of the whole front with the ideal sampler**, with uniform
challenges and the errors of `idealFullBitzFrontRoundError`. -/
def IdealFullBitzFrontRoundByRoundSound : Prop :=
  ∀ (sources : LeafSources) (schedule : ExponentSchedule sources.system.logBits)
    (context : FullFrontContext sources) (interval : SamplingInterval),
    (Choreo.oracleVerifier (idealFullBitzFront sources schedule context interval)).rbrSoundness
      (FullFrontContext.inputLanguage sources context)
      (FullFrontContext.outputLanguage sources schedule context)
      (idealFullBitzFrontRoundError interval sources.system schedule sources)

/-- **Round-by-round knowledge soundness of the whole front with the ideal sampler**, with an
empty auxiliary witness and the errors of `IdealFullBitzFrontRoundByRoundSound`. -/
def IdealFullBitzFrontKnowledgeSound : Prop :=
  ∀ (sources : LeafSources) (schedule : ExponentSchedule sources.system.logBits)
    (context : FullFrontContext sources) (interval : SamplingInterval),
    (Choreo.oracleVerifier
        (idealFullBitzFront sources schedule context interval)).rbrKnowledgeSoundness
      (fun input (_ : Unit) => input ∈ FullFrontContext.inputLanguage sources context)
      (fun _ _ output (_ : Unit) => output ∈ FullFrontContext.outputLanguage sources schedule context)
      (idealFullBitzFrontRoundError interval sources.system schedule sources)

end BinaryJoltQed.Piop.Integer
