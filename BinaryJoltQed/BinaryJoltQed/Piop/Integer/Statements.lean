import BinaryJoltQed.Piop.Integer.Defs.Composition
import BinaryJoltQed.Piop.Integer.Defs.Replay
import BinaryJoltQed.Piop.Integer.Defs.Stage
import BinaryJoltQed.Verifier.Stages.Arithmetic

/-!
# Statements about the front of the integer argument

This file states the properties of the prime sampler, the security of the front of the integer
argument (ArkLib completeness, round-by-round soundness and round-by-round knowledge soundness),
the relation between Rust's prime sampler and the ideal sampler, the presence of the front in the
executable proof record, and what the integer language means for M records. Every statement is a
`def … : Prop`; the proofs are in `Piop/Integer/Proofs/`.

Soundness is of the interactive protocol with uniform challenges. The Fiat–Shamir transform, the
hash sponge, grinding and the commitment to the bits are outside these statements.

## Main definitions

The prime-field prefixes are `bitzFront` and `idealBitzFront`. The configured fronts
`IntegerStage.bitzFront` and `IntegerStage.idealBitzFront` continue through the exponent
checks to decoder, native, advice and auxiliary claims.

## Main results

The index below includes the companion statement files. Soundness and knowledge
soundness are round by round. Each uses the ledger of the indicated protocol.

### Prime sampling

* `DrawPrimeHitLe` bounds the probability of hitting a specified prime set.
* `DrawPrimeCompositeLe` bounds composite acceptance.
* `DrawPrimeRangeAbortLe` bounds rejection sampling exhaustion.
* `DrawPrimeCandidateAbortLe` bounds candidate exhaustion.
* `DrawPrimeCapAbortLe` bounds all sampling cap failures together.
* `DrawPrimeWorkAbortFree` rules out work failure with the worst-case allowance.
* `DrawPrimeInInterval` locates every returned candidate in the interval.
* `SampledPrimeDominatedByIdeal` bounds genuine returns by ideal sampling.
* `PrimeAbortProbabilitySplit` separates work failures from cap failures.
* `DrawPrimeWithUseAgrees` checks the draw counter against the sampler.
* `DrawPrimeReadsPrefix` shows unused draws cannot affect a return.

### The published schedule

* `ProthPrimesPrime` asserts primality of the twelve fixed moduli.
* `PublishedPrimeCountFloorsDense` checks the density implied by the published floors.
* `PrimeScheduleModulusFits` bounds every returned modulus by the row limit.
* `PrimeScheduleFixedLifts` shows the fixed modulus exceeds the residual bound.
* `PrimeScheduleSampledDense` identifies the sampled interval and meter.
* `PrimeScheduleChargesLe` bounds each raw draw by one permutation.
* `PrimeScheduleCapAbortLe` bounds cap failure for published intervals.
* `PrimeScheduleAffordableReturnGt` bounds genuine success given 34,612 weight units.
* `PrimeScheduleAbortLe` bounds abort probability under the same allowance.
* `HonestNonceSearchFailureLt` bounds failure over independent nonce trials.

### Reduction modulo a prime

* `DecodeWideAtomLe` bounds the mass of a single residue.
* `NonzeroResidualPrimeFactorsLe` bounds the number of large prime divisors.
* `IdealPrimeDividesLe` bounds the chance of hiding a nonzero residual.
* `ModularEquationsLiftOfLarge` lifts modular equations when the prime is large enough.

### Prefixes, planned front and zero M capacity

* `ModularFrontPerfectlyComplete` gives perfect completeness at a fixed modulus.
* `BitzFrontComplete` charges the sampled prefix only for aborts.
* `IdealBitzFrontPerfectlyComplete` gives perfect completeness with ideal sampling.
* `ModularFrontRoundByRoundSound` gives soundness at a fixed modulus.
* `ModularFrontKnowledgeSound` gives knowledge soundness at a fixed modulus.
* `BitzFrontRoundByRoundSound` includes the prime choice in prefix soundness.
* `BitzFrontKnowledgeSound` includes the prime choice in prefix knowledge soundness.
* `IdealBitzFrontRoundByRoundSound` gives soundness with ideal sampling.
* `IdealBitzFrontKnowledgeSound` gives knowledge soundness with ideal sampling.
* `PrimeScheduleFrontComplete` carries completeness through the planned exponent checks.
* `PrimeScheduleFrontRoundByRoundSound` charges the full planned front's challenges.
* `PrimeScheduleFrontKnowledgeSound` gives knowledge soundness with the same costs.
* `EmptyFrontPerfectlyComplete` preserves every honest input.
* `EmptyFrontRoundByRoundSound` preserves soundness without a draw.
* `EmptyFrontKnowledgeSound` preserves knowledge without a draw.

### Earlier claims and auxiliary data

* `FrontContextBitzFrontPreserves` preserves the earlier statement and oracles.
* `FrontContextIdealBitzFrontPreserves` preserves them under ideal sampling.
* `FrontContextBitzFrontComplete` lifts prefix completeness to the earlier claims.
* `FrontContextBitzFrontRoundByRoundSound` lifts prefix soundness to the earlier claims.
* `FrontContextBitzFrontKnowledgeSound` lifts prefix knowledge soundness to the earlier claims.
* `FrontContextIdealBitzFrontPerfectlyComplete` lifts ideal completeness to the earlier claims.
* `FrontContextIdealBitzFrontRoundByRoundSound` lifts ideal soundness to the earlier claims.
* `FrontContextIdealBitzFrontKnowledgeSound` lifts ideal knowledge soundness to the earlier claims.
* `AuxiliarySendPreserves` keeps the old oracles alongside the new one.
* `AuxiliarySendPerfectlyComplete` identifies the honest table.
* `AuxiliarySendRoundByRoundSound` allows any table without changing earlier truths.
* `AuxiliarySendKnowledgeSound` preserves knowledge with an unrestricted table.

### Prefix replay and presence

* `BitzFrontReplayRefines` recovers the query and unused bytes from acceptance.
* `BitzFrontReplayComplete` replays every accepting prefix transcript.
* `BitzFrontEvalAgreesIdeal` compares prefix decisions at the same prime.
* `ArithmeticFrontPresentIffReserved` ties the front to the M capacities.

### The configured front in `StageStatements.lean`

* `PrefixComplete` gives an admissible query on honest runs.
* `PrefixRoundByRoundSound` reduces false equations to a false query.
* `PrefixKnowledgeSound` gives knowledge soundness for the same query.
* `PartialsComplete` identifies the query's honest partial sums.
* `PartialsRoundByRoundSound` preserves a false query under any table.
* `PartialsKnowledgeSound` preserves knowledge across the table send.
* `ExponentChecksComplete` opens the honest partials to true source claims.
* `ExponentChecksRoundByRoundSound` checks arbitrary tables against the pending query.
* `ExponentChecksKnowledgeSound` gives knowledge soundness through source binding.
* `IdealStagePerfectlyComplete` gives perfect completeness through ideal source binding.
* `IdealStageRoundByRoundSound` charges all ideal front challenges.
* `IdealStageKnowledgeSound` gives knowledge soundness for the full ideal front.
* `PlannedReplayRefines` matches planned replay to the configured claims.
* `PrimitiveSourceValue` identifies each split with its primitive reads.
* `SourceSplitReconstructs` reconstructs the logical claim including padding.
* `ConfiguredFrontAgreesIdeal` compares both configured fronts at the same prime.

### Machine semantics in `ConfiguredStatements.lean`

* `MulDivClassEquationsSound` derives the ISA result for every M opcode.
* `MulDivClassEquationsComplete` checks the honest encoder for all thirteen operations.
* `IntegerArgumentExists` implements the machine's integer argument interface.
* `ConfiguredFormConstantAt` identifies slot constants in both layouts.
* `ConfiguredCoefficientAt` identifies bit weights in both layouts.
* `ConfiguredIntegerRecords` derives the integer obligation at every active row.
* `ConfiguredHonestRecords` constructs checked records from cycles of the right class.

### Hosted checks in `PhaseStatements.lean`

* `SparseInputOfFront` combines routed claims with the sparse record checks.
* `SparseBatchExists` realizes the sparse polynomials and wire sizes.
* `SparseInputOfPrologue` supplies host claims and separate sign checks.
* `IntegerMemberTermsAgree` identifies each terminal with its summand.
* `IntegerHostComplete` gives completeness for all integer batches.
* `IntegerHostRoundByRoundSound` charges the shared host ledger.
* `IntegerHostKnowledgeSound` gives knowledge soundness for the same batches.
* `SparseReplayRefines` recovers the sparse coordinates and auxiliary draws.
* `CoverageReplayRefines` recovers membership and source gathers.
* `PreparationReplayRefines` recovers pointer and read coefficients after coverage.
* `EmptyCoverageKnowledgeSound` excludes endpoints without a live table.
* `EmptyPreparationKnowledgeSound` requires full advice coverage without M records.
* `EmptyBridgeReplayRefines` checks both empty cases without consuming draws.
* `SparseRoutingExists` routes every configured split to the sparse phase.
* `RegisteredLeafValue` maps each native split to its virtual record claim.

### Cycle gathers in `CycleStatements.lean`

* `CycleMemberTermsAgree` reconstructs the terminal from native values and reads.
* `CycleInputOfPending` uses the slot residual as the cycle input.
* `RecordInputOfCycleOutput` passes authenticated reads and weights to record preparation.

### Arithmetic replay in `ReplayStatements.lean`

* `SamplerReplayExhausted` rejects missing bytes before reporting a later abort.
* `ArithmeticFrontReplayRefines` matches accepted draws and claims through source binding.
* `AbsentFrontReplayRefines` preserves both stream and oracles for an absent front.
* `FullLogicalFrontEvalAgreesIdeal` compares both logical fronts at the same prime.

### Shared rounds in `HostedReplayStatements.lean`

* `HostReplayRefines` recovers host draws, terminal values and residuals.
* `PrefixReplayRefines` recovers the absorbed native exit and pending residual.

### Placement and sparse registration

* `HonestPlacementProjects` identifies decoded ranks, flags and positions on the placed witness.
* `HonestPlacementChecks` checks that witness's integer equations and sparse obligations.
* `HonestPlacementBridge` gives the global bridge facts for the same sheets.
* `HonestPlacementStage` identifies the stage's projection of those sheets.
* `RegisteredEndpointsExact` recovers primitive, sparse and direct sign claims from registration.
* `EndpointOrderExists` orders all registered sources for coverage.
* `CoverageInputOfEndpoints` combines native endpoints with membership.
* `IntegerClaimsExact` identifies pointer and advice evaluations including interleaved cells.
* `BridgeColumnClaimExact` recovers the folded read from the committed columns.

### Auxiliary payload and sparse draws

* `PhysicalCapacity` bounds the live tables by logical and physical capacity.
* `PayloadProjects` recovers every honest table and the zero tail.
* `OpeningReconstructs` interpolates the partials of an arbitrary full payload.
* `AuxiliaryHostEndpoint` identifies the optional opening at the physical point.
* `ConfiguredRouting` routes each split in catalogue order.
* `PrologueInputExact` equates the front output and the sparse input with carried claims.
* `ConfiguredPrologueComplete` preserves true claims through the prologue.
* `ConfiguredPrologueSound` charges just the sparse draws.
* `ConfiguredPrologueKnowledgeSound` gives knowledge soundness with the same error.

### One-level schedules and the common exponent checks

* `ExponentPrefixAgrees` compares all checks before source binding.
* `SingleChecksErase` removes the empty oracle and preserves checks.
* `SingleLanguageExact` transports the output relation to the original bundle.
* `SingleReplayRefines` recovers the split and unchanged data without a commitment.
* `SingleFrontComplete` charges only sampling aborts.
* `SingleFrontRoundByRoundSound` bounds error without an auxiliary send.
* `SingleFrontKnowledgeSound` gives knowledge soundness on the original bundle.
* `IdealSingleFrontComplete` gives perfect completeness under ideal sampling.
* `IdealSingleFrontRoundByRoundSound` bounds error for the ideal one-level front.
* `IdealSingleFrontKnowledgeSound` gives knowledge soundness for that front.

### Shared cycle draws

* `CycleResidualsAtStart` characterizes valid pointers, padding and coverage.
* `CycleResidualRootsLe` bounds the exceptional next draws by two.
* `SharedCycleDegrees` checks that every cycle round covers that degree.
* `SharedDigitsMatchPointer` evaluates the pointer by multiplying digit evaluations.
* `CycleResidualsAtExit` identifies the pointwise record preparation inputs.
* `SharedCycleComplete` gives the honest output for every cycle point.
* `SharedCycleRoundByRoundSound` charges the host ledger for the shared draws.
* `SharedCycleKnowledgeSound` gives knowledge soundness with the same ledger.
* `BridgeHoldsOfSharedCycle` recovers the global decoded bridge obligations.

### Executable refinement under the decoder and transcript contracts

* `ExecutableFrontRefines` recovers the stream, transcript actions, split and optional commitment.
* `ExecutableFieldRefines` identifies the decoded field actions and their unused suffix.
* `ExecutableHostRefines` recovers the hosted messages and terminal claims.
* `ExecutablePrefixRefines` recovers the slot exit and residual.
* `ExecutableCoverageRefines` identifies the proof's membership draws and source coefficients.
* `ExecutableClosingRefines` recovers record preparation from the proof's closing segment.
-/

namespace BinaryJoltQed.Piop.Integer

open scoped ENNReal
open Interactive Interaction OracleComp
open BinaryJoltQed.Bytecode BinaryJoltQed.Verifier BinaryJoltQed.Verifier.Stages.Arithmetic

/-! ### The prime sampler -/

/-- **Rust's sampler returns a given set of primes rarely.** For any finite set $B$ of primes, the
probability on uniform raw draws that `drawPrime` returns a prime of $B$ is at most
$|B| / P_{\mathrm{lower}}$. Each prime of the interval is returned with probability at most
$1/\#\{\text{primes in } [L, U)\} \le 1/P_{\mathrm{lower}}$, since the sampler returns the first
candidate that passes and every prime passes. -/
def DrawPrimeHitLe : Prop :=
  ∀ (interval : SamplingInterval) (work : SamplerWork) (primes : Finset ℕ),
    Pr{let draws ← $ᵗ RawDraws}[∃ prime ∈ primes, prime.Prime ∧
        drawPrime interval work draws = .ok prime] ≤
      (primes.card : ℝ≥0∞) / interval.primeCountLower

/-- **Rust's sampler returns a composite with probability at most $2^{-128}$.** Each of at most
4,096 composite candidates passes 70 independent strong tests with probability at most $4^{-70}$,
and $4096 \cdot 4^{-70} = 2^{-128}$. -/
def DrawPrimeCompositeLe : Prop :=
  ∀ (interval : SamplingInterval) (work : SamplerWork),
    Pr{let draws ← $ᵗ RawDraws}[∃ value, ¬ value.Prime ∧
        drawPrime interval work draws = .ok value] ≤ ((2 : ℝ≥0∞) ^ 128)⁻¹

/-- **The range-attempt cap aborts with probability at most $4096 \cdot 71 \cdot 2^{-256}$.** Each
rejection draw keeps $\lceil \log_2 \mathit{bound} \rceil$ bits, so each attempt fails with
probability below $1/2$ and 256 attempts all fail with probability below $2^{-256}$; a run makes at
most $4096 \cdot 71$ rejection draws (spec section 9.2). -/
def DrawPrimeRangeAbortLe : Prop :=
  ∀ (interval : SamplingInterval) (work : SamplerWork),
    Pr{let draws ← $ᵗ RawDraws}[drawPrime interval work draws = .error .rangeAttempts] ≤
      (4096 * 71 : ℝ≥0∞) * ((2 : ℝ≥0∞) ^ 256)⁻¹

/-- **The candidate cap aborts with probability at most $(44/45)^{4096}$** when the interval is
dense in primes: at most 45 odd values per prime counted by $P_{\mathrm{lower}}$ (spec section
9.2). Each candidate is a prime, which passes, with probability at least $1/45$. -/
def DrawPrimeCandidateAbortLe : Prop :=
  ∀ (interval : SamplingInterval) (work : SamplerWork),
    interval.oddCount ≤ 45 * interval.primeCountLower →
    Pr{let draws ← $ᵗ RawDraws}[drawPrime interval work draws = .error .candidates] ≤
      ((44 : ℝ≥0∞) / 45) ^ 4096

/-- **The range, raw-draw and candidate caps together abort with probability at most
$2^{-128}$** for a dense interval (spec section 9.2, the certificate for the raw-draw cap of
19,788). -/
def DrawPrimeCapAbortLe : Prop :=
  ∀ (interval : SamplingInterval) (work : SamplerWork),
    interval.oddCount ≤ 45 * interval.primeCountLower →
    Pr{let draws ← $ᵗ RawDraws}[drawPrime interval work draws = .error .rangeAttempts ∨
        drawPrime interval work draws = .error .rawDraws ∨
        drawPrime interval work draws = .error .candidates] ≤ ((2 : ℝ≥0∞) ^ 128)⁻¹

/-- **A work meter with the worst-case allowance never aborts.** An auxiliary lemma: Rust's meter
never has the worst-case allowance (`SamplerWork.worstCase`), and the bound for Rust's meter is
`PrimeScheduleAffordableReturnGt`. -/
def DrawPrimeWorkAbortFree : Prop :=
  ∀ (interval : SamplingInterval) (work : SamplerWork),
    work.worstCase ≤ work.allowance →
    ∀ draws : RawDraws, drawPrime interval work draws ≠ .error .work

/-- **Rust's sampler returns an odd value of the interval.** -/
def DrawPrimeInInterval : Prop :=
  ∀ (interval : SamplingInterval) (work : SamplerWork) (draws : RawDraws) (value : ℕ),
    drawPrime interval work draws = .ok value →
      interval.low ≤ value ∧ value < interval.high ∧ Odd value

/-- **Rust's sampler is dominated by the ideal sampler on primes.** For every set $S$ of integers,
the probability on uniform raw draws that `drawPrime` returns a prime in $S$ is at most the
probability that a uniform prime of the interval lies in $S$. This is the refinement that carries
the soundness of the ideal sampler to Rust's sampler; Rust's error adds the composite mass of
`DrawPrimeCompositeLe`. -/
def SampledPrimeDominatedByIdeal : Prop :=
  ∀ (interval : SamplingInterval) (work : SamplerWork) (event : Set ℕ),
    Pr{let draws ← $ᵗ RawDraws}[∃ prime ∈ event, prime.Prime ∧
        drawPrime interval work draws = .ok prime] ≤
      Pr{let prime ← $ᵗ AllowedPrime interval}[prime.val ∈ event]

/-- **The sampler aborts at a cap or on the meter, never both.** The abort probability of a
sampled source is the probability of a cap abort plus the probability of a work abort. -/
def PrimeAbortProbabilitySplit : Prop :=
  ∀ (interval : SamplingInterval) (work : SamplerWork),
    primeAbortProbability (.sampled interval work) =
      capAbortProbability interval work + workAbortProbability interval work

/-- **`drawPrimeWithUse` is `drawPrime` with the number of draws it read**, and that number is at
most the raw-draw cap. -/
def DrawPrimeWithUseAgrees : Prop :=
  ∀ (interval : SamplingInterval) (work : SamplerWork) (draws : RawDraws),
    drawPrime interval work draws = Prod.fst <$> drawPrimeWithUse interval work draws ∧
      ∀ prime drawsUsed, drawPrimeWithUse interval work draws = .ok (prime, drawsUsed) →
        drawsUsed ≤ rawDrawCap

/-- **The sampler reads only the prefix it uses.** If the sampler returns `prime` after reading
`drawsUsed` raw draws, it returns the same on the first `drawsUsed` draws padded with any others.
This is why pre-sampling all 19,788 draws (`primeProtocolSpec`) gives Rust's sampler, which
squeezes them one at a time. -/
def DrawPrimeReadsPrefix : Prop :=
  ∀ (interval : SamplingInterval) (work : SamplerWork) (draws padding : RawDraws)
    (prime drawsUsed : ℕ),
    drawPrimeWithUse interval work draws = .ok (prime, drawsUsed) →
      drawPrimeWithUse interval work (padRawDraws ((List.ofFn draws).take drawsUsed) padding) =
        .ok (prime, drawsUsed)

/-! ### The admitted prime schedule -/

/-- **The published intervals are dense in primes**: each has at most 45 odd values per prime
counted by its published floor. This is the density that the cap and work bounds of spec section
9.2 assume. -/
def PublishedPrimeCountFloorsDense : Prop :=
  ∀ (rank : Fin 12) (choice : Fin 5),
    (modulusHighAt rank - modulusLowAt rank choice) / 2 ≤ 45 * publishedPrimeCountFloor rank choice

/-- **The prime of an admitted schedule fits the exponent levels.** Every value the schedule's
source can return is odd, above $2^{64}$ and below $2^{128 - r_{\max}}$, as Rust's
`Levels::admits_modulus` and `Modulus::new` require.
`crates/binary-jolt-verifier/src/bitz/plan/geometry.rs::Levels::admits_modulus`,
`crates/binary-jolt-verifier/src/bitz/exponent/mod.rs::level_tensors` -/
def PrimeScheduleModulusFits : Prop :=
  ∀ (schedule : PrimeSchedule) (hProth : ProthPrimesPrime) (hCount : PublishedPrimeCountBound),
    ∀ prime ∈ (schedule.source hProth hCount).Outputs,
      Odd prime ∧ 2 ^ 64 < prime ∧ prime < 2 ^ (128 - schedule.rowExponent)

/-- **The fixed prime of an admitted schedule lifts the equations**: when the schedule uses the
fixed prime $q_0$, $2^D < q_0$, so `ModularEquationsLiftOfLarge` applies. -/
def PrimeScheduleFixedLifts : Prop :=
  ∀ (schedule : PrimeSchedule) (hProth : ProthPrimesPrime) (hCount : PublishedPrimeCountBound)
    (prime : ℕ) (hPrime : prime.Prime) (hLarge : 2 ^ 64 < prime) (hFits : prime < 2 ^ 128),
    schedule.source hProth hCount = .fixed prime hPrime hLarge hFits →
      2 ^ schedule.system.logBound < prime

/-- **The sampled interval of an admitted schedule is dense**: when the schedule samples, the
interval has at most 45 odd values per counted prime, and the meter is the schedule's. -/
def PrimeScheduleSampledDense : Prop :=
  ∀ (schedule : PrimeSchedule) (hProth : ProthPrimesPrime) (hCount : PublishedPrimeCountBound)
    (interval : SamplingInterval) (work : SamplerWork),
    schedule.source hProth hCount = .sampled interval work →
      interval.oddCount ≤ 45 * interval.primeCountLower ∧ work = schedule.samplerWork

/-- A 16-byte squeeze crosses the 128-byte rate at most once. The meter charges either
zero or one permutation per raw draw.
`crates/binary-jolt-verifier/src/bitz/prime/meter.rs::Meter::raw_draw` -/
def PrimeScheduleChargesLe : Prop :=
  ∀ (schedule : PrimeSchedule) (drawsUsed : ℕ),
    schedule.samplerWork.rawDraw drawsUsed ≤ permutationCharge

/-- **The caps of an admitted schedule's sampler abort with probability at most $2^{-128}$**:
`DrawPrimeCapAbortLe` for the published interval, which is dense. -/
def PrimeScheduleCapAbortLe : Prop :=
  ∀ (schedule : PrimeSchedule) (hCount : PublishedPrimeCountBound),
    capAbortProbability (publishedInterval hCount schedule.rank schedule.choice)
      schedule.samplerWork ≤ ((2 : ℝ≥0∞) ^ 128)⁻¹

/-- **One sampler run returns a genuine prime with probability above $0.7445$** if the meter
still allows 34,612 weight units after the projection grind. The first 70 candidates
contain a prime except with probability at most $(44/45)^{70}$. Counting whole periods of the
odd primes through 79 and bounding the last incomplete period gives sieve survival below $0.25$
on every published interval. Subtracting the prime density leaves less than $0.23$ probability
of a surviving composite per candidate.

At $z = 7/5$, the probability of more than 36 composite tests is at most
$(0.77 + 0.23 \cdot 3z/(4-z))^{70}/z^{37} < 0.04146$. Each range attempt succeeds with
probability at least $1/2$, so the chance that $70 + 36 + 70$ range draws need more than 440
attempts is below $0.000151$. After the range-cap and composite errors the success probability
still exceeds $0.7509$. Each strong test costs at most 167 products. The 440 squeezes cross
at most 55 rate boundaries. The total charge is at
most $70 \cdot 55 + 106 \cdot 167 \cdot 1.64 + 55 \cdot 30.6 = 34564.28$.
`crates/binary-jolt-verifier/src/bitz/prime/meter.rs::Meter::strong_test` -/
def PrimeScheduleAffordableReturnGt : Prop :=
  ∀ (schedule : PrimeSchedule) (hCount : PublishedPrimeCountBound),
    34612 * meterScale ≤ schedule.samplerWork.allowance →
      (7445 / 10000 : ℝ≥0∞) < Pr{let draws ← $ᵗ RawDraws}[AffordableGenuineReturn
        (publishedInterval hCount schedule.rank schedule.choice) schedule.samplerWork draws]

/-- **The prime source aborts with probability at most $0.2555$** when at least 34,612 weight
units remain for sampling. The error is zero for a fixed prime and at most $1 - 0.7445$ for a
sampled prime by
`PrimeScheduleAffordableReturnGt`. With a positive projection grind, the honest prover retries
over nonces (`HonestNonceSearchFailureLt`). -/
def PrimeScheduleAbortLe : Prop :=
  ∀ (schedule : PrimeSchedule) (hProth : ProthPrimesPrime) (hCount : PublishedPrimeCountBound),
    34612 * meterScale ≤ schedule.samplerWork.allowance →
      primeAbortProbability (schedule.source hProth hCount) ≤ 2555 / 10000

/-- **The honest prover's nonce search fails with probability below $2^{-137}$** (spec section
9.2). With $g > 0$ projection grind bits, the prover tries the $2^{g + 7}$ legal nonces; each
nonce passes the grind independently with probability $2^{-g}$ (here: its uniform $g$-bit check is
zero) and gives independent raw draws. The search fails when no nonce both passes and gives a
genuine prime within the meter, with probability at most
$(1 - 2^{-g} p)^{2^{g+7}} \le e^{-128 p} < 2^{-137}$. -/
def HonestNonceSearchFailureLt : Prop :=
  ∀ (schedule : PrimeSchedule) (hCount : PublishedPrimeCountBound),
    0 < schedule.projectionGrindBits →
    34612 * meterScale ≤ schedule.samplerWork.allowance →
      Pr{let draws ← $ᵗ (Fin (2 ^ (schedule.projectionGrindBits + 7)) → RawDraws)
          let checks ← $ᵗ (Fin (2 ^ (schedule.projectionGrindBits + 7)) →
            Fin (2 ^ schedule.projectionGrindBits))}[∀ nonce, ¬ (checks nonce = 0 ∧
          AffordableGenuineReturn (publishedInterval hCount schedule.rank schedule.choice)
            schedule.samplerWork (draws nonce))] <
        ((2 : ℝ≥0∞) ^ 137)⁻¹

/-! ### Number theory of the prime -/

/-- **The atom of a wide draw.** For a modulus $q \ge 1$, the remainder modulo $q$ of a uniform
320-bit draw takes any given value with probability at most $1/q + 2^{-320}$. -/
def DecodeWideAtomLe : Prop :=
  ∀ (prime : ℕ) (residue : ZMod prime), 0 < prime →
    Pr{let draw ← $ᵗ WideDraw}[decodeWide prime draw = residue] ≤
      (prime : ℝ≥0∞)⁻¹ + ((2 : ℝ≥0∞) ^ 320)⁻¹

/-- **A nonzero residual has few large prime factors.** A nonzero integer below $2^D$ in absolute
value has at most `primeFactorCap` $L$ $D$ distinct prime factors at least $L$, for $L \ge 2$. -/
def NonzeroResidualPrimeFactorsLe : Prop :=
  ∀ (low logBound : ℕ) (residual : ℤ), 2 ≤ low → residual ≠ 0 →
    |residual| < 2 ^ logBound →
    ((residual.natAbs.primeFactors).filter (low ≤ ·)).card ≤ primeFactorCap low logBound

/-- **The ideal sampler rarely divides a nonzero residual.** A uniform prime of the interval
divides a nonzero integer below $2^D$ in absolute value with probability at most
$k / P_{\mathrm{lower}}$, $k$ = `primeFactorCap` $L$ $D$. -/
def IdealPrimeDividesLe : Prop :=
  ∀ (interval : SamplingInterval) (logBound : ℕ) (residual : ℤ), residual ≠ 0 →
    |residual| < 2 ^ logBound →
    Pr{let prime ← $ᵗ AllowedPrime interval}[(prime.val : ℤ) ∣ residual] ≤
      (primeFactorCap interval.low logBound : ℝ≥0∞) / interval.primeCountLower

/-- **A large modulus lifts the equations to the integers.** When $2^D \le q$, the equations hold
over $\mathbb{Z}$ once they hold modulo $q$, since every residual is below $2^D$ in absolute value.
This is the soundness of a fixed prime. -/
def ModularEquationsLiftOfLarge : Prop :=
  ∀ (system : IntegerSystem) (prime : ℕ) (bits : system.Bits),
    2 ^ system.logBound ≤ prime → ModularEquationsHold system prime bits →
      IntegerEquationsHold system bits

/-! ### Completeness -/

/-- **Perfect completeness of the front modulo $q$.** If the equations hold modulo $q$ and
$0 < q < 2^{128}$, the honest prover's run is accepted and its bit query is true. -/
def ModularFrontPerfectlyComplete : Prop :=
  ∀ system : IntegerSystem,
    Choreo.PerfectlyComplete (modularFront system) (modularRelation system)
      {output | output.1 ∈ bitQueryLanguage system}

/-- **Completeness of the front with Rust's prime source**, in ArkLib's sense with uniform
challenges: if the equations hold over $\mathbb{Z}$, the honest run is accepted with a true bit
query except with probability `primeAbortProbability`, the probability that the sampler aborts
(zero for a fixed prime). -/
def BitzFrontComplete : Prop :=
  ∀ (system : IntegerSystem) (source : PrimeSource),
    (Choreo.oracleReduction (bitzFront system source)).completeness
      (.ofStateless ⟨Choreo.uniformDraw (bitzFrontProtocolSpec source system)⟩)
      {input | input.1 ∈ integerLanguage system} {output | output.1 ∈ bitQueryLanguage system}
      (primeAbortProbability source)

/-- **Perfect completeness of the front with the ideal sampler.** If the equations hold over
$\mathbb{Z}$, every run of the honest prover is accepted with a true bit query. -/
def IdealBitzFrontPerfectlyComplete : Prop :=
  ∀ (system : IntegerSystem) (interval : SamplingInterval),
    Choreo.PerfectlyComplete (idealBitzFront system interval)
      {input | input.1 ∈ integerLanguage system} {output | output.1 ∈ bitQueryLanguage system}

/-! ### Soundness -/

/-- **Round-by-round soundness of the front modulo $q$**, for primes at least `primeLow`, with the
error of each challenge given by `modularFrontRoundError`: if the equations fail modulo a prime
$q \ge$ `primeLow`, the verifier accepts a true bit query only if some challenge is bad. -/
def ModularFrontRoundByRoundSound : Prop :=
  ∀ (system : IntegerSystem) (primeLow : ℕ),
    (Choreo.oracleVerifier (modularFront system)).rbrSoundness
      (soundModularLanguage system primeLow) (bitQueryLanguage system)
      (modularFrontRoundError system primeLow)

/-- **Round-by-round knowledge soundness of the front modulo $q$**, with the languages of
`ModularFrontRoundByRoundSound` as relations with an empty auxiliary witness and the same
errors. -/
def ModularFrontKnowledgeSound : Prop :=
  ∀ (system : IntegerSystem) (primeLow : ℕ),
    (Choreo.oracleVerifier (modularFront system)).rbrKnowledgeSoundness
      (fun input (_ : Unit) => input ∈ soundModularLanguage system primeLow)
      (fun _ _ output (_ : Unit) => output ∈ bitQueryLanguage system)
      (modularFrontRoundError system primeLow)

/-- **Round-by-round soundness of the front with Rust's prime source**, with uniform challenges
and the error of each challenge given by `bitzFrontRoundError`: $k/P_{\mathrm{lower}} + 2^{-128}$
for the raw draws of a sampled prime, then the errors of the front modulo $q$. If the equations
fail over $\mathbb{Z}$, the verifier accepts a true bit query only if some challenge is bad. A
fixed prime must satisfy $2^D \le q$. -/
def BitzFrontRoundByRoundSound : Prop :=
  ∀ (system : IntegerSystem) (source : PrimeSource),
    (∀ prime hPrime hLarge hFits, source = .fixed prime hPrime hLarge hFits →
      2 ^ system.logBound ≤ prime) →
    (Choreo.oracleVerifier (bitzFront system source)).rbrSoundness
      (integerLanguage system) (bitQueryLanguage system)
      (bitzFrontRoundError source system)

/-- **Round-by-round knowledge soundness of the front with Rust's prime source**, with the
languages of `BitzFrontRoundByRoundSound` as relations with an empty auxiliary witness (the bits
are attached as oracle data) and the same errors. -/
def BitzFrontKnowledgeSound : Prop :=
  ∀ (system : IntegerSystem) (source : PrimeSource),
    (∀ prime hPrime hLarge hFits, source = .fixed prime hPrime hLarge hFits →
      2 ^ system.logBound ≤ prime) →
    (Choreo.oracleVerifier (bitzFront system source)).rbrKnowledgeSoundness
      (fun input (_ : Unit) => input ∈ integerLanguage system)
      (fun _ _ output (_ : Unit) => output ∈ bitQueryLanguage system)
      (bitzFrontRoundError source system)

/-- **Round-by-round soundness of the front with the ideal sampler**, with uniform challenges and
the error of each challenge given by `idealBitzFrontRoundError`: $k/P_{\mathrm{lower}}$ for the
prime, then the errors of the front modulo $q$. -/
def IdealBitzFrontRoundByRoundSound : Prop :=
  ∀ (system : IntegerSystem) (interval : SamplingInterval),
    (Choreo.oracleVerifier (idealBitzFront system interval)).rbrSoundness
      (integerLanguage system) (bitQueryLanguage system)
      (idealBitzFrontRoundError interval system)

/-- **Round-by-round knowledge soundness of the front with the ideal sampler**, with an empty
auxiliary witness and the errors of `IdealBitzFrontRoundByRoundSound`. -/
def IdealBitzFrontKnowledgeSound : Prop :=
  ∀ (system : IntegerSystem) (interval : SamplingInterval),
    (Choreo.oracleVerifier (idealBitzFront system interval)).rbrKnowledgeSoundness
      (fun input (_ : Unit) => input ∈ integerLanguage system)
      (fun _ _ output (_ : Unit) => output ∈ bitQueryLanguage system)
      (idealBitzFrontRoundError interval system)

-- CHECK: crates/binary-jolt-verifier/src/bitz/plan/schedule.rs::ScheduleRequest::plan
-- fixes the maximum row exponent recovered by `selected_prime`.
-- crates/binary-jolt-verifier/src/bitz/prime/mod.rs::verify_planned uses that rank's source.
/-- **The planned front is complete through the decoder and normalized endpoints.**
Matching the largest row exponent ensures that every modulus fits every level.
The error is the sampler's abort probability. The bound $0.2555$ requires the
allowance in `PrimeScheduleAbortLe`. -/
def PrimeScheduleFrontComplete : Prop :=
  ∀ (stage : IntegerStage) (schedule : PrimeSchedule)
    (hProth : ProthPrimesPrime) (hCount : PublishedPrimeCountBound),
    stage.levels.maxRowLog = schedule.rowExponent →
    let source := schedule.source hProth hCount
    (Choreo.oracleReduction (stage.bitzFront source)).completeness
      (.ofStateless ⟨Choreo.uniformDraw
        (configuredProtocolSpec stage.levels stage.sources (bitzFrontProtocolSpec source stage.plan.system))⟩)
      {input | input.1 ∈ stage.inputLanguage} {output | output.1 ∈ stage.outputLanguage}
      (primeAbortProbability source)

-- CHECK: crates/binary-jolt-verifier/src/bitz/plan/schedule.rs::ScheduleRequest::plan
-- prices the frontier using the defect bound of the system identified by `selected_prime`.
-- crates/binary-jolt-verifier/src/bitz/prime/mod.rs::verify_planned uses the chosen source.
/-- **Round-by-round soundness of the planned front.** Using the stage's integer
system ensures that a fixed prime exceeds its defect bound. The ledger charges
both modular reductions and every exponent challenge. -/
def PrimeScheduleFrontRoundByRoundSound : Prop :=
  ∀ (stage : IntegerStage) (schedule : PrimeSchedule)
    (hProth : ProthPrimesPrime) (hCount : PublishedPrimeCountBound),
    schedule.system = stage.plan.system →
    let source := schedule.source hProth hCount
    (Choreo.oracleVerifier (stage.bitzFront source)).rbrSoundness
      stage.inputLanguage stage.outputLanguage
      (configuredError stage.levels stage.sources (bitzFrontProtocolSpec source stage.plan.system)
        (bitzFrontRoundError source stage.plan.system))

-- CHECK: crates/binary-jolt-verifier/src/bitz/plan/schedule.rs::ScheduleRequest::plan
-- chooses the source used by crates/binary-jolt-verifier/src/bitz/prime/mod.rs::verify_planned.
-- `selected_prime` supplies the same system equality as for round-by-round soundness.
/-- **Round-by-round knowledge soundness of the planned front.** The configured
witness and all auxiliary data are attached as oracles. The integer system and
errors are those of `PrimeScheduleFrontRoundByRoundSound`. -/
def PrimeScheduleFrontKnowledgeSound : Prop :=
  ∀ (stage : IntegerStage) (schedule : PrimeSchedule)
    (hProth : ProthPrimesPrime) (hCount : PublishedPrimeCountBound),
    schedule.system = stage.plan.system →
    let source := schedule.source hProth hCount
    (Choreo.oracleVerifier (stage.bitzFront source)).rbrKnowledgeSoundness
      (fun input (_ : Unit) => input ∈ stage.inputLanguage)
      (fun _ _ output (_ : Unit) => output ∈ stage.outputLanguage)
      (configuredError stage.levels stage.sources (bitzFrontProtocolSpec source stage.plan.system)
        (bitzFrontRoundError source stage.plan.system))

/-! ### Zero M capacity -/

/-- **The front of a proof with zero M capacity is perfectly complete** for every relation: the
statement and the oracles pass through and the verifier makes no check.
`crates/binary-jolt-verifier/src/bitz/front.rs::empty_front` -/
def EmptyFrontPerfectlyComplete : Prop :=
  ∀ (Stmt : Type) (bundle : OracleBundle) (relation : Set ((Stmt × bundle.Data) × Unit)),
    Choreo.PerfectlyComplete (emptyFront Stmt bundle) relation relation

/-- **The front of a proof with zero M capacity is round-by-round sound with error zero** for every
language: it has no challenge, and a false input stays false.
`crates/binary-jolt-verifier/src/bitz/front.rs::empty_front` -/
def EmptyFrontRoundByRoundSound : Prop :=
  ∀ (Stmt : Type) (bundle : OracleBundle) (language : Set (Stmt × bundle.Data)),
    (Choreo.oracleVerifier (emptyFront Stmt bundle)).rbrSoundness language language
      fun _ => 0

/-- **Round-by-round knowledge soundness of the front of a proof with zero M capacity**, with error
zero for every language as a relation with an empty auxiliary witness.
`crates/binary-jolt-verifier/src/bitz/front.rs::empty_front` -/
def EmptyFrontKnowledgeSound : Prop :=
  ∀ (Stmt : Type) (bundle : OracleBundle) (language : Set (Stmt × bundle.Data)),
    (Choreo.oracleVerifier (emptyFront Stmt bundle)).rbrKnowledgeSoundness
      (fun input (_ : Unit) => input ∈ language) (fun _ _ output (_ : Unit) => output ∈ language)
      fun _ => 0

/-! ### The front inside the verifier's stages -/

/-- **The front in the stage context preserves the carried claims.** On every transcript, the
output oracle data is the input data, and the stage data before the front reads back from the
output. So a carried claim holds after the front exactly when it held before. -/
def FrontContextBitzFrontPreserves : Prop :=
  ∀ (system : IntegerSystem) (context : FrontContext system) (source : PrimeSource)
    (stage : context.Stage) (data : context.bundle.Data)
    (transcript : OracleTranscript (bitzFrontProtocolSpec source system)),
    let evaluation := (context.bitzFront source stage).eval data transcript
    evaluation.2.2 = data ∧ context.restOf evaluation.2.1 = stage

/-- **The ideal front in the stage context preserves the carried claims**, as
`FrontContextBitzFrontPreserves`. -/
def FrontContextIdealBitzFrontPreserves : Prop :=
  ∀ (system : IntegerSystem) (context : FrontContext system) (interval : SamplingInterval)
    (stage : context.Stage) (data : context.bundle.Data)
    (transcript : OracleTranscript (idealBitzFrontProtocolSpec interval system)),
    let evaluation := (context.idealBitzFront interval stage).eval data transcript
    evaluation.2.2 = data ∧ context.restOf evaluation.2.1 = stage

/-- **Completeness of the front in the stage context**: from the input language (carried claims
and integer equations) to the output language (carried claims and a true pending bit query),
with the error `primeAbortProbability`. -/
def FrontContextBitzFrontComplete : Prop :=
  ∀ (system : IntegerSystem) (context : FrontContext system) (source : PrimeSource),
    (Choreo.oracleReduction (context.bitzFront source)).completeness
      (.ofStateless ⟨Choreo.uniformDraw (bitzFrontProtocolSpec source system)⟩)
      {input | input.1 ∈ context.inputLanguage} {output | output.1 ∈ context.outputLanguage}
      (primeAbortProbability source)

/-- **Round-by-round soundness of the front in the stage context**, from the input language to
the output language with the errors of `bitzFrontRoundError`. A fixed prime must satisfy
$2^D \le q$. -/
def FrontContextBitzFrontRoundByRoundSound : Prop :=
  ∀ (system : IntegerSystem) (context : FrontContext system) (source : PrimeSource),
    (∀ prime hPrime hLarge hFits, source = .fixed prime hPrime hLarge hFits →
      2 ^ system.logBound ≤ prime) →
    (Choreo.oracleVerifier (context.bitzFront source)).rbrSoundness
      context.inputLanguage context.outputLanguage
      (bitzFrontRoundError source system)

/-- **Round-by-round knowledge soundness of the front in the stage context**, with an empty
auxiliary witness and the errors of `FrontContextBitzFrontRoundByRoundSound`. -/
def FrontContextBitzFrontKnowledgeSound : Prop :=
  ∀ (system : IntegerSystem) (context : FrontContext system) (source : PrimeSource),
    (∀ prime hPrime hLarge hFits, source = .fixed prime hPrime hLarge hFits →
      2 ^ system.logBound ≤ prime) →
    (Choreo.oracleVerifier (context.bitzFront source)).rbrKnowledgeSoundness
      (fun input (_ : Unit) => input ∈ context.inputLanguage)
      (fun _ _ output (_ : Unit) => output ∈ context.outputLanguage)
      (bitzFrontRoundError source system)

/-- **Perfect completeness of the ideal front in the stage context.** -/
def FrontContextIdealBitzFrontPerfectlyComplete : Prop :=
  ∀ (system : IntegerSystem) (context : FrontContext system) (interval : SamplingInterval),
    Choreo.PerfectlyComplete (context.idealBitzFront interval)
      {input | input.1 ∈ context.inputLanguage} {output | output.1 ∈ context.outputLanguage}

/-- **Round-by-round soundness of the ideal front in the stage context**, with the errors of
`idealBitzFrontRoundError`. -/
def FrontContextIdealBitzFrontRoundByRoundSound : Prop :=
  ∀ (system : IntegerSystem) (context : FrontContext system) (interval : SamplingInterval),
    (Choreo.oracleVerifier (context.idealBitzFront interval)).rbrSoundness
      context.inputLanguage context.outputLanguage
      (idealBitzFrontRoundError interval system)

/-- **Round-by-round knowledge soundness of the ideal front in the stage context**, with an
empty auxiliary witness. -/
def FrontContextIdealBitzFrontKnowledgeSound : Prop :=
  ∀ (system : IntegerSystem) (context : FrontContext system) (interval : SamplingInterval),
    (Choreo.oracleVerifier (context.idealBitzFront interval)).rbrKnowledgeSoundness
      (fun input (_ : Unit) => input ∈ context.inputLanguage)
      (fun _ _ output (_ : Unit) => output ∈ context.outputLanguage)
      (idealBitzFrontRoundError interval system)

/-- **The auxiliary table preserves the statement and the earlier oracles**: on every transcript
the verifier makes no check, the statement passes through, and the earlier part of the output
oracle data is the input data. -/
def AuxiliarySendPreserves : Prop :=
  ∀ (Stmt : Type) (bundle : OracleBundle) (Table : Type) (interface : OracleInterface Table)
    (table : bundle.Data → Table) (statement : Stmt) (data : bundle.Data)
    (transcript : OracleTranscript (auxiliaryProtocolSpec Table interface)),
    let evaluation := (auxiliarySend Stmt bundle Table interface table statement).eval data
      transcript
    evaluation.1 = [] ∧ evaluation.2.1 = statement ∧ evaluation.2.2.1 = data

/-- **Perfect completeness of the auxiliary table**: an input in a language gives an output whose
statement and earlier oracles are in it, with exactly the computed table attached. -/
def AuxiliarySendPerfectlyComplete : Prop :=
  ∀ (Stmt : Type) (bundle : OracleBundle) (Table : Type) (interface : OracleInterface Table)
    (table : bundle.Data → Table) (language : Set (Stmt × bundle.Data)),
    Choreo.PerfectlyComplete (auxiliarySend Stmt bundle Table interface table)
      {input | input.1 ∈ language} {output | (output.1.1, output.1.2.1) ∈ language ∧
        output.1.2.2 = table output.1.2.1}

/-- **Round-by-round soundness of the auxiliary table with error zero**: it has no challenge, and
an input outside a language gives an output whose statement and earlier oracles are outside it.
The table itself is unconstrained here; the later openings check it. -/
def AuxiliarySendRoundByRoundSound : Prop :=
  ∀ (Stmt : Type) (bundle : OracleBundle) (Table : Type) (interface : OracleInterface Table)
    (table : bundle.Data → Table) (language : Set (Stmt × bundle.Data)),
    (Choreo.oracleVerifier (auxiliarySend Stmt bundle Table interface table)).rbrSoundness
      language {output | (output.1, output.2.1) ∈ language}
      fun _ => 0

/-- **Round-by-round knowledge soundness of the auxiliary table with error zero**, with an empty
auxiliary witness. -/
def AuxiliarySendKnowledgeSound : Prop :=
  ∀ (Stmt : Type) (bundle : OracleBundle) (Table : Type) (interface : OracleInterface Table)
    (table : bundle.Data → Table) (language : Set (Stmt × bundle.Data)),
    (Choreo.oracleVerifier (auxiliarySend Stmt bundle Table interface table)
      ).rbrKnowledgeSoundness
      (fun input (_ : Unit) => input ∈ language)
      (fun _ _ output (_ : Unit) => (output.1, output.2.1) ∈ language)
      fun _ => 0

/-! ### Refinement -/

/-- **The replay refines the `protocol` script.** If the replay of the front accepts the
messages on a stream of squeezed bytes, then:
* the stream is the raw draws it squeezed for the prime, then its wide draws in order, then the
  unused rest, so the first wide draw is the squeeze right after the prime's last raw draw;
* on the transcript of those messages and draws, with the prime's raw draws padded by any others,
  `bitzFront` passes every check, outputs the replay's bit query, and passes the bits through.
This follows `SpartanOuterRefines` (`Piop/SpartanOuter/Refinement.lean`). -/
def BitzFrontReplayRefines : Prop :=
  ∀ (system : IntegerSystem) (source : PrimeSource) (messages : FrontMessages system)
    (stream unused : List (Fin 256)) (result : FrontReplay system) (padding : RawDraws)
    (bits : (integerBitsOracle system).Data),
    (replayBitzFront system source messages).run stream = .ok (result, unused) →
      stream = encodeRawDraws result.primeDraws ++ encodeWideDraws result.draws.toList ++ unused ∧
      let evaluation := (bitzFront system source ()).eval bits
        (bitzFrontTranscript system source (padRawDraws result.primeDraws padding) messages
          result.draws)
      (∀ check ∈ evaluation.1, check.holds = true) ∧ evaluation.2.1 = result.output ∧
        evaluation.2.2 = bits

/-- **The replay accepts what the `protocol` script accepts.** If `bitzFront` passes every check
on the transcript of some raw draws, messages and wide draws, then the replay accepts the
messages on the stream of the raw draws the sampler read (a prefix of the raw draws), the wide
draws and any rest, with the script's bit query, and leaves the rest unread. -/
def BitzFrontReplayComplete : Prop :=
  ∀ (system : IntegerSystem) (source : PrimeSource) (messages : FrontMessages system)
    (raw : RawDraws) (draws : FrontDraws system) (unused : List (Fin 256))
    (bits : (integerBitsOracle system).Data),
    let evaluation := (bitzFront system source ()).eval bits
      (bitzFrontTranscript system source raw messages draws)
    (∀ check ∈ evaluation.1, check.holds = true) →
      ∃ primeDraws : List (Fin (2 ^ 128)), padRawDraws primeDraws raw = raw ∧
        (replayBitzFront system source messages).run
            (encodeRawDraws primeDraws ++ encodeWideDraws draws.toList ++ unused) =
          .ok (⟨primeDraws, draws, evaluation.2.1⟩, unused)

/-- **Rust's front and the ideal front agree once the prime is fixed.** If Rust's sampler returns
the prime $q$ on the raw draws, then on every transcript of the front modulo $q$ the two verifiers
output the same bit query and oracle data, and every check of Rust's front passes exactly when
every check of the ideal front passes. This compares two `protocol` scripts; the executable
replay is related to `bitzFront` by `BitzFrontReplayRefines`. -/
def BitzFrontEvalAgreesIdeal : Prop :=
  ∀ (system : IntegerSystem) (interval : SamplingInterval) (work : SamplerWork)
    (draws : RawDraws) (prime : AllowedPrime interval),
    drawPrime interval work draws = .ok prime.val →
    ∀ (bits : (integerBitsOracle system).Data)
      (rest : OracleTranscript (modularFrontProtocolSpec system)),
      let rustRun := (bitzFront system (.sampled interval work) ()).eval bits
        (Generic.Transcript.append (primeProtocolSpec (.sampled interval work))
          (fun _ => modularFrontProtocolSpec system) ⟨draws, ⟨⟩⟩ rest)
      let idealRun := (idealBitzFront system interval ()).eval bits
        (Generic.Transcript.append (idealPrimeProtocolSpec interval)
          (fun _ => modularFrontProtocolSpec system) ⟨prime, ⟨⟩⟩ rest)
      rustRun.2 = idealRun.2 ∧
        ((∀ check ∈ rustRun.1, check.holds = true) ↔ ∀ check ∈ idealRun.1, check.holds = true)

/-- **The M front is present exactly when a class reserves space.**
A class may have no live records even when the proof includes a front.
`crates/binary-jolt-verifier/src/bitz/front.rs::plan` -/
def ArithmeticFrontPresentIffReserved : Prop :=
  ∀ (reserved : ℕ) (front : ReservedFront reserved),
    front.toOption.isSome = decide (0 < reserved)

end BinaryJoltQed.Piop.Integer
