import BinaryJoltQed.Piop.Integer.Defs.Protocol

/-!
# The admitted prime schedule of the integer argument

Rust's planner fixes the prime source of the integer argument from the integer bound $D$ (the
largest defect width, `BitzPlan::defect_bits`) and the largest row exponent $r_{\max}$ of the
exponent levels. It uses the published fixed prime $q_0(r_{\max}) = k \cdot 2^{64} + 1$ when
$D < \lfloor \log_2 q_0 \rfloor$, and otherwise samples from one of five published intervals
$[\tfrac{e}{8} U, U)$, $U = 2^{128 - r_{\max}}$, $e \in \{2, \dots, 6\}$, with the published
prime-count floor of that interval. Either way the prime is below $2^{128 - r_{\max}}$, which the
exponent levels require (`Levels::admits_modulus`).

The sampler's work meter charges weight units scaled by the common denominator of the version's
weights. A raw draw charges one sponge permutation exactly when its 16-byte squeeze crosses the
lane's rate, so the charges depend on the transcript cursor when sampling starts.

## Main definitions

* `prothMultiplier`, `fixedPrimeAt`: the published fixed primes.
* `intervalEighths`, `publishedPrimeCountFloor`, `modulusHighAt`, `modulusLowAt`: the published
  sampling intervals and their prime-count floors.
* `PublishedPrimeCountBound`, `ProthPrimesPrime`: the two facts about the published constants
  that the schedule depends on.
* `publishedInterval`: a published interval as a `SamplingInterval`.
* `LaneCursor`: the transcript lane's rate cursors, and the permutations an absorb or a squeeze
  costs.
* `workBudget`, `meterScale`, `sieveCharge`, `productCharge`, `permutationCharge`: the default
  version's work budget and meter charges.
* `PrimeSchedule`: a candidate schedule, with its prime source `PrimeSchedule.source`, its meter
  `PrimeSchedule.samplerWork` and its front `PrimeSchedule.front`.
* `projectionGrindBitsOf`: the planner's projection grind.

## Main results

This file states no theorems. The statements are in `Piop/Integer/Statements.lean`.
-/

namespace BinaryJoltQed.Piop.Integer

open scoped ENNReal
open Interactive Interaction OracleComp

/-! ### The published constants -/

/-- The multiplier $k$ of the published fixed prime $q_0 = k \cdot 2^{64} + 1$ for the largest row
exponent $r_{\max}$ = `rank + 1`: the largest Proth prime of this form below $2^{128 - r_{\max}}$.
`crates/binary-jolt-verifier/src/bitz/plan/tables.rs::PROTH_PRIMES` -/
def prothMultiplier : Fin 12 → ℕ :=
  ![9223372036854775806,
    4611686018427387766,
    2305843009213693950,
    1152921504606846975,
    576460752303423477,
    288230376151711728,
    144115188075855828,
    72057594037927920,
    36028797018963946,
    18014398509481932,
    9007199254740741,
    4503599627370405]

/-- The published fixed prime $q_0 = k \cdot 2^{64} + 1$ for $r_{\max}$ = `rank + 1`.
`crates/binary-jolt-verifier/src/bitz/plan/prime.rs::ProthPrime::q0` -/
def fixedPrimeAt (rank : Fin 12) : ℕ :=
  prothMultiplier rank * 2 ^ 64 + 1

/-- The five interval choices $e$: the interval $[\tfrac{e}{8} U, U)$.
`crates/binary-jolt-verifier/src/bitz/plan/tables.rs::INTERVAL_EIGHTHS` -/
def intervalEighths : Fin 5 → ℕ :=
  ![2, 3, 4, 5, 6]

/-- The high end $U = 2^{128 - r_{\max}}$ of every interval for $r_{\max}$ = `rank + 1`. -/
def modulusHighAt (rank : Fin 12) : ℕ :=
  2 ^ (128 - (rank.val + 1))

/-- The low end $L = (U/8) \cdot e$ of interval `choice` for $r_{\max}$ = `rank + 1`.
`crates/binary-jolt-verifier/src/bitz/plan/prime.rs::PrimeSource::choose` -/
def modulusLowAt (rank : Fin 12) (choice : Fin 5) : ℕ :=
  modulusHighAt rank / 8 * intervalEighths choice

/-- The published floor $\lfloor P_{\mathrm{lower}} \rfloor$ of the prime-count lower bound of
spec section 9.1, for $r_{\max}$ = `rank + 1` and interval `choice`.
`crates/binary-jolt-verifier/src/bitz/plan/tables.rs::INTERVALS` (`prime_count_floor`) -/
def publishedPrimeCountFloor : Fin 12 → Fin 5 → ℕ :=
  ![![1449233646291331277825350691404899878,
      1207602977549752109528973324585081846,
      965972441208894760761551850072144650,
      724342002650939648228637271621831221,
      482711641614154518526369069921633120],
    ![730366369268639991107528178803088288,
      608592045343682687813568196290637597,
      486817789207518996180079484866813857,
      365043583133218127125579492420903221,
      243269416745768564643254678627790920],
    ![368103942890895916791537018298954707,
      306729613122811308227319937041783183,
      245355318068951480880469334455405831,
      183981048650056586183562044107453254,
      122606799552594519160157672082855534],
    ![185535899307079224381118376308460908,
      154601221173499086227681920612701147,
      123666560820271485818584632561115016,
      92731913596338569974286229689698375,
      61797276779863614282075478067998561],
    ![93521975059535885252581436071157984,
      77928866768678550878373727742382828,
      62335767586553601243854105689527925,
      46742675130080000595034301889916267,
      31149588004732974162340930841770118],
    ![47144179230127416303462447334785525,
      39283709424262510292920377423400855,
      31423244285653121215144744180187777,
      23562782593025391688389006555177835,
      15702323631755972624755005455275120],
    ![23766851543764622596012082838221611,
      19804130502904317076639605960989885,
      15841411853997267622387265917885326,
      11878694971041165937368632109446986,
      7915979487753312801840716089877642],
    ![11982429341418775585724284265686130,
      9984554993324889148587336156605686,
      7986681871350293041655927420213639,
      5988809654551245701672022065685256,
      3990938155149484976288679902338316],
    ![6041548205835824530618932322174476,
      5034215325161897447746268645126749,
      4026883073129654934023207565655246,
      3019551285160442667375071960198816,
      2012219864967752644473343926246395],
    ![3046367316025209986480338493343930,
      2538431861390678678631280571567061,
      2030496729134271033546424901105387,
      1522561834842609732656140663589273,
      1014627129132598805903653904760646],
    ![1536198953163495017411578685949444,
      1280060225743593057816535978989542,
      1023921663680260163785319431691104,
      767783223667920849692036565133740,
      511644880373638844758064433659732],
    ![774719295581900491777988276750502,
      645545713378233651424340737202551,
      516372216009055628146656058396350,
      387198781252897884340124551100786,
      258025396111395893037862983273001]]

/-- **The published prime counts are lower bounds**: each published floor is at most the number
of primes of its interval. This is an external dependency. The floors come from an explicit
prime-counting bound (book, "The prime") that Lean does not prove, and every statement that uses a
sampled source of a schedule assumes it. -/
def PublishedPrimeCountBound : Prop :=
  ∀ rank choice, publishedPrimeCountFloor rank choice ≤
    ((Finset.Ico (modulusLowAt rank choice) (modulusHighAt rank)).filter Nat.Prime).card

/-- **The published fixed primes are prime.** Rust stores a Proth witness for each, and
`Piop/Integer/Proofs/PrimePlan.lean::prothPrimes_prime` proves the statement. -/
def ProthPrimesPrime : Prop :=
  ∀ rank, (fixedPrimeAt rank).Prime

/-- A published interval as a sampling interval, given the external prime-count bound. -/
def publishedInterval (hCount : PublishedPrimeCountBound) (rank : Fin 12) (choice : Fin 5) :
    SamplingInterval where
  low := modulusLowAt rank choice
  high := modulusHighAt rank
  primeCountLower := publishedPrimeCountFloor rank choice
  low_ge := by revert rank choice; decide
  low_lt_high := by revert rank choice; decide
  high_lt := by revert rank; decide
  low_even := by revert rank choice; decide
  high_even := by revert rank; decide
  primeCountLower_pos := by revert rank choice; decide
  prime_count_lower_le := hCount rank choice

/-! ### The work meter -/

/-- The rate of the transcript's Keccak lane, in bytes.
`crates/binary-jolt-transcript/src/lane.rs::LANE_RATE_BYTES` -/
def laneRate : ℕ := 128

/-- The bytes of one raw draw. `crates/binary-jolt-verifier/src/bitz/plan/version.rs::SQUEEZE_BYTES` -/
def rawDrawBytes : ℕ := 16

/-- The bytes that the meter charges for each half of the projection grind: an absorbed nonce and
a squeezed check. `crates/binary-jolt-verifier/src/bitz/prime/meter.rs::Meter::grind` -/
def grindBytes : ℕ := 8

/-- The rate cursors of the transcript lane: the bytes absorbed and squeezed in the current
block. `crates/binary-jolt-transcript/src/lane_cursor.rs::LaneCursor` -/
structure LaneCursor where
  /-- The bytes absorbed in the current block. -/
  absorbed : ℕ
  /-- The bytes squeezed from the current block. -/
  squeezed : ℕ

/-- Absorb `bytes` bytes: the permutations this costs, and the cursor after it.
`crates/binary-jolt-transcript/src/lane_cursor.rs::LaneCursor::absorb` -/
def LaneCursor.absorb (cursor : LaneCursor) (bytes : ℕ) : ℕ × LaneCursor :=
  if bytes = 0 then (0, cursor) else
    let finish := cursor.absorbed + (bytes - 1) % laneRate
    ((bytes - 1) / laneRate + finish / laneRate, ⟨finish % laneRate + 1, laneRate⟩)

/-- Squeeze `bytes` bytes: the permutations this costs, and the cursor after it.
`crates/binary-jolt-transcript/src/lane_cursor.rs::LaneCursor::squeeze` -/
def LaneCursor.squeeze (cursor : LaneCursor) (bytes : ℕ) : ℕ × LaneCursor :=
  if bytes = 0 then (0, cursor) else
    let finish := cursor.squeezed + (bytes - 1) % laneRate
    ((bytes - 1) / laneRate + finish / laneRate, ⟨0, finish % laneRate + 1⟩)

/-- The cursor after `count` raw draws from `cursor`. The sampler only squeezes, so the cursor
before raw draw `count` is this one. -/
def LaneCursor.afterRawDraws (cursor : LaneCursor) : ℕ → LaneCursor
  | 0 => cursor
  | count + 1 => ((cursor.afterRawDraws count).squeeze rawDrawBytes).2

/-- The default version's work budget for an M plan, in weight units. The Xbigint version
halves it, and no configuration in scope has Xbigint.
`crates/binary-jolt-verifier/src/bitz/plan/version.rs::BitzVersion::DEFAULT` (`work_budget`) -/
def workBudget : ℕ := 262144

/-- The number of trial divisors, the primes up to 257.
`crates/binary-jolt-integer/src/primality.rs::SMALL_PRIMES` -/
def smallPrimeCount : ℕ := 55

/-- The meter's scale: weight units are multiplied by the product of the denominators of the
trial-division, field-product and permutation weights of the default version, $1 \cdot 25 \cdot 5$.
`crates/binary-jolt-verifier/src/bitz/prime/meter.rs::Meter::new` -/
def meterScale : ℕ := 1 * 25 * 5

/-- The scaled charge of trial division of one candidate: 55 divisions of weight $1/1$, that is
55 weight units. `crates/binary-jolt-verifier/src/bitz/prime/meter.rs::Meter::sieve` -/
def sieveCharge : ℕ := 1 * (25 * 5) * smallPrimeCount

/-- The scaled charge of one modular product, of weight $41/25$.
`crates/binary-jolt-verifier/src/bitz/prime/meter.rs::Meter::strong_test` -/
def productCharge : ℕ := 41 * (1 * 5)

/-- The scaled charge of one sponge permutation, of weight $153/5$.
`crates/binary-jolt-verifier/src/bitz/prime/meter.rs::Meter::squeeze` -/
def permutationCharge : ℕ := 153 * (1 * 25)

/-- The planner's projection grind for `bad` bad primes and the prime-count floor `primeCount`:
zero when there is no bad prime, and otherwise the least $g \le 128$ with
$\mathit{bad} \cdot 2^{128 - g} \le P - \lceil P / 2^g \rceil$ (129 when there is none, which the
planner rejects).
`crates/binary-jolt-verifier/src/bitz/plan/prime.rs::projection_grind` -/
def projectionGrindBitsOf (bad primeCount : ℕ) : ℕ :=
  if bad = 0 then 0 else
    ((List.range 129).find? fun grind =>
      bad * 2 ^ (128 - grind) ≤ primeCount - (primeCount + 2 ^ grind - 1) / 2 ^ grind).getD 129

/-! ### The candidate schedule -/

/-- **The inputs of the prime phase.** The integer system fixes the defect bound $D$. The row
exponent, interval and reservation describe a candidate schedule. `PrimeSchedule.MatchesPlanner`
in `Piop/Integer/Defs/Planner.lean` ties them to the planned levels and layout, and the entry
cursor to the transcript when the prime replay starts.
`crates/binary-jolt-verifier/src/bitz/plan/mod.rs::BitzPlan`,
`crates/binary-jolt-verifier/src/bitz/prime/mod.rs::verify_planned` -/
structure PrimeSchedule where
  /-- The integer system; its bound $D$ is the planner's `defect_bits`. -/
  system : IntegerSystem
  /-- The largest row exponent of the levels, minus one. -/
  rank : Fin 12
  /-- The planner's interval choice. -/
  choice : Fin 5
  /-- The fixed work reservation, `schedule.work - schedule.sampler_work`. -/
  reservation : ℕ
  /-- Rust rejects a reservation above the budget (`PrimeError::WorkReservation`). -/
  reservation_le : reservation ≤ workBudget
  /-- The transcript cursor when the prime phase starts. -/
  entryCursor : LaneCursor
  /-- Rust's lane cursor never passes the rate.
  `crates/binary-jolt-transcript/src/lane_cursor.rs::LaneCursor` -/
  entry_bounded : entryCursor.absorbed ≤ laneRate ∧ entryCursor.squeezed ≤ laneRate

namespace PrimeSchedule

variable (schedule : PrimeSchedule)

/-- The largest row exponent $r_{\max}$. -/
def rowExponent : ℕ := schedule.rank.val + 1

/-- Whether the schedule uses the fixed prime: $D < \lfloor \log_2 q_0 \rfloor$.
`crates/binary-jolt-verifier/src/bitz/plan/prime.rs::PrimeSource::choose` -/
def UsesFixedPrime : Prop :=
  schedule.system.logBound < Nat.log 2 (fixedPrimeAt schedule.rank)

instance : Decidable schedule.UsesFixedPrime := by
  unfold UsesFixedPrime
  infer_instance

/-- The number of bad primes, the most distinct prime factors at least $L$ that a nonzero
residual below $2^D$ can have.
`crates/binary-jolt-verifier/src/bitz/plan/prime.rs::bad_prime_count` -/
def badPrimeCount : ℕ :=
  primeFactorCap (modulusLowAt schedule.rank schedule.choice) schedule.system.logBound

/-- The projection grind bits $g$ of a sampled source. -/
def projectionGrindBits : ℕ :=
  projectionGrindBitsOf schedule.badPrimeCount
    (publishedPrimeCountFloor schedule.rank schedule.choice)

/-- The meter's scaled work at the start of the prime phase, $(\text{budget} - \text{reservation})
\cdot \text{scale}$. `crates/binary-jolt-verifier/src/bitz/prime/meter.rs::Meter::new` -/
def initialWork : ℕ := (workBudget - schedule.reservation) * meterScale

/-- The charge before the first raw draw and the cursor at that draw. The replay absorbs no
protocol tag. When the projection grind has bits, it charges an absorbed nonce and a squeezed
check, and otherwise it charges nothing.
`crates/binary-jolt-verifier/src/bitz/prime/mod.rs::replay`,
`crates/binary-jolt-verifier/src/bitz/prime/meter.rs::Meter::grind` -/
def preSampling : ℕ × LaneCursor :=
  if schedule.projectionGrindBits = 0 then (0, schedule.entryCursor) else
    let (noncePermutations, afterNonce) := schedule.entryCursor.absorb grindBytes
    let (checkPermutations, afterCheck) := afterNonce.squeeze grindBytes
    (permutationCharge * (noncePermutations + checkPermutations), afterCheck)

/-- **Whether Rust rejects before the first sampler draw.** The verifier charges the projection
grind only for a sampled source. A debit larger than the remaining work rejects
immediately, even if the next squeeze would be free.
`crates/binary-jolt-verifier/src/bitz/prime/mod.rs::replay` -/
def preSamplingFails : Bool :=
  decide (¬ schedule.UsesFixedPrime ∧ schedule.initialWork < schedule.preSampling.1)

/-- The work meter starts with the allowance left after the projection grind. Each raw
draw charges the permutations of its 16-byte squeeze. Trial division charges `sieveCharge`,
and a strong test charges `productCharge` per product.
Replay checks `preSamplingFails` first, since subtraction in the allowance saturates at zero.
`crates/binary-jolt-verifier/src/bitz/prime/meter.rs::Meter` -/
def samplerWork : SamplerWork where
  allowance := schedule.initialWork - schedule.preSampling.1
  rawDraw index := permutationCharge *
    ((schedule.preSampling.2.afterRawDraws index).squeeze rawDrawBytes).1
  sieve := sieveCharge
  product := productCharge

/-- **The prime source of a candidate schedule**: the published fixed prime when
$D < \lfloor \log_2 q_0 \rfloor$, and otherwise the published interval of the planner's choice with
the schedule's meter. It needs the primality of the fixed primes and the external prime-count
bound. `crates/binary-jolt-verifier/src/bitz/plan/prime.rs::PrimeSource::choose` -/
def source (hProth : ProthPrimesPrime) (hCount : PublishedPrimeCountBound) : PrimeSource :=
  if schedule.UsesFixedPrime then
    .fixed (fixedPrimeAt schedule.rank) (hProth schedule.rank)
      (by have large : ∀ rank, 2 ^ 64 < fixedPrimeAt rank := by decide
          exact large schedule.rank)
      (by have fits : ∀ rank, fixedPrimeAt rank < 2 ^ 128 := by decide
          exact fits schedule.rank)
  else
    .sampled (publishedInterval hCount schedule.rank schedule.choice) schedule.samplerWork

/-- **The modular prefix of a candidate schedule**: `bitzFront` with the schedule's system and prime
source. `crates/binary-jolt-verifier/src/bitz/front.rs::verify_arithmetic` -/
def front (hProth : ProthPrimesPrime) (hCount : PublishedPrimeCountBound) :
    Choreo.OracleScript Unit (integerBitsOracle schedule.system) (BitQuery schedule.system)
      (integerBitsOracle schedule.system)
      (bitzFrontProtocolSpec (schedule.source hProth hCount) schedule.system) :=
  bitzFront schedule.system (schedule.source hProth hCount)

end PrimeSchedule

/-! ### The prime that a source can return -/

/-- The values a prime source can return: the fixed prime, or any value that the sampler returns
on some raw draws. -/
def PrimeSource.Outputs : PrimeSource → Set ℕ
  | .fixed prime .. => {prime}
  | .sampled interval work => {value | ∃ draws, drawPrime interval work draws = .ok value}

/-- The probability that Rust's sampler aborts at one of its three caps: range attempts, raw
draws or candidates. -/
noncomputable def capAbortProbability (interval : SamplingInterval) (work : SamplerWork) :
    ℝ≥0∞ :=
  Pr{let draws ← $ᵗ RawDraws}[drawPrime interval work draws = .error .rangeAttempts ∨
    drawPrime interval work draws = .error .rawDraws ∨
    drawPrime interval work draws = .error .candidates]

/-- The probability that Rust's sampler aborts on the work meter. -/
noncomputable def workAbortProbability (interval : SamplingInterval) (work : SamplerWork) :
    ℝ≥0∞ :=
  Pr{let draws ← $ᵗ RawDraws}[drawPrime interval work draws = .error .work]

/-- Whether one run of Rust's sampler returns a genuine prime within its meter: the event whose
probability spec section 9.2 bounds below by $0.7445$. -/
def AffordableGenuineReturn (interval : SamplingInterval) (work : SamplerWork)
    (draws : RawDraws) : Prop :=
  ∃ prime, prime.Prime ∧ drawPrime interval work draws = .ok prime

end BinaryJoltQed.Piop.Integer
