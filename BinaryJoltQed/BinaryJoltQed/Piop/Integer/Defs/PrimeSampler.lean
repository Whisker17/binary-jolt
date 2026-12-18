import Mathlib.Data.ZMod.Basic
import Mathlib.Data.Nat.Prime.Basic
import Mathlib.Data.Nat.Size
import VCVio.OracleComp.Constructions.SampleableType.Basic

/-!
# The prime sampler of the integer argument

BitZ checks the M extension's integer equations modulo a prime $q$. When the integer bound is
large, the verifier samples $q$ from the transcript. Otherwise it uses a fixed published prime.
This file defines both sources, Rust's sampler on a stream of uniform 128-bit draws and the
ideal sampler that draws a uniform prime from the sampling interval.

The sampler draws odd candidates uniformly from $[L, U)$, discards those with a prime factor at
most 257, and runs 70 strong probable-prime tests on each survivor, each to a base drawn after
the previous test. It returns the first candidate that passes every test. Every uniform integer
below a bound $m$ is drawn by rejection from $\lceil \log_2 m \rceil$ low bits of one raw draw,
at most 256 times. Four caps make the sampler abort: the 256 attempts of one rejection draw, a
shared budget of 19,788 raw draws, 4,096 candidates, and the verifier's work budget.

## Main definitions

* `SamplingInterval`: an admitted interval $[L, U)$ with its prime-count lower bound
  $P_{\mathrm{lower}}$.
* `AllowedPrime`: the primes of the interval, the values the ideal sampler returns.
* `SamplerWork`: the verifier's work meter during sampling.
* `RawDraws`: the 19,788 uniform 128-bit raw draws the sampler may read.
* `StrongProbablePrime`, `HasSmallPrimeFactor`: the two tests of a candidate.
* `SamplerAbort`, `drawPrime`: the sampler as Rust runs it, and its four ways to abort.
* `drawPrimeWithUse`, `padRawDraws`: the sampler with the number of raw draws it read, and a
  read prefix padded to a full set of raw draws.
* `PrimeSource`: a fixed prime or a sampled one.

## Main statements

This file states no theorems. The sampler bounds are in `Piop/Integer/Statements.lean`.
-/

namespace BinaryJoltQed.Piop.Integer

/-- The candidate cap of one sampler invocation: after 4,096 rejected candidates the sampler
aborts.
`crates/binary-jolt-verifier/src/bitz/plan/version.rs::MAX_PRIME_CANDIDATES` -/
def candidateCap : ℕ := 4096

/-- The shared cap on raw draws of one sampler invocation, across candidates, bases and rejected
range draws. The sampler aborts before reading draw 19,789.
`crates/binary-jolt-verifier/src/bitz/plan/version.rs::BUDGETED_PRIME_RAW_DRAWS` -/
def rawDrawCap : ℕ := 19788

/-- The attempt cap of one rejection draw of a uniform integer below a bound.
`crates/binary-jolt-integer/src/sample.rs::MAX_SAMPLE_ATTEMPTS` -/
def attemptCap : ℕ := 256

/-- The number of strong probable-prime tests a candidate must pass.
`crates/binary-jolt-verifier/src/bitz/plan/version.rs::PRIME_MR_BASES` -/
def strongTestCount : ℕ := 70

/-- The largest trial divisor: a candidate with a prime factor at most 257 is discarded.
`crates/binary-jolt-integer/src/primality.rs::TRIAL_DIVISION_BOUND` -/
def trialDivisionBound : ℕ := 257

/-- An admitted sampling interval $[L, U)$ for the prime $q$, as the planner publishes it. Both
ends are even, so the odd values of the interval are $L + 2v + 1$ for $v < (U - L)/2$; the low
end is at least $2^{64}$ and the high end fits in 128 bits. `primeCountLower` is the published
lower bound $\lfloor P_{\mathrm{lower}} \rfloor$ on the number of primes in the interval
(spec section 9.1), and `prime_count_lower_le` records that it is a lower bound.
`crates/binary-jolt-verifier/src/bitz/prime/sampler.rs::Interval::new`,
`crates/binary-jolt-verifier/src/bitz/plan/prime.rs::IntervalConstants` -/
structure SamplingInterval where
  /-- The low end $L$, included. -/
  low : ℕ
  /-- The high end $U$, excluded. -/
  high : ℕ
  /-- The published lower bound on the number of primes in $[L, U)$. -/
  primeCountLower : ℕ
  low_ge : 2 ^ 64 ≤ low
  low_lt_high : low < high
  high_lt : high < 2 ^ 128
  low_even : Even low
  high_even : Even high
  primeCountLower_pos : 0 < primeCountLower
  -- CHECK: Rust's `prime_count_floor` comes from the explicit prime-counting bound of BMOR
  -- (spec section 9.1), which Lean does not prove; this field is a precondition on the
  -- published constants, as is the trusted preprocessing.
  prime_count_lower_le :
    primeCountLower ≤ ((Finset.Ico low high).filter Nat.Prime).card

/-- The number of odd values of the interval, $(U - L)/2$: candidate $v$ is $L + 2v + 1$. -/
def SamplingInterval.oddCount (interval : SamplingInterval) : ℕ :=
  (interval.high - interval.low) / 2

/-- The primes of the sampling interval: the values the ideal sampler returns uniformly, and
the only primes Rust's sampler can return. -/
def AllowedPrime (interval : SamplingInterval) : Type :=
  {q : ℕ // q.Prime ∧ interval.low ≤ q ∧ q < interval.high}

/-- The allowed primes are finitely many: they lie in $[L, U)$. -/
noncomputable instance (interval : SamplingInterval) : Fintype (AllowedPrime interval) :=
  show Fintype {q : ℕ // q.Prime ∧ interval.low ≤ q ∧ q < interval.high} from
  Fintype.subtype ((Finset.Ico interval.low interval.high).filter Nat.Prime) fun q => by
    simp only [Finset.mem_filter, Finset.mem_Ico]
    tauto

/-- The interval holds a prime, since its published prime count is positive. -/
instance (interval : SamplingInterval) : Nonempty (AllowedPrime interval) := by
  obtain ⟨q, hq⟩ := Finset.card_pos.mp
    (interval.primeCountLower_pos.trans_le interval.prime_count_lower_le)
  simp only [Finset.mem_filter, Finset.mem_Ico] at hq
  exact ⟨⟨q, hq.2, hq.1⟩⟩

/-- The ideal sampler: a uniform prime of the interval. -/
noncomputable instance uniformAllowedPrime (interval : SamplingInterval) :
    SampleableType (AllowedPrime interval) :=
  SampleableType.ofFintype _

/-- The work meter of the verifier during sampling, in the scaled units of
`crates/binary-jolt-verifier/src/bitz/prime/meter.rs::Meter`. Each step of the sampler debits
the meter, and a debit beyond the remaining allowance aborts.
* `allowance` is the work left after the fixed reservation and the projection grind.
* `rawDraw index` charges the permutations for a 16-byte squeeze at the current cursor.
* `sieve` charges trial division for one candidate.
* `product` charges one modular product. A strong test of a candidate of bit width $w$ takes
  $1 + 8 + (w - 1) + \lceil w/4 \rceil$ products. -/
structure SamplerWork where
  /-- The work left when sampling starts. -/
  allowance : ℕ
  /-- The debit of each raw draw, by its index. -/
  rawDraw : ℕ → ℕ
  /-- The debit of trial division of one candidate. -/
  sieve : ℕ
  /-- The debit of one modular product. -/
  product : ℕ

/-- The debit of one strong test of a candidate `candidate`: one modular product times
$1 + 8 + (w - 1) + \lceil w/4 \rceil$, for the bit width $w$ of the candidate.
`crates/binary-jolt-verifier/src/bitz/prime/meter.rs::Meter::strong_test` -/
def SamplerWork.strongTest (work : SamplerWork) (candidate : ℕ) : ℕ :=
  work.product * (1 + 8 + (candidate.size - 1) + (candidate.size + 3) / 4)

/-- An upper bound on the work of any sampler run. It covers all raw draws, trial division
for each of the 4,096 candidates and 70 strong tests of a 128-bit number per candidate.
This bound rules out work failures in auxiliary lemmas. At the default prices it exceeds
the verifier's budget of 262,144 weight units.
`crates/binary-jolt-verifier/src/bitz/prime/sampler.rs::sample`,
`crates/binary-jolt-verifier/src/bitz/prime/meter.rs::Meter` -/
def SamplerWork.worstCase (work : SamplerWork) : ℕ :=
  (∑ index ∈ Finset.range rawDrawCap, work.rawDraw index) +
    candidateCap * (work.sieve + strongTestCount * work.strongTest (2 ^ 128 - 1))

/-- The raw draws the sampler may read: 19,788 independent uniform 128-bit values, each the
little-endian integer of one 16-byte squeeze. The sampler reads a prefix of them in order. -/
abbrev RawDraws := Fin rawDrawCap → Fin (2 ^ 128)

/-- Whether a candidate has a prime factor at most 257. Every candidate is odd and at least
$2^{64}$, so this is exactly divisibility by one of the 55 primes up to 257.
`crates/binary-jolt-integer/src/primality.rs::has_small_prime_factor` -/
def HasSmallPrimeFactor (candidate : ℕ) : Prop :=
  ∃ prime ∈ Finset.range (trialDivisionBound + 1), prime.Prime ∧ prime ∣ candidate

instance (candidate : ℕ) : Decidable (HasSmallPrimeFactor candidate) := by
  unfold HasSmallPrimeFactor
  infer_instance

/-- The strong probable-prime test of an odd `candidate` $n$ to `base` $a$: write
$n - 1 = d \cdot 2^s$ with $d$ odd; the test passes when $a^d \equiv 1$ or
$a^{d 2^j} \equiv -1 \pmod n$ for some $j < s$. A prime passes for every base.
`crates/binary-jolt-integer/src/primality.rs::strong_probable_prime` -/
def StrongProbablePrime (candidate base : ℕ) : Prop :=
  let twoPower := (candidate - 1).factorization 2
  let oddPart := (candidate - 1) / 2 ^ twoPower
  (base : ZMod candidate) ^ oddPart = 1 ∨
    ∃ j < twoPower, (base : ZMod candidate) ^ (oddPart * 2 ^ j) = -1

instance (candidate base : ℕ) : Decidable (StrongProbablePrime candidate base) := by
  unfold StrongProbablePrime
  infer_instance

/-- The four ways the sampler aborts.
* `rangeAttempts`: a rejection draw of a uniform integer below a bound was rejected 256 times;
* `rawDraws`: the sampler needed draw 19,789;
* `candidates`: 4,096 candidates were rejected;
* `work`: a debit exceeded the work meter's allowance.
`crates/binary-jolt-verifier/src/bitz/prime/mod.rs::PrimeError` (variants `Draw`,
`RawDrawsExhausted`, `CandidatesExhausted`, `WorkBudgetExceeded`),
`crates/binary-jolt-verifier/src/bitz/prime/mod.rs::SamplerAbort` -/
inductive SamplerAbort
  | rangeAttempts
  | rawDraws
  | candidates
  | work
  deriving DecidableEq

/-- The state of a sampler run: the number of raw draws read so far and the work left. -/
structure SamplerState where
  /-- The raw draws read so far. -/
  drawsUsed : ℕ
  /-- The work left on the meter. -/
  workLeft : ℕ

/-- A sampler step retains the number of draws even on failure. Replay must have supplied
every draw before it can report a sampler abort. -/
abbrev SamplerStep := ExceptT SamplerAbort (StateM SamplerState)

/-- Debit `amount` from the work meter, aborting with `work` when it exceeds the work left.
`crates/binary-jolt-verifier/src/bitz/prime/meter.rs::Meter::debit` -/
def debitWork (amount : ℕ) : SamplerStep Unit := do
  let state ← get
  if amount ≤ state.workLeft then
    set { state with workLeft := state.workLeft - amount }
  else
    throw .work

/-- Read the next raw draw and keep its low `bitCount` bits. The draw cap is checked first, then
the meter is debited, then the draw is read.
`crates/binary-jolt-verifier/src/bitz/prime/sampler.rs::Draws` (`draw_bits`) -/
def readRawDraw (work : SamplerWork) (draws : RawDraws) (bitCount : ℕ) : SamplerStep ℕ := do
  let state ← get
  if hUsed : state.drawsUsed < rawDrawCap then
    debitWork (work.rawDraw state.drawsUsed)
    modify fun state => { state with drawsUsed := state.drawsUsed + 1 }
    pure ((draws ⟨state.drawsUsed, hUsed⟩ : ℕ) % 2 ^ bitCount)
  else
    throw .rawDraws

/-- Rejection sampling below `bound` with `attemptsLeft` attempts: each attempt reads one raw
draw, keeps its low $\lceil \log_2 \mathit{bound} \rceil$ bits (`Nat.size (bound - 1)`), and
returns the value if it is below `bound`. -/
def sampleBelowWithin (work : SamplerWork) (draws : RawDraws) (bound : ℕ) :
    ℕ → SamplerStep ℕ
  | 0 => throw .rangeAttempts
  | attemptsLeft + 1 => do
    let value ← readRawDraw work draws (bound - 1).size
    if value < bound then pure value else sampleBelowWithin work draws bound attemptsLeft

/-- A uniform integer below `bound`, by rejection with at most 256 attempts.
`crates/binary-jolt-integer/src/sample.rs::sample_below` -/
def sampleBelow (work : SamplerWork) (draws : RawDraws) (bound : ℕ) : SamplerStep ℕ :=
  sampleBelowWithin work draws bound attemptCap

/-- Run `testsLeft` strong tests of `candidate`, each to a base $2 + v$ with $v$ uniform below
$n - 3$, drawn after the previous test, and stop at the first failing base. Returns whether every
test passed.
`crates/binary-jolt-verifier/src/bitz/prime/sampler.rs::test_bases` -/
def testBases (work : SamplerWork) (draws : RawDraws) (candidate : ℕ) :
    ℕ → SamplerStep Bool
  | 0 => pure true
  | testsLeft + 1 => do
    let offset ← sampleBelow work draws (candidate - 3)
    debitWork (work.strongTest candidate)
    if StrongProbablePrime candidate (2 + offset) then
      testBases work draws candidate testsLeft
    else
      pure false

/-- The candidate search with `candidatesLeft` candidates left: draw an odd candidate
$n = L + 2v + 1$, debit trial division, skip it if it has a prime factor at most 257, and return
it if it passes all 70 strong tests.
`crates/binary-jolt-verifier/src/bitz/prime/sampler.rs::sample` -/
def searchCandidates (interval : SamplingInterval) (work : SamplerWork) (draws : RawDraws) :
    ℕ → SamplerStep ℕ
  | 0 => throw .candidates
  | candidatesLeft + 1 => do
    let offset ← sampleBelow work draws interval.oddCount
    let candidate := interval.low + 2 * offset + 1
    debitWork work.sieve
    if HasSmallPrimeFactor candidate then
      searchCandidates interval work draws candidatesLeft
    else if ← testBases work draws candidate strongTestCount then
      pure candidate
    else
      searchCandidates interval work draws candidatesLeft

/-- Return the candidate search result and its state. The byte replay checks the raw draw
count on both success and failure.
`crates/binary-jolt-verifier/src/bitz/prime/mod.rs::bind_prime`,
`crates/binary-jolt-verifier/src/bitz/prime/sampler.rs::sample` -/
def runSampler (interval : SamplingInterval) (work : SamplerWork) (draws : RawDraws) :
    Except SamplerAbort ℕ × SamplerState :=
  (searchCandidates interval work draws candidateCap).run.run ⟨0, work.allowance⟩

-- The successful draw returns the search state unchanged, even with no work left.
example (i : SamplingInterval) (w : SamplerWork) (r : RawDraws) :
    runSampler i w r = (searchCandidates i w r candidateCap).run.run ⟨0, w.allowance⟩ := rfl

/-- Rust's sampler returns the first candidate that passes all 70 tests, or the cap that
made it abort. The sampler reads only a prefix of `draws`.
`crates/binary-jolt-verifier/src/bitz/prime/mod.rs::bind_prime`,
`crates/binary-jolt-verifier/src/bitz/prime/sampler.rs::sample` -/
def drawPrime (interval : SamplingInterval) (work : SamplerWork) (draws : RawDraws) :
    Except SamplerAbort ℕ :=
  (runSampler interval work draws).1

/-- On success, return the sampled integer and the number of raw draws consumed.
Each draw squeezes 16 bytes. The verifier continues from the cursor after the last draw.
`crates/binary-jolt-verifier/src/bitz/prime/sampler.rs::Draws` -/
def drawPrimeWithUse (interval : SamplingInterval) (work : SamplerWork) (draws : RawDraws) :
    Except SamplerAbort (ℕ × ℕ) :=
  let (result, state) := runSampler interval work draws
  (fun prime => (prime, state.drawsUsed)) <$> result

/-- The raw draws that agree with `consumed` on its indices and with `padding` on the others: a
prefix of squeezed draws, padded to the 19,788 draws of `RawDraws`. -/
def padRawDraws (consumed : List (Fin (2 ^ 128))) (padding : RawDraws) : RawDraws :=
  fun index => consumed.getD index (padding index)

/-- The two prime sources the planner selects (`crates/binary-jolt-verifier/src/bitz/plan/prime.rs::PrimeSource`):
* `fixed q₀`: a published Proth prime, used when the integer bound $D$ is below
  $127 - r_{\max}$; the verifier draws nothing;
* `sampled interval work`: a prime sampled from `interval` with the work meter `work`.
The projection grind of a sampled source is part of the Fiat–Shamir transform and is not
modelled. -/
inductive PrimeSource
  | fixed (prime : ℕ) (hPrime : prime.Prime) (hLarge : 2 ^ 64 < prime) (hFits : prime < 2 ^ 128)
  | sampled (interval : SamplingInterval) (work : SamplerWork)

end BinaryJoltQed.Piop.Integer
