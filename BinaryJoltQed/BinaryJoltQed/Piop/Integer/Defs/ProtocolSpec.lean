import ArkLib.Interactive.Choreo.CompletenessError
import ArkLib.Interactive.Choreo.Knowledge
import ArkLib.Interactive.Choreo.Notation
import ArkLib.Interactive.Choreo.Soundness
import BinaryJoltQed.Piop.Integer.Defs.Records

/-!
# Message and challenge types of the integer argument's front

The front of the integer argument first fixes the prime $q$, then runs a protocol modulo $q$ on
the integer equations of the M records. Its messages are 128-bit words and its challenges are
320-bit draws, whatever $q$ is (`Piop/Integer/Defs/Carriers.lean`).

The front modulo $q$ (`crates/binary-jolt-verifier/src/bitz/piop/verify.rs::run`) is:
1. one joint draw of $m + E - 1$ challenges: the record point $\tau$ and the equation weights
   $\eta_1, \dots, \eta_{E-1}$ (with $\eta_0 = 1$), omitted when $m + E - 1 = 0$;
2. $m$ rounds of an equality-factored Sum-check over the record slots, two words and one
   challenge each;
3. the $3E$ claim words, the values of the left, right and output forms at the record point;
4. one draw of the $3E$ claim weights $\lambda$;
5. $n$ rounds of a compressed Sum-check over the bits, two words and one challenge each;
6. the value word $u$ of the bits' multilinear extension modulo $q$ at the bit point.

## Main definitions

* `outerRoundProtocolSpec`, `innerRoundProtocolSpec`: one round of each Sum-check.
* `jointDrawProtocolSpecOf`, `jointDrawProtocolSpec`: the joint draw, omitted when empty.
* `modularFrontProtocolSpec`: the front modulo $q$.
* `primeProtocolSpec`, `idealPrimeProtocolSpec`: the choice of $q$, by Rust's sampler or by the
  ideal sampler; `primeUniformChallenges` draws its challenges uniformly.
* `bitzFrontProtocolSpec`, `idealBitzFrontProtocolSpec`: the prime-field prefix, with uniform
  challenges (`bitzFrontUniformChallenges`, `idealBitzFrontUniformChallenges`).
* `wideDrawAtom`, `modularFrontRoundError`, `bitzFrontRoundError`, `idealBitzFrontRoundError`:
  the round-by-round error charged to each challenge.

## Main statements

This file states no theorems.
-/

namespace BinaryJoltQed.Piop.Integer

open scoped ENNReal
open Interactive Interaction PFunctor FreeM

/-- One round of the equality-factored Sum-check over the record slots: the prover sends the
linear and quadratic coefficients $q_1$, $q_2$ of the round polynomial with the equality factor
removed, and the verifier draws the round challenge.
`crates/binary-jolt-verifier/src/bitz/piop/rounds.rs::reduce_stream` -/
abbrev outerRoundProtocolSpec : OracleProtocolSpec :=
  OracleProtocolSpec.message Word fun _ => OracleProtocolSpec.message Word fun _ =>
    OracleProtocolSpec.challenge WideDraw OracleProtocolSpec.done

/-- One round of the compressed Sum-check over the bits: the prover sends the constant and
quadratic coefficients $c_0$, $c_2$ of the round polynomial, and the verifier draws the round
challenge. The verifier recovers the linear coefficient from the claim.
`crates/binary-jolt-verifier/src/bitz/piop/rounds.rs::reduce_stream` -/
abbrev innerRoundProtocolSpec : OracleProtocolSpec :=
  OracleProtocolSpec.message Word fun _ => OracleProtocolSpec.message Word fun _ =>
    OracleProtocolSpec.challenge WideDraw OracleProtocolSpec.done

/-- The number of wide draws of the joint draw, $m + E - 1$: the record point $\tau$ and the
equation weights $\eta_1, \dots, \eta_{E-1}$.
`crates/binary-jolt-verifier/src/grinding/coverage/bitz.rs::arithmetic_rows` (`joint_coordinates`) -/
abbrev IntegerSystem.jointDrawCount (system : IntegerSystem) : ℕ :=
  system.logRecords + (system.equationCount - 1)

/-- A joint draw of `count` wide draws. A draw of no coordinates is omitted: the protocol has no
move, as in Rust, where the coverage row of the joint draw has `executions = 0` and
`challenge_vector(0)` squeezes nothing.
`crates/binary-jolt-verifier/src/grinding/coverage/bitz.rs::arithmetic_rows` -/
def jointDrawProtocolSpecOf : ℕ → OracleProtocolSpec
  | 0 => OracleProtocolSpec.done
  | count + 1 => OracleProtocolSpec.challenge (Fin (count + 1) → WideDraw) OracleProtocolSpec.done

/-- The joint draw of the record point $\tau \in \mathbb{F}_q^m$ and the equation weights
$\eta_1, \dots, \eta_{E-1}$, as one vector of $m + E - 1$ wide draws, omitted when
$m + E - 1 = 0$.
`crates/binary-jolt-verifier/src/bitz/piop/verify.rs::run` (`challenge_vector`) -/
abbrev jointDrawProtocolSpec (system : IntegerSystem) : OracleProtocolSpec :=
  jointDrawProtocolSpecOf system.jointDrawCount

/-- The $3E$ claim words: for each equation slot and side, the value of that form's multilinear
extension over the record slots at the record point.
`crates/binary-jolt-verifier/src/bitz/piop/claims.rs::Side` -/
abbrev claimValuesProtocolSpec (system : IntegerSystem) : OracleProtocolSpec :=
  OracleProtocolSpec.message (Fin system.equationCount → FormSide → Word) fun _ =>
    OracleProtocolSpec.done

/-- The draw of the $3E$ claim weights $\lambda$, in claim order $3e + \text{side}$.
`crates/binary-jolt-verifier/src/bitz/piop/verify.rs::run` (`challenge_vector`) -/
abbrev claimWeightsProtocolSpec (system : IntegerSystem) : OracleProtocolSpec :=
  OracleProtocolSpec.challenge (Fin (3 * system.equationCount) → WideDraw) OracleProtocolSpec.done

/-- The value word $u$ of the bits' multilinear extension modulo $q$ at the bit point.
`crates/binary-jolt-verifier/src/bitz/piop/verify.rs::run` -/
abbrev bitValueProtocolSpec : OracleProtocolSpec :=
  OracleProtocolSpec.message Word fun _ => OracleProtocolSpec.done

/-- The part of the front after the record Sum-check: the claim words, the claim weights, the
bit Sum-check and the value word. -/
abbrev queryProtocolSpec (system : IntegerSystem) : OracleProtocolSpec :=
  FreeM.append (claimValuesProtocolSpec system) fun _ =>
    FreeM.append (claimWeightsProtocolSpec system) fun _ =>
      Choreo.repeatProtocolSpec (fun _ => innerRoundProtocolSpec) system.logBits
        bitValueProtocolSpec

/-- **The front modulo $q$**: the joint draw, $m$ rounds over the record slots, then
`queryProtocolSpec`. Its types do not depend on $q$.
`crates/binary-jolt-verifier/src/bitz/piop/verify.rs::run` -/
abbrev modularFrontProtocolSpec (system : IntegerSystem) : OracleProtocolSpec :=
  FreeM.append (jointDrawProtocolSpec system) fun _ =>
    Choreo.repeatProtocolSpec (fun _ => outerRoundProtocolSpec) system.logRecords
      (queryProtocolSpec system)

/-- The choice of the prime by Rust's rules: nothing for a fixed prime, and for a sampled prime
one draw of all the raw values the sampler may read (`RawDraws`).
-- NOTE: Rust squeezes the raw draws one at a time and stops when the sampler returns; here the
-- verifier draws all 19,788 at once. The sampler reads them in order and ignores the rest, so the
-- sampled prime has the same distribution. -/
def primeProtocolSpec : PrimeSource → OracleProtocolSpec
  | .fixed .. => OracleProtocolSpec.done
  | .sampled .. => OracleProtocolSpec.challenge RawDraws OracleProtocolSpec.done

/-- Every challenge of the prime choice is uniform: the raw draws of a sampled prime are
independent uniform 128-bit values. -/
instance primeUniformChallenges : (source : PrimeSource) →
    Choreo.HasUniformChallenges (primeProtocolSpec source)
  | .fixed .. => Choreo.HasUniformChallenges.done
  | .sampled .. => Choreo.HasUniformChallenges.challenge RawDraws OracleProtocolSpec.done

/-- The choice of the prime by the ideal sampler: one uniform prime of the interval. -/
abbrev idealPrimeProtocolSpec (interval : SamplingInterval) : OracleProtocolSpec :=
  OracleProtocolSpec.challenge (AllowedPrime interval) OracleProtocolSpec.done

/-- **The prime-field prefix with Rust's prime source**: the choice of the prime, then the front
modulo $q$. `crates/binary-jolt-verifier/src/bitz/front.rs::verify_arithmetic_stream` -/
abbrev bitzFrontProtocolSpec (source : PrimeSource) (system : IntegerSystem) :
    OracleProtocolSpec :=
  FreeM.append (primeProtocolSpec source) fun _ => modularFrontProtocolSpec system

/-- **The prime-field prefix with the ideal sampler**: a uniform prime of the interval, then the front
modulo $q$. -/
abbrev idealBitzFrontProtocolSpec (interval : SamplingInterval) (system : IntegerSystem) :
    OracleProtocolSpec :=
  FreeM.append (idealPrimeProtocolSpec interval) fun _ => modularFrontProtocolSpec system

/-- Every challenge of a joint draw is uniform; a draw of no coordinates has no challenge. -/
instance jointDrawUniformChallenges : (count : ℕ) →
    Choreo.HasUniformChallenges (jointDrawProtocolSpecOf count)
  | 0 => Choreo.HasUniformChallenges.done
  | count + 1 =>
    Choreo.HasUniformChallenges.challenge (Fin (count + 1) → WideDraw) OracleProtocolSpec.done

/-- Every challenge of the part after the record Sum-check is uniform. -/
instance queryUniformChallenges (system : IntegerSystem) :
    Choreo.HasUniformChallenges (queryProtocolSpec system) :=
  @Choreo.HasUniformChallenges.append _ _ inferInstance fun _ =>
    @Choreo.HasUniformChallenges.append _ _ inferInstance fun _ =>
      @Choreo.HasUniformChallenges.repeatProtocolSpec _ _ _ (fun _ => inferInstance) inferInstance

/-- Every challenge of the front modulo $q$ is uniform: each wide draw is a uniform 320-bit
value. -/
instance modularFrontUniformChallenges (system : IntegerSystem) :
    Choreo.HasUniformChallenges (modularFrontProtocolSpec system) :=
  @Choreo.HasUniformChallenges.append _ _ (jointDrawUniformChallenges system.jointDrawCount) fun _ =>
    @Choreo.HasUniformChallenges.repeatProtocolSpec _ _ _ (fun _ => inferInstance)
      (queryUniformChallenges system)

/-- Every challenge of the front with Rust's prime source is uniform. -/
instance bitzFrontUniformChallenges (source : PrimeSource) (system : IntegerSystem) :
    Choreo.HasUniformChallenges (bitzFrontProtocolSpec source system) :=
  @Choreo.HasUniformChallenges.append _ _ (primeUniformChallenges source) fun _ =>
    modularFrontUniformChallenges system

/-- Every challenge of the front with the ideal sampler is uniform, the prime among the primes
of the interval. -/
noncomputable instance idealBitzFrontUniformChallenges (interval : SamplingInterval)
    (system : IntegerSystem) :
    Choreo.HasUniformChallenges (idealBitzFrontProtocolSpec interval system) :=
  @Choreo.HasUniformChallenges.append _ _ inferInstance fun _ =>
    modularFrontUniformChallenges system

/-- The probability that the remainder modulo $q$ of a uniform 320-bit draw takes a given value,
bounded for every $q \ge q_{\min}$: at most $\lceil 2^{320}/q \rceil / 2^{320} \le
1/q_{\min} + 2^{-320}$. Each atom of a challenge's Schwartz–Zippel loss costs this much. -/
noncomputable def wideDrawAtom (primeLow : ℕ) : ℝ≥0∞ :=
  (primeLow : ℝ≥0∞)⁻¹ + ((2 : ℝ≥0∞) ^ 320)⁻¹

/-- **The error of each challenge of the front modulo $q$**, for primes at least `primeLow`,
in atoms of `wideDrawAtom` (`crates/binary-jolt-verifier/src/bitz/plan/prime.rs::FqSites`):
* the joint draw: $m$ atoms for the zero-check point and one more for the equation weights when
  $E > 1$; when $m + E - 1 = 0$ the draw is omitted and has no node to charge;
* each record round: two atoms, for a round polynomial of degree two;
* the claim weights: one atom;
* each bit round: two atoms. -/
noncomputable def modularFrontRoundError (system : IntegerSystem) (primeLow : ℕ) :
    ChallengeNode oracleRoles (modularFrontProtocolSpec system) → ℝ≥0∞ :=
  combineDraw (m := fun _ => ℝ≥0∞) oracleRoles (jointDrawProtocolSpec system)
    (fun _ => Choreo.repeatProtocolSpec (fun _ => outerRoundProtocolSpec) system.logRecords
      (queryProtocolSpec system))
    (fun _ => ((system.logRecords + if 1 < system.equationCount then 1 else 0 : ℕ) : ℝ≥0∞) *
      wideDrawAtom primeLow) fun _ =>
  Choreo.repeatNodes (M := fun _ => ℝ≥0∞) (roles := oracleRoles)
    (p := fun _ => outerRoundProtocolSpec) system.logRecords (queryProtocolSpec system)
    (fun _ _ => 2 * wideDrawAtom primeLow) <|
  combineDraw (m := fun _ => ℝ≥0∞) oracleRoles (claimValuesProtocolSpec system)
    (fun _ => FreeM.append (claimWeightsProtocolSpec system) fun _ =>
      Choreo.repeatProtocolSpec (fun _ => innerRoundProtocolSpec) system.logBits
        bitValueProtocolSpec)
    (fun _ => 0) fun _ =>
  combineDraw (m := fun _ => ℝ≥0∞) oracleRoles (claimWeightsProtocolSpec system)
    (fun _ => Choreo.repeatProtocolSpec (fun _ => innerRoundProtocolSpec) system.logBits
      bitValueProtocolSpec)
    (fun _ => wideDrawAtom primeLow) fun _ =>
  Choreo.repeatNodes (M := fun _ => ℝ≥0∞) (roles := oracleRoles)
    (p := fun _ => innerRoundProtocolSpec) system.logBits bitValueProtocolSpec
    (fun _ _ => 2 * wideDrawAtom primeLow) fun _ => 0

/-- The smallest prime a source can give: the fixed prime, or the low end of the interval. -/
def PrimeSource.primeLow : PrimeSource → ℕ
  | .fixed prime .. => prime
  | .sampled interval _ => interval.low

/-- The error of the prime choice of a source, for the integer bound $D$:
* a fixed prime draws nothing, so its error is zero; soundness then needs $2^D \le q$;
* a sampled prime is bad when it divides a nonzero residual or is composite. A nonzero residual
  below $2^D$ has at most $k$ = `primeFactorCap` $L$ $D$ prime factors at least $L$, each sampled
  with probability at most $1/P_{\mathrm{lower}}$, and a composite passes with probability at
  most $2^{-128}$ (spec section 9.1: $\varepsilon_{\mathrm{prime}} \le k/P_{\mathrm{lower}} +
  2^{-128}$). -/
noncomputable def primeError (source : PrimeSource) (logBound : ℕ) :
    ChallengeNode oracleRoles (primeProtocolSpec source) → ℝ≥0∞ :=
  match source with
  | .fixed .. => fun _ => 0
  | .sampled interval _ => fun _ =>
      (primeFactorCap interval.low logBound : ℝ≥0∞) / interval.primeCountLower +
        ((2 : ℝ≥0∞) ^ 128)⁻¹

/-- **The error of each challenge of the front with Rust's prime source**: `primeError` at the
prime draw, then `modularFrontRoundError` with primes at least `PrimeSource.primeLow`. -/
noncomputable def bitzFrontRoundError (source : PrimeSource) (system : IntegerSystem) :
    ChallengeNode oracleRoles (bitzFrontProtocolSpec source system) → ℝ≥0∞ :=
  combineDraw (m := fun _ => ℝ≥0∞) oracleRoles (primeProtocolSpec source)
    (fun _ => modularFrontProtocolSpec system) (primeError source system.logBound)
    fun _ => modularFrontRoundError system source.primeLow

/-- **The error of each challenge of the front with the ideal sampler**: $k/P_{\mathrm{lower}}$
at the prime draw, with no composite term, then `modularFrontRoundError` with primes at least
$L$. -/
noncomputable def idealBitzFrontRoundError (interval : SamplingInterval) (system : IntegerSystem) :
    ChallengeNode oracleRoles (idealBitzFrontProtocolSpec interval system) → ℝ≥0∞ :=
  combineDraw (m := fun _ => ℝ≥0∞) oracleRoles (idealPrimeProtocolSpec interval)
    (fun _ => modularFrontProtocolSpec system)
    (fun _ => (primeFactorCap interval.low system.logBound : ℝ≥0∞) / interval.primeCountLower)
    fun _ => modularFrontRoundError system interval.low

end BinaryJoltQed.Piop.Integer
