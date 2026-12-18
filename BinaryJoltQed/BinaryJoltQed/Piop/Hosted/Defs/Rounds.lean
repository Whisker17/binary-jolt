import ArkLib.ProofSystem.Sumcheck.CodecLoop
import BinaryJoltQed.Piop.Field
import BinaryJoltQed.Verifier.Transcript.Encode

/-!
# Sum-check rounds with a degree for every round

A host batch runs its Sum-check rounds with a degree schedule: round $j$ has its
own degree bound $d_j$, and the prover sends $d_j$ field elements in that round, the coefficients
$p_0, p_2, \ldots, p_{d_j}$ of the round polynomial, omitting $p_1$. ArkLib's loop
`Sumcheck.Summand.sumcheckWith` uses one codec for every round. This file gives the loop with one
codec per round, built from ArkLib's rounds `Sumcheck.Summand.roundWith` and its loop combinator
`Choreo.repeatDown`, and the round-by-round error that charges $d_j / |\mathbb{F}|$ to round $j$.

Rounds are indexed as in ArkLib's loop, by the number `k` of variables left after the round. In
an `n`-round loop, the round with `k` variables left after it is round `n - 1 - k` in draw order
(`degreeLeftOf` converts a schedule in draw order).

## Main definitions

* `scheduledCodec`: the codec of one round of degree `roundDegree` inside a summand of degree
  bound `bound`.
* `degreeLeftOf`: a degree schedule in draw order, indexed by the variables left after a round.
* `scheduledSumcheckProtocolSpec`, `scheduledSumcheck`: the loop with a codec per round.
* `scheduledRbrError`: the round-by-round error, $d_j / |\mathbb{F}|$ at round $j$.

## Main statements

None. The completeness and soundness of host batches built on this loop are stated in
`BinaryJoltQed.Piop.Hosted.Statements`.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Hosted

open scoped ENNReal NNReal
open Interactive Interaction Sumcheck Verifier.Transcript
open Sumcheck.Impl.Representation (Message)

/-- The message format of a Sum-check round of degree `roundDegree` in a summand whose degree
bound is `bound`: the prover sends `roundDegree` field elements, the coefficients
$p_0, p_2, \ldots, p_{d}$ of the round polynomial with $d$ = `roundDegree`, and omits $p_1$. The
verifier sets the coefficients above $d$ to zero and recovers $p_1$ from the claimed sum, as
ArkLib's `Codec.omitCoeff 1` does at full degree. With `roundDegree = bound` this is
`Codec.omitCoeff 1`. The decoded polynomial always has degree at most `roundDegree`, which is
what lets a round of this codec charge only `roundDegree / |F|`.
`crates/binary-jolt-verifier/src/sumcheck.rs::RoundEvidence::reduce`,
`crates/binary-jolt-verifier/src/sumcheck.rs::degree_schedule` -/
def scheduledCodec (bound roundDegree : ℕ) : Codec F128 bound where
  Msg := Fin roundDegree → F128
  encode polynomial := fun index =>
    polynomial.val.coeff (if (index : ℕ) = 0 then 0 else (index : ℕ) + 1)
  decode rule claim message :=
    (Codec.omitCoeff (1 : Fin (bound + 1))).decode rule claim fun index : Fin bound =>
      if hIndex : (index : ℕ) < roundDegree then message ⟨index, hIndex⟩ else 0

/-- A degree schedule `schedule` of an `n`-round Sum-check, given in draw order (round `0` is
the first), as a function of the number `k` of variables left after the round, the index that
ArkLib's loops use. The round with `k` variables left after it is round `n - 1 - k`. Values at
`k ≥ n` are never read. -/
def degreeLeftOf {rounds : ℕ} (schedule : Fin rounds → ℕ) (variablesLeft : ℕ) : ℕ :=
  if hLeft : variablesLeft < rounds then schedule ⟨rounds - 1 - variablesLeft, by omega⟩ else 0

/-- The messages and challenges of an `n`-round Sum-check with a degree for every round: in each
round the prover sends the message of `scheduledCodec bound (degreeLeft k)` and the verifier
sends a challenge in $\mathbb{F}_{2^{128}}$, where `k` is the number of variables left after the
round. -/
abbrev scheduledSumcheckProtocolSpec (bound : ℕ) (degreeLeft : ℕ → ℕ) (rounds : ℕ) :
    OracleProtocolSpec :=
  Choreo.repeatDownProtocolSpec
    (fun variablesLeft => (scheduledCodec bound (degreeLeft variablesLeft)).roundProtocolSpec)
    rounds OracleProtocolSpec.done

/-- **Sum-check with a degree for every round**, over the summand `summand` of degree bound
`bound` and the Boolean grid `![0, 1]`. Each round is ArkLib's round `Summand.roundWith` with the
codec `scheduledCodec bound (degreeLeft k)`: the prover sends the round polynomial in that
format, the verifier checks that its values at `0` and `1` sum to the current claim, draws a
challenge, and passes on the polynomial's value at the challenge. As in ArkLib's loop, the final
claim is passed on unchecked. With a constant schedule equal to `bound`, this is ArkLib's
`sumcheckWith` with `Codec.omitCoeff 1`.
`crates/binary-jolt-verifier/src/sumcheck.rs::RoundEvidence::reduce` -/
def scheduledSumcheck {bound : ℕ} (summand : Summand F128 bound) (degreeLeft : ℕ → ℕ)
    (rounds : ℕ) (W : Type := Unit) :
    Choreo.OracleScript (F128 × summand.Stmt rounds) (summand.Oracle rounds)
      (F128 × summand.Stmt 0) (summand.Oracle 0)
      (scheduledSumcheckProtocolSpec bound degreeLeft rounds) W W :=
  Choreo.repeatDown (T := fun variablesLeft => F128 × summand.Stmt variablesLeft)
    (B := summand.Oracle) (W := fun _ => W)
    (p := fun variablesLeft =>
      (scheduledCodec bound (degreeLeft variablesLeft)).roundProtocolSpec) rounds
    (fun variablesLeft =>
      summand.roundWith ![0, 1] (scheduledCodec bound (degreeLeft variablesLeft)) variablesLeft W)
    (summand.sumcheckWith ![0, 1] (scheduledCodec bound 0) 0 W)

/-- The round-by-round error of `scheduledSumcheck`: $d / |\mathbb{F}_{2^{128}}|$ at the
challenge of a round of degree $d$, where $d$ = `degreeLeft k` for the round with `k` variables
left after it. A round polynomial of degree at most $d$ that differs from the true one agrees
with it at no more than $d$ points (Schwartz–Zippel). -/
def scheduledRbrError (bound : ℕ) (degreeLeft : ℕ → ℕ) (rounds : ℕ) :
    ChallengeNode oracleRoles (scheduledSumcheckProtocolSpec bound degreeLeft rounds) → ℝ≥0∞ :=
  Choreo.repeatDownNodes (M := fun _ => ℝ≥0∞) rounds OracleProtocolSpec.done
    (fun variablesLeft _ =>
      ((((degreeLeft variablesLeft : ℕ) : ℝ≥0) / Fintype.card F128 : ℝ≥0) : ℝ≥0∞))
    fun _ => 0

end BinaryJoltQed.Piop.Hosted
