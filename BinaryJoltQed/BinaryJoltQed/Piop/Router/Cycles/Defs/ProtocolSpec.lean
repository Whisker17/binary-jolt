import ArkLib.ProofSystem.Sumcheck.Batch
import ArkLib.ProofSystem.Sumcheck.CodecLoop
import BinaryJoltQed.Piop.Field
import BinaryJoltQed.Verifier.Stages.Router.Cycles

/-!
# Message and challenge types and soundness error of the router cycle Sum-check

`routerCyclesProtocolSpec` specifies the types and order of the messages and challenges of the
router cycle Sum-check, batch `router.cycles`. Five members, one per router
(Variant, Shift, Memory, Compare, Branch), each reduce a router fold at the slot point $x$ to
openings at a common cycle point $r_3$. The verifier draws five batching coefficients
$\beta \in \mathbb{F}_{2^{128}}^5$ as one challenge, then runs $t$ rounds of Sum-check whose round
polynomials have degree at most five. Last, the prover sends the 18 opening values.

## Main definitions

* `quinticCodec`: the coefficients of each degree-5 round polynomial that the prover sends.
* `configuredCoreSpec`, `configuredCoreRoundError`: the messages, challenges and errors common
  to the base and configured batches.
* `valuesProtocolSpec`: the prover's message of the 18 opening values.
* `routerCyclesProtocolSpec`: the types and order of the messages and challenges.
* `routerCyclesRoundError`: the soundness error charged to each verifier challenge.
* `routerCyclesUniformChallenges`: every challenge is drawn uniformly.

## Main statements

* `RouterCyclesPathErrorLe` (in `Statements.lean`) bounds the sum of these errors along any
  execution by $(1 + 5t)/2^{128}$.
-/

namespace BinaryJoltQed.Piop.Router.Cycles

open scoped ENNReal NNReal
open Interactive Interaction PFunctor FreeM Sumcheck Verifier.Transcript
open BinaryJoltQed.Verifier.Stages.Router.Cycles (Values)

/-- The message format of a Sum-check round of degree five: the prover sends the coefficients
$p_0, p_2, p_3, p_4, p_5$ of the round polynomial $p(X) = \sum_{i \le 5} p_i X^i$ and omits $p_1$.
The verifier recovers $p_1$ from the current claimed sum $c$: over $\mathbb{F}_{2^{128}}$ the
round check $c = p(0) + p(1)$ gives $p_1 = c + p_2 + p_3 + p_4 + p_5$.
`crates/binary-jolt-verifier/src/sumcheck.rs::RoundEvidence::reduce` -/
abbrev quinticCodec : Codec F128 5 := Codec.omitCoeff 1

/-- The messages and challenges of a batch core with `count` members and opening values of type
`Opening`: one draw of the batching coefficients, $t$ compressed rounds of degree five, and the
opening values. With five members and the 18 router values it is `routerCyclesProtocolSpec`. -/
abbrev configuredCoreSpec (logCycles count : ℕ) (Opening : Type) : OracleProtocolSpec :=
  FreeM.append (Batching.combineClaimsProtocolSpec (Fin count → F128)) fun _ =>
    FreeM.append (quinticCodec.sumcheckProtocolSpec logCycles) fun _ =>
      OracleProtocolSpec.message Opening fun _ => OracleProtocolSpec.done

/-- The round-by-round error of each challenge of a batch core: $1/q$ for the batching
coefficients, whatever the number of members, and $5/q$ for each round challenge. -/
noncomputable def configuredCoreRoundError (logCycles count : ℕ) (Opening : Type) :
    ChallengeNode oracleRoles (configuredCoreSpec logCycles count Opening) → ℝ≥0∞ :=
  combineDraw (m := fun _ => ℝ≥0∞) oracleRoles
    (Batching.combineClaimsProtocolSpec (Fin count → F128))
    (fun _ => FreeM.append (quinticCodec.sumcheckProtocolSpec logCycles) fun _ =>
      OracleProtocolSpec.message Opening fun _ => OracleProtocolSpec.done)
    (fun _ => (Fintype.card F128 : ℝ≥0∞)⁻¹) fun _ =>
  combineDraw (m := fun _ => ℝ≥0∞) oracleRoles (quinticCodec.sumcheckProtocolSpec logCycles)
    (fun _ => OracleProtocolSpec.message Opening fun _ => OracleProtocolSpec.done)
    (quinticCodec.sumcheckRbrError logCycles) fun _ _ => 0

/-- The prover's last message: the 18 opening values of the five members, in wire order
(`Verifier.Stages.Router.Cycles.Values`).
`crates/binary-jolt-verifier/src/proof/router_cycle.rs::RouterCycleValues` -/
abbrev valuesProtocolSpec : OracleProtocolSpec :=
  OracleProtocolSpec.message Values fun _ => OracleProtocolSpec.done

/-- The messages and challenges of the router cycle Sum-check for a trace of $2^t$ cycles,
$t$ = `logCycles`, in order:
1. the verifier draws the batching coefficients $\beta \in \mathbb{F}_{2^{128}}^5$ as one
   challenge, the seed of `Batching.combineClaims` with the independent generator;
2. $t$ Sum-check rounds, each a compressed round polynomial of degree five (`quinticCodec`)
   followed by a verifier challenge;
3. the prover sends the 18 opening values (`valuesProtocolSpec`).

Rust draws the five coefficients one at a time; here they are one draw of a vector, which has the
same distribution.
`crates/binary-jolt-verifier/src/stages/router/cycles/verify.rs::verify_drawn` -/
abbrev routerCyclesProtocolSpec (logCycles : ℕ) : OracleProtocolSpec :=
  configuredCoreSpec logCycles 5 Values

/-- The round-by-round soundness error of each verifier challenge of the router cycle Sum-check,
for field size $q = |\mathbb{F}_{2^{128}}|$:
* $1/q$ for the batching coefficients: a family of fold claims with a false member combines to a
  true claim only when $\beta$ is orthogonal to the nonzero error vector, which a uniform $\beta$
  is with probability $1/q$ (`CoreDefinitions.prob_dotProduct_independentGenerator_eq_zero`);
* $5/q$ for the challenge of each of the $t$ Sum-check rounds, since every round polynomial has
  degree at most five.

The prover sends the values after the last round challenge and the verifier draws no further
challenge, so that step adds no error. -/
noncomputable def routerCyclesRoundError (logCycles : ℕ) :
    ChallengeNode oracleRoles (routerCyclesProtocolSpec logCycles) → ℝ≥0∞ :=
  configuredCoreRoundError logCycles 5 Values

/-- Uniform sampling of every verifier challenge of the router cycle Sum-check: the five
batching coefficients uniformly from $\mathbb{F}_{2^{128}}^5$ as one draw, then each round
challenge independently and uniformly from $\mathbb{F}_{2^{128}}$. -/
@[reducible] noncomputable instance routerCyclesUniformChallenges (logCycles : ℕ) :
    Choreo.HasUniformChallenges (routerCyclesProtocolSpec logCycles) :=
  @Choreo.HasUniformChallenges.append _ _ inferInstance fun _ =>
    @Choreo.HasUniformChallenges.append _ _ inferInstance fun _ => inferInstance

end BinaryJoltQed.Piop.Router.Cycles
