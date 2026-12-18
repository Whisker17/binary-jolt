import BinaryJoltQed.Piop.CubicCodec
import BinaryJoltQed.Piop.ScaleClaim
import BinaryJoltQed.Protocol.Catalogue.Ids

/-!
# Message and challenge types and soundness error of the router slots batch

The router slots batch is the second batch (paper batch 2a, `sections/04_piop.tex`,
`figures/piop_stages`). The verifier draws the two lane coefficients $c_A, c_B$ and the batching
coefficient $\beta$, then runs 17 rounds of Sum-check over the 17 slot coordinates with round
polynomials of degree two. Last, the prover sends the five router folds at the slot point $x$.

## Main definitions

* `quadraticCodec`: the coefficients of each quadratic round polynomial that the prover sends.
* `laneCoefficientProtocolSpec`, `foldProtocolSpec`: the first and the last step.
* `routerSlotsProtocolSpec`: the types and order of the messages and challenges.
* `routerSlotsProtocolSpecParts`: the same specification built from four steps.
* `routerSlotsUniformChallenges`: every challenge is drawn uniformly.
* `routerSlotsRoundError`: the soundness error charged to each verifier challenge.

## Main results

* `routerSlotsProtocolSpec_eq_parts`: both specifications give the same message and challenge
  sequence.
-/

namespace BinaryJoltQed.Piop.Router.Slots

open scoped ENNReal NNReal
open Interactive Interaction PFunctor FreeM Sumcheck BinaryJoltQed.Verifier.Transcript
open BinaryJoltQed.Protocol (Router)

/-- The number of slot coordinates, and of Sum-check rounds: `SHORT_VARIABLES`
(`crates/binary-jolt-verifier/src/public/routes.rs::SHORT_VARIABLES`). -/
abbrev slotCount : ℕ := 17

/-- The message format of a quadratic Sum-check round: the prover sends the coefficients $p_0, p_2$
of the round polynomial $p(X) = p_0 + p_1 X + p_2 X^2$ and omits $p_1$. The verifier recovers
$p_1$ from the current claimed sum $s$ by the round check $s = p(0) + p(1)$, which over
$\mathbb{F}_{2^{128}}$ gives $p_1 = s + p_2$.
`crates/binary-jolt-verifier/src/sumcheck.rs::RoundEvidence::reduce` -/
abbrev quadraticCodec : Codec F128 2 := Codec.omitCoeff 1

/-- The draw of the two lane coefficients $(c_A, c_B) \in \mathbb{F}_{2^{128}}^2$ as one
challenge. Rust draws them as two scalars in a row (`RouterShortLane`'s challenges `laneA`,
`laneB`); the ledger counts them as one node.
`crates/binary-jolt-verifier/src/stages/router/slots/lane.rs::RouterShortLane` -/
abbrev laneCoefficientProtocolSpec : OracleProtocolSpec :=
  OracleProtocolSpec.challenge (Fin 2 → F128) OracleProtocolSpec.done

/-- The last step: the prover sends the five router folds, one field element per router, and
the verifier draws no challenge.
`crates/binary-jolt-verifier/src/claims/router_short.rs::RouterShortOutputClaims` -/
abbrev foldProtocolSpec : OracleProtocolSpec :=
  OracleProtocolSpec.message (Router → F128) fun _ => OracleProtocolSpec.done

/-- The messages and challenges of the router slots batch, in order:
1. the verifier draws the lane coefficients $(c_A, c_B)$ as one challenge;
2. the verifier draws the batching coefficient $\beta$. The batch has one member, so there is one
   coefficient;
3. 17 Sum-check rounds, each a compressed quadratic round polynomial (`quadraticCodec`) followed by
   a verifier challenge;
4. the prover sends the five router folds (`foldProtocolSpec`).
`crates/binary-jolt-verifier/src/bitz/bridge/slots/stream.rs::verify_stream` -/
abbrev routerSlotsProtocolSpec : OracleProtocolSpec :=
  FreeM.append laneCoefficientProtocolSpec fun _ =>
    OracleProtocolSpec.challenge F128 <|
      FreeM.append (quadraticCodec.sumcheckProtocolSpec slotCount) fun _ => foldProtocolSpec

/-- `routerSlotsProtocolSpec` as four steps: the lane coefficients, the batching coefficient
(`scaleProtocolSpec`), the Sum-check rounds and the folds. -/
abbrev routerSlotsProtocolSpecParts : OracleProtocolSpec :=
  FreeM.append laneCoefficientProtocolSpec fun _ =>
    FreeM.append (scaleProtocolSpec F128) fun _ =>
      FreeM.append (quadraticCodec.sumcheckProtocolSpec slotCount) fun _ => foldProtocolSpec

/-- The four steps specify exactly the messages and challenges of the router slots batch. -/
theorem routerSlotsProtocolSpec_eq_parts : routerSlotsProtocolSpec = routerSlotsProtocolSpecParts :=
  rfl

/-- Uniform sampling of every verifier challenge of the router slots batch: the lane coefficients
uniformly from $\mathbb{F}_{2^{128}}^2$ as one draw, then the batching coefficient and each round
challenge independently and uniformly from $\mathbb{F}_{2^{128}}$. -/
@[reducible] noncomputable instance routerSlotsUniformChallenges :
    Choreo.HasUniformChallenges routerSlotsProtocolSpec :=
  show Choreo.HasUniformChallenges routerSlotsProtocolSpecParts from
  @Choreo.HasUniformChallenges.append _ _ inferInstance fun _ =>
    @Choreo.HasUniformChallenges.append _ _ inferInstance fun _ =>
      @Choreo.HasUniformChallenges.append _ _ inferInstance fun _ => inferInstance

/-- The round-by-round soundness error of each verifier challenge of the router slots batch, for
field size $q = |\mathbb{F}_{2^{128}}|$, as in the ledger (`docs/arklib-model/ledger.md`, row
`router/slots`):
* $1/q$ for the lane coefficients: a false input claim makes the difference between the claimed
  and the true value of $c_A v_A + c_B v_B + v_C$ a nonzero affine form in $(c_A, c_B)$, which
  vanishes with probability at most $1/q$;
* $1/q$ for the batching coefficient, which loses a false claim only when it is zero;
* $2/q$ for the challenge of each of the 17 Sum-check rounds, since the round polynomial has
  degree at most two.

The prover sends the folds after the last round challenge. The verifier draws no further
challenge, so this step adds no error. -/
noncomputable def routerSlotsRoundError :
    ChallengeNode oracleRoles routerSlotsProtocolSpec → ℝ≥0∞ :=
  combineDraw (m := fun _ => ℝ≥0∞) oracleRoles laneCoefficientProtocolSpec
    (fun _ => FreeM.append (scaleProtocolSpec F128) fun _ =>
      FreeM.append (quadraticCodec.sumcheckProtocolSpec slotCount) fun _ => foldProtocolSpec)
    (fun _ => (Fintype.card F128 : ℝ≥0∞)⁻¹) fun _ =>
  combineDraw (m := fun _ => ℝ≥0∞) oracleRoles (scaleProtocolSpec F128)
    (fun _ => FreeM.append (quadraticCodec.sumcheckProtocolSpec slotCount) fun _ =>
      foldProtocolSpec)
    (fun _ => (Fintype.card F128 : ℝ≥0∞)⁻¹) fun _ =>
  combineDraw (m := fun _ => ℝ≥0∞) oracleRoles
    (quadraticCodec.sumcheckProtocolSpec slotCount) (fun _ => foldProtocolSpec)
    (quadraticCodec.sumcheckRbrError slotCount) fun _ _ => 0

end BinaryJoltQed.Piop.Router.Slots
