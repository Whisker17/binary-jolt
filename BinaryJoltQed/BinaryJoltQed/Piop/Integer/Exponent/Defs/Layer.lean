import ArkLib.Interactive.Choreo.Lift
import ArkLib.ProofSystem.Sumcheck.EqFactored
import ArkLib.ProofSystem.Sumcheck.WeightedLoop
import BinaryJoltQed.Piop.Hosted.Defs.Summand
import BinaryJoltQed.Piop.Integer.Exponent.Defs.Forest

/-!
# The equality-factored Sum-check of an exponent layer

At a point $\zeta$ of the parent table the verifier holds the claim
$$c = \sum_y \mathrm{eq}(\zeta,y) \prod_{h < 4} \tilde V_h(y),$$
where $V_h$ is the table of child $h$ of each parent. All four tables come from the same
forest. We interpolate them separately and multiply the four polynomials on one oracle bundle.
ArkLib's weighted Sum-check keeps the equality factor out of the round polynomial, so the prover
sends four coefficients per round.

## Main definitions

* `layerProduct`, `layerSummand`: the product of the four child polynomials on the shared oracles.
* `layerCodec`: the coefficients of a round polynomial that the prover sends.
* `LayerState`, `layerRounds`: the input and output claims and the rounds between them.

## Main results

ArkLib's `WeightedSummand.sumcheckWith_rbrSoundness` gives the error $4/2^{128}$ per round.
The verifier checks the final product and draws the child selector in `exponentLayer`.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Integer

open CPoly Interactive Sumcheck BF128Ghash

/-- The multilinear extension of a child table as a Sum-check input of degree one.
Coordinate $i$ is bit $i$ of the parent index, starting at the least significant bit. -/
def layerFactor {R : Type} [CommRing R] [DecidableEq R] {count : ℕ}
    (values : Fin (2 ^ count) → R) : Sumcheck.Input R 1 count :=
  let valuesOnCube := fun vertex : Fin count → Fin 2 => values (finFunctionFinEquiv vertex)
  ⟨CMvPolynomial.MLE valuesOnCube, CMvPolynomial.degreeOf_MLE_le valuesOnCube⟩

/-- The product of two Sum-check inputs in the same variables. Their individual degree bounds
add, so four multilinear factors give a bound of four. -/
def multiplyLayerFactors {R : Type} [CommRing R] [DecidableEq R]
    {count leftDegree rightDegree : ℕ} (left : Sumcheck.Input R leftDegree count)
    (right : Sumcheck.Input R rightDegree count) :
    Sumcheck.Input R (leftDegree + rightDegree) count :=
  ⟨left.val * right.val, fun coordinate =>
    (degreeOf_mul_le coordinate _ _).trans
      (Nat.add_le_add (left.property coordinate) (right.property coordinate))⟩

/-- The product $\prod_{h < 4} \tilde V_h$ of the four child polynomials of a layer.
Each factor reads the same level tables at the bit query's point modulo the prime.
`crates/binary-jolt-verifier/src/bitz/exponent/gkr.rs::layer_instance` -/
def layerProduct {inputLogBits prime : ℕ} (schedule : ExponentSchedule inputLogBits)
    (point : Fin inputLogBits → ZMod prime) (table : ℕ → ℕ → Bool) (layer : ℕ) :
    Sumcheck.Input ConcreteBF128Ghash 4 (schedule.parentVars layer) :=
  let factor := fun child : Fin 4 => layerFactor (schedule.childTable point table layer child)
  multiplyLayerFactors (multiplyLayerFactors (factor 0) (factor 1))
    (multiplyLayerFactors (factor 2) (factor 3))

/-- The layer's degree-four summand. Its statement gives the polynomial as a function of the
shared oracle data and records the challenges in draw order. Fixing a variable leaves the
oracles unchanged. The initial polynomial in `layerRounds` is `layerProduct`. -/
def layerSummand (bundle : OracleBundle) : Summand ConcreteBF128Ghash 4 :=
  (Hosted.symbolicSummand bundle 4).recordChallenges

/-- The prover sends $h_1, \dots, h_4$ of the round polynomial $h$. For parent coordinate
$\zeta_j$ ArkLib recovers $h_0$ from $(1-\zeta_j)h(0)+\zeta_j h(1)=c$.
`crates/binary-jolt-verifier/src/bitz/exponent/gkr.rs::LayerVerifier::verify_rounds` -/
abbrev layerCodec : Codec ConcreteBF128Ghash 4 := Codec.omitCoeff 0

/-- The claim at a point of the parents' $C + 2j + s$ variables in layer $j$.
Before the rounds it concerns the parent table, and afterwards the four child polynomials. -/
structure LayerState {inputLogBits : ℕ} (schedule : ExponentSchedule inputLogBits)
    (layer : ℕ) where
  /-- The parent point $\zeta$ before the rounds, or the round challenges afterwards. -/
  point : Fin (schedule.parentVars layer) → ConcreteBF128Ghash
  /-- The claimed value. -/
  claim : ConcreteBF128Ghash

/-- **The rounds of one layer.** ArkLib reduces the claim at the parent point to the claim
$\prod_{h < 4} \tilde V_h(r) = c'$ at the round challenges $r$. The map `table` reads all levels
from one bundle. With no parent variables the loop returns the input claim and the empty point.
`crates/binary-jolt-verifier/src/bitz/exponent/gkr.rs::LayerVerifier::verify_rounds` -/
def layerRounds {inputLogBits prime : ℕ} (schedule : ExponentSchedule inputLogBits)
    (bundle : OracleBundle) (table : bundle.Data → ℕ → ℕ → Bool)
    (point : Fin inputLogBits → ZMod prime) (layer : ℕ) :
    Choreo.OracleScript (LayerState schedule layer) bundle (LayerState schedule layer) bundle
      (layerCodec.sumcheckProtocolSpec (schedule.parentVars layer)) :=
  fun state =>
    let initial := fun data : bundle.Data => layerProduct schedule point (table data) layer
    ((layerSummand bundle).eqFactored.sumcheckWith layerCodec (schedule.parentVars layer) Unit
      (state.claim, (initial, []), state.point)).mapStmt fun result =>
        ⟨Hosted.pointOfChallenges (schedule.parentVars layer) result.2.1.2, result.1⟩

end BinaryJoltQed.Piop.Integer
