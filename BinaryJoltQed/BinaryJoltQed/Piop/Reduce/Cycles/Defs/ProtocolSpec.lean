import BinaryJoltQed.Piop.Reduce.Cycles.Defs.Native

/-!
# Message and challenge types and soundness error of the final cycle reduction

The verifier first draws the member coefficients $(\delta, \kappa, \gamma, \mu, \gamma_F)$ as one
challenge. Then the host batch of `Piop.Hosted` runs (`Hosted.hostProtocolSpec`): one batching
coefficient per native claim and hosted member, drawn with ArkLib's `Batching.combineClaims`; $t$
Sum-check rounds of degree $D$; the $W_T$ trace column values $C$; and the members' output claims,
of which there are none.

## Main definitions

* `coefficientProtocolSpec`: the draw of the member coefficients.
* `reduceCyclesProtocolSpec`: the types and order of all messages and challenges.
* `reduceCyclesRoundError`: the soundness error charged to each verifier challenge.
* `reduceCyclesUniformChallenges`: every challenge is drawn uniformly.

## Main statements

None. `Statements.lean` bounds the sum of the errors along an execution
(`ReduceCyclesPathErrorLe`).
-/

noncomputable section

namespace BinaryJoltQed.Piop.Reduce.Cycles

open scoped ENNReal NNReal
open Interactive Interaction PFunctor FreeM Hosted
open BinaryJoltQed.Verifier BinaryJoltQed.Verifier.Transcript

variable {admitted : Admitted} {O : OracleBundle}

/-- The draw of the member coefficients $(\delta, \kappa, \gamma, \mu, \gamma_F)$ as one
challenge. -/
abbrev coefficientProtocolSpec (shape : BatchShape admitted) : OracleProtocolSpec :=
  OracleProtocolSpec.challenge (MemberCoefficients shape) OracleProtocolSpec.done

/-- **The messages and challenges of the final cycle reduction**, in order:
1. the verifier draws the member coefficients $(\delta, \kappa, \gamma, \mu, \gamma_F)$ as one
   challenge. Rust draws them as scalars in this order, with no message between them;
2. the host batch (`Hosted.hostProtocolSpec`) of the native part and the hosted members: the
   batching coefficients, the $t$ rounds of degree $D$, the trace column values $C$, and the
   members' output claims (none);
3. nothing more: the verifier's output computation draws nothing.

The native part enters only through its shape (`nativeShape`), so the types do not depend on the
input statement.
`crates/binary-jolt-verifier/src/stages/reduce/cycles/verify.rs::verify_stream` -/
abbrev reduceCyclesProtocolSpec (view : TableView admitted O) (shape : BatchShape admitted) :
    OracleProtocolSpec :=
  OracleProtocolSpec.challenge (MemberCoefficients shape) <|
    FreeM.append (hostProtocolSpec (nativeShape view shape) (familyShapes view shape)) fun _ =>
      OracleProtocolSpec.done

/-- **The round-by-round soundness error of each verifier challenge**, for
$q = |\mathbb{F}_{2^{128}}|$:
* $1/q$ for the member coefficients. Each member claim is affine in its own coefficients, so a
  false input claim makes its member claim true only on a hyperplane;
* the error of the host batch, `Hosted.hostRbrError`: $1/q$ for the batching coefficients and
  $d_j/q$ for round $j$ of degree $d_j = D$.

These are the errors of the `reduce/cycles` row of `docs/arklib-model/ledger.md`, with the host
error added. -/
def reduceCyclesRoundError (view : TableView admitted O) (shape : BatchShape admitted) :
    ChallengeNode oracleRoles (reduceCyclesProtocolSpec view shape) → ℝ≥0∞ :=
  combineDraw (m := fun _ => ℝ≥0∞) oracleRoles (coefficientProtocolSpec shape)
    (fun _ => FreeM.append (hostProtocolSpec (nativeShape view shape) (familyShapes view shape))
      fun _ => OracleProtocolSpec.done)
    (fun _ => (Fintype.card F128 : ℝ≥0∞)⁻¹) fun _ =>
  combineDraw (m := fun _ => ℝ≥0∞) oracleRoles
    (hostProtocolSpec (nativeShape view shape) (familyShapes view shape))
    (fun _ => OracleProtocolSpec.done)
    (hostRbrError (nativeShape view shape) (familyShapes view shape)) fun _ _ => 0

/-- Uniform sampling of every verifier challenge of the final cycle reduction. -/
@[reducible] instance reduceCyclesUniformChallenges (view : TableView admitted O)
    (shape : BatchShape admitted) :
    Choreo.HasUniformChallenges (reduceCyclesProtocolSpec view shape) :=
  inferInstance

end BinaryJoltQed.Piop.Reduce.Cycles
