import ArkLib.ProofSystem.Sumcheck.ZeroCheck
import VCVio.OracleComp.Constructions.SampleableType.Measure

/-!
# Scaling an equality-weighted Sum-check claim

An equality-weighted Sum-check claim about a summand $G$ in $k$ variables over a field $F$ states
$c \cdot \sum_{y \in \{0,1\}^k} \mathrm{eq}(\tau, y) \, G(y) = s$ for a scalar $c$, a point
$\tau \in F^k$ and a claimed sum $s$. In this step the verifier draws one uniform scalar
$\beta \in F$ and multiplies both $c$ and $s$ by it. A false claim stays false unless
$\beta = 0$.

## Main definitions

* `scaleProtocolSpec`: the one verifier challenge of this step.
* `scaleClaim`: the protocol that scales a weighted claim by a random coefficient.
* `ScaleClaimSound`: round-by-round soundness of the step with error $1/|F|$.

## Main results

* `scale_claim_sound`: over a finite field with uniform challenges, the step is
  round-by-round sound with error $1/|F|$.
-/

namespace BinaryJoltQed.Piop

open scoped ENNReal Interactive.Choreo.ProtocolNotation
open Interactive Interaction OracleComp Sumcheck

variable {F : Type} [Field F] [DecidableEq F] {degree : ℕ}

/-- The challenge type for `scaleClaim`. The verifier sends one element of the field $F$,
and the prover sends nothing. -/
abbrev scaleProtocolSpec (F : Type) : OracleProtocolSpec :=
  OracleProtocolSpec.challenge F OracleProtocolSpec.done

/-- **Scaling an equality-weighted claim by a random coefficient.** Write $G$ for `summand` and
$k$ for `remaining`. The input is a claim
$c \cdot \sum_{y \in \{0,1\}^k} \mathrm{eq}(\tau, y) \, G(y) = s$ about `summand.eqWeighted`:
the claimed sum $s$ and a statement that holds the statement of $G$, the scalar $c$ and the
point $\tau$. The verifier draws
$\beta \in F$ and outputs the claim with claimed sum $\beta s$ and scalar $\beta c$. The
statement of $G$, the point $\tau$ and the oracles pass through unchanged, and the verifier makes
no check. -/
def scaleClaim (summand : Summand F degree) (remaining : ℕ) :
    Choreo.OracleScript (F × summand.eqWeighted.Stmt remaining) (summand.Oracle remaining)
      (F × summand.eqWeighted.Stmt remaining) (summand.Oracle remaining)
      (scaleProtocolSpec F) Unit Unit :=
  protocol
    input (claimedSum, (statement, weight, point)), oracles tables
    verifier sends challenge coefficient : F
    output (coefficient * claimedSum, (statement, coefficient * weight, point)), oracles tables

/-- **Evaluating `scaleClaim`.** With the challenge `coefficient`, the verifier makes no checks,
multiplies the claimed sum and the weight by `coefficient`, and keeps the statement, the point
and the oracle data. -/
theorem eval_scaleClaim (summand : Summand F degree) (remaining : ℕ) (claimedSum : F)
    (statement : summand.Stmt remaining) (weight : F) (point : Fin remaining → F)
    (tables : (summand.Oracle remaining).Data) (coefficient : F) :
    (scaleClaim summand remaining (claimedSum, statement, weight, point)).eval tables
        ⟨coefficient, ⟨⟩⟩ =
      ([], (coefficient * claimedSum, statement, coefficient * weight, point), tables) :=
  rfl

variable [Fintype F] [SampleableType F]

/-- **Round-by-round soundness of `scaleClaim`** with error $1/|F|$ at its one challenge, when
$\beta$ is drawn uniformly from the finite field $F$. The input and output languages are the
true equality-weighted claims over the grid $\{0,1\}$. If the input claim is false, the scaled
claim $\beta c S = \beta s$ is false for every $\beta \neq 0$, since a field lets us cancel
$\beta$. Only $\beta = 0$ can make it true, and a uniform draw hits zero with probability
$1/|F|$. -/
def ScaleClaimSound (summand : Summand F degree) (remaining : ℕ) : Prop :=
  (Choreo.oracleVerifier (scaleClaim summand remaining)).rbrSoundness
    (summand.eqWeighted.language ![0, 1] remaining)
    (summand.eqWeighted.language ![0, 1] remaining)
    (fun _ => (Fintype.card F : ℝ≥0∞)⁻¹)

/-- Over a finite field with a uniform challenge, scaling an equality-weighted claim is
round-by-round sound with error $1/|F|$. -/
theorem scale_claim_sound (summand : Summand F degree) (remaining : ℕ) :
    ScaleClaimSound summand remaining := by
  unfold ScaleClaimSound
  refine RBRSoundnessTree.oracleVerifier_rbrSoundnessUsing _ _ _ _ _
    fun ⟨⟨claimedSum, statement, weight, point⟩, tables⟩ hFalse => ?_
  refine .oracleChallenge (fun coefficient => coefficient = 0)
    (fun _ => (SampleableType.prEvent_uniformSample_eq_singleton (0 : F)).le)
    fun coefficient => .done fun hNonzero hAccept => hFalse ?_
  erw [Choreo.oracleVerifier_validAcceptance_iff (scaleClaim summand remaining)] at hAccept
  have hScaled : ((coefficient * claimedSum, (statement, coefficient * weight, point)), tables)
      ∈ summand.eqWeighted.language ![0, 1] remaining := hAccept.2
  erw [summand.mem_eqWeighted_language, mul_assoc] at hScaled
  erw [summand.mem_eqWeighted_language]
  exact mul_left_cancel₀ hNonzero hScaled

end BinaryJoltQed.Piop
