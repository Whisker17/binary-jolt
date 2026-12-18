import BinaryJoltQed.Piop.CubicCodec
import BinaryJoltQed.Piop.FactorValues
import BinaryJoltQed.Piop.Field
import BinaryJoltQed.Piop.ScaleClaim

/-!
# Message and challenge types and soundness error of Spartan's outer Sum-check

`spartanOuterProtocolSpec` specifies the types and order of the messages and challenges in Spartan's
outer Sum-check, the first batch. Each machine cycle has 64
constraint rows, indexed by six *row coordinates*, and a trace of $T = 2^t$ cycles adds $t$
*cycle coordinates*. The verifier draws an equality point in $\mathbb{F}_{2^{128}}^{6+t}$ and a
batching coefficient, then runs $6+t$ rounds of Sum-check with cubic round polynomials. Last, the
prover sends the values of the three factors $A$, $B$, $C$ of the constraint residual $A B + C$.

## Main definitions

* `spartanOuterProtocolSpec`: the types and order of the messages and challenges.
* `spartanOuterProtocolSpecParts`: the same specification built from four steps.
* `spartanOuterRoundError`: the soundness error charged to each verifier challenge.
* `SpartanOuterPathErrorLe`: the bound on the sum of these errors along any execution.

## Main results

* `spartanOuterProtocolSpec_eq_parts`: both specifications give the same message and challenge sequence.
* `spartanOuter_path_error_le`: on every execution the errors sum to at most
  $(4(6+t)+1)/2^{128}$.
-/

namespace BinaryJoltQed.Piop.SpartanOuter

open scoped ENNReal NNReal
open Interactive Interaction PFunctor FreeM Sumcheck Verifier.Transcript

/-- The messages and challenges of Spartan's outer Sum-check for a trace of $2^t$ cycles,
$t$ = `logCycles`, in order:
1. the verifier draws the equality point $\tau \in \mathbb{F}_{2^{128}}^{6+t}$ as one challenge,
   six row coordinates followed by $t$ cycle coordinates;
2. the verifier draws the batching coefficient $\beta$. The batch has one constraint system, so
   there is one coefficient;
3. $6+t$ Sum-check rounds, each a compressed cubic round polynomial (`cubicCodec`) followed by
   a verifier challenge;
4. the prover sends the three factor values (`factorProtocolSpec`).
`crates/binary-jolt-verifier/src/verifier/outer.rs::verify_outer_stream` -/
abbrev spartanOuterProtocolSpec (logCycles : ℕ) : OracleProtocolSpec :=
  FreeM.append (eqPointProtocolSpec F128 (6 + logCycles)) fun _ =>
    OracleProtocolSpec.challenge F128 <|
      FreeM.append (cubicCodec.sumcheckProtocolSpec (6 + logCycles)) fun _ => factorProtocolSpec F128

/-- The soundness proof decomposes `spartanOuterProtocolSpec` into four steps. The verifier draws
the equality point (`eqPointProtocolSpec`) and the batching coefficient (`scaleProtocolSpec`).
The Sum-check rounds follow, then the prover reports the factor values (`factorProtocolSpec`).
The composition equals `spartanOuterProtocolSpec` by definition. -/
abbrev spartanOuterProtocolSpecParts (logCycles : ℕ) : OracleProtocolSpec :=
  FreeM.append (eqPointProtocolSpec F128 (6 + logCycles)) fun _ =>
    FreeM.append (scaleProtocolSpec F128) fun _ =>
      FreeM.append (cubicCodec.sumcheckProtocolSpec (6 + logCycles)) fun _ => factorProtocolSpec F128

/-- The four steps specify exactly the messages and challenges of Spartan's outer Sum-check. -/
theorem spartanOuterProtocolSpec_eq_parts (logCycles : ℕ) :
    spartanOuterProtocolSpec logCycles = spartanOuterProtocolSpecParts logCycles :=
  rfl

/-- The round-by-round soundness error of each verifier challenge of Spartan's outer Sum-check,
for $n = 6+t$ variables and field size $q = |\mathbb{F}_{2^{128}}|$:
* $n/q$ for the equality point, by the Schwartz–Zippel lemma for the multilinear extension of
  the residual on the cube;
* $1/q$ for the batching coefficient, which loses a false claim only when it is zero;
* $3/q$ for the challenge of each Sum-check round, since the round polynomial has degree at most
  three.

The prover reports the three factor values after the last round challenge. The verifier
draws no further challenge, so this step adds no error. -/
noncomputable def spartanOuterRoundError (logCycles : ℕ) :
    ChallengeNode oracleRoles (spartanOuterProtocolSpec logCycles) → ℝ≥0∞ :=
  combineDraw (m := fun _ => ℝ≥0∞) oracleRoles (eqPointProtocolSpec F128 (6 + logCycles))
    (fun _ => FreeM.append (scaleProtocolSpec F128) fun _ =>
      FreeM.append (cubicCodec.sumcheckProtocolSpec (6 + logCycles)) fun _ => factorProtocolSpec F128)
    (fun _ => ((((6 + logCycles : ℕ) : ℝ≥0) / Fintype.card F128 : ℝ≥0) : ℝ≥0∞)) fun _ =>
  combineDraw (m := fun _ => ℝ≥0∞) oracleRoles (scaleProtocolSpec F128)
    (fun _ => FreeM.append (cubicCodec.sumcheckProtocolSpec (6 + logCycles)) fun _ =>
      factorProtocolSpec F128)
    (fun _ => (Fintype.card F128 : ℝ≥0∞)⁻¹) fun _ =>
  combineDraw (m := fun _ => ℝ≥0∞) oracleRoles
    (cubicCodec.sumcheckProtocolSpec (6 + logCycles)) (fun _ => factorProtocolSpec F128)
    (cubicCodec.sumcheckRbrError (6 + logCycles)) fun _ _ => 0

/-- A single verifier draw contributes its error once, even for a vector challenge. -/
private theorem single_draw_error {Challenge : Type} (error : ℝ≥0∞)
    (path : Path (OracleProtocolSpec.challenge Challenge OracleProtocolSpec.done)) :
    ∑ _node ∈ challengeNodesOn oracleRoles
      (OracleProtocolSpec.challenge Challenge OracleProtocolSpec.done) path, error = error := by
  obtain ⟨_, ⟨⟩⟩ := path
  rw [sum_challengeNodesOn_receiver (h := rfl), challengeNodesOn_pure, Finset.sum_empty, add_zero]

/-- For a trace of $2^t$ cycles, the errors of `spartanOuterRoundError` along any execution of
Spartan's outer Sum-check sum to at most $(4(6+t)+1)/2^{128}$: $(6+t)/q$ for the equality point,
$1/q$ for the coefficient and $3/q$ for each of the $6+t$ rounds. An execution (a `Path`) is one
sequence of prover messages and verifier challenges. The bound holds for each one, so it holds
whatever messages an adaptive prover sends. -/
def SpartanOuterPathErrorLe : Prop :=
  ∀ (logCycles : ℕ) (path : Path (spartanOuterProtocolSpec logCycles)),
    ∑ node ∈ challengeNodesOn oracleRoles (spartanOuterProtocolSpec logCycles) path,
        spartanOuterRoundError logCycles node
      ≤ (4 * (6 + (logCycles : ℝ≥0∞)) + 1) / (2 : ℝ≥0∞) ^ 128

/-- For a trace of $2^t$ cycles, the errors along any execution of Spartan's outer Sum-check sum
to at most $(4(6+t)+1)/2^{128}$. -/
theorem spartanOuter_path_error_le : SpartanOuterPathErrorLe := by
  intro logCycles path
  change ∑ node ∈ challengeNodesOn oracleRoles (spartanOuterProtocolSpecParts logCycles) path,
      spartanOuterRoundError logCycles node ≤ _
  simp only [spartanOuterRoundError, sum_challengeNodesOn_combineDraw, Finset.sum_const_zero,
    add_zero]
  refine (add_le_add (single_draw_error _ _).le (add_le_add (single_draw_error _ _).le
    (cubicCodec.sum_challengeNodesOn_sumcheckRbrError_le (6 + logCycles) _))).trans_eq ?_
  have hCardinality : Fintype.card F128 = 2 ^ 128 := field_card_eq_two_pow_128
  simp only [ENNReal.coe_div (by simp : (Fintype.card F128 : ℝ≥0) ≠ 0), ENNReal.coe_natCast]
  rw [hCardinality]
  push_cast
  simp only [div_eq_mul_inv]
  ring_nf

end BinaryJoltQed.Piop.SpartanOuter
