import ArkLib.ProofSystem.Sumcheck.Batch
import BinaryJoltQed.Piop.CubicCodec
import BinaryJoltQed.Piop.ScaleClaim

/-!
# Message and challenge types and soundness error of the value evaluation

`valueEvaluationProtocolSpec` specifies the types and order of the messages and challenges of the
value evaluation, the batch `memory.value`. The batch reduces the three value
claims of `memory.read` (the register value, the RAM value and the final RAM value, at the cycle
point $r_4$) to claims about the write address, store flag, increment and RAM address of each
cycle at a fresh cycle point $r_5$. It runs $t$ Sum-check rounds of degree four for a trace of
$T = 2^t$ cycles.

## Main definitions

* `quarticCodec`: the coefficients of each quartic round polynomial that the prover sends.
* `coefficientPairProtocolSpec`: one verifier challenge, a pair of field elements, as
  `Batching.combineClaims` draws it.
* `valuesProtocolSpec`: the four native output values and the port write values.
* `valueEvaluationProtocolSpec`: the types and order of the messages and challenges.
* `valueEvaluationRoundError`: the soundness error charged to each verifier challenge.
* `valueEvaluationUniformChallenges`: every challenge is drawn uniformly.

## Main statements

This file states no theorem. The path bound on `valueEvaluationRoundError` is
`ValueEvaluationPathErrorLe` in `Statements.lean`.
-/

namespace BinaryJoltQed.Piop.Memory.Value

open scoped ENNReal NNReal
open Interactive Interaction PFunctor FreeM Sumcheck Verifier.Transcript

/-- The message format of a quartic Sum-check round: the prover sends the coefficients
$p_0, p_2, p_3, p_4$ of the round polynomial $p(X) = \sum_{i \le 4} p_i X^i$ and omits $p_1$.
The verifier recovers $p_1$ from the current claimed sum $c$, as for `cubicCodec`: over
$\mathbb{F}_{2^{128}}$ the round check gives $p_1 = c + p_2 + p_3 + p_4$.
`crates/binary-jolt-verifier/src/sumcheck.rs::RoundEvidence::reduce`,
`crates/jolt-poly/src/compressed_univariate.rs::recover_compressed_terms` -/
abbrev quarticCodec : Codec F128 4 := Codec.omitCoeff 1

/-- One verifier challenge that is a pair of field elements, the seed of
`Batching.combineClaims` with the independent generator. The value evaluation draws two such
pairs: $(\gamma_v, \gamma_f)$, which combine the two RAM claims, and $(\beta_R, \beta_M)$, which
combine the register member and the RAM member of the batch. Rust draws each pair as two
consecutive scalar challenges. -/
abbrev coefficientPairProtocolSpec : OracleProtocolSpec :=
  Batching.combineClaimsProtocolSpec (Fin 2 → F128)

/-- The prover's messages after the last round, with no challenge: the four native output values
`rd_wa`, `store`, `inc`, `ram_ra` in wire order, then one value for each of the `portCount` port
write tables. An RV64I proof has no ports, and the last message is then the empty vector.
`crates/binary-jolt-verifier/src/stages/memory/value/verify.rs::verify_with_advice` -/
abbrev valuesProtocolSpec (portCount : ℕ) : OracleProtocolSpec :=
  OracleProtocolSpec.message F128 fun _ => OracleProtocolSpec.message F128 fun _ =>
    OracleProtocolSpec.message F128 fun _ => OracleProtocolSpec.message F128 fun _ =>
      OracleProtocolSpec.message (Fin portCount → F128) fun _ => OracleProtocolSpec.done

/-- The messages and challenges of the value evaluation for a trace of $2^t$ cycles,
$t$ = `logCycles`, with `portCount` port write tables, in order:
1. the verifier draws $(\gamma_v, \gamma_f)$;
2. the verifier draws $(\beta_R, \beta_M)$;
3. $t$ Sum-check rounds, each a compressed quartic round polynomial (`quarticCodec`) followed by a
   verifier challenge;
4. the prover sends the output values (`valuesProtocolSpec`).
`crates/binary-jolt-verifier/src/stages/memory/value/verify.rs::verify_with_advice` -/
abbrev valueEvaluationProtocolSpec (logCycles portCount : ℕ) : OracleProtocolSpec :=
  FreeM.append coefficientPairProtocolSpec fun _ =>
    FreeM.append coefficientPairProtocolSpec fun _ =>
      FreeM.append (quarticCodec.sumcheckProtocolSpec logCycles) fun _ =>
        valuesProtocolSpec portCount

/-- The round-by-round soundness error of each verifier challenge of the value evaluation, for
$t$ rounds and field size $q = |\mathbb{F}_{2^{128}}|$:
* $1/q$ for $(\gamma_v, \gamma_f)$: if one of the two RAM claims is false, the combination
  $\gamma_v e_v + \gamma_f e_f$ of their errors vanishes for at most a $1/q$ fraction of pairs;
* $1/q$ for $(\beta_R, \beta_M)$, by the same argument for the two members;
* $4/q$ for the challenge of each Sum-check round, since the round polynomial has degree at most
  four.

The prover sends the output values after the last round challenge. The verifier draws no further
challenge, so this step adds no error. This is the `memory.value` row of the error ledger,
$(2 + 4t)/q$ in all. -/
noncomputable def valueEvaluationRoundError (logCycles portCount : ℕ) :
    ChallengeNode oracleRoles (valueEvaluationProtocolSpec logCycles portCount) → ℝ≥0∞ :=
  combineDraw (m := fun _ => ℝ≥0∞) oracleRoles coefficientPairProtocolSpec
    (fun _ => FreeM.append coefficientPairProtocolSpec fun _ =>
      FreeM.append (quarticCodec.sumcheckProtocolSpec logCycles) fun _ =>
        valuesProtocolSpec portCount)
    (fun _ => (Fintype.card F128 : ℝ≥0∞)⁻¹) fun _ =>
  combineDraw (m := fun _ => ℝ≥0∞) oracleRoles coefficientPairProtocolSpec
    (fun _ => FreeM.append (quarticCodec.sumcheckProtocolSpec logCycles) fun _ =>
      valuesProtocolSpec portCount)
    (fun _ => (Fintype.card F128 : ℝ≥0∞)⁻¹) fun _ =>
  combineDraw (m := fun _ => ℝ≥0∞) oracleRoles
    (quarticCodec.sumcheckProtocolSpec logCycles) (fun _ => valuesProtocolSpec portCount)
    (quarticCodec.sumcheckRbrError logCycles) fun _ _ => 0

/-- Uniform sampling of every verifier challenge of the value evaluation: each coefficient pair
uniformly from $\mathbb{F}_{2^{128}}^2$ as one draw, then each round challenge independently and
uniformly from $\mathbb{F}_{2^{128}}$. -/
@[reducible] noncomputable instance valueEvaluationUniformChallenges (logCycles portCount : ℕ) :
    Choreo.HasUniformChallenges (valueEvaluationProtocolSpec logCycles portCount) :=
  @Choreo.HasUniformChallenges.append _ _ inferInstance fun _ =>
    @Choreo.HasUniformChallenges.append _ _ inferInstance fun _ =>
      @Choreo.HasUniformChallenges.append _ _ inferInstance fun _ => inferInstance

end BinaryJoltQed.Piop.Memory.Value
