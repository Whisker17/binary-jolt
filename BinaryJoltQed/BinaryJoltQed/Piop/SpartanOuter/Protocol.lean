import BinaryJoltQed.Piop.SpartanOuter.ProtocolSpec
import BinaryJoltQed.Piop.SpartanOuter.Summand

/-!
# Spartan's outer Sum-check as a protocol

`spartanOuter` is the protocol for Spartan's outer Sum-check, the first batch.
It has ArkLib's type `Choreo.OracleScript` and uses the message and challenge types in
`spartanOuterProtocolSpec`. It reduces the claim that the routed residual $\tilde A \tilde B + \tilde C$
vanishes on the Boolean cube to three claims about the factor values at one point on the
same witness table. A later batch checks these claims. Deriving the machine constraints
from vanishing also requires the premises of `ConstraintRowsAndRoutingOfResidualVanishes`.

## Main definitions

* `spartanOuter`: the protocol, one line per move.

## Main results

* `eval_spartanOuter`: on every transcript, the verifier of `spartanOuter` makes the same checks
  and returns the same output as the composition of the four blocks that the soundness proofs
  use: the equality-point draw, `scaleClaim`, the Sum-check and `reportFactors`.
* `oracleVerifier_spartanOuter_agrees`: hence the two verifiers agree.

## Implementation notes

The protocol draws $\tau$ and $\beta$ inline and then runs the Sum-check on the weighted claim. The
soundness proofs need `Choreo.bind` of blocks: `drawEqPoint` is the block for the draw of $\tau$
and `scaleClaim` the block for the draw of $\beta$. The composition of these blocks is a different
term from the inline draws: binding the end of a block inserts a verifier step that returns the
block's output claim and an identity relabelling of the oracles. The equation between the protocol
and the composition is therefore not `rfl`. `eval_spartanOuter` proves it for the evaluation, which determines the oracle verifier,
and `oracleVerifier_spartanOuter_agrees` turns it into an agreement of the two verifiers, along
which every soundness statement transfers (`OracleVerifier.Agrees.rbrSoundnessUsing_iff`).

`spartanOuterProtocolSpec` writes the draw of $\beta$ as `OracleProtocolSpec.challenge`, the form that
ArkLib's `protocol` notation expects for an inline draw. The draw of $\tau$ appends
`eqPointProtocolSpec`, a single challenge that unfolds to the same form. The specification of
the four blocks, `spartanOuterProtocolSpecParts`, appends `scaleProtocolSpec` for the draw of $\beta$. The two
specifications are equal by definition (`spartanOuterProtocolSpec_eq_parts`).

## References

* [Setty, S., *Spartan: Efficient and general-purpose zkSNARKs without trusted setup*][spartan]
* `sections/04_piop.tex`, "constraint rows" (`figures/piop_stages`): the zero-check
  $0 = \sum_{i < 64,\, j < T} \mathrm{eq}(\tau, (i, j)) (A[i, j] B'[i, j] + C''[i, j])$ that this
  protocol runs. `constraintResidual` and `constraintSummand` give the correspondence of factors
  and points.
-/

noncomputable section

namespace BinaryJoltQed.Piop.SpartanOuter

open scoped Interactive.Choreo.ProtocolNotation
open Interactive Interaction Sumcheck
open BinaryJoltQed.Verifier BinaryJoltQed.Verifier.Transcript

/-- **Spartan's outer Sum-check** for the admitted configuration `admitted`, with
$t$ = `admitted.logT` and $n = 6 + t$ variables: six row coordinates, then $t$ cycle coordinates.
The input is the statement of `constraintSummand` with no coordinate fixed, and the witness table
is attached as an oracle. The input claim is the zero-check
$(\tilde A \tilde B + \tilde C)(y) = 0$ for every $y \in \{0,1\}^n$.

1. The verifier draws the equality point $\tau \in \mathbb{F}_{2^{128}}^n$ as one challenge.
2. The verifier draws the batching coefficient $\beta \in \mathbb{F}_{2^{128}}$. Together the two
   draws turn the zero-check into the claim
   $\sum_{y \in \{0,1\}^n} \beta \, \mathrm{eq}(\tau, y) (\tilde A \tilde B + \tilde C)(y) = 0$,
   with claimed sum $0$ and weight $\beta$.
3. Sum-check runs for $n$ rounds over the weighted summand.
   Each round polynomial has degree at most $3$, and the prover sends its coefficients
   $p_0, p_2, p_3$ and omits $p_1$ (`cubicCodec`). The rounds end at the point $r$ of the round challenges,
   with claimed sum $s$ and weight $\beta \cdot \mathrm{eq}(\tau, r)$.
4. The prover sends the three factor values $v_A$, $v_B$, $v_C$, the values of $\tilde A$,
   $\tilde B$, $\tilde C$ at $r$ (`factorValuesAt`).
5. The verifier checks $s = \beta \cdot \mathrm{eq}(\tau, r) \cdot (v_A v_B + v_C)$.

The output claims are that $v_A$, $v_B$, $v_C$ are the values of $\tilde A$, $\tilde B$,
$\tilde C$ at $r$, with the witness table still attached. This is the outer zero-check,
`sections/04_piop.tex`, "constraint rows" (`figures/piop_stages`).
`crates/binary-jolt-verifier/src/verifier/outer.rs::verify_outer_stream` -/
def spartanOuter (admitted : Admitted) :
    Choreo.OracleScript ((constraintSummand admitted).Stmt (6 + admitted.logT))
      (bitsOracle admitted) (FixedCoordinates admitted 0 × F128 × F128 × F128)
      (bitsOracle admitted) (spartanOuterProtocolSpec admitted.logT) Unit Unit :=
  protocol
    input statement
    verifier sends challenge τ : Fin (6 + admitted.logT) → F128
    verifier sends challenge β : F128
    -- n rounds of degree 3, ending at r with claimed sum s and weight β · eq(τ, r)
    run (s, (r, βEq, _)), oracles bits ← fun _ =>
      (constraintSummand admitted).eqWeighted.sumcheckWith ![0, 1] cubicCodec
        (6 + admitted.logT) Unit (0, (statement, β, τ))
    prover sends v_A : F128 := (factorValuesAt admitted r bits).az
    prover sends v_B : F128 := (factorValuesAt admitted r bits).bz
    prover sends v_C : F128 := (factorValuesAt admitted r bits).cz
    verifier checks "spartan outer" : s = βEq * (v_A * v_B + v_C)
    output (r, v_A, v_B, v_C), oracles bits

/-- A protocol that starts by drawing a challenge of type `Challenge`, run on a transcript that
starts with the challenge `drawnChallenge`, evaluates as its continuation at `drawnChallenge` on
the rest of the transcript. -/
private theorem eval_challenge {Challenge : Type} {scope : Choreo.OracleScope}
    {Out : OracleBundle} {Before After StmtOut : Type} {rest : OracleProtocolSpec}
    (continuation : Challenge → Choreo .oracle scope Out Before After StmtOut rest)
    (data : scope.bundle.Data) (drawnChallenge : Challenge)
    (restTranscript : OracleTranscript rest) :
    (Choreo.challenge Challenge continuation).eval data
        (Generic.Transcript.append (OracleProtocolSpec.challenge Challenge OracleProtocolSpec.done)
          (fun _ => rest) ⟨drawnChallenge, ⟨⟩⟩ restTranscript) =
      (continuation drawnChallenge).eval data restTranscript :=
  rfl

/-- **The protocol evaluates as its four blocks.** For every input statement, witness table and
transcript, `spartanOuter`, which draws $\tau$ and $\beta$ inline, makes the same checks and
returns the same output and oracle data as the composition of the equality-point draw (`drawEqPoint`), the scaling by $\beta$
(`scaleClaim`), the Sum-check with `cubicCodec`, and the report of the three factor values with
the check named `"spartan outer"` (`reportFactors`). -/
theorem eval_spartanOuter (admitted : Admitted)
    (statement : (constraintSummand admitted).Stmt (6 + admitted.logT))
    (bits : BitTable admitted)
    (transcript : OracleTranscript (spartanOuterProtocolSpec admitted.logT)) :
    (spartanOuter admitted statement).eval bits transcript =
      (((constraintSummand admitted).drawEqPoint (6 + admitted.logT) Unit statement).bind
        fun weighted => (scaleClaim (constraintSummand admitted) (6 + admitted.logT) weighted).bind
          fun scaled => ((constraintSummand admitted).eqWeighted.sumcheckWith ![0, 1] cubicCodec
            (6 + admitted.logT) Unit scaled).bind
              (reportFactors (constraintSummand admitted) "spartan outer"
                (factorTripleAt admitted))).eval bits transcript := by
  obtain ⟨⟨τ, ⟨⟩⟩, afterPoint, rfl⟩ : ∃ pointTranscript afterPoint,
      transcript = Generic.Transcript.append _ _ pointTranscript afterPoint :=
    ⟨_, _, (Generic.Transcript.append_split _ _ transcript).symm⟩
  obtain ⟨⟨β, ⟨⟩⟩, afterCoefficient, rfl⟩ : ∃ coefficientTranscript afterCoefficient,
      afterPoint = Generic.Transcript.append (scaleProtocolSpec F128)
        (fun _ => PFunctor.FreeM.append (cubicCodec.sumcheckProtocolSpec (6 + admitted.logT))
          fun _ => factorProtocolSpec F128) coefficientTranscript afterCoefficient :=
    ⟨_, _, (Generic.Transcript.append_split (scaleProtocolSpec F128)
      (fun _ => PFunctor.FreeM.append (cubicCodec.sumcheckProtocolSpec (6 + admitted.logT))
        fun _ => factorProtocolSpec F128) afterPoint).symm⟩
  unfold spartanOuter
  dsimp only
  erw [eval_challenge, Choreo.eval_bind, Summand.eval_drawEqPoint]
  dsimp only
  erw [Choreo.eval_bind, eval_scaleClaim, eval_challenge]
  rw [mul_zero, mul_one]
  rfl

/-- **The verifier of the protocol agrees with the verifier of its four blocks.** On every input,
witness table and transcript, the two verifiers both reject, or both accept with the same output
claims and oracle data. Soundness statements proved for the composition therefore hold for
`spartanOuter` (`OracleVerifier.Agrees.rbrSoundnessUsing_iff`). -/
theorem oracleVerifier_spartanOuter_agrees (admitted : Admitted) :
    (Choreo.oracleVerifier (spartanOuter admitted)).Agrees (Choreo.oracleVerifier fun statement =>
      ((constraintSummand admitted).drawEqPoint (6 + admitted.logT) Unit statement).bind
        fun weighted => (scaleClaim (constraintSummand admitted) (6 + admitted.logT) weighted).bind
          fun scaled => ((constraintSummand admitted).eqWeighted.sumcheckWith ![0, 1] cubicCodec
            (6 + admitted.logT) Unit scaled).bind
              (reportFactors (constraintSummand admitted) "spartan outer"
                (factorTripleAt admitted))) := by
  intro statement bits transcript
  refine (Choreo.oracleVerifier_decisionOn_eq _ statement bits transcript).trans ?_
  refine Eq.trans ?_ (Choreo.oracleVerifier_decisionOn_eq _ statement bits transcript).symm
  exact congrArg (fun evaluation =>
    if evaluation.1.all Choreo.VerifierCheck.holds then some (evaluation.2.1, evaluation.2.2)
      else none)
    (eval_spartanOuter admitted statement bits transcript)

end BinaryJoltQed.Piop.SpartanOuter
