import BinaryJoltQed.Piop.SpartanOuter.Protocol

/-!
# Soundness of Spartan's outer Sum-check

This file proves round-by-round soundness of `spartanOuter`, the protocol of Spartan's outer
Sum-check, from the zero-check claim on the witness table to the three claims about the factor
values at one point.

Soundness here is round-by-round soundness of the interactive protocol with uniform challenges.
The Fiat–Shamir transform, the hash sponge, grinding and the commitment to the witness table are
outside this file.

## Main definitions

* `spartanOuterUniformChallenges`: every challenge of the protocol is drawn uniformly.
* `outputLanguage`: the true output claims, the three factor values at the final point.
* `SpartanOuterRoundByRoundSound`, `SpartanOuterKnowledgeSound`: the soundness statements, with
  the error of each challenge given by `spartanOuterRoundError`.

## Main results

* `spartanOuter_round_by_round_sound`: the protocol is round-by-round sound from the zero-check
  claim to the three value claims.
* `spartanOuter_knowledge_sound`: the same with an empty auxiliary witness, since the claims
  already carry the witness table.

## Implementation notes

The proofs compose the soundness of the four blocks with `Choreo.rbrSoundnessUsing_bind` and transfer
the result to the protocol along `oracleVerifier_spartanOuter_agrees`.
-/

noncomputable section

namespace BinaryJoltQed.Piop.SpartanOuter

open Interactive Interaction Sumcheck
open BinaryJoltQed.Verifier BinaryJoltQed.Verifier.Transcript

/-- The true output claims of Spartan's outer Sum-check: the three reported values equal
$\tilde A$, $\tilde B$, $\tilde C$ of the attached witness table at the reported point. -/
def outputLanguage (admitted : Admitted) :
    Set ((FixedCoordinates admitted 0 × F128 × F128 × F128) × (bitsOracle admitted).Data) :=
  factorLanguage (constraintSummand admitted) (factorTripleAt admitted)

/-- Uniform sampling of every verifier challenge of Spartan's outer Sum-check: the equality
point uniformly from $\mathbb{F}_{2^{128}}^{6+t}$ as one draw, then the batching coefficient and
each round challenge independently and uniformly from $\mathbb{F}_{2^{128}}$. -/
@[reducible] instance spartanOuterUniformChallenges (logCycles : ℕ) :
    Choreo.HasUniformChallenges (spartanOuterProtocolSpec logCycles) :=
  show Choreo.HasUniformChallenges (spartanOuterProtocolSpecParts logCycles) from
  @Choreo.HasUniformChallenges.append _ _ inferInstance fun _ =>
    @Choreo.HasUniformChallenges.append _ _ inferInstance fun _ =>
      @Choreo.HasUniformChallenges.append _ _ inferInstance fun _ => inferInstance

/-- **Round-by-round soundness of Spartan's outer Sum-check.** For every admitted configuration,
the verifier of `spartanOuter` with uniform challenges is round-by-round sound from the input
language (the residual $\tilde A \tilde B + \tilde C$ of the attached witness table vanishes at
every Boolean point) to the output language (the three reported values are the true factor
values at the reported point), with the error of each challenge given by
`spartanOuterRoundError`: for $n = 6+t$ and $q = 2^{128}$, $n/q$ for the equality point, $1/q$
for the batching coefficient and $3/q$ for each Sum-check challenge. Informally: if the input
zero-check is false, that is, the routed residual is nonzero at some Boolean point, the verifier
accepts with three true values only if some challenge is bad, and each challenge is bad with
probability at most its error. Acceptance alone does not make the three values true: later
batches check them. A constraint row that fails at some cycle makes the input zero-check false
only under the further premises of `ConstraintRowsAndRoutingOfResidualVanishes`, such as one-hot
chunks and stored source rows. The statement has no premise besides the field instances of
`Field.lean`. -/
def SpartanOuterRoundByRoundSound : Prop :=
  ∀ admitted : Admitted, (Choreo.oracleVerifier (spartanOuter admitted)).rbrSoundness
    ((constraintSummand admitted).zeroCheckLanguage (6 + admitted.logT))
    (outputLanguage admitted)
    (spartanOuterRoundError admitted.logT)

/-- Spartan's outer Sum-check is round-by-round sound, with the error of each challenge given by
`spartanOuterRoundError`. -/
theorem spartanOuter_round_by_round_sound : SpartanOuterRoundByRoundSound := by
  intro admitted
  let summand := constraintSummand admitted
  let count := 6 + admitted.logT
  let report := reportFactors summand "spartan outer" (factorTripleAt admitted)
  have hRounds := Choreo.rbrSoundnessUsing_bind
    (summand.eqWeighted.sumcheckWith ![0, 1] cubicCodec count) report
    (summand.eqWeighted.sumcheckWith_rbrSoundness ![0, 1] cubicCodec count)
    (report_factors_sound summand "spartan outer" (factorTripleAt admitted)
      (terminal_claim_iff admitted))
  have hScale := scale_claim_sound summand count
  unfold ScaleClaimSound at hScale
  have hScaled := Choreo.rbrSoundnessUsing_bind (scaleClaim summand count)
    (fun scaled => (summand.eqWeighted.sumcheckWith ![0, 1] cubicCodec count Unit scaled).bind
      report) hScale hRounds
  have hComposed := Choreo.rbrSoundnessUsing_bind (summand.drawEqPoint count)
    (fun weighted => (scaleClaim summand count weighted).bind fun scaled =>
      (summand.eqWeighted.sumcheckWith ![0, 1] cubicCodec count Unit scaled).bind report)
    (summand.drawEqPoint_rbrSoundnessUsing count) hScaled
  refine ((oracleVerifier_spartanOuter_agrees admitted).rbrSoundnessUsing_iff _ _ _ _).mpr ?_
  change (Choreo.oracleVerifier _).rbrSoundnessUsing _ _
    ⟨@Choreo.uniformDraw (spartanOuterProtocolSpecParts admitted.logT)
      (spartanOuterUniformChallenges admitted.logT)⟩ _
  simp only [Choreo.uniformDraw_append, uniformDraw_eqPointProtocolSpec] at hComposed ⊢
  exact hComposed

/-- **Round-by-round knowledge soundness of Spartan's outer Sum-check**, with the same uniform
challenges and the same error of each challenge (`spartanOuterRoundError`) as
`SpartanOuterRoundByRoundSound`. The input and output relations are the languages of
`SpartanOuterRoundByRoundSound` with an empty auxiliary witness (`Unit`): the witness table is
attached to every claim as oracle data, so there is nothing left to extract. This is therefore no
stronger than `SpartanOuterRoundByRoundSound`. It does not say that a witness can be extracted
from a commitment to the table. -/
def SpartanOuterKnowledgeSound : Prop :=
  ∀ admitted : Admitted,
    (Choreo.oracleVerifier (spartanOuter admitted)).rbrKnowledgeSoundness
      (fun input (_ : Unit) =>
        input ∈ (constraintSummand admitted).zeroCheckLanguage (6 + admitted.logT))
      (fun _ _ output (_ : Unit) => output ∈ outputLanguage admitted)
      (spartanOuterRoundError admitted.logT)

/-- Spartan's outer Sum-check is round-by-round knowledge sound with an empty auxiliary witness,
with the error of each challenge given by `spartanOuterRoundError`. -/
theorem spartanOuter_knowledge_sound : SpartanOuterKnowledgeSound :=
  fun admitted =>
    Choreo.rbrKnowledgeSoundnessUsing_of_rbrSoundnessUsing (spartanOuter_round_by_round_sound admitted)

end BinaryJoltQed.Piop.SpartanOuter
