import ArkLib.ProofSystem.Sumcheck.CodecLoop
import BinaryJoltQed.Piop.Field
import BinaryJoltQed.Verifier.Transcript.Encode

/-!
# Compressed cubic round messages

In a Sum-check round of degree three, the prover sends three of the four coefficients of the round
polynomial and the verifier recovers the fourth from the current claimed sum. This file names that
message format for the GHASH field $\mathbb{F}_{2^{128}}$.

## Main definitions

* `cubicCodec`: the coefficients of each cubic round polynomial that the prover sends.

## Main results

* The agreement theorem for this format, `cubic_rounds_agree`, is in `CubicRounds.lean`.
-/

namespace BinaryJoltQed.Piop

open Sumcheck Verifier.Transcript

/-- The message format of a cubic Sum-check round: the prover sends the coefficients
$p_0, p_2, p_3$ of the round polynomial $p(X) = p_0 + p_1 X + p_2 X^2 + p_3 X^3$ and omits $p_1$.
The verifier recovers $p_1$ from the current claimed sum $c$. The round check
$c = p(0) + p(1) = 2 p_0 + p_1 + p_2 + p_3$ has coefficient one on $p_1$ in every field, so it
determines $p_1 = c - 2 p_0 - p_2 - p_3$. Over $\mathbb{F}_{2^{128}}$ we have $2 = 0$ and this is
$p_1 = c + p_2 + p_3$. The recovered polynomial always passes the round check.
For a fixed initial claim, the compressed verifier makes the same checks and returns the same
output as the uncompressed verifier on the transcript decoded with the running claim at each round.
`crates/binary-jolt-verifier/src/sumcheck.rs::RoundEvidence::reduce`,
`crates/jolt-poly/src/compressed_univariate.rs::recover_compressed_terms` -/
abbrev cubicCodec : Codec F128 3 := Codec.omitCoeff 1

end BinaryJoltQed.Piop
