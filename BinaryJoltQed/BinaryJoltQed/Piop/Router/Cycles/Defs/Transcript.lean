import BinaryJoltQed.Piop.Router.Cycles.Defs.ProtocolSpec

/-!
# The protocol transcript of an executable run of the router cycle Sum-check

The executable verifier `Verifier.Stages.Router.Cycles.run` reads a message (the compressed
rounds, their nonces and the 18 values) and draws the five batching coefficients and the round
challenges. This file builds from them the transcript of `protocol` that the refinement
statements evaluate the protocol on.

## Main definitions

* `quinticRoundTranscript`: the transcript of $n$ compressed rounds of degree five.
* `routerCyclesTranscript`: the transcript of the whole protocol.

## Main statements

None. The statements are in `Statements.lean`.
-/

namespace BinaryJoltQed.Piop.Router.Cycles

open Interactive Interaction Sumcheck
open BinaryJoltQed.Verifier.Transcript BinaryJoltQed.Verifier.Sumcheck
open BinaryJoltQed.Verifier.Stages.Router.Cycles (Msg Draws)

/-- The transcript of $n$ compressed rounds of degree five from the round messages and the
challenges as functions: round $i$ is message $i$, the coefficients $p_0, p_2, \ldots, p_5$,
followed by challenge $i$. -/
def quinticRoundTranscriptOfFunctions : (n : ℕ) → (Fin n → CompressedRound 5) →
    (Fin n → F128) → OracleTranscript (quinticCodec.sumcheckProtocolSpec n)
  | 0, _, _ => ⟨⟩
  | remaining + 1, messages, challenges =>
    ⟨(fun i => (messages 0).coeffs[i]), challenges 0,
      quinticRoundTranscriptOfFunctions remaining (Fin.tail messages) (Fin.tail challenges)⟩

/-- The transcript of $n$ rounds of ArkLib's Sum-check with `quinticCodec`, built from the
executable verifier's $n$ compressed round messages and its $n$ challenges. The transcript holds
no claimed sums, since the verifier recomputes them.
`crates/binary-jolt-verifier/src/sumcheck.rs::RoundEvidence::reduce` -/
def quinticRoundTranscript {n : ℕ} (messages : Vector (CompressedRound 5) n)
    (challenges : Vector F128 n) : OracleTranscript (quinticCodec.sumcheckProtocolSpec n) :=
  quinticRoundTranscriptOfFunctions n (fun i => messages[i]) (fun i => challenges[i])

/-- The transcript of `protocol` built from the executable verifier's message `message` and draws
`draws`: the five batching coefficients as one draw, the compressed rounds paired with the round
challenges (`quinticRoundTranscript`), and the 18 values. The round nonces belong to grinding and
have no counterpart in the protocol.
`crates/binary-jolt-verifier/src/stages/router/cycles/verify.rs::verify_drawn` -/
def routerCyclesTranscript {logCycles : ℕ} (message : Msg logCycles) (draws : Draws logCycles) :
    OracleTranscript (routerCyclesProtocolSpec logCycles) :=
  Generic.Transcript.append (Batching.combineClaimsProtocolSpec (Fin 5 → F128))
    (fun _ => PFunctor.FreeM.append (quinticCodec.sumcheckProtocolSpec logCycles) fun _ =>
      valuesProtocolSpec)
    ⟨(fun k => draws.β[k]), ⟨⟩⟩ <|
  Generic.Transcript.append (quinticCodec.sumcheckProtocolSpec logCycles)
    (fun _ => valuesProtocolSpec) (quinticRoundTranscript message.rounds draws.rounds)
    ⟨message.values, ⟨⟩⟩

end BinaryJoltQed.Piop.Router.Cycles
