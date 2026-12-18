import BinaryJoltQed.Piop.Reduce.Cycles.Defs.Protocol

/-!
# Transcripts of the RV64I final cycle reduction from the executable verifier

The executable verifier `Verifier.Stages.Reduce.Cycles.run` reads the stage's message (the
compressed rounds, their nonces and the 256 column values) and draws its challenges. This file
turns them into a transcript of `reduceCycles` at the RV64I specialization (`baseView`,
`BatchShape.base`), and turns the executable output into the protocol's output. The refinement
statements of `Statements.lean` compare the two verifiers on these transcripts.

## Main definitions

* `scheduledRoundsTranscript`: the transcript of the scheduled Sum-check rounds.
* `coefficientsOf`: the member coefficients of the executable draws.
* `reduceCyclesTranscript`: the protocol's transcript.
* `protocolOutput`: the executable output as the protocol's output.

## Main statements

None.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Reduce.Cycles

open Interactive Interaction Hosted
open BinaryJoltQed.Verifier BinaryJoltQed.Verifier.Transcript BinaryJoltQed.Verifier.Sumcheck

/-- The transcript of $n$ scheduled Sum-check rounds (`scheduledSumcheckProtocolSpec`) from $n$
compressed round messages of $D$ coefficients and $n$ challenges, in draw order: round $i$ is
message $i$ followed by challenge $i$. The message of a round of degree $d$ is the first $d$
coefficients $p_0, p_2, \ldots$ of the compressed round, zero past its end.
`crates/binary-jolt-verifier/src/sumcheck.rs::RoundEvidence::reduce` -/
def scheduledRoundsTranscript {D bound : ℕ} (degreeLeft : ℕ → ℕ) :
    (n : ℕ) → (Fin n → CompressedRound D) → (Fin n → F128) →
      OracleTranscript (scheduledSumcheckProtocolSpec bound degreeLeft n)
  | 0, _, _ => ⟨⟩
  | remaining + 1, messages, challenges =>
    Generic.Transcript.append
      (scheduledCodec bound (degreeLeft remaining)).roundProtocolSpec
      (fun _ => scheduledSumcheckProtocolSpec bound degreeLeft remaining)
      ⟨fun i => (messages 0).coeffs.toArray.getD i.val 0, challenges 0, ⟨⟩⟩
      (scheduledRoundsTranscript degreeLeft remaining (Fin.tail messages) (Fin.tail challenges))

/-- The member coefficients of the executable draws at the RV64I shape: $\delta$, no $\kappa$,
$\gamma$, $\mu$ read densely (index `k` reads entry `k` of the executable vector, which has one
entry per certified chunk), and no family coefficient. -/
def coefficientsOf {admitted : Admitted} (draws : Verifier.Stages.Reduce.Cycles.Draws admitted) :
    MemberCoefficients (BatchShape.base admitted) :=
  (fun i => draws.δ[i], Fin.elim0, fun i => draws.γ[i], fun k => draws.μ.toArray.getD k.val 0,
    Fin.elim0)

/-- **The transcript of the RV64I `reduceCycles`** built from the executable verifier's message
`message` and draws `draws`: the member coefficients; then the host batch with the four batching
coefficients $\beta$, the $t$ compressed rounds with the round challenges, the 256 column values
and no member outputs.
`crates/binary-jolt-verifier/src/stages/reduce/cycles/verify.rs::verify_stream` -/
def reduceCyclesTranscript {admitted : Admitted}
    (message : Verifier.Stages.Reduce.Cycles.Msg admitted)
    (draws : Verifier.Stages.Reduce.Cycles.Draws admitted) :
    OracleTranscript
      (reduceCyclesProtocolSpec (baseView admitted) (BatchShape.base admitted)) :=
  let native := nativeShape (baseView admitted) (BatchShape.base admitted)
  let members := familyShapes (baseView admitted) (BatchShape.base admitted)
  ⟨coefficientsOf draws,
    Generic.Transcript.append (hostProtocolSpec native members)
      (fun _ => OracleProtocolSpec.done)
      (Generic.Transcript.append
        (Batching.combineClaimsProtocolSpec (Fin (native.claimCount + members.length) → F128))
        (fun _ => PFunctor.FreeM.append (hostRoundsProtocolSpec native members) fun _ =>
          hostTerminalProtocolSpec native members)
        ⟨fun k => draws.β.toArray.getD k.val 0, ⟨⟩⟩
        (Generic.Transcript.append (hostRoundsProtocolSpec native members)
          (fun _ => hostTerminalProtocolSpec native members)
          (scheduledRoundsTranscript _ admitted.logT (fun i => message.rounds[i])
            (fun i => draws.rounds[i]))
          ⟨fun y => message.columns.toArray.getD y.val 0, fun member => member.elim0, ⟨⟩⟩))
      ⟨⟩⟩

/-- The executable verifier's output as an output of the RV64I `reduceCycles`: the final point
$r_6$, the 256 column values and no family endpoint. The digit points and chunk openings of the
executable output are functions of the input and the column values, and are dropped. -/
def protocolOutput {admitted : Admitted} (output : Verifier.Stages.Reduce.Cycles.Out admitted) :
    CyclesOutput (baseView admitted) (BatchShape.base admitted) :=
  ⟨pointOf output.r₆, fun y => output.columns.toArray.getD y.val 0, none⟩

end BinaryJoltQed.Piop.Reduce.Cycles
