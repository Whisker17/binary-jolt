import BinaryJoltQed.Piop.Memory.Bytecode.Defs.Protocol

/-!
# Transcripts and outputs of the executable bytecode stage

The executable stage `Verifier.Stages.Memory.Bytecode.run` mirrors the Rust verifier of batch
`memory.bytecode`. This file converts its messages, draws, inputs and outputs into those of
`protocol`, for the refinement statements in `Statements.lean`.

## Main definitions

* `quadraticRoundTranscript`: the Sum-check part of a transcript, from compressed quadratic round
  messages and round challenges.
* `bytecodeTranscript`: the transcript of `protocol` built from the executable stage's message
  and draws.
* `InputMatches`: the protocol's input record and the executable stage's input hold the same
  claims and points.
* `protocolOutput`: the executable stage's output as an output of `protocol`.
* `stageOutput`: the output that the executable stage returns on acceptance.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Memory.Bytecode

open Interactive Interaction Sumcheck
open BinaryJoltQed.Protocol BinaryJoltQed.Verifier BinaryJoltQed.Verifier.Transcript
open BinaryJoltQed.Verifier.Sumcheck (CompressedRound)
open BinaryJoltQed.Verifier.Stages.Memory.Bytecode (In Msg Draws Out)

/-- The transcript of $n$ rounds of ArkLib's Sum-check with `quadraticCodec`, from $n$
compressed quadratic round messages (the coefficients $p_0, p_2$) and $n$ challenges: round $i$
is message $i$ followed by challenge $i$. -/
def quadraticRoundTranscript : (n : ℕ) → (Fin n → CompressedRound 2) → (Fin n → F128) →
    OracleTranscript (quadraticCodec.sumcheckProtocolSpec n)
  | 0, _, _ => ⟨⟩
  | remaining + 1, messages, challenges =>
    ⟨(fun i => (messages 0).coeffs[i]), challenges 0,
      quadraticRoundTranscript remaining (Fin.tail messages) (Fin.tail challenges)⟩

/-- The transcript of `protocol` built from the executable stage's message `message` and draws
`draws`: the 17 coefficients, the batching coefficient $\beta$, the compressed round messages
paired with the round challenges, and the address claim.
`crates/binary-jolt-verifier/src/stages/memory/bytecode/verify.rs::draw_host_challenges`,
`crates/binary-jolt-verifier/src/stages/memory/bytecode/verify.rs::Inputs::reduce_stream` -/
def bytecodeTranscript {logKBytecode : ℕ} (message : Msg logKBytecode)
    (draws : Draws logKBytecode) : OracleTranscript (bytecodeProtocolSpec logKBytecode) :=
  Generic.Transcript.append coefficientProtocolSpec
    (fun _ => PFunctor.FreeM.append (scaleProtocolSpec F128) fun _ =>
      PFunctor.FreeM.append (quadraticCodec.sumcheckProtocolSpec logKBytecode) fun _ =>
        addressClaimProtocolSpec)
    ⟨(fun index => draws.γ[index]), ⟨⟩⟩ <|
  Generic.Transcript.append (scaleProtocolSpec F128)
    (fun _ => PFunctor.FreeM.append (quadraticCodec.sumcheckProtocolSpec logKBytecode) fun _ =>
      addressClaimProtocolSpec) ⟨draws.β, ⟨⟩⟩ <|
    Generic.Transcript.append (quadraticCodec.sumcheckProtocolSpec logKBytecode)
      (fun _ => addressClaimProtocolSpec)
      (quadraticRoundTranscript logKBytecode (fun i => message.rounds[i])
        (fun i => draws.rounds[i]))
      ⟨message.addressClaim, ⟨⟩⟩

/-- The protocol's input record `record` and the executable stage's input `input` hold the same
15 claims and the same points $x$, $a_{\mathrm{ram}}$ and $r_3$. The executable input has no
$r_4$ and $r_5$ (see `Points`). -/
def InputMatches (admitted : Admitted) (record : InputStatement admitted)
    (input : In admitted.logKRam admitted.logT) : Prop :=
  record.claims = input.values ∧ List.ofFn record.points.x = input.x.toList ∧
    List.ofFn record.points.aRam = input.aRam.toList ∧
    List.ofFn record.points.r₃ = input.r₃.toList

/-- The executable stage's output as an output of `protocol`: the carried points, the drawn
coefficients, the address point and the address claim. The executable output's 256 columns and
five folds have no field here, since the protocol computes them from the rest. -/
def protocolOutput (admitted : Admitted) (points : Points admitted)
    (draws : Draws admitted.logKBytecode) (output : Out admitted.logKBytecode) :
    OutputStatement admitted :=
  ⟨points, fun index => draws.γ[index], fun index => output.aBc[index], output.addressClaim⟩

/-- The output that the executable stage returns when it accepts with draws `draws`: the address
claim of the message, the 256 columns and the five folds computed at the round point, and the
round point. This is the last line of `Verifier.Stages.Memory.Bytecode.verifyPrepared`. -/
def stageOutput (admitted : Admitted) (input : In admitted.logKRam admitted.logT)
    (message : Msg admitted.logKBytecode) (draws : Draws admitted.logKBytecode) :
    Out admitted.logKBytecode :=
  let inputs := Verifier.Stages.Memory.Bytecode.execInputs admitted input.x.toArray
    input.aRam.toArray draws.rounds.toArray (Verifier.Stages.Memory.Bytecode.coeff draws.γ)
  let columns := Verifier.Stages.Memory.Bytecode.columnsAt inputs draws.rounds.toArray
  ⟨message.addressClaim, columns, draws.rounds,
    Verifier.Stages.Memory.Bytecode.foldsFromColumns inputs (fun y => columns[y])⟩

end BinaryJoltQed.Piop.Memory.Bytecode
