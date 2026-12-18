import BinaryJoltQed.Exec.SparseIo
import BinaryJoltQed.Piop.Memory.Value.Defs.Protocol

/-!
# The executable verifier's data as protocol data

The executable verifier `Verifier.Stages.Memory.Value.run` mirrors the Rust stage. This file
converts its messages, draws, input and output to the transcript, input and output of
`Value.protocol` on the RV64I configuration (`ValueConfig.native`), so that `Statements.lean`
can compare the two verifiers.

## Main definitions

* `quarticRoundTranscript`: the Sum-check part of the transcript from the compressed rounds.
* `valueTranscript`: the protocol's transcript from the executable verifier's message and draws.
* `InputMatches`: the executable input carries the same claims and points as a protocol input,
  with its derived values computed from the admitted words.
* `protocolOutput`, `replayOutput`: the conversions between the two verifiers' outputs.

## Main statements

The refinement and decision-agreement statements are in `Statements.lean`.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Memory.Value

open Interactive Interaction Sumcheck
open BinaryJoltQed.Verifier BinaryJoltQed.Verifier.Transcript BinaryJoltQed.Verifier.Sumcheck

/-- The transcript of $n$ quartic rounds in draw order: round $i$ is the compressed message $i$
(the coefficients $p_0, p_2, p_3, p_4$) followed by challenge $i$. The transcript holds no
claimed sums, since the verifier recomputes them.
`crates/binary-jolt-verifier/src/sumcheck.rs::RoundEvidence::reduce` -/
def quarticRoundTranscript : (n : ℕ) → (Fin n → CompressedRound 4) → (Fin n → F128) →
    OracleTranscript (quarticCodec.sumcheckProtocolSpec n)
  | 0, _, _ => ⟨⟩
  | remaining + 1, messages, challenges =>
    ⟨(fun i => (messages 0).coeffs[i]), challenges 0,
      quarticRoundTranscript remaining (Fin.tail messages) (Fin.tail challenges)⟩

/-- The transcript of `Value.protocol` on the RV64I configuration, built from the executable
verifier's message `message` and draws `draws`: the pair $(\gamma_v, \gamma_f)$, the pair
$(\beta_R, \beta_M)$, the compressed rounds paired with the round challenges, the four native
values and the empty port write message.
`crates/binary-jolt-verifier/src/stages/memory/value/verify.rs::verify_with_advice` -/
def valueTranscript {logCycles : ℕ} (message : Verifier.Stages.Memory.Value.Msg logCycles)
    (draws : Verifier.Stages.Memory.Value.Draws logCycles) :
    OracleTranscript (valueEvaluationProtocolSpec logCycles 0) :=
  Generic.Transcript.append coefficientPairProtocolSpec
    (fun _ => PFunctor.FreeM.append coefficientPairProtocolSpec fun _ =>
      PFunctor.FreeM.append (quarticCodec.sumcheckProtocolSpec logCycles) fun _ =>
        valuesProtocolSpec 0)
    ⟨![draws.γv, draws.γf], ⟨⟩⟩ <|
  Generic.Transcript.append coefficientPairProtocolSpec
    (fun _ => PFunctor.FreeM.append (quarticCodec.sumcheckProtocolSpec logCycles) fun _ =>
      valuesProtocolSpec 0)
    ⟨![draws.βR, draws.βM], ⟨⟩⟩ <|
  Generic.Transcript.append (quarticCodec.sumcheckProtocolSpec logCycles)
    (fun _ => valuesProtocolSpec 0)
    (quarticRoundTranscript logCycles (fun i => message.rounds[i]) (fun i => draws.rounds[i]))
    ⟨message.values.rdWa, message.values.store, message.values.inc, message.values.ramRa,
      Fin.elim0, ⟨⟩⟩

/-- The executable input `executable` carries the claims and points of the protocol input
`input`, and its two derived values are the ones `memory.read` computes: the input-word
evaluation at $(a_{\rm ram}, p)$ and the protection weight $\gamma_p \cdot C(a_{\rm ram})$
(`Verifier.Stages.Memory.Read.run_replay` gives both on an accepting replay). -/
structure InputMatches (admitted : Admitted) (input : ValueInput (ValueConfig.native admitted))
    (executable : Verifier.Stages.Memory.Value.In admitted.logKRam admitted.logT) : Prop where
  /-- The register value claims agree. -/
  registersVal : executable.registersVal = input.registersVal
  /-- The RAM value claims agree. -/
  ramVal : executable.ramVal = input.ramVal
  /-- The final RAM claims agree. -/
  ramFinal : executable.ramFinal = input.ramFinal
  /-- The address points agree. -/
  aRam : (fun index => executable.aRam[index]) = input.aRam
  /-- The bit points agree. -/
  p : (fun index => executable.p[index]) = input.p
  /-- The cycle points agree. -/
  r₄ : (fun index => executable.r₄[index]) = input.r₄
  /-- The input-word evaluation is the one `memory.read` computes from the admitted inputs. -/
  ramInitialInput : executable.ramInitialInput =
    wordsEval admitted.inputWords executable.aRam.toArray executable.p.toArray
  /-- The protection weight is $\gamma_p$ times the protected-word mask at $a_{\rm ram}$. -/
  protectionWeight : executable.protectionWeight =
    input.γp * Exec.protectionMask executable.aRam.toArray admitted.protectedWords

/-- The executable verifier's output as an output of `Value.protocol` on the RV64I configuration:
the points $a_{\rm ram}$, $p$, $r_5$ and the four native values, with the empty port write
vector. -/
def protocolOutput (admitted : Admitted)
    (output : Verifier.Stages.Memory.Value.Out admitted.logKRam admitted.logT) :
    ValueOutput (ValueConfig.native admitted) :=
  ⟨fun index => output.aRam[index], fun index => output.p[index], fun index => output.r₅[index],
    output.values, Fin.elim0⟩

/-- An output of `Value.protocol` on the RV64I configuration as an output of the executable
verifier. -/
def replayOutput (admitted : Admitted) (output : ValueOutput (ValueConfig.native admitted)) :
    Verifier.Stages.Memory.Value.Out admitted.logKRam admitted.logT :=
  ⟨output.values, Vector.ofFn output.aRam, Vector.ofFn output.p, Vector.ofFn output.r₅⟩

end BinaryJoltQed.Piop.Memory.Value
