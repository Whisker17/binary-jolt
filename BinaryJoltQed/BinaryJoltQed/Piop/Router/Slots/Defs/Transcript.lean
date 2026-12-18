import BinaryJoltQed.Piop.Router.Slots.Defs.Protocol

/-!
# The executable verifier's data as protocol data

The executable verifier `Verifier.Stages.Router.Slots.run` reads a decoded message and draws its
challenges from the Fiat–Shamir transcript. This file maps its message and draws to a transcript of
`protocol`, its input to the protocol's input, and the protocol's output back to its output.

## Main definitions

* `quadraticRoundTranscript`: the transcript of ArkLib's Sum-check with `quadraticCodec`, built
  from the executable verifier's compressed rounds and challenges.
* `routerSlotsTranscript`: the transcript of `protocol` built from the executable verifier's
  message and draws.
* `protocolInput`: the executable input as an input of `protocol`.
* `protocolOutput`: the executable draws and output as an output of `protocol`.
* `replayOutput`: an output of `protocol` as an output of the executable verifier.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Router.Slots

open Interactive Interaction Sumcheck
open BinaryJoltQed.Protocol (Router)
open BinaryJoltQed.Verifier BinaryJoltQed.Verifier.Transcript BinaryJoltQed.Verifier.Sumcheck

/-- The transcript of $n$ quadratic Sum-check rounds in draw order: round $i$ is the coefficients
$p_0, p_2$ of message $i$ followed by challenge $i$. The transcript holds no claimed sums, since
the verifier recomputes them.
`crates/binary-jolt-verifier/src/sumcheck.rs::RoundEvidence::reduce` -/
def quadraticRoundTranscript : (n : ℕ) → (Fin n → CompressedRound 2) → (Fin n → F128) →
    OracleTranscript (quadraticCodec.sumcheckProtocolSpec n)
  | 0, _, _ => ⟨⟩
  | remaining + 1, messages, challenges =>
    ⟨(fun i => (messages 0).coeffs[i]), challenges 0,
      quadraticRoundTranscript remaining (Fin.tail messages) (Fin.tail challenges)⟩

/-- The transcript of `protocol` built from the executable verifier's message `message` and draws
`draws`: the lane coefficients $(c_A, c_B)$, the batching coefficient $\beta$, the 17 compressed
rounds paired with the round challenges, and the five folds.
`crates/binary-jolt-verifier/src/bitz/bridge/slots/stream.rs::verify_stream` -/
def routerSlotsTranscript (message : Verifier.Stages.Router.Slots.Msg)
    (draws : Verifier.Stages.Router.Slots.Draws) : OracleTranscript routerSlotsProtocolSpec :=
  Generic.Transcript.append laneCoefficientProtocolSpec
    (fun _ => PFunctor.FreeM.append (scaleProtocolSpec F128) fun _ =>
      PFunctor.FreeM.append (quadraticCodec.sumcheckProtocolSpec slotCount) fun _ =>
        foldProtocolSpec)
    ⟨![draws.laneA, draws.laneB], ⟨⟩⟩ <|
  Generic.Transcript.append (scaleProtocolSpec F128)
    (fun _ => PFunctor.FreeM.append (quadraticCodec.sumcheckProtocolSpec slotCount) fun _ =>
      foldProtocolSpec) ⟨draws.β, ⟨⟩⟩ <|
    Generic.Transcript.append (quadraticCodec.sumcheckProtocolSpec slotCount)
      (fun _ => foldProtocolSpec)
      (quadraticRoundTranscript slotCount (fun i => message.rounds[i])
        (fun i => draws.rounds[i]))
      ⟨Verifier.Stages.Router.Slots.foldOf message.folds, ⟨⟩⟩

/-- The executable input as an input of `protocol`: the outer point split into $\rho_1$ and $r_1$,
and the three claimed values. -/
def protocolInput (admitted : Admitted) (input : Verifier.Stages.Router.Slots.In admitted.logT) :
    Input admitted where
  rowPoint i := input.outerPoint[i.val]
  cyclePoint j := input.outerPoint[6 + j.val]
  valueA := input.values.az
  valueB := input.values.bz
  valueC := input.values.cz

/-- The executable draws and output as an output of `protocol`: the input, the lane coefficients,
the batching coefficient, the slot point and the five folds. This is the output map of the stage
(`docs/reader-path.md`). -/
def protocolOutput (admitted : Admitted) (input : Verifier.Stages.Router.Slots.In admitted.logT)
    (draws : Verifier.Stages.Router.Slots.Draws) (output : Verifier.Stages.Router.Slots.Out) :
    Output admitted :=
  ⟨protocolInput admitted input,
    ⟨![draws.laneA, draws.laneB], draws.β, fun i => output.x[i],
      Verifier.Stages.Router.Slots.foldOf output.folds⟩⟩

/-- An output of `protocol` as an output of the executable verifier: the five folds in Rust's
order Variant, Shift, Memory, Compare, Branch, and the slot point. -/
def replayOutput {admitted : Admitted} (output : Output admitted) :
    Verifier.Stages.Router.Slots.Out :=
  ⟨#v[output.claims.folds .variant, output.claims.folds .shift, output.claims.folds .memory,
      output.claims.folds .compare, output.claims.folds .branch],
    Vector.ofFn output.claims.slotPoint⟩

end BinaryJoltQed.Piop.Router.Slots
