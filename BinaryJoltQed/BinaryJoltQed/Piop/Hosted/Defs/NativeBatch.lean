import BinaryJoltQed.Piop.Hosted.Defs.Protocol

/-!
# Batched sum-check and a terminal check on the native claims when no other members join the batch

In `nativeBatchedProtocol`, the verifier draws weights for the native claims, runs ArkLib's
batched sum-check and checks the last claim against the weighted sum of the native terms.
`hostToNativeTranscript` converts a transcript of `hostProtocol native noMembers` into one for
this protocol. It keeps the weights, challenges and native values, decodes each compressed round
message into a polynomial and drops the empty block of additional outputs.

## Main definitions

* `liftMessage`: a round polynomial as a message of another degree bound.
* `decodeScheduledTranscript`: the transcript of ArkLib's plain Sum-check loop that a transcript
  of `scheduledSumcheck` decodes to.
* `nativePolynomial`, `nativeSummand`, `nativeInitialStatement`: the weighted native summand.
* `nativeBatchedProtocolSpec`, `nativeBatchedProtocol`, `NativeOutput`: the native batched
  reduction.
* `hostToNativeTranscript`, `withoutMemberOutputs`: the transcript and output correspondence.

## Main statements

None here; see `BinaryJoltQed.Piop.Hosted.Statements`.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Hosted

open scoped Interactive.Choreo.ProtocolNotation
open Interactive Interaction PFunctor FreeM Sumcheck Verifier.Transcript CoreDefinitions
open Sumcheck.Impl.Representation (Message evaluate)

variable {O : OracleBundle} {shape : NativeShape}

/-- A round polynomial with degree bound `source` as a message with degree bound `target`: its
first `target + 1` coefficients. It is the same polynomial when its degree is at most
`target`. -/
def liftMessage {source : ℕ} (target : ℕ) (polynomial : Message F128 source) :
    Message F128 target :=
  Message.ofFn fun index : Fin (target + 1) => polynomial.val.coeff index

/-- **The plain transcript that a transcript of `scheduledSumcheck` decodes to**, from the input
claim `claim`. Each round message decodes with the codec of its round against the claim of its
round, as ArkLib's `Sumcheck.Codec.decodeTranscript` does with one codec. The decoded polynomial
becomes a message of degree bound `target` (`liftMessage`), and its value at the challenge is the
claim of the next round. The challenges stay as they are. -/
def decodeScheduledTranscript (bound target : ℕ) (degreeLeft : ℕ → ℕ) :
    (rounds : ℕ) → F128 →
      OracleTranscript (scheduledSumcheckProtocolSpec bound degreeLeft rounds) →
      OracleTranscript (Sumcheck.sumcheckProtocolSpec F128 target rounds)
  | 0, _, transcript => transcript
  | rounds + 1, claim, ⟨message, challenge, transcript⟩ =>
    let polynomial := (scheduledCodec bound (degreeLeft rounds)).decode
      (Rule.grid (![0, 1] : Fin 2 → F128)) claim message
    ⟨liftMessage target polynomial, challenge,
      decodeScheduledTranscript bound target degreeLeft rounds
        (evaluate F128 bound polynomial challenge) transcript⟩

/-- The weighted sum of the native summands, for the weights `weights` of the native claims. -/
def nativePolynomial (native : NativePart O shape) (weights : Fin shape.claimCount → F128)
    (data : O.Data) : MvPolynomial (Fin shape.rounds) F128 :=
  ∑ claim : Fin shape.claimCount, MvPolynomial.C (weights claim) * native.summand claim data

/-- The weighted native summand as an ArkLib summand of degree bound `nativeMaxDegree`, over the
oracles `O`, recording its challenges, as `hostSummand` does. -/
def nativeSummand (O : OracleBundle) (shape : NativeShape) :
    Summand F128 (nativeMaxDegree shape) :=
  (symbolicSummand O (nativeMaxDegree shape)).recordChallenges

/-- The statement of `nativeSummand` before the first round, for the weights `weights`. -/
def nativeInitialStatement (native : NativePart O shape)
    (weights : Fin shape.claimCount → F128) : (nativeSummand O shape).Stmt shape.rounds :=
  (fun data => boundedInput (nativeMaxDegree shape) (nativePolynomial native weights data), [])

/-- The messages and challenges of the native batched reduction: ArkLib's
`Sumcheck.batchedSumcheckProtocolSpec` (the coefficient draw, then the plain rounds at the
native maximum degree), then the native values. -/
abbrev nativeBatchedProtocolSpec (shape : NativeShape) : OracleProtocolSpec :=
  FreeM.append (Batching.combineClaimsProtocolSpec (Fin shape.claimCount → F128)) fun _ =>
    FreeM.append (Sumcheck.sumcheckProtocolSpec F128 (nativeMaxDegree shape) shape.rounds)
      fun _ => OracleProtocolSpec.message (Fin shape.valueCount → F128) fun _ =>
        OracleProtocolSpec.done

/-- The output statement of the native batched reduction: the native point, the coefficients
and the native values. -/
abbrev NativeOutput (shape : NativeShape) : Type :=
  (Fin shape.rounds → F128) × (Fin shape.claimCount → F128) × (Fin shape.valueCount → F128)

/-- **The native batched reduction.** The input is one claimed sum for each native claim.
1. The verifier draws the coefficients with ArkLib's `Batching.combineClaims`.
2. ArkLib's plain Sum-check loop (`Summand.sumcheck`) runs over the weighted native summand for
   the native rounds, at the native maximum degree, ending at the point $r$ with the claim $s$.
3. The prover sends the native values at $r$.
4. The verifier checks $s = \sum w \cdot \mathrm{term}$ over the native claims.
Steps 1 and 2 are the body of ArkLib's `Summand.batchedSumcheck`
(`Sumcheck.Summand.batchedSumcheck_eq_bind`), over the weighted summand of one shared oracle in
place of `Summand.sumOf`, whose oracles are one per claim. Every native claim reads the batch's
one oracle `O`, so the steps are written out rather than calling `Summand.batchedSumcheck`.
`crates/binary-jolt-verifier/src/stages/hosted.rs::reduce` -/
def nativeBatchedProtocol (native : NativePart O shape) :
    Choreo.OracleScript (Fin shape.claimCount → F128) O (NativeOutput shape) O
      (nativeBatchedProtocolSpec shape) Unit Unit :=
  protocol
    input claims
    run (target, weights, _) ← fun _ =>
      Batching.combineClaims (Stmt := fun _ => Unit) (B := O)
        (independentGenerator (Fin shape.claimCount) F128) Unit
        (fun index => (claims index, ()))
    run (finalClaim, (_, challenges)), oracles data ← fun _ =>
      (nativeSummand O shape).sumcheck ![0, 1] shape.rounds Unit
        (target, nativeInitialStatement native weights)
    prover sends nativeValues : Fin shape.valueCount → F128 :=
      native.values data (pointOfChallenges shape.rounds challenges)
    verifier checks "native terminal" : finalClaim =
      ∑ claim : Fin shape.claimCount, weights claim *
        native.term (pointOfChallenges shape.rounds challenges) nativeValues claim
    output (pointOfChallenges shape.rounds challenges, weights, nativeValues), oracles data

/-- **The native transcript of a host transcript without members**, for the input claims
`claims`. It keeps the seed of the coefficients, decodes the rounds
(`decodeScheduledTranscript`) from the combined claim, the weighted sum of the claims, keeps the
native values, and drops the member output block, which has no entry. -/
def hostToNativeTranscript (shape : NativeShape) (claims : Fin shape.claimCount → F128)
    (transcript : OracleTranscript (hostProtocolSpec shape [])) :
    OracleTranscript (nativeBatchedProtocolSpec shape) :=
  match Generic.Transcript.split
      (Batching.combineClaimsProtocolSpec (Fin shape.claimCount → F128))
      (fun _ => FreeM.append (hostRoundsProtocolSpec shape []) fun _ =>
        hostTerminalProtocolSpec shape [])
      transcript with
  | ⟨⟨seed, _⟩, rest⟩ =>
    match Generic.Transcript.split (hostRoundsProtocolSpec shape [])
        (fun _ => hostTerminalProtocolSpec shape []) rest with
    | ⟨rounds, ⟨nativeValues, _⟩⟩ =>
      Generic.Transcript.append
        (Batching.combineClaimsProtocolSpec (Fin shape.claimCount → F128))
        (fun _ =>
          FreeM.append (Sumcheck.sumcheckProtocolSpec F128 (nativeMaxDegree shape) shape.rounds)
            fun _ => OracleProtocolSpec.message (Fin shape.valueCount → F128) fun _ =>
              OracleProtocolSpec.done)
        ⟨seed, ⟨⟩⟩
        (Generic.Transcript.append
          (Sumcheck.sumcheckProtocolSpec F128 (nativeMaxDegree shape) shape.rounds)
          (fun _ => OracleProtocolSpec.message (Fin shape.valueCount → F128) fun _ =>
            OracleProtocolSpec.done)
          (decodeScheduledTranscript (hostDegreeBound shape []) (nativeMaxDegree shape)
            (degreeLeftOf (degreeSchedule shape [])) shape.rounds
            (independentGenerator (Fin shape.claimCount) F128 seed ⬝ᵥ claims) rounds)
          ⟨nativeValues, ⟨⟩⟩)

/-- The output of a host without members, without the empty member output block and the absent
residual. -/
def withoutMemberOutputs (shape : NativeShape) (output : HostOutput shape []) :
    NativeOutput shape :=
  (output.1, output.2.1, output.2.2.1)

end BinaryJoltQed.Piop.Hosted
