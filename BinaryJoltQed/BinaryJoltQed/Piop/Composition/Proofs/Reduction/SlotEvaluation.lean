import Batteries.Tactic.OpenPrivate
import BinaryJoltQed.Piop.Integer.Bridge.Proofs.SlotTransfer
import BinaryJoltQed.Piop.Router.Slots.Defs.Virtual

/-!
# Verifier evaluation of the epoch-1 slot batch

The joint gather enters the verifier's initial claim through its total value.
The number of gathers determines the length of the pending coefficient vector.
Both facts concern evaluation on a supplied transcript, including failed checks.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Router.Slots.Virtual

open Interactive Interaction PFunctor Sumcheck
open BinaryJoltQed.Verifier BinaryJoltQed.Verifier.Transcript
open VirtualOperands (ExitShape)
open Integer.Bridge (wordBits)
open Hosted (boundedInput prefixHeadPolynomial prefixHeadProtocolSpec prefixTailProtocolSpec)
open private Integer.Bridge.SlotProofs.scheduled from
  BinaryJoltQed.Piop.Integer.Bridge.Proofs.SlotTransfer

attribute [local instance] SpartanOuter.fieldComparison SpartanOuter.lawfulFieldComparison

variable {bundle : OracleBundle}

set_option maxRecDepth 32768 in
set_option maxHeartbeats 1200000 in
/-- At the same incoming claims the two head polynomials give the verifier the same
checks, scalar and draws. The native tail resumes from the transmitted exit value.
`crates/binary-jolt-verifier/src/sumcheck/stream.rs::Channel::reduce_prefix` -/
private theorem prefix_eval_gathers (native : Hosted.NativePart bundle slotsShape)
    (logT : ℕ) (gs hs : List (RoutedGather bundle)) (exit : ExitShape)
    (claims : Weights) (data : bundle.Data) (tr : OracleTranscript (prefixProtocolSpec exit)) :
    (prefixProtocol native logT gs exit claims).eval data tr =
      (prefixProtocol native logT hs exit claims).eval data tr := by
  let tail := FreeM.append (prefixTailProtocolSpec slotsShape wordBits) fun _ => valuesSpec
  let messages := OracleProtocolSpec.message F128 fun _ =>
    OracleProtocolSpec.message (Fin exit.fieldCount → F128) fun _ => tail
  let body := FreeM.append (prefixHeadProtocolSpec slotsShape [jointShape] wordBits)
    fun _ => messages
  rw [← Generic.Transcript.append_split (Batching.combineClaimsProtocolSpec Weights)
    (fun _ => body) tr]
  generalize Generic.Transcript.split _ _ tr = parts
  rcases parts with ⟨⟨w, ⟨⟩⟩, rest⟩
  rw [← Generic.Transcript.append_split (prefixHeadProtocolSpec slotsShape [jointShape] wordBits)
    (fun _ => messages) rest]
  generalize Generic.Transcript.split _ _ rest = parts
  rcases parts with ⟨head, val, fields, tailTr⟩
  obtain ⟨_, _, _, run⟩ := Integer.Bridge.SlotProofs.scheduled (w ⬝ᵥ claims) [] head
  obtain ⟨_, left⟩ := run bundle data (fun d => boundedInput _
    (prefixHeadPolynomial native (jointMembers logT gs) wordBits w d))
  obtain ⟨_, right⟩ := run bundle data (fun d => boundedInput _
    (prefixHeadPolynomial native (jointMembers logT hs) wordBits w d))
  unfold prefixProtocol
  conv_lhs => erw [Choreo.eval_bind, Batching.eval_combineClaims]
  conv_rhs => erw [Choreo.eval_bind, Batching.eval_combineClaims]
  dsimp only [CoreDefinitions.independentGenerator]
  conv_lhs => erw [Choreo.eval_check, Choreo.eval_bind, left]
  conv_rhs => erw [Choreo.eval_check, Choreo.eval_bind, right]
  dsimp only [Choreo.withInputOracles]
  conv_lhs => erw [Choreo.eval.eq_3, Choreo.eval.eq_3]
  conv_rhs => erw [Choreo.eval.eq_3, Choreo.eval.eq_3]

set_option maxRecDepth 32768 in
set_option maxHeartbeats 1200000 in
/-- Equal gather counts and totals preserve the ordered checks, full slot statement
and returned oracle data on every transcript, for the same native routing and input.
`crates/binary-jolt-verifier/src/bitz/bridge/slots.rs::draw_mix`,
`crates/binary-jolt-verifier/src/bitz/bridge/slots/stream.rs::verify_inputs` -/
theorem batch_eval_of_length_jointValue (domain : TraceDomain)
    (routing : NativeRouting domain bundle) (exit : ExitShape)
    (gs hs : List (RoutedGather bundle)) (length_eq : gs.length = hs.length)
    (value_eq : jointValue gs = jointValue hs) (input : Input domain)
    (data : bundle.Data) (tr : OracleTranscript (batchProtocolSpec exit)) :
    (batchProtocol domain routing gs exit input).eval data tr =
      (batchProtocol domain routing hs exit input).eval data tr := by
  rcases tr with ⟨lanes, rest⟩
  rw [← Generic.Transcript.append_split (prefixProtocolSpec exit)
    (fun _ => OracleProtocolSpec.done) rest]
  generalize Generic.Transcript.split _ _ rest = parts
  rcases parts with ⟨body, ⟨⟩⟩
  have claims : prefixClaims input lanes gs = prefixClaims input lanes hs := by
    unfold prefixClaims
    rw [value_eq]
  have run := prefix_eval_gathers (slotsNative routing input lanes) domain.logT gs hs exit
    (prefixClaims input lanes hs) data body
  unfold batchProtocol
  conv_lhs => erw [Choreo.eval.eq_6, Choreo.eval_bind, claims, run]
  conv_rhs => erw [Choreo.eval.eq_6, Choreo.eval_bind]
  simp only [virtualOutput, length_eq]

-- Discharge the casts and product projections while both scripts are abstract.
private theorem transport_eval {X Y : Type} {p : OracleProtocolSpec}
    (a b : Choreo.OracleScript X bundle Y bundle p Unit Unit)
    (same : ∀ (input : X) (data : bundle.Data) (tr : OracleTranscript p),
      (a input).eval data tr = (b input).eval data tr) :
    ∃ (spec : p = p) (out : Y = Y),
      ∀ (input : X) (data : bundle.Data) (tr : OracleTranscript p),
        let result := (a input).eval data tr
        (result.1, cast out result.2.1, result.2.2) =
          (b input).eval data (cast (congrArg (fun s => OracleTranscript s) spec) tr) := by
  refine ⟨rfl, rfl, ?_⟩
  intro input data tr
  exact same input data tr

-- Keep the two script indices visible during case analysis without reducing either evaluator.
private structure EvalAgreement {X Y Z : Type} {p q : OracleProtocolSpec}
    (a : Choreo.OracleScript X bundle Y bundle p Unit Unit)
    (b : Choreo.OracleScript X bundle Z bundle q Unit Unit) : Prop where
  transported : ∃ (spec : p = q) (out : Y = Z),
    ∀ (input : X) (data : bundle.Data) (tr : OracleTranscript p),
      let result := (a input).eval data tr
      (result.1, cast out result.2.1, result.2.2) =
        (b input).eval data (cast (congrArg (fun s => OracleTranscript s) spec) tr)

private theorem agreement_of_eval {X Y : Type} {p : OracleProtocolSpec}
    (a b : Choreo.OracleScript X bundle Y bundle p Unit Unit)
    (same : ∀ (input : X) (data : bundle.Data) (tr : OracleTranscript p),
      (a input).eval data tr = (b input).eval data tr) :
    EvalAgreement a b :=
  ⟨transport_eval a b same⟩

set_option maxRecDepth 32768 in
set_option maxHeartbeats 1200000 in
private theorem configured_agreement (domain : TraceDomain)
    (routing : NativeRouting domain bundle) (exit : ExitShape)
    (gs hs : List (RoutedGather bundle)) (length_eq : gs.length = hs.length)
    (value_eq : jointValue gs = jointValue hs) :
    EvalAgreement (configuredProtocol domain routing exit gs)
      (configuredProtocol domain routing exit hs) := by
  cases gs with
  | nil =>
    cases hs with
    | nil =>
      have empty := agreement_of_eval (p := nilProtocolSpec) (Y := Output domain)
        (nilProtocol domain routing exit)
        (nilProtocol domain routing exit) (fun _ _ _ => rfl)
      exact empty
    | cons => simp at length_eq
  | cons g gs =>
    cases hs with
    | nil => simp at length_eq
    | cons h hs =>
      have prefixed := agreement_of_eval (p := batchProtocolSpec exit)
        (Y := VirtualOutput domain exit) (batchProtocol domain routing (g :: gs) exit)
        (batchProtocol domain routing (h :: hs) exit)
        (batch_eval_of_length_jointValue domain routing exit (g :: gs) (h :: hs)
          length_eq value_eq)
      exact prefixed

set_option maxRecDepth 32768 in
set_option maxHeartbeats 1200000 in
/-- The common branch determines both transports before any input, data or transcript.
The empty branch retains its initial exit check even for an inadmissible exit. -/
theorem configured_eval_of_length_jointValue (domain : TraceDomain)
    (routing : NativeRouting domain bundle) (exit : ExitShape)
    (gs hs : List (RoutedGather bundle)) (length_eq : gs.length = hs.length)
    (value_eq : jointValue gs = jointValue hs) :
    ∃ (spec : configuredProtocolSpec exit gs = configuredProtocolSpec exit hs)
      (out : ConfiguredOutput domain exit gs = ConfiguredOutput domain exit hs),
      ∀ (input : Input domain) (data : bundle.Data)
        (tr : OracleTranscript (configuredProtocolSpec exit gs)),
        let result := (configuredProtocol domain routing exit gs input).eval data tr
        (result.1, cast out result.2.1, result.2.2) =
          (configuredProtocol domain routing exit hs input).eval data
            (cast (congrArg (fun s => OracleTranscript s) spec) tr) := by
  exact (configured_agreement domain routing exit gs hs length_eq value_eq).transported

end BinaryJoltQed.Piop.Router.Slots.Virtual
