import BinaryJoltQed.Piop.Hosted.Defs.Protocol
import BinaryJoltQed.Piop.Integer.Defs.StageReplay
import BinaryJoltQed.Verifier.Stages.Batch

/-!
# Replay of the batches that host integer checks

Sparse and auxiliary checks, cycle gathers and the record reduction share the host's
Sum-check. The slot gathers instead share a prefix and leave a residual at the native exit.
Both replays use the executable verifier's compressed polynomial and nonce checks.

## Main definitions

* `runScheduledRounds` reads one nonce and polynomial per scheduled round.
* `runHost` and `runPrefix` check the respective terminals.
* `hostTranscript` and `prefixTranscript` place the messages and draws in protocol order.

## Main results

The refinement statements are in `Piop/Integer/HostedReplayStatements.lean`.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Integer

open Interactive Interaction PFunctor Hosted Verifier.Transcript
open Verifier.Stages (absorbValues)
open Verifier.Sumcheck (CompressedRound roundPowBits decompress eval)

/-- The compressed rounds and optional grinding nonces. The index counts the variables
left after the round, so the highest index is read first.
`crates/binary-jolt-verifier/src/sumcheck/stream.rs::Channel::reduce_window` -/
abbrev ScheduledMessages (degrees : ℕ → ℕ) (count : ℕ) :=
  (remaining : Fin count) → CompressedRound (degrees remaining) × Option UInt64

/-- Recover the linear coefficient from the incoming claim and evaluate the polynomial
at the next challenge. At zero rounds the incoming claim passes through unchanged.
`crates/binary-jolt-verifier/src/sumcheck/stream.rs::Channel::reduce_window` -/
def runScheduledRounds (degrees : ℕ → ℕ) : (count : ℕ) → ScheduledMessages degrees count →
    F128 → FS ReplayFailure (F128 × (Fin count → F128))
  | 0, _, claim => pure (claim, Fin.elim0)
  | count + 1, messages, claim => do
    if hZero : degrees count = 0 then
      failWith (.check "zero round degree")
    else
      let (polynomial, nonce) := messages (Fin.last count)
      let some bits := roundPowBits (degrees count) | failWith (.check "round difficulty")
      unless nonceValid bits nonce do failWith (.wire .proofShape)
      absorbMsg (.fields polynomial.coeffs.toArray)
      checkGrind bits nonce
      let draw ← challenge
      let next := eval (@decompress (degrees count) ⟨hZero⟩ claim polynomial) draw
      let (finalClaim, rest) ← runScheduledRounds degrees count
        (fun remaining => messages remaining.castSucc) next
      pure (finalClaim, Fin.cons draw rest)

-- keep: (b) a malformed hosted nonce fails before the four coefficients enter the transcript.
example : runScheduledRounds (fun _ => 4) 1 (fun _ => (⟨Vector.replicate 4 0⟩, some 512)) 0 =
    .fail (.wire .proofShape) := by rfl

/-- Each transcript round pairs the compressed coefficients with the next challenge.
Nonce checks belong to replay alone. -/
def scheduledTranscript (bound : ℕ) (degrees : ℕ → ℕ) : (count : ℕ) →
    ScheduledMessages degrees count → (Fin count → F128) →
    OracleTranscript (scheduledSumcheckProtocolSpec bound degrees count)
  | 0, _, _ => ⟨⟩
  | count + 1, messages, draws =>
    ⟨(fun index => (messages (Fin.last count)).1.coeffs[index]), draws 0,
      scheduledTranscript bound degrees count (fun remaining => messages remaining.castSucc)
        (fun round => draws round.succ)⟩

variable (shape : NativeShape) (shapes : List MemberShape)

/-- The host's compressed messages and terminal values. Even a member with no rounds
contributes its output block.
`crates/binary-jolt-verifier/src/stages/hosted.rs::append_outputs` -/
structure HostMessages where
  /-- The rounds of the combined degree schedule. -/
  rounds : ScheduledMessages (degreeLeftOf (degreeSchedule shape shapes)) (hostRounds shape shapes)
  /-- The values at the native point. -/
  nativeValues : Fin shape.valueCount → F128
  /-- Each member's output claims in member order. -/
  outputs : (member : Fin shapes.length) → Fin (shapes.get member).outputCount → F128

/-- The prefix messages include the native claim that starts the remaining rounds.
`crates/binary-jolt-verifier/src/sumcheck/stream.rs::Channel::reduce_prefix` -/
structure PrefixMessages (exit : ℕ) where
  /-- The rounds shared with the gathers. -/
  head : ScheduledMessages (degreeLeftOf (prefixDegreeSchedule shape shapes exit)) exit
  /-- The native contribution to the reduced prefix claim. -/
  exitValue : F128
  /-- The remaining native rounds. -/
  tail : ScheduledMessages (degreeLeftOf (prefixTailDegreeSchedule shape exit)) (shape.rounds - exit)
  /-- The terminal native values. -/
  nativeValues : Fin shape.valueCount → F128

variable {shape shapes} {oracles : OracleBundle}

/-- Replay a host batch with derived inputs. The cycle host binds fresh link targets
before this reduction. The verifier binds each fresh output in member order and
returns any deferred residual.
`crates/binary-jolt-verifier/src/stages/hosted.rs::begin`,
`crates/binary-jolt-verifier/src/stages/hosted.rs::HostedRounds::check_terminal`,
`crates/binary-jolt-verifier/src/stages/hosted.rs::append_outputs` -/
def runHost (native : NativePart oracles shape) (members : HostedMembers oracles shapes)
    (claims : Fin (shape.claimCount + shapes.length) → F128)
    (messages : HostMessages shape shapes) : FS ReplayFailure (HostOutput shape shapes) := do
  let weights ← drawRoundPoint (shape.claimCount + shapes.length)
  let (finalClaim, point) ← runScheduledRounds (degreeLeftOf (degreeSchedule shape shapes))
    (hostRounds shape shapes) messages.rounds (∑ index, weights index * claims index)
  unless deferralCount shapes ≤ 1 do failWith (.check "multiple deferrals")
  let expected := expectedFinalValue native members weights point messages.nativeValues messages.outputs
  unless (deferredMember shapes).isSome ∨ finalClaim = expected do
    failWith (.check "hosted terminal")
  absorbValues (List.ofFn messages.nativeValues)
  absorbValues ((List.finRange shapes.length).flatMap fun member => List.ofFn (messages.outputs member))
  pure (point, weights, messages.nativeValues, messages.outputs,
    (deferredMember shapes).map fun _ => finalClaim - expected)

/-- Replay the gather prefix and absorb the native exit before resuming the native rounds.
The difference at the exit is the claim for the cycle gather. With no gathers Rust uses
the ordinary host instead.
`crates/binary-jolt-verifier/src/bitz/bridge/slots/stream.rs::verify_stream` -/
def runPrefix (native : NativePart oracles shape) (shapes : List MemberShape) (exit : ℕ)
    (claims : Fin (shape.claimCount + shapes.length) → F128)
    (messages : PrefixMessages shape shapes exit) :
    FS ReplayFailure (PrefixOutput shape shapes) := do
  unless 0 < shapes.length ∧ PrefixShape shape shapes exit do failWith (.check "prefix shape")
  let weights ← drawRoundPoint (shape.claimCount + shapes.length)
  let (prefixClaim, head) ← runScheduledRounds
    (degreeLeftOf (prefixDegreeSchedule shape shapes exit)) exit messages.head
    (∑ index, weights index * claims index)
  absorbMsg (.fields #[messages.exitValue])
  let (finalClaim, tail) ← runScheduledRounds (degreeLeftOf (prefixTailDegreeSchedule shape exit))
    (shape.rounds - exit) messages.tail messages.exitValue
  let point := prefixPoint exit head tail
  unless finalClaim = ∑ claim : Fin shape.claimCount,
      weights (Fin.castAdd shapes.length claim) * native.term point messages.nativeValues claim do
    failWith (.check "continued claim")
  absorbValues (List.ofFn messages.nativeValues)
  pure (point, weights, messages.nativeValues, messages.exitValue, prefixClaim - messages.exitValue)

/-- The transcript of the host with the recorded coefficients and host point. -/
def hostTranscript (messages : HostMessages shape shapes) (output : HostOutput shape shapes) :
    OracleTranscript (hostProtocolSpec shape shapes) :=
  ⟨output.2.1, Generic.Transcript.append (hostRoundsProtocolSpec shape shapes)
    (fun _ => hostTerminalProtocolSpec shape shapes)
    (scheduledTranscript (hostDegreeBound shape shapes) (degreeLeftOf (degreeSchedule shape shapes))
      (hostRounds shape shapes) messages.rounds output.1)
    ⟨messages.nativeValues, messages.outputs, ⟨⟩⟩⟩

/-- The transcript of the prefix with its native exit between the two round sequences. -/
def prefixTranscript (exit : ℕ) (messages : PrefixMessages shape shapes exit)
    (output : PrefixOutput shape shapes) : OracleTranscript (prefixProtocolSpec shape shapes exit) :=
  ⟨output.2.1, Generic.Transcript.append (prefixHeadProtocolSpec shape shapes exit)
    (fun _ => OracleProtocolSpec.message F128 fun _ =>
      FreeM.append (prefixTailProtocolSpec shape exit) fun _ =>
        OracleProtocolSpec.message (Fin shape.valueCount → F128) fun _ => OracleProtocolSpec.done)
    (scheduledTranscript (Finset.univ.sup (prefixDegreeSchedule shape shapes exit))
      (degreeLeftOf (prefixDegreeSchedule shape shapes exit)) exit messages.head
      (prefixHead exit output.1))
    ⟨messages.exitValue, Generic.Transcript.append (prefixTailProtocolSpec shape exit)
      (fun _ => OracleProtocolSpec.message (Fin shape.valueCount → F128) fun _ =>
        OracleProtocolSpec.done)
      (scheduledTranscript (nativeMaxDegree shape) (degreeLeftOf (prefixTailDegreeSchedule shape exit))
        (shape.rounds - exit) messages.tail (tailPoint (shape.rounds - exit) output.1))
      ⟨messages.nativeValues, ⟨⟩⟩⟩⟩

end BinaryJoltQed.Piop.Integer
