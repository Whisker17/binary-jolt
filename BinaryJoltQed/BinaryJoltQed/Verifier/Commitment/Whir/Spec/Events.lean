import BinaryJoltQed.Verifier.Commitment.Whir.Defs.Draws
import BinaryJoltQed.Verifier.Transcript.Program

/-!
# WHIR transcript events

The verifier uses the Fiat–Shamir transcript in three kinds of events. It absorbs a message,
checks a proof-of-work nonce, or draws field elements. This module lists the
events of a WHIR commitment and opening in order. It also relates an event list to the transcript
states it passes through. Finally, it records the events a transcript program performs.

The execution stream interleaves reads and transcript events. The verifier reads each
round and its nonce together. After the position draws it reads and authenticates the
leaves and sibling digests without touching the transcript. Only then can it enter the
next level or start the closing rounds.
`crates/binary-jolt-verifier/src/whir/verify/body/ordered.rs::Messages::record`,
`crates/binary-jolt-verifier/src/whir/verify/body/ordered.rs::Messages::enter`,
`crates/binary-jolt-verifier/src/whir/verify/body/ordered.rs::Messages::complete`,
`crates/binary-jolt-verifier/src/whir/verify/body/ordered.rs::Messages::hints`,
`crates/binary-jolt-verifier/src/whir/verify/body/ordered.rs::Messages::run`

Each nonempty block of field elements is one absorb. An empty block has no event. Each drawn
field element is a separate draw. A proof-of-work step of difficulty 0 has no event.

## Main definitions

* `Event`, `Follows`: transcript events, and the states an event list passes through.
* `observed`: the events a transcript program performs, including a rejected nonce.
* `fieldsEvent`, `grindEvent`, `drawEvents`: the events of one step.
* `commitEvents`, `roundEvents`, `levelEvents`, `openingEvents`: the events of each phase.
* `active`, `Opening.nonceAt`: the proof-of-work events, and the nonce at a step.

## Main results

This module states no theorems.
-/

namespace BinaryJoltQed.Verifier.Whir

open Transcript

/-- One interaction with the transcript. -/
inductive Event where
  /-- Absorb the message `message`. -/
  | absorb (message : Msg)
  /-- Check `nonce` against a proof-of-work difficulty of `bits` bits. -/
  | grind (bits : Nat) (nonce : UInt64)
  /-- Draw the field elements `values`, all in one squeeze. -/
  | draw (values : List F128)

/-- Running the events `events` from the duplex state `start` succeeds and ends in `finish`.
A proof-of-work event must have positive difficulty and pass its check. -/
inductive Follows : Duplex → List Event → Duplex → Prop
  /-- No events leave the state unchanged. -/
  | nil {state} : Follows state [] state
  /-- Absorb the encoded message, then run the rest. -/
  | absorb {start message events finish}
      (hRest : Follows (start.absorb message.encode) events finish) :
      Follows start (.absorb message :: events) finish
  /-- Pass a proof-of-work check of positive difficulty, then run the rest. -/
  | grind {start bits nonce next events finish}
      (hPositive : 0 < bits)
      (hCheck : grindDuplex bits (some nonce) start = .ok next)
      (hRest : Follows next events finish) :
      Follows start (.grind bits nonce :: events) finish
  /-- Draw `values` in one squeeze, then run the rest. -/
  | draw {start count} {values : Vector F128 count} {next events finish}
      (hDraw : drawDuplex count start = .ok (values, next))
      (hRest : Follows next events finish) :
      Follows start (.draw values.toList :: events) finish

/-- The events the transcript program `program` performs from the duplex state `state`. The list
stops when the program returns, fails or meets a transcript error. A nonce that fails its
proof-of-work check is still listed, because the verifier attempted that check. A nonce of the wrong
shape is not. -/
def observed {ε α : Type} : FS ε α → Duplex → List Event
  | .pure _, _ => []
  | .fail _, _ => []
  | .absorb message continuation, state =>
    .absorb message :: observed continuation (state.absorb message.encode)
  | .draw count continuation, state =>
    match drawDuplex count state with
    | .error _ => []
    | .ok (values, next) => .draw values.toList :: observed (continuation values) next
  | .grind bits nonce continuation, state =>
    let attempted := nonce.toList.map (Event.grind bits)
    match grindDuplex bits nonce state with
    | .error .grindRejected => attempted
    | .error _ => []
    | .ok next => attempted ++ observed continuation next

/-- The absorb of a block of field elements, or no event for an empty block. -/
def fieldsEvent (values : Array F128) : List Event :=
  if values.isEmpty then [] else [.absorb (.fields values)]

/-- The proof-of-work event of a step of difficulty `bits`, or no event at difficulty 0. A
shaped proof has a nonce exactly when `bits` is positive. A missing nonce reads as 0 here. -/
def grindEvent (bits : Nat) (nonce : Option UInt32) : List Event :=
  if bits = 0 then [] else [.grind bits (nonce.getD 0).toUInt64]

/-- One draw event per field element of `values`. -/
def drawEvents (values : List F128) : List Event := values.map fun value => .draw [value]

/-- The events of the commit phase: absorb the root, draw each sample point, then absorb the
sample values.
`crates/binary-jolt-verifier/src/whir/verify.rs::commit_with_context` -/
def commitEvents (commitment : Commitment) (samplePoints : Array F128) : List Event :=
  .absorb (.digest commitment.root) :: drawEvents samplePoints.toList ++
    fieldsEvent commitment.samples

/-- The events of the rounds `rounds`. Each round absorbs its message, checks its nonce against its
difficulty, and draws its challenges. Round $j$ reads `difficulties[j]!` and `nonces[j]!`. A valid
schedule gives the difficulties one entry per round, and a shaped proof does the same for the
nonces. A missing difficulty reads as 0, and then the round has no proof-of-work event. A missing
nonce at positive difficulty reads as nonce 0 in the proof-of-work event.
`crates/binary-jolt-verifier/src/whir/verify/body.rs::Walk::round` -/
def roundEvents (difficulties : Array Nat) (rounds : Array Round) (nonces : Array (Option UInt32))
    (challenges : Array Challenge) : List Event :=
  (List.range rounds.size).flatMap fun j =>
    fieldsEvent ((rounds[j]?.map Round.fields).getD #[]) ++
      grindEvent difficulties[j]! nonces[j]! ++
      drawEvents ((challenges[j]?.map Challenge.toList).getD [])

/-- The events of level `i`, in order for shaped inputs. Each proof-of-work event appears only
at positive difficulty. A level after the first starts with the batching proof of work and the
batching challenges. Level 0 has neither. The fold rounds and the message after them follow. A
Johnson level then ends with the position proof of work and the position draws. An exact level
draws no positions and ends after its message. Before the last level the message is the next
root, the overflow, the next sample points and the sample values. At the last level it is the
final values and the overflow. The level is `schedule.levels[i]!`, and callers pass `i` below
the number of levels. Past the end the default is an exact level with no rounds.
`crates/binary-jolt-verifier/src/whir/verify/body.rs::Walk` -/
def levelEvents (schedule : Schedule) (i : Nat) (proof : LevelProof) (draws : LevelDraws) :
    List Event :=
  let level := schedule.levels[i]!
  let seeds := match draws.seeds with
    | none => []
    | some (lambda, gamma) => lambda :: gamma.toList
  let message := match proof.message with
    | .next root overflow samples =>
      .absorb (.digest root) :: fieldsEvent overflow ++ drawEvents draws.points.toList ++
        fieldsEvent samples
    | .final values overflow => fieldsEvent values ++ fieldsEvent overflow
  grindEvent (schedule.batchBits i) proof.batchNonce ++
    drawEvents seeds ++
    roundEvents level.foldBits proof.rounds proof.roundNonces draws.rounds ++
    message ++
    grindEvent level.positionBits proof.positionNonce ++
    drawEvents draws.words.toList

/-- The verifier starts an opening with the bridge proof of work and draws the bridge
challenge $\alpha$. Then come the challenge $\gamma_0$ when the draws hold one, each level and the
closing rounds. Under `Draws.Shaped`, $\gamma_0$ is present exactly when there are commit samples.
Level $i$ reads `proof.levels[i]!` and `draws.levels[i]!`. The shape checks give both arrays one
entry per level. Past the end the default is an empty level proof or empty level draws.
`crates/binary-jolt-verifier/src/whir/verify.rs::WhirBits::opening_body` -/
def openingEvents (schedule : Schedule) (proof : Opening) (draws : Draws) : List Event :=
  grindEvent schedule.bridgeBits proof.bridgeNonce ++
    drawEvents [draws.alpha] ++
    drawEvents draws.gamma₀.toList ++
    (List.range schedule.levels.size).flatMap
      (fun i => levelEvents schedule i proof.levels[i]! draws.levels[i]!) ++
    roundEvents schedule.closingBits proof.closingRounds proof.closingNonces
      (draws.closing.map .scalar)

/-- The proof-of-work events of `events`, each as its difficulty and nonce, in order. -/
def active (events : List Event) : List (Nat × UInt64) :=
  events.filterMap fun event =>
    match event with
    | .grind bits nonce => some (bits, nonce)
    | _ => none

/-- The nonce the proof gives for the proof-of-work step at `site`. Each branch reads only some
indices. The bridge branch ignores both, and the closing branch ignores the level. The batch and
position branches ignore the round. Take a valid schedule and a proof of its shape. Then every
site that `Schedule.grindSites` lists reads in range. Validity is needed because
`Level.validAt` gives each level one fold difficulty per round, matching the proof's round
nonces. A level past the end reads the default level proof, which has no
nonces. A round past the end reads no nonce. -/
def Opening.nonceAt (proof : Opening) (site : Site) : Option UInt32 :=
  match site.phase with
  | .bridge => proof.bridgeNonce
  | .batch => proof.levels[site.level]!.batchNonce
  | .positions => proof.levels[site.level]!.positionNonce
  | .closing => proof.closingNonces[site.round]!
  | .fold => proof.levels[site.level]!.roundNonces[site.round]!

end BinaryJoltQed.Verifier.Whir
