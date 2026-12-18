import BinaryJoltQed.Verifier.Commitment.Whir.Defs.Wire
import BinaryJoltQed.Verifier.Commitment.Whir.Spec.Shape
import BinaryJoltQed.Verifier.Stream.Defs.Cursor

/-!
# WHIR reads from the execution stream

The registered verifier reads the WHIR commitment and opening from the execution stream, at the
places the stage order fixes. The commitment is the root and the schedule's commit samples, with
no marker (`crates/binary-jolt-verifier/src/whir/verify.rs::WhirCommitment::read_stream`). The
opening has no tag, no parameter byte and no counts. The verifier reads it in transcript order
(`crates/binary-jolt-verifier/src/whir/verify/body/ordered.rs::Messages`). It reads the bridge
nonce first. Each level then has its batch nonce (after level 0), fold rounds, level message,
position nonce, opened rows and missing siblings. The closing rounds come last. In a fold or
closing round, the enabled nonce follows the round's fields inside one read. The bridge, batch
and position nonces are separate reads.

The positions decide how many rows and siblings a level reads
(`crates/binary-jolt-verifier/src/whir/verify/body/ordered.rs::Messages::hints`). The verifier
draws them from the transcript after the position nonce. These readers take them as an input, one
array per level, sorted and distinct, as `whir/verify/body.rs::Walk::positions` returns them.
See `docs/executable-layer.md` for the scope of the stream proofs.

`layout` and `commitmentLayout` list the reads in order with their sizes, as functions of the
schedule and the positions. A read carries no offset. `firstFailure` places the reads one after
another from a given absolute offset, checks them against the given bytes, and returns the first
failure. `Commitment/Whir/Stream.lean` states that the readers agree with them. For the opening,
it assumes that the positions pass the hint check (`HintsFit`).

## Main definitions

* `hintSiblings`, `HintsFit`: the hint check of one level, and the positions that pass it.
* `StreamError`, `OpeningRead`: the reader's errors and monad.
* `readCommitmentStream`, `readOpeningStream`: the two production reads.
* `MessageKind`, `Message`, `layout`, `commitmentLayout`, `Message.failure`, `firstFailure`,
  `totalLength`: the reads in order and the first failure.

## Main results

This module states no theorems.
-/

namespace BinaryJoltQed.Verifier.Whir

open Transcript

/-- The number of siblings that level `level` reads for `positions`, or `none` if the hint
check fails. The number of positions must lie in 1 through the level's capacity
(`Wire.capacity`). An exact level must open all $2^d$ positions and reads no sibling. A Johnson
level reads `siblingCount d positions` siblings, which may exceed the capacity. `siblingCount`
fails on unsorted, repeated or out-of-range positions.
`crates/binary-jolt-verifier/src/whir/verify/body/ordered.rs::Messages::hints` -/
def hintSiblings (level : Level) (positions : Array Nat) : Option Nat :=
  if positions.size = 0 ∨ Wire.capacity level < positions.size then none
  else
    match level.kind with
    | .exact => if positions.size = Wire.capacity level then some 0 else none
    | .johnson .. => siblingCount level.d positions

/-- Every level of `schedule` has positions in `positions` that pass the hint check. A missing
entry reads as no positions and fails. -/
def HintsFit (schedule : Schedule) (positions : Array (Array Nat)) : Prop :=
  ∀ i (hLevel : i < schedule.levels.size),
    (hintSiblings schedule.levels[i] (positions[i]?.getD #[])).isSome

/-- The failures of the production opening reader.
`crates/binary-jolt-verifier/src/whir/error.rs::WhirError` -/
inductive StreamError where
  /-- A read fails, with Rust's offset and decode error.
  `crates/binary-jolt-verifier/src/whir/error.rs::WhirError::Wire` -/
  | wire (error : Stream.WireError)
  /-- The positions of `level` fail the hint check (`hintSiblings`). Rust reports
  `JoinFormatMismatch`, without the level.
  `crates/binary-jolt-verifier/src/whir/error.rs::WhirError::JoinFormatMismatch` -/
  | hints (level : Nat)
  deriving DecidableEq, Repr

/-- A WHIR read from the execution stream.
`crates/binary-jolt-verifier/src/whir/verify/body/ordered.rs::Messages` -/
abbrev OpeningRead := StateT Stream.Cursor (Except StreamError)

namespace Ordered

/-- Runs a cursor read inside a WHIR read, keeping its wire error.
`crates/binary-jolt-verifier/src/whir/error.rs::WhirError::wire` -/
def wire {α : Type} (read : Stream.Read α) : OpeningRead α := fun cursor =>
  (read cursor).mapError .wire

/-- Reads one round of `slots` field elements and its nonce of difficulty `bits`. Four slots give
an affine round and two give a scalar round.
`crates/binary-jolt-verifier/src/whir/verify/body/ordered.rs::Messages::record` -/
def round (affine : Bool) (bits : Nat) : OpeningRead (Round × Option UInt32) := do
  let (values, nonce) ← wire (Stream.round (if affine then 4 else 2) bits)
  let message : Round :=
    if affine then .affine values[0]! values[1]! values[2]! values[3]!
    else .scalar values[0]! values[1]!
  pure (message, nonce)

/-- Reads a run of rounds, one per entry of `bits`.
`crates/binary-jolt-verifier/src/whir/verify/body.rs::Walk::fold_read` -/
def rounds (affine : Bool) (bits : Array Nat) :
    OpeningRead (Array Round × Array (Option UInt32)) := do
  let pairs ← bits.toList.mapM (round affine)
  pure ((pairs.map (·.1)).toArray, (pairs.map (·.2)).toArray)

/-- Reads the message after the fold rounds of level `i`. At the last level it holds the final
values and the overflow. At any other level it holds the next root, the overflow and the next
level's samples.
`crates/binary-jolt-verifier/src/whir/verify/body/ordered.rs::Messages::complete` -/
def message (schedule : Schedule) (i : Nat) (level : Level) : OpeningRead LevelMessage := do
  if i + 1 = schedule.levels.size then
    let values ← wire (Stream.fields (2 ^ schedule.res))
    let overflow ← wire (Stream.fields level.overflowLen)
    pure (.final values overflow)
  else
    let root ← wire Stream.digest
    let overflow ← wire (Stream.fields level.overflowLen)
    let samples ← wire (Stream.fields (schedule.samplesBefore (i + 1)))
    pure (.next root overflow samples)

/-- Reads level `i`, whose schedule entry is `level`, with the positions `positions`. A level
after the first starts with its batch nonce. The rows and siblings come after the hint check.
`crates/binary-jolt-verifier/src/whir/verify/body/ordered.rs::Messages::enter`,
`crates/binary-jolt-verifier/src/whir/verify/body/ordered.rs::Messages::complete`,
`crates/binary-jolt-verifier/src/whir/verify/body/ordered.rs::Messages::hints` -/
def level (schedule : Schedule) (i : Nat) (level : Level) (positions : Array Nat) :
    OpeningRead LevelProof := do
  let batchNonce ← if i = 0 then pure none else wire (Stream.nonce (schedule.batchBits i))
  let (rounds, roundNonces) ← Ordered.rounds level.isJohnson level.foldBits
  let message ← Ordered.message schedule i level
  let positionNonce ← wire (Stream.nonce level.positionBits)
  let some siblings := hintSiblings level positions | throw (.hints i)
  let rows ← wire (Stream.rows positions.size level.leafBytes)
  let digests ← wire (Stream.siblings siblings)
  pure { batchNonce, rounds, roundNonces, message, positionNonce
         leaves := { width := level.leafBytes, count := positions.size, bytes := rows.val
                     size_eq := rows.property }
         digests }

end Ordered

/-- Reads a WHIR commitment from the stream: the root, then the schedule's commit samples. The
set comes from admission.
`crates/binary-jolt-verifier/src/whir/verify.rs::WhirCommitment::read_stream` -/
def readCommitmentStream (parameters : UInt8) (schedule : Schedule) : Stream.Read Commitment :=
  fun cursor => do
    let (root, next) ← Stream.digest cursor
    let (samples, last) ← Stream.fields schedule.commitSamples next
    pure ({ parameters, root, samples }, last)

/-- Reads a WHIR opening under `schedule` from the stream, with `positions[i]` the positions of
level `i`. It records `parameters` as the proof's set.
`crates/binary-jolt-verifier/src/whir/verify.rs::WhirBits::verify_opening_stream`,
`crates/binary-jolt-verifier/src/whir/verify/body/ordered.rs::Messages::run` -/
def readOpeningStream (parameters : UInt8) (schedule : Schedule)
    (positions : Array (Array Nat)) : OpeningRead Opening := do
  let bridgeNonce ← Ordered.wire (Stream.nonce schedule.bridgeBits)
  let levels ← schedule.levels.toList.zipIdx.mapM fun (level, i) =>
    Ordered.level schedule i level (positions[i]?.getD #[])
  let (closingRounds, closingNonces) ← Ordered.rounds false schedule.closingBits
  pure { parameters, bridgeNonce, levels := levels.toArray, closingRounds, closingNonces }

/-- The kind of a WHIR read from the stream. The fixtures name the same kinds.
`crates/binary-jolt-verifier/src/whir/verify/body/ordered.rs::Messages::complete` -/
inductive MessageKind where
  /-- The bridge nonce. -/
  | bridge
  /-- The batch nonce that starts a level after the first. -/
  | batch
  /-- A fold round and its nonce. -/
  | fold
  /-- The next level's root. -/
  | root
  /-- The overflow coefficients. -/
  | overflow
  /-- The next level's sample values. -/
  | samples
  /-- The final values of the last level. -/
  | finalValues
  /-- The position nonce. -/
  | positions
  /-- The opened rows. -/
  | rows
  /-- The missing sibling digests. -/
  | siblings
  /-- A closing round and its nonce. -/
  | closing
  deriving DecidableEq, Repr

/-- One read of the stream. It takes `count` items of `width` bytes, then a nonce word when
its kind carries a nonce and `bits` is positive. -/
structure Message where
  /-- The kind of read. -/
  kind : MessageKind
  /-- The level. Closing rounds use the number of levels. -/
  level : Nat
  /-- The round within the level, 0 where the kind has no rounds. -/
  round : Nat
  /-- The number of items: fields, rows or digests. -/
  count : Nat
  /-- The bytes per item. -/
  width : Nat
  /-- The proof-of-work difficulty, 0 for a disabled site or a kind without a nonce. -/
  bits : Nat
  deriving DecidableEq, Repr

/-- The kind carries a nonce: a nonce site or a round. -/
def MessageKind.hasNonce : MessageKind → Bool
  | .bridge | .batch | .positions | .fold | .closing => true
  | .root | .overflow | .samples | .finalValues | .rows | .siblings => false

/-- The read ends in a nonce word. -/
def Message.nonce (message : Message) : Bool := message.kind.hasNonce && message.bits != 0

/-- The number of bytes of the read. -/
def Message.length (message : Message) : Nat :=
  message.count * message.width + if message.nonce then 8 else 0

/-- The reads of level `i`, whose schedule entry is `level`, with `positions` its positions.
`crates/binary-jolt-verifier/src/whir/verify/body/ordered.rs::Messages::complete` -/
def levelLayout (schedule : Schedule) (i : Nat) (level : Level) (positions : Array Nat) :
    List Message :=
  let batch := if i = 0 then [] else [⟨.batch, i, 0, 0, 0, schedule.batchBits i⟩]
  let slots := if level.isJohnson then 4 else 2
  let folds := level.foldBits.toList.zipIdx.map fun (bits, j) => ⟨.fold, i, j, slots, 16, bits⟩
  let message : List Message :=
    if i + 1 = schedule.levels.size then
      [⟨.finalValues, i, 0, 2 ^ schedule.res, 16, 0⟩, ⟨.overflow, i, 0, level.overflowLen, 16, 0⟩]
    else
      [⟨.root, i, 0, 1, 32, 0⟩, ⟨.overflow, i, 0, level.overflowLen, 16, 0⟩,
        ⟨.samples, i, 0, schedule.samplesBefore (i + 1), 16, 0⟩]
  batch ++ folds ++ message ++
    [⟨.positions, i, 0, 0, 0, level.positionBits⟩,
      ⟨.rows, i, 0, positions.size, level.leafBytes, 0⟩,
      ⟨.siblings, i, 0, (hintSiblings level positions).getD 0, 32, 0⟩]

/-- The reads of an opening under `schedule`, in stream order. A level whose positions fail the
hint check lists zero siblings. `HintsFit` excludes that case.
`crates/binary-jolt-verifier/src/whir/verify/body/ordered.rs::Messages::run` -/
def layout (schedule : Schedule) (positions : Array (Array Nat)) : List Message :=
  ⟨.bridge, 0, 0, 0, 0, schedule.bridgeBits⟩ ::
    (schedule.levels.toList.zipIdx.flatMap fun (level, i) =>
      levelLayout schedule i level (positions[i]?.getD #[])) ++
    schedule.closingBits.toList.zipIdx.map fun (bits, j) =>
      ⟨.closing, schedule.levels.size, j, 2, 16, bits⟩

/-- The reads of a commitment under `schedule`: the root, then the commit samples. Both use
level 0.
`crates/binary-jolt-verifier/src/whir/verify.rs::WhirCommitment::read_stream` -/
def commitmentLayout (schedule : Schedule) : List Message :=
  [⟨.root, 0, 0, 1, 32, 0⟩, ⟨.samples, 0, 0, schedule.commitSamples, 16, 0⟩]

/-- The total number of bytes of a list of reads. -/
def totalLength (messages : List Message) : Nat := (messages.map Message.length).sum

/-- The failure of read `message` at `start` in `bytes`, or `none` if it succeeds. The span
fails first, and then the nonce word at the end of the read.
`crates/binary-jolt-verifier/src/proof/stream.rs::Stream::span`,
`crates/binary-jolt-verifier/src/proof/stream.rs::checked_nonce` -/
def Message.failure (bytes : ByteArray) (start : Nat) (message : Message) :
    Option Stream.WireError :=
  let ending := message.kind != .bridge && message.kind != .batch &&
    message.kind != .positions && message.nonce
  match Stream.spanFailure bytes start message.length ending with
  | some failure => some failure
  | none =>
    if message.nonce then
      let nonceStart := start + message.length - 8
      Stream.nonceFailure nonceStart (readLE bytes nonceStart 8) message.bits
    else none

/-- The failure of the first read in `messages` that fails, with the reads placed one after
another from `start`, or `none` if all succeed. -/
def firstFailure (bytes : ByteArray) : Nat → List Message → Option Stream.WireError
  | _, [] => none
  | start, message :: rest =>
    match message.failure bytes start with
    | some failure => some failure
    | none => firstFailure bytes (start + message.length) rest

end BinaryJoltQed.Verifier.Whir
