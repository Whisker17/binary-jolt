import BinaryJoltQed.Verifier.Commitment.Whir.Defs.Schedule
import BinaryJoltQed.Verifier.Defs.HashSuite
import BinaryJoltQed.Verifier.Transcript.Encode

/-!
# WHIR messages and errors

This module gives the decoded messages of a WHIR commitment and opening, and the errors of the
WHIR verifier. An opening proof has an optional bridge nonce, one proof per level, and the
closing rounds with their nonces. A level proof holds the fold rounds, the message after them,
and the opened leaves with their Merkle siblings. The reader checks each eight-byte nonce
against its bound before storing it as a `UInt32` (`crates/binary-jolt-keccak/src/nonce.rs::read`).

The round messages are Sum-check round polynomials. A scalar round sends $(u_0, u_2)$: the
value at 0 and the coefficient of $X^2$ of a quadratic. The claimed sum fixes the linear
coefficient. An affine round also sends the values $(e_0, e_1)$ at 0 and 1 of a linear
correction.

## Main definitions

* `Round`, `Challenge`: fold round messages and the verifier challenges of a round.
* `Leaves`: the opened leaves of one level, as bytes.
* `LevelMessage`, `LevelProof`, `Opening`, `Commitment`: the proof messages.
* `Part`, `Error`: the WHIR verifier's errors.

## Main results

This module states no theorems.
-/

namespace BinaryJoltQed.Verifier.Whir

open Transcript

/-- The prover's message in one fold or closing round.
`crates/binary-jolt-verifier/src/whir/fold.rs::RoundRecord` -/
inductive Round where
  /-- A scalar round: the value $u_0$ at 0 and the coefficient $u_2$ of $X^2$. -/
  | scalar (u₀ u₂ : F128)
  /-- An affine round: $u_0$ and $u_2$ as in a scalar round, plus the correction values $e_0, e_1$.
    These are the values of the linear correction at 0 and 1. -/
  | affine (u₀ u₂ e₀ e₁ : F128)
  deriving DecidableEq

/-- The verifier's challenges in one fold or closing round.
`crates/binary-jolt-verifier/src/whir/fold.rs::FoldChallenges` -/
inductive Challenge where
  /-- A scalar round's challenge $a$. -/
  | scalar (a : F128)
  /-- An affine round's challenges: $a$, and $b$ that weights the correction. -/
  | affine (a b : F128)
  deriving DecidableEq

/-- The round is an affine round. -/
def Round.isAffine : Round → Bool
  | .scalar .. => false
  | .affine .. => true

/-- The challenges are an affine round's. -/
def Challenge.isAffine : Challenge → Bool
  | .scalar .. => false
  | .affine .. => true

/-- The challenge $a$, which becomes a coordinate of the final point.
`crates/binary-jolt-verifier/src/whir/fold.rs::FoldChallenges::a` -/
def Challenge.a : Challenge → F128
  | .scalar a => a
  | .affine a _ => a

/-- The challenge $b$ of an affine round, and 0 for a scalar round. With $b = 0$ the affine
formulas reduce to the scalar ones. -/
def Challenge.b : Challenge → F128
  | .scalar _ => 0
  | .affine _ b => b

/-- The challenges in draw order: `[a]` or `[a, b]`. -/
def Challenge.toList : Challenge → List F128
  | .scalar a => [a]
  | .affine a b => [a, b]

/-- The round's field elements in wire and transcript order.
`crates/binary-jolt-verifier/src/whir/fold.rs::RoundRecord::values` -/
def Round.fields : Round → Array F128
  | .scalar u₀ u₂ => #[u₀, u₂]
  | .affine u₀ u₂ e₀ e₁ => #[u₀, u₂, e₀, e₁]

/-- The opened leaves of one level, in ascending position order, as one byte string. Each leaf
is `width` bytes long.
`crates/binary-jolt-verifier/src/whir/merkle.rs::Leaves` -/
structure Leaves where
  /-- The number of bytes in one leaf. -/
  width : Nat
  /-- The number of leaves. -/
  count : Nat
  /-- The leaves, one after another. -/
  bytes : ByteArray
  /-- The bytes hold exactly `count` leaves. -/
  size_eq : bytes.size = count * width

/-- Field element `element` of leaf `leaf`: the 16 little-endian bytes at offset
`leaf * width + 16 * element`. Bytes past the end read as zero. -/
def Leaves.elem (leaves : Leaves) (leaf element : Nat) : F128 :=
  ofLE128 leaves.bytes (leaf * leaves.width + 16 * element)

/-- The message a level sends after its fold rounds. Both forms carry the overflow
coefficients, which are empty at an exact level.
`crates/binary-jolt-verifier/src/whir/wire.rs::WhirLevelMessage` -/
inductive LevelMessage where
  /-- At a level before the last: the next level's Merkle root and the overflow coefficients. It
    also carries the claimed values of the next level's out-of-domain samples. -/
  | next (root : Digest) (overflow samples : Array F128)
  /-- At the last level: the $2^{\mathrm{res}}$ coefficients of the final folded message, low
  variable first, and the overflow coefficients. -/
  | final (values overflow : Array F128)

/-- The overflow coefficients of a level message.
`crates/binary-jolt-verifier/src/whir/wire.rs::WhirLevelMessage::overflow` -/
def LevelMessage.overflow : LevelMessage → Array F128
  | .next _ overflow _ => overflow
  | .final _ overflow => overflow

/-- The proof of one level. A nonce is present exactly when its step has positive difficulty.
`crates/binary-jolt-verifier/src/whir/wire.rs::WhirLevelProof` -/
structure LevelProof where
  /-- The nonce of the batching challenge that starts the level. -/
  batchNonce : Option UInt32
  /-- The fold round messages. -/
  rounds : Array Round
  /-- The nonce of each fold round. -/
  roundNonces : Array (Option UInt32)
  /-- The message after the fold rounds. -/
  message : LevelMessage
  /-- The nonce of the position draws. -/
  positionNonce : Option UInt32
  /-- The leaves at the opened positions. -/
  leaves : Leaves
  /-- The Merkle sibling digests, from the leaves up and left to right in each layer. -/
  digests : Array Digest

instance : Inhabited LevelProof :=
  ⟨⟨none, #[], #[], .final #[] #[], none, ⟨0, 0, .empty, rfl⟩, #[]⟩⟩

/-- A decoded WHIR opening proof of a trace table.
`crates/binary-jolt-verifier/src/whir/wire.rs::WhirOpeningProof` -/
structure Opening where
  /-- The parameter set from the commitment context. -/
  parameters : UInt8
  /-- The nonce of the bridge challenge. -/
  bridgeNonce : Option UInt32
  /-- One proof per level. -/
  levels : Array LevelProof
  /-- The closing round messages. Each must be a scalar round. -/
  closingRounds : Array Round
  /-- The nonce of each closing round. -/
  closingNonces : Array (Option UInt32)

/-- A decoded WHIR commitment to a trace table.
`crates/binary-jolt-verifier/src/whir/wire.rs::WhirCommitment` -/
structure Commitment where
  /-- The identifier of the parameter set. -/
  parameters : UInt8
  /-- The Merkle root of level 0. -/
  root : Digest
  /-- The claimed values of the commit's out-of-domain samples. -/
  samples : Array F128

/-- The part of a proof or request that a size check measures.
`crates/binary-jolt-verifier/src/whir/error.rs::WhirPart` -/
inductive Part where
  /-- The number of levels, or which level sends the final message. -/
  | levels
  /-- The number or form of the round messages. -/
  | rounds
  /-- The number of nonces. -/
  | nonce
  /-- The number of overflow coefficients. -/
  | overflow
  /-- The number of out-of-domain sample values after a level. -/
  | laneValues
  /-- The number of final values. -/
  | finalValues
  /-- The leaves. -/
  | leaves
  /-- The Merkle sibling digests. -/
  | digests
  /-- The number of out-of-domain sample values in the commitment. -/
  | commitSamples
  /-- The number of column coordinates in the opening request. -/
  | columnPoint
  /-- The number of row coordinates in the opening request. -/
  | rowPoint
  /-- The number of claimed column values in the opening request. -/
  | columns
  deriving DecidableEq, Repr

/-- The rejections of the typed WHIR verifier. Indices count from 0.
`crates/binary-jolt-verifier/src/whir/error.rs::WhirError` -/
inductive Error where
  /-- The parameter set `id` is not a trace parameter set. -/
  | unsupportedParameterSet (id : UInt8)
  /-- The row exponent `logRows` lies outside 1 through 32. -/
  | unsupportedGeometry (logRows : Nat)
  /-- No schedule exists for `logRows` and parameter set `set`. -/
  | missingParameters (logRows : Nat) (set : UInt8)
  /-- The proof names a different parameter set from the commitment. -/
  | parameterSetMismatch (expected actual : UInt8)
  /-- The row exponents of two descriptions of the table differ. -/
  | geometryMismatch (expected actual : Nat)
  /-- The schedule fails its checks at `level`. -/
  | invalidSchedule (level : Nat)
  /-- The size of `part` is `actual` where the schedule needs `expected`. -/
  | shape (part : Part) (expected actual : Nat)
  /-- A nonce is present where its difficulty is 0, absent where it is positive, or too large. -/
  | nonceShape (site : Site)
  /-- At `level`, the count of `part` is `actual` where the Merkle check needs `expected`. -/
  | countMismatch (level : Nat) (part : Part) (expected actual : Nat)
  /-- The Merkle check of `level` fails. Its positions may be empty, out of range, repeated or
  unsorted. Otherwise its opened leaves do not climb to the level's root. -/
  | merkleAuthentication (level : Nat)
  /-- At the last level, the folded leaf at `position` differs from the final codeword. -/
  | finalCodeMismatch (position : Nat)
  /-- The final claim differs from the value the closing identity predicts. -/
  | closingIdentityMismatch
  deriving DecidableEq, Repr

end BinaryJoltQed.Verifier.Whir
