import BinaryJoltQed.Verifier.Commitment.Whir.Defs.Messages
import VCVio.Algorithms.Keccak

/-!
# Range hashing and the Merkle hash kernels

The WHIR verifier hashes each opened leaf where it lies in the leaf bytes, without copying it.
This module gives that range hash for both hash suites, and the leaf and node hashes built on
it. SHA3-256 and Keccak-256 share the Keccak-f[1600] sponge with a rate of 136 bytes, or 17
lanes of 64 bits. They differ only in the pad byte that follows the message. The range hash
loads the message one little-endian lane at a time, as Rust does
(`crates/binary-jolt-verifier/src/whir/merkle.rs::hash_leaf_in`). It permutes with VCVio's
`f1600`.

## Main definitions

* `HashSuite.domainPad`: the pad byte of each suite.
* `leLane`, `xorLane`, `xorLanes`, `absorbRange`: the sponge absorb of a byte range.
* `HashSuite.digestRange`: the digest of a byte range, read in place.
* `Whir.hashLeaf`, `Whir.hashNode`: the digests of a Merkle leaf and of a Merkle node.

## Main results

This module states no theorems. `Commitment/Whir/Hash.lean` proves that the range hash equals
the reference digest of `Verifier/HashSuite.lean`.
-/

namespace BinaryJoltQed.Verifier

open VCVio.Algorithms.Keccak

/-- The pad byte a suite absorbs after the message: `0x06` for SHA3-256 and `0x01` for
Keccak-256.
`crates/binary-jolt-verifier/src/hash_suite.rs::HashSuite::domain_pad` -/
def HashSuite.domainPad : HashSuite → UInt8
  | .sha3 => 0x06
  | .keccak => 0x01

/-- The little-endian 64-bit lane of the `count` bytes of `bytes` from `offset`, for
`count ≤ 8`. The missing high bytes of a short lane are zero. A byte past the end of `bytes`
reads as zero. The range hash reads no such byte when its range lies inside `bytes`.
`crates/binary-jolt-verifier/src/sponge.rs::le_lane` -/
def leLane (bytes : ByteArray) (offset count : Nat) : UInt64 :=
  (List.range count).foldl
    (fun lane i => lane ||| (bytes[offset + i]!).toUInt64 <<< (8 * i).toUInt64) 0

/-- The sponge state with `word` XORed into lane `lane`. -/
def xorLane (state : Array UInt64) (lane : Nat) (word : UInt64) : Array UInt64 :=
  state.modify lane (· ^^^ word)

/-- The sponge state with the `lanes` full lanes of `bytes` from `offset` XORed into its first
`lanes` lanes, without a permutation. -/
def xorLanes (state : Array UInt64) (bytes : ByteArray) (offset lanes : Nat) : Array UInt64 :=
  (List.range lanes).foldl
    (fun state lane => xorLane state lane (leLane bytes (offset + 8 * lane) 8)) state

/-- The sponge state after absorbing the `length` bytes of `bytes` from `offset` with the pad
byte `pad`, from the zero state. Each full 136-byte block is XORed in and permuted. The final
block holds the remaining bytes, then `pad`, then the final pad bit 63 of lane 16. The final
block is permuted too. A message of 136 bytes therefore takes two permutations.
`crates/binary-jolt-verifier/src/whir/merkle.rs::hash_leaf_in` -/
def absorbRange (pad : UInt8) (bytes : ByteArray) (offset length : Nat) : Array UInt64 :=
  let blocks := length / 136
  let full := (List.range blocks).foldl
    (fun state block => f1600 (xorLanes state bytes (offset + 136 * block) 17))
    (Array.replicate 25 0)
  let tail := offset + 136 * blocks
  let words := length % 136 / 8
  let rest := length % 8
  let state := xorLanes full bytes tail words
  let state := xorLane state words
    (leLane bytes (tail + 8 * words) rest ^^^ pad.toUInt64 <<< (8 * rest).toUInt64)
  f1600 (xorLane state 16 ((1 : UInt64) <<< 63))

/-- The digest of the `length` bytes of `bytes` from `offset` under `suite`. The hash reads the
bytes in place. It agrees with `HashSuite.digest` of the extracted bytes when the range lies
inside `bytes` (`HashSuite.digestRange_eq`). The digest is the first 32 bytes of the final
state, little-endian in each lane. Each index `i / 8` is below 4, inside the 25 lanes that
`f1600` returns.
`crates/binary-jolt-verifier/src/whir/merkle.rs::hash_leaf_in`,
`crates/binary-jolt-verifier/src/hash_suite.rs::HashSuite::digest` -/
def HashSuite.digestRange (suite : HashSuite) (bytes : ByteArray) (offset length : Nat) :
    Digest :=
  let state := absorbRange suite.domainPad bytes offset length
  Vector.ofFn fun i : Fin 32 => (state[i.val / 8]! >>> (8 * (i.val % 8)).toUInt64).toUInt8

namespace Whir

/-- The digest of leaf `leaf` of `leaves` under `suite`: the hash of its `width` bytes, read in
place. It equals `leafSpec` whenever `leaf < leaves.count` (`hashLeaf_eq`).
`crates/binary-jolt-verifier/src/whir/merkle.rs::hash_aligned_words` -/
def hashLeaf (suite : HashSuite) (leaves : Leaves) (leaf : Nat) : Digest :=
  suite.digestRange leaves.bytes (leaf * leaves.width) leaves.width

/-- The digest of the Merkle node with children `left` and `right` under `suite`: the hash of
the 64 bytes of `left` followed by `right`.
`crates/binary-jolt-verifier/src/whir/merkle.rs::hash_node` -/
def hashNode (suite : HashSuite) (left right : Digest) : Digest :=
  suite.digestRange (⟨left.toArray⟩ ++ ⟨right.toArray⟩) 0 64

end Whir

end BinaryJoltQed.Verifier
