import BinaryJoltQed.Verifier.Decode
import BinaryJoltQed.Verifier.Defs.HashSuite

/-!
# The proof stream cursor

The epoch-5 verifier reads the proof body in execution order through one cursor
(`crates/binary-jolt-verifier/src/proof/stream.rs::Stream`). The cursor holds the proof bytes
and the absolute offset of the next byte. Every read takes a whole number of eight-byte words,
and a failed read reports Rust's `BinaryJoltVerifierError::Wire`: the absolute offset and the
decode error (`crates/binary-jolt-verifier/src/error.rs::BinaryJoltVerifierError`).

A read of `length` bytes from offset `at` fails in this order (`Stream::span`).

1. `length` is not a multiple of 8, or `at + length` is at least $2^{64}$: `Length` at `at`.
2. Fewer than `length` bytes remain: `Truncated`. A read that ends in a nonce reports the start
   of the nonce if every byte before the nonce is present, and `at` otherwise.

A positive proof-of-work site takes one little-endian `u64` word. The word must be below
$2^{\mathrm{bits}+7}$ and below $2^{32}$, else the read fails with `ProofShape` at the word's
offset (`checked_nonce`). A site of difficulty 0 takes no bytes. Rust's `GrindBits` admits
difficulties 1 through 25. Callers pass schedule difficulties, which are at most 20.

The cursor models the native target. Rust's `zkvm` target reads the same bytes as eight-byte
words and reports the same errors only when the input starts at an eight-byte-aligned address.
On an unaligned input `Stream::new` leaves the word body empty
(`crates/binary-jolt-verifier/src/proof/stream.rs::Stream::new`). A read still checks its width
and length first and can fail with `Length`. Every positive-length read that passes those checks
then fails with `Truncated`.

## Main definitions

* `WireError`, `Cursor`, `Read`: the error, the state and the reader monad.
* `span`, `word`, `nonce`, `fields`, `digest`, `round`, `rows`, `siblings`, `finish`: the reads
  of `Stream`.
* `spanFailure`, `nonceFailure`: the first failure of a read, as a function of the bytes.

## Main results

This module states no theorems.
-/

namespace BinaryJoltQed.Verifier.Stream

open Transcript Decode

/-- Rust's `usize` range on the 64-bit verifier. A length or an end offset at or above this
bound fails with `Length`. -/
def usizeBound : Nat := 2 ^ 64

/-- A failed read: the absolute offset and the decode error.
`crates/binary-jolt-verifier/src/error.rs::BinaryJoltVerifierError::Wire` -/
structure WireError where
  /-- The absolute offset Rust reports. -/
  offset : Nat
  /-- The decode error, one of `truncated`, `length`, `proofShape` and `trailingBytes`. -/
  cause : DecodeError
  deriving DecidableEq, Repr

/-- The proof bytes and the absolute offset of the next byte. Offsets count from the first
proof byte, and the offset indexes `bytes` directly.
`crates/binary-jolt-verifier/src/proof/stream.rs::Stream` -/
structure Cursor where
  /-- The whole proof. -/
  bytes : ByteArray
  /-- The offset of the next byte to read. -/
  offset : Nat

/-- A read from the stream: it advances the cursor or fails with Rust's wire error.
`crates/binary-jolt-verifier/src/proof/stream.rs::Stream` -/
abbrev Read := StateT Cursor (Except WireError)

/-- The failure of a read of `length` bytes at `start` from `bytes`, or `none` if it fits. A
read that ends in a nonce (`nonce`) reports a truncated nonce at the nonce's start.
`crates/binary-jolt-verifier/src/proof/stream.rs::Stream::span` -/
def spanFailure (bytes : ByteArray) (start length : Nat) (nonce : Bool) : Option WireError :=
  if length % 8 ≠ 0 ∨ usizeBound ≤ start + length then some ⟨start, .length⟩
  else if bytes.size < start + length then
    some ⟨if nonce ∧ start + length - 8 ≤ bytes.size then start + length - 8 else start,
      .truncated⟩
  else none

/-- The bound $2^{\mathrm{bits}+7}$ on a nonce of difficulty `bits`.
`crates/binary-jolt-keccak/src/nonce.rs::GrindBits::nonce_bound` -/
def nonceBound (bits : Nat) : Nat := 2 ^ (bits + 7)

/-- The failure of the nonce word `word` at `start` for difficulty `bits`. It is `none` when
the word is below the bound and fits in 32 bits.
`crates/binary-jolt-verifier/src/proof/stream.rs::checked_nonce` -/
def nonceFailure (start word bits : Nat) : Option WireError :=
  if nonceBound bits ≤ word ∨ 2 ^ 32 ≤ word then some ⟨start, .proofShape⟩ else none

/-- Moves past `length` bytes and returns their start, or fails as `spanFailure` says.
`crates/binary-jolt-verifier/src/proof/stream.rs::Stream::span` -/
def span (length : Nat) (nonce : Bool) : Read Nat := fun cursor =>
  match spanFailure cursor.bytes cursor.offset length nonce with
  | some failure => .error failure
  | none => .ok (cursor.offset, { cursor with offset := cursor.offset + length })

/-- The `count` bytes of `bytes` from `start`. Bytes past the end read as zero. -/
def slice (bytes : ByteArray) (start count : Nat) : ByteArray :=
  ⟨(Array.range count).map fun i => bytes[start + i]!⟩

/-- Reads one little-endian `u64`.
`crates/binary-jolt-verifier/src/proof/stream.rs::Stream::word` -/
def word : Read Nat := do
  let start ← span 8 false
  return readLE (← get).bytes start 8

/-- Reads the nonce of a site of difficulty `bits`. Difficulty 0 takes no bytes and gives
`none`.
`crates/binary-jolt-verifier/src/proof/stream.rs::Stream::nonce` -/
def nonce (bits : Nat) : Read (Option UInt32) := fun cursor =>
  if bits = 0 then .ok (none, cursor)
  else do
    let (value, next) ← word cursor
    match nonceFailure cursor.offset value bits with
    | some failure => .error failure
    | none => .ok (some value.toUInt32, next)

/-- The `count` field elements of 16 little-endian bytes each from `start`. -/
def fieldsAt (bytes : ByteArray) (start count : Nat) : Array F128 :=
  (Array.range count).map fun j => ofLE128 bytes (start + 16 * j)

/-- Reads `count` field elements.
`crates/binary-jolt-verifier/src/proof/stream.rs::Stream::vector` -/
def fields (count : Nat) : Read (Array F128) := fun cursor =>
  if usizeBound ≤ 16 * count then .error ⟨cursor.offset, .length⟩
  else do
    let (start, next) ← span (16 * count) false cursor
    pure (fieldsAt cursor.bytes start count, next)

/-- Reads a 32-byte digest.
`crates/binary-jolt-verifier/src/proof/stream.rs::Stream::digest` -/
def digest : Read Digest := fun cursor => do
  let (start, next) ← span 32 false cursor
  pure (Vector.ofFn fun i : Fin 32 => cursor.bytes[start + i.val]!, next)

/-- The number of bytes of a round of `count` field elements whose nonce has difficulty
`bits`. -/
def roundLength (count bits : Nat) : Nat := 16 * count + if bits = 0 then 0 else 8

/-- Reads one round: `count` field elements, then the nonce of difficulty `bits`. One span
covers both. A truncated round reports its start, but a truncated nonce after complete fields
reports the nonce's start.
`crates/binary-jolt-verifier/src/proof/stream.rs::Stream::round` -/
def round (count bits : Nat) : Read (Array F128 × Option UInt32) := fun cursor =>
  if usizeBound ≤ 16 * count then .error ⟨cursor.offset, .length⟩
  else do
    let (start, next) ← span (roundLength count bits) (bits ≠ 0) cursor
    let values := fieldsAt cursor.bytes start count
    if bits = 0 then pure ((values, none), next)
    else
      let nonceStart := start + 16 * count
      match nonceFailure nonceStart (readLE cursor.bytes nonceStart 8) bits with
      | some failure => .error failure
      | none => pure ((values, some (readLE cursor.bytes nonceStart 8).toUInt32), next)

/-- Reads `count` rows of `width` bytes each. The width must be a positive multiple of 8, and
the total must be below $2^{64}$.
`crates/binary-jolt-verifier/src/proof/stream.rs::Stream::rows` -/
def rows (count width : Nat) : Read {rows : ByteArray // rows.size = count * width} :=
  fun cursor =>
    if width = 0 ∨ width % 8 ≠ 0 ∨ usizeBound ≤ count * width then
      .error ⟨cursor.offset, .length⟩
    else do
      let (start, next) ← span (count * width) false cursor
      pure (⟨slice cursor.bytes start (count * width), (Array.size_map ..).trans Array.size_range⟩, next)

/-- Reads `count` sibling digests of 32 bytes each.
`crates/binary-jolt-verifier/src/proof/stream.rs::Stream::siblings` -/
def siblings (count : Nat) : Read (Array Digest) := fun cursor =>
  if usizeBound ≤ 32 * count then .error ⟨cursor.offset, .length⟩
  else do
    let (start, next) ← span (32 * count) false cursor
    pure (Array.ofFn fun j : Fin count =>
      Vector.ofFn fun i : Fin 32 => cursor.bytes[start + 32 * j.val + i.val]!, next)

/-- Succeeds when no byte remains, and fails with `TrailingBytes` at the cursor otherwise.
`crates/binary-jolt-verifier/src/proof/stream.rs::Stream::finish` -/
def finish : Read Unit := fun cursor =>
  if cursor.bytes.size ≤ cursor.offset then .ok ((), cursor)
  else .error ⟨cursor.offset, .trailingBytes⟩

end BinaryJoltQed.Verifier.Stream
