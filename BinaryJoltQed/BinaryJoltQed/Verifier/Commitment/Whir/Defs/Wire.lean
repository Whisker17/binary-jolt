import BinaryJoltQed.Verifier.Commitment.Whir.Defs.Lookup
import BinaryJoltQed.Verifier.Commitment.Whir.Defs.Messages
import BinaryJoltQed.Verifier.Stream.Defs.Cursor

/-!
# WHIR standalone codecs

This module reads and writes the standalone bytes of a WHIR commitment and a WHIR opening. Paths
are under `crates/binary-jolt-verifier/src/whir/` unless they say otherwise. The registered
verifier does not use these codecs. It reads a markerless commitment and an uncounted opening
from the execution stream (`Commitment/Whir/Defs/Stream.lean`). The standalone opening and the
stream opening share one writer, `writeBody`, which writes the two counts of each level only in
the standalone form (`wire.rs::WhirOpeningProof::write_body`).

A commitment is an optional parameter prefix `ff set`, the 32-byte root and 16 bytes per commit
sample. Set 1 has no prefix. The reader first compares the length with set 1's length
(`wire.rs::WhirCommitment::parameter_prefix`). A bare root that starts with `ff` therefore reads
as set 1.

An opening has no parameter byte. The schedule fixes the sizes of the rounds and messages, the
nonce difficulties and the bounds on the leaf and digest counts. Each enabled nonce takes one
little-endian eight-byte word below $2^{\mathrm{bits}+7}$
(`crates/binary-jolt-keccak/src/nonce.rs::read`). The counts in the bytes then fix the remaining
spans. The reader makes two passes, as Rust does. The first
pass reads the bridge nonce (`wire.rs::WhirOpeningSpan::read_prefix`). It then checks every
further span and count without building values (`wire.rs::WhirOpeningProof::scan_body`). The
section must end exactly where the scan ends (`wire.rs::WhirOpeningProof::first_pass`). The
parse then reads the same spans into an `Opening` (`wire.rs::WhirOpeningProof::decode`).

Rust's opening reader returns `None` on every malformed section, and the fixtures record that as
`ProofDecodeError::Scheme`. The Lean reader `Wire.decode` returns a `WireError` instead. Its
constructors name the scan check that failed, with the phase, level and round of `WhirError`.
`decodeOpening` forgets the error, which gives Rust's `Option` result.

The commitment reader accepts only parameter sets 1 through 6, the sets with the trace role.
Rust's standalone commitment reader also decodes an auxiliary set whose schedule exists at the
geometry, such as `ff 07` and a root at `log_rows = 1` (two rows). Rust checks the trace role in
`params.rs::ParameterSet::trace`.

## Main definitions

* `WireSpan`, `WireError`: the byte spans of an opening and the grammar failures of its reader.
* `Wire.scan`, `Wire.firstPass`: the first pass over an opening section.
* `Wire.parse`, `Wire.decode`, `decodeOpening`, `readOpening`: the typed values of an opening.
* `writeBody`, `writeOpening`: the bytes of an opening under a schedule, with or without counts.
* `writeCommitment`, `parameterPrefix`, `readCommitment`: the commitment codec.

## Main results

This module states no theorems. `Commitment/Whir/Wire.lean` states that each reader inverts its
writer on the bytes it accepts and characterizes the reader's failures.
-/

namespace BinaryJoltQed.Verifier.Whir

open Transcript Decode

/-- A byte span of an opening section that the reader can find cut short. -/
inductive WireSpan where
  /-- The field elements of a fold or closing round, at the round's proof-of-work site. -/
  | round (site : Site)
  /-- The message after the fold rounds of `level`. It holds the next root, the overflow and the
  sample values, or the final values and the overflow. -/
  | message (level : Nat)
  /-- The four-byte leaf count of `level`. -/
  | leafCount (level : Nat)
  /-- The opened leaves of `level`. -/
  | leaves (level : Nat)
  /-- The four-byte digest count of `level`. -/
  | digestCount (level : Nat)
  /-- The Merkle sibling digests of `level`. -/
  | digests (level : Nat)
  deriving DecidableEq, Repr

/-- The grammar failures of the opening reader. Each constructor names one check of Rust's first
pass, which returns `None` for each of them. The bridge nonce is read in
`crates/binary-jolt-verifier/src/whir/wire.rs::WhirOpeningSpan::read_prefix`, the levels and
closing rounds in `crates/binary-jolt-verifier/src/whir/wire.rs::WhirOpeningProof::scan_body`.
Trailing bytes fail in `crates/binary-jolt-verifier/src/whir/wire.rs::WhirOpeningProof::first_pass`.
-/
inductive WireError where
  /-- The section ends inside `span`. -/
  | truncated (span : WireSpan)
  /-- The nonce at an enabled `site` fails to read. The `cause` is `truncated` when fewer than
  eight bytes remain, and `proofShape` when the word is at or above the site's bound.
  `crates/binary-jolt-verifier/src/native_nonce.rs::read_checked` -/
  | nonce (site : Site) (cause : DecodeError)
  /-- The leaf count `count` of `level` is outside the grammar. An exact level needs $2^d$
  leaves, and a Johnson level needs 1 through $\min(Q, 2^d)$. -/
  | leafCount (level count : Nat)
  /-- The digest count `count` of `level` is outside the grammar. An exact level needs none, and
  a Johnson level allows at most $d$ per leaf. -/
  | digestCount (level count : Nat)
  /-- The scan ends at byte `consumed` of a section of `size` bytes. -/
  | trailing (consumed size : Nat)
  deriving DecidableEq, Repr

/-- A reader over an opening section: the state is the offset of the next byte. -/
abbrev WireRead := StateT Nat (Except WireError)

namespace Wire

/-- Moves past `length` bytes, failing with `truncated span` if fewer remain.
`crates/binary-jolt-verifier/src/whir/wire.rs::Reader::take` -/
def skip (bytes : ByteArray) (span : WireSpan) (length : Nat) : WireRead Unit := fun offset =>
  if offset + length ≤ bytes.size then .ok ((), offset + length)
  else .error (.truncated span)

/-- Reads a little-endian `u32` count.
`crates/binary-jolt-verifier/src/whir/wire.rs::Reader::count` -/
def count (bytes : ByteArray) (span : WireSpan) : WireRead Nat := fun offset =>
  if offset + 4 ≤ bytes.size then .ok (readLE bytes offset 4, offset + 4)
  else .error (.truncated span)

/-- Reads the nonce of the proof-of-work site `site` of difficulty `bits`. A disabled site, of
difficulty 0, takes no bytes and gives `none`. An enabled site takes one little-endian `u64`
below $2^{\mathrm{bits}+7}$ and $2^{32}$ (`Stream.nonceFailure`). Valid schedules keep every
difficulty at most 20.
`crates/binary-jolt-verifier/src/whir/wire.rs::Reader::optional_nonce`,
`crates/binary-jolt-keccak/src/nonce.rs::read` -/
def nonce (bytes : ByteArray) (site : Site) (bits : Nat) : WireRead (Option UInt32) :=
  fun offset =>
    if bits = 0 then .ok (none, offset)
    else if bytes.size < offset + 8 then .error (.nonce site .truncated)
    else
      let value := readLE bytes offset 8
      match Stream.nonceFailure offset value bits with
      | some _ => .error (.nonce site .proofShape)
      | none => .ok (some value.toUInt32, offset + 8)

/-- Reads `length` field elements of 16 little-endian bytes each.
`crates/binary-jolt-verifier/src/whir/wire.rs::Reader::elements` -/
def fields (bytes : ByteArray) (span : WireSpan) (length : Nat) : WireRead (Array F128) :=
  fun offset =>
    if offset + 16 * length ≤ bytes.size then
      .ok ((Array.range length).map fun j => ofLE128 bytes (offset + 16 * j), offset + 16 * length)
    else .error (.truncated span)

/-- Reads a 32-byte digest.
`crates/binary-jolt-verifier/src/whir/wire.rs::Reader::digest` -/
def digest (bytes : ByteArray) (span : WireSpan) : WireRead Digest := fun offset =>
  if hFits : offset + 32 ≤ bytes.size then
    .ok (Vector.ofFn fun i : Fin 32 => bytes[offset + i.val]'(by omega), offset + 32)
  else .error (.truncated span)

/-- Reads `length` digests of 32 bytes each, as the Merkle siblings of `level`.
`crates/binary-jolt-verifier/src/whir/wire.rs::WhirOpeningProof::decode` -/
def digests (bytes : ByteArray) (level length : Nat) : WireRead (Array Digest) := fun offset =>
  if hFits : offset + 32 * length ≤ bytes.size then
    .ok (Array.ofFn fun j : Fin length =>
        Vector.ofFn fun i : Fin 32 => bytes[offset + 32 * j.val + i.val]'(by omega),
      offset + 32 * length)
  else .error (.truncated (.digests level))

/-- Reads `count` leaves of `width` bytes each, as the opened leaves of `level`. The result keeps
`width` even when `count` is 0.
`crates/binary-jolt-verifier/src/whir/wire.rs::WhirOpeningProof::decode` -/
def leaves (bytes : ByteArray) (level width count : Nat) : WireRead Leaves := fun offset =>
  if hFits : offset + count * width ≤ bytes.size then
    .ok ({ width, count
           bytes := bytes.extract offset (offset + count * width)
           size_eq := by rw [ByteArray.size_extract]; omega },
      offset + count * width)
  else .error (.truncated (.leaves level))

/-- Reads one round message at `site`: four field elements in an affine round, two in a scalar
one.
`crates/binary-jolt-verifier/src/whir/wire.rs::Reader::record` -/
def round (bytes : ByteArray) (site : Site) (affine : Bool) : WireRead Round := fun offset =>
  let element (j : Nat) := ofLE128 bytes (offset + 16 * j)
  let length := if affine then 64 else 32
  if offset + length ≤ bytes.size then
    let message : Round :=
      if affine then .affine (element 0) (element 1) (element 2) (element 3)
      else .scalar (element 0) (element 1)
    .ok (message, offset + length)
  else .error (.truncated (.round site))

/-- The number of bytes in the message after the fold rounds of level `i`. The last level sends
$2^{\mathrm{res}}$ final values and the overflow. An earlier level sends the next root, the
overflow and the next level's sample values.
`crates/binary-jolt-verifier/src/whir/wire.rs::WhirOpeningProof::fixed_message_bytes` -/
def messageBytes (schedule : Schedule) (i : Nat) (level : Level) : Nat :=
  if i + 1 = schedule.levels.size then 16 * 2 ^ schedule.res + 16 * level.overflowLen
  else 32 + 16 * level.overflowLen + 16 * schedule.samplesBefore (i + 1)

/-- The most leaves level `level` may open: all $2^d$ positions at an exact level, and
$\min(Q, 2^d)$ at a Johnson level with $Q$ queries.
`crates/binary-jolt-verifier/src/whir/params.rs::Level::query_capacity` -/
def capacity (level : Level) : Nat :=
  match level.kind with
  | .exact => 2 ^ level.d
  | .johnson queries _ => min queries (2 ^ level.d)

/-- Checks the leaf count of level `i`. An exact level needs exactly `capacity` leaves, and a
Johnson level needs 1 through `capacity`. -/
def checkLeafCount (i : Nat) (level : Level) (leafCount : Nat) : Except WireError Unit :=
  match level.kind with
  | .exact => if leafCount = capacity level then .ok () else .error (.leafCount i leafCount)
  | .johnson .. =>
    if leafCount = 0 ∨ capacity level < leafCount then .error (.leafCount i leafCount)
    else .ok ()

/-- Checks the digest count of level `i` with `leafCount` leaves. An exact level sends no
digests, and a Johnson level sends at most $d$ per leaf. -/
def checkDigestCount (i : Nat) (level : Level) (leafCount digestCount : Nat) :
    Except WireError Unit :=
  match level.kind with
  | .exact => if digestCount = 0 then .ok () else .error (.digestCount i digestCount)
  | .johnson .. =>
    if leafCount * level.d < digestCount then .error (.digestCount i digestCount) else .ok ()

/-- The first pass over level `i`, whose schedule entry is `level`. It reads the batch nonce,
each fold round and its nonce, the message span and the position nonce. It then reads the leaf
count, checks it, skips the leaves, and does the same for the digests. Rust also rejects a leaf
size that is 0 or not a multiple of 8. `Level.leafBytes` is $16 \cdot 2^k$, which never fails
that check.
`crates/binary-jolt-verifier/src/whir/wire.rs::WhirOpeningProof::scan_body` -/
def scanLevel (bytes : ByteArray) (schedule : Schedule) (i : Nat) (level : Level) :
    WireRead Unit := do
  let _ ← nonce bytes ⟨.batch, i, 0⟩ (schedule.batchBits i)
  level.foldBits.toList.zipIdx.forM fun (bits, j) => do
    skip bytes (.round ⟨.fold, i, j⟩) (if level.isJohnson then 64 else 32)
    let _ ← nonce bytes ⟨.fold, i, j⟩ bits
  skip bytes (.message i) (messageBytes schedule i level)
  let _ ← nonce bytes ⟨.positions, i, 0⟩ level.positionBits
  let leafCount ← count bytes (.leafCount i)
  checkLeafCount i level leafCount
  skip bytes (.leaves i) (leafCount * level.leafBytes)
  let digestCount ← count bytes (.digestCount i)
  checkDigestCount i level leafCount digestCount
  skip bytes (.digests i) (32 * digestCount)

/-- The first pass over a whole opening section: the bridge nonce, each level, then each closing
round and its nonce. It returns the offset where the opening ends. Closing rounds use the number
of levels as their level.
`crates/binary-jolt-verifier/src/whir/wire.rs::WhirOpeningSpan::read_prefix`,
`crates/binary-jolt-verifier/src/whir/wire.rs::WhirOpeningProof::scan_body` -/
def scan (schedule : Schedule) (bytes : ByteArray) : Except WireError Nat :=
  StateT.run' (s := 0) do
    let _ ← nonce bytes ⟨.bridge, 0, 0⟩ schedule.bridgeBits
    schedule.levels.toList.zipIdx.forM fun (level, i) => scanLevel bytes schedule i level
    schedule.closingBits.toList.zipIdx.forM fun (bits, j) => do
      skip bytes (.round ⟨.closing, schedule.levels.size, j⟩) 32
      let _ ← nonce bytes ⟨.closing, schedule.levels.size, j⟩ bits
    get

/-- The first pass succeeds when the scan succeeds and ends at the last byte of the section.
`crates/binary-jolt-verifier/src/whir/wire.rs::WhirOpeningProof::first_pass` -/
def firstPass (schedule : Schedule) (bytes : ByteArray) : Except WireError Unit := do
  let consumed ← scan schedule bytes
  unless consumed = bytes.size do throw (.trailing consumed bytes.size)

/-- Reads each round message and nonce of a run of rounds. Entry `j` of `bits` is round `j`'s
difficulty, and `site j` is its proof-of-work site.
`crates/binary-jolt-verifier/src/whir/wire.rs::Reader::rounds` -/
def rounds (bytes : ByteArray) (site : Nat → Site) (affine : Bool) (bits : Array Nat) :
    WireRead (Array Round × Array (Option UInt32)) := do
  let pairs ← bits.toList.zipIdx.mapM fun (difficulty, j) => do
    let message ← round bytes (site j) affine
    let roundNonce ← nonce bytes (site j) difficulty
    pure (message, roundNonce)
  pure ((pairs.map (·.1)).toArray, (pairs.map (·.2)).toArray)

/-- Reads the message after the fold rounds of level `i`. The last level sends the final values,
then the overflow. An earlier level sends the next root, the overflow and the next level's sample
values.
`crates/binary-jolt-verifier/src/whir/wire.rs::WhirOpeningProof::decode` -/
def message (bytes : ByteArray) (schedule : Schedule) (i : Nat) (level : Level) :
    WireRead LevelMessage := do
  if i + 1 = schedule.levels.size then
    let values ← fields bytes (.message i) (2 ^ schedule.res)
    let overflow ← fields bytes (.message i) level.overflowLen
    pure (.final values overflow)
  else
    let root ← digest bytes (.message i)
    let overflow ← fields bytes (.message i) level.overflowLen
    let samples ← fields bytes (.message i) (schedule.samplesBefore (i + 1))
    pure (.next root overflow samples)

/-- The second pass over level `i`. It reads the same spans as `scanLevel` into a `LevelProof`.
It does not repeat the count checks, as in Rust. Every leaf has `Level.leafBytes` bytes.
`crates/binary-jolt-verifier/src/whir/wire.rs::WhirOpeningProof::decode` -/
def parseLevel (bytes : ByteArray) (schedule : Schedule) (i : Nat) (level : Level) :
    WireRead LevelProof := do
  let batchNonce ← nonce bytes ⟨.batch, i, 0⟩ (schedule.batchBits i)
  let (rounds, roundNonces) ←
    Wire.rounds bytes (fun j => ⟨.fold, i, j⟩) level.isJohnson level.foldBits
  let message ← Wire.message bytes schedule i level
  let positionNonce ← nonce bytes ⟨.positions, i, 0⟩ level.positionBits
  let leafCount ← count bytes (.leafCount i)
  let leaves ← Wire.leaves bytes i level.leafBytes leafCount
  let digestCount ← count bytes (.digestCount i)
  let digests ← Wire.digests bytes i digestCount
  pure { batchNonce, rounds, roundNonces, message, positionNonce, leaves, digests }

/-- The second pass over a whole opening section, which records `parameters` as the proof's set.
It reads the bridge nonce, each level and the closing rounds, which are scalar.
`crates/binary-jolt-verifier/src/whir/wire.rs::WhirOpeningProof::decode` -/
def parse (parameters : UInt8) (schedule : Schedule) (bytes : ByteArray) :
    Except WireError Opening :=
  StateT.run' (s := 0) do
    let bridgeNonce ← nonce bytes ⟨.bridge, 0, 0⟩ schedule.bridgeBits
    let levels ← schedule.levels.toList.zipIdx.mapM fun (level, i) =>
      parseLevel bytes schedule i level
    let (closingRounds, closingNonces) ←
      Wire.rounds bytes (fun j => ⟨.closing, schedule.levels.size, j⟩) false
        schedule.closingBits
    pure { parameters, bridgeNonce, levels := levels.toArray, closingRounds, closingNonces }

/-- Decodes an opening section under `schedule`, with typed errors. The first pass runs before
the second. A malformed section therefore fails with the first pass's error.
`crates/binary-jolt-verifier/src/whir/wire.rs::WhirOpeningProof::decode` -/
def decode (parameters : UInt8) (schedule : Schedule) (bytes : ByteArray) :
    Except WireError Opening := do
  firstPass schedule bytes
  parse parameters schedule bytes

/-- The bytes of a nonce at a site of difficulty `bits`: one little-endian `u64`. A disabled
site, an absent nonce or a nonce at or above the bound gives no bytes, as Rust's writer does.
`crates/binary-jolt-verifier/src/whir/wire.rs::write_nonce`,
`crates/binary-jolt-keccak/src/nonce.rs::write` -/
def nonceBytes (bits : Nat) (nonce : Option UInt32) : ByteArray :=
  match nonce with
  | some value =>
    if bits ≠ 0 ∧ value.toNat < Stream.nonceBound bits then le64 value.toUInt64 else .empty
  | none => .empty

/-- The bytes of field elements, 16 little-endian bytes each.
`crates/binary-jolt-verifier/src/whir/wire.rs::write_elements` -/
def fieldBytes (values : Array F128) : ByteArray := (Msg.fields values).encode

/-- The bytes of a run of rounds: each round's field elements, then its nonce. Like Rust's
zipped loop, it stops at the end of the shortest of the three arrays.
`crates/binary-jolt-verifier/src/whir/wire.rs::WhirOpeningProof::write_with_schedule` -/
def roundBytes (rounds : Array Round) (bits : Array Nat) (nonces : Array (Option UInt32)) :
    ByteArray :=
  (rounds.toList.zip (bits.toList.zip nonces.toList)).foldl
    (fun out (message, difficulty, roundNonce) =>
      out ++ fieldBytes message.fields ++ nonceBytes difficulty roundNonce)
    .empty

/-- The bytes of a level message in wire order.
`crates/binary-jolt-verifier/src/whir/wire.rs::WhirOpeningProof::write_with_schedule` -/
def messageEncoding : LevelMessage → ByteArray
  | .next root overflow samples =>
    (Msg.digest root).encode ++ fieldBytes overflow ++ fieldBytes samples
  | .final values overflow => fieldBytes values ++ fieldBytes overflow

/-- The bytes of the proof of level `i`, whose schedule entry is `level`. With `counted`, the leaf
and digest counts precede the leaves and the digests as little-endian `u32` words. Each word keeps
its count modulo $2^{32}$, as Rust's `as u32` does. The execution stream omits both counts.
`crates/binary-jolt-verifier/src/whir/wire.rs::WhirOpeningProof::write_body` -/
def levelBytes (schedule : Schedule) (i : Nat) (level : Level) (counted : Bool)
    (proof : LevelProof) : ByteArray :=
  let count (n : Nat) : ByteArray := if counted then le32 n.toUInt32 else .empty
  nonceBytes (schedule.batchBits i) proof.batchNonce ++
    roundBytes proof.rounds level.foldBits proof.roundNonces ++
    messageEncoding proof.message ++
    nonceBytes level.positionBits proof.positionNonce ++
    count proof.leaves.count ++
    proof.leaves.bytes ++
    count proof.digests.size ++
    proof.digests.foldl (fun out d => out ++ (Msg.digest d).encode) .empty

end Wire

/-- The bytes of an opening under `schedule`, with the two counts of each level when `counted`
holds. The schedule fixes which nonces take bytes. The writer pairs proof levels with schedule
levels. With more proof levels than schedule levels, it stops after the last schedule level and
writes no closing rounds, as Rust returns early.
`crates/binary-jolt-verifier/src/whir/wire.rs::WhirOpeningProof::write_body` -/
def writeBody (schedule : Schedule) (counted : Bool) (proof : Opening) : ByteArray :=
  let levels := (proof.levels.toList.zip schedule.levels.toList).zipIdx.foldl
    (fun out ((levelProof, level), i) =>
      out ++ Wire.levelBytes schedule i level counted levelProof)
    .empty
  let closing := Wire.roundBytes proof.closingRounds schedule.closingBits proof.closingNonces
  Wire.nonceBytes schedule.bridgeBits proof.bridgeNonce ++
    (if proof.levels.size ≤ schedule.levels.size then levels ++ closing else levels)

/-- The canonical standalone bytes of an opening under `schedule`, with both counts per level.
`crates/binary-jolt-verifier/src/whir/wire.rs::WhirOpeningProof::write_with_schedule` -/
def writeOpening (schedule : Schedule) (proof : Opening) : ByteArray :=
  writeBody schedule true proof

/-- Decodes an opening section under `schedule` and records `parameters` as the proof's set. The
result is `none` exactly when `Wire.decode` fails.
`crates/binary-jolt-verifier/src/whir/wire.rs::WhirOpeningProof::decode` -/
def decodeOpening (parameters : UInt8) (schedule : Schedule) (bytes : ByteArray) :
    Option Opening :=
  (Wire.decode parameters schedule bytes).toOption

/-- Reads the opening of a trace committed under parameter set `parameters` at `geometry`. The
opening carries no parameter byte: the set comes from the commitment. The result is `none` when
the lookup finds no schedule or the bytes fail to decode.
`crates/binary-jolt-verifier/src/whir/wire.rs::WhirOpeningProof::read_with_parameters` -/
def readOpening (parameters : UInt8) (geometry : BitsGeometry) (bytes : ByteArray) :
    Option Opening :=
  (publicTrace parameters geometry).bind fun schedule => decodeOpening parameters schedule bytes

/-- The bytes of a commitment: the prefix `ff set` unless the set is 1, the root, then the commit
samples of 16 bytes each.
`crates/binary-jolt-verifier/src/whir/wire.rs::WhirCommitment::encoded_parameters`,
`crates/binary-jolt-verifier/src/whir/wire.rs::WhirCommitment::write_canonical` -/
def writeCommitment (commitment : Commitment) : ByteArray :=
  let marker : ByteArray :=
    if commitment.parameters = 1 then .empty else ⟨#[0xff, commitment.parameters]⟩
  marker ++ (Msg.digest commitment.root).encode ++ (Msg.fields commitment.samples).encode

/-- The parameter set of commitment bytes and the offset of the root. `base` is set 1's schedule
at the commitment's geometry. Bytes of set 1's length read as set 1 with no prefix, whatever their
first byte. Otherwise the bytes must start with `ff` and a set from 2 through 6. Rust's prefix
reader also accepts auxiliary sets, and Rust's standalone reader decodes them where their schedule
exists. This reader keeps only the trace sets, as the contract does.
`crates/binary-jolt-verifier/src/whir/wire.rs::WhirCommitment::parameter_prefix` -/
def parameterPrefix (bytes : ByteArray) (base : Schedule) : Option (UInt8 × Nat) := do
  if bytes.size = 32 + 16 * base.commitSamples then return (1, 0)
  guard (bytes[0]? == some 0xff)
  let parameters ← bytes[1]?
  guard (2 ≤ parameters ∧ parameters ≤ 6)
  return (parameters, 2)

/-- Reads a trace commitment at `geometry`. It finds the parameter set with `parameterPrefix`,
looks up that set's schedule, and requires the exact length. The root and the commit samples
follow the prefix.
`crates/binary-jolt-verifier/src/whir/wire.rs::WhirCommitment::read_for`,
`crates/binary-jolt-verifier/src/whir/wire.rs::WhirCommitment::wire_context` -/
def readCommitment (geometry : BitsGeometry) (bytes : ByteArray) : Option Commitment := do
  let base ← publicTrace 1 geometry
  let (parameters, offset) ← parameterPrefix bytes base
  let schedule ← publicTrace parameters geometry
  if hSize : bytes.size = offset + 32 + 16 * schedule.commitSamples then
    return {
      parameters
      root := Vector.ofFn fun i : Fin 32 => bytes[offset + i.val]'(by omega)
      samples := (Array.range schedule.commitSamples).map fun j =>
        ofLE128 bytes (offset + 32 + 16 * j) }
  else failure

end BinaryJoltQed.Verifier.Whir
